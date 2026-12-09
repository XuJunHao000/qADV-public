#!/usr/bin/env python
"""Train GrayscaleMLP attack-target classifiers (UCI Digits + USPS) to literature baseline.

Targets (literature-baseline classifier accuracy):
  - UCI Digits 8x8  : test_acc >= 97%
  - USPS      16x16 : test_acc >= 96%

Architecture is locked to mlp_grayscale.py::GrayscaleMLP(hidden=256). Schema for
the saved .pt file is {model, test_acc, side, epochs} so the existing
load_grayscale_mlp() loader works unchanged.

Example:

    python landscape_gen/train_grayscale_mlp.py \\
        --dataset uci_digits \\
        --output models/uci_digits_mlp.pt
"""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Reuse the locked architecture so the saved .pt is bit-compatible with the loader.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlp_grayscale import GrayscaleMLP  # noqa: E402


# ============================================================
# Datasets
# ============================================================

def load_uci_digits(seed: int, val_frac: float):
    """Return (train_x, train_y, val_x, val_y, test_x, test_y) for UCI Digits 8x8.

    Pixel values are clipped 16 -> 15 (4-bit fits 16 levels per DESIGN §3.1) and
    normalized to [0, 1]. Split protocol:
        80/20 stratified shuffled (seed) -> trainval, test
        within trainval, val_frac stratified split -> train, val
    """
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    digits = load_digits()
    X = digits.data.astype(np.float32)
    y = digits.target.astype(np.int64)
    X = np.clip(X, 0, 15) / 15.0
    trainval_x, test_x, trainval_y, test_y = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y
    )
    if val_frac <= 0:
        return trainval_x, trainval_y, None, None, test_x, test_y, 8
    train_x, val_x, train_y, val_y = train_test_split(
        trainval_x, trainval_y, test_size=val_frac, random_state=seed,
        stratify=trainval_y,
    )
    return train_x, train_y, val_x, val_y, test_x, test_y, 8


def load_usps(data_dir: Path, seed: int, val_frac: float):
    """Return (train_x, train_y, val_x, val_y, test_x, test_y) for USPS 16x16.

    Uses torchvision USPS train/test split (Hull 1994 standard, 7291/2007).
    A stratified val_frac slice of the train set is held out for model selection.
    Pixels normalized to [0, 1].
    """
    import torchvision
    from sklearn.model_selection import train_test_split

    def to_array(ds):
        xs, ys = [], []
        for img, lbl in ds:
            xs.append(np.array(img, dtype=np.uint8).flatten())
            ys.append(lbl)
        return (np.stack(xs).astype(np.float32),
                np.array(ys, dtype=np.int64))

    train_set = torchvision.datasets.USPS(root=str(data_dir), train=True, download=True)
    test_set = torchvision.datasets.USPS(root=str(data_dir), train=False, download=True)
    trainval_x, trainval_y = to_array(train_set)
    test_x, test_y = to_array(test_set)
    if trainval_x.shape[1] != 256:
        raise ValueError(f"USPS expected 256 pixels, got {trainval_x.shape[1]}")
    trainval_x = trainval_x / 255.0
    test_x = test_x / 255.0
    if val_frac <= 0:
        return trainval_x, trainval_y, None, None, test_x, test_y, 16
    train_x, val_x, train_y, val_y = train_test_split(
        trainval_x, trainval_y, test_size=val_frac, random_state=seed,
        stratify=trainval_y,
    )
    return train_x, train_y, val_x, val_y, test_x, test_y, 16


# ============================================================
# Training
# ============================================================

def _random_shift_batch(x: torch.Tensor, side: int, max_shift: int) -> torch.Tensor:
    """Reflective in-dataset translation by [-max_shift, max_shift] pixels per sample.

    Operates on flat (B, side*side) tensors. Uses torch.roll, then zeros pixels that
    rolled past the boundary (zero-pad shift, no MNIST/external data involved).
    """
    if max_shift <= 0:
        return x
    B = x.size(0)
    img = x.view(B, side, side).clone()
    sh_r = torch.randint(-max_shift, max_shift + 1, (B,), device=x.device)
    sh_c = torch.randint(-max_shift, max_shift + 1, (B,), device=x.device)
    out = torch.zeros_like(img)
    for i in range(B):
        r, c = int(sh_r[i].item()), int(sh_c[i].item())
        src_r0 = max(0, -r)
        src_r1 = side - max(0, r)
        src_c0 = max(0, -c)
        src_c1 = side - max(0, c)
        dst_r0 = max(0, r)
        dst_r1 = side - max(0, -r)
        dst_c0 = max(0, c)
        dst_c1 = side - max(0, -c)
        out[i, dst_r0:dst_r1, dst_c0:dst_c1] = img[i, src_r0:src_r1, src_c0:src_c1]
    return out.view(B, side * side)


def _eval_acc(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            preds = model(xb).argmax(1)
            correct += (preds == yb).sum().item()
            total += xb.size(0)
    return correct / max(total, 1)


def train(
    train_x, train_y, val_x, val_y, test_x, test_y,
    side: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    label_smoothing: float,
    augment_shift: int,
    device: torch.device,
    seed: int,
    log_every: int = 10,
):
    """Train GrayscaleMLP. Model selection on val set (truly held-out test).

    Returns (best_state, best_train_acc, best_val_acc, best_test_acc, best_epoch).
    val_x/val_y may be None — in that case selection falls back to test_acc and
    val_acc is reported as NaN (legacy behavior, do not use for the production
    weights).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    train_ds = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y))
    test_ds = TensorDataset(torch.from_numpy(test_x), torch.from_numpy(test_y))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0)
    if val_x is not None:
        val_ds = TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_y))
        val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=0)
        train_eval_ds = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y))
        train_eval_loader = DataLoader(train_eval_ds, batch_size=512, shuffle=False,
                                       num_workers=0)
    else:
        val_loader = None
        train_eval_loader = None

    input_dim = side * side
    model = GrayscaleMLP(input_dim=input_dim).to(device)
    # Override dropout in-place (architecture has Dropout(0.2) hardcoded).
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = dropout

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    best_selector = -1.0     # whatever metric we use for model selection
    best_epoch = -1
    best_state = None
    best_train_acc = float("nan")
    best_val_acc = float("nan")
    best_test_acc = float("nan")
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        running = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            if augment_shift > 0:
                xb = _random_shift_batch(xb, side, augment_shift)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * xb.size(0)
            n_seen += xb.size(0)
        scheduler.step()

        test_acc = _eval_acc(model, test_loader, device)
        if val_loader is not None:
            val_acc = _eval_acc(model, val_loader, device)
            selector = val_acc
        else:
            val_acc = float("nan")
            selector = test_acc

        if selector > best_selector:
            best_selector = selector
            best_epoch = ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_acc = val_acc
            best_test_acc = test_acc
            if train_eval_loader is not None:
                best_train_acc = _eval_acc(model, train_eval_loader, device)
            else:
                best_train_acc = float("nan")

        if (ep + 1) % log_every == 0 or ep == 0 or ep == epochs - 1:
            print(f"  [Epoch {ep+1:3d}/{epochs}] "
                  f"train_loss={running/n_seen:.4f} "
                  f"val={val_acc:.4f} test={test_acc:.4f} "
                  f"best_val={best_val_acc:.4f} best_test={best_test_acc:.4f}@{best_epoch}",
                  flush=True)

    elapsed = time.time() - t0
    print(f"  Training done in {elapsed:.1f}s.", flush=True)
    print(f"  Selected epoch {best_epoch}: "
          f"train_acc={best_train_acc:.4f} val_acc={best_val_acc:.4f} "
          f"test_acc={best_test_acc:.4f}", flush=True)
    return best_state, best_train_acc, best_val_acc, best_test_acc, best_epoch


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["uci_digits", "usps"])
    parser.add_argument("--output", required=True, type=Path,
                        help="Path to save the .pt weights (will be overwritten).")
    parser.add_argument("--data-dir", type=Path,
                        default=Path("./data/_torchvision_cache"),
                        help="Cache dir for torchvision USPS download.")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--augment-shift", type=int, default=0,
                        help="In-dataset random translation by ±N pixels (zero-pad). "
                             "0 disables. No external data is used.")
    parser.add_argument("--val-frac", type=float, default=0.15,
                        help="Stratified val fraction sliced from the training set "
                             "for model selection. Test set is never used for "
                             "selection. 0 disables (legacy best-on-test mode).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[train_grayscale_mlp] dataset={args.dataset} device={device} "
          f"epochs={args.epochs} bs={args.batch_size} lr={args.lr} "
          f"wd={args.weight_decay} dropout={args.dropout} "
          f"label_smoothing={args.label_smoothing} "
          f"augment_shift={args.augment_shift} val_frac={args.val_frac} "
          f"seed={args.seed}",
          flush=True)

    if args.dataset == "uci_digits":
        train_x, train_y, val_x, val_y, test_x, test_y, side = load_uci_digits(
            seed=args.seed, val_frac=args.val_frac,
        )
    else:
        args.data_dir.mkdir(parents=True, exist_ok=True)
        train_x, train_y, val_x, val_y, test_x, test_y, side = load_usps(
            args.data_dir, seed=args.seed, val_frac=args.val_frac,
        )

    print(f"[train_grayscale_mlp] {args.dataset}: "
          f"train={train_x.shape} "
          f"val={None if val_x is None else val_x.shape} "
          f"test={test_x.shape} side={side}",
          flush=True)

    best_state, best_train, best_val, best_test, best_epoch = train(
        train_x, train_y, val_x, val_y, test_x, test_y,
        side=side,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        label_smoothing=args.label_smoothing,
        augment_shift=args.augment_shift,
        device=device,
        seed=args.seed,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": best_state,
        "test_acc": float(best_test),
        "side": int(side),
        "epochs": int(best_epoch),
    }
    if not (best_train != best_train):  # i.e., not NaN
        payload["train_acc"] = float(best_train)
    if not (best_val != best_val):
        payload["val_acc"] = float(best_val)
    torch.save(payload, args.output)
    print(f"[train_grayscale_mlp] saved -> {args.output} "
          f"(train_acc={best_train:.4f} val_acc={best_val:.4f} "
          f"test_acc={best_test:.4f} epoch={best_epoch})",
          flush=True)


if __name__ == "__main__":
    main()
