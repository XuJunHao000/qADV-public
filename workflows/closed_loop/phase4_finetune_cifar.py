"""Phase 4 step 2 (CIFAR M1) — full-backbone fine-tune of cifar_resnet20 on CIFAR-10.

Single-seed adv pool + 25K (or N) anchor from CIFAR-10 train, batch=256, cuDNN ON.
"""
import os
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
# vast.ai torch 2.11+cu130 has cudnn bug for small networks (R20 32x32) — illegal memory access.
# Disable cuDNN: R20 is so small that cuDNN overhead exceeds benefit anyway (2.16 ms/batch w/o cuDNN).
torch.backends.cudnn.enabled = False
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, ConcatDataset

from encoding import decode_state


METHODS = ["vanilla_Grover", "GAS-BBHT", "Sparse-RS"]
T_GRID_DEFAULT = [200, 400, 1000]

# CIFAR-10 normalization (matches ez_landscape and chenyaofo cifar_resnet20)
CIFAR10_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR10_STD = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)


def load_m1_model(device, cache_dir):
    """CIFAR-10 M1: chenyaofo/pytorch-cifar-models::cifar10_resnet20 (vanilla, clean acc 92.6%)."""
    os.environ["TORCH_HOME"] = str(cache_dir)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    model = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar10_resnet20",
                            pretrained=True, trust_repo=True)
    return model.to(device)


def load_cifar10_train(n_anchor, cache_dir, seed=2026):
    """Load CIFAR-10 train via torchvision, take first n_anchor (or all 50K) images.
    Returns list of ((3, 32, 32) fp32 normalized, label) pairs.
    """
    os.environ["TORCH_HOME"] = str(cache_dir)
    import torchvision
    print(f"[data] loading CIFAR-10 train (max_n={n_anchor})", flush=True)
    ds = torchvision.datasets.CIFAR10(root=str(cache_dir), train=True, download=True, transform=None)
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(ds), size=min(n_anchor, len(ds)), replace=False)
    images, labels = [], []
    for i in sorted(indices.tolist()):
        img_pil, label = ds[i]
        a = np.array(img_pil, dtype=np.uint8)  # (32, 32, 3)
        chw = a.astype(np.float32).transpose(2, 0, 1) / 255.0
        chw = (chw - CIFAR10_MEAN.reshape(3, 1, 1)) / CIFAR10_STD.reshape(3, 1, 1)
        images.append(chw.astype(np.float32))
        labels.append(int(label))
    print(f"[data] CIFAR-10 train anchor: {len(images)} images", flush=True)
    return images, labels


def load_cifar10_test_subset(image_indices, cache_dir):
    """Load CIFAR-10 test images at specified indices."""
    os.environ["TORCH_HOME"] = str(cache_dir)
    import torchvision
    needed = set(int(i) for i in image_indices)
    print(f"[data] loading CIFAR-10 test subset ({len(needed)} needed)", flush=True)
    ds = torchvision.datasets.CIFAR10(root=str(cache_dir), train=False, download=True, transform=None)
    out = {}
    for i in sorted(needed):
        if i >= len(ds):
            continue
        img_pil, label = ds[i]
        a = np.array(img_pil, dtype=np.uint8)
        chw = a.astype(np.float32).transpose(2, 0, 1) / 255.0
        chw = (chw - CIFAR10_MEAN.reshape(3, 1, 1)) / CIFAR10_STD.reshape(3, 1, 1)
        out[i] = (chw.astype(np.float32), int(label))
    print(f"[data] kept {len(out)}/{len(needed)} test images", flush=True)
    return out


class AnchorDataset(Dataset):
    def __init__(self, images, labels):
        self.images, self.labels = images, labels
    def __len__(self): return len(self.images)
    def __getitem__(self, idx):
        return torch.from_numpy(self.images[idx]), self.labels[idx]


class PerturbedDataset(Dataset):
    def __init__(self, group_dict, image_meta, base_images, encoding,
                 max_per_cell=None, rng=None):
        self.encoding = encoding
        self.samples = []
        self.cell_to_imgidx = {c: m["image_index"] for c, m in image_meta.items()}
        self.imgidx_list = sorted(base_images.keys())
        self.imgidx_to_baseidx = {idx: i for i, idx in enumerate(self.imgidx_list)}
        self.base_images = [base_images[k][0] for k in self.imgidx_list]
        self.base_labels = [base_images[k][1] for k in self.imgidx_list]
        if rng is None:
            rng = np.random.default_rng(0)
        for cell_name, z_list in group_dict.items():
            img_idx = self.cell_to_imgidx.get(cell_name)
            if img_idx is None or img_idx not in self.imgidx_to_baseidx:
                continue
            base_i = self.imgidx_to_baseidx[img_idx]
            label = self.base_labels[base_i]
            zs = z_list
            if max_per_cell is not None and len(zs) > max_per_cell:
                idx_sub = rng.choice(len(zs), size=max_per_cell, replace=False)
                zs = [zs[i] for i in idx_sub]
            for z in zs:
                self.samples.append((base_i, int(z), label))

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        base_i, z, label = self.samples[idx]
        base = self.base_images[base_i]
        z_arr = np.array([z], dtype=np.uint32)
        row, col, q_levels = decode_state(
            z_arr, self.encoding["x_bits"], self.encoding["y_bits"],
            self.encoding["color_bits_per_channel"],
        )
        out = base.copy()
        r = int(row[0]); c = int(col[0])
        for ch in range(3):
            qv = float(q_levels[ch][0])
            out[ch, r, c] = (qv - CIFAR10_MEAN[ch]) / CIFAR10_STD[ch]
        return torch.from_numpy(out), label


def filter_z_by_T(z_oracle_list, T):
    return [z for (z, o) in z_oracle_list if o <= T]


def fine_tune_one_group(model, label, adv_dict, image_meta, base_images, encoding,
                         anchor_images, anchor_labels,
                         epochs, batch, lr, wd, device, max_per_cell, num_workers, rng_seed):
    for p in model.parameters():
        p.requires_grad = True
    rng = np.random.default_rng(rng_seed)
    adv_ds = PerturbedDataset(adv_dict, image_meta, base_images, encoding,
                                max_per_cell=max_per_cell, rng=rng)
    anchor_ds = AnchorDataset(anchor_images, anchor_labels)
    full_ds = ConcatDataset([adv_ds, anchor_ds])
    print(f"[ft] {label}: adv={len(adv_ds)} + anchor={len(anchor_ds)} = {len(full_ds)} samples "
          f"(batch={batch}, num_workers={num_workers})", flush=True)
    dl = DataLoader(full_ds, batch_size=batch, shuffle=True, num_workers=num_workers,
                    pin_memory=True, drop_last=False, persistent_workers=(num_workers > 0))
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    model.train()
    for ep in range(epochs):
        t0 = time.time()
        loss_sum = 0.0; correct = 0; n = 0
        for x, y in dl:
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = crit(logits, y)
            loss.backward(); opt.step()
            loss_sum += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += x.size(0)
        sched.step()
        print(f"[ft] {label} ep{ep+1}/{epochs}: loss={loss_sum/n:.4f} acc={correct/n:.4f} "
              f"({time.time()-t0:.1f}s)", flush=True)
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-json", required=True)
    ap.add_argument("--save-dir", default="./finetuned_cifar")
    ap.add_argument("--cache-dir", default="./cifar_cache")
    ap.add_argument("--n-anchor", type=int, default=25000)
    ap.add_argument("--max-per-cell", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--T-grid", default=",".join(str(t) for t in T_GRID_DEFAULT))
    ap.add_argument("--rng-seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    save_dir = Path(args.save_dir); save_dir.mkdir(parents=True, exist_ok=True)
    T_grid = [int(t) for t in args.T_grid.split(",")]
    print(f"[main] T_grid={T_grid}", flush=True)

    with open(args.samples_json) as f:
        bundle = json.load(f)
    DATASETS = list(bundle["datasets"].keys())
    if len(DATASETS) != 1:
        raise RuntimeError(f"Phase 4 CIFAR expects 1 dataset, got {DATASETS}")
    dataset = DATASETS[0]
    ds_block = bundle["datasets"][dataset]
    encoding = ds_block["encoding"]
    image_meta = ds_block["image_metadata"]

    needed_test_indices = sorted({m["image_index"] for m in image_meta.values()})
    test_base = load_cifar10_test_subset(needed_test_indices, args.cache_dir)
    anchor_images, anchor_labels = load_cifar10_train(args.n_anchor, args.cache_dir,
                                                          seed=args.rng_seed)

    save_paths = {}
    skip_groups = []
    for method in METHODS:
        full_z_lists = ds_block["groups"][method]
        for T in T_grid:
            label = f"{method}__T{T}"
            save_path = save_dir / f"finetuned_{method}__T{T}.pt"
            if save_path.exists() and not args.force:
                print(f"[ft] {label}: SKIP (exists at {save_path})", flush=True)
                save_paths[label] = str(save_path); continue
            adv_at_T = {cell: filter_z_by_T(zo_list, T) for cell, zo_list in full_z_lists.items()}
            total_adv = sum(len(zs) for zs in adv_at_T.values())
            # When total_adv==0, fall through and train anchor-only (5 ep × 25K CIFAR train).
            # Used as anchor-only control: vanilla_Grover@T<150 has 0 adv → automatically
            # produces the anchor-only baseline needed to disentangle anchor effect from
            # adv-sample contribution.
            model = load_m1_model(args.device, args.cache_dir)
            state = fine_tune_one_group(
                model, label, adv_at_T, image_meta, test_base, encoding,
                anchor_images, anchor_labels, args.epochs, args.batch, args.lr,
                args.wd, args.device, args.max_per_cell, args.num_workers, args.rng_seed,
            )
            if state is None:
                skip_groups.append(label); continue
            torch.save({"state_dict": state, "label": label, "method": method, "T": T,
                          "n_adv": total_adv, "n_anchor": len(anchor_images)}, save_path)
            save_paths[label] = str(save_path)
            print(f"[ft] {label}: saved → {save_path} (adv_samples={total_adv})", flush=True)
            del model; torch.cuda.empty_cache()
            with open(save_dir / "phase4_summary.json", "w") as f:
                json.dump({"save_paths": save_paths, "skip_groups": skip_groups,
                            "dataset": dataset, "args": vars(args)}, f, indent=2)

    with open(save_dir / "phase4_summary.json", "w") as f:
        json.dump({"save_paths": save_paths, "skip_groups": skip_groups,
                    "dataset": dataset, "args": vars(args)}, f, indent=2)
    print(f"[main] done. {len(save_paths)} fine-tuned, {len(skip_groups)} skipped", flush=True)


if __name__ == "__main__":
    main()
