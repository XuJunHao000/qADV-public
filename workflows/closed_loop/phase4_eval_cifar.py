"""Phase 4 step 3 (CIFAR M1) — eval baseline + fine-tuned with random 1-pixel attack on CIFAR-10 test.

Fixed-denominator robust accuracy (RobustBench / Madry standard):
  robust_acc = #(clean_correct AND attack_resists) / N_total
  NOT n_robust / n_attacked — that varies denominator per-model.

Test set: CIFAR-10 test (10K images). in_sample = 50 Stage 1 cells; out_sample = held-out test
images disjoint from in_sample. clean_eval on additional held-out test images.
"""
import os
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
torch.backends.cudnn.enabled = False  # vast.ai torch 2.11+cu130 R20 cudnn bug; R20 small enough no-cudnn faster anyway

from phase4_finetune_cifar import (
    load_m1_model, load_cifar10_test_subset, CIFAR10_MEAN, CIFAR10_STD,
)


def pick_disjoint(used_sets, n_pool, n_pick, seed):
    rng = np.random.default_rng(seed)
    used = set()
    for s in used_sets:
        used |= set(s)
    pool = sorted(set(range(n_pool)) - used)
    if len(pool) < n_pick:
        raise RuntimeError(f"pool {len(pool)} < n_pick {n_pick}")
    return sorted(rng.choice(pool, size=n_pick, replace=False).tolist())


@torch.no_grad()
def eval_image_set(model, image_set, n_trials, batch_size, device, rng_seed):
    """Vectorized random 1-pixel attack: per trial, all N images attacked simultaneously
    (chunked by batch_size). Replaces per-image attack loop — R20 32x32 forward is so
    cheap that the per-image Python/CUDA overhead dominated; vectorizing across images
    cuts wall time ~100x.

    Each image gets one independent random (row, col, qR, qG, qB) sample per trial.
    No early termination per-image (R20 forward is cheap enough).
    """
    rng = np.random.default_rng(rng_seed)
    mean_t = torch.tensor(CIFAR10_MEAN, dtype=torch.float32, device=device)
    std_t = torch.tensor(CIFAR10_STD, dtype=torch.float32, device=device)
    model.eval()

    indices = sorted(image_set.keys())
    chws = np.stack([image_set[i][0] for i in indices])
    labels = np.array([image_set[i][1] for i in indices], dtype=np.int64)
    base = torch.from_numpy(chws).to(device)
    y = torch.from_numpy(labels).to(device).long()
    N, C, H, W = base.shape

    clean_wrong = torch.zeros(N, dtype=torch.bool, device=device)
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        preds = model(base[s:e]).argmax(1)
        clean_wrong[s:e] = (preds != y[s:e])

    flipped = torch.zeros(N, dtype=torch.bool, device=device)
    for _ in range(n_trials):
        rows = torch.from_numpy(rng.integers(0, H, size=N)).to(device).long()
        cols = torch.from_numpy(rng.integers(0, W, size=N)).to(device).long()
        qs = torch.from_numpy(rng.integers(0, 2, size=(N, C))).to(device).float()
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            chunk = base[s:e].clone()
            b_idx = torch.arange(e - s, device=device)
            for ch in range(C):
                pix_norm = (qs[s:e, ch] - mean_t[ch]) / std_t[ch]
                chunk[b_idx, ch, rows[s:e], cols[s:e]] = pix_norm
            preds = model(chunk).argmax(1)
            flipped[s:e] |= (preds != y[s:e])

    cw_cpu = clean_wrong.cpu().numpy()
    fl_cpu = flipped.cpu().numpy()
    n_clean_wrong = int(cw_cpu.sum())
    n_attacked = N - n_clean_wrong
    robust_mask = (~cw_cpu) & (~fl_cpu)
    n_robust = int(robust_mask.sum())

    per_image = []
    for i, idx in enumerate(indices):
        if cw_cpu[i]:
            per_image.append({"image_index": idx, "status": "clean_wrong"})
        elif fl_cpu[i]:
            per_image.append({"image_index": idx, "status": "attacked"})
        else:
            per_image.append({"image_index": idx, "status": "robust"})

    return {
        "n_total": N,
        "n_attacked": n_attacked,
        "n_robust": n_robust,
        "n_clean_wrong": n_clean_wrong,
        "robust_acc": n_robust / N if N else float("nan"),
        "robust_acc_among_clean_correct": n_robust / n_attacked if n_attacked else float("nan"),
        "per_image": per_image,
    }


@torch.no_grad()
def eval_clean_acc(model, image_set, batch_size, device):
    model.eval()
    correct = 0; total = 0
    indices = sorted(image_set.keys())
    for i in range(0, len(indices), batch_size):
        batch_idx = indices[i:i+batch_size]
        chws = [image_set[j][0] for j in batch_idx]
        labels = [image_set[j][1] for j in batch_idx]
        x = torch.from_numpy(np.stack(chws)).to(device)
        y = torch.tensor(labels, device=device, dtype=torch.long)
        preds = model(x).argmax(1)
        correct += (preds == y).sum().item(); total += x.size(0)
    return correct / total if total > 0 else float("nan"), total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-json", required=True)
    ap.add_argument("--phase4-summary", required=True)
    ap.add_argument("--out-json", default="./robust_acc_cifar.json")
    ap.add_argument("--cache-dir", default="./cifar_cache")
    ap.add_argument("--n-trials", type=int, default=400)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--rng-seed", type=int, default=2026)
    ap.add_argument("--n-out-sample", type=int, default=10000)
    ap.add_argument("--n-clean-eval", type=int, default=5000)
    ap.add_argument("--max-image-pool", type=int, default=10000, help="CIFAR-10 test = 10K")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    with open(args.samples_json) as f:
        bundle = json.load(f)
    with open(args.phase4_summary) as f:
        ft_summary = json.load(f)
    DATASETS = list(bundle["datasets"].keys()); dataset = DATASETS[0]
    ds_block = bundle["datasets"][dataset]; image_meta = ds_block["image_metadata"]

    in_indices = sorted({m["image_index"] for m in image_meta.values()})
    out_indices = pick_disjoint([in_indices], args.max_image_pool,
                                  min(args.n_out_sample, args.max_image_pool - len(in_indices)),
                                  seed=args.rng_seed)
    # clean_eval excluded only from in (training-leak guard); overlap with out is OK
    # since both are held-out test images. Earlier bug excluded both, leaving 50 of 10K.
    clean_indices = pick_disjoint([in_indices], args.max_image_pool,
                                    min(args.n_clean_eval,
                                        args.max_image_pool - len(in_indices)),
                                    seed=args.rng_seed + 1)
    needed = sorted(set(in_indices) | set(out_indices) | set(clean_indices))
    print(f"[main] in={len(in_indices)} out={len(out_indices)} clean={len(clean_indices)}", flush=True)
    test_base = load_cifar10_test_subset(needed, args.cache_dir)

    in_set = {i: test_base[i] for i in in_indices if i in test_base}
    out_set = {i: test_base[i] for i in out_indices if i in test_base}
    clean_set = {i: test_base[i] for i in clean_indices if i in test_base}

    results = {}
    if Path(args.out_json).exists():
        with open(args.out_json) as f:
            results = json.load(f).get("results", {})
        print(f"[main] resuming with {len(results)} prior", flush=True)

    def save_partial():
        with open(args.out_json, "w") as f:
            json.dump({
                "n_trials_per_image": args.n_trials,
                "rng_seed": args.rng_seed,
                "in_sample_indices": in_indices,
                "out_sample_indices": out_indices,
                "clean_eval_indices": clean_indices,
                "results": results,
                "skip_groups": ft_summary.get("skip_groups", []),
            }, f, indent=2, default=str)

    baseline_key = "__baseline__"
    if baseline_key not in results: results[baseline_key] = {}
    if not all(k in results[baseline_key] for k in ["in_sample", "out_sample", "clean_acc"]):
        m = load_m1_model(args.device, args.cache_dir).eval()
        if "clean_acc" not in results[baseline_key]:
            t0 = time.time()
            ca, n = eval_clean_acc(m, clean_set, args.batch, args.device)
            results[baseline_key]["clean_acc"] = {"acc": ca, "n": n}
            print(f"  baseline/clean_acc: {ca:.4f} ({n}) [{time.time()-t0:.1f}s]", flush=True)
            save_partial()
        for mode, image_set in [("in_sample", in_set), ("out_sample", out_set)]:
            if mode in results[baseline_key]: continue
            t0 = time.time()
            r = eval_image_set(m, image_set, args.n_trials, args.batch, args.device, args.rng_seed)
            results[baseline_key][mode] = r
            print(f"  baseline/{mode}: robust_acc={r['robust_acc']:.4f} "
                  f"({r['n_robust']}/{r['n_total']} fixed-denom, cw={r['n_clean_wrong']}) "
                  f"[{time.time()-t0:.1f}s]", flush=True)
            save_partial()
        del m; torch.cuda.empty_cache()
    else:
        print(f"[eval] baseline REUSE", flush=True)

    print(f"[eval] fine-tuned ({len(ft_summary['save_paths'])} groups)", flush=True)
    for label, ckpt_path in ft_summary["save_paths"].items():
        if label not in results: results[label] = {}
        modes_to_run = [m for m in ["clean_acc", "in_sample", "out_sample"] if m not in results[label]]
        if not modes_to_run:
            r0 = results[label].get("in_sample", {}).get("robust_acc", float("nan"))
            print(f"  {label}: REUSE (in_sample={r0:.4f})", flush=True); continue
        m = load_m1_model(args.device, args.cache_dir)
        ckpt = torch.load(ckpt_path, map_location=args.device, weights_only=False)
        m.load_state_dict(ckpt["state_dict"]); m.eval()
        if "clean_acc" in modes_to_run:
            t0 = time.time()
            ca, n = eval_clean_acc(m, clean_set, args.batch, args.device)
            results[label]["clean_acc"] = {"acc": ca, "n": n}
            print(f"  {label}/clean_acc: {ca:.4f} ({n}) [{time.time()-t0:.1f}s]", flush=True)
            save_partial()
        for mode in ["in_sample", "out_sample"]:
            if mode not in modes_to_run: continue
            image_set = in_set if mode == "in_sample" else out_set
            t0 = time.time()
            r = eval_image_set(m, image_set, args.n_trials, args.batch, args.device, args.rng_seed)
            results[label][mode] = r
            print(f"  {label}/{mode}: robust_acc={r['robust_acc']:.4f} "
                  f"({r['n_robust']}/{r['n_total']} fixed-denom, cw={r['n_clean_wrong']}) "
                  f"[{time.time()-t0:.1f}s]", flush=True)
            save_partial()
        del m; torch.cuda.empty_cache()

    for skip_label in ft_summary.get("skip_groups", []):
        results[skip_label] = {
            "in_sample": dict(results[baseline_key]["in_sample"], status="skip:baseline"),
            "out_sample": dict(results[baseline_key]["out_sample"], status="skip:baseline"),
            "clean_acc": dict(results[baseline_key]["clean_acc"], status="skip:baseline"),
        }
        print(f"  {skip_label}: skip → baseline copy", flush=True)
    save_partial()
    print(f"[eval] all done. wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
