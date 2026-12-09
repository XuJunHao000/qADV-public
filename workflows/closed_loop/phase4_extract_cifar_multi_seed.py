"""Phase 4 step 1 (CIFAR M1, MULTI-SEED) — extract adv samples from the rank-k sorted chain CSV.

Increment-compatible generalization of phase4_extract_cifar_single_seed.py.

The locked single-seed run used `sorted(glob(chains))[0]` (the sorted-first chain) per
(cell, method). This script takes `sorted(glob(chains))[rank-1]`, i.e. the rank-th chain in
the SAME sort order. So:
  --seed-rank 1  reproduces the locked seed-1 bundle exactly (gate: n_adv must match).
  --seed-rank 2..5  give the additional independent seeds, drawn from the same sort order,
                    which keeps vanilla_Grover on its old (seed2*) batch just like seed-1.

Rationale for sort-order (not seed-number) selection: vanilla_Grover has TWO filename
batches (seed2xxxxx old 2026-04-29, seed3xxxxx new 2026-05-01); GAS-BBHT / Sparse-RS have
one. Under string sort the seed2* batch sorts first, so ranks 1..5 stay within it,
matching what the locked seed-1 actually used. Selecting by trailing seed_offset digit
would instead mix batches. The n_adv gate (verify_nadv.py) confirms rank-1 == locked.

Output JSON layout is byte-for-byte the same schema as the single-seed bundle.
Per-T eval at T=K filters `[z for (z, o) in lst if o <= K]`.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import csv
import glob
import json
import multiprocessing as mp
import time
from pathlib import Path

import h5py


METHODS = ["vanilla_Grover", "GAS-BBHT", "Sparse-RS"]

# Per-method chain glob. vanilla_Grover has TWO on-disk batches:
#   seed2*  (2026-04-29, superseded)  and  seed3*  (2026-05-01, the refresh batch).
# The locked seed-1 run used the seed3* batch (verified: its n_adv = 257/1440/4400 matches
# data_closed_loop_cifar.csv exactly, whereas seed2* gives 309/1657/4909). We therefore
# force vanilla_Grover onto seed3* so rank-1 reproduces locked and ranks 2-5 stay on the
# same batch. GAS-BBHT / Sparse-RS each have a single batch, so plain seed* is unambiguous.
METHOD_GLOB = {
    "vanilla_Grover": "chain_history_vanilla_Grover_seed3*.csv",
    "GAS-BBHT": "chain_history_GAS-BBHT_seed*.csv",
    "Sparse-RS": "chain_history_Sparse-RS_seed*.csv",
}


def extract_one_rank(args):
    """For one (cell_dir, method, rank): take sorted(chains)[rank-1],
    return list of (z, first_oracle) sorted by oracle. Empty if fewer than `rank` chains."""
    cell_dir, method, rank = args
    raw_dir = Path(cell_dir) / "raw"
    csvs = sorted(glob.glob(str(raw_dir) + "/" + METHOD_GLOB[method]))
    if len(csvs) < rank:
        return Path(cell_dir).name, method, []
    chosen = csvs[rank - 1]
    z_to_oracle = {}
    with open(chosen, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["is_solution"].lower() != "true":
                continue
            z = int(row["z"])
            if z in z_to_oracle:
                continue
            z_to_oracle[z] = int(row["cum_oracle_total"])
    items = sorted(z_to_oracle.items(), key=lambda x: x[1])
    return Path(cell_dir).name, method, items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--landscape-root", required=True)
    ap.add_argument("--datasets", required=True, help="comma-separated list")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--seed-rank", type=int, required=True,
                    help="1 = locked seed-1 (sorted-first); 2..5 = additional seeds (sorted 2nd..5th)")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    rank = args.seed_rank
    datasets = args.datasets.split(",")
    results_root = Path(args.results_root)
    landscape_root = Path(args.landscape_root)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    out = {"datasets": {}}
    tasks = []
    cell_to_dataset = {}
    for dataset in datasets:
        ds_dir = results_root / dataset
        with open(ds_dir / "stage1_index.json") as f:
            stage1_index = json.load(f)
        cells_root = ds_dir / "cells"
        ds_landscape = landscape_root / dataset
        ds_block = {"encoding": None, "image_metadata": {}, "groups": {m: {} for m in METHODS}}
        for entry in stage1_index:
            cell_name = Path(entry["cell_dir"]).name
            cell_dir = cells_root / cell_name
            if not cell_dir.exists():
                continue
            img_idx = int(entry["image_index"])
            with h5py.File(ds_landscape / f"img{img_idx:04d}.h5", "r") as hf:
                attrs = dict(hf["metadata"].attrs)
            encoding = {
                "n_qubits": int(attrs["n_qubits"]),
                "x_bits": int(attrs["x_bits"]),
                "y_bits": int(attrs["y_bits"]),
                "color_bits_per_channel": [int(c) for c in attrs["color_bits_per_channel"]],
                "n_pixels": int(attrs["n_pixels"]),
            }
            if ds_block["encoding"] is None:
                ds_block["encoding"] = encoding
            ds_block["image_metadata"][cell_name] = {
                "image_index": img_idx,
                "true_label": int(attrs["true_label"]),
                "rho": float(attrs["rho"]),
                "n_solutions": int(attrs["n_solutions"]),
            }
            for method in METHODS:
                tasks.append((dataset, str(cell_dir), method))
                cell_to_dataset[(cell_name, method)] = dataset
        out["datasets"][dataset] = ds_block

    pool_tasks = [(cd, m, rank) for (_, cd, m) in tasks]
    print(f"[extract] rank={rank}: {len(datasets)} dataset × {len(METHODS)} method "
          f"= {len(tasks)} tasks (rank-{rank} = sorted[{rank-1}] chain)", flush=True)
    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        results = pool.map(extract_one_rank, pool_tasks)
    print(f"[extract] done in {time.time()-t0:.1f}s", flush=True)

    total_unique = 0
    for cell_name, method, items in results:
        dataset = cell_to_dataset[(cell_name, method)]
        out["datasets"][dataset]["groups"][method][cell_name] = items
        total_unique += len(items)

    print(f"[extract] total entries: {total_unique:,}", flush=True)
    for dataset, db in out["datasets"].items():
        for method in METHODS:
            sizes = [len(v) for v in db["groups"][method].values()]
            n_nz = sum(1 for s in sizes if s > 0)
            print(f"  {dataset:30s} {method:18s}: {n_nz}/{len(sizes)} cells, "
                  f"{sum(sizes):,} unique, median {sorted(sizes)[len(sizes)//2] if sizes else 0}", flush=True)

    with open(out_path, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    sz = out_path.stat().st_size / (1024 * 1024)
    print(f"[extract] wrote {out_path} ({sz:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
