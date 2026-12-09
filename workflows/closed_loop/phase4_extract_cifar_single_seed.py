"""Phase 4 step 1 (CIFAR M1, single-seed) — extract adv samples from sorted-first chain CSV per (cell, method).

Single-seed strict: take only the first (sorted) chain CSV per (cell, method),
treating each cell's seed-1 chain as the per-image attack budget T's findings.

Output JSON layout:
{
  "datasets": {
    "CIFAR10-RGB111-M1-1pixel": {
      "encoding": {n_qubits, x_bits, y_bits, color_bits_per_channel, n_pixels},
      "image_metadata": {cell: {image_index, true_label, rho, n_solutions}},
      "groups": {
        "vanilla_Grover": {cell: [[z, oracle], ...]},
        "GAS-BBHT": {...},
        "Sparse-RS": {...}
      }
    }
  }
}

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


def extract_one_seed1(args):
    """For one (cell_dir, method): take sorted-first chain CSV (= seed_offset=1),
    return list of (z, first_oracle) sorted by oracle."""
    cell_dir, method = args
    raw_dir = Path(cell_dir) / "raw"
    csvs = sorted(glob.glob(str(raw_dir) + f"/chain_history_{method}_seed*.csv"))
    if not csvs:
        return Path(cell_dir).name, method, []
    first_csv = csvs[0]
    z_to_oracle = {}
    with open(first_csv, "r", newline="") as f:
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
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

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

    pool_tasks = [(cd, m) for (_, cd, m) in tasks]
    print(f"[extract] {len(datasets)} dataset × {len(METHODS)} method = {len(tasks)} tasks (single-seed = sorted-first chain)", flush=True)
    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        results = pool.map(extract_one_seed1, pool_tasks)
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
