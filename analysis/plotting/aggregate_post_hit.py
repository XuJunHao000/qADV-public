"""Aggregate post-hit T_2 - T_1 across all chain CSVs in results_first_post_hit/.

For each chain CSV:
  T_1 = cum_oracle_total at first is_solution=true row.
  T_2 = cum_oracle_total at the next is_solution=true row whose z != z@T_1.
  delta = T_2 - T_1; emit None if either missing.

Per (dataset, cell, method): mean delta over the 10 seeds that produced delta
(drop seeds that did not reach 2 distinct hits).

Output CSV: cell_post_hit_t2_minus_t1.csv
  schema: dataset, cell_id, n_qubits, rho, method, n_seeds_with_delta,
          mean_delta, std_delta
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["OMP_NUM_THREADS"] = "8"

import csv
import json
import math
import re
import sys
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

from _paths import RESULTS_ROOT, LANDSCAPE_STATS, DATA_ROOT
ROOT = RESULTS_ROOT
STATS = LANDSCAPE_STATS
OUT_DIR = DATA_ROOT
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = OUT_DIR / "cell_post_hit_t2_minus_t1.csv"

CELL_IMG_RE = re.compile(r"img(\d+)")

DATASETS = [
    ("UCI-Gray1-1pixel",                      7),
    ("USPS-Gray1-1pixel",                     9),
    ("CIFAR10-RGB111-M1-1pixel",             13),
    ("CIFAR10-RGB111-M2-1pixel",             13),
    ("UCI-Gray1-2pixel",                     14),
    ("Tiny-RGB111-M4-1pixel",                15),
    ("ImageNet-RGB111-M5-1pixel",            19),
    ("ImageNet-RGB111-M6-1pixel",            19),
    ("ImageNet-RGB111-M7-1pixel",            19),
    ("UCI-Gray1-3pixel",                     21),
    ("CIFAR10-RGB111-2pixCorr-M1-2pixel",    23),
    ("CIFAR10-RGB111-2pixCorr-M2-2pixel",    23),
]

METHODS = ["Sparse-RS", "GAS-BBHT", "vanilla_Grover"]


def chain_t2_minus_t1(csv_path):
    """Stream a chain CSV; return (T_1, T_2, delta) or (None, None, None).

    9-col schema: seed,step,z,E_z,is_solution,cum_oracle_counting,
                  cum_oracle_grover,cum_oracle_classical,cum_oracle_total
    """
    t1 = None
    z1 = None
    t2 = None
    try:
        with open(csv_path, "r") as f:
            header = f.readline()  # discard
            for line in f:
                parts = line.rstrip("\n").split(",")
                if len(parts) < 9:
                    continue
                if parts[4] != "true":
                    continue
                z = parts[2]
                cum = parts[8]
                try:
                    cum_v = float(cum)
                except ValueError:
                    continue
                if t1 is None:
                    t1 = cum_v
                    z1 = z
                    continue
                if z != z1:
                    t2 = cum_v
                    break
    except FileNotFoundError:
        return None, None, None
    if t1 is None or t2 is None:
        return t1, None, None
    return t1, t2, t2 - t1


def get_rho(dataset, cell_id):
    m = CELL_IMG_RE.search(cell_id)
    if not m:
        return None
    img = int(m.group(1))
    p = STATS / f"{dataset}_img{img:04d}.json"
    if not p.exists():
        return None
    try:
        with open(p) as f:
            return float(json.load(f)["rho"])
    except Exception:
        return None


def process_cell(args):
    dataset, n_qubits, cell_id = args
    raw = ROOT / dataset / "cells" / cell_id / "raw"
    if not raw.exists():
        return None
    rho = get_rho(dataset, cell_id)
    if rho is None or rho <= 0:
        return None
    rows = []
    for method in METHODS:
        deltas = []
        for f in sorted(raw.glob(f"chain_history_{method}_seed*.csv")):
            _, _, delta = chain_t2_minus_t1(f)
            if delta is not None and delta >= 0:
                deltas.append(delta)
        if deltas:
            n = len(deltas)
            mean = sum(deltas) / n
            if n >= 2:
                var = sum((d - mean) ** 2 for d in deltas) / (n - 1)
                std = math.sqrt(var)
            else:
                std = 0.0
        else:
            n, mean, std = 0, float("nan"), float("nan")
        rows.append((dataset, cell_id, n_qubits, rho, method, n, mean, std))
    return rows


def main():
    tasks = []
    for dataset, n_qubits in DATASETS:
        cells_dir = ROOT / dataset / "cells"
        if not cells_dir.exists():
            continue
        for cd in sorted(cells_dir.iterdir()):
            if cd.is_dir():
                tasks.append((dataset, n_qubits, cd.name))
    print(f"[info] {len(tasks)} cells across {len(DATASETS)} datasets", flush=True)

    all_rows = []
    n_workers = int(os.environ.get("QADV_WORKERS", "4"))
    if n_workers < 1:
        raise ValueError("QADV_WORKERS must be at least 1")
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(process_cell, t): t for t in tasks}
        done = 0
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            if res:
                all_rows.extend(res)
            if done % 50 == 0:
                print(f"[progress] {done}/{len(tasks)}", flush=True)

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "cell_id", "n_qubits", "rho", "method",
                    "n_seeds_with_delta", "mean_delta", "std_delta"])
        for row in all_rows:
            w.writerow(row)
    print(f"[done] {len(all_rows)} rows -> {OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
