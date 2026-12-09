"""Scan results_with_noise/ chain CSVs and report first-hit coverage.

For each chain CSV in
  results_with_noise/<DATASET>/cells/<cell>/raw/chain_history_<METHOD>_p<NOISE>_seed<SEED>.csv

extract first-hit oracle = first row's cum_oracle_total where is_solution=true
(equivalent to awk -F, '$5=="true" {print $9; exit}'). If no such row exists,
the chain never hit a marked state -> first_hit = NaN.

Outputs:
  1. <out_dir>/noise_first_hit_per_chain.csv -- one row per chain
       columns: dataset, cell_id, method, noise_p, seed, first_hit_oracle, hit (0/1)
  2. stdout: aggregate coverage breakdown
       overall: total chains, # hit, # no-hit
       per (dataset, method, noise) breakdown
"""

import argparse
import csv
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# BLAS thread guard (no numpy here, but keep convention for any future import)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

CHAIN_RE = re.compile(
    r"^chain_history_(?P<method>.+?)_p(?P<noise>[0-9eE+\-.]+)_seed(?P<seed>\d+)\.csv$"
)


def first_hit_from_csv(path: Path):
    """Return first-hit cum_oracle_total or None.

    Stream the file line by line; stop at the first is_solution=true row.
    Schema: seed,step,z,E_z,is_solution,cum_oracle_counting,cum_oracle_grover,cum_oracle_classical,cum_oracle_total
    """
    try:
        with path.open("r") as f:
            f.readline()  # header
            for line in f:
                # cheap fast-path: only is_solution=true rows contain ",true,"
                if ",true," not in line:
                    continue
                parts = line.rstrip("\n").split(",")
                if len(parts) < 9:
                    continue
                if parts[4] == "true":
                    try:
                        return float(parts[8])
                    except ValueError:
                        return None
    except (OSError, FileNotFoundError):
        return None
    return None


def process_chain(args):
    dataset, cell_id, csv_path = args
    name = csv_path.name
    m = CHAIN_RE.match(name)
    if not m:
        return None
    method = m.group("method")
    noise = m.group("noise")
    seed = int(m.group("seed"))
    fh = first_hit_from_csv(csv_path)
    return (dataset, cell_id, method, noise, seed, fh)


def collect_chain_paths(root: Path):
    items = []
    for ds_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        cells_dir = ds_dir / "cells"
        if not cells_dir.is_dir():
            continue
        for cell in sorted(cells_dir.iterdir()):
            raw = cell / "raw"
            if not raw.is_dir():
                continue
            for csv_path in sorted(raw.glob("chain_history_*.csv")):
                items.append((ds_dir.name, cell.name, csv_path))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="results_with_noise root dir")
    ap.add_argument("--out-dir", required=True, help="output dir for CSV + summary")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("QADV_WORKERS", "4")))
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers / QADV_WORKERS must be at least 1")

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[scan] root: {root}")
    chains = collect_chain_paths(root)
    n_total = len(chains)
    print(f"[scan] found {n_total} chain CSVs")
    if n_total == 0:
        sys.exit(1)

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(process_chain, c) for c in chains]
        done = 0
        for fut in as_completed(futures):
            r = fut.result()
            if r is None:
                continue
            rows.append(r)
            done += 1
            if done % 5000 == 0:
                print(f"[scan] {done}/{n_total}")

    # Sort for reproducibility
    rows.sort(key=lambda r: (r[0], r[1], r[2], r[3], r[4]))

    out_csv = out_dir / "noise_first_hit_per_chain.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "cell_id", "method", "noise_p", "seed",
                    "first_hit_oracle", "hit"])
        for ds, cid, mth, nz, sd, fh in rows:
            hit = 0 if fh is None else 1
            w.writerow([ds, cid, mth, nz, sd, "" if fh is None else fh, hit])
    print(f"[scan] wrote {out_csv} ({len(rows)} rows)")

    # Aggregate summaries
    n_hit = sum(1 for r in rows if r[5] is not None)
    n_miss = len(rows) - n_hit
    print()
    print("=" * 70)
    print(f"OVERALL: total={len(rows)}  hit={n_hit}  miss={n_miss}  "
          f"miss_rate={n_miss / max(1, len(rows)):.3%}")
    print("=" * 70)
    print()

    # Per (dataset, method, noise) breakdown
    from collections import defaultdict
    bucket_total = defaultdict(int)
    bucket_hit = defaultdict(int)
    for ds, cid, mth, nz, sd, fh in rows:
        key = (ds, mth, nz)
        bucket_total[key] += 1
        if fh is not None:
            bucket_hit[key] += 1

    print(f"{'dataset':<32} {'method':<18} {'noise':<8} {'total':>6} {'hit':>6} {'miss':>6} {'miss%':>7}")
    print("-" * 90)
    for key in sorted(bucket_total):
        ds, mth, nz = key
        tot = bucket_total[key]
        h = bucket_hit[key]
        m = tot - h
        print(f"{ds:<32} {mth:<18} {nz:<8} {tot:>6} {h:>6} {m:>6} {m / max(1, tot):>6.1%}")

    # Per dataset rollup
    print()
    print("Per-dataset rollup:")
    print(f"{'dataset':<32} {'total':>6} {'hit':>6} {'miss':>6} {'miss%':>7}")
    print("-" * 70)
    ds_total = defaultdict(int)
    ds_hit = defaultdict(int)
    for (ds, mth, nz), tot in bucket_total.items():
        ds_total[ds] += tot
        ds_hit[ds] += bucket_hit[(ds, mth, nz)]
    for ds in sorted(ds_total):
        tot = ds_total[ds]
        h = ds_hit[ds]
        m = tot - h
        print(f"{ds:<32} {tot:>6} {h:>6} {m:>6} {m / max(1, tot):>6.1%}")


if __name__ == "__main__":
    main()
