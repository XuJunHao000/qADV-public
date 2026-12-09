"""Summarize finite-budget attack chains, including unsuccessful runs.

This utility reports E[min(H, B)], not the mean conditional on success.
It rejects incomplete failure traces instead of treating them as failures.
Only complete runs from a common experimental configuration should be combined.
"""
import argparse
import csv
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

COUNTERS = ("cum_oracle_counting", "cum_oracle_grover", "cum_oracle_classical")
REQUIRED = {"seed", "step", "z", "E_z", "is_solution", "cum_oracle_total", *COUNTERS}
NAME = re.compile(r"chain_history_(?P<method>.+?)(?:_p(?P<noise>[0-9.eE+-]+))?_seed(?P<seed>\d+)\.csv$")

def read_chain(path):
    path = Path(path)
    match = NAME.fullmatch(path.name)
    if not match:
        raise ValueError(f"Unrecognized chain filename: {path}")
    if path.parent.name != "raw":
        raise ValueError(f"Expected cells/<cell>/raw/<chain.csv>: {path}")
    first_hit, last_total, last_step, rows = None, -1, -1, 0
    previous = [0, 0, 0]
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not REQUIRED.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing required columns: {path}")
        for row in reader:
            rows += 1
            values = [int(row[name]) for name in COUNTERS]
            total, step = int(row["cum_oracle_total"]), int(row["step"])
            if any(v < p for v, p in zip(values, previous)) or total < last_total:
                raise ValueError(f"Non-monotone query counters: {path}:{rows + 1}")
            if sum(values) != total or any(v < 0 for v in values):
                raise ValueError(f"Inconsistent query counters: {path}:{rows + 1}")
            if step <= last_step or int(row["seed"]) != int(match["seed"]):
                raise ValueError(f"Inconsistent step/seed: {path}:{rows + 1}")
            flag = row["is_solution"].lower()
            if flag not in ("true", "false"):
                raise ValueError(f"Invalid is_solution flag: {path}:{rows + 1}")
            energy, state = float(row["E_z"]), int(row["z"])
            if state == -1:
                if flag != "false" or step != 0 or not math.isnan(energy):
                    raise ValueError(f"Invalid counting-only record: {path}:{rows + 1}")
            elif state < 0 or not math.isfinite(energy) or (flag == "true") != (energy <= 0):
                raise ValueError(f"Invalid state/energy/success record: {path}:{rows + 1}")
            if flag == "true" and first_hit is None:
                first_hit = total
            previous, last_total, last_step = values, total, step
    if not rows:
        raise ValueError(f"Empty trace; completion cannot be inferred: {path}")
    return dict(cell=path.parent.parent.name, method=match["method"],
                noise=float(match["noise"] or 0), seed=int(match["seed"]),
                first_hit=first_hit, last_total=last_total, path=str(path))

def score(chain, budget):
    if budget <= 0:
        raise ValueError("Budgets must be positive")
    hit = chain["first_hit"]
    success = hit is not None and hit <= budget
    if not success and chain["last_total"] < budget:
        raise ValueError(f"Insufficient follow-up for budget {budget}: {chain['path']}")
    return int(success), hit if success else budget

def summarize(paths, budgets, expected_seeds=None):
    if not paths:
        raise ValueError("No chain CSV files found")
    groups, seen = defaultdict(list), set()
    for path in sorted(paths):
        chain = read_chain(path)
        key = (chain["cell"], chain["method"], chain["noise"])
        identity = (*key, chain["seed"])
        if identity in seen:
            raise ValueError(f"Duplicate chain identity: {identity}")
        seen.add(identity)
        groups[key].append(chain)
    by_cell = []
    for (cell, method, noise), chains in sorted(groups.items()):
        if expected_seeds is not None and len(chains) != expected_seeds:
            raise ValueError(f"Expected {expected_seeds} seeds for {(cell, method, noise)}, found {len(chains)}")
        for budget in budgets:
            values = [score(chain, budget) for chain in chains]
            by_cell.append(dict(cell=cell, method=method, noise=noise, budget=budget,
                                n_chains=len(values), n_success=sum(v[0] for v in values),
                                asr=statistics.mean(v[0] for v in values),
                                restricted_mean_queries=statistics.mean(v[1] for v in values)))
    overall_groups = defaultdict(list)
    for row in by_cell:
        overall_groups[(row["method"], row["noise"], row["budget"])].append(row)
    overall = []
    for (method, noise, budget), rows in sorted(overall_groups.items()):
        overall.append(dict(method=method, noise=noise, budget=budget, n_cells=len(rows),
                            n_chains=sum(r["n_chains"] for r in rows),
                            asr=statistics.mean(r["asr"] for r in rows),
                            restricted_mean_queries=statistics.mean(r["restricted_mean_queries"] for r in rows)))
    return by_cell, overall

def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--budgets", default="100", help="Comma-separated integer query budgets")
    parser.add_argument("--expected-seeds", type=int)
    args = parser.parse_args()
    budgets = sorted(set(int(x) for x in args.budgets.split(",")))
    if not budgets or min(budgets) <= 0:
        parser.error("budgets must be positive")
    if args.expected_seeds is not None and args.expected_seeds <= 0:
        parser.error("expected-seeds must be positive")
    paths = list(args.results_dir.glob("cells/*/raw/chain_history_*.csv"))
    by_cell, overall = summarize(paths, budgets, args.expected_seeds)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "first_hit_by_cell.csv", by_cell)
    write_csv(args.output_dir / "first_hit_overall.csv", overall)
    print(f"Summarized {len(paths)} chains; outputs in {args.output_dir}")
    for row in overall:
        print(f"{row['method']} p={row['noise']:g} B={row['budget']}: "
              f"ASR={row['asr']:.4f}, restricted mean={row['restricted_mean_queries']:.4f}")

if __name__ == "__main__":
    main()
