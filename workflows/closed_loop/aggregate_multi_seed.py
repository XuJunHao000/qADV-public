"""Aggregate 5 seeds (locked seed-1 + new seeds 2-5) into per-(method,T) mean ± 95% CI.

seed-1 metrics come from the locked flat CSV (data_closed_loop_cifar.csv).
seeds 2-5 metrics come from each eval json (robust_acc_cifar_seed{k}.json) + each bundle
(cifar_m1_seed{k}.json, for n_adv). n_adv is recomputed from bundle by the o<=T filter,
identical to how the locked CSV's n_adv was produced.

95% CI uses the small-sample t factor (n=5 -> df=4 -> t=2.776). Pass --ci-method normal
to use 1.96*SEM instead (to match the paper's other figures).
"""
import argparse
import csv
import json
import math
from pathlib import Path

METHODS = ["vanilla_Grover", "GAS-BBHT", "Sparse-RS"]
T_GRID = [100, 200, 400, 1000]
T_T975 = {1: float("nan"), 2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571,
          7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}  # t_{0.975, df=n-1}


def nadv_from_bundle(bundle, method, T):
    total = 0
    for ds in bundle["datasets"].values():
        for cell, zo in ds["groups"].get(method, {}).items():
            total += sum(1 for (z, o) in zo if o <= T)
    return total


def mean_ci(vals, method_ci):
    n = len(vals)
    m = sum(vals) / n
    if n < 2:
        return m, 0.0
    var = sum((v - m) ** 2 for v in vals) / (n - 1)
    sem = math.sqrt(var) / math.sqrt(n)
    factor = 1.96 if method_ci == "normal" else T_T975.get(n, 1.96)
    return m, factor * sem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed1-csv", required=True, help="locked data_closed_loop_cifar.csv")
    ap.add_argument("--new-eval-jsons", nargs="+", required=True,
                    help="robust_acc_cifar_seed{2..5}.json")
    ap.add_argument("--new-bundles", nargs="+", required=True,
                    help="cifar_m1_seed{2..5}.json (same order as eval jsons)")
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--ci-method", choices=["t", "normal"], default="t")
    args = ap.parse_args()

    if len(args.new_eval_jsons) != len(args.new_bundles):
        raise SystemExit("new-eval-jsons and new-bundles must be same length/order")

    # --- collect per-(method,T) lists across seeds ---
    data = {(m, T): {"n_adv": [], "robust_out": [], "robust_in": [], "clean": []}
            for m in METHODS for T in T_GRID}
    refs = {}

    # seed-1 from locked CSV
    with open(args.seed1_csv) as f:
        for row in csv.DictReader(f):
            m, T = row["method"], row["T"]
            if m in ("baseline_no_train", "anchor_only"):
                refs[m] = float(row["robust_out"])
                continue
            if m in METHODS and T not in ("", None):
                key = (m, int(T))
                data[key]["n_adv"].append(int(row["n_adv"]))
                data[key]["robust_out"].append(float(row["robust_out"]))
                data[key]["robust_in"].append(float(row["robust_in"]))
                data[key]["clean"].append(float(row["clean_acc"]))

    # seeds 2-5
    for eval_path, bundle_path in zip(args.new_eval_jsons, args.new_bundles):
        with open(eval_path) as f:
            ev = json.load(f)["results"]
        with open(bundle_path) as f:
            bundle = json.load(f)
        for m in METHODS:
            for T in T_GRID:
                label = f"{m}__T{T}"
                if label not in ev:
                    raise SystemExit(f"{eval_path}: missing label {label}")
                data[(m, T)]["robust_out"].append(float(ev[label]["out_sample"]["robust_acc"]))
                data[(m, T)]["robust_in"].append(float(ev[label]["in_sample"]["robust_acc"]))
                data[(m, T)]["clean"].append(float(ev[label]["clean_acc"]["acc"]))
                data[(m, T)]["n_adv"].append(nadv_from_bundle(bundle, m, T))

    # --- write aggregate CSV ---
    n_seeds = 1 + len(args.new_eval_jsons)
    fields = ["method", "T", "n_seeds",
              "n_adv_mean", "n_adv_ci", "robust_out_mean", "robust_out_ci",
              "robust_in_mean", "robust_in_ci", "clean_mean"]
    fields += [f"robust_out_s{i+1}" for i in range(n_seeds)]
    fields += [f"n_adv_s{i+1}" for i in range(n_seeds)]
    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for m in METHODS:
            for T in T_GRID:
                d = data[(m, T)]
                nm, nci = mean_ci(d["n_adv"], args.ci_method)
                rom, roci = mean_ci(d["robust_out"], args.ci_method)
                rim, rici = mean_ci(d["robust_in"], args.ci_method)
                cm, _ = mean_ci(d["clean"], args.ci_method)
                row = [m, T, len(d["robust_out"]),
                       f"{nm:.2f}", f"{nci:.2f}", f"{rom:.5f}", f"{roci:.5f}",
                       f"{rim:.5f}", f"{rici:.5f}", f"{cm:.5f}"]
                row += [f"{v:.5f}" for v in d["robust_out"]]
                row += [str(v) for v in d["n_adv"]]
                w.writerow(row)
    # refs footer as a comment file
    with open(Path(args.out_csv).with_suffix(".refs.json"), "w") as f:
        json.dump({"baseline_no_train": refs.get("baseline_no_train"),
                   "anchor_only": refs.get("anchor_only"),
                   "n_seeds": n_seeds, "ci_method": args.ci_method}, f, indent=2)
    print(f"[agg] wrote {args.out_csv} (n_seeds={n_seeds}, ci={args.ci_method})")
    print(f"[agg] refs: baseline={refs.get('baseline_no_train')} anchor={refs.get('anchor_only')}")


if __name__ == "__main__":
    main()
