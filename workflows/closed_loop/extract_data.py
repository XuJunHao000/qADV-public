"""Extract closed-loop data from robust_acc_cifar.json + cifar_m1.json bundles
into a flat CSV. Save data before plotting; figures read the resulting CSV.
"""
import argparse
import csv
import json
from pathlib import Path


METHODS = ["vanilla_Grover", "GAS-BBHT", "Sparse-RS"]
T_GRID = [100, 200, 400, 1000]


def count_at_T(method_groups, T):
    return sum(
        sum(1 for (_, oracle) in items if oracle <= T)
        for items in method_groups.values()
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robust-acc-json", required=True)
    ap.add_argument("--samples-json", required=True)
    ap.add_argument("--out-csv", default="data_closed_loop_cifar.csv")
    args = ap.parse_args()

    with open(args.robust_acc_json) as f:
        d = json.load(f)
    with open(args.samples_json) as f:
        bundle = json.load(f)

    results = d["results"]
    ds = list(bundle["datasets"].keys())[0]
    groups = bundle["datasets"][ds]["groups"]

    base = results["__baseline__"]
    base_clean = base["clean_acc"]["acc"]
    base_in = base["in_sample"]["robust_acc"]
    base_out = base["out_sample"]["robust_acc"]
    # anchor-only control = vanilla_Grover@T100 (n_adv=0, trained 5 ep on 25K CIFAR train only)
    anchor = results["vanilla_Grover__T100"]
    anchor_clean = anchor["clean_acc"]["acc"]
    anchor_in = anchor["in_sample"]["robust_acc"]
    anchor_out = anchor["out_sample"]["robust_acc"]

    rows = []
    rows.append({
        "method": "baseline_no_train",
        "T": "",
        "n_adv": 0,
        "clean_acc": base_clean,
        "robust_in": base_in,
        "robust_out": base_out,
        "gain_out_vs_baseline": 0.0,
        "gain_out_vs_anchor": base_out - anchor_out,
    })
    rows.append({
        "method": "anchor_only",
        "T": "",
        "n_adv": 0,
        "clean_acc": anchor_clean,
        "robust_in": anchor_in,
        "robust_out": anchor_out,
        "gain_out_vs_baseline": anchor_out - base_out,
        "gain_out_vs_anchor": 0.0,
    })
    for method in METHODS:
        for T in T_GRID:
            n_adv = count_at_T(groups[method], T)
            key = f"{method}__T{T}"
            r = results.get(key, {})
            ca = r.get("clean_acc", {}).get("acc", float("nan"))
            ri = r.get("in_sample", {}).get("robust_acc", float("nan"))
            ro = r.get("out_sample", {}).get("robust_acc", float("nan"))
            rows.append({
                "method": method,
                "T": T,
                "n_adv": n_adv,
                "clean_acc": ca,
                "robust_in": ri,
                "robust_out": ro,
                "gain_out_vs_baseline": ro - base_out,
                "gain_out_vs_anchor": ro - anchor_out,
            })

    out_csv = Path(args.out_csv)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[extract] wrote {out_csv} ({len(rows)} rows)")
    for r in rows:
        print(f"  {r['method']:>20s} T={str(r['T']):>5s}: n_adv={r['n_adv']:>5}, "
              f"clean={r['clean_acc']:.4f}, in={r['robust_in']:.4f}, out={r['robust_out']:.4f}, "
              f"Δvs_anchor={r['gain_out_vs_anchor']:+.4f}")


if __name__ == "__main__":
    main()
