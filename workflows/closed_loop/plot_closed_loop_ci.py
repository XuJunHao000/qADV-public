#!/usr/bin/env python3
"""Closed-loop CIFAR-10 figure WITH error bars (multi-seed CI). Paper style + errorbars."""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STYLE = {
    "vanilla_Grover": dict(color="#2ca02c", marker="o", label="vanilla Grover (fixed $k^*$)"),
    "GAS-BBHT":       dict(color="#d62728", marker="s", label="GAS-BBHT (adaptive)"),
    "Sparse-RS":      dict(color="#1f77b4", marker="^", label="Sparse-RS (classical SOTA)"),
}
ORDER = ["vanilla_Grover", "GAS-BBHT", "Sparse-RS"]

def load(p):
    rows = defaultdict(dict)
    with open(p) as f:
        for row in csv.DictReader(f):
            if row["method"] in ORDER:
                rows[row["method"]][int(row["T"])] = row
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--out-png", required=True)
    ap.add_argument("--out-pdf", required=True)
    a = ap.parse_args()
    rows = load(a.csv)
    refs = json.load(open(a.refs))
    baseline = float(refs["baseline_no_train"]); anchor = float(refs["anchor_only"])
    n_seeds = refs.get("n_seeds", "?")
    T = [100, 200, 400, 1000]
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(14, 5.2))
    for m in ORDER:
        s = STYLE[m]
        mean = [float(rows[m][t]["n_adv_mean"]) for t in T]
        ci = [float(rows[m][t]["n_adv_ci"]) for t in T]
        yp = [y if y > 0 else float("nan") for y in mean]
        ep = [c if y > 0 else float("nan") for y, c in zip(mean, ci)]
        axa.errorbar(T, yp, yerr=ep, **s, markersize=9, linewidth=2, capsize=4, elinewidth=1.5)
        for t, y in zip(T, mean):
            if y == 0:
                axa.scatter([t], [0.5], marker="x", color=s["color"], s=90, zorder=5, linewidths=2.5)
    axa.annotate("0 samples\n(counting overhead\n$> T$)", xy=(100, 0.55), xytext=(150, 6),
                 fontsize=10, color="#2ca02c", ha="left", arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.5))
    axa.set_xscale("log"); axa.set_yscale("log"); axa.set_xticks(T); axa.set_xticklabels([str(t) for t in T])
    axa.set_xlabel("Attack budget $T$ (oracle queries per image)", fontsize=12)
    axa.set_ylabel("Adversarial examples found", fontsize=12)
    axa.set_title("(a) Attack yield: examples discovered within budget $T$", fontsize=13)
    axa.grid(True, which="both", alpha=0.3); axa.legend(fontsize=11, loc="upper left")
    for m in ORDER:
        s = STYLE[m]
        mean = [float(rows[m][t]["robust_out_mean"]) for t in T]
        ci = [float(rows[m][t]["robust_out_ci"]) for t in T]
        axb.errorbar(T, mean, yerr=ci, **s, markersize=9, linewidth=2, capsize=4, elinewidth=1.5)
    axb.axhline(baseline, ls="--", color="gray", lw=1.5, label=f"baseline (no train) = {baseline:.3f}")
    axb.axhline(anchor, ls=":", color="gray", lw=1.5, label=f"anchor-only = {anchor:.3f}")
    axb.annotate("Grover@$T=100$ has 0 adv samples\n$\\Rightarrow$ collapses to anchor-only",
                 xy=(100, anchor), xytext=(150, 0.693), fontsize=10, color="#2ca02c", ha="left",
                 arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.5))
    axb.set_xscale("log"); axb.set_xticks(T); axb.set_xticklabels([str(t) for t in T])
    axb.set_xlabel("Attack budget $T$ used for collecting training examples", fontsize=12)
    axb.set_ylabel("Robust accuracy", fontsize=12)
    axb.set_title("(b) Robustness after adversarial fine-tuning (random 1-pixel attack)", fontsize=13)
    axb.grid(True, alpha=0.3); axb.legend(fontsize=11, loc="lower right")
    fig.suptitle(f"CIFAR-10: attack-then-defend pipeline (mean $\\pm$ 95% CI, $n$={n_seeds} seeds)", fontsize=15, y=1.00)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(a.out_png, dpi=140, bbox_inches="tight"); fig.savefig(a.out_pdf, bbox_inches="tight")
    plt.close(fig)
    print("[plot] done")

if __name__ == "__main__":
    main()
