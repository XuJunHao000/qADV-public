"""Paper-quality main figure for CIFAR-10 attack-then-defend experiment.

Two panels (side-by-side), reading from data_closed_loop_cifar.csv:
  (a) Adversarial examples found vs attack budget T  [log-log]
       — shows vanilla_Grover crashing to 0 at T<150 due to counting overhead
  (b) Robust accuracy after adversarial fine-tuning vs T  [log-x]
       — main metric; baseline + anchor-only horizontal references

Both panels share x-axis (T = 100, 200, 400, 1000).
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = ["vanilla_Grover", "GAS-BBHT", "Sparse-RS"]
LABEL = {
    "vanilla_Grover": r"vanilla Grover (fixed $k^*$)",
    "GAS-BBHT": "GAS-BBHT (adaptive)",
    "Sparse-RS": "Sparse-RS (classical SOTA)",
}
COLOR = {"vanilla_Grover": "#2ca02c", "GAS-BBHT": "#d62728", "Sparse-RS": "#1f77b4"}
MARKER = {"vanilla_Grover": "o", "GAS-BBHT": "s", "Sparse-RS": "^"}


def load_csv(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data_closed_loop_cifar.csv")
    ap.add_argument("--out-png", default="figure_closed_loop_cifar.png")
    ap.add_argument("--out-pdf", default="figure_closed_loop_cifar.pdf")
    args = ap.parse_args()

    rows = load_csv(args.csv)
    base = next(r for r in rows if r["method"] == "baseline_no_train")
    anchor = next(r for r in rows if r["method"] == "anchor_only")
    base_out = float(base["robust_out"])
    anchor_out = float(anchor["robust_out"])

    by_method = {m: [r for r in rows if r["method"] == m] for m in METHODS}

    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # --- Panel (a): n_adv vs T (log-log) ---
    for method in METHODS:
        Ts = [int(r["T"]) for r in by_method[method]]
        ns = [int(r["n_adv"]) for r in by_method[method]]
        # vanilla_Grover@T=100 has n_adv=0; can't log-plot 0, mark separately
        Ts_pos = [T for T, n in zip(Ts, ns) if n > 0]
        ns_pos = [n for n in ns if n > 0]
        ax1.plot(Ts_pos, ns_pos, color=COLOR[method], marker=MARKER[method],
                  linewidth=2, markersize=7, label=LABEL[method])
        # Mark zero-sample points explicitly at the bottom
        Ts_zero = [T for T, n in zip(Ts, ns) if n == 0]
        if Ts_zero:
            ax1.scatter(Ts_zero, [0.5] * len(Ts_zero),
                         color=COLOR[method], marker="x", s=80, zorder=5)
            for T in Ts_zero:
                ax1.annotate("0 samples\n(counting overhead\n$> T$)", xy=(T, 0.5),
                              xytext=(135, 8), fontsize=8,
                              color=COLOR[method], fontweight="bold",
                              ha="left",
                              arrowprops=dict(arrowstyle="->", color=COLOR[method], lw=1))
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks([100, 200, 400, 1000])
    ax1.set_xticklabels(["100", "200", "400", "1000"])
    ax1.set_xlabel(r"Attack budget $T$ (oracle queries per image)")
    ax1.set_ylabel(r"Adversarial examples found")
    ax1.set_title(r"(a) Attack yield: examples discovered within budget $T$")
    ax1.grid(True, which="both", linestyle=":", alpha=0.4)
    ax1.set_ylim(0.3, 1.5e4)
    ax1.legend(loc="upper left", framealpha=0.95, fontsize=8)

    # --- Panel (b): out_sample robust_acc vs T ---
    ax2.axhline(base_out, ls="--", color="#888", lw=1.2)
    ax2.axhline(anchor_out, ls=":", color="#444", lw=1.2)
    # Inline labels for the two reference lines (cleaner than legend)
    ax2.text(1050, base_out + 0.001, f"baseline (no train) = {base_out:.3f}",
              fontsize=8, color="#666", ha="right", va="bottom")
    ax2.text(1050, anchor_out - 0.0035, f"anchor-only = {anchor_out:.3f}",
              fontsize=8, color="#444", ha="right", va="top")
    for method in METHODS:
        Ts = [int(r["T"]) for r in by_method[method]]
        ros = [float(r["robust_out"]) for r in by_method[method]]
        ax2.plot(Ts, ros, color=COLOR[method], marker=MARKER[method],
                  linewidth=2, markersize=7, label=LABEL[method])
    # Highlight Grover@T=100 = anchor-only
    ax2.annotate(r"Grover@$T{=}100$ has 0 adv samples" + "\n" + r"$\Rightarrow$ collapses to anchor-only",
                  xy=(100, anchor_out), xytext=(140, 0.690),
                  fontsize=8, color=COLOR["vanilla_Grover"], fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=COLOR["vanilla_Grover"], lw=1))
    ax2.set_xscale("log")
    ax2.set_xticks([100, 200, 400, 1000])
    ax2.set_xticklabels(["100", "200", "400", "1000"])
    ax2.set_xlabel(r"Attack budget $T$ used for collecting training examples")
    ax2.set_ylabel(r"Robust accuracy")
    ax2.set_title(r"(b) Robustness after adversarial fine-tuning (random 1-pixel attack)")
    ax2.grid(True, which="both", linestyle=":", alpha=0.4)
    ax2.set_ylim(0.683, 0.775)
    ax2.legend(loc="upper left", framealpha=0.95, fontsize=8)

    fig.suptitle("CIFAR-10: attack-then-defend pipeline — adversarial examples found by attacker $\\to$ robustness gained by defender",
                  fontsize=12, y=1.00)
    fig.tight_layout()
    fig.savefig(args.out_png, dpi=200, bbox_inches="tight")
    fig.savefig(args.out_pdf, bbox_inches="tight")
    print(f"[plot] wrote {args.out_png} + {args.out_pdf}")


if __name__ == "__main__":
    main()
