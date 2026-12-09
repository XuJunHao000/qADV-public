"""NeurIPS submission-grade 2x2 panel: per-cell speed-up ratio scatter,
pure data with only a y=1 tie line (no theoretical reference curves).

Rationale: the y axis is the ratio of two empirical statistics
  R_emp = T_SR_emp / T_quantum_emp
where both numerator and denominator carry per-image variance, so any
"bound on R_emp" derived from analytical bounds on each method is
not a true bound. Theoretical analysis (Lemma 1, Theorems 1-3, Appendix
A.5) is presented in main_v2.tex figure 1 on the raw oracle-count axis,
where bounds are well-defined. This figure shows only the empirical
distribution.

Excludes UCI-Gray1-3pixel (CLAUDE.md TOP Red Line #3, 2026-05-02).
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"

import csv
import math
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

mpl.rcParams.update({
    "font.family":      "serif",
    "font.serif":       ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size":        9,
    "axes.labelsize":   9.5,
    "axes.titlesize":   10,
    "xtick.labelsize":  8,
    "ytick.labelsize":  8,
    "legend.fontsize":  8,
    "figure.dpi":       200,
    "savefig.dpi":      300,
    "axes.linewidth":   0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size":  3.0,
    "ytick.major.size":  3.0,
})

from _paths import PLOT_OUT, DATA_ROOT
FH_OUT = PLOT_OUT
PH_OUT = PLOT_OUT
FH_CSV = DATA_ROOT / "cell_first_hit.csv"
PH_CSV = DATA_ROOT / "cell_post_hit_t2_minus_t1.csv"

# Same N2COLOR palette as the no-ref version of this figure.
N2COLOR = {
    7:  "#5dc863",
    9:  "#1f9e89",
    13: "#287d8e",
    15: "#3e4989",
    19: "#440154",
}
DATASETS = [
    ("UCI-Gray1-1pixel",            "UCI digits (n=7)",                 7,  "o"),
    ("USPS-Gray1-1pixel",           "USPS digits (n=9)",                9,  "^"),
    ("CIFAR10-RGB111-M1-1pixel",    "CIFAR-10 ResNet-20 vanilla (n=13)",13, "s"),
    ("CIFAR10-RGB111-M2-1pixel",    "CIFAR-10 WRN adv-trained (n=13)",  13, "p"),
    ("Tiny-RGB111-M4-1pixel",       "Tiny-ImageNet ResNet-50 (n=15)",   15, "D"),
    ("ImageNet-RGB111-M5-1pixel",   "ImageNet ResNet-50 (n=19)",        19, "*"),
    ("ImageNet-RGB111-M6-1pixel",   "ImageNet adv-trained (n=19)",      19, "X"),
    ("ImageNet-RGB111-M7-1pixel",   "ImageNet ViT-B/16 (n=19)",         19, "v"),
]
DS2LABEL  = {ds: lab for ds, lab, _, _ in DATASETS}
DS2COLOR  = {ds: N2COLOR[n] for ds, _, n, _ in DATASETS}
DS2MARKER = {ds: m   for ds, _, _, m in DATASETS}
KEEP = set(DS2LABEL)

N_VALUES = [7, 9, 13, 15, 19]

# Reference curve colour: dark grey so it sits visibly on top of the
# n-coloured scatter cloud without being mistaken for any data marker.
REF_COLOR_GREY = "#444444"


def load(path, value_col, n_col):
    by_cell = {}
    with open(path) as f:
        for d in csv.DictReader(f):
            ds = d["dataset"]
            if ds not in KEEP:
                continue
            key = (ds, d["cell_id"])
            n = int(d[n_col])
            try:
                mean = float(d[value_col])
            except ValueError:
                mean = float("nan")
            if key not in by_cell:
                by_cell[key] = {"rho": float(d["rho"]), "methods": {}}
            by_cell[key]["methods"][d["method"]] = (mean, n)
    return by_cell


def ratios(by_cell, num_method, den_method):
    out = defaultdict(list)
    for (ds, _cid), e in by_cell.items():
        mn = e["methods"]
        if num_method not in mn or den_method not in mn:
            continue
        nm, nn = mn[num_method]
        dm, dn = mn[den_method]
        if nn == 0 or dn == 0:
            continue
        if not (math.isfinite(nm) and math.isfinite(dm)):
            continue
        if nm <= 0 or dm <= 0:
            continue
        out[ds].append((e["rho"], nm / dm))
    return out


def main():
    PLOT_OUT.mkdir(parents=True, exist_ok=True)
    fh_cells = load(FH_CSV, "mean_first_hit", "n_seeds_with_hit")
    ph_cells = load(PH_CSV, "mean_delta",     "n_seeds_with_delta")

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.0),
                             sharex=True, sharey=True)

    panel_grid = [
        # (row, col, by_cell, num, den, col_title, row_label, mode)
        (0, 0, fh_cells, "Sparse-RS", "GAS-BBHT",       "vs GAS-BBHT (proposed)", "first attack",            "vs_gas"),
        (0, 1, fh_cells, "Sparse-RS", "vanilla_Grover", "vs vanilla Grover",      None,                      "vs_grover_first"),
        (1, 0, ph_cells, "Sparse-RS", "GAS-BBHT",       None,                     "second distinct attack",  "vs_gas"),
        (1, 1, ph_cells, "Sparse-RS", "vanilla_Grover", None,                     None,                      "vs_grover_post"),
    ]

    handles_for_legend = {}
    all_x = []
    all_y = []


    for r, c, bc, num, den, col_title, row_label, mode in panel_grid:
        ax = axes[r, c]

        # Data scatter
        per_ds = ratios(bc, num, den)
        for ds, _, _, _ in DATASETS:
            pts = per_ds.get(ds, [])
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            all_x += xs
            all_y += ys
            mk = DS2MARKER[ds]
            s_for_marker = 30 if mk == "*" else 22
            sc = ax.scatter(xs, ys, s=s_for_marker, alpha=0.78,
                            color=DS2COLOR[ds], marker=mk,
                            edgecolor="white", linewidth=0.45, zorder=2)
            handles_for_legend.setdefault(ds, sc)

        # Tie line at y=1 only (no theoretical reference curves)
        ax.axhline(1.0, color="black", lw=0.9, ls="--", alpha=0.7, zorder=1)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25, linewidth=0.5)
        if col_title is not None:
            ax.set_title(col_title, pad=4)

    for c in (0, 1):
        axes[1, c].set_xlabel(r"solution density $\rho = M / 2^n$")

    axes[0, 0].set_ylabel(
        "first attack\n\nSparse-RS oracle cost\n÷ quantum oracle cost"
    )
    axes[1, 0].set_ylabel(
        "second distinct attack\n\nSparse-RS extra oracle cost\n÷ quantum extra oracle cost"
    )

    if all_x:
        ax_xmin = min(all_x) / 3.0
        ax_xmax = max(all_x) * 3.0
        for r in (0, 1):
            for c in (0, 1):
                axes[r, c].set_xlim(ax_xmin, ax_xmax)

    # Direction note in top-left only
    axes[0, 0].text(
        0.02, 0.04,
        "above dashed line: quantum is faster than Sparse-RS",
        transform=axes[0, 0].transAxes, fontsize=7.0, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor="#888888", linewidth=0.5, alpha=0.85),
    )

    # ----- Single bottom legend: datasets only.
    # Reference curves are described by the per-panel inline legends above.
    legend_handles = [handles_for_legend[ds] for ds, _, _, _ in DATASETS
                      if ds in handles_for_legend]
    legend_labels  = [DS2LABEL[ds] for ds, _, _, _ in DATASETS
                      if ds in handles_for_legend]
    fig.legend(legend_handles, legend_labels, loc="lower center",
               bbox_to_anchor=(0.5, 0.005), ncol=4, frameon=False,
               fontsize=7.5, columnspacing=1.0, handlelength=1.0,
               handletextpad=0.35, labelspacing=0.2, scatterpoints=1,
               borderpad=0.0, borderaxespad=0.0)

    fig.tight_layout(rect=(0, 0.055, 1, 1))
    fig.subplots_adjust(bottom=0.13)

    out_name = "panel_AF_scatter_singlepix_2x2_clean_neurips"
    for outdir in (FH_OUT, PH_OUT):
        pdf = outdir / f"{out_name}.pdf"
        png = outdir / f"{out_name}.png"
        fig.savefig(pdf, bbox_inches="tight")
        fig.savefig(png, dpi=300, bbox_inches="tight")
        print(f"saved: {pdf}")
        print(f"saved: {png}")


if __name__ == "__main__":
    main()
