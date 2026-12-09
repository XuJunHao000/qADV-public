#!/usr/bin/env python3
"""NeurIPS submission-grade 1x2 panel:
   left  = ImageNet (256x256 RGB, single-pixel)   n=19
   right = CIFAR-10 (32x32 RGB, two-pixel)        n=23

Data source: results_first_post_hit/ chain CSVs (first is_solution=true row's
cum_oracle_total -> per-seed first-hit oracle).
Ground-truth rho: landscape_stats/per_image/<dataset>_imgNNNN.json `rho`.

Reference curves (chain-runner-faithful):
  - 1/rho            : uniform random search reference
  - sqrt(N) + pi^2/(2*sqrt(rho)) : Grover dead zone (counting overhead)
  - 6/sqrt(rho)      : GAS-BBHT theoretical upper bound (Boyer 1998 Thm 3)

Output: explore_first_hit/panel_first_hit_neurips.{pdf,png}
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"

import json
import math
import re
import subprocess
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt

# ----------------- NeurIPS-style typography -----------------
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
})

from _paths import RESULTS_ROOT, LANDSCAPE_STATS, PLOT_OUT
ROOT  = RESULTS_ROOT
STATS = LANDSCAPE_STATS
OUT   = PLOT_OUT
OUT.mkdir(parents=True, exist_ok=True)
CELL_IMG_RE = re.compile(r"img(\d+)")

PANELS = [
    {"dataset_dir": "ImageNet-RGB111-M5-1pixel",
     "n_qubits":   19,
     "title":      "ImageNet (256$\\times$256 RGB, single-pixel attack)\nattack target: ResNet-50, $n=19$ qubits"},
    {"dataset_dir": "CIFAR10-RGB111-2pixCorr-M1-2pixel",
     "n_qubits":   23,
     "title":      "CIFAR-10 (32$\\times$32 RGB, two-pixel attack)\nattack target: ResNet-20, $n=23$ qubits"},
]

# (file_method_key,            legend_label,                     color,     marker)
METHODS = [
    ("Sparse-RS",      "Sparse-RS (classical SOTA)", "#1f77b4", "^"),
    ("GAS-BBHT",       "GAS (proposed)",             "#d62728", "s"),
    ("vanilla_Grover", "vanilla Grover",             "#2ca02c", "o"),
]

RHO_BINS = [
    ("[1e-7,1e-6)", 1e-7, 1e-6),
    ("[1e-6,1e-5)", 1e-6, 1e-5),
    ("[1e-5,1e-4)", 1e-5, 1e-4),
    ("[1e-4,1e-3)", 1e-4, 1e-3),
    ("[1e-3,1e-2)", 1e-3, 1e-2),
    ("[1e-2,1e-1)", 1e-2, 1e-1),
    ("[1e-1,1)",    1e-1, 1.0),
]


def get_rho(dataset_dir, cell_name):
    m = CELL_IMG_RE.search(cell_name)
    if not m:
        return None
    img_id = int(m.group(1))
    json_path = STATS / f"{dataset_dir}_img{img_id:04d}.json"
    if not json_path.exists():
        return None
    try:
        with open(json_path) as f:
            return float(json.load(f)["rho"])
    except Exception:
        return None


def first_hit_oracle(chain_csv):
    try:
        result = subprocess.run(
            ["awk", "-F", ",", '$5=="true" {print $9; exit}', str(chain_csv)],
            capture_output=True, text=True, timeout=15,
        )
        s = result.stdout.strip()
        return float(s) if s else None
    except Exception:
        return None


def cell_method_means(dataset_dir):
    cells_dir = ROOT / dataset_dir / "cells"
    out = {}
    for cd in sorted(cells_dir.glob("*")):
        if not cd.is_dir():
            continue
        rho = get_rho(dataset_dir, cd.name)
        if rho is None or rho <= 0:
            continue
        entry = {"rho": rho}
        for method, _, _, _ in METHODS:
            fhs = []
            for f in sorted((cd / "raw").glob(f"chain_history_{method}_seed*.csv")):
                v = first_hit_oracle(f)
                if v is not None:
                    fhs.append(v)
            entry[method] = float(np.mean(fhs)) if fhs else float("nan")
        out[cd.name] = entry
    return out


def bin_aggregate(cell_data):
    bin_counts = []
    bin_method = {}
    for label, lo, hi in RHO_BINS:
        bin_cells = [e for e in cell_data.values() if lo <= e["rho"] < hi]
        bin_counts.append((label, len(bin_cells)))
        for method, _, _, _ in METHODS:
            vals = [e[method] for e in bin_cells if not math.isnan(e[method])]
            if vals:
                mean = float(np.mean(vals))
                if len(vals) >= 2:
                    sem = float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
                    ci = 1.96 * sem
                else:
                    ci = 0.0
                bin_method[(label, method)] = (mean, ci, len(vals))
            else:
                bin_method[(label, method)] = (None, 0.0, 0)
    return bin_method, bin_counts


def main():
    bin_centers = [math.sqrt(lo * hi) for _, lo, hi in RHO_BINS]
    rho_grid = np.logspace(-7, 0, 400)

    # Two-panel, full NeurIPS textwidth (~6.8 inch is safe even for one-column LaTeX
    # since current NeurIPS uses single-column). Height tuned for log-y axis.
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6), sharey=False)
    handles_for_legend = {}

    for ax, panel in zip(axes, PANELS):
        ds = panel["dataset_dir"]
        n_q = panel["n_qubits"]

        cell_data = cell_method_means(ds)
        bin_method, bin_counts = bin_aggregate(cell_data)

        # ----- Reference curves -----
        N = 2 ** n_q
        T_dead = math.sqrt(N) + (math.pi ** 2 / 2) / np.sqrt(rho_grid)
        T_gas  = 6.0 / np.sqrt(rho_grid)
        T_uni  = 1.0 / rho_grid

        # Shaded dead zone (medium gray, reference region)
        ax.fill_between(rho_grid, 1.0, T_dead, color="#a5a5a5", alpha=0.55, zorder=0)

        h_dead, = ax.plot(rho_grid, T_dead, "--", color="#555555",
                          linewidth=1.3, alpha=0.85, zorder=2)
        handles_for_legend["Grover dead zone (counting overhead)"] = h_dead

        h_gas, = ax.plot(rho_grid, T_gas, "--", color="#d62728",
                         linewidth=1.3, alpha=0.9, zorder=2)
        handles_for_legend["GAS theoretical upper bound"] = h_gas

        h_uni, = ax.plot(rho_grid, T_uni, "--", color="#888888",
                         linewidth=0.9, alpha=0.55, zorder=2)
        handles_for_legend["uniform random search reference"] = h_uni

        # ----- Method curves (drawn on top) -----
        for method, label, color, marker in METHODS:
            xs, ys, errs = [], [], []
            for i, (lab, lo, hi) in enumerate(RHO_BINS):
                v, ci, _n = bin_method[(lab, method)]
                if v is not None:
                    xs.append(bin_centers[i]); ys.append(v); errs.append(ci)
            if xs:
                xs_a = np.array(xs); ys_a = np.array(ys); err_a = np.array(errs)
                err_lo = np.minimum(err_a, ys_a * 0.99)
                yerr = np.vstack([err_lo, err_a])
                err_container = ax.errorbar(xs_a, ys_a, yerr=yerr, fmt="-",
                                            color=color, marker=marker, markersize=5.5,
                                            markeredgewidth=0.6, markeredgecolor="white",
                                            linewidth=1.6, capsize=3, elinewidth=0.9,
                                            zorder=3)
                # store whole ErrorbarContainer so legend renders the error bar caps
                handles_for_legend[label] = err_container

        # ----- Dead-zone in-figure annotation -----
        ax.annotate(
            "Grover dead zone\n(vanilla Grover finds 0\nbefore counting completes)",
            xy=(1e-4, 1.4 * (math.sqrt(N) + (math.pi**2 / 2) / math.sqrt(1e-4) * 0.18)),
            xytext=(0.04, 0.10), textcoords="axes fraction",
            ha="left", va="bottom", fontsize=7,
            color="#444444", style="italic",
            bbox=dict(facecolor="white", edgecolor="#888888",
                      linewidth=0.6, alpha=0.9, boxstyle="round,pad=0.3"),
        )

        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"fraction of attack solutions in encoding space")
        ax.set_title(panel["title"], pad=4)
        ax.grid(True, which="both", alpha=0.25, linewidth=0.5)
        ax.set_xlim(1e-7, 1.0)

    axes[0].set_ylabel("average query count to find first attack")

    # ----- Shared legend at bottom -----
    legend_order = [
        "Sparse-RS (classical SOTA)",
        "GAS (proposed)",
        "vanilla Grover",
        "uniform random search reference",
        "Grover dead zone (counting overhead)",
        "GAS theoretical upper bound",
    ]
    handles = [handles_for_legend[k] for k in legend_order if k in handles_for_legend]
    labels  = [k for k in legend_order if k in handles_for_legend]
    fig.legend(handles, labels, loc="lower center",
               bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False,
               fontsize=8, columnspacing=1.5, handlelength=2.4)

    fig.tight_layout(rect=(0, 0.12, 1, 1))

    out_pdf = OUT / "panel_first_hit_neurips.pdf"
    out_png = OUT / "panel_first_hit_neurips.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"saved: {out_pdf}")
    print(f"saved: {out_png}")


if __name__ == "__main__":
    main()
