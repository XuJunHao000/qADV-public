"""Per-rho-bin cumulative-distinct-attacks-vs-T panel for CIFAR-10
2pixCorr-M1 (n=23). Demonstrates that on sparse cells (rho < 1e-3),
vanilla Grover catches and overtakes Sparse-RS once its sqrt(N) counting
overhead is amortised, while on dense cells (rho > 1e-2) Sparse-RS keeps
its lead because per-attack cost is already at the oracle floor.

Layout: 1x5 panel (one per rho-bin), shared y-axis = average distinct
attacks per cell at budget T, log-x = oracle budget T.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["OMP_NUM_THREADS"] = "8"

import csv
import json
import math
import re
from pathlib import Path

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
    "axes.labelsize":   9.0,
    "axes.titlesize":   9.5,
    "xtick.labelsize":  7.5,
    "ytick.labelsize":  7.5,
    "legend.fontsize":  8,
    "figure.dpi":       200,
    "savefig.dpi":      300,
    "axes.linewidth":   0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size":  3.0,
    "ytick.major.size":  3.0,
})

from _paths import RESULTS_AMORTIZATION, LANDSCAPE_STATS, PLOT_OUT
# T=100k amortization uses a separate results subdir (set
# QADV_RESULTS_AMORTIZATION to the restored T100K result root).
ROOT = RESULTS_AMORTIZATION / "CIFAR10-RGB111-2pixCorr-M1-2pixel" / "cells"
STATS = LANDSCAPE_STATS
OUT = PLOT_OUT

DATASET = "CIFAR10-RGB111-2pixCorr-M1-2pixel"

CELL_IMG_RE = re.compile(r"img(\d+)")

METHODS = [
    ("Sparse-RS",      "Sparse-RS",      "#1f77b4", "^"),
    ("GAS-BBHT",       "GAS-BBHT",       "#d62728", "s"),
    ("vanilla_Grover", "vanilla Grover", "#2ca02c", "o"),
]

T_BUDGETS = [100, 200, 400, 700, 1000, 1500, 2000, 3000, 4000, 6000,
             10000, 15000, 20000, 30000, 40000, 60000, 100000]

RHO_BINS = [
    ("$\\rho \\in [10^{-5},10^{-4})$", 1e-5, 1e-4),
    ("$\\rho \\in [10^{-4},10^{-3})$", 1e-4, 1e-3),
    ("$\\rho \\in [10^{-3},10^{-2})$", 1e-3, 1e-2),
    ("$\\rho \\in [10^{-2},10^{-1})$", 1e-2, 1e-1),
    ("$\\rho \\in [10^{-1},1)$",        1e-1, 1.0),
]


def get_rho(cell_id):
    m = CELL_IMG_RE.search(cell_id)
    if not m:
        return None
    img_id = int(m.group(1))
    p = STATS / f"{DATASET}_img{img_id:04d}.json"
    if not p.exists():
        return None
    try:
        with open(p) as f:
            return float(json.load(f)["rho"])
    except Exception:
        return None


def chain_distinct_at_budgets(csv_path, budgets):
    distinct_at_T = {T: 0 for T in budgets}
    seen = set()
    try:
        with open(csv_path, "r") as f:
            f.readline()
            for line in f:
                parts = line.rstrip("\n").split(",")
                if len(parts) < 9:
                    continue
                if parts[4] != "true":
                    continue
                z = parts[2]
                try:
                    cum = float(parts[8])
                except ValueError:
                    continue
                seen.add(z)
                for T in budgets:
                    if cum <= T:
                        distinct_at_T[T] = len(seen)
    except FileNotFoundError:
        pass
    return distinct_at_T


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cells = sorted(c for c in ROOT.iterdir() if c.is_dir())

    # bin cells
    bins_data = [{"cells": [], "rho_geomean": None} for _ in RHO_BINS]
    for cell in cells:
        rho = get_rho(cell.name)
        if rho is None or rho <= 0:
            continue
        for i, (_, lo, hi) in enumerate(RHO_BINS):
            if lo <= rho < hi:
                bins_data[i]["cells"].append((cell, rho))
                break

    # for each bin x method: cumulative distinct vs T (avg over cells, avg over seeds)
    # bin_results[bin_idx][method] = list of distinct counts (one per T)
    bin_results = []
    for i, bd in enumerate(bins_data):
        cells_in_bin = bd["cells"]
        n_cells = len(cells_in_bin)
        result = {"n_cells": n_cells, "methods": {}}
        if cells_in_bin:
            rhos = [r for _, r in cells_in_bin]
            result["rho_geomean"] = math.exp(sum(math.log(r) for r in rhos) / len(rhos))
        else:
            result["rho_geomean"] = None
        for method, _, _, _ in METHODS:
            T_to_seed_means = {T: [] for T in T_BUDGETS}
            for cell, _ in cells_in_bin:
                seed_files = sorted((cell / "raw").glob(f"chain_history_{method}_seed*.csv"))
                if not seed_files:
                    continue
                # avg over seeds for this cell
                seed_distincts = [chain_distinct_at_budgets(sf, T_BUDGETS) for sf in seed_files]
                for T in T_BUDGETS:
                    cell_avg = sum(d[T] for d in seed_distincts) / len(seed_distincts)
                    T_to_seed_means[T].append(cell_avg)
            # average over cells in bin
            result["methods"][method] = [
                (sum(T_to_seed_means[T]) / len(T_to_seed_means[T])) if T_to_seed_means[T] else 0.0
                for T in T_BUDGETS
            ]
        bin_results.append(result)
        print(f"[bin {i}] n_cells={n_cells}, rho_gm={result['rho_geomean']}")
        print(f"  {'T':<8} " + "  ".join(f"{m:<10}" for m, _, _, _ in METHODS))
        for j, T in enumerate(T_BUDGETS):
            row = "  ".join(f"{result['methods'][m][j]:<10.2f}" for m, _, _, _ in METHODS)
            print(f"  T={T:<6} {row}")

    # ----- Plot -----
    fig, axes_grid = plt.subplots(2, 3, figsize=(9.5, 5.5), sharey=False)
    axes = axes_grid.flatten()

    handles_for_legend = {}

    for i, ((bin_label, _, _), ax, br) in enumerate(zip(RHO_BINS, axes, bin_results)):
        n_cells = br["n_cells"]

        # Dead-zone shading at T < T_count: Grover sits at zero (no marked
        # state observed) until the counting bootstrap completes.
        T_count = None
        if br["rho_geomean"] is not None:
            T_count = math.sqrt(2 ** 23) + (math.pi ** 2) / (2.0 * math.sqrt(br["rho_geomean"]))
            ax.axvspan(80, T_count, color="#cccccc", alpha=0.35, zorder=0)
            ax.axvline(T_count, ls=":", color="#444444", lw=0.9, alpha=0.85, zorder=1)
            ax.text(T_count * 0.95, 0.97, "$T_\\mathrm{count}$",
                    fontsize=6.8, color="#444444",
                    rotation=90, va="top", ha="right",
                    transform=ax.get_xaxis_transform())

        for method, label, color, marker in METHODS:
            ys = br["methods"].get(method, [0.0] * len(T_BUDGETS))
            xs_plot = list(T_BUDGETS)
            ys_plot = list(ys)
            line, = ax.plot(xs_plot, ys_plot, "-", color=color, marker=marker,
                            markersize=4.5, linewidth=1.6,
                            markeredgewidth=0.5, markeredgecolor="white",
                            alpha=0.95, zorder=3)
            handles_for_legend.setdefault(label, line)

        ax.set_xscale("log")
        ax.set_xlim(80, 130000)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("oracle budget $T$")
        ax.set_title(f"{bin_label} ({n_cells} cells)", pad=4)
        ax.grid(True, which="both", alpha=0.25, linewidth=0.5)

    # 6th panel slot (bottom-right) hosts the legend instead of an empty axes.
    legend_ax = axes[5]
    legend_ax.axis("off")

    for col in (0,):
        axes_grid[0, col].set_ylabel("distinct attacks discovered\n(avg per cell)")
        axes_grid[1, col].set_ylabel("distinct attacks discovered\n(avg per cell)")

    legend_handles = [handles_for_legend[lab] for _, lab, _, _ in METHODS]
    legend_labels  = [lab for _, lab, _, _ in METHODS]
    legend_ax.legend(legend_handles, legend_labels, loc="center",
                     ncol=1, frameon=False, fontsize=10,
                     handlelength=2.5, labelspacing=1.0)

    fig.suptitle("CIFAR-10 two-pixel attack ($n=23$): cumulative distinct attacks vs oracle budget (extended to $T=10^5$), per $\\rho$-bin",
                 fontsize=10, y=1.00)

    fig.tight_layout(rect=(0, 0.0, 1, 0.97))

    pdf = OUT / "panel_2pixel_amortization_T100K_per_rho_bin.pdf"
    png = OUT / "panel_2pixel_amortization_T100K_per_rho_bin.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    print(f"saved: {pdf}")
    print(f"saved: {png}")


if __name__ == "__main__":
    main()
