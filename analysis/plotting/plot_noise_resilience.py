"""Render the submitted right-censored noise-resilience figure.

Extracted from the selected final candidate's original generator. Retained
calculation and drawing functions are unchanged; unused candidate figures are
not part of this entry point. See handoff/audit/analysis_migration.json.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
import json
import math
import re
from pathlib import Path
import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _paths import RESULTS_NOISY, RESULTS_NOISELESS, LANDSCAPE_STATS, PLOT_OUT

ROOT_NOISY = RESULTS_NOISY
ROOT_CLEAN = RESULTS_NOISELESS
STATS = LANDSCAPE_STATS
OUT = PLOT_OUT

NEURIPS_RC = {
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}

CELL_IMG_RE = re.compile(r"img(\d+)")

DATASETS = [
    ("CIFAR10-RGB111-M2-1pixel", 13, "CIFAR-10 (n=13)"),
    ("Tiny-RGB111-M4-1pixel",    15, "Tiny ImageNet (n=15)"),
    ("ImageNet-RGB111-M6-1pixel",19, "ImageNet (n=19)"),
]

METHODS = [
    ("GAS-BBHT",       "#d62728", "s"),
    ("vanilla_Grover", "#2ca02c", "o"),
]

NOISES = [
    ("1e-03", r"10^{-3}",        "-",  1.00),
    ("5e-03", r"5\!\times\!10^{-3}", "--", 0.75),
    ("1e-02", r"10^{-2}",        ":",  0.50),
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

def parse_metadata(dataset):
    out = {}
    for cd in (ROOT_NOISY / dataset / "cells").iterdir():
        if not cd.is_dir():
            continue
        m = CELL_IMG_RE.search(cd.name)
        if not m:
            continue
        json_path = STATS / f"{dataset}_img{int(m.group(1)):04d}.json"
        if not json_path.exists():
            continue
        try:
            with open(json_path) as f:
                rho = float(json.load(f)["rho"])
            if rho > 0:
                out[cd.name] = rho
        except Exception:
            continue
    return out

def first_hit_from_csv(path):
    try:
        with path.open("r") as f:
            f.readline()
            for line in f:
                if ",true," not in line:
                    continue
                parts = line.rstrip("\n").split(",")
                if len(parts) < 9 or parts[4] != "true":
                    continue
                try:
                    return float(parts[8])
                except ValueError:
                    return None
    except OSError:
        return None
    return None

def chain_budget_from_csv(path):
    """Last row's cum_oracle_total = total oracle budget consumed by the chain.

    For a missed seed (no is_solution=true row), the true first-hit > this value,
    so this serves as a right-censored lower bound (conservative: under-estimates
    the slowdown caused by noise).
    """
    try:
        last_parts = None
        with path.open("r") as f:
            f.readline()
            for line in f:
                if not line.strip():
                    continue
                last_parts = line.rstrip("\n").split(",")
        if last_parts is None or len(last_parts) < 9:
            return None
        return float(last_parts[8])
    except (OSError, ValueError):
        return None

def collect_with_censoring(root, dataset, cell_id, method, noise):
    """Like collect() but missed seeds contribute the chain's final cum_oracle_total
    (a lower bound on their true first-hit). Output is a length-10 list of
    'censored first-hit' floats.
    """
    raw = root / dataset / "cells" / cell_id / "raw"
    if not raw.exists():
        return []
    pattern = f"chain_history_{method}_seed*.csv" if noise is None \
        else f"chain_history_{method}_p{noise}_seed*.csv"
    out = []
    for f in sorted(raw.glob(pattern)):
        if not str(f).endswith(".csv"):
            continue
        v = first_hit_from_csv(f)
        if v is not None:
            out.append(v)
        else:
            b = chain_budget_from_csv(f)
            if b is not None:
                out.append(b)
    return out

def per_bin_advantage_vs_sr(rows, dataset_filter, method, noise):
    """y = mean_over_cells (SR_clean_FH / quantum_FH).

    quantum_FH = clean if noise=='clean', else mean noisy first-hit at that level.
    y > 1 = quantum is faster than Sparse-RS clean = quantum advantage.
    """
    out = []
    for label, lo, hi in RHO_BINS:
        cells = rows if dataset_filter is None else [r for r in rows if r["dataset"] == dataset_filter]
        cells = [r for r in cells if lo <= r["rho"] < hi]
        ratios = []
        for r in cells:
            sr = r.get(("Sparse-RS", "clean"), float("nan"))
            qn = r.get((method, noise), float("nan"))
            if (not math.isnan(sr)) and (not math.isnan(qn)) and qn > 0:
                ratios.append(sr / qn)
        if ratios:
            mean = float(np.mean(ratios))
            ci = 1.96 * float(np.std(ratios, ddof=1) / math.sqrt(len(ratios))) if len(ratios) >= 2 else 0.0
            out.append((math.sqrt(lo * hi), mean, ci))
        else:
            out.append((math.sqrt(lo * hi), None, 0.0))
    return out

def build_table_censored():
    """Same shape as build_table() but uses right-censored first-hit
    (missed seed -> chain's final cum_oracle_total) so the mean over 10 seeds
    is over a fixed sample regardless of noise miss rate.
    """
    rows = []
    for dataset, n_q, _ in DATASETS:
        meta = parse_metadata(dataset)
        for cd in sorted((ROOT_NOISY / dataset / "cells").glob("*")):
            if not cd.is_dir():
                continue
            cid = cd.name
            if cid not in meta:
                continue
            r = {"dataset": dataset, "n_q": n_q, "cell_id": cid, "rho": meta[cid]}
            for method, _, _ in METHODS:
                fh = collect_with_censoring(ROOT_CLEAN, dataset, cid, method, None)
                r[(method, "clean")] = float(np.mean(fh)) if fh else float("nan")
                for noise, *_ in NOISES:
                    fh = collect_with_censoring(ROOT_NOISY, dataset, cid, method, noise)
                    r[(method, noise)] = float(np.mean(fh)) if fh else float("nan")
            # Sparse-RS clean (only this baseline used in advantage ratio)
            fh = collect_with_censoring(ROOT_CLEAN, dataset, cid, "Sparse-RS", None)
            r[("Sparse-RS", "clean")] = float(np.mean(fh)) if fh else float("nan")
            rows.append(r)
        n = sum(1 for x in rows if x["dataset"] == dataset)
        print(f"[scan censored] {dataset}: {n} cells")
    return rows

def _render_advantage_panel_neurips(rows, out_basename, suptitle, panel_title_suffix=""):
    """Tight 1x3 NeurIPS-style advantage panel.

    Mirrors temp_panel_first_hit_neurips.py styling: small figsize, slim lines,
    smaller markers, frameon=False legend, bbox_inches="tight".
    """
    NOISE_LEVELS_ORDERED = ("clean", "1e-03", "5e-03", "1e-02")
    NOISE_DISP = {
        "clean":  "clean (FT / ideal)",
        "1e-03":  r"$p=10^{-3}$ (near-FT)",
        "5e-03":  r"$p=5\!\times\!10^{-3}$ (typical NISQ)",
        "1e-02":  r"$p=10^{-2}$ (high-noise NISQ)",
    }
    LINE_STYLE = {"clean": "-", "1e-03": "--", "5e-03": "-.", "1e-02": ":"}
    LINE_WIDTH = {"clean": 1.6, "1e-03": 1.0, "5e-03": 1.0, "1e-02": 1.0}
    METHOD_STYLE = {
        "GAS-BBHT": {
            "color_by_noise": {
                "clean": "#67000d", "1e-03": "#a50f15",
                "5e-03": "#de2d26", "1e-02": "#fb6a4a",
            },
            "envelope_color": "#a50f15",
            "marker": "s",
            "full_name": "GAS-BBHT",
        },
        "vanilla_Grover": {
            "color_by_noise": {
                "clean": "#00441b", "1e-03": "#1b6f3a",
                "5e-03": "#3aa55a", "1e-02": "#74c476",
            },
            "envelope_color": "#1b5e20",
            "marker": "o",
            "full_name": "vanilla Grover",
        },
    }

    with matplotlib.rc_context(NEURIPS_RC):
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))

        for ax, (dataset, n_q, title) in zip(axes, DATASETS):
            x_seen, y_seen = [], []
            for method, style in METHOD_STYLE.items():
                series_by_noise = {nz: per_bin_advantage_vs_sr(rows, dataset, method, nz)
                                   for nz in NOISE_LEVELS_ORDERED}

                xs_env, env_min, env_max = [], [], []
                for i in range(len(RHO_BINS)):
                    vals = []
                    xb = None
                    for nz in NOISE_LEVELS_ORDERED:
                        x_, mean_, _ = series_by_noise[nz][i]
                        if mean_ is not None:
                            vals.append(mean_)
                            xb = x_
                    if vals and xb is not None:
                        xs_env.append(xb)
                        env_min.append(min(vals))
                        env_max.append(max(vals))
                if xs_env:
                    ax.fill_between(np.asarray(xs_env), env_min, env_max,
                                    color=style["envelope_color"], alpha=0.09, linewidth=0,
                                    label=f"{style['full_name']}, envelope")
                    x_seen.extend(xs_env); y_seen.extend(env_min + env_max)

                for nz in NOISE_LEVELS_ORDERED:
                    xs_n, ys_n = [], []
                    for x, mean, _ in series_by_noise[nz]:
                        if mean is not None:
                            xs_n.append(x); ys_n.append(mean)
                    if not xs_n:
                        continue
                    color = style["color_by_noise"][nz]
                    kwargs = dict(color=color, linestyle=LINE_STYLE[nz], linewidth=LINE_WIDTH[nz])
                    if nz == "clean":
                        kwargs.update(marker=style["marker"], markersize=5.5,
                                      markeredgewidth=0.5, markeredgecolor="white",
                                      markerfacecolor=color)
                    ax.plot(xs_n, ys_n,
                            label=f"{style['full_name']}, {NOISE_DISP[nz]}",
                            **kwargs)
                    x_seen.extend(xs_n); y_seen.extend(ys_n)

            ax.axhline(1.0, color="#1f77b4", linestyle="-", linewidth=1.0, alpha=0.7,
                       label="Sparse-RS (clean) tie line")
            if x_seen:
                ax.set_xlim(0.5 * min(x_seen), 1.5 * max(x_seen))
            if y_seen:
                y_pos = [y for y in y_seen if y > 0]
                if y_pos:
                    ax.set_ylim(0.4 * min(y_pos), 2.5 * max(y_pos))
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlabel(r"solution density $\rho$")
            ax.set_title(title + panel_title_suffix, pad=4)
            ax.grid(True, which="both", alpha=0.25, linewidth=0.5)

        axes[0].set_ylabel("first hit (Sparse-RS, clean) /\nfirst hit (quantum)\n"
                           "y > 1: quantum advantage preserved")

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4,
                   bbox_to_anchor=(0.5, 0.02), frameon=False,
                   columnspacing=1.2, handlelength=2.2)

        if suptitle:
            fig.suptitle(suptitle, fontsize=10, y=0.99)
            fig.tight_layout(rect=(0, 0.14, 1, 0.95))
        else:
            # No suptitle -> panel can extend to figure top
            fig.tight_layout(rect=(0, 0.14, 1, 1.00))

        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"{out_basename}.{ext}", bbox_inches="tight")
        plt.close(fig)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = build_table_censored()
    _render_advantage_panel_neurips(rows, out_basename="figure_noise_resilience", suptitle=None)


if __name__ == "__main__":
    main()
