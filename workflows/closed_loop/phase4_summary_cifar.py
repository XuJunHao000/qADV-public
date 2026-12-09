"""Phase 4 step 5 (CIFAR M1) — summary table + GAS-vs-Sparse-RS comparison.

Reads robust_acc_cifar.json and Stage 1 sample counts, prints:
  1. Per-(method, T) table: clean_acc, robust_acc {in, out}, gain over baseline
  2. GAS-BBHT vs Sparse-RS head-to-head at each T (storyline check)
  3. vanilla_Grover vs GAS-BBHT comparison (counting-overhead argument)
"""
import argparse
import json
from pathlib import Path


METHODS = ["vanilla_Grover", "GAS-BBHT", "Sparse-RS"]


def load_sample_counts(samples_json):
    """Per-(method, T) total adv samples found, summed across cells, with oracle <= T filter."""
    with open(samples_json) as f:
        bundle = json.load(f)
    DATASETS = list(bundle["datasets"].keys())
    ds = bundle["datasets"][DATASETS[0]]
    groups = ds["groups"]
    return groups


def count_at_T(method_groups, T):
    total = 0
    for cell, items in method_groups.items():
        total += sum(1 for (_, oracle) in items if oracle <= T)
    return total


def fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robust-acc-json", required=True)
    ap.add_argument("--samples-json", required=True)
    ap.add_argument("--out-md", default="./phase4_cifar_summary.md")
    args = ap.parse_args()

    with open(args.robust_acc_json) as f:
        d = json.load(f)
    results = d["results"]
    n_in = len(d.get("in_sample_indices", []))
    n_out = len(d.get("out_sample_indices", []))
    n_clean = len(d.get("clean_eval_indices", []))
    n_trials = d.get("n_trials_per_image", "?")
    groups = load_sample_counts(args.samples_json)

    base = results.get("__baseline__", {})
    base_clean = base.get("clean_acc", {}).get("acc", float("nan"))
    base_in = base.get("in_sample", {}).get("robust_acc", float("nan"))
    base_out = base.get("out_sample", {}).get("robust_acc", float("nan"))

    Ts = sorted({int(k.rsplit("__T", 1)[1]) for k in results if "__T" in k})

    lines = []
    p = lines.append
    p(f"# Phase 4 — CIFAR-10 M1 single-seed closed-loop summary")
    p("")
    p(f"- Eval pool: in={n_in}, out={n_out}, clean={n_clean}, n_trials={n_trials} per image")
    p(f"- Baseline: clean_acc={base_clean:.4f}, robust_acc(in)={base_in:.4f}, robust_acc(out)={base_out:.4f}")
    p("")
    p("## 1. Stage 1 sample counts (per method, per T)")
    p("")
    p("| T | vanilla_Grover | GAS-BBHT | Sparse-RS |")
    p("|---|---|---|---|")
    for T in Ts:
        row = [str(T)]
        for m in METHODS:
            row.append(str(count_at_T(groups[m], T)))
        p("| " + " | ".join(row) + " |")
    p("")

    p("## 2. Robust accuracy per (method, T)")
    p("")
    p("| Method | T | n_adv | clean_acc | robust(in) | gain(in) | robust(out) | gain(out) |")
    p("|---|---|---|---|---|---|---|---|")
    for m in METHODS:
        for T in Ts:
            key = f"{m}__T{T}"
            r = results.get(key, {})
            n_adv = count_at_T(groups[m], T)
            ca = r.get("clean_acc", {}).get("acc", float("nan"))
            ri = r.get("in_sample", {}).get("robust_acc", float("nan"))
            ro = r.get("out_sample", {}).get("robust_acc", float("nan"))
            gi = ri - base_in
            go = ro - base_out
            p(f"| {m} | {T} | {n_adv} | {ca:.4f} | {ri:.4f} | {gi:+.4f} | {ro:.4f} | {go:+.4f} |")
    p("")

    p("## 3. GAS-BBHT vs Sparse-RS head-to-head")
    p("")
    p("Storyline: GAS-BBHT (adaptive, no counting overhead) should beat Sparse-RS")
    p("(classical SOTA black-box) at fixed T. Higher robust_acc(out) = better generalisation.")
    p("")
    p("| T | GAS robust(out) | Sparse-RS robust(out) | Δ (GAS - SRS) |")
    p("|---|---|---|---|")
    for T in Ts:
        rg = results.get(f"GAS-BBHT__T{T}", {}).get("out_sample", {}).get("robust_acc", float("nan"))
        rs = results.get(f"Sparse-RS__T{T}", {}).get("out_sample", {}).get("robust_acc", float("nan"))
        p(f"| {T} | {rg:.4f} | {rs:.4f} | {rg-rs:+.4f} |")
    p("")

    p("## 4. vanilla_Grover vs GAS-BBHT (counting-overhead argument)")
    p("")
    p("Storyline: vanilla_Grover with FIXED k* requires counting subroutine overhead at oracle")
    p("budget T. GAS-BBHT (adaptive threshold) skips counting, so at the same T it finds more")
    p("samples and yields a higher-quality fine-tune signal.")
    p("")
    p("| T | n_adv(Grover) | n_adv(GAS) | robust(out, Grover) | robust(out, GAS) | Δ (GAS - Grover) |")
    p("|---|---|---|---|---|---|")
    for T in Ts:
        ng = count_at_T(groups["vanilla_Grover"], T)
        nb = count_at_T(groups["GAS-BBHT"], T)
        rv = results.get(f"vanilla_Grover__T{T}", {}).get("out_sample", {}).get("robust_acc", float("nan"))
        rb = results.get(f"GAS-BBHT__T{T}", {}).get("out_sample", {}).get("robust_acc", float("nan"))
        p(f"| {T} | {ng} | {nb} | {rv:.4f} | {rb:.4f} | {rb-rv:+.4f} |")
    p("")

    p("## 5. Reading guide")
    p("")
    p("Look at columns Δ (GAS - SRS) and Δ (GAS - Grover):")
    p("- If Δ > 0 across all T: GAS dominates, consistent with story.")
    p("- If Δ flips sign at large T: Grover/SRS catches up at high budget.")
    p("- If gain over baseline is small (< 0.02): T may be too low to produce useful adv pool.")

    out_md = Path(args.out_md)
    out_md.write_text("\n".join(lines))
    print(f"[summary] wrote {out_md}")
    for ln in lines:
        print(ln)


if __name__ == "__main__":
    main()
