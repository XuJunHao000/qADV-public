#!/usr/bin/env python3
"""Landscape geometry stats pipeline (per-image).

Input  : landscape h5 (with /Ez, /metadata containing rho, M, n_qubits,
         n_position_bits, color_bits_per_channel, threshold, dataset)
Output : per-image .json (scalar + 1D distributions) + .h5 (full arrays)

Computes 23 quantities across 4 phases:
  Phase 1 (pairwise, O(M²)):  Hamming 1D + 2D histogram, dendrogram (input
                              for Phase 3 cluster stats).
  Phase 2 (marginal, O(M)):   position / color marginal, entropy,
                              max concentration, distinct counts, diversity ratios.
  Phase 3 (cluster, O(M²)):   C(r) full curve, cluster size dist per r,
                              max cluster diameter / mean internal Hamming
                              per r, r_full, r_50%.
  Phase 4 (sampling, O(K·M)): M_d^uniform vs d (K random z₀),
                              M_d^localopt vs d (K hill-climb local-opt z₀).

Subsample protocol (per user lock 2026-04-28):
  M ≤ 10,000 → full set
  M >  10,000 → uniform random sample without replacement to 10,000 for
                Phase 1 pairwise + Phase 3 cluster stats. Phase 2 marginal
                stats and Phase 4 z₀-sampling stats always use full S
                (they are O(M) and don't bottleneck).

Subsample seed = sha256(dataset_dir + image_stem)[:16] → reproducible per image.

Quantities NOT computed (per user 2026-04-28 lock):
  - barrier from z=0   (deleted, "no use")
  - predicted AF       (deleted, never authorized; was scaffold from prior
                        session that user disowned)
  - UMAP / spring 2D embeddings (visualization-only, not stats)

Run: python3 landscape_geometry_stats.py --landscape <h5> --output-dir <stats dir>
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import scipy.cluster.hierarchy as sch
from scipy.spatial.distance import squareform

SUBSAMPLE_CAP = 10_000
K_Z0 = 20  # number of i.i.d. z₀ for both uniform + hill-climb sampling phases


# =============================================================================
# Phase 0 — solution extraction + masks
# =============================================================================

def extract_solutions(Ez: np.ndarray, threshold: float) -> np.ndarray:
    """Return 0-indexed states z with E(z) < threshold."""
    return np.flatnonzero(Ez < threshold).astype(np.int64)


def build_masks(n_qubits: int, n_position_bits: int,
                n_color_bits: int) -> tuple:
    """Return (position_mask_int, color_mask_int).

    Layout: low n_position_bits = position; next n_color_bits = color.
    Caller is responsible for computing n_position_bits and n_color_bits
    (multi-pixel + correlated encodings handled by `infer_encoding`)."""
    if n_position_bits + n_color_bits != n_qubits:
        raise ValueError(
            f"n_position_bits ({n_position_bits}) + n_color_bits "
            f"({n_color_bits}) != n_qubits ({n_qubits})")
    position_mask = (1 << n_position_bits) - 1
    color_mask = ((1 << n_color_bits) - 1) << n_position_bits
    return position_mask, color_mask


def infer_encoding(n_qubits: int, x_bits: int, y_bits: int,
                   color_bits_per_channel) -> tuple:
    """Recover (n_position_bits, n_color_bits) from per-pixel bit counts and
    total n_qubits. Handles three encoding regimes documented in the
    landscape pipeline:
      (a) 1-pixel:     n_pos = x+y,        n_col = sum(cbs)
      (b) k-pixel indep: n_pos = k*(x+y),  n_col = k*sum(cbs)
      (c) k-pixel correlated (e.g. 2pixCorr): n_pos = k*(x+y), n_col = sum(cbs)
    Solves for k (1 ≤ k ≤ 15) by matching total qubit count."""
    cbs = np.asarray(color_bits_per_channel, dtype=int).ravel()
    n_pos_per_pixel = int(x_bits) + int(y_bits)
    n_col_per_pixel = int(cbs.sum())
    # Try independent multi-pixel first (k=1 covers single-pixel)
    for k in range(1, 16):
        if k * (n_pos_per_pixel + n_col_per_pixel) == n_qubits:
            return k * n_pos_per_pixel, k * n_col_per_pixel
    # Correlated: k positions share one color block
    for k in range(2, 16):
        if k * n_pos_per_pixel + n_col_per_pixel == n_qubits:
            return k * n_pos_per_pixel, n_col_per_pixel
    raise ValueError(
        f"could not infer encoding: n_qubits={n_qubits}, "
        f"n_pos_per_pixel={n_pos_per_pixel}, n_col_per_pixel={n_col_per_pixel}")


def deterministic_seed_for(landscape_path: Path) -> int:
    """Stable 64-bit seed derived from full landscape file path."""
    h = hashlib.sha256(str(landscape_path.resolve()).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") & 0xFFFFFFFFFFFFFFFF


def maybe_subsample(S: np.ndarray, rng: np.random.Generator,
                    cap: int = SUBSAMPLE_CAP) -> tuple:
    """If |S| > cap, return uniform random sample of size cap without
    replacement. Returns (S_used, was_subsampled, n_full)."""
    n_full = int(S.size)
    if n_full <= cap:
        return S, False, n_full
    idx = rng.choice(n_full, size=cap, replace=False)
    return S[np.sort(idx)], True, n_full


# =============================================================================
# Phase 1 — pairwise (Hamming 1D + 2D histogram, condensed for dendrogram)
# =============================================================================

def pairwise_phase(S: np.ndarray, n: int,
                   position_mask: int, color_mask: int):
    """Single O(M²) loop accumulating:
      - hist_1d[d_total] for d_total ∈ {0..n}
      - hist_2d[d_pos, d_col] for (d_pos ∈ {0..n_pos}, d_col ∈ {0..n_col})
      - condensed pairwise distance vector (length M(M-1)/2, uint8) for
        scipy single-linkage in Phase 3.
    """
    M = int(S.size)
    n_pos_bits = int(bin(position_mask).count("1"))
    n_col_bits = int(bin(color_mask).count("1"))

    hist_1d = np.zeros(n + 1, dtype=np.int64)
    hist_2d = np.zeros((n_pos_bits + 1, n_col_bits + 1), dtype=np.int64)
    n_pairs = M * (M - 1) // 2
    condensed = np.zeros(n_pairs, dtype=np.uint8)

    # Precompute uint64 versions for fast XOR + popcount.
    S64 = S.astype(np.uint64, copy=False)
    pos_mask = np.uint64(position_mask)
    col_mask = np.uint64(color_mask)

    idx = 0
    for i in range(M - 1):
        diff = S64[i + 1:] ^ S64[i]
        # popcount via numpy bit_count if Python ≥ 3.10, else fallback
        # Use np.unpackbits-free approach: split into bytes.
        d_total = _popcount64(diff)
        d_pos = _popcount64(diff & pos_mask)
        d_col = _popcount64(diff & col_mask)

        condensed[idx:idx + (M - 1 - i)] = d_total.astype(np.uint8)
        idx += (M - 1 - i)

        # Histogram updates
        np.add.at(hist_1d, d_total, 1)
        flat_idx = d_pos * (n_col_bits + 1) + d_col
        np.add.at(hist_2d.ravel(), flat_idx, 1)

    # Sanity: histograms sum to M(M-1)/2
    if int(hist_1d.sum()) != n_pairs:
        raise AssertionError(f"hist_1d.sum() != n_pairs ({hist_1d.sum()} vs {n_pairs})")

    return hist_1d, hist_2d, condensed


def _popcount64(arr_u64: np.ndarray) -> np.ndarray:
    """Fast popcount on uint64 array via SWAR (works on any numpy)."""
    x = arr_u64.copy()
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int64)


# =============================================================================
# Phase 2 — marginal + entropy + diversity (O(M))
# =============================================================================

def marginal_phase(S: np.ndarray, position_mask: int, color_mask: int,
                   n_position_bits: int, n_color_bits: int):
    M = int(S.size)
    pos = (S & np.int64(position_mask)).astype(np.int64)
    col = ((S & np.int64(color_mask)) >> np.int64(n_position_bits)).astype(np.int64)

    f_P = np.bincount(pos, minlength=1 << n_position_bits)
    f_C = np.bincount(col, minlength=1 << n_color_bits)

    distinct_positions = int(np.sum(f_P > 0))
    distinct_colors = int(np.sum(f_C > 0))

    eta_P = distinct_positions / M
    eta_C = distinct_colors / M

    p_P = f_P[f_P > 0] / M
    p_C = f_C[f_C > 0] / M
    H_P = float(-np.sum(p_P * np.log(p_P)))
    H_C = float(-np.sum(p_C * np.log(p_C)))

    max_conc_pos = float(f_P.max() / M)
    max_conc_col = float(f_C.max() / M)

    return dict(
        position_marginal=f_P,
        color_marginal=f_C,
        distinct_positions=distinct_positions,
        distinct_colors=distinct_colors,
        eta_P=eta_P,
        eta_C=eta_C,
        H_P=H_P,
        H_C=H_C,
        max_concentration_position=max_conc_pos,
        max_concentration_color=max_conc_col,
    )


# =============================================================================
# Phase 3 — cluster (single-linkage dendrogram + per-r stats)
# =============================================================================

def cluster_phase(S: np.ndarray, condensed: np.ndarray):
    """Run single-linkage on condensed pairwise distance, then walk the
    dendrogram to compute C(r), cluster size distribution per r, max cluster
    diameter and mean internal Hamming per r, r_full, r_50%.

    All the "per r" quantities live on the discrete grid r ∈ {1, 2, ..., r_full}
    where r_full = max merge height in the dendrogram.
    """
    M = int(S.size)
    if M < 2:
        # Singleton or empty — cluster stats undefined.
        return None

    # scipy's linkage takes condensed double; cast carefully.
    linkage = sch.linkage(condensed.astype(np.float64), method="single")

    # Walk dendrogram bottom-up to recover C(r) at every integer r.
    # Each linkage row: (i, j, dist, size_new). We collect breakpoints by
    # ceil(dist) and snapshot union-find state.
    parent = np.arange(M, dtype=np.int64)
    sizes = np.ones(M, dtype=np.int64)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx == ry:
            return ry
        if sizes[rx] < sizes[ry]:
            rx, ry = ry, rx
        parent[ry] = rx
        sizes[rx] = sizes[rx] + sizes[ry]
        return rx

    n_internal = M - 1
    # Linkage uses cluster ids ≥ M for internal nodes; scipy stores raw
    # member counts in the 4th column. We re-derive cluster membership
    # via union-find on integer leaves only (ids 0..M-1).
    # Convert linkage internal-id-based merges back to leaf-leaf merges by
    # tracking representatives.
    # Simpler approach: scan linkage in order, treat each row as a merge of
    # the current representatives of two clusters. Each linkage entry's
    # children correspond (by scipy convention) to leaf indices < M and
    # internal nodes ≥ M; the internal id (M+k) refers to the cluster
    # produced by row k. Track rep[k] for each created internal cluster.
    rep_of_internal = np.full(n_internal, -1, dtype=np.int64)

    # Per-r snapshots — keyed by integer r.
    r_to_cc = {}  # r → component count (after all merges with dist ≤ r)
    r_to_size_hist = {}  # r → list of cluster sizes
    r_to_max_size = {}
    last_r = 0

    def snapshot_at(r):
        # Component sizes from union-find rep representatives only.
        # Walk every node's root — O(M) per snapshot.
        roots = np.array([find(x) for x in range(M)])
        unique_roots, inverse = np.unique(roots, return_inverse=True)
        comp_sizes = np.bincount(inverse)
        r_to_cc[r] = int(unique_roots.size)
        r_to_size_hist[r] = comp_sizes.tolist()
        r_to_max_size[r] = int(comp_sizes.max())

    # r=0 snapshot: every leaf its own cluster.
    snapshot_at(0)

    # Hamming distances are integers; round (not ceil) protects against scipy
    # float-arithmetic noise (e.g. 3.0 stored as 2.9999999...).
    merge_d = np.array([int(round(float(linkage[k, 2]))) for k in range(n_internal)])

    # Walk merges grouped by distinct d. ALL merges at the same d must be
    # applied to the union-find before snapshotting r=d (otherwise multi-merge
    # boundaries snapshot a partially-unioned state and cc[r_full] != 1).
    k = 0
    while k < n_internal:
        d = int(merge_d[k])
        # Union all merges at this same d
        j = k
        while j < n_internal and int(merge_d[j]) == d:
            a_id = int(linkage[j, 0])
            b_id = int(linkage[j, 1])
            a_leaf = a_id if a_id < M else rep_of_internal[a_id - M]
            b_leaf = b_id if b_id < M else rep_of_internal[b_id - M]
            rep_of_internal[j] = union(a_leaf, b_leaf)
            j += 1
        k = j
        # Snapshot at r=d (all d-merges done)
        if d > last_r:
            for r_mid in range(last_r + 1, d):
                r_to_cc[r_mid] = r_to_cc[last_r]
                r_to_size_hist[r_mid] = r_to_size_hist[last_r]
                r_to_max_size[r_mid] = r_to_max_size[last_r]
            snapshot_at(d)
            last_r = d

    # r_full = first r where all leaves merged (CC == 1)
    r_full = next((r for r in sorted(r_to_cc) if r_to_cc[r] == 1), last_r)
    # r_50% = first r where max cluster size ≥ M/2
    r_50pct_candidates = [r for r in sorted(r_to_max_size)
                          if r_to_max_size[r] >= 0.5 * M]
    r_50pct = r_50pct_candidates[0] if r_50pct_candidates else r_full

    # Per-r max cluster diameter + mean internal Hamming (from condensed).
    # For each r: identify max cluster's leaf indices, then compute diameter
    # and mean from condensed pairwise distances restricted to that cluster.
    pairwise = squareform(condensed.astype(np.float64))
    r_to_max_diameter = {}
    r_to_max_mean_internal = {}

    # Re-walk dendrogram to identify max cluster membership at each r.
    parent2 = np.arange(M, dtype=np.int64)
    sizes2 = np.ones(M, dtype=np.int64)
    members = {i: [i] for i in range(M)}  # representative -> leaf list

    def find2(x):
        while parent2[x] != x:
            parent2[x] = parent2[parent2[x]]
            x = parent2[x]
        return x

    last_snapshot_r = 0
    # r=0: every singleton, diameter 0 and mean undefined (set to 0)
    r_to_max_diameter[0] = 0
    r_to_max_mean_internal[0] = 0.0

    # Same group-by-d invariant as cc walk above.
    k = 0
    while k < n_internal:
        d = int(merge_d[k])
        j = k
        while j < n_internal and int(merge_d[j]) == d:
            a_id = int(linkage[j, 0])
            b_id = int(linkage[j, 1])
            a_leaf = a_id if a_id < M else rep_of_internal[a_id - M]
            b_leaf = b_id if b_id < M else rep_of_internal[b_id - M]
            ra, rb = find2(a_leaf), find2(b_leaf)
            if ra != rb:
                if sizes2[ra] < sizes2[rb]:
                    ra, rb = rb, ra
                parent2[rb] = ra
                sizes2[ra] = sizes2[ra] + sizes2[rb]
                members[ra].extend(members[rb])
                del members[rb]
            j += 1
        k = j

        if d > last_snapshot_r:
            # Find max cluster
            max_rep = max(members, key=lambda r: len(members[r]))
            leaves = np.asarray(members[max_rep])
            if leaves.size >= 2:
                sub = pairwise[np.ix_(leaves, leaves)]
                iu = np.triu_indices(leaves.size, k=1)
                vals = sub[iu]
                diameter = int(vals.max())
                mean_internal = float(vals.mean())
            else:
                diameter = 0
                mean_internal = 0.0
            for r_mid in range(last_snapshot_r + 1, d):
                r_to_max_diameter[r_mid] = r_to_max_diameter.get(last_snapshot_r, 0)
                r_to_max_mean_internal[r_mid] = r_to_max_mean_internal.get(last_snapshot_r, 0.0)
            r_to_max_diameter[d] = diameter
            r_to_max_mean_internal[d] = mean_internal
            last_snapshot_r = d

    # Pack into ordered arrays r ∈ {0, 1, ..., r_full}
    r_grid = list(range(0, r_full + 1))
    cc_curve = [r_to_cc[r] for r in r_grid]
    max_size_curve = [r_to_max_size[r] for r in r_grid]
    max_diameter_curve = [r_to_max_diameter[r] for r in r_grid]
    max_mean_internal_curve = [r_to_max_mean_internal.get(r, 0.0) for r in r_grid]
    size_hist_per_r = [r_to_size_hist[r] for r in r_grid]

    return dict(
        linkage_matrix=linkage,
        r_grid=r_grid,
        cc_curve=cc_curve,
        max_cluster_size_curve=max_size_curve,
        max_cluster_diameter_curve=max_diameter_curve,
        max_cluster_mean_internal_curve=max_mean_internal_curve,
        cluster_size_hist_per_r=size_hist_per_r,
        r_full=r_full,
        r_50pct=r_50pct,
    )


# =============================================================================
# Phase 4 — z₀ sampling (M_d^uniform + M_d^localopt, both K runs each)
# =============================================================================

def md_phase(Ez: np.ndarray, S: np.ndarray, n: int, rng: np.random.Generator):
    """Run K=20 i.i.d. random z₀ + K=20 hill-climb local-opt z₀.
    Compute M_d(z₀) = #{z ∈ S : d_H(z₀, z) ≤ d} for d ∈ {0..n}.
    NOTE: S here may be the SUBSAMPLED solution set (when |S_full| > cap),
    not the full set; consumers must read metadata.subsampled to know.
    """
    N = 1 << n
    M = int(S.size)
    S_bits = _unpack_bits(S, n)

    # K uniform random z₀
    M_d_uniform = np.zeros((K_Z0, n + 1), dtype=np.int64)
    z0_uniform_list = np.zeros(K_Z0, dtype=np.int64)
    for k in range(K_Z0):
        z0 = int(rng.integers(0, N))
        z0_uniform_list[k] = z0
        z0_bits = _unpack_bits(np.array([z0], dtype=np.int64), n)[0]
        d = (S_bits != z0_bits[None, :]).sum(axis=1)
        for dd in range(n + 1):
            M_d_uniform[k, dd] = int(np.sum(d <= dd))

    # K hill-climb random-start → local optimum
    M_d_localopt = np.zeros((K_Z0, n + 1), dtype=np.int64)
    z0_localopt_list = np.zeros(K_Z0, dtype=np.int64)
    for k in range(K_Z0):
        z0 = int(rng.integers(0, N))
        z_cur = z0
        e_cur = float(Ez[z_cur])
        # Hamming-1 best-neighbor steepest descent
        for _ in range(n + 1):  # bounded iterations to avoid pathological loop
            best_idx = -1
            best_e = e_cur
            for b in range(n):
                nb = z_cur ^ (1 << b)
                e_nb = float(Ez[nb])
                if e_nb < best_e:
                    best_e = e_nb
                    best_idx = b
            if best_idx == -1:
                break
            z_cur ^= (1 << best_idx)
            e_cur = best_e
        z0_localopt_list[k] = z_cur
        z_cur_bits = _unpack_bits(np.array([z_cur], dtype=np.int64), n)[0]
        d = (S_bits != z_cur_bits[None, :]).sum(axis=1)
        for dd in range(n + 1):
            M_d_localopt[k, dd] = int(np.sum(d <= dd))

    return dict(
        M_d_uniform_z0=M_d_uniform,
        M_d_localopt_z0=M_d_localopt,
        z0_uniform_list=z0_uniform_list,
        z0_localopt_list=z0_localopt_list,
    )


def _unpack_bits(S: np.ndarray, n: int) -> np.ndarray:
    """Return bool array (M, n) where row i = LSB-first bit decomposition of S[i]."""
    M = int(S.size)
    out = np.zeros((M, n), dtype=bool)
    for b in range(n):
        out[:, b] = ((S >> b) & 1).astype(bool)
    return out


# =============================================================================
# Output
# =============================================================================

def write_outputs(stats_h5_path: Path, stats_json_path: Path,
                  metadata: dict, S_used: np.ndarray, was_subsampled: bool,
                  M_full: int,
                  pairwise: dict, marginal: dict,
                  cluster: dict, sampling: dict):
    """Write per-image .h5 (full arrays) + .json (scalars + 1D dists)."""
    stats_h5_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(stats_h5_path, "w") as f:
        f.create_dataset("solutions_z_used", data=S_used, compression="gzip")
        f.create_dataset("pairwise_hist_1d", data=pairwise["hist_1d"], compression="gzip")
        f.create_dataset("pairwise_hist_2d", data=pairwise["hist_2d"], compression="gzip")
        if cluster is not None:
            f.create_dataset("linkage_matrix", data=cluster["linkage_matrix"],
                             compression="gzip")
            f.create_dataset("r_grid", data=np.asarray(cluster["r_grid"]))
            f.create_dataset("cc_curve", data=np.asarray(cluster["cc_curve"]))
            f.create_dataset("max_cluster_size_curve",
                             data=np.asarray(cluster["max_cluster_size_curve"]))
            f.create_dataset("max_cluster_diameter_curve",
                             data=np.asarray(cluster["max_cluster_diameter_curve"]))
            f.create_dataset("max_cluster_mean_internal_curve",
                             data=np.asarray(cluster["max_cluster_mean_internal_curve"]))
        f.create_dataset("position_marginal", data=marginal["position_marginal"],
                         compression="gzip")
        f.create_dataset("color_marginal", data=marginal["color_marginal"],
                         compression="gzip")
        f.create_dataset("M_d_uniform_z0", data=sampling["M_d_uniform_z0"],
                         compression="gzip")
        f.create_dataset("M_d_localopt_z0", data=sampling["M_d_localopt_z0"],
                         compression="gzip")
        f.create_dataset("z0_uniform_list", data=sampling["z0_uniform_list"])
        f.create_dataset("z0_localopt_list", data=sampling["z0_localopt_list"])
        # Attach scalar metadata as h5 attributes (for downstream parquet).
        for k, v in metadata.items():
            try:
                f.attrs[k] = v
            except (TypeError, ValueError):
                f.attrs[k] = str(v)
        f.attrs["was_subsampled"] = bool(was_subsampled)
        f.attrs["M_full"] = int(M_full)
        f.attrs["M_used"] = int(S_used.size)

    # JSON (scalars + 1D dists for fast paper-supplement-friendly access)
    out = {
        **metadata,
        "M_full": int(M_full),
        "M_used": int(S_used.size),
        "was_subsampled": bool(was_subsampled),
        "subsample_cap": SUBSAMPLE_CAP,
        # marginal
        "distinct_positions": int(marginal["distinct_positions"]),
        "distinct_colors": int(marginal["distinct_colors"]),
        "eta_P": float(marginal["eta_P"]),
        "eta_C": float(marginal["eta_C"]),
        "H_P": float(marginal["H_P"]),
        "H_C": float(marginal["H_C"]),
        "max_concentration_position": float(marginal["max_concentration_position"]),
        "max_concentration_color": float(marginal["max_concentration_color"]),
        # pairwise (1D summary)
        "pairwise_hist_1d": pairwise["hist_1d"].tolist(),
        # cluster scalars
        "r_full": int(cluster["r_full"]) if cluster else None,
        "r_50pct": int(cluster["r_50pct"]) if cluster else None,
        "cc_curve": cluster["cc_curve"] if cluster else None,
        "max_cluster_size_curve": cluster["max_cluster_size_curve"] if cluster else None,
        "max_cluster_diameter_curve": cluster["max_cluster_diameter_curve"] if cluster else None,
        "max_cluster_mean_internal_curve": cluster["max_cluster_mean_internal_curve"] if cluster else None,
        # M_d aggregated to mean + std (full curves are in h5)
        "M_d_uniform_mean": sampling["M_d_uniform_z0"].mean(axis=0).tolist(),
        "M_d_uniform_std": sampling["M_d_uniform_z0"].std(axis=0).tolist(),
        "M_d_localopt_mean": sampling["M_d_localopt_z0"].mean(axis=0).tolist(),
        "M_d_localopt_std": sampling["M_d_localopt_z0"].std(axis=0).tolist(),
    }
    with open(stats_json_path, "w") as f:
        json.dump(out, f, indent=2, default=str)


# =============================================================================
# Main entry
# =============================================================================

def process_one(landscape_path: Path, output_dir: Path, *, dry_run=False):
    t0 = time.perf_counter()
    with h5py.File(landscape_path, "r") as f:
        Ez = f["Ez"][:]
        meta_attrs = dict(f["metadata"].attrs)

    n_qubits = int(meta_attrs["n_qubits"])
    x_bits = int(meta_attrs.get("x_bits", 0))
    y_bits = int(meta_attrs.get("y_bits", 0))
    cbs = np.asarray(meta_attrs["color_bits_per_channel"], dtype=int).ravel()
    threshold = float(meta_attrs.get("threshold", 0.0))
    rho = float(meta_attrs.get("rho", 0.0))
    M_meta = int(meta_attrs.get("n_solutions", -1))
    dataset = str(meta_attrs.get("dataset", "unknown"))
    image_index = int(meta_attrs.get("image_index", -1))

    n_position_bits, n_color_bits = infer_encoding(n_qubits, x_bits, y_bits, cbs)
    position_mask, color_mask = build_masks(n_qubits, n_position_bits, n_color_bits)

    # Phase 0
    S_full = extract_solutions(Ez, threshold)
    M_full = int(S_full.size)
    if M_meta >= 0 and M_meta != M_full:
        print(f"[warn] metadata.n_solutions={M_meta} != extracted {M_full}",
              file=sys.stderr)

    if M_full == 0:
        print(f"[skip] {landscape_path.name}: M=0", file=sys.stderr)
        return None

    seed = deterministic_seed_for(landscape_path)
    rng = np.random.default_rng(seed)

    # Subsample if needed (read module-level SUBSAMPLE_CAP at call site so test
    # patches via lgs.SUBSAMPLE_CAP = X propagate; default-arg binding wouldn't).
    S_used, was_subsampled, _ = maybe_subsample(S_full, rng, cap=SUBSAMPLE_CAP)
    M_used = int(S_used.size)

    # Phase 1 (pairwise) — uses S_used
    if M_used >= 2:
        hist_1d, hist_2d, condensed = pairwise_phase(
            S_used, n_qubits, position_mask, color_mask)
    else:
        hist_1d = np.zeros(n_qubits + 1, dtype=np.int64)
        hist_2d = np.zeros((n_position_bits + 1, n_color_bits + 1), dtype=np.int64)
        condensed = np.zeros(0, dtype=np.uint8)
    pairwise = dict(hist_1d=hist_1d, hist_2d=hist_2d, condensed=condensed)

    # Phase 2 (marginal) — full S
    marginal = marginal_phase(S_full, position_mask, color_mask,
                              n_position_bits, n_color_bits)

    # Phase 3 (cluster) — uses S_used
    cluster = cluster_phase(S_used, condensed) if M_used >= 2 else None

    # Phase 4 (z₀ sampling) — uses S_used
    sampling = md_phase(Ez, S_used, n_qubits, rng)

    metadata = dict(
        landscape_path=str(landscape_path),
        dataset_dir=str(landscape_path.parent.name),
        image_stem=str(landscape_path.stem),
        dataset=dataset,
        image_index=image_index,
        n=n_qubits,
        n_position_bits=n_position_bits,
        n_color_bits=int(n_color_bits),
        rho=rho,
        threshold=threshold,
        seed=int(seed),
    )

    if dry_run:
        wall = time.perf_counter() - t0
        print(f"[dry-run] {landscape_path.name} M_full={M_full} M_used={M_used} "
              f"subsampled={was_subsampled} wall={wall:.2f}s")
        return metadata

    stats_h5_path = output_dir / "per_image" / f"{landscape_path.parent.name}_{landscape_path.stem}.h5"
    stats_json_path = output_dir / "per_image" / f"{landscape_path.parent.name}_{landscape_path.stem}.json"
    write_outputs(stats_h5_path, stats_json_path, metadata,
                  S_used, was_subsampled, M_full,
                  pairwise, marginal, cluster, sampling)
    wall = time.perf_counter() - t0
    print(f"[ok] {landscape_path.name} M_full={M_full} M_used={M_used} "
          f"subsampled={was_subsampled} wall={wall:.2f}s")
    return metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landscape", type=Path, required=True,
                    help="Landscape h5 file (or directory containing *.h5)")
    ap.add_argument("--output-dir", type=Path, required=True,
                    help="Where to write per_image/<dir>_<stem>.{h5,json}")
    ap.add_argument("--pattern", default="*.h5")
    ap.add_argument("--dry-run", action="store_true",
                    help="Skip output write, just compute + print stats")
    args = ap.parse_args()

    if args.landscape.is_file():
        process_one(args.landscape, args.output_dir, dry_run=args.dry_run)
    elif args.landscape.is_dir():
        for h5 in sorted(args.landscape.glob(args.pattern)):
            try:
                process_one(h5, args.output_dir, dry_run=args.dry_run)
            except Exception as e:
                print(f"[error] {h5.name}: {type(e).__name__}: {e}",
                      file=sys.stderr)
    else:
        raise FileNotFoundError(f"{args.landscape} not found")


if __name__ == "__main__":
    main()
