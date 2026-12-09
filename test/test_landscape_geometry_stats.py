#!/usr/bin/env python3
"""Unit + integration tests for landscape_geometry_stats.py.

Coverage (focus on scientific / logical invariants, not defensive):
  - popcount64: correctness on edge values
  - maybe_subsample: no-replacement, deterministic seed, exact sizes
  - pairwise_phase: hist_1d sum = M(M-1)/2, 1D = marginalize(2D), condensed length
  - marginal_phase: distinct ≤ M, η = distinct/M, entropy ≥ 0, max_conc ≤ 1
  - cluster_phase: cc_curve monotone non-increasing, max_size monotone non-decreasing,
                   cc_curve(r_full) = 1, max_size(r_full) = M, r_50% ≤ r_full
  - md_phase: M_d(d=n) = M, M_d monotone non-decreasing, K=20 trajectories,
              hill-climb yields local optimum (no Hamming-1 neighbor lower)
  - integration: synthetic n=8 landscape → process_one → stats files + scalars

Run from the archive root:
    python -m pytest test/test_landscape_geometry_stats.py -v
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pytest

# Make scripts/ importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import landscape_geometry_stats as lgs


# =============================================================================
# popcount64
# =============================================================================

def test_popcount64_zero():
    assert lgs._popcount64(np.array([0], dtype=np.uint64))[0] == 0


def test_popcount64_all_ones():
    # All 64 bits set
    assert lgs._popcount64(np.array([np.uint64(0xFFFFFFFFFFFFFFFF)],
                                    dtype=np.uint64))[0] == 64


def test_popcount64_powers_of_2():
    vals = np.array([1, 2, 4, 8, 16, 32, 64, 1 << 30, 1 << 50],
                    dtype=np.uint64)
    out = lgs._popcount64(vals)
    np.testing.assert_array_equal(out, np.ones_like(vals, dtype=np.int64))


def test_popcount64_bulk():
    rng = np.random.default_rng(0)
    vals = rng.integers(0, np.iinfo(np.uint64).max, size=1000,
                        dtype=np.uint64)
    out = lgs._popcount64(vals)
    expected = np.array([bin(int(v)).count("1") for v in vals])
    np.testing.assert_array_equal(out, expected)


# =============================================================================
# maybe_subsample
# =============================================================================

def test_maybe_subsample_no_op_when_under_cap():
    S = np.arange(100, dtype=np.int64)
    rng = np.random.default_rng(0)
    out, was_sub, n_full = lgs.maybe_subsample(S, rng, cap=200)
    assert was_sub is False
    assert n_full == 100
    np.testing.assert_array_equal(out, S)


def test_maybe_subsample_exact_cap_size():
    S = np.arange(50000, dtype=np.int64)
    rng = np.random.default_rng(42)
    out, was_sub, n_full = lgs.maybe_subsample(S, rng, cap=10000)
    assert was_sub is True
    assert n_full == 50000
    assert out.size == 10000


def test_maybe_subsample_no_replacement():
    S = np.arange(50000, dtype=np.int64)
    rng = np.random.default_rng(42)
    out, _, _ = lgs.maybe_subsample(S, rng, cap=10000)
    assert len(np.unique(out)) == 10000


def test_maybe_subsample_seed_deterministic():
    S = np.arange(50000, dtype=np.int64)
    out1, _, _ = lgs.maybe_subsample(S, np.random.default_rng(7), cap=1000)
    out2, _, _ = lgs.maybe_subsample(S, np.random.default_rng(7), cap=1000)
    np.testing.assert_array_equal(out1, out2)


# =============================================================================
# pairwise_phase
# =============================================================================

def test_pairwise_hist_1d_sum_equals_n_pairs():
    # n=10, M=50 random solutions
    rng = np.random.default_rng(0)
    S = rng.choice(1024, size=50, replace=False).astype(np.int64)
    n = 10
    n_pos_bits = 6
    pos_mask, col_mask = lgs.build_masks(n, n_pos_bits, n - n_pos_bits)
    h1, h2, condensed = lgs.pairwise_phase(S, n, pos_mask, col_mask)
    n_pairs = 50 * 49 // 2
    assert int(h1.sum()) == n_pairs
    assert int(h2.sum()) == n_pairs
    assert condensed.size == n_pairs


def test_pairwise_2d_marginalize_to_1d():
    """sum over (d_pos, d_col) where d_pos + d_col == d should equal hist_1d[d]."""
    rng = np.random.default_rng(1)
    S = rng.choice(1024, size=30, replace=False).astype(np.int64)
    n = 10
    n_pos_bits = 6
    pos_mask, col_mask = lgs.build_masks(n, n_pos_bits, n - n_pos_bits)
    h1, h2, _ = lgs.pairwise_phase(S, n, pos_mask, col_mask)
    # Marginalize 2D
    marg_1d = np.zeros(n + 1, dtype=np.int64)
    for dp in range(h2.shape[0]):
        for dc in range(h2.shape[1]):
            d = dp + dc
            if d <= n:
                marg_1d[d] += h2[dp, dc]
    np.testing.assert_array_equal(marg_1d, h1)


def test_pairwise_distance_sanity():
    # Two known states z=0 and z=7=0b111 differ in 3 bits.
    S = np.array([0, 7], dtype=np.int64)
    n = 4
    h1, h2, condensed = lgs.pairwise_phase(S, n, 0xF, 0)
    assert condensed[0] == 3
    assert h1[3] == 1
    assert int(h1.sum()) == 1


# =============================================================================
# marginal_phase
# =============================================================================

def test_marginal_distinct_le_M():
    # Construct 10 solutions: all same position bits, varying color bits
    n = 8
    n_pos_bits = 4
    n_col_bits = 4
    # All position = 5, color varies 0..9
    S = np.array([(c << n_pos_bits) | 5 for c in range(10)], dtype=np.int64)
    pos_mask = (1 << n_pos_bits) - 1
    col_mask = ((1 << n_col_bits) - 1) << n_pos_bits
    out = lgs.marginal_phase(S, pos_mask, col_mask, n_pos_bits, n_col_bits)
    assert out["distinct_positions"] == 1
    assert out["distinct_colors"] == 10
    assert out["eta_P"] == pytest.approx(1 / 10)
    assert out["eta_C"] == pytest.approx(10 / 10)
    assert out["max_concentration_position"] == pytest.approx(1.0)
    assert out["max_concentration_color"] == pytest.approx(0.1)


def test_marginal_entropy_ge_0_le_log_distinct():
    n = 8
    n_pos_bits = 4
    rng = np.random.default_rng(0)
    S = rng.choice(1 << n, size=50, replace=False).astype(np.int64)
    pos_mask, col_mask = lgs.build_masks(n, n_pos_bits, n - n_pos_bits)
    out = lgs.marginal_phase(S, pos_mask, col_mask, n_pos_bits, n - n_pos_bits)
    assert out["H_P"] >= 0
    assert out["H_C"] >= 0
    # Upper bound: log(distinct_count)
    assert out["H_P"] <= np.log(out["distinct_positions"]) + 1e-9
    assert out["H_C"] <= np.log(out["distinct_colors"]) + 1e-9


# =============================================================================
# cluster_phase
# =============================================================================

def test_cluster_invariants():
    """Construct 30 random solutions; verify cluster invariants."""
    rng = np.random.default_rng(123)
    S = rng.choice(1 << 10, size=30, replace=False).astype(np.int64)
    n = 10
    pos_mask = (1 << 6) - 1
    col_mask = ((1 << 4) - 1) << 6
    _, _, condensed = lgs.pairwise_phase(S, n, pos_mask, col_mask)
    cluster = lgs.cluster_phase(S, condensed)
    cc = np.asarray(cluster["cc_curve"])
    max_sz = np.asarray(cluster["max_cluster_size_curve"])

    # cc(0) = M (every singleton its own cluster)
    assert cc[0] == 30
    # cc monotone non-increasing
    assert np.all(np.diff(cc) <= 0)
    # max cluster size monotone non-decreasing
    assert np.all(np.diff(max_sz) >= 0)
    # At r_full, exactly 1 cluster
    r_full = cluster["r_full"]
    assert cc[r_full] == 1
    assert max_sz[r_full] == 30
    # r_50% ≤ r_full
    assert cluster["r_50pct"] <= r_full


def test_cluster_singleton_returns_none():
    """M=1 singleton: cluster_phase returns None."""
    S = np.array([42], dtype=np.int64)
    out = lgs.cluster_phase(S, np.zeros(0, dtype=np.uint8))
    assert out is None


# =============================================================================
# md_phase
# =============================================================================

def test_md_phase_ball_n_captures_all_M():
    """The ball of radius n covers all 2^n states, so M_d(d=n) must equal M."""
    n = 8
    rng = np.random.default_rng(0)
    Ez = rng.standard_normal(1 << n)
    S = np.flatnonzero(Ez < 0).astype(np.int64)
    out = lgs.md_phase(Ez, S, n, np.random.default_rng(1))
    M = int(S.size)
    # For every k, M_d_uniform[k, n] == M (the full ball is everything)
    np.testing.assert_array_equal(out["M_d_uniform_z0"][:, n],
                                  np.full(lgs.K_Z0, M))
    np.testing.assert_array_equal(out["M_d_localopt_z0"][:, n],
                                  np.full(lgs.K_Z0, M))


def test_md_phase_monotone_in_d():
    """M_d(z₀) is monotone non-decreasing in d (ball grows)."""
    n = 7
    rng = np.random.default_rng(0)
    Ez = rng.standard_normal(1 << n)
    S = np.flatnonzero(Ez < 0).astype(np.int64)
    out = lgs.md_phase(Ez, S, n, np.random.default_rng(1))
    assert np.all(np.diff(out["M_d_uniform_z0"], axis=1) >= 0)
    assert np.all(np.diff(out["M_d_localopt_z0"], axis=1) >= 0)


def test_md_phase_K_trajectories():
    n = 7
    rng = np.random.default_rng(0)
    Ez = rng.standard_normal(1 << n)
    S = np.flatnonzero(Ez < 0).astype(np.int64)
    out = lgs.md_phase(Ez, S, n, np.random.default_rng(2))
    assert out["M_d_uniform_z0"].shape == (lgs.K_Z0, n + 1)
    assert out["M_d_localopt_z0"].shape == (lgs.K_Z0, n + 1)


def test_md_localopt_is_actually_local_optimum():
    """Verify each hill-climb output z* satisfies E(z*) <= E(neighbor) for all
    Hamming-1 neighbors."""
    n = 6
    rng = np.random.default_rng(7)
    Ez = rng.standard_normal(1 << n)
    S = np.flatnonzero(Ez < 0).astype(np.int64)
    out = lgs.md_phase(Ez, S, n, np.random.default_rng(11))
    for z_star in out["z0_localopt_list"]:
        z_star = int(z_star)
        e_star = Ez[z_star]
        for b in range(n):
            nb = z_star ^ (1 << b)
            assert Ez[nb] >= e_star - 1e-12, (
                f"hill-climb output {z_star} (E={e_star}) has lower neighbor "
                f"{nb} (E={Ez[nb]})")


# =============================================================================
# Integration: synthetic landscape end-to-end
# =============================================================================

def _make_synthetic_landscape(tmp_path: Path, *, n=8, n_pos=4,
                              color_bits=(2, 1, 1), seed=0):
    """Write a synthetic landscape h5 with known properties."""
    N = 1 << n
    rng = np.random.default_rng(seed)
    Ez = rng.standard_normal(N).astype(np.float64)
    # Force at least 30 attack states for non-trivial cluster stats
    sol_idx = rng.choice(N, size=30, replace=False)
    Ez[sol_idx] = -1.0 - rng.random(30)

    h5_path = tmp_path / "landscape" / "synth.h5"
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("Ez", data=Ez.astype(np.float32))
        meta = f.create_group("metadata")
        meta.attrs["n_qubits"] = n
        meta.attrs["x_bits"] = n_pos // 2
        meta.attrs["y_bits"] = n_pos - n_pos // 2
        meta.attrs["color_bits_per_channel"] = np.asarray(color_bits, dtype=np.int32)
        meta.attrs["dataset"] = "synth"
        meta.attrs["image_index"] = 0
        meta.attrs["threshold"] = 0.0
        meta.attrs["n_solutions"] = int(np.sum(Ez < 0))
        meta.attrs["rho"] = float(np.mean(Ez < 0))
    return h5_path


def test_integration_synthetic_end_to_end(tmp_path: Path):
    h5_path = _make_synthetic_landscape(tmp_path)
    output_dir = tmp_path / "stats"
    metadata = lgs.process_one(h5_path, output_dir, dry_run=False)
    assert metadata is not None
    # Check files exist
    stem = h5_path.stem
    parent = h5_path.parent.name
    h5_out = output_dir / "per_image" / f"{parent}_{stem}.h5"
    json_out = output_dir / "per_image" / f"{parent}_{stem}.json"
    assert h5_out.exists()
    assert json_out.exists()
    with open(json_out) as f:
        out = json.load(f)
    # Sanity on scalar fields
    assert out["M_full"] >= 30
    assert out["M_used"] >= 30
    assert 0 <= out["eta_P"] <= 1
    assert 0 <= out["eta_C"] <= 1
    assert 0 <= out["H_P"]
    assert 0 <= out["H_C"]
    assert 0 <= out["max_concentration_position"] <= 1
    assert 0 <= out["max_concentration_color"] <= 1
    assert out["r_full"] is not None
    # cluster invariants from JSON
    cc = np.asarray(out["cc_curve"])
    max_sz = np.asarray(out["max_cluster_size_curve"])
    assert cc[0] == out["M_used"]
    assert cc[out["r_full"]] == 1
    assert np.all(np.diff(cc) <= 0)
    assert np.all(np.diff(max_sz) >= 0)


def test_integration_subsample_path(tmp_path: Path):
    """Force M > cap by setting many low-energy states."""
    n = 10
    N = 1 << n
    rng = np.random.default_rng(42)
    # Force all Ez ≥ 0 baseline so only the explicit sol_idx are attacks.
    Ez = np.abs(rng.standard_normal(N)).astype(np.float64) + 0.1
    sol_idx = rng.choice(N, size=600, replace=False)
    Ez[sol_idx] = -1.0
    h5_path = tmp_path / "landscape" / "synth_big.h5"
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("Ez", data=Ez.astype(np.float32))
        meta = f.create_group("metadata")
        meta.attrs["n_qubits"] = n
        meta.attrs["x_bits"] = 3
        meta.attrs["y_bits"] = 3
        meta.attrs["color_bits_per_channel"] = np.asarray([2, 1, 1], dtype=np.int32)
        meta.attrs["dataset"] = "synth"
        meta.attrs["image_index"] = 0
        meta.attrs["threshold"] = 0.0
        meta.attrs["n_solutions"] = int(np.sum(Ez < 0))
        meta.attrs["rho"] = float(np.mean(Ez < 0))
    # Patch SUBSAMPLE_CAP to test the subsample path
    orig_cap = lgs.SUBSAMPLE_CAP
    lgs.SUBSAMPLE_CAP = 500
    try:
        out_dir = tmp_path / "stats"
        meta = lgs.process_one(h5_path, out_dir, dry_run=False)
        assert meta is not None
        with open(out_dir / "per_image" / "landscape_synth_big.json") as f:
            j = json.load(f)
        assert j["was_subsampled"] is True
        assert j["M_used"] == 500
        assert j["M_full"] == 600
    finally:
        lgs.SUBSAMPLE_CAP = orig_cap
