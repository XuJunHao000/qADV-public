#!/usr/bin/env python
"""Ez landscape generator for single-pixel L0 black-box attacks.

Supports any classifier with single-pixel attack on any (H, W, C) image —
grayscale (C=1) and RGB (C=3) covered uniformly.

Landscape conventions:

- Schema:         HDF5 dataset 'Ez' is the UNIQUE landscape name.
- Energy:         E(z) = ell_{y0}(x0 ⊕ z) − max_{c ≠ y0} ell_c(x0 ⊕ z)
- Sign:           E(z) < 0  ⟺  attack succeeds  (untargeted, DESIGN §1.1)
- Image filter:   ONLY model-correctly-classified images are enumerated.
- Density filter: rho == 0 images are rejected; caller scans next.
- Successful solutions: written to a sidecar CSV (same basename) for free.
- No fallback paths.

Encoding (generic over channel count):
  z ∈ {0, 1}^n  with  n = x_bits + y_bits + sum(color_bits_per_channel)
  Layout (LSB → MSB): Morton(row, col) :: Gray(q_ch0) :: Gray(q_ch1) :: ...
    Grayscale: color_bits_per_channel = (4,)        e.g. UCI 4-bit grayscale
    RGB 3-3-3: color_bits_per_channel = (3, 3, 3)   e.g. CIFAR / ImageNet

CLI (CPU for small examples; GPU recommended for larger landscapes):

  python ez_landscape.py --dataset {uci,usps} --pixel-count {1,2} \
                         --output-root <dir> --n-images <N> \
                         [--device cuda|cpu] [--batch-size B] \
                         [--start-index I] [--data-cache <dir>]

Output layout:
  <output-root>/<DATASET>-<K>pixel/img<idx>.h5
                                  /img<idx>.csv  (successful solutions table)
"""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
# PyTorch CUDA allocator: expandable_segments avoids fragmentation across
# many enumeration cycles. After ~170 landscapes on M6 RGB111, the default
# split-block allocator leaked ~8 GB to fragmentation and triggered OOM on
# cuda:0 even though headline memory looked fine. Setting BEFORE any torch
# import is mandatory; spawn workers inherit env vars.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
import csv
import time
import argparse
from pathlib import Path

import numpy as np
import h5py
import torch

# Enable cudnn auto-tuner so autocast picks the optimal Tensor Core kernel for
# our (model, batch_size, input_size) trio. First batch is ~0.5 s slower while
# probing; all subsequent batches faster. Required for autocast to deliver its
# expected ~1.5-2× speedup on RTX 5000 Ada / H100.
torch.backends.cudnn.benchmark = True


# ============================================================
# Constants
# ============================================================

FP32_BATCH_DIVISOR = 2  # FP32 ~ 2x memory vs FP16; halve batch for Pass 2 / safety valve to avoid OOM at large Pass 1 batch_size
BOUNDARY_DEGRADE_FRACTION = 0.05  # autocast_recheck safety valve: if Pass 2
                                  # boundary band exceeds this fraction of total
                                  # states, redo the whole landscape in FP32.


# ============================================================
# Encoding: Morton (Z-order) + Gray code, vectorized numpy
# ============================================================

def _part1by1(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint32) & np.uint32(0x0000FFFF)
    x = (x | (x << np.uint32(8))) & np.uint32(0x00FF00FF)
    x = (x | (x << np.uint32(4))) & np.uint32(0x0F0F0F0F)
    x = (x | (x << np.uint32(2))) & np.uint32(0x33333333)
    x = (x | (x << np.uint32(1))) & np.uint32(0x55555555)
    return x


def _compact1by1(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint32) & np.uint32(0x55555555)
    x = (x | (x >> np.uint32(1))) & np.uint32(0x33333333)
    x = (x | (x >> np.uint32(2))) & np.uint32(0x0F0F0F0F)
    x = (x | (x >> np.uint32(4))) & np.uint32(0x00FF00FF)
    x = (x | (x >> np.uint32(8))) & np.uint32(0x0000FFFF)
    return x


def morton_encode(row: np.ndarray, col: np.ndarray) -> np.ndarray:
    return (_part1by1(row) << np.uint32(1)) | _part1by1(col)


def morton_decode(m: np.ndarray):
    m = m.astype(np.uint32)
    col = _compact1by1(m)
    row = _compact1by1(m >> np.uint32(1))
    return row, col


def gray_encode(q: np.ndarray) -> np.ndarray:
    q = q.astype(np.uint32)
    return q ^ (q >> np.uint32(1))


def gray_decode(g: np.ndarray) -> np.ndarray:
    g = g.astype(np.uint32)
    b = g ^ (g >> np.uint32(1))
    b = b ^ (b >> np.uint32(2))
    b = b ^ (b >> np.uint32(4))
    b = b ^ (b >> np.uint32(8))
    b = b ^ (b >> np.uint32(16))
    return b


def decode_state(z: np.ndarray, x_bits: int, y_bits: int, color_bits_per_channel):
    """Decode bit string z -> (row, col, q_levels).

    Layout (LSB → MSB): Morton(row=y, col=x) :: Gray(q_ch0) :: Gray(q_ch1) :: ...
    Constraint: Morton interleaving is symmetric, so x_bits == y_bits.
    """
    if x_bits != y_bits:
        raise NotImplementedError(
            f"Morton encoding currently requires x_bits == y_bits "
            f"(symmetric grid); got x_bits={x_bits}, y_bits={y_bits}."
        )
    n_spatial_bits = x_bits + y_bits
    side_bits = x_bits  # == y_bits
    z = z.astype(np.uint32)
    spatial = z & np.uint32((1 << n_spatial_bits) - 1)
    row, col = morton_decode(spatial)
    side_mask = np.uint32((1 << side_bits) - 1)
    row = row & side_mask
    col = col & side_mask
    q_levels = []
    shift = n_spatial_bits
    for cb in color_bits_per_channel:
        g = (z >> np.uint32(shift)) & np.uint32((1 << cb) - 1)
        q_levels.append(gray_decode(g))
        shift += cb
    return row, col, q_levels


def encoding_roundtrip_sanity(x_bits: int, y_bits: int, color_bits_per_channel,
                               n_samples: int = 1024, seed: int = 0) -> bool:
    """decode ∘ encode = identity. Crash-loud sanity gate."""
    rng = np.random.default_rng(seed)
    n_spatial_bits = x_bits + y_bits
    n_total = 1 << (n_spatial_bits + sum(color_bits_per_channel))
    z0 = rng.integers(0, n_total, size=n_samples, dtype=np.int64).astype(np.uint32)
    row, col, q_levels = decode_state(z0, x_bits, y_bits, color_bits_per_channel)
    z1 = morton_encode(row, col)
    shift = n_spatial_bits
    for q, cb in zip(q_levels, color_bits_per_channel):
        z1 = z1 | (gray_encode(q) << np.uint32(shift))
        shift += cb
    return bool(np.array_equal(z0, z1))


def decode_state_multi_pixel(z: np.ndarray, x_bits: int, y_bits: int,
                              color_bits_per_channel, n_pixels: int):
    """Decode bit string z encoding K = n_pixels independent pixel attacks.

    Layout (LSB → MSB):
      [pixel0_bits :: pixel1_bits :: ... :: pixel_{K-1}_bits]
    where each pixel_i_bits = (Morton(row, col), Gray(q_ch0), Gray(q_ch1), ...)
    of width bits_per_pixel = x_bits + y_bits + sum(color_bits_per_channel).

    Returns:
      list of (row, col, q_levels) tuples, length n_pixels. Same shape per
      pixel as decode_state's single-pixel return.
    """
    bits_per_pixel = x_bits + y_bits + sum(color_bits_per_channel)
    mask = np.uint32((1 << bits_per_pixel) - 1)
    out = []
    for p in range(n_pixels):
        z_p = (z.astype(np.uint64) >> np.uint64(p * bits_per_pixel)).astype(np.uint32) & mask
        out.append(decode_state(z_p, x_bits, y_bits, color_bits_per_channel))
    return out


def _compute_n_qubits(n_pixels: int, x_bits: int, y_bits: int,
                       color_bits_per_channel) -> int:
    """Total qubit count given pixel layout sentinel.
    n_pixels =  1 → single pixel
    n_pixels =  K (K≥2) → K independent pixels (concatenation)
    n_pixels = -2 → 2-pixel correlated (shared color), per DESIGN §3.6
    """
    bits_per_pixel = x_bits + y_bits + sum(color_bits_per_channel)
    if n_pixels == -2:
        return 2 * (x_bits + y_bits) + sum(color_bits_per_channel)
    return n_pixels * bits_per_pixel


def decode_state_2pixel_corr(z: np.ndarray, x_bits: int, y_bits: int,
                              color_bits_per_channel):
    """Decode bit string z encoding 2-pixel attack with shared color (per DESIGN §3.6).

    Layout (LSB → MSB):
      [Morton(row0, col0) :: Morton(row1, col1) :: Gray(q_ch0) :: Gray(q_ch1) :: ...]
    Total bits: 2 * (x_bits + y_bits) + sum(color_bits_per_channel).

    Both pixels share the SAME color (q_levels). DESIGN §3.6.4 disclaim:
    (p0, p1) swap redundancy not removed in this layout.

    Returns:
      [(row0, col0, q_levels), (row1, col1, q_levels)]  — same q_levels twice.
    """
    if x_bits != y_bits:
        raise NotImplementedError(
            f"Morton encoding currently requires x_bits == y_bits; "
            f"got x_bits={x_bits}, y_bits={y_bits}."
        )
    n_spatial_bits = x_bits + y_bits
    side_bits = x_bits
    side_mask = np.uint32((1 << side_bits) - 1)
    spatial_mask = np.uint64((1 << n_spatial_bits) - 1)
    z64 = z.astype(np.uint64)
    # pixel 0 Morton: bits [0, n_spatial_bits)
    spatial0 = (z64 & spatial_mask).astype(np.uint32)
    row0, col0 = morton_decode(spatial0)
    row0, col0 = row0 & side_mask, col0 & side_mask
    # pixel 1 Morton: bits [n_spatial_bits, 2 * n_spatial_bits)
    spatial1 = ((z64 >> np.uint64(n_spatial_bits)) & spatial_mask).astype(np.uint32)
    row1, col1 = morton_decode(spatial1)
    row1, col1 = row1 & side_mask, col1 & side_mask
    # shared color: bits [2 * n_spatial_bits, ...)
    q_levels = []
    shift = 2 * n_spatial_bits
    z32 = z.astype(np.uint32)
    for cb in color_bits_per_channel:
        g = (z32 >> np.uint32(shift)) & np.uint32((1 << cb) - 1)
        q_levels.append(gray_decode(g))
        shift += cb
    return [(row0, col0, q_levels), (row1, col1, q_levels)]


def encoding_roundtrip_sanity_2pix_corr(x_bits: int, y_bits: int,
                                         color_bits_per_channel,
                                         n_samples: int = 1024,
                                         seed: int = 0) -> bool:
    """decode ∘ encode = identity for 2-pixel correlated layout.
    Crash-loud sanity gate (DESIGN §3.6 implementation invariant)."""
    rng = np.random.default_rng(seed)
    n_spatial_bits = x_bits + y_bits
    n_total = 1 << (2 * n_spatial_bits + sum(color_bits_per_channel))
    z0 = rng.integers(0, n_total, size=n_samples, dtype=np.int64).astype(np.uint32)
    decoded = decode_state_2pixel_corr(z0, x_bits, y_bits, color_bits_per_channel)
    (row0, col0, q_levels), (row1, col1, _q1_same) = decoded
    # Both pixels must share identical q_levels (correlated layout invariant).
    z1 = morton_encode(row0, col0)
    z1 = z1 | (morton_encode(row1, col1) << np.uint32(n_spatial_bits))
    shift = 2 * n_spatial_bits
    for q, cb in zip(q_levels, color_bits_per_channel):
        z1 = z1 | (gray_encode(q) << np.uint32(shift))
        shift += cb
    return bool(np.array_equal(z0, z1))


# ============================================================
# Encoding: GPU-resident torch variants (hot path)
# ============================================================
# Identical math to the numpy versions above; operate on int64 GPU tensors.
# Used by the on-device _forward_batch to keep decode + preprocess + scatter
# on-GPU, eliminating ~4 CPU↔GPU sync points per batch on ImageNet (the
# bottleneck behind DataParallel's 21% utilization).


def _part1by1_torch(x: torch.Tensor) -> torch.Tensor:
    x = x & 0x0000FFFF
    x = (x | (x << 8)) & 0x00FF00FF
    x = (x | (x << 4)) & 0x0F0F0F0F
    x = (x | (x << 2)) & 0x33333333
    x = (x | (x << 1)) & 0x55555555
    return x


def _compact1by1_torch(x: torch.Tensor) -> torch.Tensor:
    x = x & 0x55555555
    x = (x | (x >> 1)) & 0x33333333
    x = (x | (x >> 2)) & 0x0F0F0F0F
    x = (x | (x >> 4)) & 0x00FF00FF
    x = (x | (x >> 8)) & 0x0000FFFF
    return x


def morton_decode_torch(m: torch.Tensor):
    col = _compact1by1_torch(m)
    row = _compact1by1_torch(m >> 1)
    return row, col


def gray_decode_torch(g: torch.Tensor) -> torch.Tensor:
    b = g ^ (g >> 1)
    b = b ^ (b >> 2)
    b = b ^ (b >> 4)
    b = b ^ (b >> 8)
    b = b ^ (b >> 16)
    return b


def decode_state_torch(z: torch.Tensor, x_bits: int, y_bits: int,
                        color_bits_per_channel):
    """GPU decode. z: (bs,) int64 on GPU. Returns (row, col, q_levels) all
    int64 GPU tensors on the same device. q_levels is a list, one tensor per
    color channel. Mirrors the numpy decode_state contract bit-for-bit."""
    if x_bits != y_bits:
        raise NotImplementedError(
            f"Morton encoding currently requires x_bits == y_bits "
            f"(symmetric grid); got x_bits={x_bits}, y_bits={y_bits}."
        )
    n_spatial_bits = x_bits + y_bits
    side_bits = x_bits
    spatial = z & ((1 << n_spatial_bits) - 1)
    row, col = morton_decode_torch(spatial)
    side_mask = (1 << side_bits) - 1
    row = row & side_mask
    col = col & side_mask
    q_levels = []
    shift = n_spatial_bits
    for cb in color_bits_per_channel:
        g = (z >> shift) & ((1 << cb) - 1)
        q_levels.append(gray_decode_torch(g))
        shift += cb
    return row, col, q_levels


def decode_state_multi_pixel_torch(z: torch.Tensor, x_bits: int, y_bits: int,
                                    color_bits_per_channel, n_pixels: int):
    """K = n_pixels concatenated single-pixel decodes on GPU."""
    bits_per_pixel = x_bits + y_bits + sum(color_bits_per_channel)
    mask = (1 << bits_per_pixel) - 1
    out = []
    for p in range(n_pixels):
        z_p = (z >> (p * bits_per_pixel)) & mask
        out.append(decode_state_torch(z_p, x_bits, y_bits, color_bits_per_channel))
    return out


def decode_state_2pixel_corr_torch(z: torch.Tensor, x_bits: int, y_bits: int,
                                    color_bits_per_channel):
    """GPU 2-pixel correlated decode (mirrors decode_state_2pixel_corr).
    Returns [(row0, col0, q_levels), (row1, col1, q_levels)] — q_levels shared."""
    if x_bits != y_bits:
        raise NotImplementedError(
            f"Morton encoding currently requires x_bits == y_bits; "
            f"got x_bits={x_bits}, y_bits={y_bits}."
        )
    n_spatial_bits = x_bits + y_bits
    side_bits = x_bits
    spatial_mask = (1 << n_spatial_bits) - 1
    side_mask = (1 << side_bits) - 1
    spatial0 = z & spatial_mask
    row0, col0 = morton_decode_torch(spatial0)
    row0, col0 = row0 & side_mask, col0 & side_mask
    spatial1 = (z >> n_spatial_bits) & spatial_mask
    row1, col1 = morton_decode_torch(spatial1)
    row1, col1 = row1 & side_mask, col1 & side_mask
    q_levels = []
    shift = 2 * n_spatial_bits
    for cb in color_bits_per_channel:
        g = (z >> shift) & ((1 << cb) - 1)
        q_levels.append(gray_decode_torch(g))
        shift += cb
    return [(row0, col0, q_levels), (row1, col1, q_levels)]


def encoding_roundtrip_torch_matches_numpy(x_bits: int, y_bits: int,
                                            color_bits_per_channel,
                                            device: torch.device,
                                            n_samples: int = 1024,
                                            seed: int = 0) -> bool:
    """torch decode == numpy decode on the same random samples. Sanity gate
    run once per sweep to guarantee the GPU hot path matches the numpy
    reference encoding bit-for-bit. Returns True on agreement."""
    rng = np.random.default_rng(seed)
    n_spatial_bits = x_bits + y_bits
    n_total = 1 << (n_spatial_bits + sum(color_bits_per_channel))
    z_np = rng.integers(0, n_total, size=n_samples, dtype=np.int64)
    row_np, col_np, q_np = decode_state(z_np.astype(np.uint32), x_bits, y_bits,
                                         color_bits_per_channel)
    z_t = torch.from_numpy(z_np).to(device=device, dtype=torch.int64)
    row_t, col_t, q_t = decode_state_torch(z_t, x_bits, y_bits, color_bits_per_channel)
    if not np.array_equal(row_np.astype(np.int64), row_t.cpu().numpy()):
        return False
    if not np.array_equal(col_np.astype(np.int64), col_t.cpu().numpy()):
        return False
    for q_n, q_g in zip(q_np, q_t):
        if not np.array_equal(q_n.astype(np.int64), q_g.cpu().numpy()):
            return False
    return True


# ============================================================
# Image selection: first model-correctly-classified image
# ============================================================

def select_correctly_classified_image(
    model: torch.nn.Module,
    images: np.ndarray,
    labels: np.ndarray,
    preprocess_image,
    device: torch.device,
    start_index: int = 0,
    scan_batch_size: int = 32,
):
    """Return (image_index, base_image, true_label, original_logits) for the
    first j >= start_index where argmax(model(image[j])) == label[j].

    `original_logits`: (n_classes,) float32 — model output on the clean image
    x_0. Saved in the h5 so downstream can compute confidence delta vs the
    attacked image, original-class confidence, etc.

    Scans `scan_batch_size` images per forward (default 32) instead of one at
    a time, eliminating ~30 ms × N kernel-launch overhead. Always FP32 to
    avoid borderline argmax flips during the cleanness test (autocast risk
    is independent from the landscape's precision mode).

    Raises RuntimeError if no correctly-classified image found.
    """
    model.eval()
    n = len(images)
    for chunk_start in range(start_index, n, scan_batch_size):
        chunk_end = min(chunk_start + scan_batch_size, n)
        # Build a (chunk_size, C, H, W) batch by stacking preprocessed images.
        batch = torch.stack(
            [preprocess_image(images[i]) for i in range(chunk_start, chunk_end)],
            dim=0,
        ).to(device)
        with torch.no_grad():
            logits = model(batch)  # (chunk_size, n_classes)
        preds = logits.argmax(1).cpu().numpy()
        for j, i in enumerate(range(chunk_start, chunk_end)):
            true_label = int(labels[i])
            if int(preds[j]) == true_label:
                original_logits = logits[j].cpu().numpy().astype(np.float32)
                return i, images[i].copy(), true_label, original_logits
    raise RuntimeError(
        f"No correctly-classified image in indices [{start_index}, {n})."
    )


# ============================================================
# Ez enumeration: 2^n forward passes
# ============================================================

def _forward_batch(
    model: torch.nn.Module,
    base_t: torch.Tensor,
    zs_t: torch.Tensor,
    true_label: int,
    x_bits: int,
    y_bits: int,
    color_bits_per_channel,
    preprocess_pixel_gpu,
    device: torch.device,
    autocast: bool,
    n_pixels: int = 1,
    buffer: torch.Tensor = None,
    b_idx_cache: torch.Tensor = None,
):
    """Forward a chunk of z indices on GPU end-to-end.

    Inputs are GPU tensors (no CPU↔GPU sync inside this function except for
    the optional final result transfer if caller chose to .cpu() afterwards).

      `zs_t`        (bs,) int64 GPU tensor — the state indices to enumerate.
      `base_t`      (C, H, W) FP32 GPU tensor — the clean image x_0.
      `preprocess_pixel_gpu(q_levels, device) → (bs, C) FP32 GPU tensor`.
      `buffer`      pre-allocated (max_bs, C, H, W) FP32 GPU tensor pre-filled
                    with base_t (caller is responsible). bs ≤ max_bs.
      `b_idx_cache` cached torch.arange(max_bs) on device; reused across calls
                    to skip the per-batch arange allocation.

    Pixel modifications are scattered into `buffer[:bs]`, forward runs there,
    then the modified positions are restored to base_t values so the next
    call sees a clean buffer. Returns (E_t, pred_t, conf_t) — GPU tensors,
    NOT numpy arrays. The caller is expected to either: (a) write each into
    a pre-allocated GPU output buffer indexed by global state index, then do
    one .cpu().numpy() at the end of the chunk; or (b) for short calibration
    sweeps, call .cpu().numpy() after each batch.
    """
    n_channels = len(color_bits_per_channel)
    height = base_t.shape[1]
    width = base_t.shape[2]
    bs = zs_t.numel()

    if n_pixels == 1:
        decoded = [decode_state_torch(zs_t, x_bits, y_bits, color_bits_per_channel)]
    elif n_pixels == -2:                    # correlated 2-pixel sentinel
        decoded = decode_state_2pixel_corr_torch(
            zs_t, x_bits, y_bits, color_bits_per_channel,
        )
    else:
        decoded = decode_state_multi_pixel_torch(
            zs_t, x_bits, y_bits, color_bits_per_channel, n_pixels=n_pixels,
        )

    if b_idx_cache is not None and b_idx_cache.numel() >= bs:
        b_idx = b_idx_cache[:bs]
    else:
        b_idx = torch.arange(bs, device=device, dtype=torch.int64)

    if buffer is not None:
        # Reused-buffer path: view into pre-allocated, base-filled scratch.
        # Caller guarantees buffer is "clean" at entry; we restore it before return.
        batch = buffer[:bs]
    else:
        # Fallback (no reusable buffer): one-shot alloc. Used by calibration and
        # occasional one-off callers where the alloc cost is amortized over few batches.
        batch = base_t.unsqueeze(0).expand(bs, n_channels, height, width).contiguous()

    # Cache (row, col) per scattered pixel so we can restore after forward
    # without re-decoding. row/col are int64 GPU tensors from decode_state_torch,
    # so the per-batch H2D transfer of r_idx/c_idx (the old hot-path bottleneck)
    # is gone entirely.
    modified_positions = []
    for (row, col, q_levels) in decoded:
        pixel_values = preprocess_pixel_gpu(q_levels, device)
        if pixel_values.shape != (bs, n_channels):
            raise ValueError(
                f"preprocess_pixel_gpu output shape {tuple(pixel_values.shape)} ≠ "
                f"({bs}, {n_channels})."
            )
        for ch in range(n_channels):
            batch[b_idx, ch, row, col] = pixel_values[:, ch]
        modified_positions.append((row, col))

    with torch.no_grad():
        if autocast and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(batch)
            logits = logits.float()  # Pull back to FP32 before margin/softmax.
        else:
            logits = model(batch)

    # Restore base_t values at modified positions so buffer is clean for next call.
    # Skipped when buffer is None (the alloc-fresh tensor is about to be freed).
    if buffer is not None:
        for (row, col) in modified_positions:
            for ch in range(n_channels):
                batch[b_idx, ch, row, col] = base_t[ch, row, col]

    # (E, pred, conf) all stay on GPU. Caller decides when to transfer to host.
    # topk(2) gives (max, runner-up) and indices in one op; if argmax == true,
    # max_other = top-2 else top-1. Avoids the (bs, n_classes-1) mask-index
    # alloc that used to cost ~16 MB per batch on ImageNet (n_classes=1000).
    top2_vals, top2_idx = logits.topk(2, dim=1)
    ell_true = logits[:, true_label]
    is_true_top1 = top2_idx[:, 0] == true_label
    max_other = torch.where(is_true_top1, top2_vals[:, 1], top2_vals[:, 0])
    E_t = (ell_true - max_other).to(torch.float32)
    pred_t = top2_idx[:, 0].to(torch.int32)
    # confidence = softmax(argmax_logit) via exp(max - logsumexp); no full
    # softmax tensor allocated.
    max_logit = top2_vals[:, 0]
    log_sum_exp = torch.logsumexp(logits, dim=1)
    conf_t = torch.exp(max_logit - log_sum_exp).to(torch.float32)

    return E_t, pred_t, conf_t


def _calibrate_sigma_E(
    model: torch.nn.Module,
    base_image: np.ndarray,
    true_label: int,
    x_bits: int,
    y_bits: int,
    color_bits_per_channel,
    preprocess_image,
    preprocess_pixel_gpu,
    device: torch.device,
    batch_size: int,
    n_pixels: int = 1,
    n_samples: int = 1000,
    seed: int = 0,
):
    """Estimate σ(E_16 - E_32) on `base_image` over `n_samples` random z indices.

    Used to pick the autocast_recheck boundary threshold ε = 4σ. Called once
    per (model, dataset) sweep before the production loop. Returns NaN on CPU
    (autocast no-op there). Cost: 2 × n_samples forwards (~2 sec).

    Note: any image works here; σ_E measures FP16 noise on the margin, not
    classifier correctness. A misclassified base image still gives a usable σ.
    """
    if device.type != "cuda":
        return float("nan")

    bits_per_pixel = x_bits + y_bits + sum(color_bits_per_channel)
    n_qubits = _compute_n_qubits(n_pixels, x_bits, y_bits, color_bits_per_channel)
    n_total = 1 << n_qubits
    n_samples = min(n_samples, n_total)
    rng = np.random.default_rng(seed)
    zs_np = rng.integers(0, n_total, size=n_samples, dtype=np.int64)
    zs_full = torch.from_numpy(zs_np).to(device=device, dtype=torch.int64)

    base_t = preprocess_image(base_image).to(device)
    model.eval()

    E_32 = np.zeros(n_samples, dtype=np.float32)
    E_16 = np.zeros(n_samples, dtype=np.float32)
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        z_chunk_t = zs_full[start:end]
        e32_t, _, _ = _forward_batch(
            model, base_t, z_chunk_t, true_label,
            x_bits, y_bits, color_bits_per_channel,
            preprocess_pixel_gpu, device, autocast=False, n_pixels=n_pixels,
        )
        e16_t, _, _ = _forward_batch(
            model, base_t, z_chunk_t, true_label,
            x_bits, y_bits, color_bits_per_channel,
            preprocess_pixel_gpu, device, autocast=True, n_pixels=n_pixels,
        )
        E_32[start:end] = e32_t.cpu().numpy()
        E_16[start:end] = e16_t.cpu().numpy()
    return float(np.std(E_16 - E_32))


def generate_Ez(
    model: torch.nn.Module,
    base_image: np.ndarray,
    true_label: int,
    x_bits: int,
    y_bits: int,
    color_bits_per_channel,
    preprocess_image,
    preprocess_pixel_gpu,
    device: torch.device,
    batch_size: int,
    n_pixels: int = 1,
    precision: str = "fp32",
    boundary_threshold: float = None,
):
    """Enumerate all 2^n K-pixel attacks (K = n_pixels) on a SINGLE GPU.

    For multi-GPU systems use _generate_Ez_multi_gpu (4× faster on 4× A100).

    precision modes:
      "fp32":             single FP32 pass (default; warmup datasets).
      "autocast":         single FP16 autocast pass, no recheck.
      "autocast_recheck": Pass 1 autocast + Pass 2 FP32 redo on |E| < ε states.
                          Safety valve: full FP32 redo if boundary > 5% of states.

    Returns:
      Ez:           (2^n,) float32 — ell_{y0} − max_{c ≠ y0} ell_c.
      predictions:  (2^n,) int32   — argmax class per state.
      confidences:  (2^n,) float32 — softmax of argmax per state.
      diag:         {"n_boundary_recomputed": int, "degraded_to_fp32": bool}.

    Output buffers stay on GPU during enumeration; we transfer to host once
    per landscape (16-132 MB → ~10-80 ms PCIe), eliminating the 3 syncs/batch
    that the old CPU-numpy slot-fill required.
    """
    if precision not in ("fp32", "autocast", "autocast_recheck"):
        raise ValueError(f"unknown precision mode: {precision!r}")
    if precision == "autocast_recheck":
        if boundary_threshold is None or not (
            np.isfinite(boundary_threshold) and boundary_threshold > 0
        ):
            raise ValueError(
                f"autocast_recheck requires positive finite boundary_threshold; "
                f"got {boundary_threshold!r}."
            )

    n_channels = len(color_bits_per_channel)
    bits_per_pixel = x_bits + y_bits + sum(color_bits_per_channel)
    n_qubits = _compute_n_qubits(n_pixels, x_bits, y_bits, color_bits_per_channel)
    n_total = 1 << n_qubits
    width = 1 << x_bits
    height = 1 << y_bits

    if n_qubits > 30:
        raise ValueError(
            f"n_qubits={n_qubits} > 30: state space {n_total:,} unreasonable."
        )

    base_t = preprocess_image(base_image).to(device)
    if tuple(base_t.shape) != (n_channels, height, width):
        raise ValueError(
            f"preprocess_image output shape {tuple(base_t.shape)} ≠ "
            f"({n_channels}, {height}, {width}) [(C, H, W)]."
        )

    use_autocast_pass1 = precision in ("autocast", "autocast_recheck")
    diag = {"n_boundary_recomputed": 0, "degraded_to_fp32": False}

    model.eval()

    # GPU output buffers — assemble Ez/pred/conf without per-batch host sync.
    # Sizes for n=22: 16+33+16=65 MB. For n=25: 132+264+132=528 MB. Trivial vs
    # 40 GB GPU mem. Final .cpu() transfers happen once per chunk at the end.
    Ez_t = torch.empty(n_total, dtype=torch.float32, device=device)
    pred_t = torch.empty(n_total, dtype=torch.int32, device=device)
    conf_t = torch.empty(n_total, dtype=torch.float32, device=device)

    effective_bs = min(batch_size, n_total)
    batch_buffer = (
        base_t.unsqueeze(0)
              .expand(effective_bs, n_channels, height, width)
              .contiguous()
    )
    # NHWC for RGB: matches cudnn's preferred Tensor Core kernel layout, ~1.5-2×
    # ResNet inference speedup. Grayscale (C=1) is layout-invariant — skip.
    if n_channels >= 3:
        batch_buffer = batch_buffer.to(memory_format=torch.channels_last)
    # Cache batch row indices: skip per-batch torch.arange alloc.
    b_idx_cache = torch.arange(effective_bs, device=device, dtype=torch.int64)

    # ---- Pass 1: full enumeration (autocast or fp32) ----
    n_batches_p1 = (n_total + batch_size - 1) // batch_size
    print_interval_p1 = max(1, n_batches_p1 // 10)
    pass1_label = "autocast" if use_autocast_pass1 else "fp32"
    print(f"  [Pass 1 / {pass1_label}] starting: {n_total:,} states, "
          f"{n_batches_p1:,} batches @ batch_size={batch_size}", flush=True)
    t0_p1 = time.time()
    for batch_idx, start in enumerate(range(0, n_total, batch_size)):
        end = min(start + batch_size, n_total)
        zs_t = torch.arange(start, end, device=device, dtype=torch.int64)
        e_t, p_t, c_t = _forward_batch(
            model, base_t, zs_t, true_label,
            x_bits, y_bits, color_bits_per_channel,
            preprocess_pixel_gpu, device,
            autocast=use_autocast_pass1, n_pixels=n_pixels,
            buffer=batch_buffer, b_idx_cache=b_idx_cache,
        )
        Ez_t[start:end] = e_t
        pred_t[start:end] = p_t
        conf_t[start:end] = c_t
        if (batch_idx + 1) % print_interval_p1 == 0 or batch_idx + 1 == n_batches_p1:
            elapsed = time.time() - t0_p1
            progress = (batch_idx + 1) / n_batches_p1
            eta = elapsed / progress - elapsed
            print(f"  [Pass 1 / {pass1_label}] batch {batch_idx+1}/{n_batches_p1} "
                  f"({progress*100:.0f}%) elapsed={elapsed:.0f}s eta={eta:.0f}s",
                  flush=True)

    # ---- Pass 2: FP32 boundary recompute (autocast_recheck only) ----
    if precision == "autocast_recheck":
        # Compute boundary mask on GPU then index.
        abs_E = Ez_t.abs()
        boundary_mask = abs_E < boundary_threshold
        boundary_idx_t = torch.nonzero(boundary_mask, as_tuple=True)[0]
        n_boundary = boundary_idx_t.numel()
        boundary_frac = n_boundary / n_total
        print(f"  [Pass 2 / fp32] boundary band |E|<{boundary_threshold:.4f}: "
              f"{n_boundary:,}/{n_total:,} ({boundary_frac*100:.2f}%)", flush=True)

        fp32_bs = max(1, batch_size // FP32_BATCH_DIVISOR)
        if boundary_frac > BOUNDARY_DEGRADE_FRACTION:
            # Safety valve: full FP32 redo.
            n_batches_sv = (n_total + fp32_bs - 1) // fp32_bs
            print(
                f"  [precision] boundary fraction {boundary_frac*100:.2f}% > "
                f"{BOUNDARY_DEGRADE_FRACTION*100:.0f}%; degrading to full FP32 "
                f"(fp32_batch={fp32_bs})",
                flush=True,
            )
            print_interval_sv = max(1, n_batches_sv // 10)
            t0_sv = time.time()
            for batch_idx, start in enumerate(range(0, n_total, fp32_bs)):
                end = min(start + fp32_bs, n_total)
                zs_t = torch.arange(start, end, device=device, dtype=torch.int64)
                e_t, p_t, c_t = _forward_batch(
                    model, base_t, zs_t, true_label,
                    x_bits, y_bits, color_bits_per_channel,
                    preprocess_pixel_gpu, device,
                    autocast=False, n_pixels=n_pixels,
                    buffer=batch_buffer, b_idx_cache=b_idx_cache,
                )
                Ez_t[start:end] = e_t
                pred_t[start:end] = p_t
                conf_t[start:end] = c_t
                if (batch_idx + 1) % print_interval_sv == 0 or batch_idx + 1 == n_batches_sv:
                    elapsed = time.time() - t0_sv
                    progress = (batch_idx + 1) / n_batches_sv
                    eta = elapsed / progress - elapsed
                    print(f"  [Safety FP32] batch {batch_idx+1}/{n_batches_sv} "
                          f"({progress*100:.0f}%) elapsed={elapsed:.0f}s eta={eta:.0f}s",
                          flush=True)
            diag["degraded_to_fp32"] = True
        elif n_boundary > 0:
            n_batches_p2 = (n_boundary + fp32_bs - 1) // fp32_bs
            t0_p2 = time.time()
            for start in range(0, n_boundary, fp32_bs):
                end = min(start + fp32_bs, n_boundary)
                zs_t = boundary_idx_t[start:end]
                e_t, p_t, c_t = _forward_batch(
                    model, base_t, zs_t, true_label,
                    x_bits, y_bits, color_bits_per_channel,
                    preprocess_pixel_gpu, device,
                    autocast=False, n_pixels=n_pixels,
                    buffer=batch_buffer, b_idx_cache=b_idx_cache,
                )
                Ez_t[zs_t] = e_t
                pred_t[zs_t] = p_t
                conf_t[zs_t] = c_t
            diag["n_boundary_recomputed"] = n_boundary
            print(f"  [Pass 2 / fp32] done {n_batches_p2} batches in "
                  f"{time.time()-t0_p2:.0f}s", flush=True)

    # Single bulk transfer to host at end of landscape.
    Ez = Ez_t.cpu().numpy()
    predictions = pred_t.cpu().numpy()
    confidences = conf_t.cpu().numpy()

    del batch_buffer, b_idx_cache, Ez_t, pred_t, conf_t
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return Ez, predictions, confidences, diag


# ============================================================
# Multi-GPU enumeration: 1 worker process per GPU, state-sharded
# ============================================================
# State-shard parallelism. Each worker holds its own model on cuda:rank,
# its own batch_buffer, its own GPU output buffers. No inter-GPU communication
# during enumeration. mp.Queue carries (image_idx, indices, autocast, ...) ->
# worker computes Ez_chunk + pred_chunk + conf_chunk -> queue back to main.
#
# Targets the 4× A100 PCIE 40GB / vast.ai topology. DataParallel — which
# scattered batches on cuda:0 and serialized Python decode under the GIL —
# is replaced. No torch.compile, no DDP (forward-only inference, FR §4).


def _ez_worker(rank, work_q, result_q, init_payload):
    """Long-lived worker pinned to cuda:rank. Loads its own model copy and
    a buffer; loops on work items until poison-pilled.

    init_payload (dict, all picklable):
      loader_kind: which model loader to call (e.g. "imagenet_M6")
      spec_pruned: dict of {x_bits, y_bits, color_bits_per_channel,
                            preprocess_image, preprocess_pixel_gpu}
      scripts_dir: directory containing cnn_loaders.py / mlp_grayscale.py for
                   sys.path injection so child imports resolve.
    """
    import os
    import sys
    import signal
    import traceback
    try:
        # Parent-death signal: kernel SIGKILLs this worker if main dies (any
        # cause — SIGKILL, crash, OOM-killer). Without this, daemon=True alone
        # is not enough; workers re-parent to PID 1 and orphan, holding GPU
        # memory until manually reaped. Linux only; silent no-op elsewhere.
        try:
            import ctypes
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            PR_SET_PDEATHSIG = 1
            libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
        except Exception:
            pass

        sys.path.insert(0, init_payload["scripts_dir"])

        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        torch.backends.cudnn.benchmark = True

        loader_kind = init_payload["loader_kind"]
        if loader_kind == "uci_mlp":
            from mlp_grayscale import load_grayscale_mlp, uci_weights_path
            model, _info = load_grayscale_mlp(uci_weights_path(), device=str(device))
        elif loader_kind == "usps_mlp":
            from mlp_grayscale import load_grayscale_mlp, usps_weights_path
            model, _info = load_grayscale_mlp(usps_weights_path(), device=str(device))
        elif loader_kind == "cifar10_M1":
            from cnn_loaders import load_cifar10_resnet20
            model, _info = load_cifar10_resnet20(device=str(device))
        elif loader_kind == "cifar10_M2":
            from cnn_loaders import load_cifar10_wrn28_10_wang2023
            model, _info = load_cifar10_wrn28_10_wang2023(device=str(device))
        elif loader_kind == "tinyimagenet_M4":
            from cnn_loaders import load_tinyimagenet_resnet50
            model, _info = load_tinyimagenet_resnet50(device=str(device))
        elif loader_kind == "imagenet_M5":
            from cnn_loaders import load_imagenet_resnet50_v2
            model, _info = load_imagenet_resnet50_v2(device=str(device))
        elif loader_kind == "imagenet_M6":
            from cnn_loaders import load_imagenet_salman2020
            model, _info = load_imagenet_salman2020(device=str(device))
        elif loader_kind == "imagenet_M7":
            from cnn_loaders import load_imagenet_vit_b16_timm
            model, _info = load_imagenet_vit_b16_timm(device=str(device))
        else:
            raise RuntimeError(f"unknown loader_kind: {loader_kind!r}")
        model.eval()

        spec = init_payload["spec_pruned"]
        x_bits = spec["x_bits"]
        y_bits = spec["y_bits"]
        color_bits = tuple(spec["color_bits_per_channel"])
        preprocess_image = spec["preprocess_image"]
        preprocess_pixel_gpu = spec["preprocess_pixel_gpu"]
        n_channels = len(color_bits)

        # NHWC (channels_last) memory format: A100 Tensor Cores fetch all
        # color channels of one pixel at adjacent addresses, which matches
        # cudnn's preferred conv kernel layout. Typical ResNet inference
        # speedup 1.5-2×. Only meaningful for RGB (C >= 3); grayscale (C=1)
        # has identical layout in either format. ViT (M7) is Linear-heavy
        # and benefits less, but the conversion is a no-op on Linear layers
        # so still safe.
        use_channels_last = (n_channels >= 3)
        if use_channels_last:
            model = model.to(memory_format=torch.channels_last)

        # Per-image cache and reusable scratch.
        cached_image_idx = -1
        base_t = None
        batch_buffer = None
        b_idx_cache = None
        cur_buffer_bs = 0

        result_q.put(("ready", rank, None))

        while True:
            item = work_q.get()
            if item is None:
                break

            request_id = item["request_id"]
            image_idx = item["image_idx"]
            base_image = item["base_image"]
            true_label = item["true_label"]
            indices_np = item["indices"]
            autocast = item["autocast"]
            batch_size = item["batch_size"]
            n_pixels = item["n_pixels"]

            n_states = len(indices_np)
            if n_states == 0:
                result_q.put(("done", rank, request_id,
                              np.zeros(0, dtype=np.float32),
                              np.zeros(0, dtype=np.int32),
                              np.zeros(0, dtype=np.float32)))
                continue

            # Rebuild base_t when image changes (cheap: ~1 ms per landscape).
            if image_idx != cached_image_idx:
                base_t = preprocess_image(base_image).to(device)
                cached_image_idx = image_idx
                # Buffer is filled with base_t — must refill on image change.
                if batch_buffer is not None:
                    batch_buffer.copy_(base_t.unsqueeze(0))

            height = base_t.shape[1]
            width = base_t.shape[2]
            effective_bs = min(batch_size, n_states)

            # (Re)allocate buffer if needed.
            if batch_buffer is None or cur_buffer_bs < effective_bs:
                batch_buffer = (
                    base_t.unsqueeze(0)
                          .expand(effective_bs, n_channels, height, width)
                          .contiguous()
                )
                if use_channels_last:
                    batch_buffer = batch_buffer.to(
                        memory_format=torch.channels_last
                    )
                b_idx_cache = torch.arange(effective_bs, device=device,
                                            dtype=torch.int64)
                cur_buffer_bs = effective_bs

            # GPU output buffers for this work item.
            Ez_t = torch.empty(n_states, dtype=torch.float32, device=device)
            pred_t = torch.empty(n_states, dtype=torch.int32, device=device)
            conf_t = torch.empty(n_states, dtype=torch.float32, device=device)

            indices_t_full = torch.from_numpy(indices_np).to(
                device=device, dtype=torch.int64
            )

            for start in range(0, n_states, batch_size):
                end = min(start + batch_size, n_states)
                zs_t = indices_t_full[start:end]
                e_t, p_t, c_t = _forward_batch(
                    model, base_t, zs_t, true_label,
                    x_bits, y_bits, color_bits,
                    preprocess_pixel_gpu, device,
                    autocast=autocast, n_pixels=n_pixels,
                    buffer=batch_buffer, b_idx_cache=b_idx_cache,
                )
                Ez_t[start:end] = e_t
                pred_t[start:end] = p_t
                conf_t[start:end] = c_t

            # Single bulk D2H transfer at end of work item.
            Ez_chunk = Ez_t.cpu().numpy()
            pred_chunk = pred_t.cpu().numpy()
            conf_chunk = conf_t.cpu().numpy()

            del Ez_t, pred_t, conf_t, indices_t_full

            result_q.put(("done", rank, request_id, Ez_chunk, pred_chunk, conf_chunk))
    except Exception as e:
        tb = traceback.format_exc()
        try:
            result_q.put(("error", rank, str(e), tb))
        except Exception:
            pass


class _EzWorkerPool:
    """Thin manager around N spawn-context workers, each pinned to one GPU.
    Persistent across landscapes within a sweep."""

    def __init__(self, n_gpus: int, init_payload: dict):
        self.n_gpus = n_gpus
        ctx = torch.multiprocessing.get_context("spawn")
        self.work_q = ctx.Queue()
        self.result_q = ctx.Queue()
        self.workers = []
        for rank in range(n_gpus):
            p = ctx.Process(
                target=_ez_worker,
                args=(rank, self.work_q, self.result_q, init_payload),
                daemon=True,
            )
            p.start()
            self.workers.append(p)
        # Wait for ready.
        ready = 0
        while ready < n_gpus:
            msg = self.result_q.get()
            tag = msg[0]
            if tag == "error":
                _, rank, err, tb = msg
                self.shutdown()
                raise RuntimeError(f"worker {rank} init failed: {err}\n{tb}")
            assert tag == "ready"
            ready += 1
        print(f"[Pool] {n_gpus} GPU workers ready", flush=True)
        self._req_counter = 0

    def _next_request_id(self) -> int:
        self._req_counter += 1
        return self._req_counter

    def shutdown(self):
        for _ in self.workers:
            try:
                self.work_q.put(None)
            except Exception:
                pass
        for w in self.workers:
            w.join(timeout=10)
            if w.is_alive():
                w.terminate()
        self.workers = []

    def run_indices(self, image_idx, base_image, true_label, indices,
                    autocast, batch_size, n_pixels):
        """Shard `indices` (numpy int64) across workers; collect results.

        Returns (Ez_chunk, pred_chunk, conf_chunk) — numpy arrays of length
        len(indices), in the SAME order as the input indices array. Caller
        slots into the global Ez via Ez[indices] = Ez_chunk.
        """
        n = len(indices)
        if n == 0:
            return (np.zeros(0, dtype=np.float32),
                    np.zeros(0, dtype=np.int32),
                    np.zeros(0, dtype=np.float32))

        chunks = np.array_split(indices, self.n_gpus)
        chunk_starts = np.cumsum([0] + [len(c) for c in chunks])

        request_id = self._next_request_id()
        for rank, chunk in enumerate(chunks):
            self.work_q.put({
                "op": "compute",
                "request_id": (request_id, rank),
                "image_idx": image_idx,
                "base_image": base_image,
                "true_label": true_label,
                "indices": chunk,
                "autocast": autocast,
                "batch_size": batch_size,
                "n_pixels": n_pixels,
            })

        Ez = np.empty(n, dtype=np.float32)
        pred = np.empty(n, dtype=np.int32)
        conf = np.empty(n, dtype=np.float32)
        n_received = 0
        while n_received < self.n_gpus:
            msg = self.result_q.get()
            tag = msg[0]
            if tag == "error":
                _, worker_rank, err, tb = msg
                raise RuntimeError(f"worker {worker_rank} error: {err}\n{tb}")
            assert tag == "done"
            _, worker_rank, req_id_recv, e_c, p_c, c_c = msg
            if req_id_recv[0] != request_id:
                raise RuntimeError(
                    f"stale result from worker {worker_rank}: "
                    f"got req {req_id_recv}, expected ({request_id}, *)"
                )
            # The chunk's intended slot is encoded in request_id[1] (the slice
            # index assigned at submit time), NOT in worker_rank. Workers pull
            # items from a shared queue in arrival order, so any worker may
            # process any chunk; the chunk's identity stays with the work item.
            # Using worker_rank here was the Pass-2 broadcast bug (manifest only
            # for unequal split sizes; Pass-1 chunks are equal so it hid).
            chunk_idx = req_id_recv[1]
            sl = slice(int(chunk_starts[chunk_idx]),
                       int(chunk_starts[chunk_idx + 1]))
            Ez[sl] = e_c
            pred[sl] = p_c
            conf[sl] = c_c
            n_received += 1
        return Ez, pred, conf


def _generate_Ez_multi_gpu(
    pool: _EzWorkerPool,
    base_image: np.ndarray,
    true_label: int,
    x_bits: int,
    y_bits: int,
    color_bits_per_channel,
    batch_size: int,
    n_pixels: int = 1,
    precision: str = "fp32",
    boundary_threshold: float = None,
    image_idx: int = -1,
):
    """Multi-GPU drop-in for generate_Ez. Routes Pass 1 + Pass 2 + safety
    valve through the worker pool. Output / contract bit-identical to
    generate_Ez (caller cannot tell the two apart from the return shape).
    """
    if precision not in ("fp32", "autocast", "autocast_recheck"):
        raise ValueError(f"unknown precision mode: {precision!r}")
    if precision == "autocast_recheck":
        if boundary_threshold is None or not (
            np.isfinite(boundary_threshold) and boundary_threshold > 0
        ):
            raise ValueError(
                f"autocast_recheck requires positive finite boundary_threshold; "
                f"got {boundary_threshold!r}."
            )

    bits_per_pixel = x_bits + y_bits + sum(color_bits_per_channel)
    n_qubits = _compute_n_qubits(n_pixels, x_bits, y_bits, color_bits_per_channel)
    n_total = 1 << n_qubits
    if n_qubits > 30:
        raise ValueError(
            f"n_qubits={n_qubits} > 30: state space {n_total:,} unreasonable."
        )

    use_autocast_pass1 = precision in ("autocast", "autocast_recheck")
    diag = {"n_boundary_recomputed": 0, "degraded_to_fp32": False}

    Ez = np.empty(n_total, dtype=np.float32)
    predictions = np.empty(n_total, dtype=np.int32)
    confidences = np.empty(n_total, dtype=np.float32)

    pass1_label = "autocast" if use_autocast_pass1 else "fp32"
    print(f"  [Pass 1 / {pass1_label} | {pool.n_gpus}-GPU] starting: "
          f"{n_total:,} states sharded across {pool.n_gpus} GPUs "
          f"@ batch_size={batch_size} per worker", flush=True)
    t0 = time.time()
    all_indices = np.arange(n_total, dtype=np.int64)
    e_full, p_full, c_full = pool.run_indices(
        image_idx, base_image, true_label, all_indices,
        autocast=use_autocast_pass1, batch_size=batch_size, n_pixels=n_pixels,
    )
    Ez[:] = e_full
    predictions[:] = p_full
    confidences[:] = c_full
    elapsed = time.time() - t0
    states_per_sec = n_total / max(elapsed, 1e-9)
    print(f"  [Pass 1 / {pass1_label} | {pool.n_gpus}-GPU] done in "
          f"{elapsed:.1f}s ({states_per_sec/1e6:.2f}M states/s)", flush=True)

    if precision == "autocast_recheck":
        boundary_idx = np.where(np.abs(Ez) < boundary_threshold)[0]
        n_boundary = len(boundary_idx)
        boundary_frac = n_boundary / n_total
        print(f"  [Pass 2 / fp32 | {pool.n_gpus}-GPU] boundary band "
              f"|E|<{boundary_threshold:.4f}: "
              f"{n_boundary:,}/{n_total:,} ({boundary_frac*100:.2f}%)",
              flush=True)

        if boundary_frac > BOUNDARY_DEGRADE_FRACTION:
            print(
                f"  [precision] boundary fraction {boundary_frac*100:.2f}% > "
                f"{BOUNDARY_DEGRADE_FRACTION*100:.0f}%; degrading to full FP32",
                flush=True,
            )
            t0 = time.time()
            e_full, p_full, c_full = pool.run_indices(
                image_idx, base_image, true_label, all_indices,
                autocast=False, batch_size=batch_size, n_pixels=n_pixels,
            )
            Ez[:] = e_full
            predictions[:] = p_full
            confidences[:] = c_full
            elapsed = time.time() - t0
            print(f"  [Safety FP32 | {pool.n_gpus}-GPU] done in "
                  f"{elapsed:.1f}s", flush=True)
            diag["degraded_to_fp32"] = True
        elif n_boundary > 0:
            t0 = time.time()
            indices_p2 = boundary_idx.astype(np.int64)
            e_chunk, p_chunk, c_chunk = pool.run_indices(
                image_idx, base_image, true_label, indices_p2,
                autocast=False, batch_size=batch_size, n_pixels=n_pixels,
            )
            Ez[boundary_idx] = e_chunk
            predictions[boundary_idx] = p_chunk
            confidences[boundary_idx] = c_chunk
            diag["n_boundary_recomputed"] = n_boundary
            elapsed = time.time() - t0
            print(f"  [Pass 2 / fp32 | {pool.n_gpus}-GPU] done in "
                  f"{elapsed:.1f}s", flush=True)

    return Ez, predictions, confidences, diag


def extract_solutions(Ez, predictions, confidences):
    """Return (z_arr, attacked_class_arr, confidence_arr) for states with Ez < 0."""
    sol_idx = np.where(Ez < 0)[0]
    return sol_idx, predictions[sol_idx], confidences[sol_idx]


# ============================================================
# Writers: HDF5 (Ez only) + CSV (successful solutions)
# ============================================================

def write_Ez_h5(
    output_path,
    Ez: np.ndarray,
    true_label: int,
    image_index: int,
    x_bits: int,
    y_bits: int,
    color_bits_per_channel,
    original_logits: np.ndarray,
    n_pixels: int = 1,
    extra_metadata: dict = None,
):
    """Write Ez landscape to HDF5. Schema (locked 2026-04-26):
      Datasets:
        Ez               (2^n,) float32 — UNIQUE landscape vector.
        original_logits  (n_classes,) float32 — model logits on clean x_0.
      Group metadata/: image_index, true_label, n_qubits, x_bits, y_bits,
                       color_bits_per_channel, n_pixels, n_solutions, rho,
                       energy_convention.
    """
    n_qubits = _compute_n_qubits(n_pixels, x_bits, y_bits, color_bits_per_channel)
    n_total = 1 << n_qubits
    n_solutions = int(np.sum(Ez < 0))
    rho = n_solutions / n_total

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic write: write to .tmp.<name>, then os.rename → POSIX-atomic.
    # Crash mid-write leaves a .tmp.* file but no final h5; auto-resume's
    # regex `^img\d+\.h5$` skips .tmp.* and retries the image. Avoids the
    # "corrupted h5 silently accepted by auto-resume" failure mode.
    tmp_path = output_path.with_name(f".tmp.{output_path.name}")
    try:
        with h5py.File(tmp_path, "w") as f:
            f.create_dataset("Ez", data=Ez.astype(np.float32), compression="gzip")
            f.create_dataset("original_logits", data=original_logits.astype(np.float32))
            m = f.create_group("metadata")
            m.attrs["image_index"] = int(image_index)
            m.attrs["true_label"] = int(true_label)
            m.attrs["n_qubits"] = int(n_qubits)
            m.attrs["x_bits"] = int(x_bits)
            m.attrs["y_bits"] = int(y_bits)
            m.attrs["color_bits_per_channel"] = np.asarray(
                color_bits_per_channel, dtype=np.int32
            )
            m.attrs["n_pixels"] = int(n_pixels)
            m.attrs["n_solutions"] = int(n_solutions)
            m.attrs["rho"] = float(rho)
            m.attrs["energy_convention"] = (
                "E(z) = ell_{y0}(x0 ⊕ z) − max_{c ≠ y0} ell_c(x0 ⊕ z); "
                "E < 0 ⟺ attack success (untargeted)"
            )
            if extra_metadata:
                for k, v in extra_metadata.items():
                    m.attrs[k] = v
        tmp_path.replace(output_path)  # POSIX-atomic rename
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def write_solutions_csv(output_path, z_arr, attacked_class_arr, confidence_arr):
    """Write successful-attack table: columns [z, attacked_class, confidence].

    Atomic via tmp+rename (same pattern as write_Ez_h5).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".tmp.{output_path.name}")
    try:
        with open(tmp_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["z", "attacked_class", "confidence"])
            for z, c, conf in zip(z_arr, attacked_class_arr, confidence_arr):
                w.writerow([int(z), int(c), float(conf)])
        tmp_path.replace(output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def write_base_image_png(output_path, image_uint8):
    """Save the clean base image x_0 as a PNG (visualization sidecar).

    Auto-detects layout:
      (H, W)    grayscale; if max <= 15 (e.g. UCI 4-bit) scale ×17 → 0–255.
      (H, W, 3) RGB 0–255 direct.
    Other shapes raise.
    """
    from PIL import Image
    arr = np.asarray(image_uint8)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if arr.ndim == 2:
        if arr.max() <= 15:
            arr = (arr.astype(np.uint16) * 17).clip(0, 255).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8)
        Image.fromarray(arr, mode="L").save(output_path)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        Image.fromarray(arr.astype(np.uint8), mode="RGB").save(output_path)
    else:
        raise ValueError(
            f"write_base_image_png: unsupported shape {arr.shape} "
            f"(expected (H,W) or (H,W,3))."
        )


# ============================================================
# Top-level: produce one landscape into output_dir (paired h5 + csv)
# ============================================================

def produce_one_landscape(
    model: torch.nn.Module,
    images: np.ndarray,
    labels: np.ndarray,
    output_dir,
    x_bits: int,
    y_bits: int,
    color_bits_per_channel,
    preprocess_image,
    preprocess_pixel_gpu,
    device: torch.device,
    batch_size: int = 4096,
    start_index: int = 0,
    extra_metadata: dict = None,
    filename_prefix: str = "img",
    on_image_attempted=None,
    n_pixels: int = 1,
    precision: str = "fp32",
    boundary_threshold: float = None,
    pool: "_EzWorkerPool" = None,
):
    """Find one (correctly-classified, rho > 0) image, write paired .h5 + .csv + .png.

    Output naming: <output_dir>/<filename_prefix><image_idx:04d>.{h5,csv,png}.
    For n_pixels > 1 the state space is 2^{n_pixels × bits_per_pixel}.
    Returns (image_index, rho). Raises RuntimeError if image source exhausted.

    If `pool` is supplied, enumeration is sharded across the pool's GPUs via
    `_generate_Ez_multi_gpu`. Otherwise the single-GPU `generate_Ez` runs on
    `device`. Both paths produce identical Ez output up to FP16 noise.

    `precision` and `boundary_threshold` are forwarded to the chosen
    enumerator. Runtime diagnostics (precision_mode, eps_used,
    n_boundary_recomputed, degraded_to_fp32) are merged into the h5 metadata.
    """
    if not encoding_roundtrip_sanity(x_bits, y_bits, color_bits_per_channel):
        raise RuntimeError("Encoding roundtrip failed; refusing to enumerate.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cursor = start_index
    while True:
        image_idx, base_image, true_label, original_logits = \
            select_correctly_classified_image(
                model, images, labels, preprocess_image, device, start_index=cursor,
            )
        print(f"[Image {image_idx:04d}] starting enumeration "
              f"(true_label={true_label}, scan resumed cursor={cursor})", flush=True)
        t_img_start = time.time()
        if pool is not None:
            Ez, predictions, confidences, diag = _generate_Ez_multi_gpu(
                pool, base_image, true_label,
                x_bits, y_bits, color_bits_per_channel,
                batch_size,
                n_pixels=n_pixels,
                precision=precision,
                boundary_threshold=boundary_threshold,
                image_idx=image_idx,
            )
        else:
            Ez, predictions, confidences, diag = generate_Ez(
                model, base_image, true_label,
                x_bits, y_bits, color_bits_per_channel,
                preprocess_image, preprocess_pixel_gpu,
                device, batch_size,
                n_pixels=n_pixels,
                precision=precision,
                boundary_threshold=boundary_threshold,
            )
        n_solutions = int(np.sum(Ez < 0))
        n_total_states = 1 << _compute_n_qubits(n_pixels, x_bits, y_bits, color_bits_per_channel)
        rho_str = f"{n_solutions / n_total_states:.4e}" if n_solutions > 0 else "0"
        print(f"[Image {image_idx:04d}] done in {time.time()-t_img_start:.0f}s, "
              f"M={n_solutions}, rho={rho_str}, "
              f"n_boundary_recomputed={diag['n_boundary_recomputed']}, "
              f"degraded={diag['degraded_to_fp32']}", flush=True)
        if n_solutions > 0:
            rho = n_solutions / (1 << _compute_n_qubits(n_pixels, x_bits, y_bits, color_bits_per_channel))
            stem = f"{filename_prefix}{image_idx:04d}"
            metadata_with_diag = dict(extra_metadata or {})
            metadata_with_diag["precision_mode"] = precision
            # boundary_threshold is None for fp32 / autocast modes (no Pass 2);
            # serialize as NaN so the h5 attr type is consistent across modes.
            metadata_with_diag["eps_used"] = (
                float(boundary_threshold) if boundary_threshold is not None
                else float("nan")
            )
            metadata_with_diag["n_boundary_recomputed"] = int(diag["n_boundary_recomputed"])
            metadata_with_diag["degraded_to_fp32"] = bool(diag["degraded_to_fp32"])
            # Write order: PNG → CSV → H5 LAST. Auto-resume detects success
            # solely by the h5 file's presence (regex `^img\d+\.h5$`), so
            # writing it last guarantees that if an h5 exists, both sidecars
            # also exist (no orphan-h5 case where csv/png are missing).
            write_base_image_png(output_dir / f"{stem}.png", base_image)
            sol_z, sol_class, sol_conf = extract_solutions(Ez, predictions, confidences)
            write_solutions_csv(
                output_dir / f"{stem}.csv",
                sol_z, sol_class, sol_conf,
            )
            write_Ez_h5(
                output_dir / f"{stem}.h5",
                Ez, true_label, image_idx,
                x_bits, y_bits, color_bits_per_channel,
                original_logits,
                n_pixels=n_pixels,
                extra_metadata=metadata_with_diag,
            )
            if on_image_attempted is not None:
                on_image_attempted(image_idx, "success")
            return image_idx, rho
        if on_image_attempted is not None:
            on_image_attempted(image_idx, "rho_zero")
        cursor = image_idx + 1


# ============================================================
# Dataset dispatchers (UCI / USPS)
# ============================================================

def _load_uci_test_set():
    """sklearn load_digits → (test_images: (N, 8, 8) uint8 in [0,15], test_labels: (N,))."""
    from sklearn.datasets import load_digits
    d = load_digits()
    X = np.clip(d.data, 0, 15).astype(np.uint8).reshape(-1, 8, 8)
    y = d.target.astype(np.int64)
    n_train = int(len(X) * 0.8)
    return X[n_train:], y[n_train:]


def _uci_preprocess_image(image_uint8):
    arr = image_uint8.astype(np.float32) / 15.0
    return torch.from_numpy(arr).unsqueeze(0)  # (1, 8, 8)


def _uci_preprocess_pixel(q_levels):
    q = q_levels[0].astype(np.float32) / 15.0
    return torch.from_numpy(q).unsqueeze(1)  # (bs, 1)


def _uci_preprocess_pixel_gray1(q_levels):
    """Gray1 full-toggle: q ∈ {0, 1} → pix ∈ {0.0, 1.0}. Pure black / pure
    white endpoints of the [0, 1] grayscale range, paper-faithful Sparse-RS
    L0 alignment for grayscale (single-channel analog of cifar10_rgb111
    cube-corner attack)."""
    q = q_levels[0].astype(np.float32)
    return torch.from_numpy(q).unsqueeze(1)  # (bs, 1)


def _load_usps_test_set(cache_dir):
    """torchvision USPS test → (images: (N, 16, 16) uint8, labels: (N,))."""
    import torchvision
    ds = torchvision.datasets.USPS(
        root=str(cache_dir), train=False, download=True, transform=None
    )
    xs, ys = [], []
    for img, lbl in ds:
        a = np.array(img, dtype=np.uint8)
        if a.shape != (16, 16):
            from PIL import Image as _PIL
            img = img.resize((16, 16), _PIL.BILINEAR)
            a = np.array(img, dtype=np.uint8)
        xs.append(a)
        ys.append(int(lbl))
    return np.stack(xs), np.array(ys, dtype=np.int64)


def _usps_preprocess_image(image_uint8):
    arr = image_uint8.astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)  # (1, 16, 16)


def _usps_preprocess_pixel(q_levels):
    q = q_levels[0].astype(np.float32) / 255.0
    return torch.from_numpy(q).unsqueeze(1)  # (bs, 1)


def _usps_preprocess_pixel_gray1(q_levels):
    """Gray1 full-toggle: q ∈ {0, 1} → pix ∈ {0.0, 1.0}. See uci gray1."""
    q = q_levels[0].astype(np.float32)
    return torch.from_numpy(q).unsqueeze(1)  # (bs, 1)


# CIFAR-10 RGB 32×32, n=19 = 10-bit Morton + 9-bit Gray RGB 3-3-3
_CIFAR10_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
_CIFAR10_STD  = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)


def _load_cifar10_test_set(cache_dir):
    """torchvision CIFAR-10 test set → (N, 32, 32, 3) uint8 HWC + labels."""
    import torchvision
    ds = torchvision.datasets.CIFAR10(
        root=str(cache_dir), train=False, download=True, transform=None
    )
    xs, ys = [], []
    for img, lbl in ds:
        xs.append(np.array(img, dtype=np.uint8))     # PIL → (32, 32, 3)
        ys.append(int(lbl))
    return np.stack(xs), np.array(ys, dtype=np.int64)


def _cifar10_preprocess_image(image_uint8):
    """(32, 32, 3) uint8 HWC → (3, 32, 32) float32 tensor, CIFAR-normalized."""
    chw = image_uint8.astype(np.float32).transpose(2, 0, 1) / 255.0  # (3, H, W)
    chw = (chw - _CIFAR10_MEAN.reshape(3, 1, 1)) / _CIFAR10_STD.reshape(3, 1, 1)
    return torch.from_numpy(chw)


def _cifar10_preprocess_pixel_111(q_levels):
    """[q_R, q_G, q_B] each (bs,) uint32 (0..1) → (bs, 3) CIFAR-normalized.
    Full-toggle: q ∈ {0, 1} → pix ∈ {0, 1} = 8-bit {0, 255}. 8 corners of
    the RGB cube. Paper-faithful Sparse-RS L0 alignment (DESIGN §3.3.3)."""
    q = np.stack(q_levels, axis=1).astype(np.float32)
    pix = q                                                  # full-toggle
    pix = (pix - _CIFAR10_MEAN) / _CIFAR10_STD
    return torch.from_numpy(pix)


def _cifar10_preprocess_pixel_222(q_levels):
    """CIFAR-10 RGB 2-2-2 (n=16). Endpoint quantization: q ∈ {0,1,2,3} →
    pix = q/3 = {0, 85, 170, 255}/255. Always includes both endpoints 0 and 255
    (consistent generalization of the b=1 endpoint {0,255})."""
    q = np.stack(q_levels, axis=1).astype(np.float32)
    pix = q / 3.0
    pix = (pix - _CIFAR10_MEAN) / _CIFAR10_STD
    return torch.from_numpy(pix)


def _cifar10_preprocess_pixel_333(q_levels):
    """CIFAR-10 RGB 3-3-3 (n=19). Endpoint quantization: q ∈ {0..7} →
    pix = q/7 = {0, 36.4, ..., 255}/255. Always includes both endpoints 0 and 255."""
    q = np.stack(q_levels, axis=1).astype(np.float32)
    pix = q / 7.0
    pix = (pix - _CIFAR10_MEAN) / _CIFAR10_STD
    return torch.from_numpy(pix)


def _cifar10_preprocess_pixel_444(q_levels):
    """CIFAR-10 RGB 4-4-4 (n=22). Endpoint quantization: q ∈ {0..15} →
    pix = q/15 = {0, 17, ..., 255}/255. Always includes both endpoints 0 and 255."""
    q = np.stack(q_levels, axis=1).astype(np.float32)
    pix = q / 15.0
    pix = (pix - _CIFAR10_MEAN) / _CIFAR10_STD
    return torch.from_numpy(pix)


def _cifar10_preprocess_pixel_555(q_levels):
    """CIFAR-10 RGB 5-5-5 (n=25). Endpoint: q ∈ {0..31} → pix = q/31, endpoints 0 & 255."""
    q = np.stack(q_levels, axis=1).astype(np.float32)
    pix = q / 31.0
    pix = (pix - _CIFAR10_MEAN) / _CIFAR10_STD
    return torch.from_numpy(pix)


def _cifar10_preprocess_pixel_666(q_levels):
    """CIFAR-10 RGB 6-6-6 (n=28). Endpoint: q ∈ {0..63} → pix = q/63, endpoints 0 & 255."""
    q = np.stack(q_levels, axis=1).astype(np.float32)
    pix = q / 63.0
    pix = (pix - _CIFAR10_MEAN) / _CIFAR10_STD
    return torch.from_numpy(pix)


def _cifar10_preprocess_pixel_777(q_levels):
    """CIFAR-10 RGB 7-7-7 (n=31). Endpoint: q ∈ {0..127} → pix = q/127, endpoints 0 & 255."""
    q = np.stack(q_levels, axis=1).astype(np.float32)
    pix = q / 127.0
    pix = (pix - _CIFAR10_MEAN) / _CIFAR10_STD
    return torch.from_numpy(pix)


def _cifar10_preprocess_pixel(q_levels):
    """[q_R, q_G, q_B] each (bs,) uint32 (0..7) → (bs, 3) normalized RGB tensor.

    Quantization step = 32 (3-bit, 8 levels: 0, 32, 64, ..., 224).
    """
    q = np.stack(q_levels, axis=1).astype(np.float32)  # (bs, 3) values 0..7
    pix = q * 32.0 / 255.0                              # to [0, 224/255]
    pix = (pix - _CIFAR10_MEAN) / _CIFAR10_STD
    return torch.from_numpy(pix)                        # (bs, 3) on CPU


# Tiny ImageNet RGB 64×64, n=21 = 12-bit Morton + 9-bit Gray RGB 3-3-3
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _load_tinyimagenet_val_set(cache_dir):
    """HuggingFace 'zh-plus/tiny-imagenet' validation split → (N, 64, 64, 3) uint8 + labels."""
    os.environ.setdefault("HF_HOME", str(cache_dir))
    from datasets import load_dataset
    ds = load_dataset("zh-plus/tiny-imagenet", split="valid",
                      cache_dir=str(cache_dir))
    xs, ys = [], []
    for ex in ds:
        img = ex["image"]
        if img.mode != "RGB":
            img = img.convert("RGB")
        a = np.array(img, dtype=np.uint8)
        if a.shape[:2] != (64, 64):
            from PIL import Image as _PIL
            img = img.resize((64, 64), _PIL.BILINEAR)
            a = np.array(img, dtype=np.uint8)
        xs.append(a)
        ys.append(int(ex["label"]))
    return np.stack(xs), np.array(ys, dtype=np.int64)


def _tinyimagenet_preprocess_image(image_uint8):
    """(64, 64, 3) uint8 HWC → (3, 64, 64) float32 ImageNet-normalized tensor."""
    chw = image_uint8.astype(np.float32).transpose(2, 0, 1) / 255.0
    chw = (chw - _IMAGENET_MEAN.reshape(3, 1, 1)) / _IMAGENET_STD.reshape(3, 1, 1)
    return torch.from_numpy(chw)


def _tinyimagenet_preprocess_pixel(q_levels):
    """[q_R, q_G, q_B] each (bs,) uint32 (0..7) → (bs, 3) ImageNet-normalized."""
    q = np.stack(q_levels, axis=1).astype(np.float32)
    pix = q * 32.0 / 255.0
    pix = (pix - _IMAGENET_MEAN) / _IMAGENET_STD
    return torch.from_numpy(pix)


# ImageNet RGB 256×256, n=25 = 16-bit Morton + 9-bit Gray RGB 3-3-3
def _load_imagenet_val_set(cache_dir, max_n=1000):
    """HF mirror benjamin-paine/imagenet-1k-256x256 val split → uint8 (N, 256, 256, 3) + labels.
    max_n caps N to avoid full 50k × ~6 GB download for short tests.

    Pool sizing: with M6 RGB111 ρ>0 hit-rate ~10-15% (adv-trained, 8-color
    attack space) and M6 model accuracy 64%, 50 valid landscapes need
    ~400-500 correctly-classified RGB111 candidates → ~600-800 raw images.
    max_n=1000 leaves headroom; HF cache means subsequent runs reuse the
    download, no re-fetch."""
    os.environ.setdefault("HF_HOME", str(cache_dir))
    from datasets import load_dataset
    ds = load_dataset(
        "benjamin-paine/imagenet-1k-256x256",
        split=f"validation[:{max_n}]",
        cache_dir=str(cache_dir),
    )
    xs, ys = [], []
    for ex in ds:
        img = ex["image"]
        if img.mode != "RGB":
            img = img.convert("RGB")
        a = np.array(img, dtype=np.uint8)
        if a.shape[:2] != (256, 256):
            from PIL import Image as _PIL
            img = img.resize((256, 256), _PIL.BILINEAR)
            a = np.array(img, dtype=np.uint8)
        xs.append(a)
        ys.append(int(ex["label"]))
    return np.stack(xs), np.array(ys, dtype=np.int64)


def _imagenet_preprocess_image(image_uint8):
    """(256, 256, 3) uint8 HWC → (3, 256, 256) ImageNet-normalized tensor."""
    chw = image_uint8.astype(np.float32).transpose(2, 0, 1) / 255.0
    chw = (chw - _IMAGENET_MEAN.reshape(3, 1, 1)) / _IMAGENET_STD.reshape(3, 1, 1)
    return torch.from_numpy(chw)


def _imagenet_preprocess_pixel(q_levels):
    """[q_R, q_G, q_B] each (bs,) uint32 (0..7) → (bs, 3) ImageNet-normalized.
    Quantization step = 32 (3-bit, 8 levels: 0, 32, 64, ..., 224)."""
    q = np.stack(q_levels, axis=1).astype(np.float32)
    pix = q * 32.0 / 255.0
    pix = (pix - _IMAGENET_MEAN) / _IMAGENET_STD
    return torch.from_numpy(pix)


def _imagenet_preprocess_pixel_222(q_levels):
    """[q_R, q_G, q_B] each (bs,) uint32 (0..3) → (bs, 3) ImageNet-normalized.
    Quantization step = 64 (2-bit, 4 levels: 0, 64, 128, 192). Used by the
    'imagenet_rgb222' n=22 variant (8-bit Morton + 6-bit Gray RGB 2-2-2).
    L∞ quantization error ~25% per channel (vs 12.5% for 3-3-3)."""
    q = np.stack(q_levels, axis=1).astype(np.float32)
    pix = q * 64.0 / 255.0
    pix = (pix - _IMAGENET_MEAN) / _IMAGENET_STD
    return torch.from_numpy(pix)


def _imagenet_preprocess_pixel_111(q_levels):
    """[q_R, q_G, q_B] each (bs,) uint32 (0..1) → (bs, 3) ImageNet-normalized.
    Full-toggle: q ∈ {0, 1} → pix ∈ {0, 1} in normalized image space, i.e.
    8-bit {0, 255}. 8 corners of the RGB cube (black/red/green/blue/yellow/
    magenta/cyan/white).

    Strictly mirrors paper Sparse-RS L0 attack: Δ ∼ U({0, 1}^c) onto the
    corners of color cube [0,1]^c (Croce 2022 AAAI §4 verbatim). Used by
    'imagenet_rgb111' n=19 production variant per DESIGN §3.5.2."""
    q = np.stack(q_levels, axis=1).astype(np.float32)
    pix = q                                                  # full-toggle
    pix = (pix - _IMAGENET_MEAN) / _IMAGENET_STD
    return torch.from_numpy(pix)


# ============================================================
# GPU-resident pixel preprocessing (hot path)
# ============================================================
# Identical math to the CPU versions above; q_levels are (bs,) int64 GPU
# tensors fed straight from decode_state_torch, mean/std are (1, n_channels)
# FP32 GPU tensors cached per-device. Output (bs, n_channels) FP32 GPU tensor.

# Per-(device, dataset) cache so each worker process pays the constant-tensor
# allocation once and reuses it for every batch / landscape thereafter.
_GPU_NORM_CACHE = {}


def _norm_constants_gpu(device, mean: np.ndarray, std: np.ndarray):
    """Return (mean_t, std_t) FP32 GPU tensors of shape (1, n_channels), cached.
    `mean` / `std` are numpy float32 arrays (n_channels,). Pass None for both
    when no normalization (UCI/USPS); function returns (None, None) in that case.
    """
    if mean is None:
        return None, None
    key = (str(device), tuple(float(v) for v in mean), tuple(float(v) for v in std))
    cached = _GPU_NORM_CACHE.get(key)
    if cached is not None:
        return cached
    m_t = torch.tensor(mean, dtype=torch.float32, device=device).reshape(1, -1)
    s_t = torch.tensor(std, dtype=torch.float32, device=device).reshape(1, -1)
    _GPU_NORM_CACHE[key] = (m_t, s_t)
    return m_t, s_t


def _uci_preprocess_pixel_gpu(q_levels, device):
    return q_levels[0].to(torch.float32).unsqueeze(1) / 15.0


def _uci_preprocess_pixel_gray1_gpu(q_levels, device):
    """UCI Gray1 (n=7 / 14 / 21 for K=1/2/3). q ∈ {0,1} → pix ∈ {0.0, 1.0}.
    Paper-faithful Sparse-RS L0 grayscale endpoint attack."""
    return q_levels[0].to(torch.float32).unsqueeze(1)


def _usps_preprocess_pixel_gpu(q_levels, device):
    return q_levels[0].to(torch.float32).unsqueeze(1) / 255.0


def _usps_preprocess_pixel_gray1_gpu(q_levels, device):
    """USPS Gray1 (n=9 for K=1). q ∈ {0,1} → pix ∈ {0.0, 1.0}. See UCI gray1."""
    return q_levels[0].to(torch.float32).unsqueeze(1)


def _cifar10_preprocess_pixel_gpu(q_levels, device):
    m_t, s_t = _norm_constants_gpu(device, _CIFAR10_MEAN, _CIFAR10_STD)
    q = torch.stack(q_levels, dim=1).to(torch.float32)
    pix = q * (32.0 / 255.0)
    pix = (pix - m_t) / s_t
    return pix


def _cifar10_preprocess_pixel_111_gpu(q_levels, device):
    """CIFAR-10 RGB 1-1-1 (n=13). Full-toggle: q ∈ {0, 1} → pix ∈ {0, 1}.
    8 corners of the RGB cube, paper-faithful Sparse-RS L0 alignment per
    DESIGN §3.3.3."""
    m_t, s_t = _norm_constants_gpu(device, _CIFAR10_MEAN, _CIFAR10_STD)
    q = torch.stack(q_levels, dim=1).to(torch.float32)
    pix = q                                                  # full-toggle
    pix = (pix - m_t) / s_t
    return pix


def _cifar10_preprocess_pixel_222_gpu(q_levels, device):
    """CIFAR-10 RGB 2-2-2 (n=16). Endpoint: q ∈ {0..3} → pix = q/3 = {0,85,170,255}/255."""
    m_t, s_t = _norm_constants_gpu(device, _CIFAR10_MEAN, _CIFAR10_STD)
    q = torch.stack(q_levels, dim=1).to(torch.float32)
    pix = q / 3.0
    pix = (pix - m_t) / s_t
    return pix


def _cifar10_preprocess_pixel_333_gpu(q_levels, device):
    """CIFAR-10 RGB 3-3-3 (n=19). Endpoint: q ∈ {0..7} → pix = q/7 = {0,...,255}/255."""
    m_t, s_t = _norm_constants_gpu(device, _CIFAR10_MEAN, _CIFAR10_STD)
    q = torch.stack(q_levels, dim=1).to(torch.float32)
    pix = q / 7.0
    pix = (pix - m_t) / s_t
    return pix


def _cifar10_preprocess_pixel_444_gpu(q_levels, device):
    """CIFAR-10 RGB 4-4-4 (n=22). Endpoint: q ∈ {0..15} → pix = q/15 = {0,17,...,255}/255."""
    m_t, s_t = _norm_constants_gpu(device, _CIFAR10_MEAN, _CIFAR10_STD)
    q = torch.stack(q_levels, dim=1).to(torch.float32)
    pix = q / 15.0
    pix = (pix - m_t) / s_t
    return pix


def _cifar10_preprocess_pixel_555_gpu(q_levels, device):
    """CIFAR-10 RGB 5-5-5 (n=25). Endpoint: q ∈ {0..31} → pix = q/31."""
    m_t, s_t = _norm_constants_gpu(device, _CIFAR10_MEAN, _CIFAR10_STD)
    q = torch.stack(q_levels, dim=1).to(torch.float32)
    pix = q / 31.0
    pix = (pix - m_t) / s_t
    return pix


def _cifar10_preprocess_pixel_666_gpu(q_levels, device):
    """CIFAR-10 RGB 6-6-6 (n=28). Endpoint: q ∈ {0..63} → pix = q/63."""
    m_t, s_t = _norm_constants_gpu(device, _CIFAR10_MEAN, _CIFAR10_STD)
    q = torch.stack(q_levels, dim=1).to(torch.float32)
    pix = q / 63.0
    pix = (pix - m_t) / s_t
    return pix


def _cifar10_preprocess_pixel_777_gpu(q_levels, device):
    """CIFAR-10 RGB 7-7-7 (n=31). Endpoint: q ∈ {0..127} → pix = q/127."""
    m_t, s_t = _norm_constants_gpu(device, _CIFAR10_MEAN, _CIFAR10_STD)
    q = torch.stack(q_levels, dim=1).to(torch.float32)
    pix = q / 127.0
    pix = (pix - m_t) / s_t
    return pix


def _tinyimagenet_preprocess_pixel_gpu(q_levels, device):
    m_t, s_t = _norm_constants_gpu(device, _IMAGENET_MEAN, _IMAGENET_STD)
    q = torch.stack(q_levels, dim=1).to(torch.float32)
    pix = q * (32.0 / 255.0)
    pix = (pix - m_t) / s_t
    return pix


def _imagenet_preprocess_pixel_gpu(q_levels, device):
    """RGB 3-3-3 (n=25). q ∈ [0, 7]; quantization step 32."""
    m_t, s_t = _norm_constants_gpu(device, _IMAGENET_MEAN, _IMAGENET_STD)
    q = torch.stack(q_levels, dim=1).to(torch.float32)
    pix = q * (32.0 / 255.0)
    pix = (pix - m_t) / s_t
    return pix


def _imagenet_preprocess_pixel_222_gpu(q_levels, device):
    """RGB 2-2-2 (n=22). q ∈ [0, 3]; quantization step 64."""
    m_t, s_t = _norm_constants_gpu(device, _IMAGENET_MEAN, _IMAGENET_STD)
    q = torch.stack(q_levels, dim=1).to(torch.float32)
    pix = q * (64.0 / 255.0)
    pix = (pix - m_t) / s_t
    return pix


def _imagenet_preprocess_pixel_111_gpu(q_levels, device):
    """RGB 1-1-1 (n=19). q ∈ {0, 1} → pix ∈ {0, 1} = 8-bit {0, 255}.
    Full-toggle: 8 corners of the RGB cube. Paper-faithful Sparse-RS L0
    alignment per DESIGN §3.5.2."""
    m_t, s_t = _norm_constants_gpu(device, _IMAGENET_MEAN, _IMAGENET_STD)
    q = torch.stack(q_levels, dim=1).to(torch.float32)
    pix = q                                                  # full-toggle
    pix = (pix - m_t) / s_t
    return pix


_DATASET_SPEC = {
    "uci": {                       # 8x8 grayscale 4-bit (legacy ablation; production uses uci_gray1)
        "x_bits": 3, "y_bits": 3,
        "color_bits_per_channel": (4,),
        "loader": _load_uci_test_set,
        "preprocess_image": _uci_preprocess_image,
        "preprocess_pixel": _uci_preprocess_pixel,
        "preprocess_pixel_gpu": _uci_preprocess_pixel_gpu,
    },
    "uci_gray1": {                 # 8x8 grayscale 1-bit (n=7/14/21 for K=1/2/3)
        "x_bits": 3, "y_bits": 3,   # full-toggle BW endpoint attack, paper-faithful Sparse-RS L0
        "color_bits_per_channel": (1,),
        "loader": _load_uci_test_set,
        "preprocess_image": _uci_preprocess_image,
        "preprocess_pixel": _uci_preprocess_pixel_gray1,
        "preprocess_pixel_gpu": _uci_preprocess_pixel_gray1_gpu,
    },
    "usps": {                      # 16x16 grayscale 8-bit (legacy ablation; production uses usps_gray1)
        "x_bits": 4, "y_bits": 4,
        "color_bits_per_channel": (8,),
        "loader": _load_usps_test_set,
        "preprocess_image": _usps_preprocess_image,
        "preprocess_pixel": _usps_preprocess_pixel,
        "preprocess_pixel_gpu": _usps_preprocess_pixel_gpu,
    },
    "usps_gray1": {                # 16x16 grayscale 1-bit (n=9 for K=1)
        "x_bits": 4, "y_bits": 4,   # full-toggle BW endpoint attack, paper-faithful Sparse-RS L0
        "color_bits_per_channel": (1,),
        "loader": _load_usps_test_set,
        "preprocess_image": _usps_preprocess_image,
        "preprocess_pixel": _usps_preprocess_pixel_gray1,
        "preprocess_pixel_gpu": _usps_preprocess_pixel_gray1_gpu,
    },
    "cifar10": {                   # 32x32 RGB 3-3-3 (n=19, historical ablation)
        "x_bits": 5, "y_bits": 5,
        "color_bits_per_channel": (3, 3, 3),
        "loader": _load_cifar10_test_set,
        "preprocess_image": _cifar10_preprocess_image,
        "preprocess_pixel": _cifar10_preprocess_pixel,
        "preprocess_pixel_gpu": _cifar10_preprocess_pixel_gpu,
    },
    "cifar10_2pix_corr_rgb111": {  # 32x32 RGB 1-1-1 correlated 2-pixel (n=23, 8.4M, DESIGN §3.6)
        "x_bits": 5, "y_bits": 5,
        "color_bits_per_channel": (1, 1, 1),
        "loader": _load_cifar10_test_set,
        "preprocess_image": _cifar10_preprocess_image,
        "preprocess_pixel": _cifar10_preprocess_pixel_111,
        "preprocess_pixel_gpu": _cifar10_preprocess_pixel_111_gpu,
    },
    "cifar10_rgb111": {            # 32x32 RGB 1-1-1 (n=13, 8K states, production main)
        "x_bits": 5, "y_bits": 5,
        "color_bits_per_channel": (1, 1, 1),
        "loader": _load_cifar10_test_set,
        "preprocess_image": _cifar10_preprocess_image,
        "preprocess_pixel": _cifar10_preprocess_pixel_111,
        "preprocess_pixel_gpu": _cifar10_preprocess_pixel_111_gpu,
    },
    "cifar10_rgb222": {            # 32x32 RGB 2-2-2 (n=16, 64K states) endpoint quant
        "x_bits": 5, "y_bits": 5,
        "color_bits_per_channel": (2, 2, 2),
        "loader": _load_cifar10_test_set,
        "preprocess_image": _cifar10_preprocess_image,
        "preprocess_pixel": _cifar10_preprocess_pixel_222,
        "preprocess_pixel_gpu": _cifar10_preprocess_pixel_222_gpu,
    },
    "cifar10_rgb333": {            # 32x32 RGB 3-3-3 (n=19, 512K states) endpoint quant
        "x_bits": 5, "y_bits": 5,
        "color_bits_per_channel": (3, 3, 3),
        "loader": _load_cifar10_test_set,
        "preprocess_image": _cifar10_preprocess_image,
        "preprocess_pixel": _cifar10_preprocess_pixel_333,
        "preprocess_pixel_gpu": _cifar10_preprocess_pixel_333_gpu,
    },
    "cifar10_rgb444": {            # 32x32 RGB 4-4-4 (n=22, 4.2M states) endpoint quant
        "x_bits": 5, "y_bits": 5,
        "color_bits_per_channel": (4, 4, 4),
        "loader": _load_cifar10_test_set,
        "preprocess_image": _cifar10_preprocess_image,
        "preprocess_pixel": _cifar10_preprocess_pixel_444,
        "preprocess_pixel_gpu": _cifar10_preprocess_pixel_444_gpu,
    },
    "cifar10_rgb555": {            # 32x32 RGB 5-5-5 (n=25, 33.5M states) endpoint quant
        "x_bits": 5, "y_bits": 5,
        "color_bits_per_channel": (5, 5, 5),
        "loader": _load_cifar10_test_set,
        "preprocess_image": _cifar10_preprocess_image,
        "preprocess_pixel": _cifar10_preprocess_pixel_555,
        "preprocess_pixel_gpu": _cifar10_preprocess_pixel_555_gpu,
    },
    "cifar10_rgb666": {            # 32x32 RGB 6-6-6 (n=28, 268M states) endpoint quant
        "x_bits": 5, "y_bits": 5,
        "color_bits_per_channel": (6, 6, 6),
        "loader": _load_cifar10_test_set,
        "preprocess_image": _cifar10_preprocess_image,
        "preprocess_pixel": _cifar10_preprocess_pixel_666,
        "preprocess_pixel_gpu": _cifar10_preprocess_pixel_666_gpu,
    },
    "cifar10_rgb777": {            # 32x32 RGB 7-7-7 (n=31, 2.1G states) endpoint quant — heavy
        "x_bits": 5, "y_bits": 5,
        "color_bits_per_channel": (7, 7, 7),
        "loader": _load_cifar10_test_set,
        "preprocess_image": _cifar10_preprocess_image,
        "preprocess_pixel": _cifar10_preprocess_pixel_777,
        "preprocess_pixel_gpu": _cifar10_preprocess_pixel_777_gpu,
    },
    "tinyimagenet": {              # 64x64 RGB 3-3-3 (n=21)
        "x_bits": 6, "y_bits": 6,
        "color_bits_per_channel": (3, 3, 3),
        "loader": _load_tinyimagenet_val_set,
        "preprocess_image": _tinyimagenet_preprocess_image,
        "preprocess_pixel": _tinyimagenet_preprocess_pixel,
        "preprocess_pixel_gpu": _tinyimagenet_preprocess_pixel_gpu,
    },
    "tinyimagenet_rgb111": {       # 64x64 RGB 1-1-1 (n=15, 32K states, 64x faster sweep)
        "x_bits": 6, "y_bits": 6,
        "color_bits_per_channel": (1, 1, 1),
        "loader": _load_tinyimagenet_val_set,
        "preprocess_image": _tinyimagenet_preprocess_image,
        "preprocess_pixel": _imagenet_preprocess_pixel_111,
        "preprocess_pixel_gpu": _imagenet_preprocess_pixel_111_gpu,
    },
    "imagenet": {                  # 256x256 RGB 3-3-3 (n=25)
        "x_bits": 8, "y_bits": 8,
        "color_bits_per_channel": (3, 3, 3),
        "loader": _load_imagenet_val_set,
        "preprocess_image": _imagenet_preprocess_image,
        "preprocess_pixel": _imagenet_preprocess_pixel,
        "preprocess_pixel_gpu": _imagenet_preprocess_pixel_gpu,
    },
    "imagenet_rgb222": {                # 256x256 RGB 2-2-2 (n=22, faster sweep)
        "x_bits": 8, "y_bits": 8,
        "color_bits_per_channel": (2, 2, 2),
        "loader": _load_imagenet_val_set,
        "preprocess_image": _imagenet_preprocess_image,
        "preprocess_pixel": _imagenet_preprocess_pixel_222,
        "preprocess_pixel_gpu": _imagenet_preprocess_pixel_222_gpu,
    },
    "imagenet_rgb111": {                # 256x256 RGB 1-1-1 (n=19, 8x faster than rgb222)
        "x_bits": 8, "y_bits": 8,
        "color_bits_per_channel": (1, 1, 1),
        "loader": _load_imagenet_val_set,
        "preprocess_image": _imagenet_preprocess_image,
        "preprocess_pixel": _imagenet_preprocess_pixel_111,
        "preprocess_pixel_gpu": _imagenet_preprocess_pixel_111_gpu,
    },
}


# ============================================================
# CLI: dispatch UCI / USPS, single / double pixel; write paired h5 + csv
# ============================================================

def _parse_cli():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset",
                   choices=["uci", "uci_gray1", "usps", "usps_gray1",
                            "cifar10", "cifar10_rgb111",
                            "cifar10_rgb222", "cifar10_rgb333", "cifar10_rgb444",
                            "cifar10_rgb555", "cifar10_rgb666", "cifar10_rgb777",
                            "cifar10_2pix_corr_rgb111",
                            "tinyimagenet", "tinyimagenet_rgb111",
                            "imagenet", "imagenet_rgb222", "imagenet_rgb111"],
                   required=True,
                   help="'uci_gray1' = 8x8 grayscale 1-bit (n=7/14/21 for K=1/2/3, "
                        "full-toggle BW endpoint attack; production main, paper-aligned). "
                        "'uci' = legacy 4-bit (16-level, ablation only). "
                        "'usps_gray1' = 16x16 grayscale 1-bit (n=9 for K=1, BW endpoint). "
                        "'imagenet' = 256x256 RGB 3-3-3 (n=25, 33M states). "
                        "'imagenet_rgb222' = same images, 2-2-2 RGB (n=22, 4M states, "
                        "8x faster sweep, coarser color quantization). "
                        "'imagenet_rgb111' = same images, 1-1-1 RGB (n=19, 524k states, "
                        "8x faster than rgb222; only 8 colors total — high ρ=0 risk).")
    p.add_argument("--model",
                   choices=["auto", "M1", "M2", "M4", "M5", "M6", "M7"],
                   default="auto",
                   help="Model variant within the dataset. Default 'auto': "
                        "uci/usps→GrayscaleMLP; cifar10→M1 (chenyaofo R20); "
                        "tinyimagenet→M4 (R50 transfer); imagenet→M5 (R50 V2 vanilla). "
                        "Override: --model M2 (CIFAR Wang2023Better) / "
                        "M6 (ImageNet Salman2020) / M7 (ImageNet ViT-B augreg).")
    p.add_argument("--pixel-count", type=int, choices=[1, 2, 3], default=1,
                   help="K = number of pixels in L0 attack. K=2/3 only for UCI variants. "
                        "uci (4-bit): K=2 → n=20 (16 MB). uci_gray1 (1-bit): "
                        "K=1 → n=7, K=2 → n=14, K=3 → n=21 (16 MB). USPS K=2+ blocked "
                        "(n=18+ exceeds simulation budget).")
    default_output_root = Path(os.environ.get("QADV_ROOT", str(Path(__file__).resolve().parents[1]))) / "landscapes"
    p.add_argument("--output-root", default=str(default_output_root),
                   help=f"Parent dir; subfolder <DATASET>-<K>pixel created inside. "
                        f"Default = {default_output_root}.")
    p.add_argument("--n-images", type=int, default=50,
                   help="Target total number of valid (correctly classified, rho>0) "
                        "landscapes in <output-root>/<DATASET>-<K>pixel/. Auto-resume: "
                        "if subfolder already has M h5 files (M < N), produce N-M more "
                        "starting from max(image_idx)+1; if M >= N, exit immediately. "
                        "To rerun from scratch, delete the subfolder.")
    p.add_argument("--start-index", type=int, default=None,
                   help="Override _scan_cursor at launch (for multi-GPU sharded "
                        "parallelism: each GPU starts at a different image_idx, "
                        "e.g., gpu0=0, gpu1=50, gpu2=100, gpu3=150). If None, read "
                        "from cursor file or fall back to max(image_idx)+1 or 0.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=None,
                   help="Forward batch size. Default per-dataset (auto): "
                        "uci/usps/cifar10=4096; tinyimagenet=512; imagenet=256. "
                        "ImageNet R50 256×256 at 4096 OOMs on 32 GB GPU; "
                        "explicit override only when you know the GPU has room.")
    p.add_argument("--precision", default="auto",
                   choices=["auto", "fp32", "autocast", "autocast_recheck"],
                   help="Forward precision mode. Default 'auto': fp32 for "
                        "uci/usps/cifar10 (cheap, no autocast benefit); "
                        "autocast_recheck for tinyimagenet/imagenet "
                        "(Pass 1 FP16 + Pass 2 FP32 on |E|<ε boundary).")
    p.add_argument("--epsilon", type=float, default=None,
                   help="Boundary threshold ε for autocast_recheck Pass 2. "
                        "Default: auto-calibrate as 4σ_E by sampling 1000 random "
                        "states once per sweep (~2 sec, negligible).")
    p.add_argument("--image-indices", default=None,
                   help="Comma-separated CIFAR test indices to compute EXACTLY, in order "
                        "(fixed-image mode for cross-bit-depth comparison). Overrides "
                        "scan+skip. Endpoint quantization keeps a b=1 rho>0 index rho>0 at "
                        "any b>=2, so the same index set is comparable across bit-depths.")
    return p.parse_args()


_CORRELATED_2PIX_DATASETS = {"cifar10_2pix_corr_rgb111"}

def _resolve_n_pixels(args) -> int:
    """Map (args.dataset, args.pixel_count) → n_pixels sentinel for forward chain.
    Standard: returns args.pixel_count. Correlated 2-pixel datasets: returns -2
    (sentinel for shared-color layout, per DESIGN §3.6)."""
    if args.dataset in _CORRELATED_2PIX_DATASETS:
        return -2
    return int(args.pixel_count)


def _main():
    args = _parse_cli()

    if args.pixel_count == 2 and args.dataset not in ("uci", "uci_gray1"):
        raise SystemExit(
            f"--pixel-count 2 only supported for --dataset uci / uci_gray1 "
            f"(USPS k=2 = n=18 exceeds budget; for cifar10_2pix_corr_rgb111 "
            f"the K=2 layout is encoded by the dataset name itself)."
        )
    if args.pixel_count == 3 and args.dataset != "uci_gray1":
        raise SystemExit(
            f"--pixel-count 3 only supported for --dataset uci_gray1 "
            f"(n=21, 2M states, 16 MB state vec). uci (4-bit) K=3 = n=30 = 4 GB."
        )

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    spec = _DATASET_SPEC[args.dataset]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # ---- resolve --model auto-default per dataset ----
    auto_model = {"uci": "MLP", "uci_gray1": "MLP",
                  "usps": "MLP", "usps_gray1": "MLP",
                  "cifar10": "M1", "cifar10_rgb111": "M1",
                  "cifar10_rgb222": "M1", "cifar10_rgb333": "M1", "cifar10_rgb444": "M1",
                  "cifar10_rgb555": "M1", "cifar10_rgb666": "M1", "cifar10_rgb777": "M1",
                  "cifar10_2pix_corr_rgb111": "M1",
                  "tinyimagenet": "M4", "tinyimagenet_rgb111": "M4",
                  "imagenet": "M5",
                  "imagenet_rgb222": "M5", "imagenet_rgb111": "M5"}
    if args.model == "auto":
        args.model = auto_model[args.dataset]

    # ---- resolve --precision auto-default per dataset ----
    # UCI/USPS: MLP, autocast no benefit. CIFAR M1/M2: small, fits one night
    # in fp32, no need to risk precision drift. Tiny/ImageNet: large enough
    # that autocast saves hours per landscape, so default to autocast_recheck.
    auto_precision = {"uci": "fp32", "uci_gray1": "fp32",
                      "usps": "fp32", "usps_gray1": "fp32",
                      "cifar10": "fp32", "cifar10_rgb111": "fp32",
                      "cifar10_rgb222": "autocast_recheck", "cifar10_rgb333": "autocast_recheck",
                      "cifar10_rgb444": "autocast_recheck",
                      "cifar10_rgb555": "autocast_recheck", "cifar10_rgb666": "autocast_recheck",
                      "cifar10_rgb777": "autocast_recheck",
                      "cifar10_2pix_corr_rgb111": "autocast_recheck",
                      "tinyimagenet": "autocast_recheck",
                      "tinyimagenet_rgb111": "autocast_recheck",
                      "imagenet": "autocast_recheck",
                      "imagenet_rgb222": "autocast_recheck",
                      "imagenet_rgb111": "autocast_recheck"}
    if args.precision == "auto":
        args.precision = auto_precision[args.dataset]

    # ---- resolve --batch-size auto-default per dataset ----
    # Sized so the (bs, C, H, W) batch buffer + model activations stay under
    # ~10 GB GPU memory (leaves headroom on a 32 GB card for downstream
    # state-vector simulation). ImageNet R50 256×256 activations dominate;
    # ViT-B/16 (M7) is similar magnitude. Tiny ImageNet upsamples 64→224 so
    # effective input resolution matches ImageNet — same bs ceiling applies.
    auto_batch_size = {"uci": 4096, "uci_gray1": 4096,
                       "usps": 4096, "usps_gray1": 4096,
                       "cifar10": 4096, "cifar10_rgb111": 4096,
                       "cifar10_rgb222": 4096, "cifar10_rgb333": 4096, "cifar10_rgb444": 4096,
                       "cifar10_rgb555": 4096, "cifar10_rgb666": 4096, "cifar10_rgb777": 4096,
                       "cifar10_2pix_corr_rgb111": 4096,
                       "tinyimagenet": 512, "tinyimagenet_rgb111": 1024,
                       "imagenet": 256,
                       "imagenet_rgb222": 256, "imagenet_rgb111": 256}
    if args.batch_size is None:
        args.batch_size = auto_batch_size[args.dataset]
        print(f"[Batch] auto batch_size = {args.batch_size} for {args.dataset}",
              flush=True)
    else:
        print(f"[Batch] batch_size = {args.batch_size} (CLI override)",
              flush=True)

    # ---- validate (dataset, model) combo ----
    valid = {
        ("uci", "MLP"), ("uci_gray1", "MLP"),
        ("usps", "MLP"), ("usps_gray1", "MLP"),
        ("cifar10", "M1"), ("cifar10", "M2"),
        ("cifar10_rgb111", "M1"), ("cifar10_rgb111", "M2"),
        ("cifar10_rgb222", "M1"), ("cifar10_rgb222", "M2"),
        ("cifar10_rgb333", "M1"), ("cifar10_rgb333", "M2"),
        ("cifar10_rgb444", "M1"), ("cifar10_rgb444", "M2"),
        ("cifar10_rgb555", "M1"), ("cifar10_rgb555", "M2"),
        ("cifar10_rgb666", "M1"), ("cifar10_rgb666", "M2"),
        ("cifar10_rgb777", "M1"), ("cifar10_rgb777", "M2"),
        ("cifar10_2pix_corr_rgb111", "M1"), ("cifar10_2pix_corr_rgb111", "M2"),
        ("tinyimagenet", "M4"), ("tinyimagenet_rgb111", "M4"),
        ("imagenet", "M5"), ("imagenet", "M6"), ("imagenet", "M7"),
        ("imagenet_rgb222", "M5"), ("imagenet_rgb222", "M6"), ("imagenet_rgb222", "M7"),
        ("imagenet_rgb111", "M5"), ("imagenet_rgb111", "M6"), ("imagenet_rgb111", "M7"),
    }
    if (args.dataset, args.model) not in valid:
        raise SystemExit(
            f"Unsupported (dataset, model) = ({args.dataset}, {args.model}). "
            f"Valid: {sorted(valid)}"
        )

    # ---- model dispatch ----
    if args.dataset in ("uci", "uci_gray1", "usps", "usps_gray1"):
        from mlp_grayscale import (
            load_grayscale_mlp, uci_weights_path, usps_weights_path,
        )
        weights_path = (uci_weights_path()
                        if args.dataset in ("uci", "uci_gray1")
                        else usps_weights_path())
        model, info = load_grayscale_mlp(weights_path, device=str(device))
    elif args.dataset in ("cifar10", "cifar10_rgb111", "cifar10_rgb222", "cifar10_rgb333", "cifar10_rgb444", "cifar10_rgb555", "cifar10_rgb666", "cifar10_rgb777", "cifar10_2pix_corr_rgb111") and args.model == "M1":
        from cnn_loaders import load_cifar10_resnet20
        model, info = load_cifar10_resnet20(device=str(device))
    elif args.dataset in ("cifar10", "cifar10_rgb111", "cifar10_rgb222", "cifar10_rgb333", "cifar10_rgb444", "cifar10_rgb555", "cifar10_rgb666", "cifar10_rgb777", "cifar10_2pix_corr_rgb111") and args.model == "M2":
        from cnn_loaders import load_cifar10_wrn28_10_wang2023
        model, info = load_cifar10_wrn28_10_wang2023(device=str(device))
    elif args.dataset in ("tinyimagenet", "tinyimagenet_rgb111") and args.model == "M4":
        from cnn_loaders import load_tinyimagenet_resnet50
        model, info = load_tinyimagenet_resnet50(device=str(device))
    elif args.dataset in ("imagenet", "imagenet_rgb222", "imagenet_rgb111") and args.model == "M5":
        from cnn_loaders import load_imagenet_resnet50_v2
        model, info = load_imagenet_resnet50_v2(device=str(device))
    elif args.dataset in ("imagenet", "imagenet_rgb222", "imagenet_rgb111") and args.model == "M6":
        from cnn_loaders import load_imagenet_salman2020
        model, info = load_imagenet_salman2020(device=str(device))
    elif args.dataset in ("imagenet", "imagenet_rgb222", "imagenet_rgb111") and args.model == "M7":
        from cnn_loaders import load_imagenet_vit_b16_timm
        model, info = load_imagenet_vit_b16_timm(device=str(device))
    else:
        raise SystemExit(f"unreachable: {args.dataset} / {args.model}")
    print(f"[Model] {args.dataset.upper()}/{args.model} loaded: "
          f"test_acc={info['test_acc']:.4f} ({info.get('source', 'self-trained')})",
          flush=True)

    # NHWC (channels_last) on main's model too — used by select_correctly_classified_image
    # and σ_E calibration; same Tensor Core kernel speedup applies.
    n_channels_for_format = len(spec["color_bits_per_channel"])
    if torch.cuda.is_available() and n_channels_for_format >= 3:
        model = model.to(memory_format=torch.channels_last)
        print(f"[Format] main process model converted to channels_last "
              f"(C={n_channels_for_format} >= 3)", flush=True)

    # Multi-GPU: state-sharded worker pool (one process per GPU). Each
    # worker holds its own model copy + batch_buffer; Pass 1 / Pass 2 /
    # safety valve enumerate disjoint state ranges with no inter-GPU
    # communication. DataParallel was previously used here but capped at
    # ~21% utilization — its scatter-gather on cuda:0 + GIL-bound Python
    # decode loop killed scaling on 4× A100. Replaced wholesale (FR §4).
    pool = None
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        n_gpu = torch.cuda.device_count()
        # Resolve loader_kind so each spawn-fresh worker can re-instantiate
        # the model on its own device. The main-process model loaded above
        # already warmed RobustBench / torchvision / timm disk caches, so
        # workers hit the cache and skip the HTTP download race.
        if args.dataset in ("uci", "uci_gray1", "usps", "usps_gray1"):
            base = "uci" if args.dataset in ("uci", "uci_gray1") else "usps"
            loader_kind = f"{base}_mlp"
        elif args.dataset in ("imagenet", "imagenet_rgb222", "imagenet_rgb111"):
            loader_kind = f"imagenet_{args.model}"
        elif args.dataset in ("tinyimagenet", "tinyimagenet_rgb111"):
            loader_kind = f"tinyimagenet_{args.model}"
        elif args.dataset in ("cifar10", "cifar10_rgb111", "cifar10_rgb222", "cifar10_rgb333", "cifar10_rgb444", "cifar10_rgb555", "cifar10_rgb666", "cifar10_rgb777", "cifar10_2pix_corr_rgb111"):
            loader_kind = f"cifar10_{args.model}"
        else:
            loader_kind = f"{args.dataset}_{args.model}"
        spec_pruned = {
            "x_bits": spec["x_bits"],
            "y_bits": spec["y_bits"],
            "color_bits_per_channel": spec["color_bits_per_channel"],
            "preprocess_image": spec["preprocess_image"],
            "preprocess_pixel_gpu": spec["preprocess_pixel_gpu"],
        }
        init_payload = {
            "loader_kind": loader_kind,
            "spec_pruned": spec_pruned,
            "scripts_dir": str(Path(__file__).resolve().parent),
        }
        # Sanity gate: torch GPU decode must agree with numpy reference
        # bit-for-bit (otherwise the multi-GPU path would silently produce
        # different Ez than the single-GPU reference).
        if not encoding_roundtrip_torch_matches_numpy(
            spec["x_bits"], spec["y_bits"],
            spec["color_bits_per_channel"], device,
        ):
            raise RuntimeError(
                "GPU torch decode disagrees with numpy decode; aborting."
            )
        print(f"[GPU] {n_gpu} GPUs visible; spawning {n_gpu} state-shard "
              f"workers (loader_kind={loader_kind!r})", flush=True)
        pool = _EzWorkerPool(n_gpus=n_gpu, init_payload=init_payload)
        import atexit as _atexit
        _atexit.register(pool.shutdown)
    elif torch.cuda.is_available():
        print(f"[GPU] 1 GPU visible; single-process generate_Ez path", flush=True)
    else:
        print(f"[GPU] no CUDA; CPU path (development only)", flush=True)

    # ---- dataset dispatch ----
    cache_root = Path(os.environ.get("QADV_ROOT", str(Path(__file__).resolve().parents[1]))) / "data" / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    if args.dataset in ("uci", "uci_gray1"):
        images, labels = spec["loader"]()
    elif args.dataset in ("usps", "usps_gray1"):
        images, labels = spec["loader"](cache_root)        # bz2 at root
    elif args.dataset in ("cifar10", "cifar10_rgb111", "cifar10_rgb222", "cifar10_rgb333", "cifar10_rgb444", "cifar10_rgb555", "cifar10_rgb666", "cifar10_rgb777", "cifar10_2pix_corr_rgb111"):
        cache = cache_root / "cifar10"
        cache.mkdir(parents=True, exist_ok=True)
        images, labels = spec["loader"](cache)
    elif args.dataset in ("tinyimagenet", "tinyimagenet_rgb111"):
        cache = cache_root / "hf"
        cache.mkdir(parents=True, exist_ok=True)
        images, labels = spec["loader"](cache)
    elif args.dataset in ("imagenet", "imagenet_rgb222", "imagenet_rgb111"):
        cache = cache_root / "hf"
        cache.mkdir(parents=True, exist_ok=True)
        images, labels = spec["loader"](cache)
    else:
        raise SystemExit(f"unreachable dataset dispatch: {args.dataset}")
    print(f"[Data] {args.dataset.upper()} test set loaded: N={len(images)}", flush=True)

    # ---- Precision: σ_E calibration for autocast_recheck (once per sweep) ----
    sigma_E = float("nan")
    if args.precision == "autocast_recheck":
        if args.epsilon is not None:
            eps_used = float(args.epsilon)
            print(f"[Precision] autocast_recheck, ε = {eps_used:.6f} "
                  f"(CLI override, no auto-calibration)", flush=True)
        else:
            print(f"[Precision] autocast_recheck, calibrating σ_E on 1000 "
                  f"random states using images[0] as base "
                  f"(σ_E measures FP16 noise on the margin, "
                  f"any image works regardless of classification)...",
                  flush=True)
            sigma_E = _calibrate_sigma_E(
                model, images[0], int(labels[0]),
                spec["x_bits"], spec["y_bits"], spec["color_bits_per_channel"],
                spec["preprocess_image"], spec["preprocess_pixel_gpu"],
                device, args.batch_size, n_pixels=_resolve_n_pixels(args),
            )
            eps_used = 4.0 * sigma_E
            print(f"[Precision] σ_E = {sigma_E:.6f}, ε = 4σ = {eps_used:.6f}",
                  flush=True)
    else:
        eps_used = float(args.epsilon) if args.epsilon is not None else None
        print(f"[Precision] {args.precision}, no calibration needed", flush=True)

    # Output subdir: include model label when dataset has multiple model variants.
    if args.dataset == "uci":
        output_subdir = f"UCI-{args.pixel_count}pixel"
    elif args.dataset == "uci_gray1":
        output_subdir = f"UCI-Gray1-{args.pixel_count}pixel"
    elif args.dataset == "usps":
        output_subdir = f"USPS-{args.pixel_count}pixel"
    elif args.dataset == "usps_gray1":
        output_subdir = f"USPS-Gray1-{args.pixel_count}pixel"
    elif args.dataset == "cifar10":
        output_subdir = f"CIFAR10-{args.model}-{args.pixel_count}pixel"
    elif args.dataset == "cifar10_rgb111":
        output_subdir = f"CIFAR10-RGB111-{args.model}-{args.pixel_count}pixel"
    elif args.dataset == "cifar10_rgb222":
        output_subdir = f"CIFAR10-RGB222-{args.model}-{args.pixel_count}pixel"
    elif args.dataset == "cifar10_rgb333":
        output_subdir = f"CIFAR10-RGB333-{args.model}-{args.pixel_count}pixel"
    elif args.dataset == "cifar10_rgb444":
        output_subdir = f"CIFAR10-RGB444-{args.model}-{args.pixel_count}pixel"
    elif args.dataset == "cifar10_rgb555":
        output_subdir = f"CIFAR10-RGB555-{args.model}-{args.pixel_count}pixel"
    elif args.dataset == "cifar10_rgb666":
        output_subdir = f"CIFAR10-RGB666-{args.model}-{args.pixel_count}pixel"
    elif args.dataset == "cifar10_rgb777":
        output_subdir = f"CIFAR10-RGB777-{args.model}-{args.pixel_count}pixel"
    elif args.dataset == "cifar10_2pix_corr_rgb111":
        output_subdir = f"CIFAR10-RGB111-2pixCorr-{args.model}-2pixel"
    elif args.dataset == "tinyimagenet":
        output_subdir = f"Tiny-{args.model}-{args.pixel_count}pixel"
    elif args.dataset == "tinyimagenet_rgb111":
        output_subdir = f"Tiny-RGB111-{args.model}-{args.pixel_count}pixel"
    elif args.dataset == "imagenet":
        output_subdir = f"ImageNet-{args.model}-{args.pixel_count}pixel"
    elif args.dataset == "imagenet_rgb222":
        output_subdir = f"ImageNet-RGB222-{args.model}-{args.pixel_count}pixel"
    elif args.dataset == "imagenet_rgb111":
        output_subdir = f"ImageNet-RGB111-{args.model}-{args.pixel_count}pixel"
    else:
        output_subdir = f"{args.dataset.upper()}-{args.model}-{args.pixel_count}pixel"
    output_dir = Path(args.output_root) / output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Auto-resume: count already-produced .h5 + restore scan cursor from cache.
    # The scan cursor is critical for ImageNet-class costs: enumerating Ez for a
    # rho=0 image takes ~hours and the result isn't written to disk, so without
    # an explicit cursor a crashed run would re-enumerate all the rho=0 images
    # it already paid for. The cursor advances after EVERY attempted image
    # (success or rho_zero), so resumed runs skip straight past them.
    import re
    pat = re.compile(r"^img(\d+)\.h5$")
    existing_indices = sorted(
        int(m.group(1))
        for p in output_dir.iterdir()
        if (m := pat.match(p.name))
    )
    already_produced = len(existing_indices)
    cursor_path = output_dir / "_scan_cursor"
    if args.start_index is not None:
        cursor = int(args.start_index)
        cursor_source = "CLI --start-index"
    elif cursor_path.exists():
        cursor = int(cursor_path.read_text().strip())
        cursor_source = "_scan_cursor file"
    elif existing_indices:
        cursor = existing_indices[-1] + 1
        cursor_source = "max(existing img idx)+1"
    else:
        cursor = 0
        cursor_source = "fresh start (0)"
    print(f"[Output] {output_dir}", flush=True)
    print(f"[Resume] already produced={already_produced}; "
          f"target={args.n_images}; scan cursor={cursor} ({cursor_source})",
          flush=True)


    if already_produced >= args.n_images:
        print(f"[Done] target {args.n_images} already met "
              f"({already_produced} landscapes in {output_dir}); nothing to do.",
              flush=True)

        return

    def _persist_cursor(image_idx, status):
        cursor_path.write_text(str(image_idx + 1))

    # Fixed-image mode: compute EXACTLY the requested indices (cross-bit comparison).
    if args.image_indices is not None:
        want = [int(x) for x in args.image_indices.split(",") if x.strip() != ""]
        print(f"[ImageIndices] fixed-image mode: {len(want)} indices, computing each "
              f"exactly in order", flush=True)
        done_n = 0
        for idx in want:
            if (output_dir / f"img{idx:04d}.h5").exists():
                print(f"  [skip] img{idx:04d} exists", flush=True)
                done_n += 1
                continue
            try:
                image_idx, rho = produce_one_landscape(
                    model=model, images=images, labels=labels, output_dir=output_dir,
                    x_bits=spec["x_bits"], y_bits=spec["y_bits"],
                    color_bits_per_channel=spec["color_bits_per_channel"],
                    preprocess_image=spec["preprocess_image"],
                    preprocess_pixel_gpu=spec["preprocess_pixel_gpu"],
                    device=device, batch_size=args.batch_size, start_index=idx,
                    extra_metadata={
                        "dataset": args.dataset, "pixel_count": int(args.pixel_count),
                        "model_test_acc": float(info["test_acc"]),
                        "sigma_E_calibrated": float(sigma_E),
                    },
                    on_image_attempted=None, n_pixels=_resolve_n_pixels(args),
                    precision=args.precision, boundary_threshold=eps_used, pool=pool,
                )
            except RuntimeError as e:
                print(f"  [stop] image source exhausted at idx {idx}: {e}", flush=True)
                break
            if image_idx != idx:
                print(f"  [WARN] requested img{idx:04d} but got img{image_idx:04d}", flush=True)
            done_n += 1

            print(f"  [fixed {done_n}/{len(want)}] img{image_idx:04d} rho={rho:.4e}", flush=True)

        print(f"[Done] fixed-image mode: {done_n}/{len(want)} in {output_dir}", flush=True)
        return

    produced_this_run = 0
    while already_produced + produced_this_run < args.n_images:
        try:
            image_idx, rho = produce_one_landscape(
                model=model,
                images=images,
                labels=labels,
                output_dir=output_dir,
                x_bits=spec["x_bits"],
                y_bits=spec["y_bits"],
                color_bits_per_channel=spec["color_bits_per_channel"],
                preprocess_image=spec["preprocess_image"],
                preprocess_pixel_gpu=spec["preprocess_pixel_gpu"],
                device=device,
                batch_size=args.batch_size,
                start_index=cursor,
                extra_metadata={
                    "dataset": args.dataset,
                    "pixel_count": int(args.pixel_count),
                    "model_test_acc": float(info["test_acc"]),
                    "sigma_E_calibrated": float(sigma_E),
                },
                on_image_attempted=_persist_cursor,
                n_pixels=_resolve_n_pixels(args),
                precision=args.precision,
                boundary_threshold=eps_used,
                pool=pool,
            )
        except RuntimeError as e:
            print(f"[Stop] image source exhausted: {e}", flush=True)
            break
        produced_this_run += 1
        cursor = image_idx + 1
        total = already_produced + produced_this_run

        print(f"  [{total}/{args.n_images}] img{image_idx:04d}  rho={rho:.4e}",
              flush=True)

    total = already_produced + produced_this_run
    print(f"[Done] produced {produced_this_run} new this run; "
          f"total {total}/{args.n_images} in {output_dir}",
          flush=True)

if __name__ == "__main__":
    _main()
