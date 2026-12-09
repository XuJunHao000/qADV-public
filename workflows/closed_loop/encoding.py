"""Bit-string z → (row, col, q_levels) decode + image perturbation.

Mirrors ez_landscape.decode_state. Self-contained (numpy only) for vast.ai.
"""
import numpy as np


def _compact1by1(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint32)
    x = x & np.uint32(0x55555555)
    x = (x ^ (x >> np.uint32(1))) & np.uint32(0x33333333)
    x = (x ^ (x >> np.uint32(2))) & np.uint32(0x0F0F0F0F)
    x = (x ^ (x >> np.uint32(4))) & np.uint32(0x00FF00FF)
    x = (x ^ (x >> np.uint32(8))) & np.uint32(0x0000FFFF)
    return x


def morton_decode(m: np.ndarray):
    m = m.astype(np.uint32)
    col = _compact1by1(m)
    row = _compact1by1(m >> np.uint32(1))
    return row, col


def gray_decode(g: np.ndarray) -> np.ndarray:
    g = g.astype(np.uint32)
    b = g ^ (g >> np.uint32(1))
    b = b ^ (b >> np.uint32(2))
    b = b ^ (b >> np.uint32(4))
    b = b ^ (b >> np.uint32(8))
    b = b ^ (b >> np.uint32(16))
    return b


def decode_state(z: np.ndarray, x_bits: int, y_bits: int, color_bits_per_channel):
    """z (np.ndarray uint32) → (row, col, [q_R, q_G, q_B]).
    Layout (LSB→MSB): Morton(row, col) :: Gray(q_ch0) :: Gray(q_ch1) :: ..."""
    if x_bits != y_bits:
        raise NotImplementedError(f"requires x_bits == y_bits; got {x_bits} {y_bits}")
    n_spatial_bits = x_bits + y_bits
    side_bits = x_bits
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


def apply_perturbation_rgb111(image_normalized: np.ndarray, row: int, col: int,
                                q_levels, mean: np.ndarray, std: np.ndarray):
    """Set image[:, row, col] to RGB111 q_levels (full toggle: q∈{0,1} → pix∈{0,1} in [0,1] image space).

    image_normalized: (3, H, W) float32 already ImageNet-normalized.
    q_levels: list of 3 ints ∈ {0, 1} (one per channel).
    mean / std: (3,) float32 ImageNet stats.
    Returns a new (3, H, W) tensor with one pixel modified, normalized.
    """
    out = image_normalized.copy()
    for ch in range(3):
        # q∈{0,1} mapped to normalized image space: pix = (q - mean) / std
        out[ch, row, col] = (float(q_levels[ch]) - mean[ch]) / std[ch]
    return out


def apply_perturbation_torch(image_normalized, row, col, q_levels_tensor, mean_t, std_t):
    """Torch version. image_normalized: (B, 3, H, W). row, col: (B,). q_levels_tensor: (B, 3) ∈ {0,1}.
    Returns (B, 3, H, W) with one pixel per image set."""
    import torch
    out = image_normalized.clone()
    B = out.shape[0]
    b_idx = torch.arange(B, device=out.device)
    for ch in range(3):
        out[b_idx, ch, row, col] = (q_levels_tensor[:, ch].float() - mean_t[ch]) / std_t[ch]
    return out


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
