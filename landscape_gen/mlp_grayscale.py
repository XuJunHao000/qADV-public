#!/usr/bin/env python
"""Grayscale MLP loader for UCI Digits + USPS attack-target classifiers.

Architecture (3-layer, per DESIGN §4.0):
  input → Linear(hidden) → ReLU → Dropout(0.2)
        → Linear(hidden // 2) → ReLU → Dropout(0.2)
        → Linear(num_classes)

Supported sizes:
  UCI Digits (8×8, 4-bit grayscale):  input_dim=64, side=8
  USPS       (16×16, 8-bit grayscale): input_dim=256, side=16

Weights live in the repo at
  models/{uci_digits_mlp,usps_mlp}.pt

State file format (pickled dict):
  {
    'model':    OrderedDict of nn.Linear weights,  (required)
    'test_acc': float,                              (required)
    'side':     8 or 16,                            (required)
    'epochs':   int,                                (required)
  }
"""

import os
from pathlib import Path

import torch
import torch.nn as nn


_REPO = Path(os.environ.get("QADV_ROOT", str(Path(__file__).resolve().parents[1])))
_MODELS_DIR = Path(os.environ.get("QADV_MODELS_DIR", str(_REPO / "models")))


class GrayscaleMLP(nn.Module):
    """3-layer MLP for grayscale digit classification."""

    def __init__(self, input_dim: int, num_classes: int = 10, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() > 2:
            x = x.flatten(1)
        return self.net(x)


def load_grayscale_mlp(weights_path, device: str = "cpu"):
    """Load a trained GrayscaleMLP from a .pt file.

    Args:
      weights_path: path to .pt produced by the original training script.
      device:       'cpu' or 'cuda'.

    Returns:
      (model, info)
        model: GrayscaleMLP on `device`, eval mode.
        info:  dict with keys 'test_acc', 'side', 'epochs'.

    Raises:
      FileNotFoundError if weights_path is missing.
      KeyError if the .pt is missing required fields.
    """
    weights_path = Path(weights_path)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    state = torch.load(weights_path, map_location=device, weights_only=False)
    side = int(state["side"])
    model = GrayscaleMLP(input_dim=side * side).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    info = {
        "test_acc": float(state["test_acc"]),
        "side": side,
        "epochs": int(state["epochs"]),
    }
    return model, info


def uci_weights_path() -> Path:
    """Canonical path to UCI Digits MLP weights inside the repo."""
    return _MODELS_DIR / "uci_digits_mlp.pt"


def usps_weights_path() -> Path:
    """Canonical path to USPS MLP weights inside the repo."""
    return _MODELS_DIR / "usps_mlp.pt"
