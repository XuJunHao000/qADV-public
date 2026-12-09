#!/usr/bin/env python
"""External CNN / ViT model loaders for CIFAR-10 / Tiny ImageNet / ImageNet
attack targets.

Auto-downloads via torch.hub / RobustBench / timm. Cache redirected to
<repo>/data/cache/{torch_hub,hf,robustbench}/ for reproducible, project-local caching.

API contract (matches mlp_grayscale.load_grayscale_mlp):
    load_<model>(device) -> (model, info)
        model: nn.Module on `device`, eval mode.
        info:  dict with keys including 'test_acc' (float), 'source' (str).
"""

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO = Path(os.environ.get("QADV_ROOT", str(Path(__file__).resolve().parents[1])))
_CACHE_ROOT = _REPO / "data" / "cache"
_MODELS_DIR = Path(os.environ.get("QADV_MODELS_DIR", str(_REPO / "models")))


def _ensure_cache_dirs():
    """Set framework cache env vars to repo paths. Idempotent."""
    cfg = {
        "TORCH_HOME":  _CACHE_ROOT / "torch_hub",
        "HF_HOME":     _CACHE_ROOT / "hf",
    }
    for env_var, path in cfg.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[env_var] = str(path)
    return cfg


def load_cifar10_resnet20(device: str = "cpu"):
    """CIFAR-10 M1: chenyaofo ResNet-20 vanilla (DESIGN §4.0).

    Auto-downloads on first call to <repo>/data/cache/torch_hub/.
    Reported test_acc 92.6% (chenyaofo README).
    """
    _ensure_cache_dirs()
    model = torch.hub.load(
        "chenyaofo/pytorch-cifar-models",
        "cifar10_resnet20",
        pretrained=True,
        trust_repo=True,
    )
    model = model.to(device).eval()
    info = {
        "test_acc": 0.9260,
        "side": 32,
        "n_classes": 10,
        "source": "chenyaofo/pytorch-cifar-models::cifar10_resnet20",
    }
    return model, info


def load_cifar10_wrn28_10_wang2023(device: str = "cpu"):
    """CIFAR-10 M2: RobustBench Wang2023Better WRN-28-10 (Linf adv-trained).

    Auto-downloads on first call to <repo>/data/cache/robustbench/.
    Reported clean_acc 92.44% / robust_acc 67.31% (RobustBench leaderboard).
    """
    _ensure_cache_dirs()
    rb_dir = _CACHE_ROOT / "robustbench"
    rb_dir.mkdir(parents=True, exist_ok=True)
    from robustbench.utils import load_model
    model = load_model(
        model_name="Wang2023Better_WRN-28-10",
        dataset="cifar10",
        threat_model="Linf",
        model_dir=str(rb_dir),
    )
    model = model.to(device).eval()
    info = {
        "test_acc": 0.9244,
        "side": 32,
        "n_classes": 10,
        "source": "RobustBench/Wang2023Better_WRN-28-10",
    }
    return model, info


class UpsampleWrapper(nn.Module):
    """Wrap a 224×224-trained ImageNet backbone to accept 64×64 Tiny ImageNet
    inputs by bilinear-upsampling to target_size before forward."""

    def __init__(self, base: nn.Module, target_size: int = 224):
        super().__init__()
        self.base = base
        self.target_size = target_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.target_size or x.shape[-2] != self.target_size:
            x = F.interpolate(
                x, size=self.target_size,
                mode="bilinear", align_corners=False,
            )
        return self.base(x)


def load_imagenet_resnet50_v2(device: str = "cpu"):
    """ImageNet M5: torchvision ResNet-50 IMAGENET1K_V2 (acc 80.86%, vanilla).
    Native train resolution 224×224; accepts 256×256 via adaptive_avg_pool2d.
    """
    _ensure_cache_dirs()
    import torchvision.models as tvm
    weights = tvm.ResNet50_Weights.IMAGENET1K_V2
    model = tvm.resnet50(weights=weights).to(device).eval()
    info = {
        "test_acc": 0.8086,
        "side": 256,
        "n_classes": 1000,
        "source": "torchvision/ResNet50_Weights.IMAGENET1K_V2",
    }
    return model, info


def load_imagenet_salman2020(device: str = "cpu"):
    """ImageNet M6: RobustBench Salman2020Do_R50 (Linf adv-trained, eps=4/255).
    clean 64.0% / robust 34.9% APGD-100.
    """
    _ensure_cache_dirs()
    rb_dir = _CACHE_ROOT / "robustbench"
    rb_dir.mkdir(parents=True, exist_ok=True)
    from robustbench.utils import load_model
    model = load_model(
        model_name="Salman2020Do_R50",
        dataset="imagenet",
        threat_model="Linf",
        model_dir=str(rb_dir),
    )
    model = model.to(device).eval()
    info = {
        "test_acc": 0.6402,
        "side": 256,
        "n_classes": 1000,
        "source": "RobustBench/Salman2020Do_R50",
    }
    return model, info


def load_imagenet_vit_b16_timm(device: str = "cpu"):
    """ImageNet M7: timm ViT-B/16 augreg in21k+ft1k (acc 85.5%).
    Trained @ 224; create with img_size=256 to interpolate positional embeddings.
    """
    _ensure_cache_dirs()
    import timm
    model = timm.create_model(
        "vit_base_patch16_224.augreg_in21k_ft_in1k",
        pretrained=True,
        num_classes=1000,
        img_size=256,
    ).to(device).eval()
    info = {
        "test_acc": 0.855,
        "side": 256,
        "n_classes": 1000,
        "source": "timm/vit_base_patch16_224.augreg_in21k_ft_in1k @ img_size=256",
    }
    return model, info


def load_tinyimagenet_resnet50(device: str = "cpu"):
    """Tiny ImageNet M4: ResNet-50 ImageNet-pretrained → 200-class transfer
    learning, 64×64 input upsampled to 224×224 inside `UpsampleWrapper`.

    Weights live in <repo>/Experiments/Production_NeurIPS_2026/models/.
    Trained per FEATURE_REQUEST §9 (Apr 26): val_acc 83.33% (best epoch 8).
    """
    _ensure_cache_dirs()
    weights_path = _MODELS_DIR / "resnet50_tin200_best.pt"
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"M4 weights not found: {weights_path}. "
            f"Provide the original resnet50_tin200_best.pt checkpoint in QADV_MODELS_DIR; it is not included in this archive."
        )
    state = torch.load(weights_path, map_location=device, weights_only=False)
    sd = state["model"] if isinstance(state, dict) and "model" in state else state
    import torchvision.models as tvm
    base = tvm.resnet50(weights=None)
    base.fc = nn.Linear(base.fc.in_features, 200)
    base.load_state_dict(sd)
    target_size = (state.get("target_size", 224)
                   if isinstance(state, dict) else 224)
    model = UpsampleWrapper(base, target_size=target_size).to(device).eval()
    val_acc = (float(state.get("val_acc", 0.0))
               if isinstance(state, dict) else 0.0)
    info = {
        "test_acc": val_acc,            # API uses 'test_acc' key, val_acc here
        "side": 64,
        "n_classes": 200,
        "source": f"resnet50_tin200_best.pt (transfer, val_acc={val_acc:.4f})",
    }
    return model, info
