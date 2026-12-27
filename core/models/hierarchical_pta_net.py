"""
Multi-Head Hierarchical PTA Classifier (`HierarchicalPTANet`, v5).
Pure Python / NumPy / PyTorch — ZERO PyQt6 imports (Layer 1).

Matches `notebooks/Colab_03_Full_Boundary_Hierarchical_PTA_Training.ipynb` exactly:
- Head 1 (`well_model` — 6 classes)
- Head 2 (`reservoir_model` — 7 classes)
- Head 3 (`boundary_model` — 9 classes)
- Head 4 (`regimes_8` — 8 multi-label flow regimes)
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.pipeline.synthetic_hierarchy_generator import REGIME_8


class SEBlock1D(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        mid = max(ch // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(ch, mid),
            nn.SiLU(),
            nn.Linear(mid, ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1)
        return x * w


class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.10):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=5, stride=stride, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch)
        self.drop = nn.Dropout(dropout)
        self.skip = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.se(self.bn2(self.conv2(h)))
        return F.silu(h + self.skip(x))


class HierarchicalPTANet(nn.Module):
    """Mạng phân cấp 4 đầu ra: well_model, reservoir_model, boundary_model, regimes_8."""

    def __init__(self, n_well: int = 6, n_res: int = 7, n_bnd: int = 9, n_reg8: int = 8):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(),
        )
        self.b1 = ResBlock1D(64, 128, stride=2)
        self.b2 = ResBlock1D(128, 192, stride=2)
        self.b3 = ResBlock1D(192, 256, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head_shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Dropout(0.20),
        )
        self.head_well = nn.Linear(256, n_well)
        self.head_res = nn.Linear(256, n_res)
        self.head_bnd = nn.Linear(256, n_bnd)
        self.head_reg8 = nn.Linear(256, n_reg8)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        h = self.b3(self.b2(self.b1(h)))
        z = self.head_shared(self.pool(h))
        return self.head_well(z), self.head_res(z), self.head_bnd(z), self.head_reg8(z)


_MODEL_CACHE: Dict[str, Dict[str, Any]] = {}


def _has_usable_cuda() -> bool:
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() <= 0:
            return False
        _ = torch.cuda.get_device_properties(0)
        return True
    except Exception:
        return False


def _load_hierarchical_bundle(ckpt_path: str) -> Optional[Dict[str, Any]]:
    norm_p = os.path.abspath(ckpt_path)
    if norm_p in _MODEL_CACHE:
        return _MODEL_CACHE[norm_p]
    if not os.path.isfile(norm_p):
        return None
    device = torch.device("cuda" if _has_usable_cuda() else "cpu")
    ckpt = torch.load(norm_p, map_location="cpu", weights_only=False)
    well_classes = list(ckpt["well_classes"])
    res_classes = list(ckpt["reservoir_classes"])
    bnd_classes = list(ckpt["boundary_classes"])
    model = HierarchicalPTANet(
        n_well=len(well_classes),
        n_res=len(res_classes),
        n_bnd=len(bnd_classes),
        n_reg8=len(REGIME_8),
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model = model.to(device)
    model.eval()
    bundle = {
        "model": model,
        "device": device,
        "X_mean": np.asarray(ckpt["X_mean"], dtype=np.float32),
        "X_std": np.asarray(ckpt["X_std"], dtype=np.float32),
        "well_classes": well_classes,
        "reservoir_classes": res_classes,
        "boundary_classes": bnd_classes,
    }
    _MODEL_CACHE[norm_p] = bundle
    return bundle


def clear_hierarchical_cache() -> None:
    _MODEL_CACHE.clear()


def predict_hierarchical_from_curve(
    dp_128: np.ndarray,
    derv_128: np.ndarray,
    ckpt_path: str,
) -> Optional[Dict[str, Any]]:
    """
    Run cached inference on a 128-point log-resampled curve `(dp_128, derv_128)`.
    Returns softmax probabilities for well/reservoir/boundary heads and sigmoid for 8 regimes.
    """
    bundle = _load_hierarchical_bundle(ckpt_path)
    if bundle is None:
        return None

    dp_a = np.asarray(dp_128, dtype=np.float32).reshape(1, 1, -1)
    der_a = np.asarray(derv_128, dtype=np.float32).reshape(1, 1, -1)
    if dp_a.shape[-1] != 128 or der_a.shape[-1] != 128:
        return None

    x_raw = np.concatenate([dp_a, der_a], axis=1)
    x_log = np.log10(np.clip(x_raw, 1e-8, 1e12)).astype(np.float32)
    x_norm = (x_log - bundle["X_mean"]) / bundle["X_std"]
    x_t = torch.tensor(x_norm, dtype=torch.float32, device=bundle["device"])

    with torch.no_grad():
        lw, lr_, lb, l8 = bundle["model"](x_t)
        pw = torch.softmax(lw, dim=1).cpu().numpy()[0]
        pr = torch.softmax(lr_, dim=1).cpu().numpy()[0]
        pb = torch.softmax(lb, dim=1).cpu().numpy()[0]
        p8 = torch.sigmoid(l8).cpu().numpy()[0]

    well_cls = bundle["well_classes"]
    res_cls = bundle["reservoir_classes"]
    bnd_cls = bundle["boundary_classes"]

    wi, ri, bi = int(np.argmax(pw)), int(np.argmax(pr)), int(np.argmax(pb))
    return {
        "well_model": {"type": well_cls[wi], "confidence": round(float(pw[wi]), 4)},
        "reservoir_model": {"type": res_cls[ri], "confidence": round(float(pr[ri]), 4)},
        "boundary_model": {"type": bnd_cls[bi], "confidence": round(float(pb[bi]), 4)},
        "probabilities": {
            "well_model": {c: round(float(v), 4) for c, v in zip(well_cls, pw)},
            "reservoir_model": {c: round(float(v), 4) for c, v in zip(res_cls, pr)},
            "boundary_model": {c: round(float(v), 4) for c, v in zip(bnd_cls, pb)},
            "regimes_8": {c: round(float(v), 4) for c, v in zip(REGIME_8, p8)},
        },
        "device": str(bundle["device"]),
    }
