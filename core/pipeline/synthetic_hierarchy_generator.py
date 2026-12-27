"""
Hierarchical Multi-Combination Synthetic PTA Generator (Phase 2.4).
Covers all Phase 1 Well x Reservoir x Geological Boundary models for Colab training.
Does NOT run heavy training locally — intended for notebooks/Colab_03_*.ipynb.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from core.physics.pta_analytical_models import (
    BOUNDARY_MODELS,
    PTAAnalyticalSolver,
    RESERVOIR_MODELS,
    WELL_MODELS,
)

# Canonical 8 legacy flow-regime indices (aligned with src/data/generator.py)
REGIME_8 = (
    "WBS",
    "Fracture_Linear",
    "Bilinear",
    "IARF",
    "Dual_Porosity",
    "PSS",
    "Constant_Pressure",
    "Sealing_Fault",
)


def generate_hierarchical_sample(
    t_D: np.ndarray,
    seed: Optional[int] = None,
    well_model: Optional[str] = None,
    reservoir_model: Optional[str] = None,
    boundary_model: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Generate one labeled dimensionless PTA curve across the full hierarchical taxonomy:
    (well_model, reservoir_model, boundary_model, 8-regime vector, ground-truth params).
    """
    rng = np.random.default_rng(seed)

    wm = well_model or str(rng.choice(WELL_MODELS, p=[0.42, 0.08, 0.16, 0.16, 0.09, 0.09]))
    rm = reservoir_model or str(rng.choice(RESERVOIR_MODELS, p=[0.40, 0.16, 0.14, 0.06, 0.06, 0.10, 0.08]))
    bm = boundary_model or str(
        rng.choice(BOUNDARY_MODELS, p=[0.20, 0.14, 0.12, 0.12, 0.08, 0.12, 0.06, 0.08, 0.08])
    )

    params: Dict[str, Any] = {
        "C_D": float(10.0 ** rng.uniform(0.5, 4.0)),
        "skin": float(rng.uniform(-3.0, 10.0)),
        "x_fD": float(10.0 ** rng.uniform(1.5, 2.7)),
        "F_CD": float(10.0 ** rng.uniform(-0.5, 1.3)),
        "b": float(rng.uniform(0.15, 0.60)),
        "h_D": float(rng.uniform(80.0, 450.0)),
        "z_wD": float(rng.uniform(0.25, 0.75)),
        "L_hD": float(rng.uniform(250.0, 1200.0)),
        "beta_k": float(rng.uniform(0.15, 0.70)),
        "omega": float(10.0 ** rng.uniform(-3.0, -0.8)),
        "lambda_": float(10.0 ** rng.uniform(-7.0, -3.5)),
        "kappa": float(rng.uniform(0.75, 0.98)),
        "M": float(10.0 ** rng.uniform(-0.6, 0.8)),
        "eta_r": float(10.0 ** rng.uniform(-0.6, 0.8)),
        "r_cD": float(10.0 ** rng.uniform(1.8, 2.8)),
        "L_cD": float(10.0 ** rng.uniform(1.8, 2.8)),
        "L_1D": float(10.0 ** rng.uniform(1.7, 2.8)),
        "L_2D": float(10.0 ** rng.uniform(1.7, 2.9)),
        "L_3D": float(10.0 ** rng.uniform(2.0, 3.1)),
        "r_eD": float(10.0 ** rng.uniform(2.2, 3.4)),
        "X_eD": float(10.0 ** rng.uniform(2.4, 3.5)),
        "Y_eD": float(10.0 ** rng.uniform(2.4, 3.5)),
        "theta_deg": float(rng.choice([30.0, 45.0, 60.0, 90.0, 120.0])),
        "fault_mode": "sealing_sealing" if rng.random() > 0.25 else "sealing_constant_pressure",
    }

    res = PTAAnalyticalSolver.solve_dimensionless(
        t_D, well_model=wm, reservoir_model=rm, boundary_model=bm, params=params, L_bourdet=float(rng.uniform(0.10, 0.25)), stehfest_N=10
    )
    p_D = res["p_D"]
    dp_D = res["dp_D"]

    # Add realistic gauge noise
    noise_lvl = float(rng.uniform(0.002, 0.025))
    p_D_noisy = np.maximum(p_D * (1.0 + rng.normal(0.0, noise_lvl, size=len(p_D))), 1e-6)
    dp_D_noisy = np.maximum(dp_D * (1.0 + rng.normal(0.0, noise_lvl, size=len(dp_D))), 1e-6)

    y8 = np.zeros(len(REGIME_8), dtype=np.float32)
    y8[0] = 1.0 if params["C_D"] > 5.0 else 0.0
    if wm in ("icvf", "ufvf"):
        y8[1] = 1.0
    elif wm == "fcvf":
        y8[2] = 1.0
    y8[3] = 1.0
    if rm in ("dual_porosity_pss", "dual_porosity_transient", "dual_permeability"):
        y8[4] = 1.0
    if bm in ("closed_circular", "closed_rectangular"):
        y8[5] = 1.0
    if bm in ("linear_constant_pressure", "circular_constant_pressure") or params["fault_mode"] == "sealing_constant_pressure":
        if bm in ("linear_constant_pressure", "circular_constant_pressure"):
            y8[6] = 1.0
    if bm in ("single_sealing_fault", "intersecting_faults", "parallel_faults_channel", "u_shaped_3_faults"):
        y8[7] = 1.0

    labels = {
        "well_model": wm,
        "well_class": WELL_MODELS.index(wm),
        "reservoir_model": rm,
        "reservoir_class": RESERVOIR_MODELS.index(rm),
        "boundary_model": bm,
        "boundary_class": BOUNDARY_MODELS.index(bm),
        "regimes_8": y8,
        "params": params,
    }
    return p_D_noisy.astype(np.float32), dp_D_noisy.astype(np.float32), labels


def generate_hierarchical_dataset(
    num_samples: int = 2000,
    num_points: int = 128,
    t_min: float = 1e-1,
    t_max: float = 1e8,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate a multi-head hierarchical dataset array ready for Colab PyTorch training."""
    rng = np.random.default_rng(seed)
    t_D = np.geomspace(t_min, t_max, num_points)
    X = np.zeros((num_samples, 2, num_points), dtype=np.float32)
    y_well = np.zeros(num_samples, dtype=np.int64)
    y_res = np.zeros(num_samples, dtype=np.int64)
    y_bnd = np.zeros(num_samples, dtype=np.int64)
    y_reg8 = np.zeros((num_samples, len(REGIME_8)), dtype=np.float32)

    for i in range(num_samples):
        p_D, dp_D, lbl = generate_hierarchical_sample(t_D, seed=int(rng.integers(0, 2**31 - 1)))
        X[i, 0, :] = p_D
        X[i, 1, :] = dp_D
        y_well[i] = lbl["well_class"]
        y_res[i] = lbl["reservoir_class"]
        y_bnd[i] = lbl["boundary_class"]
        y_reg8[i, :] = lbl["regimes_8"]

    return {
        "t_D": t_D,
        "X": X,
        "y_well": y_well,
        "y_reservoir": y_res,
        "y_boundary": y_bnd,
        "y_regimes_8": y_reg8,
        "well_classes": list(WELL_MODELS),
        "reservoir_classes": list(RESERVOIR_MODELS),
        "boundary_classes": list(BOUNDARY_MODELS),
    }
