"""
On-Demand 3D Reservoir Scene Builder (Phase 3 — Pure Python / NumPy / SciPy).
ZERO PyQt6 imports (Layer 1 — strictly lazy-loaded only when user requests 3D View).

Outputs:
1. `build_reservoir_3d_scene(auto_pta_json, grid_shape=(26, 26, 7), n_time_steps=12) -> dict`
   Parametric 3D geometry & 4D analytical image-well pressure diffusion field P(x, y, z, t).
2. `export_scene_to_gltf(scene_spec, output_path) -> str`
   Valid glTF 2.0 (.gltf) file with embedded base64 binary buffer.
3. `render_threejs_webgl_html(scene_spec) -> str`
   Self-contained interactive Three.js WebGL HTML5 viewer with built-in offline Canvas2D
   isometric/perspective 3D fallback for air-gapped portable / mobile use.
"""

from __future__ import annotations

import base64
import json
import math
import os
import struct
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import exp1

from src.utils.pta_constants import FIELD_DARCY_RADIAL, FIELD_DIFFUSIVITY_CONST

# Petrel-grade Corner-Point Geocellular Grid quality presets (NI, NJ, NK)
GRID_QUALITY_PRESETS: Dict[str, Tuple[int, int, int]] = {
    "standard": (34, 34, 8),
    "fine": (46, 46, 10),
    "ultra": (60, 60, 12),
}


def _safe_float(val: Any, default: float) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _conductivity_color(fcd: Optional[float]) -> str:
    if fcd is None:
        return "#22d3ee"
    if fcd >= 10.0:
        return "#06b6d4"  # High conductivity cyan
    if fcd >= 2.0:
        return "#38bdf8"  # Moderate-high sky blue
    if fcd >= 0.5:
        return "#f59e0b"  # Finite conductivity amber
    return "#f97316"  # Low conductivity orange


def _build_dfn_segments(
    domain_radius: float,
    h_ft: float,
    omega: float,
    lam: float,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """Generate deterministic procedural Discrete Fracture Network (DFN) for dual-porosity reservoirs."""
    rng = np.random.default_rng(seed)
    # Higher density for lower omega (more fracture storage contrast) and higher lambda
    om_clamped = float(np.clip(omega, 1e-4, 0.5))
    lam_clamped = float(np.clip(lam, 1e-9, 1e-2))
    intensity = np.clip((4.0 - math.log10(om_clamped)) * 0.14 + (math.log10(lam_clamped) + 9.0) * 0.08, 0.4, 1.35)
    n_fracs = int(np.clip(round(36 * intensity), 24, 96))

    segs: List[Dict[str, Any]] = []
    # Two dominant conjugate natural-fracture azimuth families (~30 deg & ~115 deg)
    for i in range(n_fracs):
        ang_base = math.radians(32.0 if (i % 2 == 0) else 118.0)
        ang = ang_base + float(rng.normal(0.0, math.radians(11.0)))
        r = domain_radius * math.sqrt(float(rng.uniform(0.04, 0.88)))
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        cx = r * math.cos(az)
        cy = r * math.sin(az)
        half_len = domain_radius * float(rng.uniform(0.07, 0.19))
        z0 = float(rng.uniform(-0.46 * h_ft, 0.10 * h_ft))
        z1 = min(0.46 * h_ft, z0 + float(rng.uniform(0.25, 0.72)) * h_ft)
        dx = half_len * math.cos(ang)
        dy = half_len * math.sin(ang)
        segs.append(
            {
                "x1": round(cx - dx, 2),
                "y1": round(cy - dy, 2),
                "x2": round(cx + dx, 2),
                "y2": round(cy + dy, 2),
                "z_bot": round(z0, 2),
                "z_top": round(z1, 2),
                "family": int(i % 2),
            }
        )
    return segs


def _eval_image_ei_field(
    xx: np.ndarray,
    yy: np.ndarray,
    zz: np.ndarray,
    t_hr: float,
    k_md: float,
    h_ft: float,
    q_bpd: float,
    B: float,
    mu_cp: float,
    phi: float,
    ct: float,
    rw_ft: float,
    Pi_psia: float,
    boundary_type: str,
    well_model: str,
    params: Dict[str, Any],
) -> np.ndarray:
    """Fast vectorized analytical Ei + image-well pressure diffusion P(x, y, z, t)."""
    eta = (FIELD_DIFFUSIVITY_CONST * max(k_md, 1e-4)) / (max(phi, 1e-4) * max(mu_cp, 1e-4) * max(ct, 1e-9))
    denom = max(4.0 * eta * max(t_hr, 1e-4), 1e-6)
    p_factor = (FIELD_DARCY_RADIAL * max(abs(q_bpd), 1e-3) * max(B, 0.2) * max(mu_cp, 1e-3)) / (
        max(k_md, 1e-4) * max(h_ft, 0.5)
    )

    # Image sources: list of (sx, sy, sign)
    sources: List[Tuple[float, float, float]] = [(0.0, 0.0, 1.0)]
    l1 = _safe_float(params.get("L1_ft"), 250.0)
    l2 = _safe_float(params.get("L2_ft"), 250.0)
    l3 = _safe_float(params.get("L3_ft"), 320.0)
    re = _safe_float(params.get("re_ft"), 900.0)
    xe = _safe_float(params.get("Xe_ft"), 1200.0)
    ye = _safe_float(params.get("Ye_ft"), 1000.0)
    theta_deg = _safe_float(params.get("theta_deg"), 90.0)

    if boundary_type == "single_sealing_fault":
        sources.append((2.0 * l1, 0.0, 1.0))
    elif boundary_type == "linear_constant_pressure":
        sources.append((2.0 * l1, 0.0, -1.0))
    elif boundary_type == "intersecting_faults":
        n_fold = max(int(round(360.0 / max(theta_deg, 15.0))), 2)
        n_fold = min(n_fold, 12)
        r_off = max(l1, 10.0)
        base_ang = math.radians(max(min(theta_deg, 179.0), 15.0) * 0.5)
        sources = []
        for k_i in range(n_fold):
            ang = base_ang + (2.0 * math.pi * k_i) / n_fold
            sx = r_off * (math.cos(ang) - math.cos(base_ang))
            sy = r_off * (math.sin(ang) - math.sin(base_ang))
            sources.append((sx, sy, 1.0))
    elif boundary_type == "parallel_faults_channel":
        w = max(l1 + l2, 40.0)
        for m in range(1, 5):
            sources.append((2.0 * m * w, 0.0, 1.0))
            sources.append((-2.0 * m * w, 0.0, 1.0))
            sources.append((2.0 * l1 + 2.0 * (m - 1) * w, 0.0, 1.0))
            sources.append((-2.0 * l2 - 2.0 * (m - 1) * w, 0.0, 1.0))
    elif boundary_type == "u_shaped_3_faults":
        w = max(l1 + l2, 40.0)
        base_imgs = [(0.0, 0.0, 1.0)]
        for m in range(1, 4):
            base_imgs.append((2.0 * m * w, 0.0, 1.0))
            base_imgs.append((-2.0 * m * w, 0.0, 1.0))
            base_imgs.append((2.0 * l1 + 2.0 * (m - 1) * w, 0.0, 1.0))
            base_imgs.append((-2.0 * l2 - 2.0 * (m - 1) * w, 0.0, 1.0))
        sources = list(base_imgs) + [(sx, 2.0 * l3 - sy, sgn) for sx, sy, sgn in base_imgs]
    elif boundary_type == "closed_rectangular":
        for ix in (-1, 0, 1):
            for iy in (-1, 0, 1):
                if ix == 0 and iy == 0:
                    continue
                sources.append((ix * xe, iy * ye, 1.0))
    elif boundary_type == "circular_constant_pressure":
        # Enforce zero drawdown at r >= re smoothly
        pass

    # Hydraulic fracture line-source spread along Y for fractured wells
    if well_model in ("icvf", "fcvf", "ufvf"):
        xf = max(_safe_float(params.get("xf_ft"), 120.0), 10.0)
        frac_pts = [(-0.75 * xf, 0.0, 1.0 / 3.0), (0.0, 0.0, 1.0 / 3.0), (0.75 * xf, 0.0, 1.0 / 3.0)]
        expanded: List[Tuple[float, float, float]] = []
        for sx, sy, sgn in sources[:9]:
            for fy, fx, w_f in frac_pts:
                expanded.append((sx + fx, sy + fy, sgn * w_f))
        sources = expanded
    elif well_model == "horizontal_well":
        lh = max(_safe_float(params.get("Lh_ft"), 400.0), 50.0)
        h_pts = [(-0.35 * lh, 0.0, 1.0 / 3.0), (0.0, 0.0, 1.0 / 3.0), (0.35 * lh, 0.0, 1.0 / 3.0)]
        expanded = []
        for sx, sy, sgn in sources[:9]:
            for hx, hy, w_h in h_pts:
                expanded.append((sx + hx, sy + hy, sgn * w_h))
        sources = expanded

    dp_sum = np.zeros_like(xx, dtype=np.float64)
    rw2 = max(rw_ft, 0.2) ** 2
    for sx, sy, sgn in sources:
        r2 = np.maximum((xx - sx) ** 2 + (yy - sy) ** 2, rw2 * 25.0)
        u = np.clip(r2 / denom, 1e-10, 60.0)
        dp_sum += sgn * exp1(u)

    # Smooth boundary condition adjustment for circular outer boundaries
    rr = np.sqrt(xx ** 2 + yy ** 2)
    if boundary_type == "circular_constant_pressure":
        cp_mask = np.clip(1.0 - (rr / max(re, 50.0)) ** 2, 0.0, 1.0)
        dp_sum *= cp_mask
    elif boundary_type == "closed_circular":
        # Pseudo-steady-state average depletion contribution inside cylinder
        pss_boost = np.where(rr <= re * 1.02, 1.8 * (eta * max(t_hr, 1e-4)) / max(re ** 2, 1e4), 0.0)
        dp_sum += pss_boost

    # Slight vertical attenuation for partial penetration
    if well_model == "partial_penetration":
        b_ratio = float(np.clip(_safe_float(params.get("b"), 0.4), 0.15, 0.95))
        z_norm = np.abs(zz) / max(0.5 * h_ft, 1.0)
        dp_sum *= np.exp(-1.1 * np.maximum(z_norm - b_ratio, 0.0) ** 2)

    dp_psi = np.maximum(p_factor * dp_sum, 0.0)
    # Clip runaway drawdown near rw for clean heatmap color scaling
    p_drop_cap = max(0.85 * Pi_psia, 500.0)
    dp_psi = np.minimum(dp_psi, p_drop_cap)
    return Pi_psia - dp_psi


def _extract_iso_contours_2d(
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    p_2d: np.ndarray,
    levels: List[float],
) -> List[Dict[str, Any]]:
    """Lightweight marching-squares segment extractor for mid-Z pressure iso-contours (zero matplotlib overhead)."""
    nx, ny = p_2d.shape
    contours: List[Dict[str, Any]] = []
    for lvl in levels:
        segs: List[List[float]] = []
        for ix in range(nx - 1):
            x0, x1 = float(x_coords[ix]), float(x_coords[ix + 1])
            for iy in range(ny - 1):
                y0, y1 = float(y_coords[iy]), float(y_coords[iy + 1])
                v00 = float(p_2d[ix, iy]) - lvl
                v10 = float(p_2d[ix + 1, iy]) - lvl
                v11 = float(p_2d[ix + 1, iy + 1]) - lvl
                v01 = float(p_2d[ix, iy + 1]) - lvl
                pts: List[Tuple[float, float]] = []
                if (v00 < 0) != (v10 < 0):
                    t = v00 / (v00 - v10 + 1e-12)
                    pts.append((x0 + t * (x1 - x0), y0))
                if (v10 < 0) != (v11 < 0):
                    t = v10 / (v10 - v11 + 1e-12)
                    pts.append((x1, y0 + t * (y1 - y0)))
                if (v11 < 0) != (v01 < 0):
                    t = v11 / (v11 - v01 + 1e-12)
                    pts.append((x1 - t * (x1 - x0), y1))
                if (v01 < 0) != (v00 < 0):
                    t = v01 / (v01 - v00 + 1e-12)
                    pts.append((x0, y1 - t * (y1 - y0)))
                if len(pts) >= 2:
                    segs.append([round(pts[0][0], 1), round(pts[0][1], 1), round(pts[1][0], 1), round(pts[1][1], 1)])
        contours.append({"level_psia": round(float(lvl), 1), "segments_xy": segs})
    return contours


def _petrel_rainbow_rgba_vec(t: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Vectorized classic E&P Petrel Rainbow colormap (Blue -> Cyan -> Green -> Yellow -> Orange -> Red)."""
    tc = np.clip(np.asarray(t, dtype=np.float32), 0.0, 1.0)
    stops = np.array([0.0, 0.2, 0.45, 0.68, 0.85, 1.0], dtype=np.float32)
    r_s = np.array([0.07, 0.05, 0.14, 0.94, 0.98, 0.84], dtype=np.float32)
    g_s = np.array([0.22, 0.68, 0.80, 0.86, 0.48, 0.13], dtype=np.float32)
    b_s = np.array([0.78, 0.94, 0.36, 0.12, 0.08, 0.18], dtype=np.float32)
    r = np.interp(tc, stops, r_s)
    g = np.interp(tc, stops, g_s)
    b = np.interp(tc, stops, b_s)
    a = np.full_like(tc, float(alpha), dtype=np.float32)
    return np.stack([r, g, b, a], axis=-1).astype(np.float32)


def _build_petrel_corner_point_grid(
    *,
    shape: str,
    bnd_model: str,
    well_model: str,
    res_model: str,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    z_half: float,
    h_ft: float,
    re_ft: float,
    l1_ft: float,
    l2_ft: float,
    l3_ft: float,
    theta_deg: float,
    k_md: float,
    phi: float,
    Pi: float,
    rc_ft: float,
    xf_ft: float,
    params: Dict[str, Any],
    nx: int,
    ny: int,
    nz: int,
    t_steps: np.ndarray,
    p_frames_3d: List[np.ndarray],
) -> Dict[str, Any]:
    """
    Build a true 3D Corner-Point Stratigraphic Geocellular Grid (Petrel-style):
    - Smooth anticline dome + regional monocline dip + vertical fault throw across sealing faults
    - Active cell mask shaped accurately to cylinder / wedge_sector / channel_corridor / box
    - 5 correlated petrophysical / dynamic 3D properties (permeability, porosity, So, pressure 4D, drawdown)
    """
    x_edges = np.linspace(x_min, x_max, nx + 1, dtype=np.float64)
    y_edges = np.linspace(y_min, y_max, ny + 1, dtype=np.float64)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])

    xc2, yc2 = np.meshgrid(x_centers, y_centers, indexing="ij")
    xn2, yn2 = np.meshgrid(x_edges, y_edges, indexing="ij")

    span_x = max(x_max - x_min, 100.0)
    span_y = max(y_max - y_min, 100.0)
    span = max(span_x, span_y, 200.0)

    # 1. Active Cell Mask shaped to exact geological boundary
    if shape == "cylinder":
        active_2d = (xc2 ** 2 + yc2 ** 2) <= (re_ft * 1.02) ** 2
    elif shape == "wedge_sector":
        half_t = math.radians(np.clip(theta_deg, 20.0, 165.0) * 0.5)
        vx = -max(l1_ft, 40.0)
        dx_v = xc2 - vx
        dy_v = np.abs(yc2)
        in_wedge = (dx_v >= -0.04 * span) & (dy_v <= np.maximum(dx_v, 0.0) * math.tan(half_t) + 0.08 * span)
        active_2d = in_wedge & ((xc2 ** 2 + yc2 ** 2) <= (re_ft * 1.08) ** 2)
        if int(np.sum(active_2d)) < max(16, int(0.15 * nx * ny)):
            active_2d = (xc2 ** 2 + yc2 ** 2) <= (re_ft * 1.04) ** 2
    elif shape == "channel_corridor":
        active_2d = (xc2 >= -l2_ft - 0.02 * span_x) & (xc2 <= l1_ft + 0.02 * span_x)
        if bnd_model == "u_shaped_3_faults":
            active_2d = active_2d & (yc2 <= l3_ft + 0.02 * span_y)
    else:
        active_2d = np.ones((nx, ny), dtype=bool)
        if bnd_model in ("single_sealing_fault", "linear_constant_pressure"):
            active_2d = xc2 <= (l1_ft + 0.02 * span_x)

    if int(np.sum(active_2d)) < 4:
        active_2d[:, :] = True

    # 2. Smooth Anticline Top Horizon + Regional Dip + Realistic Vertical Fault Throw
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    r_norm2 = ((xn2 - cx) / max(0.5 * span_x, 1.0)) ** 2 + ((yn2 - cy) / max(0.5 * span_y, 1.0)) ** 2
    anticline = 0.22 * h_ft * np.exp(-1.15 * r_norm2)
    reg_dip = -0.08 * h_ft * ((xn2 - cx) / max(span_x, 1.0)) + 0.05 * h_ft * ((yn2 - cy) / max(span_y, 1.0))
    z_top = z_half + anticline + reg_dip

    # Subtle stratigraphic throw across sealing fault lines for authentic Petrel geology
    if bnd_model in ("single_sealing_fault", "parallel_faults_channel", "u_shaped_3_faults"):
        throw = 0.16 * h_ft
        fault_step = np.tanh((xn2 - 0.88 * l1_ft) / max(0.06 * span_x, 10.0))
        z_top = z_top - 0.5 * throw * (fault_step + 1.0)
        if bnd_model in ("parallel_faults_channel", "u_shaped_3_faults"):
            fault_step2 = np.tanh((-l2_ft * 0.88 - xn2) / max(0.06 * span_x, 10.0))
            z_top = z_top - 0.5 * throw * (fault_step2 + 1.0)

    # Non-uniform stratigraphic layer weights (slightly thicker middle pay zones)
    k_lin = np.linspace(0.0, 1.0, nz)
    weights = 0.78 + 0.44 * np.sin(np.pi * k_lin)
    weights = weights / np.sum(weights)
    cum_frac = np.concatenate([[0.0], np.cumsum(weights)])  # (nz+1,)

    # Slight lateral thickness variation (thickest at crest)
    local_h = h_ft * (0.90 + 0.18 * np.exp(-0.9 * r_norm2))
    z_nodes = z_top[:, :, None] - local_h[:, :, None] * cum_frac[None, None, :]  # (nx+1, ny+1, nz+1)
    z_centers = 0.125 * (
        z_nodes[:-1, :-1, :-1] + z_nodes[1:, :-1, :-1] + z_nodes[:-1, 1:, :-1] + z_nodes[1:, 1:, :-1]
        + z_nodes[:-1, :-1, 1:] + z_nodes[1:, :-1, 1:] + z_nodes[:-1, 1:, 1:] + z_nodes[1:, 1:, 1:]
    )

    # 3. Deterministic Smooth Petrophysical Heterogeneity (k, phi, So)
    seed_val = int(abs(round(k_md * 100.0 + phi * 1000.0 + re_ft))) % 99991 + 17
    rng = np.random.default_rng(seed_val)
    raw_noise = rng.standard_normal((nx, ny, nz))
    smooth_field = gaussian_filter(raw_noise, sigma=(2.2, 2.2, 1.1))
    smooth_std = float(np.std(smooth_field))
    if smooth_std > 1e-6:
        smooth_field = smooth_field / smooth_std

    # Stratigraphic layer quality multipliers (alternating high-perm pay & tighter baffles)
    layer_prof = 0.72 + 0.52 * np.sin(np.pi * (np.arange(nz) + 0.5) / nz)
    if nz >= 6:
        layer_prof[nz // 2] *= 1.18
        layer_prof[min(nz - 1, nz // 3)] *= 0.84

    log_k_var = 0.34 * smooth_field
    perm_3d = k_md * layer_prof[None, None, :] * np.exp(log_k_var)

    # Composite zone mobility adjustment outside rc_ft
    rr2 = xc2 ** 2 + yc2 ** 2
    if res_model == "radial_composite":
        m_ratio = max(_safe_float(params.get("M"), 1.0), 0.15)
        comp_blend = 0.5 * (1.0 + np.tanh((np.sqrt(rr2) - rc_ft) / max(0.08 * re_ft, 15.0)))
        perm_3d = perm_3d * (1.0 + comp_blend[:, :, None] * ((1.0 / m_ratio) - 1.0))

    # Fracture corridor conductivity boost along hydraulic fracture (y-axis plane x ~ 0, |y| <= xf_ft)
    if well_model in ("icvf", "fcvf", "ufvf"):
        dist_frac_x = np.abs(xc2)
        in_len = np.abs(yc2) <= max(xf_ft, 25.0)
        frac_boost = np.where(in_len, np.exp(-((dist_frac_x / max(0.05 * span_x, 12.0)) ** 2)), 0.0)
        perm_3d = perm_3d * (1.0 + 1.85 * frac_boost[:, :, None])
    elif res_model in ("dual_porosity_pss", "dual_porosity_transient", "dual_permeability"):
        dp_wave = 0.15 * (1.0 + np.sin(6.0 * xc2 / span_x) * np.cos(6.0 * yc2 / span_y))
        perm_3d = perm_3d * (1.0 + dp_wave[:, :, None])

    # Normalize pay average over active cells back to k_md
    act3 = active_2d[:, :, None]
    mean_act_k = float(np.mean(perm_3d[np.broadcast_to(act3, perm_3d.shape)]))
    if mean_act_k > 1e-6:
        perm_3d = perm_3d * (k_md / mean_act_k)
    perm_3d = np.clip(perm_3d, max(0.05 * k_md, 0.05), max(4.5 * k_md, 5.0))

    # Porosity correlated with log10(k) around input phi
    rel_lk = np.log10(np.maximum(perm_3d, 1e-3)) - math.log10(max(k_md, 1e-3))
    poro_3d = np.clip(phi + 0.055 * rel_lk + 0.008 * smooth_field, 0.04, 0.34)

    # Depth-driven Oil Saturation (GOC at crest if gas cap/CP, OWC at flank/aquifer)
    z_act = z_centers[np.broadcast_to(act3, z_centers.shape)]
    z_lo = float(np.min(z_act))
    z_hi = float(np.max(z_act))
    z_span = max(z_hi - z_lo, 1.0)
    owc_z = z_lo + (0.28 if bnd_model in ("circular_constant_pressure", "linear_constant_pressure") else 0.18) * z_span
    goc_z = z_hi - (0.14 if bnd_model == "circular_constant_pressure" else -0.50) * z_span
    sw_ir = float(np.clip(params.get("Sw", 0.22), 0.10, 0.45))

    so_oil = (1.0 - sw_ir) * (0.5 * (1.0 + np.tanh((z_centers - owc_z) / max(0.08 * z_span, 2.0))))
    if bnd_model == "circular_constant_pressure":
        so_oil = so_oil * (0.5 * (1.0 + np.tanh((goc_z - z_centers) / max(0.06 * z_span, 1.5))))
    # Higher perm retains slightly higher movable oil saturation
    so_3d = np.clip(so_oil * (0.94 + 0.08 * np.clip(rel_lk, -0.8, 0.8)), 0.05, 0.88)

    # Compact 4D pressure frames for smooth timeline scrubbing (keep JSON lean on ultra grid)
    n_t_src = len(p_frames_3d)
    max_frames = 12 if (nx * ny * nz * n_t_src) <= 145_000 else (6 if (nx * ny * nz) <= 24_000 else 4)
    if n_t_src <= max_frames:
        idx_sel = list(range(n_t_src))
    else:
        idx_sel = sorted(set(np.linspace(0, n_t_src - 1, max_frames, dtype=int).tolist()))

    p4d_list = []
    p4d_times = []
    p_min_4d = Pi
    p_max_4d = Pi
    for i_t in idx_sel:
        arr = p_frames_3d[i_t]
        p_act = arr[np.broadcast_to(act3, arr.shape)]
        p_min_4d = min(p_min_4d, float(np.min(p_act)))
        p_max_4d = max(p_max_4d, float(np.max(p_act)))
        p4d_list.append(np.round(arr, 1).tolist())
        p4d_times.append(round(float(t_steps[i_t]), 3))

    perm_act = perm_3d[np.broadcast_to(act3, perm_3d.shape)]
    poro_act = poro_3d[np.broadcast_to(act3, poro_3d.shape)]
    so_act = so_3d[np.broadcast_to(act3, so_3d.shape)]
    dd_max = max(Pi - p_min_4d, 1.0)

    return {
        "grid_shape": [nx, ny, nz],
        "active_cell_count": int(np.sum(active_2d) * nz),
        "total_cell_count": int(nx * ny * nz),
        "x_edges": np.round(x_edges, 2).tolist(),
        "y_edges": np.round(y_edges, 2).tolist(),
        "x_centers": np.round(x_centers, 2).tolist(),
        "y_centers": np.round(y_centers, 2).tolist(),
        "z_nodes": np.round(z_nodes, 2).tolist(),
        "active_mask": active_2d.astype(np.uint8).tolist(),
        "fluid_contacts": {
            "owc_z_ft": round(owc_z, 2),
            "goc_z_ft": round(goc_z, 2) if bnd_model == "circular_constant_pressure" else None,
        },
        "properties": {
            "permeability_md": np.round(perm_3d, 2).tolist(),
            "porosity_frac": np.round(poro_3d, 4).tolist(),
            "saturation_oil": np.round(so_3d, 3).tolist(),
            "pressure_4d_psia": p4d_list,
            "pressure_4d_times_hr": p4d_times,
            "Pi_psia": round(Pi, 1),
        },
        "property_ranges": {
            "pressure": {"min": round(p_min_4d, 1), "max": round(p_max_4d, 1), "unit": "psia", "label": "Áp suất P(x,y,z,t)"},
            "drawdown": {"min": 0.0, "max": round(dd_max, 1), "unit": "psi", "label": "Suy giảm ΔP"},
            "permeability": {"min": round(float(np.min(perm_act)), 2), "max": round(float(np.max(perm_act)), 2), "unit": "mD", "label": "Độ thấm k"},
            "porosity": {"min": round(float(np.min(poro_act)), 4), "max": round(float(np.max(poro_act)), 4), "unit": "v/v", "label": "Độ rỗng φ"},
            "saturation": {"min": round(float(np.min(so_act)), 3), "max": round(float(np.max(so_act)), 3), "unit": "v/v", "label": "Bão hòa dầu So"},
        },
    }


def build_reservoir_3d_scene(
    auto_pta_json: Dict[str, Any],
    grid_shape: Tuple[int, int, int] = (36, 36, 8),
    n_time_steps: int = 12,
    quality: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build a complete Petrel-grade parametric 3D Corner-Point reservoir scene specification
    driven by AutoPTAIdentifier JSON. Pure Python / NumPy / SciPy.
    """
    if quality and quality.lower() in GRID_QUALITY_PRESETS:
        grid_shape = GRID_QUALITY_PRESETS[quality.lower()]
    best = auto_pta_json.get("best_model") or {}
    well_model = str(best.get("well_model") or (auto_pta_json.get("well_model") or {}).get("type") or "vertical_radial")
    res_model = str(
        best.get("reservoir_model") or (auto_pta_json.get("reservoir_model") or {}).get("type") or "homogeneous"
    )
    bnd_model = str(
        best.get("boundary_model") or (auto_pta_json.get("boundary_model") or {}).get("type") or "infinite"
    )
    params = dict(auto_pta_json.get("parameters") or {})
    pvt = dict(auto_pta_json.get("pvt_rock_used") or {})

    k_md = _safe_float(params.get("k_md"), 35.0)
    h_ft = max(_safe_float(pvt.get("h_ft"), 60.0), 10.0)
    q_bpd = _safe_float(pvt.get("q_bpd"), 1000.0)
    bo = _safe_float(pvt.get("B_rb_stb"), 1.25)
    mu_cp = _safe_float(pvt.get("mu_cp"), 1.20)
    phi = _safe_float(pvt.get("phi"), 0.18)
    ct = _safe_float(pvt.get("ct_psi_inv"), 1.2e-5)
    rw_ft = _safe_float(pvt.get("rw_ft"), 0.354)
    Pi = _safe_float(params.get("Pi_psia", pvt.get("Pi_psia")), 3500.0)
    skin = _safe_float(params.get("skin"), 0.0)

    r_inv = max(_safe_float(params.get("radius_of_investigation_ft"), 650.0), 150.0)
    re_ft = max(_safe_float(params.get("re_ft"), r_inv), 180.0)
    l1_ft = max(_safe_float(params.get("L1_ft"), 0.40 * re_ft), 40.0)
    l2_ft = max(_safe_float(params.get("L2_ft"), 0.45 * re_ft), 40.0)
    l3_ft = max(_safe_float(params.get("L3_ft"), 0.65 * re_ft), 60.0)
    theta_deg = float(np.clip(_safe_float(params.get("theta_deg"), 90.0), 20.0, 165.0))
    xe_ft = max(_safe_float(params.get("Xe_ft"), 1.8 * re_ft), 250.0)
    ye_ft = max(_safe_float(params.get("Ye_ft"), 1.4 * re_ft), 250.0)
    xf_ft = max(_safe_float(params.get("xf_ft"), 140.0), 20.0)
    fcd = params.get("F_CD")
    rc_ft = _safe_float(params.get("rc_ft"), 0.45 * re_ft)
    lh_ft = max(_safe_float(params.get("Lh_ft"), 0.65 * re_ft), 120.0)
    b_ratio = float(np.clip(_safe_float(params.get("b"), 0.45), 0.15, 0.95))
    omega = _safe_float(params.get("omega"), 0.05)
    lam = _safe_float(params.get("lambda_"), 1e-6)

    # 1. Domain shape
    if bnd_model in ("closed_circular", "circular_constant_pressure", "infinite"):
        shape = "cylinder"
        span_x = re_ft
        span_y = re_ft
        x_min, x_max = -re_ft, re_ft
        y_min, y_max = -re_ft, re_ft
    elif bnd_model == "closed_rectangular":
        shape = "rectangular_box"
        span_x = 0.5 * xe_ft
        span_y = 0.5 * ye_ft
        x_min, x_max = -span_x, span_x
        y_min, y_max = -span_y, span_y
    elif bnd_model in ("parallel_faults_channel", "u_shaped_3_faults"):
        shape = "channel_corridor"
        w = l1_ft + l2_ft
        half_len = max(1.1 * r_inv, 1.0 * w, 400.0)
        x_min, x_max = -l2_ft, l1_ft
        y_min = -half_len
        y_max = l3_ft if bnd_model == "u_shaped_3_faults" else half_len
        span_x = max(l1_ft, l2_ft, 0.5 * w)
        span_y = max(abs(y_min), abs(y_max))
    elif bnd_model == "intersecting_faults":
        shape = "wedge_sector"
        x_min, x_max = -0.35 * re_ft, re_ft
        y_min, y_max = -0.75 * re_ft, 0.85 * re_ft
        span_x = re_ft
        span_y = re_ft
    elif bnd_model in ("single_sealing_fault", "linear_constant_pressure"):
        shape = "rectangular_box"
        ext = max(l1_ft * 1.45, re_ft * 0.9)
        x_min, x_max = -ext, l1_ft
        y_min, y_max = -ext, ext
        span_x = max(abs(x_min), abs(x_max))
        span_y = ext
    else:
        shape = "cylinder"
        x_min, x_max = -re_ft, re_ft
        y_min, y_max = -re_ft, re_ft
        span_x = span_y = re_ft

    horiz_span = max(x_max - x_min, y_max - y_min, 200.0)
    # Visual vertical exaggeration so reservoir thickness reads clearly in 3D
    z_exag = float(np.clip((0.22 * horiz_span) / h_ft, 1.0, 12.0))
    z_half = 0.5 * h_ft

    domain = {
        "shape": shape,
        "x_min": round(x_min, 2),
        "x_max": round(x_max, 2),
        "y_min": round(y_min, 2),
        "y_max": round(y_max, 2),
        "z_min": round(-z_half, 2),
        "z_max": round(z_half, 2),
        "radius_ft": round(re_ft, 2),
        "thickness_h_ft": round(h_ft, 2),
        "channel_width_ft": round(l1_ft + l2_ft, 2) if bnd_model in ("parallel_faults_channel", "u_shaped_3_faults") else None,
        "wedge_theta_deg": round(theta_deg, 1) if bnd_model == "intersecting_faults" else None,
        "z_exaggeration": round(z_exag, 2),
        "color": "#334155",
        "opacity": 0.22,
    }

    # 2. Wellbore & Skin Halo
    if well_model == "horizontal_well":
        traj = [[round(-0.5 * lh_ft, 2), 0.0, 0.0], [round(0.5 * lh_ft, 2), 0.0, 0.0]]
        surface_to_heel = [[0.0, 0.0, round(z_half + 0.55 * h_ft, 2)], [0.0, 0.0, 0.0]]
        perf = traj
    elif well_model == "partial_penetration":
        surface_to_heel = [[0.0, 0.0, round(z_half + 0.55 * h_ft, 2)], [0.0, 0.0, round(z_half, 2)]]
        traj = [[0.0, 0.0, round(z_half, 2)], [0.0, 0.0, round(-z_half, 2)]]
        perf = [[0.0, 0.0, round(z_half, 2)], [0.0, 0.0, round(z_half - b_ratio * h_ft, 2)]]
    else:
        surface_to_heel = [[0.0, 0.0, round(z_half + 0.55 * h_ft, 2)], [0.0, 0.0, round(z_half, 2)]]
        traj = [[0.0, 0.0, round(z_half, 2)], [0.0, 0.0, round(-z_half, 2)]]
        perf = traj

    skin_radius_ft = float(np.clip(abs(skin) * 6.5 + 14.0, 12.0, 0.16 * horiz_span))
    wellbore = {
        "model": well_model,
        "trajectory_xyz": traj,
        "surface_casing_xyz": surface_to_heel,
        "perforated_xyz": perf,
        "skin": round(skin, 3),
        "skin_halo": {
            "radius_ft": round(skin_radius_ft, 2),
            "height_ft": round(h_ft, 2),
            "type": "stimulation" if skin < -0.5 else ("damage" if skin > 0.5 else "neutral"),
            "color": "#10b981" if skin < -0.5 else ("#ef4444" if skin > 0.5 else "#94a3b8"),
            "opacity": 0.28,
        },
        "color": "#e2e8f0",
    }

    # 3. Fractures (Hydraulic bi-wing & procedural DFN)
    hydraulic_wings: List[Dict[str, Any]] = []
    if well_model in ("icvf", "fcvf", "ufvf"):
        f_color = _conductivity_color(_safe_float(fcd, 5.0) if fcd is not None else (50.0 if well_model == "icvf" else 1.5))
        hydraulic_wings.append(
            {
                "name": f"Hydraulic Fracture ({well_model.upper()})",
                "xf_ft": round(xf_ft, 2),
                "F_CD": round(_safe_float(fcd, 50.0 if well_model == "icvf" else 1.5), 3),
                "corners_xyz": [
                    [0.0, round(-xf_ft, 2), round(-z_half, 2)],
                    [0.0, round(xf_ft, 2), round(-z_half, 2)],
                    [0.0, round(xf_ft, 2), round(z_half, 2)],
                    [0.0, round(-xf_ft, 2), round(z_half, 2)],
                ],
                "color": f_color,
                "opacity": 0.72,
            }
        )

    dfn_segments: List[Dict[str, Any]] = []
    if res_model in ("dual_porosity_pss", "dual_porosity_transient", "dual_permeability"):
        dfn_segments = _build_dfn_segments(min(span_x, span_y) * 0.92, h_ft, omega, lam)

    fractures = {
        "hydraulic_wings": hydraulic_wings,
        "dfn_segments": dfn_segments,
        "is_dual_porosity": len(dfn_segments) > 0,
        "omega": round(omega, 5) if len(dfn_segments) > 0 else None,
        "lambda_": lam if len(dfn_segments) > 0 else None,
    }

    # 4. Geological Boundaries (Sealing Faults, Constant Pressure, Composite Shells)
    sealing_faults: List[Dict[str, Any]] = []
    constant_pressure_surfaces: List[Dict[str, Any]] = []
    composite_shells: List[Dict[str, Any]] = []

    def _plane_corners(x0: float, y0: float, x1: float, y1: float) -> List[List[float]]:
        return [
            [round(x0, 2), round(y0, 2), round(-z_half * 1.15, 2)],
            [round(x1, 2), round(y1, 2), round(-z_half * 1.15, 2)],
            [round(x1, 2), round(y1, 2), round(z_half * 1.15, 2)],
            [round(x0, 2), round(y0, 2), round(z_half * 1.15, 2)],
        ]

    if bnd_model == "single_sealing_fault":
        sealing_faults.append(
            {
                "id": "F1",
                "label": f"Đứt gãy kín F1 (L1={l1_ft:.0f} ft)",
                "distance_ft": round(l1_ft, 1),
                "corners_xyz": _plane_corners(l1_ft, y_min, l1_ft, y_max),
                "callout_xyz": [round(l1_ft, 1), 0.0, round(z_half * 1.25, 1)],
                "color": "#ef4444",
                "hatched": True,
                "opacity": 0.72,
            }
        )
    elif bnd_model == "linear_constant_pressure":
        constant_pressure_surfaces.append(
            {
                "id": "CP1",
                "label": f"Biên đẳng áp (Aquifer/Gas Cap, L={l1_ft:.0f} ft)",
                "kind": "linear",
                "distance_ft": round(l1_ft, 1),
                "corners_xyz": _plane_corners(l1_ft, y_min, l1_ft, y_max),
                "callout_xyz": [round(l1_ft, 1), 0.0, round(z_half * 1.25, 1)],
                "color": "#06b6d4",
                "opacity": 0.45,
            }
        )
    elif bnd_model == "intersecting_faults":
        half_t = math.radians(theta_deg * 0.5)
        len_f = max(re_ft * 1.05, l1_ft * 2.0, l2_ft * 2.0)
        vx = -max(l1_ft, 40.0)
        vy = 0.0
        for idx_f, (sgn, lbl_d) in enumerate(((1.0, l1_ft), (-1.0, l2_ft))):
            ex = vx + len_f * math.cos(sgn * half_t)
            ey = vy + len_f * math.sin(sgn * half_t)
            sealing_faults.append(
                {
                    "id": f"F{idx_f + 1}",
                    "label": f"Đứt gãy kín F{idx_f + 1} (L{idx_f + 1}={lbl_d:.0f} ft, θ={theta_deg:.0f}°)",
                    "distance_ft": round(lbl_d, 1),
                    "corners_xyz": _plane_corners(vx, vy, ex, ey),
                    "callout_xyz": [round(0.5 * (vx + ex), 1), round(0.5 * (vy + ey), 1), round(z_half * 1.25, 1)],
                    "color": "#ef4444" if idx_f == 0 else "#f97316",
                    "hatched": True,
                    "opacity": 0.72,
                }
            )
    elif bnd_model == "parallel_faults_channel":
        sealing_faults.append(
            {
                "id": "F1",
                "label": f"Biên kênh F1 (L1={l1_ft:.0f} ft)",
                "distance_ft": round(l1_ft, 1),
                "corners_xyz": _plane_corners(l1_ft, y_min, l1_ft, y_max),
                "callout_xyz": [round(l1_ft, 1), 0.0, round(z_half * 1.25, 1)],
                "color": "#ef4444",
                "hatched": True,
                "opacity": 0.72,
            }
        )
        sealing_faults.append(
            {
                "id": "F2",
                "label": f"Biên kênh F2 (L2={l2_ft:.0f} ft)",
                "distance_ft": round(l2_ft, 1),
                "corners_xyz": _plane_corners(-l2_ft, y_min, -l2_ft, y_max),
                "callout_xyz": [round(-l2_ft, 1), 0.0, round(z_half * 1.25, 1)],
                "color": "#f97316",
                "hatched": True,
                "opacity": 0.72,
            }
        )
    elif bnd_model == "u_shaped_3_faults":
        sealing_faults.extend(
            [
                {
                    "id": "F1",
                    "label": f"Vách kênh F1 (L1={l1_ft:.0f} ft)",
                    "distance_ft": round(l1_ft, 1),
                    "corners_xyz": _plane_corners(l1_ft, y_min, l1_ft, l3_ft),
                    "callout_xyz": [round(l1_ft, 1), 0.0, round(z_half * 1.25, 1)],
                    "color": "#ef4444",
                    "hatched": True,
                    "opacity": 0.72,
                },
                {
                    "id": "F2",
                    "label": f"Vách kênh F2 (L2={l2_ft:.0f} ft)",
                    "distance_ft": round(l2_ft, 1),
                    "corners_xyz": _plane_corners(-l2_ft, y_min, -l2_ft, l3_ft),
                    "callout_xyz": [round(-l2_ft, 1), 0.0, round(z_half * 1.25, 1)],
                    "color": "#f97316",
                    "hatched": True,
                    "opacity": 0.72,
                },
                {
                    "id": "F3",
                    "label": f"Đáy chữ U F3 (L3={l3_ft:.0f} ft)",
                    "distance_ft": round(l3_ft, 1),
                    "corners_xyz": _plane_corners(-l2_ft, l3_ft, l1_ft, l3_ft),
                    "callout_xyz": [0.0, round(l3_ft, 1), round(z_half * 1.25, 1)],
                    "color": "#dc2626",
                    "hatched": True,
                    "opacity": 0.75,
                },
            ]
        )
    elif bnd_model == "closed_rectangular":
        for fid, p0, p1, dist_v in (
            ("E", (x_max, y_min), (x_max, y_max), abs(x_max)),
            ("W", (x_min, y_min), (x_min, y_max), abs(x_min)),
            ("N", (x_min, y_max), (x_max, y_max), abs(y_max)),
            ("S", (x_min, y_min), (x_max, y_min), abs(y_min)),
        ):
            sealing_faults.append(
                {
                    "id": f"WALL_{fid}",
                    "label": f"Biên kín {fid} ({dist_v:.0f} ft)",
                    "distance_ft": round(dist_v, 1),
                    "corners_xyz": _plane_corners(p0[0], p0[1], p1[0], p1[1]),
                    "callout_xyz": [round(0.5 * (p0[0] + p1[0]), 1), round(0.5 * (p0[1] + p1[1]), 1), round(z_half * 1.2, 1)],
                    "color": "#e11d48",
                    "hatched": True,
                    "opacity": 0.48,
                }
            )
    elif bnd_model == "closed_circular":
        sealing_faults.append(
            {
                "id": "CLOSED_RING",
                "label": f"Biên kín tròn (re={re_ft:.0f} ft)",
                "kind": "cylinder",
                "distance_ft": round(re_ft, 1),
                "radius_ft": round(re_ft, 1),
                "callout_xyz": [round(re_ft, 1), 0.0, round(z_half * 1.2, 1)],
                "color": "#e11d48",
                "hatched": True,
                "opacity": 0.36,
            }
        )
    elif bnd_model == "circular_constant_pressure":
        constant_pressure_surfaces.append(
            {
                "id": "CP_RING",
                "label": f"Biên đẳng áp tròn Aquifer/Gas Cap (re={re_ft:.0f} ft)",
                "kind": "cylinder",
                "distance_ft": round(re_ft, 1),
                "radius_ft": round(re_ft, 1),
                "callout_xyz": [round(re_ft, 1), 0.0, round(z_half * 1.2, 1)],
                "color": "#06b6d4",
                "opacity": 0.38,
            }
        )

    if res_model == "radial_composite":
        rc_eff = float(np.clip(rc_ft, 50.0, 0.85 * min(span_x, span_y)))
        composite_shells.append(
            {
                "id": "RAD_COMP",
                "kind": "cylinder",
                "label": f"Vùng phức hợp hướng tâm (rc={rc_eff:.0f} ft, M={_safe_float(params.get('M'), 1.0):.2f})",
                "radius_ft": round(rc_eff, 1),
                "color": "#a855f7",
                "opacity": 0.28,
            }
        )
    elif res_model == "linear_composite":
        rc_eff = float(np.clip(rc_ft, 50.0, 0.75 * span_x))
        composite_shells.append(
            {
                "id": "LIN_COMP",
                "kind": "plane",
                "label": f"Ranh giới chất lưu tuyến tính (Lc={rc_eff:.0f} ft)",
                "corners_xyz": _plane_corners(rc_eff, y_min, rc_eff, y_max),
                "color": "#a855f7",
                "opacity": 0.35,
            }
        )

    # 5. Fast 4D Analytical Pressure Diffusion Field P(x, y, z, t)
    nx, ny, nz = int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2])
    n_t = max(int(n_time_steps), 2)
    x_coords = np.linspace(x_min, x_max, nx)
    y_coords = np.linspace(y_min, y_max, ny)
    z_coords = np.linspace(-z_half, z_half, nz)
    xx, yy, zz = np.meshgrid(x_coords, y_coords, z_coords, indexing="ij")

    curve_t = (auto_pta_json.get("curve") or {}).get("t_hr") or []
    t_end = max(float(curve_t[-1]), 10.0) if len(curve_t) >= 2 else 120.0
    t_start = max(min(float(curve_t[0]), 0.1), 0.05) if len(curve_t) >= 2 else 0.1
    t_steps = np.geomspace(t_start, t_end, n_t)

    mid_z = nz // 2
    p_frames: List[List[List[float]]] = []
    p_min_global = Pi
    p_max_global = Pi
    iso_frames: List[List[Dict[str, Any]]] = []

    p_3d_final = None
    p_frames_3d: List[np.ndarray] = []
    for idx_t, t_val in enumerate(t_steps):
        p_3d = _eval_image_ei_field(
            xx, yy, zz, float(t_val), k_md, h_ft, q_bpd, bo, mu_cp, phi, ct, rw_ft, Pi, bnd_model, well_model, params
        )
        p_frames_3d.append(p_3d)
        p_min_global = min(p_min_global, float(np.min(p_3d)))
        p_max_global = max(p_max_global, float(np.max(p_3d)))
        p_mid = p_3d[:, :, mid_z]
        p_frames.append([[round(float(v), 1) for v in row] for row in p_mid])
        if idx_t == n_t - 1:
            p_3d_final = p_3d

        lvls = np.linspace(float(np.percentile(p_mid, 18)), float(np.percentile(p_mid, 88)), 4).tolist()
        iso_frames.append(_extract_iso_contours_2d(x_coords, y_coords, p_mid, lvls))

    # Build true 3D Corner-Point Stratigraphic Geocellular Grid (Petrel-grade)
    petrel_grid = _build_petrel_corner_point_grid(
        shape=shape,
        bnd_model=bnd_model,
        well_model=well_model,
        res_model=res_model,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        z_half=z_half,
        h_ft=h_ft,
        re_ft=re_ft,
        l1_ft=l1_ft,
        l2_ft=l2_ft,
        l3_ft=l3_ft,
        theta_deg=theta_deg,
        k_md=k_md,
        phi=phi,
        Pi=Pi,
        rc_ft=rc_ft,
        xf_ft=xf_ft,
        params=params,
        nx=nx,
        ny=ny,
        nz=nz,
        t_steps=t_steps,
        p_frames_3d=p_frames_3d,
    )

    # Downsampled final 3D pressure slice profiles for X/Y/Z cross-section sliders
    assert p_3d_final is not None
    p_final_3d_list = [
        [[round(float(v), 1) for v in zrow] for zrow in yrow]
        for yrow in p_3d_final
    ]

    return {
        "schema_version": "1.0.0",
        "source_name": str(auto_pta_json.get("source_name", "unknown")),
        "models": {
            "well_model": well_model,
            "reservoir_model": res_model,
            "boundary_model": bnd_model,
        },
        "summary_metrics": {
            "k_md": round(k_md, 3),
            "kh_md_ft": round(_safe_float(params.get("kh_md_ft"), k_md * h_ft), 1),
            "skin": round(skin, 3),
            "Pi_psia": round(Pi, 1),
            "re_ft": round(re_ft, 1),
            "h_ft": round(h_ft, 1),
            "r_inv_ft": round(r_inv, 1),
            "drainage_area_acres": params.get("drainage_area_acres"),
            "estimated_OOIP_stb": params.get("estimated_OOIP_stb"),
            "estimated_OGIP_mscf": params.get("estimated_OGIP_mscf"),
        },
        "domain": domain,
        "wellbore": wellbore,
        "fractures": fractures,
        "boundaries": {
            "sealing_faults": sealing_faults,
            "constant_pressure_surfaces": constant_pressure_surfaces,
            "composite_shells": composite_shells,
        },
        "pressure_field": {
            "grid_shape": [nx, ny, nz],
            "x_coords": [round(float(v), 2) for v in x_coords],
            "y_coords": [round(float(v), 2) for v in y_coords],
            "z_coords": [round(float(v), 2) for v in z_coords],
            "time_steps_hr": [round(float(v), 3) for v in t_steps],
            "p_min_psia": round(p_min_global, 1),
            "p_max_psia": round(p_max_global, 1),
            "mid_z_frames_psia": p_frames,
            "iso_contours_by_time": iso_frames,
            "final_volume_psia": p_final_3d_list,
        },
        "petrel_grid": petrel_grid,
        "copyright_signature": "BabyLeeSiniuchi",
    }


def _hex_to_rgba(hex_color: str, alpha: float = 1.0) -> List[float]:
    h = hex_color.lstrip("#")
    if len(h) == 6:
        return [
            round(int(h[0:2], 16) / 255.0, 4),
            round(int(h[2:4], 16) / 255.0, 4),
            round(int(h[4:6], 16) / 255.0, 4),
            round(float(alpha), 4),
        ]
    return [0.5, 0.6, 0.8, round(float(alpha), 4)]


def _quad_mesh(corners: List[List[float]], z_exag: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pts = np.asarray(corners, dtype=np.float32)
    # glTF uses Y-up right-handed coords: (x, z*z_exag, y)
    verts = np.column_stack([pts[:, 0], pts[:, 2] * z_exag, pts[:, 1]]).astype(np.float32)
    e1 = verts[1] - verts[0]
    e2 = verts[2] - verts[0]
    n = np.cross(e1, e2)
    norm = float(np.linalg.norm(n))
    n = (n / norm) if norm > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
    normals = np.tile(n, (4, 1)).astype(np.float32)
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16)
    return verts, normals, indices


def _cylinder_mesh(
    radius: float,
    z_min: float,
    z_max: float,
    z_exag: float,
    segments: int = 24,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts = []
    normals = []
    indices = []
    y0, y1 = float(z_min) * z_exag, float(z_max) * z_exag
    for i in range(segments):
        ang = (2.0 * math.pi * i) / segments
        ca, sa = math.cos(ang), math.sin(ang)
        verts.append([radius * ca, y0, radius * sa])
        normals.append([ca, 0.0, sa])
        verts.append([radius * ca, y1, radius * sa])
        normals.append([ca, 0.0, sa])
    for i in range(segments):
        a = 2 * i
        b = 2 * i + 1
        c = 2 * ((i + 1) % segments)
        d = c + 1
        indices.extend([a, c, b, b, c, d])
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(normals, dtype=np.float32),
        np.asarray(indices, dtype=np.uint16),
    )


def export_scene_to_gltf(scene_spec: Dict[str, Any], output_path: str) -> str:
    """Export reservoir 3D scene specification to a valid standalone glTF 2.0 (.gltf) with embedded base64 buffer."""
    z_exag = float((scene_spec.get("domain") or {}).get("z_exaggeration", 1.0))
    dom = scene_spec.get("domain") or {}
    z_min, z_max = float(dom.get("z_min", -30.0)), float(dom.get("z_max", 30.0))

    raw_buf = bytearray()
    buffer_views: List[Dict[str, Any]] = []
    accessors: List[Dict[str, Any]] = []
    materials: List[Dict[str, Any]] = []
    meshes: List[Dict[str, Any]] = []
    nodes: List[Dict[str, Any]] = []

    def _add_mesh(
        name: str,
        verts: np.ndarray,
        normals: np.ndarray,
        indices: np.ndarray,
        rgba: List[float],
        colors: Optional[np.ndarray] = None,
    ) -> None:
        # Align 4 bytes
        while len(raw_buf) % 4 != 0:
            raw_buf.append(0)
        v_off = len(raw_buf)
        raw_buf.extend(verts.tobytes())
        v_len = len(verts.tobytes())
        bv_v = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": v_off, "byteLength": v_len, "target": 34962})
        acc_v = len(accessors)
        accessors.append(
            {
                "bufferView": bv_v,
                "componentType": 5126,
                "count": int(len(verts)),
                "type": "VEC3",
                "min": [round(float(x), 4) for x in verts.min(axis=0)],
                "max": [round(float(x), 4) for x in verts.max(axis=0)],
            }
        )

        n_off = len(raw_buf)
        raw_buf.extend(normals.tobytes())
        n_len = len(normals.tobytes())
        bv_n = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": n_off, "byteLength": n_len, "target": 34962})
        acc_n = len(accessors)
        accessors.append(
            {
                "bufferView": bv_n,
                "componentType": 5126,
                "count": int(len(normals)),
                "type": "VEC3",
            }
        )

        attrs: Dict[str, int] = {"POSITION": acc_v, "NORMAL": acc_n}
        if colors is not None:
            c_arr = np.asarray(colors, dtype=np.float32)
            c_off = len(raw_buf)
            raw_buf.extend(c_arr.tobytes())
            bv_c = len(buffer_views)
            buffer_views.append({"buffer": 0, "byteOffset": c_off, "byteLength": len(c_arr.tobytes()), "target": 34962})
            acc_c = len(accessors)
            accessors.append(
                {
                    "bufferView": bv_c,
                    "componentType": 5126,
                    "count": int(len(c_arr)),
                    "type": "VEC4",
                }
            )
            attrs["COLOR_0"] = acc_c

        i_off = len(raw_buf)
        raw_buf.extend(indices.tobytes())
        i_len = len(indices.tobytes())
        bv_i = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": i_off, "byteLength": i_len, "target": 34963})
        acc_i = len(accessors)
        accessors.append(
            {
                "bufferView": bv_i,
                "componentType": 5123,
                "count": int(len(indices)),
                "type": "SCALAR",
                "min": [int(indices.min())],
                "max": [int(indices.max())],
            }
        )

        mat_idx = len(materials)
        mat_def: Dict[str, Any] = {
            "name": f"mat_{name}",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0] if colors is not None else rgba,
                "metallicFactor": 0.08,
                "roughnessFactor": 0.62,
            },
            "doubleSided": True,
        }
        if rgba[3] < 0.99:
            mat_def["alphaMode"] = "BLEND"
        materials.append(mat_def)

        mesh_idx = len(meshes)
        meshes.append(
            {
                "name": name,
                "primitives": [
                    {
                        "attributes": attrs,
                        "indices": acc_i,
                        "material": mat_idx,
                    }
                ],
            }
        )
        nodes.append({"name": name, "mesh": mesh_idx})

    # Smooth subdivided Corner-Point structural horizons + lateral walls (Petrel-style with vertex colors)
    pg = scene_spec.get("petrel_grid")
    if pg and pg.get("z_nodes") and pg.get("properties", {}).get("pressure_4d_psia"):
        xe = np.asarray(pg["x_edges"], dtype=np.float32)
        ye = np.asarray(pg["y_edges"], dtype=np.float32)
        zn_arr = np.asarray(pg["z_nodes"], dtype=np.float32)
        act = np.asarray(pg["active_mask"], dtype=bool)
        p_vol = np.asarray(pg["properties"]["pressure_4d_psia"][-1], dtype=np.float32)
        pr = (pg.get("property_ranges") or {}).get("pressure") or {"min": float(np.min(p_vol)), "max": float(np.max(p_vol))}
        p_lo, p_hi = float(pr["min"]), max(float(pr["max"]), float(pr["min"]) + 1e-3)
        nx, ny, nz = [int(x) for x in pg["grid_shape"]]

        verts_h: List[List[float]] = []
        norms_h: List[List[float]] = []
        cols_h: List[List[float]] = []
        idx_h: List[int] = []

        def _append_quad(c0, c1, c2, c3, val_norm: float):
            if len(verts_h) + 4 > 65000:
                return
            base = len(verts_h)
            v0 = np.array([c0[0], c0[2] * z_exag, c0[1]], dtype=np.float32)
            v1 = np.array([c1[0], c1[2] * z_exag, c1[1]], dtype=np.float32)
            v2 = np.array([c2[0], c2[2] * z_exag, c2[1]], dtype=np.float32)
            v3 = np.array([c3[0], c3[2] * z_exag, c3[1]], dtype=np.float32)
            n = np.cross(v1 - v0, v2 - v0)
            nl = float(np.linalg.norm(n))
            n = (n / nl) if nl > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
            rgba_c = _petrel_rainbow_rgba_vec(np.array([val_norm], dtype=np.float32), alpha=0.95)[0].tolist()
            for vp in (v0, v1, v2, v3):
                verts_h.append(vp.tolist())
                norms_h.append(n.tolist())
                cols_h.append(rgba_c)
            idx_h.extend([base, base + 1, base + 2, base, base + 2, base + 3])

        for i in range(nx):
            for j in range(ny):
                if not act[i, j]:
                    continue
                x0, x1, y0, y1 = float(xe[i]), float(xe[i + 1]), float(ye[j]), float(ye[j + 1])
                # Top horizon (k=0)
                t_val = (float(p_vol[i, j, 0]) - p_lo) / (p_hi - p_lo)
                _append_quad(
                    (x0, y0, float(zn_arr[i, j, 0])),
                    (x1, y0, float(zn_arr[i + 1, j, 0])),
                    (x1, y1, float(zn_arr[i + 1, j + 1, 0])),
                    (x0, y1, float(zn_arr[i, j + 1, 0])),
                    t_val,
                )
                # Exposed lateral stratigraphic faces along outer boundary of active mask
                for di, dj, p_idx_fn in (
                    (-1, 0, lambda k: ((x0, y0, float(zn_arr[i, j, k])), (x0, y1, float(zn_arr[i, j + 1, k])))),
                    (1, 0, lambda k: ((x1, y0, float(zn_arr[i + 1, j, k])), (x1, y1, float(zn_arr[i + 1, j + 1, k])))),
                    (0, -1, lambda k: ((x0, y0, float(zn_arr[i, j, k])), (x1, y0, float(zn_arr[i + 1, j, k])))),
                    (0, 1, lambda k: ((x0, y1, float(zn_arr[i, j + 1, k])), (x1, y1, float(zn_arr[i + 1, j + 1, k])))),
                ):
                    ni, nj = i + di, j + dj
                    is_ext = ni < 0 or ni >= nx or nj < 0 or nj >= ny or (not act[ni, nj])
                    if is_ext:
                        for k in range(nz):
                            a0, a1 = p_idx_fn(k)
                            b0, b1 = p_idx_fn(k + 1)
                            kv = (float(p_vol[i, j, k]) - p_lo) / (p_hi - p_lo)
                            _append_quad(a0, a1, b1, b0, kv)

        if verts_h:
            _add_mesh(
                "Petrel_CornerPoint_Reservoir",
                np.asarray(verts_h, dtype=np.float32),
                np.asarray(norms_h, dtype=np.float32),
                np.asarray(idx_h, dtype=np.uint16),
                [1.0, 1.0, 1.0, 1.0],
                colors=np.asarray(cols_h, dtype=np.float32),
            )
    elif dom.get("shape") == "cylinder":
        v, n, idx = _cylinder_mesh(float(dom.get("radius_ft", 500.0)), z_min, z_max, z_exag, segments=32)
        _add_mesh("Reservoir_Domain_Cylinder", v, n, idx, _hex_to_rgba("#38bdf8", 0.18))
    else:
        xn, xx = float(dom.get("x_min", -400.0)), float(dom.get("x_max", 400.0))
        yn, yx = float(dom.get("y_min", -400.0)), float(dom.get("y_max", 400.0))
        sides = [
            [[xn, yn, z_min], [xx, yn, z_min], [xx, yn, z_max], [xn, yn, z_max]],
            [[xx, yx, z_min], [xn, yx, z_min], [xn, yx, z_max], [xx, yx, z_max]],
            [[xx, yn, z_min], [xx, yx, z_min], [xx, yx, z_max], [xx, yn, z_max]],
            [[xn, yx, z_min], [xn, yn, z_min], [xn, yn, z_max], [xn, yx, z_max]],
        ]
        for s_i, quad in enumerate(sides):
            v, n, idx = _quad_mesh(quad, z_exag)
            _add_mesh(f"Reservoir_Wall_{s_i}", v, n, idx, _hex_to_rgba("#38bdf8", 0.16))

    # Wellbore shaft cylinder
    wb_r = max(float(dom.get("radius_ft", 400.0)) * 0.015, 6.0)
    v, n, idx = _cylinder_mesh(wb_r, z_min, z_max + 0.5 * (z_max - z_min), z_exag, segments=12)
    _add_mesh("Wellbore_Shaft", v, n, idx, _hex_to_rgba("#e2e8f0", 1.0))

    # Hydraulic fracture wings
    for w_i, wing in enumerate((scene_spec.get("fractures") or {}).get("hydraulic_wings") or []):
        v, n, idx = _quad_mesh(wing["corners_xyz"], z_exag)
        _add_mesh(f"Hydraulic_Fracture_{w_i}", v, n, idx, _hex_to_rgba(wing.get("color", "#22d3ee"), 0.72))

    # Sealing faults
    for f_obj in (scene_spec.get("boundaries") or {}).get("sealing_faults") or []:
        if f_obj.get("kind") == "cylinder":
            v, n, idx = _cylinder_mesh(float(f_obj["radius_ft"]), z_min * 1.15, z_max * 1.15, z_exag, segments=32)
            _add_mesh(f_obj.get("id", "SealingRing"), v, n, idx, _hex_to_rgba(f_obj.get("color", "#ef4444"), 0.36))
        elif "corners_xyz" in f_obj:
            v, n, idx = _quad_mesh(f_obj["corners_xyz"], z_exag)
            _add_mesh(f_obj.get("id", "SealingFault"), v, n, idx, _hex_to_rgba(f_obj.get("color", "#ef4444"), 0.70))

    # Constant-pressure boundaries
    for cp_obj in (scene_spec.get("boundaries") or {}).get("constant_pressure_surfaces") or []:
        if cp_obj.get("kind") == "cylinder":
            v, n, idx = _cylinder_mesh(float(cp_obj["radius_ft"]), z_min * 1.15, z_max * 1.15, z_exag, segments=32)
            _add_mesh(cp_obj.get("id", "CPRing"), v, n, idx, _hex_to_rgba("#06b6d4", 0.38))
        elif "corners_xyz" in cp_obj:
            v, n, idx = _quad_mesh(cp_obj["corners_xyz"], z_exag)
            _add_mesh(cp_obj.get("id", "CPPlane"), v, n, idx, _hex_to_rgba("#06b6d4", 0.45))

    # Composite shells
    for comp in (scene_spec.get("boundaries") or {}).get("composite_shells") or []:
        if comp.get("kind") == "cylinder":
            v, n, idx = _cylinder_mesh(float(comp["radius_ft"]), z_min, z_max, z_exag, segments=28)
            _add_mesh(comp.get("id", "CompositeShell"), v, n, idx, _hex_to_rgba("#a855f7", 0.28))
        elif "corners_xyz" in comp:
            v, n, idx = _quad_mesh(comp["corners_xyz"], z_exag)
            _add_mesh(comp.get("id", "CompositePlane"), v, n, idx, _hex_to_rgba("#a855f7", 0.35))

    b64_uri = "data:application/octet-stream;base64," + base64.b64encode(bytes(raw_buf)).decode("ascii")
    gltf_doc = {
        "asset": {"version": "2.0", "generator": "PTA FlowRegime Studio 3D Builder"},
        "scene": 0,
        "scenes": [{"name": "ReservoirScene", "nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(raw_buf), "uri": b64_uri}],
    }
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as gf:
        json.dump(gltf_doc, gf, ensure_ascii=False)
    return output_path


def render_threejs_webgl_html(scene_spec: Dict[str, Any]) -> str:
    """
    Generate self-contained zero-CDN Hardware WebGL2 (GLSL 300 es) Petrel x AutoCAD 3D Studio HTML5.
    Delegates to `core.modeling3d.webgl2_studio_template` with fwidth() quad/PEBI borders,
    6 colormaps, 4 render modes, ViewCube, 1/2/4-pane CAD Quad View, 4K PNG export,
    and leak-free `disposeGLResources()` cleanup.
    """
    from core.modeling3d.webgl2_studio_template import render_webgl2_petrel_autocad_html

    return render_webgl2_petrel_autocad_html(scene_spec)


def build_workstation_mesh_bundle(
    spec: Dict[str, Any],
    quality: str = "high",
    grid_mode: str = "lgr",
    t_hr: float = 100.0,
) -> Dict[str, Any]:
    """Build Phase 3A-3C workstation 3D bundle (mesh, transient field, iso-shells, streamlines, entities)."""
    from core.modeling3d.glsl_shaders import build_subsurface_entity_buffers
    from core.modeling3d.mesh_builder import ReservoirMeshBuilder
    from core.modeling3d.transient_3d_physics import (
        evaluate_3d_transient_field,
        extract_3d_pressure_isosurfaces,
        trace_3d_fluid_streamlines,
    )

    scene_spec = (
        spec
        if ("petrel_grid" in spec and "wellbore" in spec)
        else build_reservoir_3d_scene(spec, quality="standard")
    )
    use_lgr = str(grid_mode).lower() != "pebi"
    mesh = ReservoirMeshBuilder.build_corner_point_mesh(scene_spec, quality=quality, use_lgr=use_lgr)
    transient = evaluate_3d_transient_field(mesh, t_hr=t_hr)
    iso_buf = extract_3d_pressure_isosurfaces(mesh, transient["drawdown_psi"])
    streams = trace_3d_fluid_streamlines(mesh, transient["vx"], transient["vy"], transient["vz"])
    entities = build_subsurface_entity_buffers(scene_spec)
    pebi = ReservoirMeshBuilder.build_pebi_voronoi_mesh(scene_spec) if not use_lgr else None
    return {
        "scene_spec": scene_spec,
        "mesh": mesh,
        "pebi": pebi,
        "transient": transient,
        "iso_buffer": iso_buf,
        "streamlines": streams,
        "entities": entities,
    }
