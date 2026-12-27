"""
Ultra-Fine Workstation-Grade 3D Geological Mesh Generator (Phase 3A).
Pure Python / NumPy / SciPy — ZERO PyQt6 imports (Layer 1).

Supports:
1. High-resolution Petrel-style Corner-Point Structural Grid (up to 200x200x40 = 1.6M cells).
2. Conforming Logarithmic Local Grid Refinement (LGR) concentrating fine cells near wellbore
   and hydraulic fracture wings with zero T-junction cracks or seams.
3. Exact boundary sculpting: radial-clipped circular with rim snapping, asymmetric 1-fault,
   curvilinear intersecting-fault wedge sector, parallel/U-shaped channel, closed rectangle.
4. Smooth geological horizon topography (anticline dome + regional dip) + vertical fault throw.
5. Optional 2.5D extruded PEBI / Voronoi unstructured grid conforming to wellbore & fractures.
6. Vectorized exposed quad-face GPU vertex buffer (N, 10) for fwidth() anti-aliased rendering.
7. Binary glTF 2.0 (.glb) and Wavefront quad/polygon (.obj) exporters.
"""

from __future__ import annotations

import json
import math
import os
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import Voronoi

WORKSTATION_GRID_PRESETS: Dict[str, Tuple[int, int, int]] = {
    "standard": (48, 48, 12),   # 27,648 cells (fast headless/CI)
    "fine": (80, 80, 18),       # 115,200 cells
    "high": (120, 120, 24),     # 345,600 cells (default GPU workstation)
    "ultra": (200, 200, 40),    # 1,600,000 cells (Ultra Workstation)
}


def _sf(val: Any, default: float) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def build_lgr_axis(
    v_min: float,
    v_max: float,
    n_cells: int,
    focus_min: float = 0.0,
    focus_max: float = 0.0,
    lgr_strength: float = 3.2,
    use_lgr: bool = True,
) -> np.ndarray:
    """
    Generate a conforming C-infinity stretched 1D grid axis (n_cells + 1 nodes).
    Concentrates fine cells symmetrically near [focus_min, focus_max] using smooth sinh warping
    so cell sizes transition monotonically with zero T-junctions.
    """
    n = max(int(n_cells), 4)
    lo = float(v_min)
    hi = float(v_max)
    if hi <= lo:
        hi = lo + 100.0
    if not use_lgr or lgr_strength <= 1e-4:
        return np.linspace(lo, hi, n + 1, dtype=np.float32)

    f0 = float(np.clip(min(focus_min, focus_max), lo + 0.02 * (hi - lo), hi - 0.02 * (hi - lo)))
    f1 = float(np.clip(max(focus_min, focus_max), f0, hi - 0.02 * (hi - lo)))
    center = 0.5 * (f0 + f1)
    # Allocate nodes proportionally on left and right of focus center
    frac_left = float(np.clip((center - lo) / (hi - lo), 0.15, 0.85))
    n_left = max(2, min(n - 2, int(round(n * frac_left))))
    n_right = n - n_left

    k = float(np.clip(lgr_strength, 0.25, 6.0))
    denom = math.sinh(k)

    # Left half: [lo, center] refined near center (u=0 -> center, u=1 -> lo)
    u_l = np.linspace(1.0, 0.0, n_left + 1, dtype=np.float64)
    x_left = center - (center - lo) * (np.sinh(k * u_l) / denom)

    # Right half: [center, hi] refined near center (u=0 -> center, u=1 -> hi)
    u_r = np.linspace(0.0, 1.0, n_right + 1, dtype=np.float64)
    x_right = center + (hi - center) * (np.sinh(k * u_r) / denom)

    axis = np.concatenate([x_left[:-1], x_right])
    axis[0] = lo
    axis[-1] = hi
    return axis.astype(np.float32)


def _normalize_input_params(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Accept either AutoPTAIdentifier JSON or full build_reservoir_3d_scene() output dict."""
    models = spec.get("models") or spec.get("best_model") or {}
    well_model = str(models.get("well_model") or (spec.get("well_model") or {}).get("type") or "vertical_radial").lower()
    res_model = str(models.get("reservoir_model") or (spec.get("reservoir_model") or {}).get("type") or "homogeneous").lower()
    bnd_model = str(models.get("boundary_model") or (spec.get("boundary_model") or {}).get("type") or "infinite").lower()

    params = dict(spec.get("parameters") or {})
    sm = dict(spec.get("summary_metrics") or {})
    pvt = dict(spec.get("pvt_rock_used") or {})
    dom = dict(spec.get("domain") or {})

    k_md = max(_sf(params.get("k_md", sm.get("k_md")), 45.0), 0.05)
    h_ft = max(_sf(pvt.get("h_ft", sm.get("h_ft", dom.get("thickness_h_ft"))), 60.0), 10.0)
    phi = float(np.clip(_sf(pvt.get("phi"), 0.18), 0.04, 0.34))
    Pi = max(_sf(params.get("Pi_psia", sm.get("Pi_psia", pvt.get("Pi_psia"))), 3500.0), 100.0)
    q_bpd = max(abs(_sf(pvt.get("q_bpd"), 1000.0)), 1.0)
    bo = max(_sf(pvt.get("B_rb_stb"), 1.25), 0.5)
    mu_cp = max(_sf(pvt.get("mu_cp"), 1.2), 0.05)
    ct = max(_sf(pvt.get("ct_psi_inv"), 1.2e-5), 1e-8)
    rw_ft = max(_sf(pvt.get("rw_ft"), 0.354), 0.1)
    skin = _sf(params.get("skin", sm.get("skin")), 0.0)

    r_inv = max(_sf(params.get("radius_of_investigation_ft", sm.get("r_inv_ft")), 700.0), 180.0)
    re_ft = max(_sf(params.get("re_ft", sm.get("re_ft", dom.get("radius_ft"))), r_inv), 200.0)
    l1_ft = max(_sf(params.get("L1_ft"), 0.38 * re_ft), 45.0)
    l2_ft = max(_sf(params.get("L2_ft"), 0.44 * re_ft), 45.0)
    l3_ft = max(_sf(params.get("L3_ft"), 0.65 * re_ft), 60.0)
    theta_deg = float(np.clip(_sf(params.get("theta_deg", dom.get("wedge_theta_deg")), 90.0), 20.0, 165.0))
    xe_ft = max(_sf(params.get("Xe_ft"), 1.8 * re_ft), 280.0)
    ye_ft = max(_sf(params.get("Ye_ft"), 1.4 * re_ft), 280.0)
    xf_ft = max(_sf(params.get("xf_ft"), 150.0), 20.0)
    fcd = _sf(params.get("F_CD"), 50.0 if well_model == "icvf" else 1.5)
    rc_ft = max(_sf(params.get("rc_ft"), 0.46 * re_ft), 40.0)
    lh_ft = max(_sf(params.get("Lh_ft"), 0.62 * re_ft), 120.0)
    b_ratio = float(np.clip(_sf(params.get("b"), 0.45), 0.15, 0.95))
    omega = float(np.clip(_sf(params.get("omega"), 0.04), 1e-4, 0.5))
    lam = float(np.clip(_sf(params.get("lambda_"), 1e-6), 1e-9, 1e-2))
    m_ratio = max(_sf(params.get("M"), 1.0), 0.15)
    sw_ir = float(np.clip(_sf(pvt.get("Sw", params.get("Sw")), 0.22), 0.08, 0.48))

    # Determine domain bounds & shape
    if bnd_model in ("closed_circular", "circular_constant_pressure", "infinite"):
        shape = "cylinder"
        x_min, x_max = -re_ft, re_ft
        y_min, y_max = -re_ft, re_ft
    elif bnd_model == "closed_rectangular":
        shape = "rectangular_box"
        x_min, x_max = -0.5 * xe_ft, 0.5 * xe_ft
        y_min, y_max = -0.5 * ye_ft, 0.5 * ye_ft
    elif bnd_model in ("parallel_faults_channel", "u_shaped_3_faults"):
        shape = "channel_corridor"
        w = l1_ft + l2_ft
        half_len = max(1.1 * r_inv, 1.0 * w, 420.0)
        x_min, x_max = -l2_ft, l1_ft
        y_min = -half_len
        y_max = l3_ft if bnd_model == "u_shaped_3_faults" else half_len
    elif bnd_model == "intersecting_faults":
        shape = "wedge_sector"
        x_min, x_max = -max(l1_ft, 45.0), re_ft
        half_t = math.radians(theta_deg * 0.5)
        span_y = max(abs(x_max - x_min) * math.sin(half_t), 0.55 * re_ft)
        y_min, y_max = -span_y, span_y
    elif bnd_model in ("single_sealing_fault", "linear_constant_pressure"):
        shape = "asymmetric_fault"
        ext = max(l1_ft * 1.45, re_ft * 0.92)
        x_min, x_max = -ext, l1_ft
        y_min, y_max = -ext, ext
    else:
        shape = "cylinder"
        x_min, x_max = -re_ft, re_ft
        y_min, y_max = -re_ft, re_ft

    horiz_span = max(x_max - x_min, y_max - y_min, 200.0)
    z_exag_auto = float(np.clip((0.24 * horiz_span) / h_ft, 1.0, 20.0))

    return {
        "well_model": well_model,
        "reservoir_model": res_model,
        "boundary_model": bnd_model,
        "shape": shape,
        "k_md": k_md,
        "h_ft": h_ft,
        "phi": phi,
        "Pi": Pi,
        "q_bpd": q_bpd,
        "B": bo,
        "mu_cp": mu_cp,
        "ct": ct,
        "rw_ft": rw_ft,
        "skin": skin,
        "re_ft": re_ft,
        "r_inv_ft": r_inv,
        "L1_ft": l1_ft,
        "L2_ft": l2_ft,
        "L3_ft": l3_ft,
        "theta_deg": theta_deg,
        "Xe_ft": xe_ft,
        "Ye_ft": ye_ft,
        "xf_ft": xf_ft,
        "F_CD": fcd,
        "rc_ft": rc_ft,
        "Lh_ft": lh_ft,
        "b_ratio": b_ratio,
        "omega": omega,
        "lambda_": lam,
        "M": m_ratio,
        "Sw": sw_ir,
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
        "horiz_span": horiz_span,
        "z_exag_auto": z_exag_auto,
    }


def _compute_horizon_and_layers(
    x_nodes: np.ndarray,
    y_nodes: np.ndarray,
    nz: int,
    p: Dict[str, Any],
) -> np.ndarray:
    """
    Generate smooth bicubic-like geological stratigraphy (anticline dome + regional monocline dip
    + multi-harmonic surface undulation + authentic vertical fault throw across sealing faults).
    Returns Z_nodes of shape (nx+1, ny+1, nz+1) as float32.
    """
    h_ft = p["h_ft"]
    x_min, x_max = p["x_min"], p["x_max"]
    y_min, y_max = p["y_min"], p["y_max"]
    span_x = max(x_max - x_min, 100.0)
    span_y = max(y_max - y_min, 100.0)
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)

    xn = x_nodes.astype(np.float64)
    yn = y_nodes.astype(np.float64)
    ux = (xn - cx) / max(0.5 * span_x, 1.0)
    uy = (yn - cy) / max(0.5 * span_y, 1.0)
    r2 = ux ** 2 + uy ** 2

    # Smooth geological anticline crest + gentle monocline dip + subtle harmonic saddle
    anticline = 0.28 * h_ft * np.exp(-1.10 * r2)
    dip = -0.10 * h_ft * (ux * 0.5) + 0.06 * h_ft * (uy * 0.5)
    undulation = 0.045 * h_ft * (np.sin(2.4 * ux + 0.5) * np.cos(2.1 * uy - 0.3))
    z_top = 0.5 * h_ft + anticline + dip + undulation

    # Authentic vertical fault throw (displacement) near sealing fault plane(s)
    bm = p["boundary_model"]
    throw = 0.19 * h_ft
    if bm in ("single_sealing_fault", "parallel_faults_channel", "u_shaped_3_faults"):
        step1 = np.tanh((xn - 0.86 * p["L1_ft"]) / max(0.045 * span_x, 8.0))
        z_top = z_top - 0.5 * throw * (step1 + 1.0)
        if bm in ("parallel_faults_channel", "u_shaped_3_faults"):
            step2 = np.tanh((-0.86 * p["L2_ft"] - xn) / max(0.045 * span_x, 8.0))
            z_top = z_top - 0.5 * throw * (step2 + 1.0)
    elif bm == "intersecting_faults":
        # Gentle structural tilt up away from wedge apex
        vx = -max(p["L1_ft"], 45.0)
        z_top = z_top + 0.09 * h_ft * np.tanh((xn - vx) / max(0.35 * span_x, 20.0))

    # Non-uniform stratigraphic layer bed thickness (thicker pay zone in middle, tighter cap/base)
    k_lin = np.linspace(0.0, 1.0, nz, dtype=np.float64)
    bed_w = 0.68 + 0.56 * np.sin(np.pi * k_lin) + 0.14 * np.cos(3.0 * np.pi * k_lin)
    bed_w = np.maximum(bed_w, 0.25)
    bed_w /= np.sum(bed_w)
    cum_frac = np.concatenate([[0.0], np.cumsum(bed_w)])

    # Lateral isopach variation (subtle thinning toward flanks)
    local_h = h_ft * (0.88 + 0.20 * np.exp(-0.85 * r2))
    z_nodes = z_top[:, :, None] - local_h[:, :, None] * cum_frac[None, None, :]
    return np.nan_to_num(z_nodes, nan=0.0, posinf=h_ft, neginf=-h_ft).astype(np.float32)


def _compute_petrophysical_fields(
    xc: np.ndarray,
    yc: np.ndarray,
    zc: np.ndarray,
    active_2d: np.ndarray,
    p: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    """Generate smooth correlated 3D permeability (mD), porosity (v/v), and oil saturation (v/v)."""
    nx, ny, nz = zc.shape
    k_md = p["k_md"]
    phi = p["phi"]
    re_ft = p["re_ft"]
    span_x = max(p["x_max"] - p["x_min"], 100.0)
    span_y = max(p["y_max"] - p["y_min"], 100.0)

    seed = int(abs(round(k_md * 131.0 + phi * 997.0 + re_ft * 1.7))) % 99991 + 29
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((nx, ny, nz)).astype(np.float32)
    sig_xy = max(1.6, min(4.8, nx / 26.0))
    sig_z = max(0.85, min(2.2, nz / 10.0))
    smooth = gaussian_filter(noise, sigma=(sig_xy, sig_xy, sig_z))
    std = float(np.std(smooth))
    if std > 1e-6:
        smooth = smooth / std

    # Alternating high-k sandstone pay bands and tighter shale baffles
    k_pos = (np.arange(nz, dtype=np.float32) + 0.5) / nz
    layer_mult = 0.72 + 0.52 * np.sin(np.pi * k_pos) + 0.16 * np.sin(4.0 * np.pi * k_pos)
    layer_mult = np.maximum(layer_mult, 0.35)
    perm = (k_md * layer_mult[None, None, :] * np.exp(0.36 * smooth)).astype(np.float32)

    # Composite mobility shell
    if p["reservoir_model"] == "radial_composite":
        rr = np.sqrt(xc ** 2 + yc ** 2)
        blend = 0.5 * (1.0 + np.tanh((rr - p["rc_ft"]) / max(0.08 * re_ft, 15.0)))
        perm = perm * (1.0 + blend[:, :, None] * ((1.0 / p["M"]) - 1.0))

    # Fracture corridor enhancement
    if p["well_model"] in ("icvf", "fcvf", "ufvf"):
        in_len = np.abs(yc) <= max(p["xf_ft"], 25.0)
        f_boost = np.where(in_len, np.exp(-((np.abs(xc) / max(0.04 * span_x, 10.0)) ** 2)), 0.0).astype(np.float32)
        perm = perm * (1.0 + 2.1 * f_boost[:, :, None])
    elif p["reservoir_model"] in ("dual_porosity_pss", "dual_porosity_transient", "dual_permeability"):
        dp_wave = 0.18 * (1.0 + np.sin(6.5 * xc / span_x) * np.cos(6.5 * yc / span_y))
        perm = perm * (1.0 + dp_wave[:, :, None]).astype(np.float32)

    act_3d = np.broadcast_to(active_2d[:, :, None], perm.shape)
    mean_k = float(np.mean(perm[act_3d])) if np.any(act_3d) else k_md
    if mean_k > 1e-6:
        perm *= (k_md / mean_k)
    perm = np.clip(perm, max(0.05 * k_md, 0.05), max(5.0 * k_md, 6.0)).astype(np.float32)

    rel_lk = np.log10(np.maximum(perm, 1e-3)) - math.log10(max(k_md, 1e-3))
    poro = np.clip(phi + 0.052 * rel_lk + 0.009 * smooth, 0.04, 0.34).astype(np.float32)

    # Structural depth-driven oil saturation (OWC & optional GOC)
    z_act = zc[act_3d] if np.any(act_3d) else zc.ravel()
    z_lo, z_hi = float(np.min(z_act)), float(np.max(z_act))
    z_span = max(z_hi - z_lo, 1.0)
    is_cp = p["boundary_model"] in ("circular_constant_pressure", "linear_constant_pressure")
    owc_z = z_lo + (0.28 if is_cp else 0.17) * z_span
    goc_z = z_hi - (0.14 if p["boundary_model"] == "circular_constant_pressure" else -0.5) * z_span
    so = (1.0 - p["Sw"]) * (0.5 * (1.0 + np.tanh((zc - owc_z) / max(0.075 * z_span, 2.0))))
    if p["boundary_model"] == "circular_constant_pressure":
        so *= 0.5 * (1.0 + np.tanh((goc_z - zc) / max(0.06 * z_span, 1.5)))
    so = np.clip(so * (0.94 + 0.08 * np.clip(rel_lk, -0.8, 0.8)), 0.05, 0.88).astype(np.float32)

    return {
        "permeability_md": perm,
        "porosity_frac": poro,
        "saturation_oil": so,
        "owc_z_ft": np.float32(owc_z),
        "goc_z_ft": np.float32(goc_z) if p["boundary_model"] == "circular_constant_pressure" else None,
    }


@dataclass
class CornerPointMesh:
    """Compact float32 Corner-Point Geocellular Mesh container (supports up to 200x200x40)."""

    nx: int
    ny: int
    nz: int
    x_nodes: np.ndarray        # (nx+1, ny+1) float32
    y_nodes: np.ndarray        # (nx+1, ny+1) float32
    z_nodes: np.ndarray        # (nx+1, ny+1, nz+1) float32
    active_2d: np.ndarray      # (nx, ny) bool
    x_centers: np.ndarray      # (nx, ny) float32
    y_centers: np.ndarray      # (nx, ny) float32
    z_centers: np.ndarray      # (nx, ny, nz) float32
    permeability_md: np.ndarray
    porosity_frac: np.ndarray
    saturation_oil: np.ndarray
    params: Dict[str, Any]
    use_lgr: bool = True
    grid_mode: str = "lgr"
    owc_z_ft: float = -20.0
    goc_z_ft: Optional[float] = None
    extra_meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (self.nx, self.ny, self.nz)

    @property
    def active_cell_count(self) -> int:
        return int(np.sum(self.active_2d) * self.nz)

    @property
    def total_cell_count(self) -> int:
        return int(self.nx * self.ny * self.nz)


def _sutherland_hodgman_clip(poly: List[Tuple[float, float]], clip_poly: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Clip a 2D polygon against a CCW convex polygon."""
    def _inside(pt, a, b):
        return (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0]) >= -1e-9

    def _intersect(p1, p2, a, b):
        dx1, dy1 = p2[0] - p1[0], p2[1] - p1[1]
        dx2, dy2 = b[0] - a[0], b[1] - a[1]
        denom = dx1 * dy2 - dy1 * dx2
        if abs(denom) < 1e-12:
            return p2
        t = ((a[0] - p1[0]) * dy2 - (a[1] - p1[1]) * dx2) / denom
        return (p1[0] + t * dx1, p1[1] + t * dy1)

    output = list(poly)
    for i in range(len(clip_poly)):
        if not output:
            break
        a = clip_poly[i]
        b = clip_poly[(i + 1) % len(clip_poly)]
        input_list = output
        output = []
        s = input_list[-1]
        for e in input_list:
            if _inside(e, a, b):
                if not _inside(s, a, b):
                    output.append(_intersect(s, e, a, b))
                output.append(e)
            elif _inside(s, a, b):
                output.append(_intersect(s, e, a, b))
            s = e
    return output


def _build_domain_clip_polygon(p: Dict[str, Any]) -> List[Tuple[float, float]]:
    """CCW convex clipping polygon matching the exact identified PTA outer boundary."""
    shape = p["shape"]
    if shape == "cylinder":
        re = p["re_ft"]
        return [(re * math.cos(2.0 * math.pi * k / 48), re * math.sin(2.0 * math.pi * k / 48)) for k in range(48)]
    if shape == "wedge_sector":
        vx = -max(p["L1_ft"], 45.0)
        half_t = math.radians(p["theta_deg"] * 0.5)
        rad = max(p["re_ft"] * 1.15, p["L1_ft"] * 2.2)
        pts = [(vx, 0.0)]
        for k in range(17):
            ang = -half_t + (2.0 * half_t * k) / 16.0
            pts.append((vx + rad * math.cos(ang), rad * math.sin(ang)))
        return pts
    xn, xx, yn, yx = p["x_min"], p["x_max"], p["y_min"], p["y_max"]
    return [(xn, yn), (xx, yn), (xx, yx), (xn, yx)]


def _normalize_normals(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    e1 = v1 - v0
    e2 = v2 - v0
    n = np.cross(e1, e2)
    raw_len = np.linalg.norm(n, axis=-1, keepdims=True)
    degen = raw_len < 1e-7
    safe_len = np.where(degen, 1.0, raw_len)
    n = n / safe_len
    if np.any(degen):
        fallback = np.zeros_like(n)
        fallback[..., 2] = 1.0
        n = np.where(degen, fallback, n)
    return np.nan_to_num(n, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class ReservoirMeshBuilder:
    """High-precision Corner-Point (+LGR) and 2.5D PEBI/Voronoi geological mesh generator."""

    @staticmethod
    def build_corner_point_mesh(
        spec: Dict[str, Any],
        quality: str = "high",
        grid_shape: Optional[Tuple[int, int, int]] = None,
        use_lgr: bool = True,
        lgr_strength: float = 3.0,
    ) -> CornerPointMesh:
        p = _normalize_input_params(spec)
        if grid_shape is None:
            nx, ny, nz = WORKSTATION_GRID_PRESETS.get(str(quality).lower(), WORKSTATION_GRID_PRESETS["high"])
        else:
            nx, ny, nz = int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2])

        shape = p["shape"]
        if shape == "wedge_sector":
            # Curvilinear precision wedge-sector coordinates conforming smoothly to angle theta & L1, L2
            vx = -max(p["L1_ft"], 45.0)
            half_t = math.radians(p["theta_deg"] * 0.5)
            r_max = max(p["re_ft"] * 1.15, p["L1_ft"] * 2.2)
            r_min = max(0.015 * r_max, 8.0)
            u_r = np.linspace(0.0, 1.0, nx + 1, dtype=np.float64)
            if use_lgr:
                k_s = float(np.clip(lgr_strength, 0.4, 5.0))
                r_ax = r_min + (r_max - r_min) * (np.sinh(k_s * u_r) / math.sinh(k_s))
            else:
                r_ax = np.linspace(r_min, r_max, nx + 1, dtype=np.float64)
            t_ax = np.linspace(-half_t, half_t, ny + 1, dtype=np.float64)
            rr, tt = np.meshgrid(r_ax, t_ax, indexing="ij")
            x_nodes = (vx + rr * np.cos(tt)).astype(np.float32)
            y_nodes = (rr * np.sin(tt)).astype(np.float32)
            active_2d = np.ones((nx, ny), dtype=bool)
        else:
            # Conforming LGR Cartesian / radial-snapped axes
            focus_x0, focus_x1 = 0.0, 0.0
            focus_y0, focus_y1 = (-p["xf_ft"], p["xf_ft"]) if p["well_model"] in ("icvf", "fcvf", "ufvf") else (0.0, 0.0)
            if p["well_model"] == "horizontal_well":
                focus_x0, focus_x1 = -0.5 * p["Lh_ft"], 0.5 * p["Lh_ft"]

            x_ax = build_lgr_axis(p["x_min"], p["x_max"], nx, focus_x0, focus_x1, lgr_strength=lgr_strength, use_lgr=use_lgr)
            y_ax = build_lgr_axis(p["y_min"], p["y_max"], ny, focus_y0, focus_y1, lgr_strength=lgr_strength, use_lgr=use_lgr)
            x_nodes, y_nodes = np.meshgrid(x_ax, y_ax, indexing="ij")

            xc_tmp = 0.25 * (x_nodes[:-1, :-1] + x_nodes[1:, :-1] + x_nodes[:-1, 1:] + x_nodes[1:, 1:])
            yc_tmp = 0.25 * (y_nodes[:-1, :-1] + y_nodes[1:, :-1] + y_nodes[:-1, 1:] + y_nodes[1:, 1:])

            if shape == "cylinder":
                # Smooth radial disk clipping + outer rim clamping (no collapsed interior rings)
                re = p["re_ft"]
                rn = np.sqrt(x_nodes ** 2 + y_nodes ** 2)
                active_2d = (xc_tmp ** 2 + yc_tmp ** 2) <= (re ** 2)
                over_rim = rn > re
                scale_rim = np.where(over_rim & (rn > 1e-6), re / np.maximum(rn, 1e-6), 1.0)
                x_nodes = (x_nodes * scale_rim).astype(np.float32)
                y_nodes = (y_nodes * scale_rim).astype(np.float32)
            elif shape == "channel_corridor":
                active_2d = np.ones((nx, ny), dtype=bool)
            elif shape == "asymmetric_fault":
                active_2d = np.ones((nx, ny), dtype=bool)
            else:
                active_2d = np.ones((nx, ny), dtype=bool)

        x_centers = 0.25 * (x_nodes[:-1, :-1] + x_nodes[1:, :-1] + x_nodes[:-1, 1:] + x_nodes[1:, 1:])
        y_centers = 0.25 * (y_nodes[:-1, :-1] + y_nodes[1:, :-1] + y_nodes[:-1, 1:] + y_nodes[1:, 1:])
        z_nodes = _compute_horizon_and_layers(x_nodes, y_nodes, nz, p)
        z_centers = 0.125 * (
            z_nodes[:-1, :-1, :-1] + z_nodes[1:, :-1, :-1] + z_nodes[:-1, 1:, :-1] + z_nodes[1:, 1:, :-1]
            + z_nodes[:-1, :-1, 1:] + z_nodes[1:, :-1, 1:] + z_nodes[:-1, 1:, 1:] + z_nodes[1:, 1:, 1:]
        )

        fields = _compute_petrophysical_fields(x_centers, y_centers, z_centers, active_2d, p)
        return CornerPointMesh(
            nx=nx,
            ny=ny,
            nz=nz,
            x_nodes=x_nodes.astype(np.float32),
            y_nodes=y_nodes.astype(np.float32),
            z_nodes=z_nodes.astype(np.float32),
            active_2d=active_2d,
            x_centers=x_centers.astype(np.float32),
            y_centers=y_centers.astype(np.float32),
            z_centers=z_centers.astype(np.float32),
            permeability_md=fields["permeability_md"],
            porosity_frac=fields["porosity_frac"],
            saturation_oil=fields["saturation_oil"],
            params=p,
            use_lgr=use_lgr,
            grid_mode="lgr" if use_lgr else "uniform",
            owc_z_ft=float(fields["owc_z_ft"]),
            goc_z_ft=float(fields["goc_z_ft"]) if fields["goc_z_ft"] is not None else None,
        )

    @staticmethod
    def extract_exposed_quad_faces(
        mesh: CornerPointMesh,
        scalar_vol: np.ndarray,
        i_range: Optional[Tuple[int, int]] = None,
        j_range: Optional[Tuple[int, int]] = None,
        k_range: Optional[Tuple[int, int]] = None,
        cutaway_mode: str = "chair",
        clip_plane_xy: Optional[Tuple[float, float, float]] = None,
    ) -> np.ndarray:
        """
        Extract ONLY visible boundary/cutaway hexahedral faces in vectorized NumPy.
        Returns interleaved float32 GPU vertex array (N_verts, 10):
          [x, y, z, nx, ny, nz, u_quad, v_quad, scalar_val, face_id]
        2 triangles (6 vertices) per quad; (u_quad, v_quad) in [0,1]^2 drives fwidth() quad gridlines.
        """
        nx, ny, nz = mesh.nx, mesh.ny, mesh.nz
        i0, i1 = (0, nx) if i_range is None else (max(0, int(i_range[0])), min(nx, int(i_range[1])))
        j0, j1 = (0, ny) if j_range is None else (max(0, int(j_range[0])), min(ny, int(j_range[1])))
        k0, k1 = (0, nz) if k_range is None else (max(0, int(k_range[0])), min(nz, int(k_range[1])))
        if i1 <= i0:
            i1 = min(nx, i0 + 1)
        if j1 <= j0:
            j1 = min(ny, j0 + 1)
        if k1 <= k0:
            k1 = min(nz, k0 + 1)

        vis = np.broadcast_to(mesh.active_2d[:, :, None], (nx, ny, nz)).copy()
        cm = str(cutaway_mode or "chair").lower()
        if cm == "box":
            vis[:i0, :, :] = False
            vis[i1:, :, :] = False
            vis[:, :j0, :] = False
            vis[:, j1:, :] = False
            vis[:, :, :k0] = False
            vis[:, :, k1:] = False
        elif cm == "fence":
            f_mask = np.zeros((nx, ny, nz), dtype=bool)
            f_mask[min(nx - 1, max(0, i1 - 1)), :, :] = True
            f_mask[:, min(ny - 1, max(0, j1 - 1)), :] = True
            f_mask[:, :, nz - 1] = True
            vis &= f_mask
        else:
            # Classic Petrel Chair Cutaway removes the front-upper quadrant exposing well & strata
            vis[i1:, j1:, : max(k0 + 1, 1)] = False
            if i0 > 0:
                vis[:i0, :, :] = False
            if j0 > 0:
                vis[:, :j0, :] = False

        if clip_plane_xy is not None:
            pnx, pny, poff = float(clip_plane_xy[0]), float(clip_plane_xy[1]), float(clip_plane_xy[2])
            side = pnx * mesh.x_centers + pny * mesh.y_centers - poff
            vis &= (side <= 0.0)[:, :, None]

        if not np.any(vis):
            return np.empty((0, 10), dtype=np.float32)

        padded = np.zeros((nx + 2, ny + 2, nz + 2), dtype=bool)
        padded[1:-1, 1:-1, 1:-1] = vis

        xn, yn, zn = mesh.x_nodes, mesh.y_nodes, mesh.z_nodes
        sv = np.asarray(scalar_vol, dtype=np.float32)

        # (exposed_mask, face_id, corner index offsets [(di,dj,dk) x 4] in CCW order)
        face_specs = (
            (vis & ~padded[1:-1, 1:-1, :-2], 0.0, ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))),  # Top -K
            (vis & ~padded[1:-1, 1:-1, 2:], 1.0, ((0, 0, 1), (0, 1, 1), (1, 1, 1), (1, 0, 1))),   # Base +K
            (vis & ~padded[:-2, 1:-1, 1:-1], 2.0, ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1))),  # -I
            (vis & ~padded[2:, 1:-1, 1:-1], 3.0, ((1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0))),   # +I
            (vis & ~padded[1:-1, :-2, 1:-1], 4.0, ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0))),  # -J
            (vis & ~padded[1:-1, 2:, 1:-1], 5.0, ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1))),   # +J
        )

        # Two triangles per quad: (0,1,2) and (0,2,3)
        tri_idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.int32)
        uv_quad = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)

        chunks: List[np.ndarray] = []
        for mask, fid, offs in face_specs:
            ii, jj, kk = np.nonzero(mask)
            m = ii.size
            if m == 0:
                continue
            q = np.empty((m, 4, 3), dtype=np.float32)
            for c_i, (di, dj, dk) in enumerate(offs):
                q[:, c_i, 0] = xn[ii + di, jj + dj]
                q[:, c_i, 1] = yn[ii + di, jj + dj]
                q[:, c_i, 2] = zn[ii + di, jj + dj, kk + dk]

            norms = _normalize_normals(q[:, 0, :], q[:, 1, :], q[:, 2, :])  # (m, 3)
            vals = np.nan_to_num(sv[ii, jj, kk], nan=0.0, posinf=1e6, neginf=-1e6)

            buf = np.empty((m, 6, 10), dtype=np.float32)
            buf[:, :, 0:3] = q[:, tri_idx, :]
            buf[:, :, 3:6] = norms[:, None, :]
            buf[:, :, 6:8] = uv_quad[tri_idx][None, :, :]
            buf[:, :, 8] = vals[:, None]
            buf[:, :, 9] = fid
            chunks.append(buf.reshape(m * 6, 10))

        if not chunks:
            return np.empty((0, 10), dtype=np.float32)
        out = np.concatenate(chunks, axis=0)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    @staticmethod
    def build_pebi_voronoi_mesh(
        spec: Dict[str, Any],
        n_rings: int = 10,
        n_layers: int = 10,
        property_fn=None,
    ) -> Dict[str, Any]:
        """
        Build a 2.5D extruded PEBI (Voronoi) unstructured reservoir grid conforming organically
        around the wellbore, hydraulic fracture wings, and geological outer boundary.
        Returns dict with GPU vertex buffer `(N_verts, 10)` where `u_quad` = edge proximity
        (0.0 on polygon edge, 1.0 at center) so fwidth() draws clean polygon borders with ZERO
        interior triangle diagonals, plus `polygons_xy` for Wavefront OBJ export.
        """
        p = _normalize_input_params(spec)
        clip_poly = _build_domain_clip_polygon(p)
        re = p["re_ft"]
        span = p["horiz_span"]

        # Logarithmic radial seed rings around wellbore
        seeds: List[Tuple[float, float]] = [(0.0, 0.0)]
        r_rings = np.geomspace(max(0.04 * re, 18.0), max(0.95 * span * 0.55, re * 0.92), n_rings)
        for ri_idx, rad in enumerate(r_rings):
            n_az = 8 + ri_idx * 4
            phase = 0.5 * (2.0 * math.pi / n_az) if (ri_idx % 2 == 1) else 0.0
            for k in range(n_az):
                ang = phase + (2.0 * math.pi * k) / n_az
                sx = rad * math.cos(ang)
                sy = rad * math.sin(ang)
                if p["x_min"] <= sx <= p["x_max"] and p["y_min"] <= sy <= p["y_max"]:
                    seeds.append((sx, sy))

        # Extra seeds aligned along hydraulic fracture wings for organic PEBI refinement
        if p["well_model"] in ("icvf", "fcvf", "ufvf"):
            xf = p["xf_ft"]
            off = max(0.04 * span, 14.0)
            for y_f in np.linspace(-xf, xf, 9):
                seeds.append((-off, float(y_f)))
                seeds.append((off, float(y_f)))

        # Outer bounding mirror seeds ensure finite Voronoi regions for all interior cells
        pad = span * 1.45
        for ang_d in np.linspace(0.0, 360.0, 25)[:-1]:
            ang = math.radians(float(ang_d))
            seeds.append((pad * math.cos(ang), pad * math.sin(ang)))

        pts = np.asarray(seeds, dtype=np.float64)
        vor = Voronoi(pts)

        # Extrude each clipped convex Voronoi polygon across n_layers
        n_lay = max(int(n_layers), 2)
        polys_out: List[List[Tuple[float, float]]] = []
        centers_out: List[Tuple[float, float]] = []
        for idx_pt in range(len(seeds) - 24):
            reg_idx = vor.point_region[idx_pt]
            reg = vor.regions[reg_idx]
            if not reg or -1 in reg:
                continue
            raw_poly = [(float(vor.vertices[v][0]), float(vor.vertices[v][1])) for v in reg]
            # Order CCW around polygon centroid
            cx_p = sum(q[0] for q in raw_poly) / len(raw_poly)
            cy_p = sum(q[1] for q in raw_poly) / len(raw_poly)
            raw_poly.sort(key=lambda q: math.atan2(q[1] - cy_p, q[0] - cx_p))
            clipped = _sutherland_hodgman_clip(raw_poly, clip_poly)
            if len(clipped) < 3:
                continue
            # Filter tiny sliver polygons
            area = 0.5 * abs(
                sum(clipped[i][0] * clipped[(i + 1) % len(clipped)][1] - clipped[(i + 1) % len(clipped)][0] * clipped[i][1] for i in range(len(clipped)))
            )
            if area < 4.0:
                continue
            polys_out.append(clipped)
            centers_out.append((sum(q[0] for q in clipped) / len(clipped), sum(q[1] for q in clipped) / len(clipped)))

        # Compute stratigraphic top/base heights at polygon vertices
        all_xy = np.asarray([q for poly in polys_out for q in poly], dtype=np.float32) if polys_out else np.zeros((1, 2), dtype=np.float32)
        z_all_dummy = _compute_horizon_and_layers(all_xy[:, 0:1], all_xy[:, 1:2], n_lay, p)[:, 0, :]  # (V, n_lay+1)

        verts: List[List[float]] = []
        v_cursor = 0
        k_md = p["k_md"]
        for c_i, poly in enumerate(polys_out):
            m = len(poly)
            z_poly = z_all_dummy[v_cursor : v_cursor + m, :]  # (m, n_lay+1)
            v_cursor += m
            cx_p, cy_p = centers_out[c_i]
            zc_top = float(np.mean(z_poly[:, 0]))
            zc_bot = float(np.mean(z_poly[:, -1]))
            # Scalar value: caller-provided or smooth radial permeability/pressure proxy
            if property_fn is not None:
                val_top = float(property_fn(cx_p, cy_p, zc_top))
            else:
                r_dist = math.hypot(cx_p, cy_p)
                val_top = p["Pi"] - 420.0 * math.exp(-r_dist / max(0.32 * p["re_ft"], 50.0))

            # Top cap fan around centroid: u=0 on perimeter, u=1 at centroid -> zero diagonal edges!
            for e_i in range(m):
                a = poly[e_i]
                b = poly[(e_i + 1) % m]
                v0 = np.array([a[0], a[1], float(z_poly[e_i, 0])], dtype=np.float32)
                v1 = np.array([b[0], b[1], float(z_poly[(e_i + 1) % m, 0])], dtype=np.float32)
                vc = np.array([cx_p, cy_p, zc_top], dtype=np.float32)
                n_top = _normalize_normals(v0, v1, vc)
                verts.append([v0[0], v0[1], v0[2], n_top[0], n_top[1], n_top[2], 0.0, 0.5, val_top, 0.0])
                verts.append([v1[0], v1[1], v1[2], n_top[0], n_top[1], n_top[2], 0.0, 0.5, val_top, 0.0])
                verts.append([vc[0], vc[1], vc[2], n_top[0], n_top[1], n_top[2], 1.0, 0.5, val_top, 0.0])

            # Bottom cap fan
            for e_i in range(m):
                a = poly[e_i]
                b = poly[(e_i + 1) % m]
                v0 = np.array([b[0], b[1], float(z_poly[(e_i + 1) % m, -1])], dtype=np.float32)
                v1 = np.array([a[0], a[1], float(z_poly[e_i, -1])], dtype=np.float32)
                vc = np.array([cx_p, cy_p, zc_bot], dtype=np.float32)
                n_bot = _normalize_normals(v0, v1, vc)
                verts.append([v0[0], v0[1], v0[2], n_bot[0], n_bot[1], n_bot[2], 0.0, 0.5, val_top, 1.0])
                verts.append([v1[0], v1[1], v1[2], n_bot[0], n_bot[1], n_bot[2], 0.0, 0.5, val_top, 1.0])
                verts.append([vc[0], vc[1], vc[2], n_bot[0], n_bot[1], n_bot[2], 1.0, 0.5, val_top, 1.0])

            # Extruded vertical stratigraphic walls for perimeter cells
            r_cell = math.hypot(cx_p, cy_p)
            if r_cell >= 0.72 * p["re_ft"] or abs(cx_p - p["x_max"]) < 0.14 * span or abs(cx_p - p["x_min"]) < 0.14 * span:
                for e_i in range(m):
                    nxt = (e_i + 1) % m
                    a, b = poly[e_i], poly[nxt]
                    for k_l in range(n_lay):
                        p0 = np.array([a[0], a[1], float(z_poly[e_i, k_l])], dtype=np.float32)
                        p1 = np.array([b[0], b[1], float(z_poly[nxt, k_l])], dtype=np.float32)
                        p2 = np.array([b[0], b[1], float(z_poly[nxt, k_l + 1])], dtype=np.float32)
                        p3 = np.array([a[0], a[1], float(z_poly[e_i, k_l + 1])], dtype=np.float32)
                        nw = _normalize_normals(p0, p3, p2)
                        lay_val = val_top * (0.94 + 0.08 * math.sin(math.pi * (k_l + 0.5) / n_lay))
                        for vp, uv in ((p0, (0.0, 0.0)), (p3, (0.0, 1.0)), (p2, (1.0, 1.0)), (p0, (0.0, 0.0)), (p2, (1.0, 1.0)), (p1, (1.0, 0.0))):
                            verts.append([vp[0], vp[1], vp[2], nw[0], nw[1], nw[2], uv[0], uv[1], lay_val, 2.0])

        buf = np.asarray(verts, dtype=np.float32) if verts else np.empty((0, 10), dtype=np.float32)
        buf = np.nan_to_num(buf, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return {
            "grid_mode": "pebi",
            "cell_count": len(polys_out) * n_lay,
            "polygon_count_2d": len(polys_out),
            "n_layers": n_lay,
            "vertex_buffer": buf,
            "polygons_xy": polys_out,
            "centers_xy": centers_out,
            "params": p,
        }


def _rainbow_rgb(vals: np.ndarray) -> np.ndarray:
    lo = float(np.min(vals)) if vals.size else 0.0
    hi = float(np.max(vals)) if vals.size else 1.0
    t = np.clip((vals - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    stops = np.array([0.0, 0.2, 0.45, 0.68, 0.85, 1.0], dtype=np.float32)
    r = np.interp(t, stops, [0.07, 0.05, 0.14, 0.94, 0.98, 0.84])
    g = np.interp(t, stops, [0.22, 0.68, 0.80, 0.86, 0.48, 0.13])
    b = np.interp(t, stops, [0.78, 0.94, 0.36, 0.12, 0.08, 0.18])
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def export_mesh_to_glb(
    vertex_buffer: np.ndarray,
    output_path: str,
    z_exaggeration: float = 1.0,
) -> str:
    """
    Export interleaved GPU vertex buffer (N, 10) to a valid binary glTF 2.0 (.glb) file.
    Includes POSITION (Y-up), NORMAL, TEXCOORD_0, and COLOR_0 vertex attributes.
    """
    vb = np.asarray(vertex_buffer, dtype=np.float32)
    if vb.ndim != 2 or vb.shape[0] == 0 or vb.shape[1] < 9:
        raise ValueError("vertex_buffer must be non-empty with shape (N, >=9)")

    # Convert Z-up engineering coords (x, y, z) -> Y-up glTF coords (x, z*z_ex, y)
    pos = np.column_stack([vb[:, 0], vb[:, 2] * float(z_exaggeration), vb[:, 1]]).astype(np.float32)
    nrm = np.column_stack([vb[:, 3], vb[:, 5], vb[:, 4]]).astype(np.float32)
    n_len = np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
    nrm = (nrm / n_len).astype(np.float32)
    uv = vb[:, 6:8].astype(np.float32)
    col = _rainbow_rgb(vb[:, 8]).astype(np.float32)

    bin_buf = bytearray()

    def _pack(arr: np.ndarray) -> Tuple[int, int]:
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        off = len(bin_buf)
        raw = arr.tobytes()
        bin_buf.extend(raw)
        return off, len(raw)

    off_p, len_p = _pack(pos)
    off_n, len_n = _pack(nrm)
    off_u, len_u = _pack(uv)
    off_c, len_c = _pack(col)
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)

    count = int(pos.shape[0])
    gltf = {
        "asset": {"version": "2.0", "generator": "PTA FlowRegime Studio Petrel-AutoCAD 3D Engine"},
        "scene": 0,
        "scenes": [{"name": "ReservoirWorkstation", "nodes": [0]}],
        "nodes": [{"name": "ReservoirMesh", "mesh": 0}],
        "materials": [
            {
                "name": "PetrelScalarMaterial",
                "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.08, "roughnessFactor": 0.55},
                "doubleSided": True,
            }
        ],
        "meshes": [
            {
                "name": "ReservoirMesh",
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "COLOR_0": 3},
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": off_p, "byteLength": len_p, "target": 34962},
            {"buffer": 0, "byteOffset": off_n, "byteLength": len_n, "target": 34962},
            {"buffer": 0, "byteOffset": off_u, "byteLength": len_u, "target": 34962},
            {"buffer": 0, "byteOffset": off_c, "byteLength": len_c, "target": 34962},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": count,
                "type": "VEC3",
                "min": [round(float(v), 4) for v in pos.min(axis=0)],
                "max": [round(float(v), 4) for v in pos.max(axis=0)],
            },
            {"bufferView": 1, "componentType": 5126, "count": count, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": count, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5126, "count": count, "type": "VEC3"},
        ],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "wb") as f:
        # GLB header: magic "glTF", version 2, total length
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        # JSON chunk
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        # BIN chunk
        f.write(struct.pack("<II", len(bin_buf), 0x004E4942))
        f.write(bin_buf)
    return output_path


def export_mesh_to_obj(
    vertex_buffer: np.ndarray,
    output_path: str,
    z_exaggeration: float = 1.0,
    as_quads: bool = True,
) -> str:
    """
    Export mesh to Wavefront .OBJ with clean quad faces (`f v1 v2 v3 v4`) when `as_quads=True`
    for structured Corner-Point grids, or clean triangle faces otherwise.
    """
    vb = np.asarray(vertex_buffer, dtype=np.float32)
    if vb.ndim != 2 or vb.shape[0] == 0:
        raise ValueError("vertex_buffer must be non-empty")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    ze = float(z_exaggeration)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# PTA FlowRegime Studio — Petrel x AutoCAD 3D Reservoir Export\n")
        f.write("# Copyright (c) 2026 BabyLeeSiniuchi. All Rights Reserved.\n")
        f.write("o ReservoirMesh\n")
        if as_quads and (vb.shape[0] % 6 == 0):
            # Reconstruct original 4 quad corners from (0,1,2,0,2,3)
            n_q = vb.shape[0] // 6
            q_pts = vb.reshape(n_q, 6, vb.shape[1])[:, [0, 1, 2, 5], :]
            flat_v = q_pts.reshape(n_q * 4, vb.shape[1])
            lines_v = [f"v {p[0]:.3f} {p[1]:.3f} {p[2] * ze:.3f}" for p in flat_v]
            lines_n = [f"vn {p[3]:.4f} {p[4]:.4f} {p[5]:.4f}" for p in q_pts[:, 0, :]]
            lines_f = [f"f {4*i+1}//{i+1} {4*i+2}//{i+1} {4*i+3}//{i+1} {4*i+4}//{i+1}" for i in range(n_q)]
        else:
            lines_v = [f"v {p[0]:.3f} {p[1]:.3f} {p[2] * ze:.3f}" for p in vb]
            lines_n = [f"vn {p[3]:.4f} {p[4]:.4f} {p[5]:.4f}" for p in vb]
            n_t = vb.shape[0] // 3
            lines_f = [f"f {3*i+1}//{3*i+1} {3*i+2}//{3*i+2} {3*i+3}//{3*i+3}" for i in range(n_t)]
        f.write("\n".join(lines_v) + "\n")
        f.write("\n".join(lines_n) + "\n")
        f.write("\n".join(lines_f) + "\n")
    return output_path
