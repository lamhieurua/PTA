"""
GPU-Friendly 3D Transient Pressure Solver, Marching-Tetrahedra Iso-Surfaces & 3D Streamlines (Phase 3C).
Pure Python / NumPy / SciPy — ZERO PyQt6 imports (Layer 1).

Fast execution even on 120x120x24 and 200x200x40 grids by evaluating image-well exponential
integral superposition on the 2D horizontal grid centers and broadcasting 3D vertical/permeability
coupling in float32.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import exp1

from core.modeling3d.mesh_builder import CornerPointMesh
from src.utils.pta_constants import FIELD_DARCY_RADIAL, FIELD_DIFFUSIVITY_CONST

# 6 Kuhn tetrahedra splitting a unit hexahedron (corner indices 0..7)
_TET_CORNERS = np.array(
    [
        [0, 5, 1, 6],
        [0, 1, 2, 6],
        [0, 2, 3, 6],
        [0, 3, 7, 6],
        [0, 7, 4, 6],
        [0, 4, 5, 6],
    ],
    dtype=np.int32,
)
_HEX_OFFS = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ],
    dtype=np.int32,
)


def _image_sources(p: Dict[str, Any]) -> List[Tuple[float, float, float]]:
    bm = p["boundary_model"]
    wm = p["well_model"]
    l1, l2, l3 = p["L1_ft"], p["L2_ft"], p["L3_ft"]
    xe, ye = p["Xe_ft"], p["Ye_ft"]
    theta_deg = p["theta_deg"]

    sources: List[Tuple[float, float, float]] = [(0.0, 0.0, 1.0)]
    if bm == "single_sealing_fault":
        sources.append((2.0 * l1, 0.0, 1.0))
    elif bm == "linear_constant_pressure":
        sources.append((2.0 * l1, 0.0, -1.0))
    elif bm == "intersecting_faults":
        n_fold = max(2, min(12, int(round(360.0 / max(theta_deg, 15.0)))))
        r_off = max(l1, 12.0)
        base_ang = math.radians(max(min(theta_deg, 179.0), 15.0) * 0.5)
        sources = []
        for k_i in range(n_fold):
            ang = base_ang + (2.0 * math.pi * k_i) / n_fold
            sources.append((r_off * (math.cos(ang) - math.cos(base_ang)), r_off * (math.sin(ang) - math.sin(base_ang)), 1.0))
    elif bm == "parallel_faults_channel":
        w = max(l1 + l2, 40.0)
        for m in range(1, 5):
            sources.extend(
                [
                    (2.0 * m * w, 0.0, 1.0),
                    (-2.0 * m * w, 0.0, 1.0),
                    (2.0 * l1 + 2.0 * (m - 1) * w, 0.0, 1.0),
                    (-2.0 * l2 - 2.0 * (m - 1) * w, 0.0, 1.0),
                ]
            )
    elif bm == "u_shaped_3_faults":
        w = max(l1 + l2, 40.0)
        base_imgs = [(0.0, 0.0, 1.0)]
        for m in range(1, 4):
            base_imgs.extend(
                [
                    (2.0 * m * w, 0.0, 1.0),
                    (-2.0 * m * w, 0.0, 1.0),
                    (2.0 * l1 + 2.0 * (m - 1) * w, 0.0, 1.0),
                    (-2.0 * l2 - 2.0 * (m - 1) * w, 0.0, 1.0),
                ]
            )
        sources = list(base_imgs) + [(sx, 2.0 * l3 - sy, sgn) for sx, sy, sgn in base_imgs]
    elif bm == "closed_rectangular":
        for ix in (-1, 0, 1):
            for iy in (-1, 0, 1):
                if ix != 0 or iy != 0:
                    sources.append((ix * xe, iy * ye, 1.0))

    if wm in ("icvf", "fcvf", "ufvf"):
        xf = max(p["xf_ft"], 15.0)
        pts = [(-0.75 * xf, 0.0, 1.0 / 3.0), (0.0, 0.0, 1.0 / 3.0), (0.75 * xf, 0.0, 1.0 / 3.0)]
        sources = [(sx + fx, sy + fy, sgn * wf) for sx, sy, sgn in sources[:9] for fy, fx, wf in pts]
    elif wm == "horizontal_well":
        lh = max(p["Lh_ft"], 60.0)
        pts = [(-0.35 * lh, 0.0, 1.0 / 3.0), (0.0, 0.0, 1.0 / 3.0), (0.35 * lh, 0.0, 1.0 / 3.0)]
        sources = [(sx + hx, sy + hy, sgn * wh) for sx, sy, sgn in sources[:9] for hx, hy, wh in pts]

    return sources


def compute_histogram(arr: np.ndarray, mask: Optional[np.ndarray] = None, bins: int = 32) -> Dict[str, Any]:
    vals = arr[mask] if (mask is not None and np.any(mask)) else arr.ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {"counts": [0] * bins, "min": 0.0, "max": 1.0}
    lo, hi = float(np.min(vals)), float(np.max(vals))
    if hi <= lo:
        hi = lo + 1.0
    counts, _ = np.histogram(vals, bins=bins, range=(lo, hi))
    max_c = max(int(np.max(counts)), 1)
    return {"counts": [round(float(c) / max_c, 4) for c in counts], "min": round(lo, 3), "max": round(hi, 3)}


def evaluate_3d_transient_field(
    mesh: CornerPointMesh,
    t_hr: float,
) -> Dict[str, Any]:
    """
    Ultra-fast vectorized 3D image-well transient pressure, drawdown, and Darcy flux solver.
    Evaluates exp1() on 2D horizontal grid centers (~1 ms at 120x120) and couples vertically
    with permeability heterogeneity and partial-penetration decay.
    """
    p = mesh.params
    t_val = float(np.clip(t_hr, 1e-3, 1e4))
    k_md = max(p["k_md"], 0.05)
    h_ft = max(p["h_ft"], 5.0)
    phi = max(p["phi"], 0.01)
    mu = max(p["mu_cp"], 0.05)
    ct = max(p["ct"], 1e-8)
    rw2 = max(p["rw_ft"], 0.15) ** 2
    Pi = float(p["Pi"])

    eta = (FIELD_DIFFUSIVITY_CONST * k_md) / (phi * mu * ct)
    denom = max(4.0 * eta * t_val, 1e-4)
    p_factor = (FIELD_DARCY_RADIAL * p["q_bpd"] * p["B"] * mu) / (k_md * h_ft)

    xx = mesh.x_centers.astype(np.float64)
    yy = mesh.y_centers.astype(np.float64)
    dp_2d = np.zeros_like(xx, dtype=np.float64)
    for sx, sy, sgn in _image_sources(p):
        r2 = np.maximum((xx - sx) ** 2 + (yy - sy) ** 2, max(rw2 * 36.0, 25.0))
        u = np.clip(r2 / denom, 1e-10, 60.0)
        dp_2d += sgn * exp1(u)

    rr = np.sqrt(xx ** 2 + yy ** 2)
    re = max(p["re_ft"], 50.0)
    if p["boundary_model"] == "circular_constant_pressure":
        dp_2d *= np.clip(1.0 - (rr / re) ** 2, 0.0, 1.0)
    elif p["boundary_model"] == "closed_circular":
        dp_2d += np.where(rr <= re * 1.05, 1.65 * (eta * t_val) / max(re ** 2, 1e4), 0.0)

    dp_2d_psi = np.clip(p_factor * dp_2d, 0.0, max(0.85 * Pi, 500.0)).astype(np.float32)

    # Vertical coupling (partial penetration + subtle layer permeability drawdown weighting)
    k_rel = np.clip(mesh.permeability_md / k_md, 0.45, 2.2)
    vert_fac = (0.86 + 0.14 * np.sqrt(k_rel)).astype(np.float32)
    if p["well_model"] == "partial_penetration":
        z_norm = np.abs(mesh.z_centers) / max(0.5 * h_ft, 1.0)
        vert_fac *= np.exp(-1.05 * np.maximum(z_norm - p["b_ratio"], 0.0) ** 2).astype(np.float32)

    drawdown = np.clip(dp_2d_psi[:, :, None] * vert_fac, 0.0, max(0.85 * Pi, 500.0)).astype(np.float32)
    pressure = (Pi - drawdown).astype(np.float32)

    # 3D Darcy velocity field v = -(k/mu) * grad(P) = +(k/mu) * grad(drawdown) (pointing toward low P!)
    dx_med = max(float(np.median(np.abs(np.diff(mesh.x_centers, axis=0)))), 1.0)
    dy_med = max(float(np.median(np.abs(np.diff(mesh.y_centers, axis=1)))), 1.0)
    dz_med = max(float(np.median(np.abs(np.diff(mesh.z_centers, axis=2)))), 0.5)

    gx, gy, gz = np.gradient(drawdown, dx_med, dy_med, dz_med)
    mob = (mesh.permeability_md / mu).astype(np.float32)
    vx = (mob * gx).astype(np.float32)
    vy = (mob * gy).astype(np.float32)
    vz = (mob * gz).astype(np.float32)
    flux_mag = np.sqrt(vx ** 2 + vy ** 2 + vz ** 2).astype(np.float32)

    act3 = np.broadcast_to(mesh.active_2d[:, :, None], pressure.shape)
    return {
        "t_hr": t_val,
        "pressure_psia": pressure,
        "drawdown_psi": drawdown,
        "flux_mag": flux_mag,
        "vx": vx,
        "vy": vy,
        "vz": vz,
        "dp_max": float(np.max(drawdown[act3])) if np.any(act3) else float(np.max(drawdown)),
        "histograms": {
            "pressure": compute_histogram(pressure, act3),
            "drawdown": compute_histogram(drawdown, act3),
            "flux": compute_histogram(flux_mag, act3),
            "permeability": compute_histogram(mesh.permeability_md, act3),
            "porosity": compute_histogram(mesh.porosity_frac, act3),
            "saturation": compute_histogram(mesh.saturation_oil, act3),
        },
    }


def extract_3d_pressure_isosurfaces(
    mesh: CornerPointMesh,
    drawdown_vol: np.ndarray,
    levels_frac: Sequence[float] = (0.10, 0.30, 0.60, 0.85),
    max_dim: Tuple[int, int, int] = (32, 32, 12),
) -> np.ndarray:
    """
    Pure vectorized NumPy Marching-Tetrahedra 3D iso-surface extractor.
    Returns interleaved float32 vertex buffer (N_verts, 10): [x, y, z, nx, ny, nz, r, g, b, a]
    ready for Fresnel IsoShellShader rendering.
    """
    nx, ny, nz = mesh.shape
    si = max(1, int(math.ceil(nx / max_dim[0])))
    sj = max(1, int(math.ceil(ny / max_dim[1])))
    sk = max(1, int(math.ceil(nz / max_dim[2])))

    x_s = mesh.x_centers[::si, ::sj]
    y_s = mesh.y_centers[::si, ::sj]
    z_s = mesh.z_centers[::si, ::sj, ::sk]
    d_s = drawdown_vol[::si, ::sj, ::sk].astype(np.float32)
    act_s = mesh.active_2d[::si, ::sj]
    d_s = np.where(act_s[:, :, None], d_s, 0.0)

    sx, sy, sz = d_s.shape
    if sx < 2 or sy < 2 or sz < 2:
        return np.empty((0, 10), dtype=np.float32)

    dp_max = float(np.max(d_s))
    if dp_max < 1e-3:
        return np.empty((0, 10), dtype=np.float32)

    # Pre-gather hexahedron corner coordinates & scalar values
    coords = np.stack([np.broadcast_to(x_s[:, :, None], (sx, sy, sz)), np.broadcast_to(y_s[:, :, None], (sx, sy, sz)), z_s], axis=-1).astype(np.float32)
    c_hex = np.empty((sx - 1, sy - 1, sz - 1, 8, 3), dtype=np.float32)
    v_hex = np.empty((sx - 1, sy - 1, sz - 1, 8), dtype=np.float32)
    for c_i in range(8):
        ox, oy, oz = _HEX_OFFS[c_i]
        c_hex[:, :, :, c_i, :] = coords[ox : ox + sx - 1, oy : oy + sy - 1, oz : oz + sz - 1, :]
        v_hex[:, :, :, c_i] = d_s[ox : ox + sx - 1, oy : oy + sy - 1, oz : oz + sz - 1]

    c_tets = c_hex[:, :, :, _TET_CORNERS, :].reshape(-1, 4, 3)  # (T, 4, 3)
    v_tets = v_hex[:, :, :, _TET_CORNERS].reshape(-1, 4)        # (T, 4)

    shell_palette = {
        0: (0.10, 0.78, 0.98, 0.16),  # 10% outer wave (cyan)
        1: (0.18, 0.88, 0.48, 0.24),  # 30% mid-outer (emerald)
        2: (0.98, 0.76, 0.12, 0.34),  # 60% mid-inner (amber)
        3: (0.96, 0.22, 0.28, 0.46),  # 85% near-well core (crimson)
    }

    def _interp(p_a, p_b, va, vb, iso):
        t = np.clip((iso - va) / np.where(np.abs(vb - va) > 1e-6, vb - va, 1e-6), 0.0, 1.0)
        return p_a + t[:, None] * (p_b - p_a)

    chunks: List[np.ndarray] = []
    for li, frac in enumerate(levels_frac):
        iso = float(frac) * dp_max
        rgba = shell_palette.get(li % 4, (0.2, 0.8, 0.95, 0.25))
        # Quick reject tetrahedra strictly above or below iso
        t_min = v_tets.min(axis=1)
        t_max = v_tets.max(axis=1)
        cand = (t_min < iso) & (t_max > iso)
        if not np.any(cand):
            continue
        pc = c_tets[cand]
        vc = v_tets[cand]
        inside = vc >= iso
        n_in = inside.sum(axis=1)

        # Case 1: 1 vertex inside (1 triangle), Case 3: 3 vertices inside (1 triangle)
        for target_n, pick_in in ((1, True), (3, False)):
            m = n_in == target_n
            if not np.any(m):
                continue
            pm = pc[m]
            vm = vc[m]
            im = inside[m] if pick_in else ~inside[m]
            idx_a = np.argmax(im, axis=1)
            k_cnt = pm.shape[0]
            rows = np.arange(k_cnt)
            other_mask = ~im
            # Gather 3 remaining indices deterministically
            others = np.array([np.flatnonzero(row) for row in other_mask], dtype=np.int32)
            pa = pm[rows, idx_a]
            va = vm[rows, idx_a]
            p0 = _interp(pa, pm[rows, others[:, 0]], va, vm[rows, others[:, 0]], iso)
            p1 = _interp(pa, pm[rows, others[:, 1]], va, vm[rows, others[:, 1]], iso)
            p2 = _interp(pa, pm[rows, others[:, 2]], va, vm[rows, others[:, 2]], iso)
            nn = np.cross(p1 - p0, p2 - p0)
            nl = np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-6)
            nn = nn / nl
            out = np.empty((k_cnt, 3, 10), dtype=np.float32)
            out[:, 0, 0:3] = p0
            out[:, 1, 0:3] = p1
            out[:, 2, 0:3] = p2
            out[:, :, 3:6] = nn[:, None, :]
            out[:, :, 6:10] = rgba
            chunks.append(out.reshape(k_cnt * 3, 10))

        # Case 2: 2 vertices inside (1 quad = 2 triangles)
        m2 = n_in == 2
        if np.any(m2):
            pm = pc[m2]
            vm = vc[m2]
            im = inside[m2]
            k_cnt = pm.shape[0]
            rows = np.arange(k_cnt)
            ins = np.array([np.flatnonzero(row) for row in im], dtype=np.int32)
            outs = np.array([np.flatnonzero(~row) for row in im], dtype=np.int32)
            q0 = _interp(pm[rows, ins[:, 0]], pm[rows, outs[:, 0]], vm[rows, ins[:, 0]], vm[rows, outs[:, 0]], iso)
            q1 = _interp(pm[rows, ins[:, 0]], pm[rows, outs[:, 1]], vm[rows, ins[:, 0]], vm[rows, outs[:, 1]], iso)
            q2 = _interp(pm[rows, ins[:, 1]], pm[rows, outs[:, 1]], vm[rows, ins[:, 1]], vm[rows, outs[:, 1]], iso)
            q3 = _interp(pm[rows, ins[:, 1]], pm[rows, outs[:, 0]], vm[rows, ins[:, 1]], vm[rows, outs[:, 0]], iso)
            nn = np.cross(q1 - q0, q2 - q0)
            nl = np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-6)
            nn = nn / nl
            tri_pts = np.stack([q0, q1, q2, q0, q2, q3], axis=1)
            out = np.empty((k_cnt, 6, 10), dtype=np.float32)
            out[:, :, 0:3] = tri_pts
            out[:, :, 3:6] = nn[:, None, :]
            out[:, :, 6:10] = rgba
            chunks.append(out.reshape(k_cnt * 6, 10))

    if not chunks:
        return np.empty((0, 10), dtype=np.float32)
    res = np.concatenate(chunks, axis=0)
    return np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def trace_3d_fluid_streamlines(
    mesh: CornerPointMesh,
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    n_lines: int = 48,
    n_steps: int = 40,
) -> Dict[str, Any]:
    """
    Trace smooth 3D Darcy fluid streamlines along v = -(k/mu) grad(P) from outer drainage /
    aquifer boundary rings into the wellbore/fractures using RK2 midpoint integration.
    Returns:
      - `segment_buffer`: float32 (M*2, 5) [x, y, z, flow_phase, speed_norm] for GL_LINES StreamlineShader
      - `polylines`: list of (L_i, 3) float32 arrays for headless QPainter fallback
    """
    p = mesh.params
    nx, ny, nz = mesh.shape
    x_min, x_max = float(p["x_min"]), float(p["x_max"])
    y_min, y_max = float(p["y_min"]), float(p["y_max"])
    h_ft = max(float(p["h_ft"]), 10.0)
    span = max(x_max - x_min, y_max - y_min, 200.0)
    step_len = span * 0.028

    speed_vol = np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
    vmax = max(float(np.percentile(speed_vol, 95)), 1e-4)

    def _lookup_ij(px: float, py: float) -> Tuple[int, int]:
        if p["shape"] == "wedge_sector":
            # Curvilinear wedge: find nearest cell along center coordinates using coarse stride + refine
            step_c = max(1, nx // 24)
            xc_c = mesh.x_centers[::step_c, ::step_c]
            yc_c = mesh.y_centers[::step_c, ::step_c]
            d2 = (xc_c - px) ** 2 + (yc_c - py) ** 2
            ci, cj = np.unravel_index(int(np.argmin(d2)), d2.shape)
            i0 = max(0, ci * step_c - step_c)
            i1 = min(nx, (ci + 1) * step_c + step_c)
            j0 = max(0, cj * step_c - step_c)
            j1 = min(ny, (cj + 1) * step_c + step_c)
            d2_loc = (mesh.x_centers[i0:i1, j0:j1] - px) ** 2 + (mesh.y_centers[i0:i1, j0:j1] - py) ** 2
            li, lj = np.unravel_index(int(np.argmin(d2_loc)), d2_loc.shape)
            return int(i0 + li), int(j0 + lj)
        fi = int(np.clip(np.searchsorted(mesh.x_centers[:, 0], px), 0, nx - 1))
        fj = int(np.clip(np.searchsorted(mesh.y_centers[0, :], py), 0, ny - 1))
        return fi, fj

    def _sample_v(px: float, py: float, pz: float) -> Tuple[float, float, float, float]:
        fi, fj = _lookup_ij(px, py)
        if not mesh.active_2d[fi, fj]:
            return 0.0, 0.0, 0.0, 0.0
        # Reject points outside the active cell's neighborhood (keeps streamlines strictly inside wedge/cylinder)
        cell_dist = math.hypot(float(mesh.x_centers[fi, fj]) - px, float(mesh.y_centers[fi, fj]) - py)
        if cell_dist > span * 0.08:
            return 0.0, 0.0, 0.0, 0.0
        z_col = mesh.z_centers[fi, fj, :]
        fk = int(np.clip(np.argmin(np.abs(z_col - pz)), 0, nz - 1))
        ux, uy, uz = float(vx[fi, fj, fk]), float(vy[fi, fj, fk]), float(vz[fi, fj, fk])
        sp = math.sqrt(ux * ux + uy * uy + uz * uz)
        return ux, uy, uz, sp

    # Seed streamlines strictly on ACTIVE cells in outer drainage band across 3 depth horizons
    ai, aj = np.nonzero(mesh.active_2d)
    seeds: List[Tuple[float, float, float]] = []
    if ai.size > 0:
        rr_act = np.hypot(mesh.x_centers[ai, aj], mesh.y_centers[ai, aj])
        r_lo = float(np.percentile(rr_act, 52))
        r_hi = float(np.percentile(rr_act, 90))
        band = np.flatnonzero((rr_act >= r_lo) & (rr_act <= r_hi))
        if band.size < 8:
            band = np.arange(ai.size)
        n_az = max(6, n_lines // 3)
        pick_idx = np.linspace(0, band.size - 1, min(n_az, band.size), dtype=int)
        for lay_k in (max(0, nz // 5), nz // 2, min(nz - 1, (4 * nz) // 5)):
            for pk in pick_idx:
                idx_a = int(band[pk])
                ii_s, jj_s = int(ai[idx_a]), int(aj[idx_a])
                seeds.append((float(mesh.x_centers[ii_s, jj_s]), float(mesh.y_centers[ii_s, jj_s]), float(mesh.z_centers[ii_s, jj_s, lay_k])))

    polylines: List[np.ndarray] = []
    seg_rows: List[List[float]] = []
    stop_r = max(0.035 * span, 16.0)

    for sx, sy, sz in seeds[:n_lines]:
        pts: List[List[float]] = [[sx, sy, sz]]
        spds: List[float] = [0.2]
        cx_p, cy_p, cz_p = sx, sy, sz
        for _ in range(n_steps):
            ux1, uy1, uz1, sp1 = _sample_v(cx_p, cy_p, cz_p)
            if sp1 < 1e-6:
                break
            mx = cx_p + 0.5 * step_len * (ux1 / sp1)
            my = cy_p + 0.5 * step_len * (uy1 / sp1)
            mz = cz_p + 0.5 * step_len * (uz1 / sp1)
            ux2, uy2, uz2, sp2 = _sample_v(mx, my, mz)
            if sp2 < 1e-6:
                break
            nx_p = cx_p + step_len * (ux2 / sp2)
            ny_p = cy_p + step_len * (uy2 / sp2)
            fi_n, fj_n = _lookup_ij(nx_p, ny_p)
            if not mesh.active_2d[fi_n, fj_n]:
                break
            z_top_loc = float(mesh.z_nodes[fi_n, fj_n, 0])
            z_bot_loc = float(mesh.z_nodes[fi_n, fj_n, -1])
            nz_p = float(np.clip(cz_p + step_len * (uz2 / sp2), min(z_bot_loc, z_top_loc) + 1.5, max(z_bot_loc, z_top_loc) - 1.5))
            # Respect sealing fault wall x <= L1
            if p["boundary_model"] in ("single_sealing_fault", "parallel_faults_channel", "u_shaped_3_faults"):
                nx_p = float(np.clip(nx_p, x_min + 5.0, p["L1_ft"] - 5.0))
            pts.append([nx_p, ny_p, nz_p])
            spds.append(float(np.clip(sp2 / vmax, 0.05, 1.0)))
            cx_p, cy_p, cz_p = nx_p, ny_p, nz_p
            if math.hypot(cx_p, cy_p) < stop_r:
                break

        if len(pts) >= 3:
            polylines.append(np.asarray(pts, dtype=np.float32))
            n_seg = len(pts) - 1
            for s_i in range(n_seg):
                ph0 = s_i / max(n_seg, 1)
                ph1 = (s_i + 1) / max(n_seg, 1)
                p0, p1 = pts[s_i], pts[s_i + 1]
                seg_rows.append([p0[0], p0[1], p0[2], ph0, spds[s_i]])
                seg_rows.append([p1[0], p1[1], p1[2], ph1, spds[s_i + 1]])

    seg_buf = np.asarray(seg_rows, dtype=np.float32) if seg_rows else np.empty((0, 5), dtype=np.float32)
    return {
        "segment_buffer": np.nan_to_num(seg_buf, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "polylines": polylines,
        "line_count": len(polylines),
    }
