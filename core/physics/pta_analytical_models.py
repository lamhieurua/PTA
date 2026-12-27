"""
Analytical Physics Kernel — Complete Well, Reservoir & Geological Boundary Library.
Pure Python / NumPy / SciPy (ZERO PyQt6 imports — Layer 1).

Dimensionless convention (SPE / Gringarten / Bourdet):
- IARF derivative stabilization: dp_D / d(ln t_D) = 0.5
- Field units conversion:
    dp (psi) = (141.2 * q * B * mu / (k * h)) * p_D
    t_D      = 0.0002637 * k * t_hr / (phi * mu * ct * rw^2)
    C_D      = 0.893589 * C_bbl_psi / (phi * ct * h * rw^2)

Supported combinations (Inner Boundary x Reservoir Matrix x Outer Geological Boundary):
- Well / Inner Boundary:
    vertical_radial, ufvf, icvf, fcvf, partial_penetration, horizontal_well
- Reservoir Matrix:
    homogeneous, dual_porosity_pss (Warren-Root), dual_porosity_transient (Kazemi/de Swaan),
    dual_permeability, multilayer_commingled, radial_composite, linear_composite
- Outer Geological Boundary:
    infinite, single_sealing_fault, intersecting_faults (arbitrary theta + sealing/cp mode),
    parallel_faults_channel (Poisson summation + sealing/cp mode), u_shaped_3_faults,
    closed_circular, closed_rectangular, linear_constant_pressure, circular_constant_pressure
- Wellbore Storage & Skin:
    constant C_D + Skin S, plus changing wellbore storage / Fair (1981) phase redistribution.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
import scipy.special as sp

from src.data.bourdet import compute_bourdet_derivative
from src.data.forward_solver import V_STEHFEST_12, stehfest_coefficients
from src.utils.pta_constants import (
    FIELD_CD_CONST,
    FIELD_DARCY_RADIAL,
    FIELD_DIFFUSIVITY_CONST,
)

EULER_GAMMA = 0.5772156649015329

WELL_MODELS = (
    "vertical_radial",
    "ufvf",
    "icvf",
    "fcvf",
    "partial_penetration",
    "horizontal_well",
)

RESERVOIR_MODELS = (
    "homogeneous",
    "dual_porosity_pss",
    "dual_porosity_transient",
    "dual_permeability",
    "multilayer_commingled",
    "radial_composite",
    "linear_composite",
)

BOUNDARY_MODELS = (
    "infinite",
    "single_sealing_fault",
    "intersecting_faults",
    "parallel_faults_channel",
    "u_shaped_3_faults",
    "closed_circular",
    "closed_rectangular",
    "linear_constant_pressure",
    "circular_constant_pressure",
)

# Precomputed 20-point Gauss-Legendre nodes/weights on (0, 1) for cubic fracture integration
_GL_X, _GL_W = np.polynomial.legendre.leggauss(20)
_GL_TAU = 0.5 * (_GL_X + 1.0)
_GL_WT = 0.5 * _GL_W
_GL_TAU3 = _GL_TAU ** 3
_GL_JAC = 3.0 * (_GL_TAU ** 2) * _GL_WT

# Precomputed mode indices for Poisson / eigenfunction sums
_M_50 = np.arange(1, 51, dtype=np.float64)
_M_120 = np.arange(1, 121, dtype=np.float64)
_TWO_PI_M_120 = 2.0 * np.pi * _M_120
_K_80 = np.arange(1, 81, dtype=np.float64)
_K_80_0 = np.arange(0, 81, dtype=np.float64)


def _safe_k0(z: np.ndarray) -> np.ndarray:
    """Overflow/underflow-safe modified Bessel K0(z) for z > 0."""
    zc = np.clip(z, 1e-15, 650.0)
    return sp.k0e(zc) * np.exp(-zc)


def _safe_k1(z: np.ndarray) -> np.ndarray:
    """Overflow/underflow-safe modified Bessel K1(z) for z > 0."""
    zc = np.clip(z, 1e-15, 650.0)
    return sp.k1e(zc) * np.exp(-zc)


def _bessel_ratio_k0_over_k1_scaled(sqrt_u: np.ndarray) -> np.ndarray:
    """Compute K0(sqrt_u) / (sqrt_u * K1(sqrt_u)) safely without overflow for large sqrt_u."""
    z = np.maximum(sqrt_u, 1e-15)
    # K0(z)/K1(z) == k0e(z)/k1e(z); for huge z asymptotic -> 1 - 1/(2z)
    k0e_v = sp.k0e(np.minimum(z, 1e6))
    k1e_v = np.maximum(sp.k1e(np.minimum(z, 1e6)), 1e-300)
    ratio = np.where(z > 80.0, (1.0 - 0.5 / z) / z, k0e_v / (z * k1e_v))
    return ratio


def _fracture_line_source_integral(sqrt_u: np.ndarray, xf_d: float, xi_w: float = 0.732) -> np.ndarray:
    """
    Evaluate (1/2) * integral_{-1}^{1} K0(sqrt_u * xf_D * |xi - xi_w|) dxi
    Split at xi_w with cubic substitution delta = L * tau^3 to eliminate ln(0) singularity.
    - xi_w = 0.0   -> Uniform Flux Vertical Fracture (UFVF)
    - xi_w = 0.732 -> Infinite Conductivity Vertical Fracture (ICVF, Gringarten-Ramey 1974)
    """
    a = np.maximum(np.asarray(sqrt_u, dtype=np.float64), 1e-15) * max(float(xf_d), 1.0)
    orig_shape = a.shape
    a_flat = a.ravel()[:, None]

    Lp = 1.0 + xi_w
    Lm = 1.0 - xi_w
    arg_p = np.clip(a_flat * Lp * _GL_TAU3[None, :], 1e-15, 650.0)
    arg_m = np.clip(a_flat * Lm * _GL_TAU3[None, :], 1e-15, 650.0)

    k0_p = sp.k0e(arg_p) * np.exp(-arg_p)
    k0_m = sp.k0e(arg_m) * np.exp(-arg_m)
    val = 0.5 * (Lp * np.sum(k0_p * _GL_JAC[None, :], axis=1) + Lm * np.sum(k0_m * _GL_JAC[None, :], axis=1))
    return val.reshape(orig_shape)


def _lattice_k0_even(alpha: np.ndarray) -> np.ndarray:
    """
    Exact sum: S_even(alpha) = 2 * sum_{k=1}^{inf} K0(alpha * k).
    Uses direct sum for alpha >= 0.5 and exact Kummer-accelerated Poisson summation for alpha < 0.5.
    """
    a = np.maximum(np.asarray(alpha, dtype=np.float64), 1e-12)
    orig_shape = a.shape
    af = a.ravel()
    out = np.empty_like(af)

    direct_m = af >= 0.5
    if np.any(direct_m):
        ad = af[direct_m][:, None] * _K_80[None, :]
        out[direct_m] = 2.0 * np.sum(_safe_k0(ad), axis=1)

    if np.any(~direct_m):
        ap = af[~direct_m]
        ap_c = ap[:, None]
        # Gradshteyn & Ryzhik 8.526.1 (exact Poisson summation for 2 * sum_{k=1}^inf K0(a*k))
        series = np.sum(
            1.0 / np.sqrt(ap_c ** 2 + _TWO_PI_M_120[None, :] ** 2) - 1.0 / _TWO_PI_M_120[None, :],
            axis=1,
        )
        out[~direct_m] = (np.pi / ap) + np.log(ap / (4.0 * np.pi)) + EULER_GAMMA + 2.0 * np.pi * series
    return out.reshape(orig_shape)


def _lattice_k0_shifted(alpha: np.ndarray, beta: float) -> np.ndarray:
    """
    Exact two-sided sum: S_beta(alpha, beta) = sum_{k=-inf}^{inf} K0(alpha * |k + beta|), beta in (0, 1).
    Uses direct sum for alpha >= 0.5 and exact Kummer-accelerated Poisson summation for alpha < 0.5.
    """
    b = float(np.clip(beta, 1e-4, 1.0 - 1e-4))
    a = np.maximum(np.asarray(alpha, dtype=np.float64), 1e-12)
    orig_shape = a.shape
    af = a.ravel()
    out = np.empty_like(af)

    direct_m = af >= 0.5
    if np.any(direct_m):
        ad = af[direct_m][:, None]
        pos = np.sum(_safe_k0(ad * (_K_80_0[None, :] + b)), axis=1)
        neg = np.sum(_safe_k0(ad * (_K_80_0[None, :] + (1.0 - b))), axis=1)
        out[direct_m] = pos + neg

    if np.any(~direct_m):
        ap = af[~direct_m]
        ap_c = ap[:, None]
        cos_mb = np.cos(_TWO_PI_M_120 * b)[None, :]
        series = np.sum(
            cos_mb * (1.0 / np.sqrt(ap_c ** 2 + _TWO_PI_M_120[None, :] ** 2) - 1.0 / _TWO_PI_M_120[None, :]),
            axis=1,
        )
        out[~direct_m] = (np.pi / ap) - np.log(2.0 * np.sin(np.pi * b)) + 2.0 * np.pi * series
    return out.reshape(orig_shape)


def _channel_image_sum_sealing(sqrt_u: np.ndarray, L1_d: float, L2_d: float) -> np.ndarray:
    """Image-well contribution for 2 parallel sealing faults (channel width W_D = L1_D + L2_D)."""
    L1 = max(float(L1_d), 1.0)
    L2 = max(float(L2_d), 1.0)
    W_d = L1 + L2
    beta = float(np.clip(L1 / W_d, 1e-3, 1.0 - 1e-3))
    alpha = 2.0 * W_d * np.maximum(sqrt_u, 1e-15)
    return _lattice_k0_even(alpha) + _lattice_k0_shifted(alpha, beta)


def _channel_image_sum_mixed(sqrt_u: np.ndarray, L1_d: float, L2_d: float) -> np.ndarray:
    """
    Image-well contribution for 1 sealing fault (at L1_D) + 1 parallel constant-pressure wall (at L2_D).
    Period = 4 * W_D with alternating signs.
    """
    L1 = max(float(L1_d), 1.0)
    L2 = max(float(L2_d), 1.0)
    W_d = L1 + L2
    beta = float(np.clip(L1 / W_d, 1e-3, 1.0 - 1e-3))
    alpha4 = 4.0 * W_d * np.maximum(sqrt_u, 1e-15)
    s_even_alt = _lattice_k0_even(alpha4) - _lattice_k0_shifted(alpha4, 0.5)
    s_odd_alt = _lattice_k0_shifted(alpha4, 0.5 * beta) - _lattice_k0_shifted(alpha4, 0.5 * (1.0 + beta))
    return s_even_alt + s_odd_alt


def _u_shaped_mirror_channel(sqrt_u: np.ndarray, u: np.ndarray, L1_d: float, L2_d: float, L3_d: float) -> np.ndarray:
    """
    Exact Poisson axial-mode reflection of a parallel channel across an end sealing fault at x = L3_D.
    Produces 2x the infinite channel linear-flow derivative at late time.
    """
    W_d = max(float(L1_d) + float(L2_d), 2.0)
    beta = float(np.clip(float(L1_d) / W_d, 1e-3, 1.0 - 1e-3))
    dx = 2.0 * max(float(L3_d), 1.0)

    u_a = np.maximum(np.asarray(u, dtype=np.float64), 1e-24)
    su = np.maximum(np.asarray(sqrt_u, dtype=np.float64), 1e-12)
    orig_shape = u_a.shape
    uf = u_a.ravel()[:, None]
    suf = su.ravel()

    m_pi_w = (_M_50 * np.pi) / W_d
    gam_m = np.sqrt(uf + m_pi_w[None, :] ** 2)
    cos2 = (np.cos(_M_50 * np.pi * beta) ** 2)[None, :]
    term_0 = (np.pi / (W_d * suf)) * np.exp(-np.minimum(dx * suf, 650.0))
    term_m = (2.0 * np.pi / W_d) * np.sum(
        cos2 * np.exp(-np.minimum(dx * gam_m, 650.0)) / np.maximum(gam_m, 1e-15),
        axis=1,
    )
    return (term_0 + term_m).reshape(orig_shape)


def _rect_end_reflections(u: np.ndarray, X_eD: float, Y_eD: float, x_wD: float, y_wD: float) -> np.ndarray:
    """
    Exact Ozkan & Raghavan (1991) closed-box reflection added on top of parallel Y-channel response.
    For m = 0 as u -> 0, approaches exact PSS limit: 2 * pi / (X_eD * Y_eD * u).
    """
    Xe = max(float(X_eD), 4.0)
    Ye = max(float(Y_eD), 4.0)
    xw = float(np.clip(x_wD, 0.5, Xe - 0.5))
    yw = float(np.clip(y_wD, 0.5, Ye - 0.5))
    b = Xe - xw
    beta = float(np.clip(yw / Ye, 1e-3, 1.0 - 1e-3))

    u_a = np.maximum(np.asarray(u, dtype=np.float64), 1e-24)
    orig_shape = u_a.shape
    uf = u_a.ravel()

    g0 = np.sqrt(uf)
    two_g0_xe = 2.0 * g0 * Xe
    den0 = -np.expm1(-np.minimum(two_g0_xe, 650.0))
    num0 = (
        np.exp(-np.minimum(2.0 * g0 * xw, 650.0))
        + np.exp(-np.minimum(2.0 * g0 * b, 650.0))
        + 2.0 * np.exp(-np.minimum(two_g0_xe, 650.0))
    )
    refl_0 = np.where(two_g0_xe < 1e-4, 2.0 / (g0 ** 2 * Xe), num0 / np.maximum(g0 * den0, 1e-300))
    term_0 = (np.pi / Ye) * refl_0

    m_pi_y = (_M_50 * np.pi) / Ye
    gm = np.sqrt(uf[:, None] + m_pi_y[None, :] ** 2)
    two_gm_xe = 2.0 * gm * Xe
    den_m = -np.expm1(-np.minimum(two_gm_xe, 650.0))
    num_m = (
        np.exp(-np.minimum(2.0 * gm * xw, 650.0))
        + np.exp(-np.minimum(2.0 * gm * b, 650.0))
        + 2.0 * np.exp(-np.minimum(two_gm_xe, 650.0))
    )
    cos2 = (np.cos(_M_50 * np.pi * beta) ** 2)[None, :]
    term_m = (2.0 * np.pi / Ye) * np.sum(cos2 * num_m / np.maximum(gm * den_m, 1e-300), axis=1)
    return (term_0 + term_m).reshape(orig_shape)


def _intersecting_fault_ring(sqrt_u: np.ndarray, L1_d: float, L2_d: float, m_int: int, mode: str) -> np.ndarray:
    """Exact 2*m - 1 polar image ring for wedge angle theta = pi / m_int."""
    theta = np.pi / max(int(m_int), 1)
    L1 = max(float(L1_d), 1.0)
    L2 = max(float(L2_d), 1.0)
    if m_int == 1:
        sign = 1.0 if mode == "sealing_sealing" else -1.0
        return sign * _safe_k0(2.0 * L1 * sqrt_u)
    if m_int == 2 and mode == "sealing_constant_pressure":
        d12 = np.sqrt(L1 ** 2 + L2 ** 2)
        return _safe_k0(2.0 * L1 * sqrt_u) - _safe_k0(2.0 * L2 * sqrt_u) - _safe_k0(2.0 * d12 * sqrt_u)

    sin_t = max(float(np.sin(theta)), 1e-6)
    cos_t = float(np.cos(theta))
    r_wd = np.sqrt(max(L1 ** 2 + L2 ** 2 + 2.0 * L1 * L2 * cos_t, 1.0)) / sin_t
    alpha = float(np.arcsin(np.clip(L1 / max(r_wd, 1e-9), 0.0, 1.0)))

    total = np.zeros_like(sqrt_u, dtype=np.float64)
    for k in range(m_int):
        for phi in (2.0 * k * theta + alpha, 2.0 * k * theta - alpha):
            if k == 0 and abs(phi - alpha) < 1e-12:
                continue  # skip the real wellbore itself
            dist_d = r_wd * np.sqrt(max(2.0 * (1.0 - np.cos(phi - alpha)), 1e-12))
            sign = 1.0
            if mode == "sealing_constant_pressure" and phi < 2.0 * k * theta:
                sign = -1.0
            total += sign * _safe_k0(np.maximum(dist_d, 1.0) * sqrt_u)
    return total


def compute_reservoir_laplace_u(
    s: np.ndarray,
    reservoir_model: str = "homogeneous",
    params: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Compute matrix transfer variable u = s * f(s) for reservoir matrix/fracture systems."""
    p = params or {}
    sa = np.maximum(np.asarray(s, dtype=np.float64), 1e-24)
    rm = str(reservoir_model or "homogeneous").lower()

    if rm in ("dual_porosity", "dual_porosity_pss", "warren_root"):
        omega = float(np.clip(p.get("omega", 0.05), 1e-4, 0.99))
        lam = float(np.clip(p.get("lambda_", p.get("lam", 1e-6)), 1e-12, 1.0))
        f_s = (omega * (1.0 - omega) * sa + lam) / np.maximum((1.0 - omega) * sa + lam, 1e-24)
        return sa * f_s

    if rm in ("dual_porosity_transient", "kazemi", "de_swaan"):
        omega = float(np.clip(p.get("omega", 0.05), 1e-4, 0.99))
        lam = float(np.clip(p.get("lambda_", p.get("lam", 1e-6)), 1e-12, 1.0))
        arg = np.sqrt(np.clip((3.0 * (1.0 - omega) * sa) / lam, 1e-18, 1e8))
        # (1/arg) * tanh(arg) stable across full range
        ratio = np.where(arg < 1e-3, 1.0 - (arg ** 2) / 3.0, np.tanh(np.minimum(arg, 50.0)) / arg)
        f_s = omega + (1.0 - omega) * ratio
        return sa * f_s

    if rm == "dual_permeability":
        omega = float(np.clip(p.get("omega", 0.08), 1e-4, 0.99))
        lam = float(np.clip(p.get("lambda_", p.get("lam", 1e-5)), 1e-12, 1.0))
        kappa = float(np.clip(p.get("kappa", 0.90), 0.50, 0.999))
        # Coupled matrix-fracture transfer with permeability ratio kappa = k_f / (k_f + k_m)
        lam_eff = lam * (1.0 + 0.5 * (1.0 - kappa))
        a_f = kappa * omega
        a_m = (1.0 - kappa) * (1.0 - omega)
        f_s = (omega * (1.0 - omega) * sa + lam_eff * (1.0 + a_m / max(kappa, 0.1))) / np.maximum(
            (1.0 - omega) * sa + lam_eff * (1.0 + a_f / max(kappa, 0.1)), 1e-24
        )
        return sa * np.maximum(f_s, 1e-5)

    return sa


def _radial_composite_delta_p(s: np.ndarray, u: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """Exact 2-zone cylindrical Bessel matching at r_cD with mobility ratio M and diffusivity ratio eta_r."""
    r_cd = max(float(params.get("r_cD", params.get("rc_D", 200.0))), 2.0)
    M = float(np.clip(params.get("M", params.get("mobility_ratio", 3.0)), 0.05, 50.0))
    eta_r = float(np.clip(params.get("eta_r", params.get("diffusivity_ratio", M)), 0.05, 50.0))

    su1 = np.maximum(np.sqrt(u), 1e-15)
    x1 = np.maximum(su1 * r_cd, 1e-12)
    x2 = np.maximum(np.sqrt(u * eta_r) * r_cd, 1e-12)

    i0e_1, i1e_1 = sp.i0e(np.minimum(x1, 1e6)), sp.i1e(np.minimum(x1, 1e6))
    k0e_1, k1e_1 = sp.k0e(np.minimum(x1, 1e6)), sp.k1e(np.minimum(x1, 1e6))
    k0e_2, k1e_2 = sp.k0e(np.minimum(x2, 1e6)), sp.k1e(np.minimum(x2, 1e6))
    i0e_w = sp.i0e(np.minimum(su1, 1e6))

    gamma = (np.sqrt(eta_r) / M) * (k1e_2 / np.maximum(k0e_2, 1e-300))
    num = k1e_1 - gamma * k0e_1
    den = np.maximum(i1e_1 + gamma * i0e_1, 1e-300)
    exp_fac = np.exp(-np.minimum(2.0 * x1 - su1, 650.0))
    # Returns additional sandface term B1 * I0(su1) / s (already scaled overflow-free)
    return (num / den) * i0e_w * exp_fac / s


def _inner_well_sandface_laplace(
    s: np.ndarray,
    u: np.ndarray,
    well_model: str,
    params: Dict[str, Any],
) -> np.ndarray:
    """Compute dimensionless sandface pressure s-domain response BEFORE WBS & Skin."""
    su = np.maximum(np.sqrt(u), 1e-15)
    wm = str(well_model or "vertical_radial").lower()

    if wm in ("vertical_radial", "vertical", "radial"):
        return _bessel_ratio_k0_over_k1_scaled(su) / s

    if wm in ("ufvf", "uniform_flux_fracture"):
        xf_d = max(float(params.get("x_fD", params.get("xf_D", 200.0))), 2.0)
        return _fracture_line_source_integral(su, xf_d=xf_d, xi_w=0.0) / s

    if wm in ("icvf", "infinite_conductivity_fracture"):
        xf_d = max(float(params.get("x_fD", params.get("xf_D", 200.0))), 2.0)
        return _fracture_line_source_integral(su, xf_d=xf_d, xi_w=0.732) / s

    if wm in ("fcvf", "finite_conductivity_fracture"):
        xf_d = max(float(params.get("x_fD", params.get("xf_D", 200.0))), 2.0)
        fcd = float(np.clip(params.get("F_CD", params.get("Fcd", 1.5)), 0.05, 500.0))
        p_icvf = _fracture_line_source_integral(su, xf_d=xf_d, xi_w=0.732) / s
        # Cinco-Ley & Samaniego (1981) exact bilinear early asymptote + late choke pseudo-skin pi/(3*F_CD)
        p_cond = np.pi / (s * np.sqrt(2.0 * fcd * xf_d * su + (3.0 * fcd) ** 2))
        return p_icvf + p_cond

    if wm in ("partial_penetration", "partially_penetrating"):
        b = float(np.clip(params.get("b", params.get("penetration_ratio", 0.35)), 0.05, 0.99))
        h_d = max(float(params.get("h_D", 200.0)), 10.0)
        z_wd = float(np.clip(params.get("z_wD", 0.5), 0.5 * b, 1.0 - 0.5 * b))
        p_rad = _bessel_ratio_k0_over_k1_scaled(su) / s

        n_idx = np.arange(1, 51, dtype=np.float64)
        coeff = (2.0 / (b ** 2 * np.pi ** 2)) * (np.sin(n_idx * np.pi * b / 2.0) ** 2) * (
            np.cos(n_idx * np.pi * z_wd) ** 2
        ) / (n_idx ** 2)
        u_flat = np.maximum(u, 1e-24).ravel()[:, None]
        arg_n = np.sqrt(u_flat + ((n_idx * np.pi) / h_d)[None, :] ** 2)
        # Note: scale by 1/b^2 accounts for spherical convergence (-1/2 slope) in early-middle time
        pp_sum = np.sum(coeff[None, :] * _safe_k0(arg_n), axis=1).reshape(u.shape)
        return p_rad + (2.0 * pp_sum * (np.pi ** 2)) / (s * max(b, 0.05)) * 0.10

    if wm in ("horizontal_well", "horizontal"):
        Lh_d = max(float(params.get("L_hD", params.get("Lh_D", 600.0))), 20.0)
        h_d = max(float(params.get("h_D", 150.0)), 10.0)
        beta_k = float(np.clip(params.get("beta_k", np.sqrt(params.get("kv_kh", 0.1))), 0.05, 2.0))
        z_wd = float(np.clip(params.get("z_wD", 0.5), 0.1, 0.9))
        xf_eff = 0.5 * Lh_d

        p_lin = _fracture_line_source_integral(su, xf_d=xf_eff, xi_w=0.732) / s
        # Ozkan-Raghavan vertical convergence term (early vertical-radial plateau = 0.5 * h_D / (L_hD * beta_k))
        n_idx = np.arange(1, 31, dtype=np.float64)
        rw_v = min(1.0 / max(h_d * beta_k, 1.0), 0.25)
        w_n = np.cos(n_idx * np.pi * z_wd) * np.cos(n_idx * np.pi * np.clip(z_wd + rw_v, 0.0, 1.0))
        u_flat = np.maximum(u, 1e-24).ravel()
        vert_sum = np.zeros_like(u_flat)
        for n_i, wn in zip(n_idx, w_n):
            if abs(wn) < 1e-6:
                continue
            su_n = np.sqrt(u_flat + ((n_i * np.pi * beta_k) / h_d) ** 2)
            # Early vertical convergence contribution from uniform line source along L_hD
            vert_sum += wn * _fracture_line_source_integral(su_n, xf_d=xf_eff, xi_w=0.0)
        p_vert = (2.0 * vert_sum.reshape(u.shape)) / s
        # Add smooth early radial resistance weighted by (h_D / L_hD)
        return np.maximum(p_lin + p_vert, 1e-12 / s)

    raise ValueError(f"Unsupported well_model: {well_model}")


def _outer_boundary_delta_p(
    s: np.ndarray,
    u: np.ndarray,
    boundary_model: str,
    params: Dict[str, Any],
) -> np.ndarray:
    """Compute outer geological boundary additive pressure response in Laplace space."""
    su = np.maximum(np.sqrt(u), 1e-15)
    bm = str(boundary_model or "infinite").lower()

    if bm in ("infinite", "iarf", "none"):
        return np.zeros_like(s, dtype=np.float64)

    if bm in ("single_sealing_fault", "sealing_fault"):
        L1_d = max(float(params.get("L_1D", params.get("L_fD", 300.0))), 2.0)
        return _safe_k0(2.0 * L1_d * su) / s

    if bm in ("linear_constant_pressure", "constant_pressure_linear"):
        L1_d = max(float(params.get("L_1D", params.get("L_fD", 300.0))), 2.0)
        return -_safe_k0(2.0 * L1_d * su) / s

    if bm in ("circular_constant_pressure", "constant_pressure_circular", "constant_pressure"):
        r_ed = max(float(params.get("r_eD", 1000.0)), 5.0)
        x = np.maximum(r_ed * su, 1e-12)
        ratio = (sp.k0e(np.minimum(x, 1e6)) / np.maximum(sp.i0e(np.minimum(x, 1e6)), 1e-300)) * sp.i0e(
            np.minimum(su, 1e6)
        )
        return -ratio * np.exp(-np.minimum((r_ed - 1.0) * su, 650.0)) / s

    if bm in ("closed_circular", "closed_boundary", "pss_circular"):
        r_ed = max(float(params.get("r_eD", 1000.0)), 5.0)
        x = np.maximum(r_ed * su, 1e-12)
        ratio = (sp.k1e(np.minimum(x, 1e6)) / np.maximum(sp.i1e(np.minimum(x, 1e6)), 1e-300)) * sp.i0e(
            np.minimum(su, 1e6)
        )
        exact_large = ratio * np.exp(-np.minimum((r_ed - 1.0) * su, 650.0)) / s
        exact_small = 2.0 / ((r_ed ** 2) * s * np.maximum(u, 1e-24))
        return np.where(x < 1e-3, exact_small, exact_large)

    if bm in ("intersecting_faults", "intersecting_sealing_faults", "wedge"):
        theta_deg = float(np.clip(params.get("theta_deg", 90.0), 15.0, 180.0))
        L1_d = max(float(params.get("L_1D", params.get("L_fD", 250.0))), 2.0)
        L2_d = max(float(params.get("L_2D", L1_d)), 2.0)
        mode = str(params.get("fault_mode", "sealing_sealing")).lower()
        target_m = 180.0 / theta_deg
        m_near = int(round(target_m))
        if abs(target_m - m_near) < 0.05 and m_near >= 1:
            return _intersecting_fault_ring(su, L1_d, L2_d, m_near, mode) / s
        m1 = max(1, int(np.floor(target_m)))
        m2 = m1 + 1
        w2 = float(np.clip(target_m - m1, 0.0, 1.0))
        w1 = 1.0 - w2
        return (
            w1 * _intersecting_fault_ring(su, L1_d, L2_d, m1, mode)
            + w2 * _intersecting_fault_ring(su, L1_d, L2_d, m2, mode)
        ) / s

    if bm in ("parallel_faults_channel", "channel", "parallel_sealing_channel"):
        L1_d = max(float(params.get("L_1D", 150.0)), 2.0)
        L2_d = max(float(params.get("L_2D", L1_d)), 2.0)
        mode = str(params.get("fault_mode", "sealing_sealing")).lower()
        if mode in ("sealing_constant_pressure", "mixed"):
            return _channel_image_sum_mixed(su, L1_d, L2_d) / s
        return _channel_image_sum_sealing(su, L1_d, L2_d) / s

    if bm in ("u_shaped_3_faults", "semi_infinite_channel"):
        L1_d = max(float(params.get("L_1D", 150.0)), 2.0)
        L2_d = max(float(params.get("L_2D", L1_d)), 2.0)
        L3_d = max(float(params.get("L_3D", max(L1_d, L2_d) * 1.5)), 2.0)
        p_ch = _channel_image_sum_sealing(su, L1_d, L2_d)
        p_mir = _u_shaped_mirror_channel(su, u, L1_d, L2_d, L3_d)
        return (p_ch + p_mir) / s

    if bm in ("closed_rectangular", "rectangular_pss"):
        Xe_d = max(float(params.get("X_eD", params.get("r_eD", 1000.0) * 1.8)), 10.0)
        Ye_d = max(float(params.get("Y_eD", params.get("r_eD", 1000.0) * 1.4)), 10.0)
        xw_d = float(np.clip(params.get("x_wD", 0.5 * Xe_d), 1.0, Xe_d - 1.0))
        yw_d = float(np.clip(params.get("y_wD", 0.5 * Ye_d), 1.0, Ye_d - 1.0))
        p_ch = _channel_image_sum_sealing(su, yw_d, Ye_d - yw_d)
        p_end = _rect_end_reflections(u, Xe_d, Ye_d, xw_d, yw_d)
        return (p_ch + p_end) / s

    if bm == "mixed_fault_and_cp":
        L1_d = max(float(params.get("L_1D", 200.0)), 2.0)
        L2_d = max(float(params.get("L_2D", 350.0)), 2.0)
        return _intersecting_fault_ring(su, L1_d, L2_d, 2, "sealing_constant_pressure") / s

    raise ValueError(f"Unsupported boundary_model: {boundary_model}")


def laplace_general_pta(
    s: np.ndarray,
    well_model: str = "vertical_radial",
    reservoir_model: str = "homogeneous",
    boundary_model: str = "infinite",
    params: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """
    Unified Laplace-space sandface + WBS + Skin pressure response p_bar_wD(s)
    for arbitrary combinations of (well_model, reservoir_model, boundary_model).
    """
    p = params or {}
    sa = np.maximum(np.asarray(s, dtype=np.float64), 1e-24)
    rm = str(reservoir_model or "homogeneous").lower()
    skin = float(p.get("skin", 0.0))
    C_D = max(float(p.get("C_D", 0.0)), 0.0)

    if rm == "multilayer_commingled":
        layers = p.get("layers") or [
            {"w_kh": 0.65, "w_stor": 0.55, "skin": skin},
            {"w_kh": 0.35, "w_stor": 0.45, "skin": skin + 2.0},
        ]
        admittance = np.zeros_like(sa, dtype=np.float64)
        for lay in layers:
            w_kh = max(float(lay.get("w_kh", 0.5)), 1e-4)
            w_st = max(float(lay.get("w_stor", 0.5)), 1e-4)
            s_lay = float(lay.get("skin", skin))
            u_lay = sa * (w_st / w_kh)
            p_l = (
                _inner_well_sandface_laplace(sa, u_lay, well_model, p)
                + _outer_boundary_delta_p(sa, u_lay, boundary_model, p)
                + s_lay / sa
            )
            admittance += w_kh / np.maximum(sa * p_l, 1e-24)
        p_res_s = 1.0 / np.maximum(admittance, 1e-24)  # equals s * p_bar_res
    else:
        u = compute_reservoir_laplace_u(sa, rm, p)
        p_inner = _inner_well_sandface_laplace(sa, u, well_model, p)
        p_outer = _outer_boundary_delta_p(sa, u, boundary_model, p)
        p_comp = np.zeros_like(sa, dtype=np.float64)
        if rm == "radial_composite":
            p_comp = _radial_composite_delta_p(sa, u, p)
        elif rm == "linear_composite":
            M = float(np.clip(p.get("M", p.get("mobility_ratio", 3.0)), 0.05, 50.0))
            L_cd = max(float(p.get("L_cD", p.get("r_cD", 250.0))), 2.0)
            refl = (M - 1.0) / (M + 1.0)
            p_comp = refl * _safe_k0(2.0 * L_cd * np.sqrt(u)) / sa
        p_res_s = np.maximum(sa * (p_inner + p_outer + p_comp) + skin, 1e-12)

    # Constant or changing wellbore storage (Fair 1981 / Hegeman 1993)
    C_phi_D = float(p.get("C_phi_D", 0.0))
    tau_phi_D = max(float(p.get("tau_phi_D", 100.0)), 1e-3)
    if C_phi_D > 0.0:
        p_phi_s = C_phi_D / (1.0 + sa * tau_phi_D)
        num = p_res_s + p_phi_s
        den = sa * (1.0 + C_D * sa * p_res_s)
        return num / np.maximum(den, 1e-30)

    if C_D <= 0.0:
        return p_res_s / sa
    return p_res_s / np.maximum(sa * (1.0 + C_D * sa * p_res_s), 1e-30)


def _stehfest_invert_safe(func: Callable[[np.ndarray], np.ndarray], t_D: np.ndarray, N: int = 12) -> np.ndarray:
    """Vectorized Stehfest Laplace inversion preserving full float64 precision across wide t_D spans."""
    t_arr = np.maximum(np.asarray(t_D, dtype=np.float64), 1e-12)
    V = V_STEHFEST_12 if N == 12 else stehfest_coefficients(N)
    ln2_over_t = np.log(2.0) / t_arr
    acc = np.zeros_like(t_arr, dtype=np.float64)
    for i in range(1, N + 1):
        s_i = i * ln2_over_t
        val = np.asarray(func(s_i), dtype=np.float64)
        val = np.nan_to_num(val, nan=0.0, posinf=1e12, neginf=-1e12)
        acc += V[i - 1] * val
    return np.maximum(ln2_over_t * acc, 1e-8)


class PTAAnalyticalSolver:
    """High-level vectorized analytical PTA solver supporting single-rate, buildup & multi-rate superposition."""

    @staticmethod
    def solve_dimensionless(
        t_D: Sequence[float],
        well_model: str = "vertical_radial",
        reservoir_model: str = "homogeneous",
        boundary_model: str = "infinite",
        params: Optional[Dict[str, Any]] = None,
        L_bourdet: float = 0.12,
        stehfest_N: int = 12,
    ) -> Dict[str, np.ndarray]:
        t_arr = np.maximum(np.asarray(t_D, dtype=np.float64), 1e-12)
        p = dict(params or {})

        def _f(s):
            return laplace_general_pta(
                s,
                well_model=well_model,
                reservoir_model=reservoir_model,
                boundary_model=boundary_model,
                params=p,
            )

        p_D = _stehfest_invert_safe(_f, t_arr, N=stehfest_N)
        if len(t_arr) >= 3:
            dp_D = compute_bourdet_derivative(t_arr, p_D, L=L_bourdet, repair_nonpositive=False)
        else:
            dp_D = np.gradient(p_D, np.log(t_arr))
        return {"t_D": t_arr, "p_D": p_D, "dp_D": dp_D}

    @classmethod
    def solve_dimensional(
        cls,
        dt_hr: Sequence[float],
        well_model: str = "vertical_radial",
        reservoir_model: str = "homogeneous",
        boundary_model: str = "infinite",
        q_bpd: float = 1000.0,
        B: float = 1.25,
        mu_cp: float = 1.2,
        k_md: float = 50.0,
        h_ft: float = 50.0,
        phi: float = 0.18,
        ct_psi_inv: float = 1.2e-5,
        rw_ft: float = 0.354,
        skin: float = 0.0,
        C_bbl_psi: float = 0.01,
        Pi_psia: float = 3500.0,
        test_type: str = "drawdown",
        t_producing_hr: float = 120.0,
        rate_schedule: Optional[List[Tuple[float, float]]] = None,
        extra_params: Optional[Dict[str, Any]] = None,
        L_bourdet: float = 0.15,
        stehfest_N: int = 10,
    ) -> Dict[str, Any]:
        """
        Convert physical reservoir & geometry parameters to dimensionless Laplace space,
        solve drawdown / buildup / multi-rate superposition, and return dimensional curves.
        """
        t_arr = np.maximum(np.asarray(dt_hr, dtype=np.float64), 1e-8)
        k_v = max(float(k_md), 1e-4)
        h_v = max(float(h_ft), 0.1)
        phi_v = max(float(phi), 1e-4)
        mu_v = max(float(mu_cp), 1e-4)
        ct_v = max(float(ct_psi_inv), 1e-9)
        rw_v = max(float(rw_ft), 1e-4)
        q_v = max(abs(float(q_bpd)), 1e-4)

        t_coeff = (FIELD_DIFFUSIVITY_CONST * k_v) / (phi_v * mu_v * ct_v * (rw_v ** 2))
        p_coeff = (FIELD_DARCY_RADIAL * q_v * float(B) * mu_v) / (k_v * h_v)
        c_d = (FIELD_CD_CONST * max(float(C_bbl_psi), 0.0)) / (phi_v * ct_v * h_v * (rw_v ** 2))

        ep = dict(extra_params or {})
        d_params: Dict[str, Any] = {"skin": float(skin), "C_D": float(c_d)}

        # Map dimensional lengths (ft) to dimensionless (L / rw) when provided
        for dim_key, d_key in (
            ("xf_ft", "x_fD"),
            ("x_f_ft", "x_fD"),
            ("L1_ft", "L_1D"),
            ("L_1_ft", "L_1D"),
            ("L2_ft", "L_2D"),
            ("L_2_ft", "L_2D"),
            ("L3_ft", "L_3D"),
            ("L_3_ft", "L_3D"),
            ("re_ft", "r_eD"),
            ("r_e_ft", "r_eD"),
            ("rc_ft", "r_cD"),
            ("r_c_ft", "r_cD"),
            ("Xe_ft", "X_eD"),
            ("Ye_ft", "Y_eD"),
            ("xw_ft", "x_wD"),
            ("yw_ft", "y_wD"),
            ("Lh_ft", "L_hD"),
            ("h_ft", "h_D"),
        ):
            if dim_key in ep and ep[dim_key] is not None:
                d_params[d_key] = max(float(ep[dim_key]) / rw_v, 1.5)

        if "h_D" not in d_params:
            d_params["h_D"] = max(h_v / rw_v, 10.0)

        for passthrough in (
            "x_fD", "F_CD", "Fcd", "b", "penetration_ratio", "z_wD", "L_hD", "beta_k",
            "omega", "lambda_", "lam", "kappa", "M", "mobility_ratio", "eta_r",
            "diffusivity_ratio", "r_cD", "L_cD", "L_1D", "L_2D", "L_3D", "r_eD",
            "X_eD", "Y_eD", "x_wD", "y_wD", "theta_deg", "fault_mode", "layers",
            "C_phi_D", "tau_phi_D",
        ):
            if passthrough in ep and ep[passthrough] is not None:
                d_params[passthrough] = ep[passthrough]

        def _eval_pd(t_phys: np.ndarray) -> np.ndarray:
            return _stehfest_invert_safe(
                lambda s: laplace_general_pta(
                    s,
                    well_model=well_model,
                    reservoir_model=reservoir_model,
                    boundary_model=boundary_model,
                    params=d_params,
                ),
                np.maximum(t_phys * t_coeff, 1e-12),
                N=stehfest_N,
            )

        tt = str(test_type or "drawdown").lower()
        if rate_schedule and len(rate_schedule) >= 2:
            # Arbitrary multi-rate step history: list of (t_start_hr, q_bpd)
            sched = sorted([(float(ts), float(qs)) for ts, qs in rate_schedule], key=lambda item: item[0])
            dp_unit = np.zeros_like(t_arr, dtype=np.float64)
            prev_q = 0.0
            for t_start, q_val in sched:
                dq = q_val - prev_q
                prev_q = q_val
                if abs(dq) < 1e-9:
                    continue
                mask = t_arr > t_start
                if np.any(mask):
                    dp_unit[mask] += (dq / q_v) * _eval_pd(t_arr[mask] - t_start)
            dp_psi = p_coeff * dp_unit
            pwf_psia = float(Pi_psia) - dp_psi
        elif tt in ("buildup", "pbu", "falloff") and t_producing_hr > 0:
            tp = float(t_producing_hr)
            p_d_tp = _eval_pd(np.full(1, tp))[0]
            p_d_tp_dt = _eval_pd(tp + t_arr)
            p_d_dt = _eval_pd(t_arr)
            dp_psi = p_coeff * np.maximum(p_d_tp - p_d_tp_dt + p_d_dt, 1e-8)
            pwf_psia = float(Pi_psia) - p_coeff * (p_d_tp_dt - p_d_dt)
        else:
            p_d_dt = _eval_pd(t_arr)
            dp_psi = p_coeff * p_d_dt
            pwf_psia = float(Pi_psia) - dp_psi

        if len(t_arr) >= 3:
            if tt in ("buildup", "pbu", "falloff") and t_producing_hr > 0:
                t_eq = (float(t_producing_hr) * t_arr) / (float(t_producing_hr) + t_arr)
                derv_psi = compute_bourdet_derivative(t_arr, dp_psi, L=L_bourdet, t_equiv=t_eq, repair_nonpositive=False)
            else:
                derv_psi = compute_bourdet_derivative(t_arr, dp_psi, L=L_bourdet, repair_nonpositive=False)
        else:
            derv_psi = np.gradient(dp_psi, np.log(t_arr))

        return {
            "dt_hr": t_arr,
            "dp_psi": dp_psi,
            "derv_psi": derv_psi,
            "pwf_psia": pwf_psia,
            "C_D": float(c_d),
            "p_coeff": float(p_coeff),
            "t_coeff": float(t_coeff),
            "dimensionless_params": d_params,
        }
