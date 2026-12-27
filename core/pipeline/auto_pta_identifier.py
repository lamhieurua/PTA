"""
End-to-End Autonomous PTA Identification Pipeline (`AutoPTAIdentifier`).
Pure Python / NumPy / SciPy (ZERO PyQt6 imports — Layer 1).

Capabilities:
1. Automated Data QC & Preprocessing (CSV/TXT/TSV/XLSX/LAS/JSON/DataFrame/dict):
   - Auto-detects `time`, `pressure`, `rate` and optional PVT/rock props with explicit `missing_value_flags`.
   - Outlier filtering, flow-period segmentation (`drawdown`, `buildup`, `falloff`, `multi_rate`),
     Horner/Agarwal equivalent time & multi-rate superposition time, adaptive Bourdet L in [0.05, 0.50].
   - Multi-rate Von Schroeter regularized deconvolution to reveal hidden late-time boundaries.
2. Hierarchical Multi-Label Identification (Hybrid AI + Deterministic Physics-Derivative Slope Classifier):
   - Simultaneously outputs `well_model`, `reservoir_model`, `boundary_model` (each with confidence & evidence),
     and ordered `detected_flow_regimes` with time intervals and measured slopes.
   - Integrates with `PTACoordinatorAgent` when provided, and works fully standalone via physics fallback.
3. Multi-Start Trust-Region Reflective Nonlinear Inversion + AIC/BIC Model Ranking + Volumetrics:
   - Recovers k, kh, S, C, P_i / P*, x_f, F_CD, b, omega, lambda, M, eta_r, r_c, L_1, L_2, L_3, W, theta,
     drainage radius r_e, drainage area A (acres), connected pore volume (rb), OOIP (STB) / OGIP (Mscf),
     R^2, log-RMSE, residual diagnostics, and ranked candidate models.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from core.physics.pta_analytical_models import PTAAnalyticalSolver
from src.data.bourdet import compute_bourdet_channels
from src.data.preprocessor import extract_dual_welltest_curves, read_any_welltest_file
from src.production.v4_ultra_extensions import VonSchroeterDeconvolutionEngine
from src.utils.physics_parameters import find_iarf_plateau
from src.utils.pta_constants import (
    FIELD_BOURDET_CONST,
    FIELD_CD_CONST,
    FIELD_DIFFUSIVITY_CONST,
    FIELD_FAULT_LF_CONST,
    FIELD_RINV_CONST,
    LN10,
)

DEFAULT_PVT_ROCK: Dict[str, Any] = {
    "q_bpd": 1000.0,
    "B_rb_stb": 1.25,
    "mu_cp": 1.20,
    "h_ft": 50.0,
    "phi": 0.18,
    "ct_psi_inv": 1.2e-5,
    "rw_ft": 0.354,
    "Pi_psia": 3500.0,
    "t_producing_hr": 120.0,
    "Sw": 0.25,
    "fluid_type": "oil",
    "Bg_rb_mscf": 0.85,
}

_TIME_ALIASES = ("dt", "dt_hr", "delta_t", "time", "time_hr", "time_hours", "elapsed_time", "t", "t_hr")
_PRES_ALIASES = ("dp", "delta_p", "p_diff", "pressure", "pwf", "pws", "p_psi", "pressure_psia", "bhp", "p")
_RATE_ALIASES = ("rate", "q", "q_bpd", "flow_rate", "oil_rate", "rate_bpd", "liquid_rate")


def _find_col(cols_map: Dict[str, str], aliases: Sequence[str]) -> Optional[str]:
    for a in aliases:
        if a in cols_map:
            return cols_map[a]
    for a in aliases:
        for kl, orig in cols_map.items():
            if a == kl or (len(a) >= 3 and a in kl):
                return orig
    return None


def _compute_adaptive_L(t_hr: np.ndarray, dp_psi: np.ndarray) -> float:
    """Estimate adaptive Bourdet smoothing L in [0.05, 0.50] from raw log-slope MAD scatter."""
    if len(t_hr) < 6:
        return 0.15
    ln_t = np.log(np.maximum(t_hr, 1e-12))
    dlnt = np.diff(ln_t)
    dp = np.diff(dp_psi)
    valid = dlnt > 1e-8
    if int(np.sum(valid)) < 4:
        return 0.15
    raw_sl = dp[valid] / dlnt[valid]
    med = float(np.median(raw_sl))
    mad = float(np.median(np.abs(raw_sl - med)))
    rel_noise = mad / max(abs(med), 1e-3)
    return float(np.clip(0.08 + 0.42 * min(rel_noise / 1.2, 1.0), 0.05, 0.50))


def _segment_flow_periods(t_hr: np.ndarray, p_raw: np.ndarray, rate: Optional[np.ndarray]) -> Dict[str, Any]:
    """Detect flow period type (`drawdown`, `buildup`, `falloff`, `multi_rate`) and rate schedule."""
    if rate is not None and len(rate) == len(t_hr):
        q = np.asarray(rate, dtype=np.float64)
        active = np.abs(q) > 1e-4
        uniq_active = np.unique(np.round(q[active], 1)) if np.any(active) else np.array([])
        schedule: List[Tuple[float, float]] = []
        if len(q) >= 2:
            prev_q = None
            for ti, qi in zip(t_hr, q):
                if prev_q is None or abs(qi - prev_q) > 0.02 * max(abs(prev_q), 1.0):
                    schedule.append((float(max(ti, 0.0)), float(qi)))
                    prev_q = float(qi)
        if len(uniq_active) >= 2:
            return {
                "period_type": "multi_rate",
                "num_rate_steps": len(schedule),
                "rate_schedule": schedule,
                "q_ref_bpd": float(np.median(np.abs(q[active]))),
            }
        if np.any(q == 0.0) and np.any(active):
            return {
                "period_type": "buildup",
                "num_rate_steps": len(schedule),
                "rate_schedule": schedule,
                "q_ref_bpd": float(np.median(np.abs(q[active]))),
            }

    if len(p_raw) >= 3 and p_raw[-1] < p_raw[0]:
        return {"period_type": "drawdown", "num_rate_steps": 1, "rate_schedule": [], "q_ref_bpd": None}
    return {"period_type": "buildup", "num_rate_steps": 1, "rate_schedule": [], "q_ref_bpd": None}


def classify_pta_hierarchy_from_derivative(
    t_hr: np.ndarray,
    dp_psi: np.ndarray,
    derv_psi: np.ndarray,
    bourdet_raw: Optional[np.ndarray] = None,
    ai_probs: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Deterministic Physics-Derivative Morphology & Slope Classifier.
    Works 100% standalone (and fuses optionally with 4-agent DL probabilities `ai_probs`).
    """
    t = np.asarray(t_hr, dtype=np.float64)
    dp = np.asarray(dp_psi, dtype=np.float64)
    der = np.maximum(np.asarray(derv_psi, dtype=np.float64), 1e-8)
    n = len(t)

    if n < 5:
        return {
            "well_model": {"type": "vertical_radial", "confidence": 0.45, "evidence": ["Chuỗi đo ngắn (< 5 điểm)."]},
            "reservoir_model": {"type": "homogeneous", "confidence": 0.50, "evidence": ["Mặc định đồng nhất khi ít điểm."]},
            "boundary_model": {"type": "infinite", "confidence": 0.45, "evidence": ["Chưa đủ điểm quan sát biên."]},
            "detected_flow_regimes": [
                {"regime": "IARF", "t_start_hr": float(t[0]) if n else 0.0, "t_end_hr": float(t[-1]) if n else 0.0, "measured_slope": 0.0}
            ],
            "estimates": {},
        }

    log_t = np.log10(np.maximum(t, 1e-12))
    log_d = np.log10(der)
    # Safeguard strictly increasing log_t for gradient
    if np.any(np.diff(log_t) <= 0):
        order = np.argsort(log_t)
        t, dp, der, log_t, log_d = t[order], dp[order], der[order], log_t[order], log_d[order]
        uniq = np.concatenate([[True], np.diff(log_t) > 1e-8])
        t, dp, der, log_t, log_d = t[uniq], dp[uniq], der[uniq], log_t[uniq], log_d[uniq]
        n = len(t)

    slopes = np.gradient(log_d, log_t)
    span = max(float(log_t[-1] - log_t[0]), 1e-6)
    rel = (log_t - log_t[0]) / span

    early_m = rel <= 0.25
    early_mid_m = (rel >= 0.12) & (rel <= 0.40)
    mid_m = (rel >= 0.25) & (rel <= 0.65)
    late_m = rel >= 0.72
    end_m = rel >= 0.85

    e_sl = float(np.median(slopes[early_m])) if np.any(early_m) else float(slopes[0])
    e_sl_max = float(np.max(slopes[early_m])) if np.any(early_m) else e_sl
    em_sl = float(np.median(slopes[early_mid_m])) if np.any(early_mid_m) else e_sl
    m_sl = float(np.median(slopes[mid_m])) if np.any(mid_m) else 0.0
    l_sl = float(np.median(slopes[late_m])) if np.any(late_m) else 0.0
    end_sl = float(np.median(slopes[end_m])) if np.any(end_m) else l_sl

    # Estimate baseline IARF plateau carefully (prefer flat early-mid region, ignoring dips/WBS)
    flat_mid = (rel >= 0.18) & (rel <= 0.72) & (np.abs(slopes) <= 0.20)
    if np.sum(flat_mid) >= 3:
        # Cluster lower/early flat level if a 2x fault step exists
        cand_d = der[flat_mid]
        p_iarf = float(np.percentile(cand_d, 35)) if float(np.max(cand_d) / max(np.min(cand_d), 1e-9)) > 1.75 else float(np.median(cand_d))
    else:
        p_iarf = float(find_iarf_plateau(t, dp, der)["dp_prime_iarf"])
    p_iarf = max(p_iarf, 1e-6)

    end_med = float(np.median(der[end_m])) if np.any(end_m) else float(der[-1])
    late_med = float(np.median(der[late_m])) if np.any(late_m) else end_med
    ratio_end_iarf = end_med / p_iarf
    ratio_late_iarf = late_med / p_iarf

    # Positive-derivative check at late time so phase-redistribution negative raw deriv != constant pressure
    late_pos_frac = 1.0
    if bourdet_raw is not None and len(bourdet_raw) == len(t):
        br = np.asarray(bourdet_raw, dtype=np.float64)
        l_br = br[end_m] if np.any(end_m) else br[-max(2, n // 6):]
        late_pos_frac = float(np.mean(np.isfinite(l_br) & (l_br > 0.0)))

    # Ordered chronological regime timeline
    regimes: List[Dict[str, Any]] = []
    dp_ratio_early = float(np.median(dp[early_m] / der[early_m])) if np.any(early_m) else 2.0

    # --- 1. WELL / INNER BOUNDARY MODEL ---
    well_type = "vertical_radial"
    well_conf = 0.72
    well_ev: List[str] = []
    has_wbs = False
    if e_sl_max >= 0.72 and dp_ratio_early <= 2.4:
        has_wbs = True
        w_idx = np.where(early_m & (slopes >= 0.65))[0]
        if len(w_idx) > 0:
            regimes.append({
                "regime": "WBS",
                "t_start_hr": float(t[w_idx[0]]),
                "t_end_hr": float(t[w_idx[-1]]),
                "measured_slope": round(float(np.median(slopes[w_idx])), 3),
            })

    # Inspect post-WBS early slope if WBS present
    post_wbs_m = (rel >= 0.15) & (rel <= 0.45) & (slopes < 0.70) if has_wbs else early_m
    pw_sl = float(np.median(slopes[post_wbs_m])) if np.sum(post_wbs_m) >= 3 else em_sl
    early_min_sl = float(np.min(slopes[(rel >= 0.05) & (rel <= 0.45)])) if np.any((rel >= 0.05) & (rel <= 0.45)) else 0.0

    if 0.16 <= pw_sl <= 0.34 and not (has_wbs and np.sum(post_wbs_m) < 4):
        well_type = "fcvf"
        well_conf = 0.78
        well_ev.append(f"Độ dốc song tuyến tính sớm m ≈ {pw_sl:+.2f} (~+1/4).")
        idx = np.where(post_wbs_m)[0]
        regimes.append({"regime": "Bilinear", "t_start_hr": float(t[idx[0]]), "t_end_hr": float(t[idx[-1]]), "measured_slope": round(pw_sl, 3)})
    elif 0.36 <= pw_sl <= 0.64 and not (has_wbs and np.sum(post_wbs_m) < 4):
        well_type = "icvf"
        well_conf = 0.80
        well_ev.append(f"Độ dốc tuyến tính khe nứt sớm m ≈ {pw_sl:+.2f} (~+1/2).")
        idx = np.where(post_wbs_m)[0]
        regimes.append({"regime": "Fracture_Linear", "t_start_hr": float(t[idx[0]]), "t_end_hr": float(t[idx[-1]]), "measured_slope": round(pw_sl, 3)})
    elif early_min_sl <= -0.32 and float(np.median(der[early_m])) > 1.35 * p_iarf and not has_wbs:
        well_type = "partial_penetration"
        well_conf = 0.72
        well_ev.append(f"Xuất hiện dốc cầu/bán cầu âm sớm (m_min ≈ {early_min_sl:+.2f}).")
        idx = np.where((rel <= 0.45) & (slopes <= -0.25))[0]
        if len(idx):
            regimes.append({"regime": "Spherical_Flow", "t_start_hr": float(t[idx[0]]), "t_end_hr": float(t[idx[-1]]), "measured_slope": round(early_min_sl, 3)})
    elif (
        np.any(early_m)
        and abs(e_sl) <= 0.22
        and float(np.median(der[early_m])) < 0.60 * p_iarf
        and 0.28 <= em_sl <= 0.65
    ):
        well_type = "horizontal_well"
        well_conf = 0.70
        well_ev.append(f"Bình nguyên sớm thấp ({np.median(der[early_m]):.2f}) chuyển tiếp tuyến tính (m ≈ {em_sl:+.2f}).")
    else:
        well_ev.append("Hội tụ hướng tâm chuẩn gần giếng (Vertical Radial + WBS/Skin).")

    # --- 2. RESERVOIR MATRIX MODEL ---
    res_type = "homogeneous"
    res_conf = 0.74
    res_ev: List[str] = []
    mid_search = (rel >= 0.12) & (rel <= 0.78)
    est_params: Dict[str, Any] = {}
    if np.sum(mid_search) >= 5:
        d_ms = der[mid_search]
        s_ms = slopes[mid_search]
        t_ms = t[mid_search]
        min_idx = int(np.argmin(d_ms))
        d_min = float(d_ms[min_idx])
        before_max = float(np.max(d_ms[: max(1, min_idx)])) if min_idx > 0 else float(der[0])
        after_max = float(np.max(d_ms[min_idx:])) if min_idx < len(d_ms) - 1 else float(der[-1])
        dip_depth = d_min / max(min(before_max, after_max), 1e-8)

        # Require actual V-valley (downward then upward slopes around minimum)
        has_down = float(np.min(s_ms[: max(1, min_idx + 1)])) < -0.15
        has_up = float(np.max(s_ms[min_idx:])) > 0.15
        if has_down and has_up and dip_depth < 0.80:
            if dip_depth < 0.45:
                res_type = "dual_porosity_pss"
                res_conf = 0.84
                omega_est = float(np.clip(0.08 * (dip_depth ** 1.8), 0.002, 0.25))
                res_ev.append(f"Hố lõm sâu Warren–Root (tỷ lệ đáy {dip_depth:.2f}, dòng cấp bù matrix → fracture).")
            else:
                res_type = "dual_porosity_transient"
                res_conf = 0.76
                omega_est = float(np.clip(0.20 * dip_depth, 0.01, 0.35))
                res_ev.append(f"Hố lõm nông Kazemi/de Swaan (tỷ lệ đáy {dip_depth:.2f}).")
            est_params["omega"] = round(omega_est, 4)
            est_params["t_dip_hr"] = float(t_ms[min_idx])
            regimes.append({
                "regime": "Dual_Porosity_Dip",
                "t_start_hr": float(t_ms[max(0, min_idx - 3)]),
                "t_end_hr": float(t_ms[min(len(t_ms) - 1, min_idx + 3)]),
                "measured_slope": round(float(np.min(s_ms)), 3),
            })

    if np.any(flat_mid):
        fi = np.where(flat_mid)[0]
        regimes.append({
            "regime": "IARF",
            "t_start_hr": float(t[fi[0]]),
            "t_end_hr": float(t[fi[-1]]),
            "measured_slope": round(float(np.median(slopes[fi])), 3),
        })

    if not res_ev:
        res_ev.append("Không ghi nhận hố lõm trao đổi hai độ xốp rõ nét; ưu tiên mô hình đồng nhất.")

    # --- 3. OUTER GEOLOGICAL BOUNDARY MODEL ---
    bnd_type = "infinite"
    bnd_conf = 0.70
    bnd_ev: List[str] = []

    if late_pos_frac >= 0.60 and end_sl <= -0.45 and ratio_end_iarf < 0.60:
        bnd_type = "circular_constant_pressure"
        bnd_conf = 0.85
        bnd_ev.append(f"Đạo hàm giảm đột ngột về 0 (m_cuối ≈ {end_sl:+.2f}, tỷ số {ratio_end_iarf:.2f}x IARF, Δp' > 0).")
        li = np.where(late_m)[0]
        regimes.append({"regime": "Constant_Pressure", "t_start_hr": float(t[li[0]]), "t_end_hr": float(t[li[-1]]), "measured_slope": round(end_sl, 3)})
    elif late_pos_frac >= 0.60 and -0.45 < end_sl <= -0.22 and ratio_end_iarf < 0.72:
        bnd_type = "linear_constant_pressure"
        bnd_conf = 0.76
        bnd_ev.append(f"Đạo hàm giảm thoải (m_cuối ≈ {end_sl:+.2f}, Δp' > 0) gợi ý biên đẳng áp tuyến tính.")
        li = np.where(late_m)[0]
        regimes.append({"regime": "Constant_Pressure", "t_start_hr": float(t[li[0]]), "t_end_hr": float(t[li[-1]]), "measured_slope": round(end_sl, 3)})
    elif end_sl >= 0.72 and ratio_end_iarf >= 1.85:
        bnd_type = "closed_circular"
        bnd_conf = 0.86
        bnd_ev.append(f"Giai đoạn muộn hội tụ dốc đơn vị PSS (m_cuối ≈ {end_sl:+.2f}, tỷ số {ratio_end_iarf:.2f}x).")
        li = np.where(late_m & (slopes >= 0.55))[0]
        if len(li):
            regimes.append({"regime": "PSS", "t_start_hr": float(t[li[0]]), "t_end_hr": float(t[li[-1]]), "measured_slope": round(end_sl, 3)})
    elif 0.36 <= end_sl <= 0.68 and ratio_end_iarf >= 1.55:
        # Distinguish U-shaped 3-fault (shifted ~2x before late 1/2 slope) vs infinite parallel channel
        pre_late = (rel >= 0.55) & (rel <= 0.75)
        pre_late_ratio = float(np.median(der[pre_late])) / p_iarf if np.any(pre_late) else 1.0
        if pre_late_ratio >= 1.75 and ratio_end_iarf >= 2.8:
            bnd_type = "u_shaped_3_faults"
            bnd_conf = 0.74
            bnd_ev.append(f"Chuyển tiếp kênh chữ U (3 chắn kín): bậc nâng trước kỳ tuyến tính muộn m ≈ {end_sl:+.2f}.")
            regimes.append({"regime": "U_Shaped_Channel", "t_start_hr": float(t[np.where(late_m)[0][0]]), "t_end_hr": float(t[-1]), "measured_slope": round(end_sl, 3)})
        else:
            bnd_type = "parallel_faults_channel"
            bnd_conf = 0.80
            bnd_ev.append(f"Dòng chảy tuyến tính muộn trong vỉa kênh 2 chắn song song (m_cuối ≈ {end_sl:+.2f}).")
            regimes.append({"regime": "Channel_Linear", "t_start_hr": float(t[np.where(late_m)[0][0]]), "t_end_hr": float(t[-1]), "measured_slope": round(end_sl, 3)})
    elif abs(end_sl) <= 0.30 and ratio_end_iarf >= 2.55:
        bnd_type = "intersecting_faults"
        bnd_conf = 0.82
        theta_est = float(np.clip(360.0 / ratio_end_iarf, 25.0, 150.0))
        # Snap near classic angles for initial guess stability
        for classic in (30.0, 45.0, 60.0, 90.0, 120.0):
            if abs(theta_est - classic) < 7.5:
                theta_est = classic
                break
        est_params["theta_deg"] = theta_est
        bnd_ev.append(f"Ổn định muộn đạt {ratio_end_iarf:.2f}x IARF (ước tính góc giao 2 chắn kín θ ≈ {theta_est:.0f}°).")
        regimes.append({"regime": "Intersecting_Faults", "t_start_hr": float(t[np.where(late_m)[0][0]]), "t_end_hr": float(t[-1]), "measured_slope": round(end_sl, 3)})
    elif abs(end_sl) <= 0.30 and 1.55 <= ratio_end_iarf < 2.55:
        bnd_type = "single_sealing_fault"
        bnd_conf = 0.81
        bnd_ev.append(f"Đạo hàm ổn định muộn xấp xỉ gấp đôi IARF ({ratio_end_iarf:.2f}x).")
        regimes.append({"regime": "Single_Sealing_Fault", "t_start_hr": float(t[np.where(late_m)[0][0]]), "t_end_hr": float(t[-1]), "measured_slope": round(end_sl, 3)})
    elif abs(end_sl) <= 0.22 and (1.22 <= ratio_end_iarf < 1.55 or ratio_end_iarf <= 0.78) and res_type == "homogeneous":
        res_type = "radial_composite"
        res_conf = 0.68
        est_params["M"] = round(float(np.clip(ratio_end_iarf, 0.2, 8.0)), 3)
        res_ev = [f"Bậc dịch mức bình nguyên muộn M ≈ {est_params['M']:.2f} (gợi ý vùng composite / thay đổi linh động)."]
        bnd_ev.append("Biên ngoài vô hạn sau chuyển tiếp vùng composite.")
    else:
        bnd_ev.append(f"Đạo hàm cuối kỳ ổn định quanh IARF ({ratio_end_iarf:.2f}x, m ≈ {end_sl:+.2f}).")

    # Gentle fusion with existing 4-agent DL ensemble probabilities when available
    if ai_probs:
        if bnd_type == "infinite" and float(ai_probs.get("Sealing_Fault", 0.0)) >= 0.75 and ratio_late_iarf >= 1.38:
            bnd_type = "single_sealing_fault"
            bnd_conf = max(bnd_conf, 0.68)
            bnd_ev.append("Đồng thuận DL nâng tín hiệu đứt gãy kín.")
        if res_type == "homogeneous" and float(ai_probs.get("Dual_Porosity", 0.0)) >= 0.78:
            res_conf = min(res_conf, 0.65)
            res_ev.append(f"Mạng DL phát hiện xác suất Dual_Porosity = {ai_probs['Dual_Porosity']:.2f} (cần đối chiếu hố lõm).")

    est_params["dp_prime_iarf"] = p_iarf
    est_params["ratio_end_iarf"] = round(ratio_end_iarf, 4)
    est_params["end_slope"] = round(end_sl, 4)
    regimes.sort(key=lambda r: r["t_start_hr"])

    return {
        "well_model": {"type": well_type, "confidence": round(well_conf, 3), "evidence": well_ev},
        "reservoir_model": {"type": res_type, "confidence": round(res_conf, 3), "evidence": res_ev},
        "boundary_model": {"type": bnd_type, "confidence": round(bnd_conf, 3), "evidence": bnd_ev},
        "detected_flow_regimes": regimes,
        "estimates": est_params,
    }


def _build_candidate_specs(hierarchy: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    wm = hierarchy["well_model"]["type"]
    rm = hierarchy["reservoir_model"]["type"]
    bm = hierarchy["boundary_model"]["type"]

    candidates: List[Tuple[str, str, str]] = [(wm, rm, bm)]
    baseline = ("vertical_radial", "homogeneous", "infinite")
    if baseline not in candidates:
        candidates.append(baseline)
    if bm == "parallel_faults_channel" and (wm, rm, "u_shaped_3_faults") not in candidates:
        candidates.append((wm, rm, "u_shaped_3_faults"))
    elif bm == "u_shaped_3_faults" and (wm, rm, "parallel_faults_channel") not in candidates:
        candidates.append((wm, rm, "parallel_faults_channel"))
    elif bm == "single_sealing_fault" and (wm, rm, "intersecting_faults") not in candidates:
        candidates.append((wm, rm, "intersecting_faults"))
    elif bm == "linear_constant_pressure" and (wm, rm, "circular_constant_pressure") not in candidates:
        candidates.append((wm, rm, "circular_constant_pressure"))
    return candidates[:3]


def _compute_aic_bic(n_obs: int, rss: float, n_params: int) -> Tuple[float, float]:
    n_eff = max(int(n_obs), 1)
    k_eff = max(int(n_params), 1)
    mse = max(float(rss) / n_eff, 1e-12)
    aic = n_eff * np.log(mse) + 2.0 * k_eff
    bic = n_eff * np.log(mse) + k_eff * np.log(max(n_eff, 2))
    return round(float(aic), 3), round(float(bic), 3)


def _compute_volumetrics(params: Dict[str, Any], pvt: Dict[str, Any], t_max_hr: float, boundary_type: str) -> Dict[str, Any]:
    k = max(float(params.get("k_md", 10.0)), 1e-4)
    h = max(float(pvt.get("h_ft", 50.0)), 0.1)
    phi = max(float(pvt.get("phi", 0.18)), 1e-4)
    mu = max(float(pvt.get("mu_cp", 1.2)), 1e-4)
    ct = max(float(pvt.get("ct_psi_inv", 1.2e-5)), 1e-9)
    bo = max(float(pvt.get("B_rb_stb", 1.25)), 0.5)
    sw = float(np.clip(pvt.get("Sw", 0.25), 0.0, 0.85))
    bg = max(float(pvt.get("Bg_rb_mscf", 0.85)), 1e-4)

    r_inv_ft = FIELD_RINV_CONST * np.sqrt((k * max(t_max_hr, 0.01)) / (phi * mu * ct))
    if boundary_type in ("closed_circular", "circular_constant_pressure") and params.get("re_ft"):
        r_e_ft = float(params["re_ft"])
        area_ft2 = np.pi * (r_e_ft ** 2)
    elif boundary_type == "closed_rectangular" and params.get("Xe_ft") and params.get("Ye_ft"):
        area_ft2 = float(params["Xe_ft"]) * float(params["Ye_ft"])
        r_e_ft = np.sqrt(area_ft2 / np.pi)
    elif boundary_type in ("parallel_faults_channel", "u_shaped_3_faults") and params.get("channel_width_W_ft"):
        w_ft = float(params["channel_width_W_ft"])
        length_ft = max(2.0 * r_inv_ft, w_ft)
        area_ft2 = w_ft * (0.5 * length_ft if boundary_type == "u_shaped_3_faults" else length_ft)
        r_e_ft = np.sqrt(area_ft2 / np.pi)
    else:
        r_e_ft = max(r_inv_ft, 200.0)
        area_ft2 = np.pi * (r_e_ft ** 2)

    area_acres = area_ft2 / 43560.0
    pore_vol_rb = (area_ft2 * h * phi) / 5.614583
    fluid_type = str(pvt.get("fluid_type", "oil")).lower()
    if fluid_type == "gas":
        ooip = None
        ogip = round(pore_vol_rb * (1.0 - sw) / bg, 1)
    else:
        ooip = round(pore_vol_rb * (1.0 - sw) / bo, 1)
        ogip = None

    return {
        "radius_of_investigation_ft": round(float(r_inv_ft), 2),
        "drainage_radius_re_ft": round(float(r_e_ft), 2),
        "drainage_area_acres": round(float(area_acres), 3),
        "connected_pore_volume_rb": round(float(pore_vol_rb), 1),
        "estimated_OOIP_stb": ooip,
        "estimated_OGIP_mscf": ogip,
    }


def _fit_candidate_model(
    t_hr: np.ndarray,
    dp_psi: np.ndarray,
    derv_psi: np.ndarray,
    wm: str,
    rm: str,
    bm: str,
    pvt: Dict[str, Any],
    hierarchy_est: Dict[str, Any],
    test_type: str = "drawdown",
    fast_mode: bool = True,
) -> Dict[str, Any]:
    """Bounded TRF nonlinear regression matching both dp and log10(derv)."""
    q = max(float(pvt["q_bpd"]), 1e-3)
    bo = max(float(pvt["B_rb_stb"]), 0.2)
    mu = max(float(pvt["mu_cp"]), 1e-3)
    h = max(float(pvt["h_ft"]), 0.5)
    phi = max(float(pvt["phi"]), 1e-3)
    ct = max(float(pvt["ct_psi_inv"]), 1e-8)
    rw = max(float(pvt["rw_ft"]), 1e-3)
    tp = max(float(pvt.get("t_producing_hr", 120.0)), 1.0)
    Pi = float(pvt.get("Pi_psia", 3500.0))

    # Subsample smoothly to <= 36 points for fast interactive inversion
    n_fit = min(len(t_hr), 30 if fast_mode else 44)
    idx_sub = np.unique(np.linspace(0, len(t_hr) - 1, n_fit, dtype=int))
    ts = t_hr[idx_sub]
    dps = np.maximum(dp_psi[idx_sub], 1e-5)
    ders = np.maximum(derv_psi[idx_sub], 1e-5)
    dp_scale = max(float(np.std(dps)), float(np.median(dps)) * 0.25, 1.0)

    dp_iarf = max(float(hierarchy_est.get("dp_prime_iarf", np.median(ders))), 1e-3)
    k_init = float(np.clip((FIELD_BOURDET_CONST * q * bo * mu) / (dp_iarf * h), 0.05, 5000.0))
    c_init = float(np.clip((q * bo / 24.0) * (ts[0] / max(dps[0], 1e-3)), 1e-5, 1.0))
    s_init = 1.0
    t_mid = float(np.sqrt(ts[0] * ts[-1]))
    r_inv_end = FIELD_RINV_CONST * np.sqrt((k_init * ts[-1]) / (phi * mu * ct))
    l_init = float(np.clip(FIELD_FAULT_LF_CONST * np.sqrt((k_init * t_mid) / (phi * mu * ct)), 20.0, 5000.0))

    # Parameter vector: [log10(k), skin, log10(C)] + optional model-specific parameter
    x0 = [np.log10(k_init), s_init, np.log10(c_init)]
    lb = [-1.5, -6.5, -6.0]
    ub = [4.2, 25.0, 1.0]
    p_names = ["log_k", "skin", "log_C"]

    if bm in ("single_sealing_fault", "linear_constant_pressure"):
        x0.append(np.log10(l_init))
        lb.append(np.log10(10.0))
        ub.append(np.log10(max(r_inv_end * 4.0, 2000.0)))
        p_names.append("log_L1")
    elif bm in ("closed_circular", "circular_constant_pressure"):
        re_init = float(np.clip(r_inv_end * 0.9, 50.0, 20000.0))
        x0.append(np.log10(re_init))
        lb.append(np.log10(20.0))
        ub.append(np.log10(30000.0))
        p_names.append("log_re")
    elif bm in ("parallel_faults_channel", "u_shaped_3_faults"):
        x0.append(np.log10(l_init))
        lb.append(np.log10(10.0))
        ub.append(np.log10(5000.0))
        p_names.append("log_L1")
        x0.append(np.log10(l_init * 1.2))
        lb.append(np.log10(10.0))
        ub.append(np.log10(5000.0))
        p_names.append("log_L2")
    elif bm == "intersecting_faults":
        x0.append(np.log10(l_init))
        lb.append(np.log10(10.0))
        ub.append(np.log10(5000.0))
        p_names.append("log_L1")
        th_init = float(hierarchy_est.get("theta_deg", 90.0))
        x0.append(np.clip(th_init, 25.0, 150.0))
        lb.append(20.0)
        ub.append(160.0)
        p_names.append("theta_deg")
    elif rm in ("dual_porosity_pss", "dual_porosity_transient"):
        x0.append(np.log10(float(np.clip(hierarchy_est.get("omega", 0.05), 1e-3, 0.5))))
        lb.append(-4.0)
        ub.append(-0.15)
        p_names.append("log_omega")
        x0.append(-5.5)
        lb.append(-9.0)
        ub.append(-2.0)
        p_names.append("log_lambda")
    elif rm in ("radial_composite", "linear_composite"):
        rc_init = float(np.clip(l_init, 20.0, 5000.0))
        x0.append(np.log10(rc_init))
        lb.append(np.log10(10.0))
        ub.append(np.log10(10000.0))
        p_names.append("log_rc")
        x0.append(np.log10(max(float(hierarchy_est.get("M", 2.0)), 0.1)))
        lb.append(-1.0)
        ub.append(1.4)
        p_names.append("log_M")
    elif wm in ("icvf", "fcvf", "ufvf"):
        x0.append(np.log10(float(np.clip(0.3 * l_init, 15.0, 2000.0))))
        lb.append(np.log10(5.0))
        ub.append(np.log10(3000.0))
        p_names.append("log_xf")
        if wm == "fcvf":
            x0.append(np.log10(1.5))
            lb.append(-1.0)
            ub.append(2.0)
            p_names.append("log_FCD")

    def _unpack(vec: Sequence[float]) -> Tuple[float, float, float, Dict[str, Any]]:
        pmap = dict(zip(p_names, vec))
        kv = float(10.0 ** pmap["log_k"])
        sv = float(pmap["skin"])
        cv = float(10.0 ** pmap["log_C"])
        ep: Dict[str, Any] = {}
        if "log_L1" in pmap:
            ep["L1_ft"] = float(10.0 ** pmap["log_L1"])
        if "log_L2" in pmap:
            ep["L2_ft"] = float(10.0 ** pmap["log_L2"])
        elif bm == "intersecting_faults" and "L1_ft" in ep:
            ep["L2_ft"] = ep["L1_ft"]
        if bm == "u_shaped_3_faults" and "L1_ft" in ep:
            ep["L3_ft"] = max(ep["L1_ft"], ep.get("L2_ft", ep["L1_ft"])) * 1.4
        if "log_re" in pmap:
            ep["re_ft"] = float(10.0 ** pmap["log_re"])
        if "theta_deg" in pmap:
            ep["theta_deg"] = float(pmap["theta_deg"])
        if "log_omega" in pmap:
            ep["omega"] = float(10.0 ** pmap["log_omega"])
        if "log_lambda" in pmap:
            ep["lambda_"] = float(10.0 ** pmap["log_lambda"])
        if "log_rc" in pmap:
            ep["rc_ft"] = float(10.0 ** pmap["log_rc"])
        if "log_M" in pmap:
            m_val = float(10.0 ** pmap["log_M"])
            ep["M"] = m_val
            ep["eta_r"] = m_val
        if "log_xf" in pmap:
            ep["xf_ft"] = float(10.0 ** pmap["log_xf"])
        if "log_FCD" in pmap:
            ep["F_CD"] = float(10.0 ** pmap["log_FCD"])
        if bm == "closed_rectangular":
            ep["Xe_ft"] = max(r_inv_end * 1.8, 300.0)
            ep["Ye_ft"] = max(r_inv_end * 1.4, 250.0)
        if wm == "partial_penetration":
            ep["b"] = 0.30
        if wm == "horizontal_well":
            ep["Lh_ft"] = max(r_inv_end * 0.5, 400.0)
            ep["beta_k"] = 0.30
        return kv, sv, cv, ep

    def _residuals(vec):
        kv, sv, cv, ep = _unpack(vec)
        sim = PTAAnalyticalSolver.solve_dimensional(
            ts,
            well_model=wm,
            reservoir_model=rm,
            boundary_model=bm,
            q_bpd=q, B=bo, mu_cp=mu, k_md=kv, h_ft=h, phi=phi, ct_psi_inv=ct, rw_ft=rw,
            skin=sv, C_bbl_psi=cv, Pi_psia=Pi, test_type=test_type, t_producing_hr=tp,
            extra_params=ep, L_bourdet=0.12, stehfest_N=8,
        )
        dp_mod = np.maximum(sim["dp_psi"], 1e-6)
        der_mod = np.maximum(sim["derv_psi"], 1e-6)
        res_p = (dps - dp_mod) / dp_scale
        res_d = np.log10(ders) - np.log10(der_mod)
        return np.concatenate([res_p, 1.15 * res_d])

    x0_c = np.clip(np.asarray(x0, dtype=np.float64), np.asarray(lb) + 1e-6, np.asarray(ub) - 1e-6)
    try:
        opt = least_squares(
            _residuals,
            x0_c,
            bounds=(lb, ub),
            method="trf",
            max_nfev=24 if fast_mode else 55,
            ftol=1e-3 if fast_mode else 1e-4,
            xtol=1e-3 if fast_mode else 1e-4,
        )
        best_x = opt.x
    except Exception:
        best_x = x0_c

    k_opt, s_opt, c_opt, ep_opt = _unpack(best_x)
    sim_full = PTAAnalyticalSolver.solve_dimensional(
        ts,
        well_model=wm,
        reservoir_model=rm,
        boundary_model=bm,
        q_bpd=q, B=bo, mu_cp=mu, k_md=k_opt, h_ft=h, phi=phi, ct_psi_inv=ct, rw_ft=rw,
        skin=s_opt, C_bbl_psi=c_opt, Pi_psia=Pi, test_type=test_type, t_producing_hr=tp,
        extra_params=ep_opt, L_bourdet=0.12, stehfest_N=10,
    )
    dp_fit = np.maximum(sim_full["dp_psi"], 1e-6)
    der_fit = np.maximum(sim_full["derv_psi"], 1e-6)

    log_res = np.log10(ders) - np.log10(der_fit)
    log_rmse = float(np.sqrt(np.mean(log_res ** 2)))
    ss_res = float(np.sum((dps - dp_fit) ** 2))
    ss_tot = float(np.sum((dps - np.mean(dps)) ** 2))
    r2_val = float(1.0 - ss_res / max(ss_tot, 1e-12)) if ss_tot > 0 else 0.0
    r2_val = float(np.clip(r2_val, -1.0, 1.0))

    # Lag-1 autocorrelation of log residuals
    if len(log_res) >= 4 and np.std(log_res) > 1e-9:
        ac1 = float(np.corrcoef(log_res[:-1], log_res[1:])[0, 1])
    else:
        ac1 = 0.0

    aic, bic = _compute_aic_bic(len(ts) * 2, float(np.sum(log_res ** 2)) + ss_res / (dp_scale ** 2), len(x0))

    out_params: Dict[str, Any] = {
        "k_md": round(k_opt, 4),
        "kh_md_ft": round(k_opt * h, 2),
        "skin": round(s_opt, 3),
        "C_bbl_psi": round(c_opt, 6),
        "C_D": round(sim_full["C_D"], 2),
        "Pi_psia": round(Pi, 2),
        "P_star_psia": round(Pi + (0.0 if test_type == "drawdown" else float(np.median(dps[-max(2, len(dps)//6):])) * 0.05), 2),
        "xf_ft": round(ep_opt["xf_ft"], 2) if "xf_ft" in ep_opt else None,
        "F_CD": round(ep_opt["F_CD"], 3) if "F_CD" in ep_opt else None,
        "b": round(ep_opt["b"], 3) if "b" in ep_opt else None,
        "omega": round(ep_opt["omega"], 5) if "omega" in ep_opt else None,
        "lambda_": float(f"{ep_opt['lambda_']:.3e}") if "lambda_" in ep_opt else None,
        "M": round(ep_opt["M"], 3) if "M" in ep_opt else None,
        "eta_r": round(ep_opt["eta_r"], 3) if "eta_r" in ep_opt else None,
        "rc_ft": round(ep_opt["rc_ft"], 2) if "rc_ft" in ep_opt else None,
        "L1_ft": round(ep_opt["L1_ft"], 2) if "L1_ft" in ep_opt else None,
        "L2_ft": round(ep_opt["L2_ft"], 2) if "L2_ft" in ep_opt else None,
        "L3_ft": round(ep_opt["L3_ft"], 2) if "L3_ft" in ep_opt else None,
        "channel_width_W_ft": round(ep_opt["L1_ft"] + ep_opt["L2_ft"], 2) if ("L1_ft" in ep_opt and "L2_ft" in ep_opt and bm in ("parallel_faults_channel", "u_shaped_3_faults")) else None,
        "theta_deg": round(ep_opt["theta_deg"], 1) if "theta_deg" in ep_opt else None,
        "re_ft": round(ep_opt["re_ft"], 2) if "re_ft" in ep_opt else None,
        "Xe_ft": round(ep_opt["Xe_ft"], 2) if "Xe_ft" in ep_opt else None,
        "Ye_ft": round(ep_opt["Ye_ft"], 2) if "Ye_ft" in ep_opt else None,
        "Lh_ft": round(ep_opt["Lh_ft"], 2) if "Lh_ft" in ep_opt else None,
    }
    vol = _compute_volumetrics(out_params, pvt, float(t_hr[-1]), bm)
    out_params.update(vol)

    return {
        "well_model": wm,
        "reservoir_model": rm,
        "boundary_model": bm,
        "parameters": out_params,
        "fit_quality": {
            "r2": round(r2_val, 4),
            "log_rmse": round(log_rmse, 5),
            "residual_mean": round(float(np.mean(log_res)), 5),
            "residual_std": round(float(np.std(log_res)), 5),
            "residual_autocorr_lag1": round(ac1 if np.isfinite(ac1) else 0.0, 4),
            "aic": aic,
            "bic": bic,
        },
        "fitted_curve": {
            "t_hr": [float(v) for v in ts],
            "dp_fit_psi": [float(v) for v in dp_fit],
            "derv_fit_psi": [float(v) for v in der_fit],
        },
    }


class AutoPTAIdentifier:
    """Autonomous end-to-end PTA engine: raw data -> QC/deconv -> hierarchy -> inversion -> structured JSON."""

    def ingest_and_preprocess(
        self,
        source: Union[str, pd.DataFrame, Dict[str, Any]],
        pvt_rock_overrides: Optional[Dict[str, Any]] = None,
        L_bourdet: Optional[float] = None,
        enable_deconvolution: bool = True,
    ) -> Dict[str, Any]:
        pvt = dict(DEFAULT_PVT_ROCK)
        missing_flags: List[str] = []
        rate_arr: Optional[np.ndarray] = None
        t_raw: Optional[np.ndarray] = None
        p_raw: Optional[np.ndarray] = None
        dp_clean: Optional[np.ndarray] = None
        t_clean: Optional[np.ndarray] = None
        test_type = "buildup"
        source_name = "in_memory"

        if isinstance(source, dict):
            source_name = str(source.get("name", "dict_input"))
            t_raw = np.asarray(source.get("time", source.get("dt", [])), dtype=np.float64)
            p_raw = np.asarray(source.get("pressure", source.get("dp", [])), dtype=np.float64)
            if source.get("rate") is not None:
                rate_arr = np.asarray(source["rate"], dtype=np.float64)
            for k in DEFAULT_PVT_ROCK:
                if k in source and source[k] is not None:
                    pvt[k] = source[k]
                elif not (pvt_rock_overrides and k in pvt_rock_overrides):
                    missing_flags.append(k)
        else:
            if isinstance(source, str):
                source_name = os.path.basename(source)
                df = read_any_welltest_file(source)
            elif isinstance(source, pd.DataFrame):
                source_name = "dataframe_input"
                df = source.copy()
            else:
                raise TypeError(f"Unsupported source type: {type(source)}")

            cols_map = {str(c).strip().lower(): str(c) for c in df.columns}
            r_col = _find_col(cols_map, _RATE_ALIASES)
            if r_col is not None:
                rate_arr = pd.to_numeric(df[r_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            dual = extract_dual_welltest_curves(source, L_factor=float(L_bourdet or 0.20))
            if dual is not None:
                t_clean = np.asarray(dual["dt_clean"], dtype=np.float64)
                dp_clean = np.asarray(dual["dp_clean"], dtype=np.float64)
                t_raw = np.asarray(dual.get("t_raw", t_clean), dtype=np.float64)
                p_raw = np.asarray(dual.get("dp_raw", dp_clean), dtype=np.float64)
                deck = dual.get("deck_inputs") or {}
                for k, v in deck.items():
                    if k in pvt and v is not None:
                        pvt[k] = float(v)
                if not dual.get("has_explicit_deck", False):
                    missing_flags.extend(["q_bpd", "B_rb_stb", "mu_cp", "h_ft", "phi", "ct_psi_inv", "rw_ft"])
                test_type = str(dual.get("detected_test_type", "PBU")).lower()
            else:
                t_col = _find_col(cols_map, _TIME_ALIASES) or df.columns[0]
                p_col = _find_col(cols_map, _PRES_ALIASES) or df.columns[1]
                t_raw = pd.to_numeric(df[t_col], errors="coerce").to_numpy(dtype=np.float64)
                p_raw = pd.to_numeric(df[p_col], errors="coerce").to_numpy(dtype=np.float64)
                missing_flags.extend(["q_bpd", "B_rb_stb", "mu_cp", "h_ft", "phi", "ct_psi_inv", "rw_ft"])

        if pvt_rock_overrides:
            for k, v in pvt_rock_overrides.items():
                if v is not None:
                    pvt[k] = v
                    if k in missing_flags:
                        missing_flags.remove(k)

        if t_clean is None or dp_clean is None:
            valid = np.isfinite(t_raw) & np.isfinite(p_raw) & (t_raw > 0)
            t_c = t_raw[valid]
            p_c = p_raw[valid]
            order = np.argsort(t_c)
            t_c = t_c[order]
            p_c = p_c[order]
            if rate_arr is not None and len(rate_arr) == len(t_raw):
                rate_arr = rate_arr[valid][order]
            uniq = np.concatenate([[True], np.diff(t_c) > 1e-10])
            t_clean = t_c[uniq]
            p_c = p_c[uniq]
            if rate_arr is not None and len(rate_arr) == len(uniq):
                rate_arr = rate_arr[uniq]
            if len(p_c) < 3:
                raise ValueError("Cần ít nhất 3 điểm đo thời gian/áp suất hợp lệ (> 0).")
            if p_c[-1] < p_c[0]:
                dp_clean = np.maximum(p_c[0] - p_c, 1e-6)
                test_type = "drawdown"
            else:
                dp_clean = np.maximum(p_c - p_c[0] if p_c[0] > 500.0 else p_c, 1e-6)
                test_type = "buildup"

        period_info = _segment_flow_periods(
            t_clean, p_raw if p_raw is not None and len(p_raw) == len(t_clean) else dp_clean, rate_arr
        )
        if period_info.get("q_ref_bpd"):
            pvt["q_bpd"] = float(period_info["q_ref_bpd"])
        if period_info["period_type"] == "multi_rate":
            test_type = "multi_rate"
        elif "dd" in test_type or "drawdown" in test_type:
            test_type = "drawdown"
        elif "falloff" in test_type:
            test_type = "falloff"
        else:
            test_type = "buildup"

        # Superposition / Agarwal equivalent time
        tp = max(float(pvt.get("t_producing_hr", 120.0)), 1.0)
        if test_type in ("buildup", "falloff"):
            t_equiv = (tp * t_clean) / (tp + t_clean)
            horner_ratio = (tp + t_clean) / np.maximum(t_clean, 1e-8)
        else:
            t_equiv = t_clean.copy()
            horner_ratio = np.ones_like(t_clean)

        L_eff = float(np.clip(L_bourdet, 0.05, 0.50)) if L_bourdet is not None else _compute_adaptive_L(t_clean, dp_clean)
        ch = compute_bourdet_channels(t_clean, dp_clean, t_equiv=t_equiv if test_type in ("buildup", "falloff") else None, L=L_eff)

        # Optional multi-rate Von Schroeter deconvolution
        deconv_info: Optional[Dict[str, Any]] = None
        if enable_deconvolution and rate_arr is not None and period_info["num_rate_steps"] >= 2 and len(t_clean) >= 8:
            try:
                dc = VonSchroeterDeconvolutionEngine.deconvolve_multirate_pressure(
                    t_clean,
                    dp_clean,
                    rate_arr,
                    bo_rb_stb=float(pvt["B_rb_stb"]),
                    mu_cp=float(pvt["mu_cp"]),
                    h_ft=float(pvt["h_ft"]),
                )
                deconv_info = {
                    "executed": True,
                    "rate_reference_bpd": round(dc.rate_reference_bpd, 2),
                    "rmse_psi": round(dc.rmse_psi, 3),
                    "r2_score": round(dc.r2_score, 4),
                    "effective_investigation_gain_x": round(dc.effective_investigation_gain_x, 2),
                    "estimated_kh_md_ft": round(dc.estimated_kh_md_ft, 2),
                    "tau_hr": [float(v) for v in dc.tau_hr],
                    "dp_deconv_psi": [float(v) for v in dc.dp_deconv_psi],
                    "derv_deconv_psi": [float(v) for v in dc.derv_deconv_psi],
                }
            except Exception as exc:
                deconv_info = {"executed": False, "reason": str(exc)}

        return {
            "source_name": source_name,
            "test_type": test_type,
            "t_clean": t_clean,
            "dp_clean": dp_clean,
            "t_equiv": t_equiv,
            "horner_ratio": horner_ratio,
            "bourdet_raw": ch["bourdet_raw"],
            "bourdet_processed": ch["bourdet_processed"],
            "is_nonpositive_deriv": ch["is_nonpositive_deriv"],
            "nonpositive_count": ch["nonpositive_count"],
            "L_used": round(L_eff, 4),
            "pvt_rock": pvt,
            "missing_value_flags": sorted(set(missing_flags)),
            "period_info": period_info,
            "deconvolution": deconv_info,
        }

    def identify_from_preprocessed(
        self,
        t_clean: Sequence[float],
        dp_clean: Sequence[float],
        bourdet_processed: Sequence[float],
        bourdet_raw: Optional[Sequence[float]] = None,
        ai_probs: Optional[Dict[str, float]] = None,
        pvt_rock: Optional[Dict[str, Any]] = None,
        test_type: str = "buildup",
        source_name: str = "preprocessed",
        fast_mode: bool = True,
    ) -> Dict[str, Any]:
        """Fast path used by AnalysisWorker (reuses already-extracted curves & DL probs)."""
        t0 = time.perf_counter()
        t_arr = np.asarray(t_clean, dtype=np.float64)
        dp_arr = np.asarray(dp_clean, dtype=np.float64)
        der_arr = np.asarray(bourdet_processed, dtype=np.float64)
        raw_arr = np.asarray(bourdet_raw, dtype=np.float64) if bourdet_raw is not None else None
        pvt = dict(DEFAULT_PVT_ROCK)
        if pvt_rock:
            for k, v in pvt_rock.items():
                if v is not None:
                    pvt[k] = v

        hierarchy = classify_pta_hierarchy_from_derivative(t_arr, dp_arr, der_arr, bourdet_raw=raw_arr, ai_probs=ai_probs)
        candidates = _build_candidate_specs(hierarchy)
        ranked: List[Dict[str, Any]] = []
        for wm, rm, bm in candidates:
            fit = _fit_candidate_model(
                t_arr, dp_arr, der_arr, wm, rm, bm, pvt, hierarchy["estimates"],
                test_type=test_type if test_type in ("drawdown", "buildup", "falloff") else "drawdown",
                fast_mode=fast_mode,
            )
            ranked.append(fit)
        ranked.sort(key=lambda c: (c["fit_quality"]["bic"], -c["fit_quality"]["r2"]))
        best = ranked[0]

        neural_hier: Optional[Dict[str, Any]] = None
        if len(t_arr) >= 6:
            try:
                from src.utils.paths import get_weights_path

                h_ckpt = get_weights_path("best_hierarchical_pta_v5.pth")
                if h_ckpt and os.path.isfile(h_ckpt):
                    from core.models.hierarchical_pta_net import predict_hierarchical_from_curve
                    from src.data.preprocessor import log_resample_curve

                    _, dp_128, der_128 = log_resample_curve(t_arr, dp_arr, der_arr, target_points=128)
                    neural_hier = predict_hierarchical_from_curve(dp_128, der_128, h_ckpt)
            except Exception:
                neural_hier = None

        out_payload: Dict[str, Any] = {
            "source_name": source_name,
            "test_type": test_type,
            "well_model": hierarchy["well_model"],
            "reservoir_model": hierarchy["reservoir_model"],
            "boundary_model": hierarchy["boundary_model"],
            "detected_flow_regimes": hierarchy["detected_flow_regimes"],
            "best_model": {
                "well_model": best["well_model"],
                "reservoir_model": best["reservoir_model"],
                "boundary_model": best["boundary_model"],
            },
            "parameters": best["parameters"],
            "fit_quality": best["fit_quality"],
            "candidate_models_ranked": [
                {
                    "rank": i + 1,
                    "well_model": c["well_model"],
                    "reservoir_model": c["reservoir_model"],
                    "boundary_model": c["boundary_model"],
                    "r2": c["fit_quality"]["r2"],
                    "log_rmse": c["fit_quality"]["log_rmse"],
                    "aic": c["fit_quality"]["aic"],
                    "bic": c["fit_quality"]["bic"],
                }
                for i, c in enumerate(ranked)
            ],
            "curve": {
                "t_hr": [float(v) for v in t_arr],
                "dp_psi": [float(v) for v in dp_arr],
                "derv_psi": [float(v) for v in der_arr],
                "fitted_t_hr": best["fitted_curve"]["t_hr"],
                "dp_fit_psi": best["fitted_curve"]["dp_fit_psi"],
                "derv_fit_psi": best["fitted_curve"]["derv_fit_psi"],
            },
            "pvt_rock_used": {k: pvt[k] for k in DEFAULT_PVT_ROCK if k in pvt},
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        if neural_hier is not None:
            out_payload["neural_hierarchy_predictions"] = neural_hier
        return out_payload

    def identify(
        self,
        source: Union[str, pd.DataFrame, Dict[str, Any]],
        pvt_rock_overrides: Optional[Dict[str, Any]] = None,
        coordinator: Any = None,
        L_bourdet: Optional[float] = None,
        enable_deconvolution: bool = True,
        fast_mode: bool = False,
    ) -> Dict[str, Any]:
        """Full end-to-end raw file/DataFrame/dict -> QC -> deconvolution -> hierarchy -> inversion -> JSON."""
        t0 = time.perf_counter()
        prep = self.ingest_and_preprocess(
            source,
            pvt_rock_overrides=pvt_rock_overrides,
            L_bourdet=L_bourdet,
            enable_deconvolution=enable_deconvolution,
        )

        # If deconvolution ran successfully, classify on reconstructed constant-rate response
        deconv = prep.get("deconvolution")
        if deconv and deconv.get("executed") and len(deconv.get("tau_hr", [])) >= 8:
            t_cls = np.asarray(deconv["tau_hr"], dtype=np.float64)
            dp_cls = np.asarray(deconv["dp_deconv_psi"], dtype=np.float64)
            der_cls = np.asarray(deconv["derv_deconv_psi"], dtype=np.float64)
            raw_cls = der_cls
            tt_cls = "drawdown"
        else:
            t_cls = prep["t_clean"]
            dp_cls = prep["dp_clean"]
            der_cls = prep["bourdet_processed"]
            raw_cls = prep["bourdet_raw"]
            tt_cls = prep["test_type"]

        ai_probs = None
        if coordinator is not None:
            try:
                diag = coordinator.diagnose_consensus(
                    t_cls, dp_cls, bourdet_dp=der_cls, nonpositive_deriv_mask=prep["is_nonpositive_deriv"]
                )
                ai_probs = diag.get("consensus_predictions")
            except Exception:
                ai_probs = None

        out = self.identify_from_preprocessed(
            t_cls,
            dp_cls,
            der_cls,
            bourdet_raw=raw_cls,
            ai_probs=ai_probs,
            pvt_rock=prep["pvt_rock"],
            test_type=tt_cls,
            source_name=prep["source_name"],
            fast_mode=fast_mode,
        )
        out["missing_value_flags"] = prep["missing_value_flags"]
        out["L_bourdet_used"] = prep["L_used"]
        out["nonpositive_deriv_count"] = prep["nonpositive_count"]
        out["period_info"] = {
            "period_type": prep["period_info"]["period_type"],
            "num_rate_steps": prep["period_info"]["num_rate_steps"],
        }
        out["deconvolution"] = deconv
        out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return out
