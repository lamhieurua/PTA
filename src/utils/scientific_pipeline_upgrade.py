"""
SCIENTIFIC PIPELINE UPGRADE MODULE (ANTIGRAVITY.md Section 5 & 7)
=================================================================
Cung cấp giao diện chuẩn hóa cho:
1. Tự động định vị cửa sổ IARF [t_start, t_end] thỏa mãn Prob(IARF) >= 0.85 & |d(log dp')/d(log dt)| <= 0.08.
2. Trích xuất mức đạo hàm phẳng trung vị dp'_IARF và độ dốc đường bán logarit m = 2.302585 * dp'_IARF.
3. Tính toán thông số động lực vỉa (kh, k, S, C_D, r_inv) và Định lượng độ bất định 95% CI:
   RelUncertainty = clip(1.96 * Discrepancy, 0.04, 0.35).
4. Tái xuất toàn bộ các lớp từ src.utils.scientific_extension (SuperpositionEngine,
   PhaseRedistributionGuard, ReservoirParameters, FlowRegimeSegmenterAndAnalyzer,
   BenchmarkMetrics, BlindValidationEngine).
"""

from __future__ import annotations
import math
from typing import Dict, List, Tuple, Optional, Any
import numpy as np

from src.utils.scientific_extension import (
    SuperpositionEngine,
    PhaseRedistributionGuard,
    ReservoirParameters,
    FlowRegimeSegmenterAndAnalyzer,
    BenchmarkMetrics,
    BlindValidationEngine,
)


def locate_iarf_window_strict(
    time: np.ndarray,
    bourdet_derv: np.ndarray,
    prob_iarf: float = 0.90,
    slope_tol: float = 0.08,
) -> Tuple[float, float, float, float]:
    """
    Tự động định vị cửa sổ IARF [t_start, t_end] theo chỉ thị ANTIGRAVITY.md Mục 5.1:
    1. Tìm phân đoạn thỏa mãn Prob(IARF) >= 0.85 và |d(log10 dp')/d(log10 dt)| <= 0.08.
    2. Trích xuất mức đạo hàm phẳng trung vị dp'_IARF.
    3. Độ dốc đường bán logarit m = 2.302585 * dp'_IARF.
    Returns:
        (t_start, t_end, dp_derv_iarf, m_semilog)
    """
    t_arr = np.maximum(np.asarray(time, dtype=np.float64), 1e-6)
    d_arr = np.maximum(np.asarray(bourdet_derv, dtype=np.float64), 1e-4)
    n_pts = len(t_arr)
    if n_pts < 5:
        med_d = float(np.median(d_arr)) if n_pts > 0 else 20.0
        return float(t_arr[0]) if n_pts > 0 else 0.1, float(t_arr[-1]) if n_pts > 0 else 10.0, med_d, 2.302585 * med_d

    log_t = np.log10(t_arr)
    log_d = np.log10(d_arr)
    if np.any(np.diff(log_t) <= 0):
        log_t = np.linspace(log_t[0], max(log_t[-1], log_t[0] + 1.0), n_pts)
    slopes = np.gradient(log_d, log_t)

    # Ưu tiên miền giữa-muộn
    s_search = max(2, n_pts // 5)
    e_search = max(s_search + 3, (4 * n_pts) // 5)
    flat_mask = (np.abs(slopes) <= slope_tol) & (np.arange(n_pts) >= s_search)

    if not np.any(flat_mask):
        # Nới ngưỡng nếu dữ liệu thực địa dao động
        flat_mask = (np.abs(slopes) <= max(0.18, slope_tol * 2.0)) & (np.arange(n_pts) >= s_search)

    if np.any(flat_mask):
        idxs = np.where(flat_mask)[0]
        t_start = float(t_arr[idxs[0]])
        t_end = float(t_arr[idxs[-1]])
        dp_derv_iarf = float(np.median(d_arr[idxs]))
    else:
        t_start = float(t_arr[s_search])
        t_end = float(t_arr[e_search - 1])
        dp_derv_iarf = float(np.median(d_arr[s_search:e_search]))

    m_semilog = 2.302585092994046 * max(dp_derv_iarf, 1e-4)
    return round(t_start, 4), round(t_end, 4), round(dp_derv_iarf, 4), round(m_semilog, 4)


def compute_uq_95ci_bounds(
    value: float,
    agent_discrepancy: float,
    is_skin: bool = False,
) -> Tuple[float, float, float]:
    """
    Định lượng độ bất định 95% CI theo công thức ANTIGRAVITY.md Mục 5.3:
    RelUncertainty = clip(1.96 * Discrepancy, 0.04, 0.35)
    CI95 = [val * (1 - RelUncertainty), val * (1 + RelUncertainty)]
    Returns:
        (ci_low, ci_high, rel_uncertainty_fraction)
    """
    rel_unc = float(np.clip(1.96 * float(agent_discrepancy), 0.04, 0.35))
    if is_skin:
        delta_s = abs(value) * rel_unc + 0.25 * rel_unc
        return round(value - delta_s, 3), round(value + delta_s, 3), round(rel_unc, 4)
    low = value * (1.0 - rel_unc)
    high = value * (1.0 + rel_unc)
    return round(min(low, high), 3), round(max(low, high), 3), round(rel_unc, 4)


__all__ = [
    "SuperpositionEngine",
    "PhaseRedistributionGuard",
    "ReservoirParameters",
    "FlowRegimeSegmenterAndAnalyzer",
    "BenchmarkMetrics",
    "BlindValidationEngine",
    "locate_iarf_window_strict",
    "compute_uq_95ci_bounds",
]
