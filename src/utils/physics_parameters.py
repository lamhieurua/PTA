"""
Physics-Informed Reservoir Parameter Estimator & Flow Regime Timeline Segmentator.
- Tập trung hằng số và quy đổi đơn vị qua `src/utils/pta_constants.py` (Field / SI / Petrobras_Metric).
- Tách bạch rõ công thức Bourdet (`70.6`, theo ln t_e) và Semilog MDH/Horner (`162.6`, theo log10 t_e).
- Bộ tìm bình nguyên IARF tự động tránh vùng WBS sớm, hố lõm hai độ xốp (matrix → fracture) và biên muộn.
- Tính Skin S bằng ngoại suy đường thẳng bán logarit IARF về t = 1 giờ (chính xác ngay cả khi WBS kéo dài > 1 giờ).
- Định lượng 95% CI dựa trên độ lệch chuẩn thống kê thực tế trên bình nguyên IARF (Student-t), không dùng hệ số giả lập.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from src.utils.pta_constants import (
    FIELD_BOURDET_CONST,
    FIELD_CD_CONST,
    FIELD_DIFFUSIVITY_CONST,
    FIELD_FAULT_LF_CONST,
    FIELD_RINV_CONST,
    FIELD_SEMILOG_CONST_SPE,
    FIELD_SKIN_FACTOR,
    FIELD_SKIN_OFFSET,
    FIELD_WBS_HOURS_PER_DAY,
    LN10,
    M_PER_FT,
    normalize_inputs_to_field,
)


def detect_regime_timeline(t_clean, dp_clean, bourdet_dp, detected_regimes):
    """
    Tự động phân đoạn các mốc thời gian của từng chế độ dòng chảy đã nhận diện:
    - Early-time: Wellbore Storage (WBS, m ≈ +1), Fracture Linear (m ≈ +0.5), Bilinear (m ≈ +0.25)
    - Middle-time: IARF (m ≈ 0), Dual Porosity (matrix → fracture V-dip)
    - Late-time: Sealing Fault (~2x), Constant Pressure (m < 0 với Δp' > 0), PSS (m ≈ +1)
    """
    timeline = {}
    t_arr = np.asarray(t_clean, dtype=np.float64)
    der_arr = np.asarray(bourdet_dp, dtype=np.float64)
    if len(t_arr) < 3:
        return timeline

    t_min = float(t_arr[0])
    t_max = float(t_arr[-1])
    log_t = np.log10(np.maximum(t_arr, 1e-8))
    log_der = np.log10(np.maximum(der_arr, 1e-8))

    slopes = np.zeros_like(log_t)
    for i in range(1, len(log_t) - 1):
        dt_step = log_t[i + 1] - log_t[i - 1]
        if abs(dt_step) > 1e-8:
            slopes[i] = (log_der[i + 1] - log_der[i - 1]) / dt_step
    if len(slopes) > 2:
        slopes[0] = slopes[1]
        slopes[-1] = slopes[-2]

    span = max(float(log_t[-1] - log_t[0]), 1e-6)

    if 'WBS' in detected_regimes:
        wbs_mask = (slopes > 0.6) & (log_t <= log_t[0] + 0.35 * span)
        if np.any(wbs_mask):
            t_wbs_end = float(t_arr[np.where(wbs_mask)[0][-1]])
        else:
            t_wbs_end = float(t_arr[min(len(t_arr) // 4, len(t_arr) - 1)])
        timeline['WBS'] = {
            'time_range_hours': [round(t_min, 4), round(t_wbs_end, 4)],
            'description': 'Giai đoạn tích trữ lòng giếng sớm (độ dốc log-log m ≈ +1.0, Δp ≈ Δp\')',
            'phase': 'Early-time',
        }

    if 'Fracture_Linear' in detected_regimes:
        lin_mask = (slopes >= 0.35) & (slopes <= 0.65)
        if np.any(lin_mask):
            idx_lin = np.where(lin_mask)[0]
            timeline['Fracture_Linear'] = {
                'time_range_hours': [round(float(t_arr[idx_lin[0]]), 4), round(float(t_arr[idx_lin[-1]]), 4)],
                'description': 'Dòng chảy tuyến tính khe nứt (độ dốc log-log m ≈ +0.5)',
                'phase': 'Early-time',
            }

    if 'Bilinear' in detected_regimes:
        bilin_mask = (slopes >= 0.15) & (slopes <= 0.35)
        if np.any(bilin_mask):
            idx_bilin = np.where(bilin_mask)[0]
            timeline['Bilinear'] = {
                'time_range_hours': [round(float(t_arr[idx_bilin[0]]), 4), round(float(t_arr[idx_bilin[-1]]), 4)],
                'description': 'Dòng chảy song tuyến tính (độ dốc log-log m ≈ +0.25)',
                'phase': 'Early-time',
            }

    if 'IARF' in detected_regimes:
        flat_mask = (np.abs(slopes) <= 0.18) & (log_t >= log_t[0] + 0.15 * span)
        if np.any(flat_mask):
            idx_flat = np.where(flat_mask)[0]
            t_iarf_start, t_iarf_end = float(t_arr[idx_flat[0]]), float(t_arr[idx_flat[-1]])
        else:
            t_iarf_start = float(t_arr[len(t_arr) // 3])
            t_iarf_end = float(t_arr[(2 * len(t_arr)) // 3])
        timeline['IARF'] = {
            'time_range_hours': [round(t_iarf_start, 4), round(t_iarf_end, 4)],
            'description': 'Dòng chảy hướng tâm vô hạn (bình nguyên nằm ngang m ≈ 0.0)',
            'phase': 'Middle-time',
        }

    if 'Dual_Porosity' in detected_regimes:
        dip_mask = (slopes < -0.1) & (log_t >= log_t[0] + 0.1 * span)
        if np.any(dip_mask):
            idx_dip = np.where(dip_mask)[0]
            timeline['Dual_Porosity'] = {
                'time_range_hours': [round(float(t_arr[idx_dip[0]]), 4), round(float(t_arr[idx_dip[-1]]), 4)],
                'description': 'Vùng võng hai độ xốp Warren–Root (dòng cấp bù matrix → fracture)',
                'phase': 'Middle-time',
            }

    late_start_idx = int(len(t_arr) * 0.65)
    t_late_start = float(t_arr[late_start_idx])

    if 'Sealing_Fault' in detected_regimes:
        timeline['Sealing_Fault'] = {
            'time_range_hours': [round(t_late_start, 4), round(t_max, 4)],
            'description': 'Biên đứt gãy chắn kín (đạo hàm tăng lên ~2x bình nguyên IARF)',
            'phase': 'Late-time',
        }
    if 'Constant_Pressure' in detected_regimes:
        cp_mask = (log_t >= log_t[0] + 0.55 * span) & (der_arr > 0) & (slopes < -0.20)
        if np.any(cp_mask):
            idx_cp = np.where(cp_mask)[0]
            cp_start, cp_end = float(t_arr[idx_cp[0]]), float(t_arr[idx_cp[-1]])
        else:
            cp_start, cp_end = t_late_start, t_max
        timeline['Constant_Pressure'] = {
            'time_range_hours': [round(cp_start, 4), round(cp_end, 4)],
            'description': 'Biên áp suất không đổi (độ dốc log-log m < 0, Δp\' > 0 giảm về 0)',
            'phase': 'Late-time',
        }
    if 'PSS' in detected_regimes:
        timeline['PSS'] = {
            'time_range_hours': [round(t_late_start, 4), round(t_max, 4)],
            'description': 'Trạng thái giả ổn định biên kín toàn phần (độ dốc log-log m ≈ +1.0 muộn)',
            'phase': 'Late-time',
        }

    return timeline


def find_iarf_plateau(
    t_clean: np.ndarray,
    dp_clean: np.ndarray,
    bourdet_dp: np.ndarray,
    detected_regimes: Optional[List[str]] = None,
    bourdet_raw: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Tìm cửa sổ bình nguyên dòng chảy xuyên tâm vô hạn (IARF) một cách có ý thức vật lý:
    - Loại trừ các điểm đạo hàm gốc âm/bằng 0 (nếu truyền `bourdet_raw`).
    - Loại trừ WBS sớm (m > 0.45 hoặc Δp/Δp' < 1.35 ở đầu kỳ).
    - Loại trừ hố lõm chữ V hai độ xốp (matrix → fracture).
    - Nếu có biên đứt gãy chắn kín (`Sealing_Fault` hoặc bậc nhảy phẳng ~2x ở cuối kỳ), ưu tiên bình nguyên 1x ban đầu.
    - Loại trừ nhánh PSS / Constant_Pressure ở cuối kỳ.
    """
    regs = set(detected_regimes or [])
    t_arr = np.asarray(t_clean, dtype=np.float64)
    dp_arr = np.asarray(dp_clean, dtype=np.float64)
    der_arr = np.asarray(bourdet_dp, dtype=np.float64)
    n = len(t_arr)
    if n < 3:
        val = float(max(np.median(der_arr) if n > 0 else 1.0, 1e-4))
        return {
            "dp_prime_iarf": val,
            "window_indices": list(range(n)),
            "time_range_hr": [float(t_arr[0]) if n > 0 else 0.0, float(t_arr[-1]) if n > 0 else 0.0],
            "median_abs_slope": 0.0,
            "confident": False,
        }

    valid = np.isfinite(t_arr) & (t_arr > 0) & np.isfinite(dp_arr) & (dp_arr > 0) & np.isfinite(der_arr) & (der_arr > 1e-5)
    if bourdet_raw is not None and len(bourdet_raw) == n:
        br = np.asarray(bourdet_raw, dtype=np.float64)
        valid &= np.isfinite(br) & (br > 0.0)

    if int(np.sum(valid)) < 3:
        valid = np.isfinite(t_arr) & (t_arr > 0) & np.isfinite(der_arr) & (der_arr > 1e-5)
    v_idx = np.where(valid)[0]
    if len(v_idx) < 3:
        val = float(max(np.median(np.maximum(der_arr, 1e-4)), 1e-4))
        return {
            "dp_prime_iarf": val,
            "window_indices": list(range(n)),
            "time_range_hr": [float(t_arr[0]), float(t_arr[-1])],
            "median_abs_slope": 1.0,
            "confident": False,
        }

    log_t = np.log10(t_arr[v_idx])
    log_d = np.log10(der_arr[v_idx])
    dp_ratio = dp_arr[v_idx] / np.maximum(der_arr[v_idx], 1e-6)
    slopes = np.gradient(log_d, log_t)
    span = max(float(log_t[-1] - log_t[0]), 1e-6)
    rel_pos = (log_t - log_t[0]) / span

    # Mặt nạ ứng viên loại bỏ WBS sớm và biên muộn quá dốc
    cand = (np.abs(slopes) <= 0.35)
    # Loại vùng WBS sớm nơi dp ≈ dp' và độ dốc cao
    cand &= ~((rel_pos < 0.35) & ((slopes > 0.25) | (dp_ratio < 1.25)))
    # Nếu có biên PSS hoặc Constant Pressure ở cuối kỳ, hạn chế lấy sát biên cuối
    if "PSS" in regs or "Constant_Pressure" in regs:
        cand &= (rel_pos <= 0.80)

    # Trượt cửa sổ để tìm vùng phẳng nhất (cực tiểu median(|m|) + 0.6 * std(log10 dp'))
    nv = len(v_idx)
    win = max(4, min(14, nv // 7))
    if win > nv:
        win = nv

    # Nếu có bậc phẳng 2x do Sealing_Fault, tìm trước tiên các cửa sổ phẳng ứng viên
    flat_windows = []
    for s in range(0, nv - win + 1):
        e = s + win
        sub_mask = cand[s:e]
        if int(np.sum(sub_mask)) < max(2, int(np.ceil(win * 0.6))):
            continue
        sl_med = float(np.median(np.abs(slopes[s:e])))
        ld_std = float(np.std(log_d[s:e]))
        med_der = float(np.median(der_arr[v_idx[s:e]]))
        flat_windows.append({
            "s": s,
            "e": e,
            "rel_mid": float(np.median(rel_pos[s:e])),
            "sl_med": sl_med,
            "ld_std": ld_std,
            "score": sl_med + 0.6 * ld_std,
            "med_der": med_der,
        })

    if flat_windows:
        best_score = min(w["score"] for w in flat_windows)
        near_best = [w for w in flat_windows if w["score"] <= max(best_score + 0.12, 0.22)]
        if len(near_best) >= 2:
            # Kiểm tra cấu trúc bậc 2x (Sealing Fault) hoặc hố lõm chữ V (Dual Porosity)
            early_win = min(near_best, key=lambda w: w["rel_mid"])
            late_win = max(near_best, key=lambda w: w["rel_mid"])
            # Đứt gãy chắn kín: chọn bình nguyên sớm hơn (1x) thay vì bình nguyên 2x sau đứt gãy
            if (
                ("Sealing_Fault" in regs or late_win["med_der"] >= 1.65 * early_win["med_der"])
                and late_win["med_der"] >= 1.55 * early_win["med_der"]
                and early_win["rel_mid"] >= 0.15
                and early_win["sl_med"] <= 0.25
            ):
                chosen = early_win
            elif "Dual_Porosity" in regs:
                # Dual Porosity (matrix → fracture): chọn bình nguyên mức cao sau/trước hố lõm V-dip (không lấy đáy hố)
                max_med = max(w["med_der"] for w in near_best)
                high_wins = [w for w in near_best if w["med_der"] >= 0.80 * max_med]
                chosen = min(high_wins, key=lambda w: w["score"])
            else:
                chosen = min(near_best, key=lambda w: w["score"])
        else:
            chosen = min(flat_windows, key=lambda w: w["score"])
        chosen_idx = v_idx[chosen["s"]:chosen["e"]].tolist()
        dp_prime_iarf = chosen["med_der"]
        med_abs_sl = chosen["sl_med"]
    else:
        # Dự phòng: lấy các điểm có |m| nhỏ nhất ở nửa giữa [0.20, 0.80]
        mid_mask = (rel_pos >= 0.20) & (rel_pos <= 0.80)
        pool = np.where(mid_mask)[0] if np.sum(mid_mask) >= 3 else np.arange(nv)
        k_take = max(3, min(win, len(pool)))
        order = np.argsort(np.abs(slopes[pool]))[:k_take]
        sel_local = np.sort(pool[order])
        chosen_idx = v_idx[sel_local].tolist()
        dp_prime_iarf = float(np.median(der_arr[chosen_idx]))
        med_abs_sl = float(np.median(np.abs(slopes[sel_local])))

    dp_prime_iarf = float(max(dp_prime_iarf, 1e-4))
    confident = bool(med_abs_sl <= 0.25 and len(chosen_idx) >= 3)
    return {
        "dp_prime_iarf": dp_prime_iarf,
        "window_indices": chosen_idx,
        "time_range_hr": [float(t_arr[chosen_idx[0]]), float(t_arr[chosen_idx[-1]])],
        "median_abs_slope": round(med_abs_sl, 4),
        "confident": confident,
    }


def estimate_reservoir_parameters(
    t_clean,
    dp_clean,
    bourdet_dp,
    detected_regimes,
    q_bpd=1000.0,
    B_rb_stb=1.25,
    mu_cp=1.5,
    h_ft=50.0,
    phi=0.18,
    ct_psi_inv=1.2e-5,
    rw_ft=0.354,
    agent_discrepancy=0.025,
    t_producing_hr=120.0,
    phase_redistribution_detected=None,
    unit_system="Field",
    bourdet_raw=None,
    has_explicit_deck=True,
):
    """
    Ước lượng định lượng các thông số vỉa vật lý trong hệ US Oilfield (tự quy đổi nếu đầu vào là SI / Petrobras_Metric):
    - Bourdet plateau (ln t_e):     kh = 70.6 * q * B * mu / dp'_IARF
    - Semilog slope (log10 t_e):    m = ln(10) * dp'_IARF  =>  kh = 162.6 * q * B * mu / m
    - Skin S: ngoại suy đường thẳng bán logarit từ bình nguyên IARF về t_e = 1.0 hr.
    - Khoảng tin cậy 95% CI: tính theo phân phối Student-t từ phương sai thực tế trên các điểm bình nguyên IARF
      (không còn dùng công thức heuristic 1.96 * agent_discrepancy).
    """
    from src.utils.scientific_extension import PhaseRedistributionGuard, SuperpositionEngine

    t_arr = np.asarray(t_clean, dtype=np.float64)
    dp_in = np.asarray(dp_clean, dtype=np.float64)
    der_in = np.asarray(bourdet_dp, dtype=np.float64)

    raw_deck = {
        'q_bpd': float(q_bpd),
        'B_rb_stb': float(B_rb_stb),
        'mu_cp': float(mu_cp),
        'h_ft': float(h_ft),
        'phi': float(phi),
        'ct_psi_inv': float(ct_psi_inv),
        'rw_ft': float(rw_ft),
        't_producing_hr': float(t_producing_hr),
    }
    dp_arr, der_arr, f_deck, u_canon = normalize_inputs_to_field(dp_in, der_in, raw_deck, unit_system=unit_system)
    q_f = f_deck['q_bpd']
    b_f = f_deck['B_rb_stb']
    mu_f = f_deck['mu_cp']
    h_f = max(f_deck['h_ft'], 0.1)
    phi_f = f_deck['phi']
    ct_f = f_deck['ct_psi_inv']
    rw_f = max(f_deck['rw_ft'], 1e-4)
    tp_f = f_deck['t_producing_hr']

    der_raw_field = None
    if bourdet_raw is not None and len(bourdet_raw) == len(t_arr):
        _, der_raw_field, _, _ = normalize_inputs_to_field(dp_in, bourdet_raw, raw_deck, unit_system=unit_system)

    params: Dict[str, Any] = {}
    params['unit_system_input'] = u_canon
    params['unit_system_computed'] = 'Field'
    params['has_explicit_deck'] = bool(has_explicit_deck)
    params['kh_formula_ln'] = 'kh = 70.6 * q * B * mu / dp_prime_IARF'
    params['kh_formula_log10'] = 'kh = 162.6 * q * B * mu / m_semilog'

    # 1. Tìm bình nguyên IARF có ý thức vật lý
    plat = find_iarf_plateau(
        t_arr, dp_arr, der_arr, detected_regimes=detected_regimes, bourdet_raw=der_raw_field
    )
    dp_prime_iarf = plat['dp_prime_iarf']
    plat_idx = plat['window_indices']

    # Độ dốc semilog theo log10(t_e): m = ln(10) * dp'_IARF ≈ 2.302585 * dp'_IARF
    m_semilog = LN10 * dp_prime_iarf
    kh_val = (FIELD_BOURDET_CONST * q_f * b_f * mu_f) / dp_prime_iarf
    kh_semilog_check = (FIELD_SEMILOG_CONST_SPE * q_f * b_f * mu_f) / m_semilog
    k_val = kh_val / h_f

    params['permeability_thickness_md_ft'] = round(float(kh_val), 2)
    params['kh_semilog_162_6_md_ft'] = round(float(kh_semilog_check), 2)
    params['permeability_md'] = round(float(k_val), 3)
    params['iarf_plateau_psi'] = round(float(dp_prime_iarf), 4)
    params['iarf_derivative_level_psi'] = round(float(dp_prime_iarf), 4)
    params['iarf_time_range_hr'] = [round(v, 5) for v in plat['time_range_hr']]
    params['iarf_window_indices'] = [int(plat_idx[0]), int(plat_idx[-1])] if plat_idx else [0, 0]
    params['iarf_confident'] = bool(plat['confident'])
    params['iarf_plateau_median_abs_slope'] = plat['median_abs_slope']
    params['semilog_slope_psi_per_cycle'] = round(float(m_semilog), 4)
    params['input_deck'] = dict(f_deck)
    params['input_deck_raw'] = dict(raw_deck)

    # 2. Hệ số Skin S bằng ngoại suy đường thẳng bán logarit từ vùng bình nguyên IARF về t_e = 1.0 giờ
    # Phương trình: dp_radial(t) = dp_ref + m_semilog * log10(t / t_ref)
    if len(plat_idx) > 0:
        t_ref_vals = t_arr[plat_idx]
        dp_ref_vals = dp_arr[plat_idx]
        dp_1hr_extrap = dp_ref_vals + m_semilog * np.log10(1.0 / np.maximum(t_ref_vals, 1e-12))
        dp_1hr = float(np.median(dp_1hr_extrap))
    else:
        dp_1hr = float(dp_arr[int(np.argmin(np.abs(t_arr - 1.0)))])
    params['dp_1hr_psi'] = round(dp_1hr, 3)

    denom_log = max(phi_f * mu_f * ct_f * (rw_f ** 2), 1e-18)
    log_arg = max(k_val / denom_log, 1e-6)
    skin_val = FIELD_SKIN_FACTOR * ((dp_1hr / max(m_semilog, 1e-6)) - np.log10(log_arg) + FIELD_SKIN_OFFSET)
    skin_val = float(np.clip(skin_val, -8.0, 60.0))
    params['skin_factor_s'] = round(skin_val, 3)

    r_wa = rw_f * np.exp(-np.clip(skin_val, -8.0, 30.0))
    params['apparent_wellbore_radius_ft'] = round(float(r_wa), 4)

    # 3. Hệ số trữ giếng C & C_D từ vùng độ dốc đơn vị sớm (WBS: dp/dt ≈ const => C = q*B/24 * dt/dp)
    log_t_all = np.log10(np.maximum(t_arr, 1e-12))
    log_d_all = np.log10(np.maximum(der_arr, 1e-12))
    slopes_all = np.gradient(log_d_all, log_t_all) if len(t_arr) >= 3 else np.zeros_like(t_arr)
    wbs_early = (
        (np.arange(len(t_arr)) < max(3, len(t_arr) // 3))
        & (np.abs(slopes_all - 1.0) <= 0.25)
        & (dp_arr > 0)
    )
    if np.any(wbs_early):
        wbs_ratio = float(np.median(t_arr[wbs_early] / np.maximum(dp_arr[wbs_early], 1e-6)))
    else:
        wbs_ratio = float(t_arr[0] / max(dp_arr[0], 1e-6))
    c_bbl_psi = float((q_f * b_f / FIELD_WBS_HOURS_PER_DAY) * wbs_ratio)
    cd_denom = max(phi_f * ct_f * h_f * (rw_f ** 2), 1e-18)
    cd_val = float((FIELD_CD_CONST * c_bbl_psi) / cd_denom)

    params['wellbore_storage_c_bbl_psi'] = round(c_bbl_psi, 5)
    params['dimensionless_storage_cd'] = round(cd_val, 2)

    # 4. Bán kính khảo sát cực đại r_inv
    t_max = float(t_arr[-1])
    diffusivity = k_val / max(phi_f * mu_f * ct_f, 1e-18)
    r_inv_ft = FIELD_RINV_CONST * np.sqrt(max(diffusivity * t_max, 0.0))
    params['radius_of_investigation_ft'] = round(float(r_inv_ft), 1)
    params['radius_of_investigation_m'] = round(float(r_inv_ft * M_PER_FT), 1)

    # 5. Khoảng cách tới biên đứt gãy chắn kín L_f (điểm giao hai đường thẳng bán logarit: t_fault)
    if 'Sealing_Fault' in detected_regimes:
        span_lt = max(float(log_t_all[-1] - log_t_all[0]), 1e-6)
        plat_end_t = float(t_arr[plat_idx[-1]]) if plat_idx else float(t_arr[0])
        late_fault_mask = (t_arr >= plat_end_t) & (der_arr >= 1.35 * dp_prime_iarf) & (log_t_all >= log_t_all[0] + 0.30 * span_lt)
        if np.any(late_fault_mask):
            idx_f = int(np.where(late_fault_mask)[0][0])
            # Nội suy giao điểm t_fault khi derivative tăng từ 1x -> 2x (gần mức 1.25x-1.35x hoặc giao đường thẳng semilog)
            t_fault = float(t_arr[idx_f])
            if idx_f > 0 and der_arr[idx_f] > der_arr[idx_f - 1]:
                # Ước lượng thời điểm bắt đầu vượt 1.15x bình nguyên
                target_y = 1.15 * dp_prime_iarf
                if der_arr[idx_f - 1] <= target_y <= der_arr[idx_f]:
                    frac = (target_y - der_arr[idx_f - 1]) / max(der_arr[idx_f] - der_arr[idx_f - 1], 1e-9)
                    t_fault = float(10.0 ** (log_t_all[idx_f - 1] + frac * (log_t_all[idx_f] - log_t_all[idx_f - 1])))
        else:
            t_fault = float(t_arr[int(len(t_arr) * 0.7)])
        lf_ft = FIELD_FAULT_LF_CONST * np.sqrt(max(diffusivity * t_fault, 0.0))
        params['distance_to_fault_ft'] = round(float(lf_ft), 1)
        params['distance_to_fault_m'] = round(float(lf_ft * M_PER_FT), 1)

    # 6. Tham số hai độ xốp Warren–Root (dòng cấp bù matrix → fracture)
    if 'Dual_Porosity' in detected_regimes:
        mid_mask = (log_t_all >= log_t_all[0] + 0.15 * max(log_t_all[-1] - log_t_all[0], 1e-6)) & (
            log_t_all <= log_t_all[0] + 0.85 * max(log_t_all[-1] - log_t_all[0], 1e-6)
        )
        sub_der = der_arr[mid_mask] if np.any(mid_mask) else der_arr
        sub_t = t_arr[mid_mask] if np.any(mid_mask) else t_arr
        min_i = int(np.argmin(sub_der))
        min_in_mid = float(sub_der[min_i])
        omega_est = float(np.clip(min_in_mid / max(dp_prime_iarf, 1e-4), 0.001, 0.50))
        t_dip = float(sub_t[min_i])
        t_d_dip = FIELD_DIFFUSIVITY_CONST * k_val * t_dip / max(phi_f * mu_f * ct_f * (rw_f ** 2), 1e-18)
        lambda_est = float(np.clip(omega_est / max(t_d_dip, 1.0), 1e-10, 1e-2))
        params['dual_porosity_omega'] = round(omega_est, 4)
        params['dual_porosity_lambda'] = f"{lambda_est:.2e}"

    # 7. Khoảng tin cậy 95% CI thống kê thực tế từ độ phân tán trên bình nguyên IARF (Student-t)
    n_plat = len(plat_idx)
    if n_plat >= 4:
        from scipy.stats import t as student_t
        ln_plat_der = np.log(np.maximum(der_arr[plat_idx], 1e-8))
        se_ln = float(np.std(ln_plat_der, ddof=1) / np.sqrt(n_plat))
        t_crit = float(student_t.ppf(0.975, df=n_plat - 1))
        rel_unc = float(np.expm1(min(t_crit * se_ln, 0.693)))  # giới hạn hiển thị tối đa ~100%
        params['ci_method'] = 'student_t_iarf_plateau'
        params['iarf_plateau_n_points'] = int(n_plat)
        params['kh_ci95'] = [round(float(kh_val * np.exp(-t_crit * se_ln)), 2), round(float(kh_val * np.exp(t_crit * se_ln)), 2)]
        params['k_ci95'] = [round(float(k_val * np.exp(-t_crit * se_ln)), 3), round(float(k_val * np.exp(t_crit * se_ln)), 3)]
        dp_1hr_se = float(np.std(dp_arr[plat_idx] + m_semilog * np.log10(1.0 / np.maximum(t_arr[plat_idx], 1e-12)), ddof=1) / np.sqrt(n_plat))
        s_delta = float(FIELD_SKIN_FACTOR * (dp_1hr_se / max(m_semilog, 1e-6)) * t_crit)
        params['skin_ci95'] = [round(float(skin_val - s_delta), 3), round(float(skin_val + s_delta), 3)]
        params['cd_ci95'] = [round(float(cd_val * np.exp(-t_crit * se_ln)), 2), round(float(cd_val * np.exp(t_crit * se_ln)), 2)]
        params['r_inv_ci95'] = [round(float(r_inv_ft * np.exp(-0.5 * t_crit * se_ln)), 1), round(float(r_inv_ft * np.exp(0.5 * t_crit * se_ln)), 1)]
        params['relative_uncertainty_pct'] = round(rel_unc * 100.0, 2)
    else:
        params['ci_method'] = 'INSUFFICIENT_PLATEAU_POINTS'
        params['iarf_plateau_n_points'] = int(n_plat)
        params['kh_ci95'] = None
        params['k_ci95'] = None
        params['skin_ci95'] = None
        params['cd_ci95'] = None
        params['r_inv_ci95'] = None
        params['relative_uncertainty_pct'] = None

    # 8. Thời gian tương đương Agarwal, tỷ số Horner & Phase Redistribution Guard (Fair 1981)
    dt_agarwal = SuperpositionEngine.agarwal_equivalent_time(tp_f, t_arr)
    horner_ratio = SuperpositionEngine.horner_time(tp_f, t_arr)
    der_for_guard = der_raw_field if der_raw_field is not None else der_arr
    is_phase_hump, hump_win = PhaseRedistributionGuard.detect_phase_redistribution(t_arr, der_for_guard)
    if phase_redistribution_detected is not None:
        is_phase_hump = bool(phase_redistribution_detected or is_phase_hump)
    params['agarwal_equivalent_time_max_hr'] = round(float(dt_agarwal[-1]), 3)
    params['horner_time_ratio_min'] = round(float(horner_ratio[-1]), 3)
    params['phase_redistribution_detected'] = bool(is_phase_hump)
    params['phase_redistribution_window'] = list(hump_win) if hump_win is not None else None

    # 9. Thông số nâng cao tham chiếu CMG / Petrel / PROSPER
    try:
        from src.production.cmg_petrel_prosper_advanced import (
            CMGSimulatorEngine,
            PetrelEclipseEngine,
            ProsperAdvancedMultiphaseEngine,
        )
        peaceman_info = PetrelEclipseEngine.compute_peaceman_wellblock_model(
            kx_md=k_val, ky_md=k_val * 0.85, kz_md=k_val * 0.12,
            dx_ft=200.0, dy_ft=200.0, dz_ft=h_f, rw_ft=rw_f, skin=skin_val
        )
        geo_info = PetrelEclipseEngine.evaluate_geostatistical_heterogeneity_and_fault_seal(
            der_arr, dp_prime_iarf, detected_regimes
        )
        prosper_info = ProsperAdvancedMultiphaseEngine.evaluate_hagedorn_brown_duns_ros(
            q_liquid_stb_d=q_f
        )
        cmg_dp_info = CMGSimulatorEngine.evaluate_dual_permeability_system(
            k_fracture_md=k_val, k_matrix_md=max(k_val * 0.04, 0.01), h_ft=h_f, rw_ft=rw_f
        )
        params['peaceman_ro_ft'] = peaceman_info['peaceman_equivalent_radius_ro_ft']
        params['peaceman_equivalent_radius_ro_ft'] = peaceman_info['peaceman_equivalent_radius_ro_ft']
        params['eclipse_well_transmissibility_tw'] = peaceman_info['eclipse_well_connection_transmissibility_tw']
        params['eclipse_well_transmissibility_Tw'] = peaceman_info['eclipse_well_connection_transmissibility_tw']
        params['dykstra_parsons_vdp'] = geo_info['dykstra_parsons_coefficient_vdp']
        params['dykstra_parsons_V_DP'] = geo_info['dykstra_parsons_coefficient_vdp']
        params['eclipse_fault_multiplier_ftm'] = geo_info['eclipse_fault_transmissibility_multiplier_ftm']
        params['cmg_kazemi_shape_factor_sigma'] = cmg_dp_info['shape_factor_sigma_ft2']
        params['cmg_kazemi_sigma_ft2'] = cmg_dp_info['shape_factor_sigma_ft2']
        params['cmg_dual_permeability_kappa'] = cmg_dp_info['permeability_ratio_kappa']
        params['cmg_permeability_ratio_kappa'] = cmg_dp_info['permeability_ratio_kappa']
        params['prosper_multiphase_regime'] = prosper_info['prosper_multiphase_regime']
        params['prosper_multiphase_flow_regime'] = prosper_info['prosper_multiphase_regime']
        params['prosper_liquid_holdup_hl'] = prosper_info['hagedorn_brown_liquid_holdup_hl']
        params['prosper_liquid_holdup_HL'] = prosper_info['hagedorn_brown_liquid_holdup_hl']

        cmost_info = CMGSimulatorEngine.run_cmost_sensitivity_and_history_match(
            t_arr, dp_arr, der_arr,
            {'k': k_val, 'skin': skin_val, 'wellbore_storage_bbl_psi': c_bbl_psi}
        )
        params['cmost_optimized_k_md'] = cmost_info['cmost_optimized_k_md']
        params['cmost_optimized_skin'] = cmost_info['cmost_optimized_skin']
        params['cmost_rmsle'] = cmost_info['objective_rmsle']
        params['tornado_sensitivity'] = cmost_info['tornado_sensitivity_ranking']
    except Exception:
        pass

    # Canonical shorthand aliases
    params['kh'] = params.get('permeability_thickness_md_ft')
    params['k'] = params.get('permeability_md')
    params['skin'] = params.get('skin_factor_s')
    params['wellbore_storage_bbl_psi'] = params.get('wellbore_storage_c_bbl_psi')
    params['dimensionless_storage_CD'] = params.get('dimensionless_storage_cd')
    params['fault_distance_ft'] = params.get('distance_to_fault_ft')
    params['fracture_half_length_ft'] = params.get('distance_to_fault_ft')
    params['storativity_ratio_omega'] = params.get('dual_porosity_omega')
    params['interporosity_flow_lambda'] = params.get('dual_porosity_lambda')

    return params


def generate_ai_executive_summary(arg1, arg2=None, arg3=None, arg4=100.0):
    """Tạo đoạn tóm tắt kỹ thuật tiếng Việt trung thực, bám sát số liệu đầu ra thực tế."""
    if isinstance(arg1, list):
        detected_regimes = arg1
        params = arg2 if isinstance(arg2, dict) else {}
        agreement_score = float(arg4) if arg4 is not None else 0.0
    else:
        params = arg1 if isinstance(arg1, dict) else {}
        detected_regimes = arg3 if isinstance(arg3, list) else []
        agreement_score = float(arg4) if arg4 is not None else 0.0

    regimes_str = ", ".join(detected_regimes) if detected_regimes else "Chế độ chuyển tiếp"
    kh = params.get('permeability_thickness_md_ft', params.get('kh', 'N/A'))
    k = params.get('permeability_md', params.get('k', 'N/A'))
    skin = params.get('skin_factor_s', params.get('skin', 'N/A'))
    r_inv_m = params.get('radius_of_investigation_m', 'N/A')

    kh_ci = params.get('kh_ci95')
    skin_ci = params.get('skin_ci95')
    kh_ci_str = f" (95% CI plateau Student-t: [{kh_ci[0]}, {kh_ci[1]}])" if isinstance(kh_ci, (list, tuple)) and len(kh_ci) == 2 else ""
    skin_ci_str = f" (95% CI: [{skin_ci[0]}, {skin_ci[1]}])" if isinstance(skin_ci, (list, tuple)) and len(skin_ci) == 2 else ""

    summary = f"Hệ thống Đa Tác Tử AI ghi nhận mức độ đồng thuận {agreement_score:.1f}% với các chế độ: {regimes_str}. "
    summary += f"Từ bình nguyên IARF (kh = 70.6*q*B*mu/dp'_IARF; tương đương 162.6*q*B*mu/m theo log10 t_e), ước tính k*h ≈ {kh} mD.ft{kh_ci_str} (k ≈ {k} mD). "

    if isinstance(skin, (int, float)):
        if skin < 0:
            summary += f"Hệ số Skin S ≈ {skin}{skin_ci_str} (kích thích tốt vùng cận giếng / nứt nẻ). "
        elif skin > 2:
            summary += f"Hệ số Skin S ≈ {skin}{skin_ci_str} (có dấu hiệu nhiễm bẩn vùng cận đáy giếng). "
        else:
            summary += f"Hệ số Skin S ≈ {skin}{skin_ci_str} (điều kiện hoàn thiện giếng trung tính). "

    summary += f"Bán kính điều tra ước tính r_inv ≈ {r_inv_m} m. "
    if 'Sealing_Fault' in detected_regimes and 'distance_to_fault_m' in params:
        summary += f"Ghi nhận dấu hiệu biên đứt gãy chắn kín ở cự ly ước tính L_f ≈ {params['distance_to_fault_m']} m. "
    if 'Dual_Porosity' in detected_regimes and 'dual_porosity_omega' in params:
        summary += f"Phát hiện vùng võng hai độ xốp Warren–Root (dòng cấp bù matrix → fracture) với omega ≈ {params['dual_porosity_omega']}. "
    if 'Constant_Pressure' in detected_regimes:
        summary += "Giai đoạn muộn có độ dốc log-log âm với Δp' > 0 (dấu hiệu biên áp suất không đổi). "
    return summary
