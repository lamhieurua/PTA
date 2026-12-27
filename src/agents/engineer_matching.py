"""
Petroleum Reservoir Engineer Reference Analysis & Matching Engine.
Quy tắc kiểm toán GE4141 (Anti-Filename-Leakage):
- Luồng suy luận (inference) và kiểm thử (test) TUYỆT ĐỐI KHÔNG suy diễn nhãn chế độ dòng chảy từ tên tệp.
- Chỉ nhận nhãn chuẩn từ `manifest_lookup` (bảng manifest đã kiểm toán độc lập) hoặc tính toán tham chiếu
  giải tích trực tiếp từ hình thái/độ dốc đường cong đạo hàm Bourdet thực đo `(t_clean, dp_clean, bourdet_dp)`.
"""

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from src.data.generator import FLOW_REGIMES, NUM_REGIMES


def _infer_analytical_ground_truth_from_curve(
    t_clean: Sequence[float],
    dp_clean: Sequence[float],
    bourdet_dp: Sequence[float],
) -> Tuple[List[str], str, str]:
    """
    Phân tích giải tích độ dốc và hình thái đạo hàm Bourdet độc lập từ dữ liệu đường cong
    (không đọc tên tệp) để tạo nhãn tham chiếu cho tệp thực địa chưa có nhãn chuyên gia.
    """
    t_arr = np.asarray(t_clean, dtype=np.float64)
    dp_arr = np.asarray(dp_clean, dtype=np.float64)
    der_arr = np.asarray(bourdet_dp, dtype=np.float64)
    n = len(t_arr)
    if n < 4:
        return (
            ['IARF'],
            "Chưa đủ điểm để xác định đầy đủ chế độ (Tham chiếu độ dốc Bourdet)",
            "Chuỗi đo quá ngắn (< 4 điểm), cần thêm dữ liệu để xác nhận chế độ dòng chảy."
        )

    # Phân biệt giá trị đạo hàm âm/bằng 0 (thường do nhiễu hoặc phase redistribution) với độ dốc âm trên log-log
    pos_mask = np.isfinite(der_arr) & (der_arr > 0) & np.isfinite(t_arr) & (t_arr > 0)
    nonpos_count = int(np.sum(~pos_mask))
    log_t = np.log10(np.maximum(t_arr, 1e-8))
    log_d = np.log10(np.maximum(der_arr, 1e-8))
    dt_diff = np.diff(log_t)
    if np.any(dt_diff <= 0):
        log_t = np.linspace(log_t[0], max(log_t[-1], log_t[0] + 1.0), n)
    slopes = np.gradient(log_d, log_t)

    e_end = max(2, n // 3)
    m_end = max(e_end + 1, (2 * n) // 3)

    early_s = slopes[:e_end]
    mid_s = slopes[max(1, n // 4):min(n, max(3, (3 * n) // 4))]
    late_s = slopes[m_end:]

    early_der = np.maximum(der_arr[:e_end], 1e-8)
    mid_der = np.maximum(der_arr[max(1, n // 4):min(n, max(3, (3 * n) // 4))], 1e-8)
    late_der_raw = der_arr[m_end:]
    late_pos_mask = np.isfinite(late_der_raw) & (late_der_raw > 0)

    regimes: List[str] = []
    notes_parts: List[str] = []

    # 1. Early-time: WBS (m ≈ +1, Δp ≈ Δp') / Fracture Linear (m ≈ +0.5) / Bilinear (m ≈ +0.25)
    early_slice_n = max(2, n // 5)
    early_ratio_dp_der = float(np.median(dp_arr[:early_slice_n] / np.maximum(der_arr[:early_slice_n], 1e-6)))
    if float(np.median(early_s[:early_slice_n])) >= 0.72 or (
        float(np.max(early_s)) >= 0.75 and 0.65 <= early_ratio_dp_der <= 1.55
    ):
        regimes.append('WBS')
        notes_parts.append("hiệu ứng tích trữ lòng giếng sớm (WBS, m ≈ +1)")
    elif 0.38 <= float(np.median(early_s)) <= 0.65:
        regimes.append('Fracture_Linear')
        notes_parts.append("dòng chảy tuyến tính khe nứt (m ≈ +1/2)")
    elif 0.16 <= float(np.median(early_s)) < 0.38:
        regimes.append('Bilinear')
        notes_parts.append("dòng chảy song tuyến tính (m ≈ +1/4)")

    # 2. Middle-time: Dual Porosity V-dip (matrix → fracture) & IARF plateau
    mid_med_der = float(np.median(mid_der)) if len(mid_der) > 0 else float(np.median(np.maximum(der_arr, 1e-8)))
    if len(mid_s) >= 3 and float(np.min(mid_s)) < -0.18 and float(np.max(mid_s)) > 0.12:
        if float(np.min(mid_der)) < 0.78 * max(mid_med_der, float(np.max(early_der))):
            regimes.append('Dual_Porosity')
            notes_parts.append("hố lõm chữ V hai độ xốp Warren-Root (dòng cấp bù matrix → fracture)")

    if np.any(np.abs(mid_s) <= 0.20) or abs(float(np.median(mid_s))) <= 0.22:
        regimes.append('IARF')
        notes_parts.append("bình nguyên xuyên tâm vô hạn (IARF, m ≈ 0)")

    # 3. Late-time: Constant Pressure (độ dốc log-log âm với Δp' > 0) / PSS (m ≈ +1) / Sealing Fault (~2x)
    late_med_s = float(np.median(late_s)) if len(late_s) > 0 else 0.0
    end_der = float(np.mean(np.maximum(late_der_raw[late_pos_mask], 1e-8))) if np.any(late_pos_mask) else 0.0
    # Yêu cầu điểm cuối dương ổn định để không nhầm đạo hàm âm do nhiễu/phase redistribution thành Constant_Pressure
    late_pos_frac = float(np.mean(late_pos_mask)) if len(late_der_raw) > 0 else 0.0
    if late_pos_frac >= 0.6 and late_med_s <= -0.22 and 0.0 < end_der < 0.65 * max(mid_med_der, 1e-4):
        regimes.append('Constant_Pressure')
        model_name = "Vỉa Có Biên Áp Suất Không Đổi (Tham chiếu độ dốc Bourdet giải tích)"
        notes_parts.append("độ dốc log-log âm ở giai đoạn muộn với Δp' > 0 giảm dần về 0")
    elif late_med_s >= 0.62 and end_der > 1.8 * max(mid_med_der, 1e-4):
        # Xác nhận khác WBS: nằm ở late-time và tích lũy áp suất Δp > Δp' hoặc đã qua bình nguyên
        dp_over_der_late = float(np.median(dp_arr[m_end:] / np.maximum(der_arr[m_end:], 1e-6)))
        if dp_over_der_late >= 1.15 or 'IARF' in regimes:
            regimes.append('PSS')
            model_name = "Vỉa Khép Kín Giả Ổn Định (Tham chiếu độ dốc Bourdet giải tích)"
            notes_parts.append("đạo hàm hội tụ dốc đơn vị muộn (m ≈ +1.0, PSS)")
        else:
            model_name = "Vỉa Đồng Nhất Chuyển Tiếp (Tham chiếu độ dốc Bourdet giải tích)"
    elif 1.55 * max(mid_med_der, 1e-4) <= end_der <= 3.8 * max(mid_med_der, 1e-4) and abs(late_med_s) <= 0.35:
        regimes.append('Sealing_Fault')
        model_name = "Vỉa Có Biên Đứt Gãy Chắn Kín (Tham chiếu độ dốc Bourdet giải tích)"
        notes_parts.append("đạo hàm nâng bậc ~2x ở giai đoạn muộn do phản xạ biên kín")
    elif 'Dual_Porosity' in regimes:
        model_name = "Vỉa Nứt Nẻ Tự Nhiên Hai Độ Xốp (Tham chiếu độ dốc Bourdet giải tích)"
    else:
        model_name = "Vỉa Đồng Nhất Dòng Chảy Hướng Tâm (Tham chiếu độ dốc Bourdet giải tích)"

    if nonpos_count > 0:
        notes_parts.append(f"phát hiện {nonpos_count} điểm đạo hàm Δp' ≤ 0 (cần kiểm tra nhiễu/phase redistribution)")

    if not regimes:
        regimes = ['IARF']

    notes = "Tham chiếu giải tích trực tiếp từ đường cong Bourdet (không suy từ tên tệp): " + ", ".join(notes_parts) + "."
    return regimes, model_name, notes


def get_engineer_ground_truth(
    filename: Optional[str] = None,
    t_clean: Optional[Sequence[float]] = None,
    dp_clean: Optional[Sequence[float]] = None,
    bourdet_dp: Optional[Sequence[float]] = None,
    manifest_lookup: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], str, str, np.ndarray]:
    """
    Cơ sở nhãn tham chiếu độc lập (KHÔNG suy diễn từ tên tệp):
    1. Nếu truyền `manifest_lookup` và tìm thấy bản ghi theo khóa tường minh (`filename` path/basename đã đăng ký),
       trả về nhãn từ bảng kiểm toán độc lập.
    2. Ngược lại, nếu có dữ liệu đường cong `(t_clean, dp_clean, bourdet_dp)`, tính tham chiếu giải tích độ dốc.
    3. Nếu không có cả hai, trả về trạng thái `UNVERIFIED` (mảng nhãn 0).
    """
    regimes: List[str] = []
    reservoir_model = ""
    engineer_notes = ""

    if manifest_lookup and filename is not None:
        key_raw = str(filename)
        key_base = os.path.basename(key_raw)
        entry = (
            manifest_lookup.get(key_raw)
            or manifest_lookup.get(key_raw.replace("\\", "/"))
            or manifest_lookup.get(key_base)
        )
        if entry is not None:
            if isinstance(entry, dict):
                raw_regs = entry.get("regimes") or entry.get("regimes_multilabel") or []
                if isinstance(raw_regs, str):
                    regimes = [r.strip() for r in raw_regs.replace(",", "|").split("|") if r.strip()]
                else:
                    regimes = [str(r).strip() for r in raw_regs if str(r).strip()]
                src_type = entry.get("source_type", "audited_manifest")
                ver_by = entry.get("verified_by", "unspecified")
                reservoir_model = f"Nhãn từ manifest kiểm toán ({src_type})"
                engineer_notes = f"Nguồn nhãn: {entry.get('label_source', 'manifest')} | Xác minh: {ver_by}."
            elif isinstance(entry, (list, tuple)):
                regimes = [str(r).strip() for r in entry if str(r).strip()]
                reservoir_model = "Nhãn từ manifest kiểm toán"
                engineer_notes = "Nhãn nạp trực tiếp từ bảng manifest kiểm toán độc lập."

    if not regimes:
        if t_clean is not None and dp_clean is not None and bourdet_dp is not None:
            regimes, reservoir_model, engineer_notes = _infer_analytical_ground_truth_from_curve(
                t_clean, dp_clean, bourdet_dp
            )
        else:
            regimes = []
            reservoir_model = "Chưa có nhãn chuẩn độc lập (UNVERIFIED)"
            engineer_notes = (
                "Không suy diễn nhãn từ tên tệp; cần dữ liệu đường cong (dt, dp, dp') "
                "hoặc nhãn chuyên gia/manifest kiểm toán độc lập."
            )

    labels = np.zeros(NUM_REGIMES, dtype=np.float32)
    for r in regimes:
        if r in FLOW_REGIMES:
            labels[FLOW_REGIMES.index(r)] = 1.0

    return regimes, reservoir_model, engineer_notes, labels


def evaluate_engineer_vs_ai(engineer_regimes: Sequence[str], model_regimes: Sequence[str]) -> Dict[str, Any]:
    """
    Đánh giá mức độ khớp giữa nhãn tham chiếu Kỹ sư/Manifest và dự đoán AI.
    Nếu không có nhãn tham chiếu độc lập (`len(engineer_regimes) == 0`), trả về `UNVERIFIED`.
    """
    set_eng = set(engineer_regimes)
    set_ai = set(model_regimes)

    if len(set_eng) == 0:
        return {
            'jaccard_similarity_pct': 0.0,
            'precision_pct': 0.0,
            'recall_pct': 0.0,
            'f1_score': 0.0,
            'match_status': "UNVERIFIED (Chưa có nhãn chuẩn độc lập)",
            'status_code': "UNVERIFIED",
            'common_regimes': [],
            'engineer_only': [],
            'ai_only': sorted(set_ai),
        }

    intersection = set_eng.intersection(set_ai)
    union = set_eng.union(set_ai)

    jaccard = len(intersection) / len(union) if union else 1.0
    precision = len(intersection) / len(set_ai) if set_ai else 0.0
    recall = len(intersection) / len(set_eng) if set_eng else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    if set_ai == set_eng:
        match_status = "FULL MATCH (Khớp chính xác toàn bộ tập nhãn)"
        status_code = "FULL"
    elif jaccard >= 0.65:
        match_status = "HIGH MATCH (Khớp cao - một phần)"
        status_code = "HIGH"
    elif jaccard >= 0.40:
        match_status = "PARTIAL MATCH (Khớp một phần)"
        status_code = "PARTIAL"
    else:
        match_status = "MISMATCH (Chưa khớp)"
        status_code = "MISMATCH"

    return {
        'jaccard_similarity_pct': round(jaccard * 100.0, 1),
        'precision_pct': round(precision * 100.0, 1),
        'recall_pct': round(recall * 100.0, 1),
        'f1_score': round(f1, 3),
        'match_status': match_status,
        'status_code': status_code,
        'common_regimes': sorted(intersection),
        'engineer_only': sorted(set_eng - set_ai),
        'ai_only': sorted(set_ai - set_eng),
    }
