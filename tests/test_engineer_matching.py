"""
Unit Tests cho Bộ Tri Thức Kỹ Sư Thử Vỉa (Engineer Ground Truth) & Đánh Giá Đối Chiếu AI vs Kỹ Sư.
Kiểm tra:
1. get_engineer_ground_truth: nhận diện chính xác nhãn chế độ dòng chảy và mô hình vỉa vật lý.
2. evaluate_engineer_vs_ai: tính toán các chỉ số Jaccard, Precision, Recall, F1 và phân loại trạng thái khớp (FULL, HIGH, PARTIAL, MISMATCH).
"""

import numpy as np
import pytest
from src.agents.engineer_matching import get_engineer_ground_truth, evaluate_engineer_vs_ai
from src.data.generator import FLOW_REGIMES

def test_anti_filename_leakage_pure_iarf_named_corner_fault():
    """Đảm bảo KHÔNG suy diễn nhãn từ tên tệp (ví dụ đường cong IARF thuần đặt tên corner_fault không được gán Sealing_Fault)."""
    t = np.logspace(-1, 3, 60)
    dp = 20.0 * np.log(t) + 100.0
    dp = np.maximum(dp, 1.0)
    derv = np.full_like(t, 20.0)

    regimes, model, notes, labels = get_engineer_ground_truth(
        "spe_synthetic_corner_fault.csv", t_clean=t, dp_clean=dp, bourdet_dp=derv
    )
    assert 'IARF' in regimes
    assert 'Sealing_Fault' not in regimes
    assert labels[FLOW_REGIMES.index('Sealing_Fault')] == 0.0
    assert "không suy từ tên tệp" in notes


def test_engineer_ground_truth_unverified_without_curve_or_manifest():
    regimes, model, notes, labels = get_engineer_ground_truth("spe_synthetic_corner_fault.csv")
    assert regimes == []
    assert "UNVERIFIED" in model or "Chưa có nhãn" in model
    assert len(labels) == 8
    assert np.all(labels == 0.0)


def test_engineer_ground_truth_manifest_lookup():
    manifest = {
        "well_demo_01.csv": {
            "regimes_multilabel": "WBS|Dual_Porosity|IARF",
            "source_type": "analytical",
            "label_source": "simulator_parameters",
            "verified_by": "unit_test",
        }
    }
    regimes, model, notes, labels = get_engineer_ground_truth("dir/well_demo_01.csv", manifest_lookup=manifest)
    assert regimes == ['WBS', 'Dual_Porosity', 'IARF']
    assert labels[FLOW_REGIMES.index('Dual_Porosity')] == 1.0
    assert labels[FLOW_REGIMES.index('Sealing_Fault')] == 0.0
    assert "analytical" in model


def test_engineer_ground_truth_curve_dual_porosity_and_constant_pressure():
    # Dual porosity (matrix -> fracture V-dip)
    t = np.logspace(-2, 3, 90)
    derv_dp = 20.0 - 11.0 * np.exp(-((np.log10(t) - 0.5) ** 2) / 0.12)
    dp_dp = np.cumsum(derv_dp * np.gradient(np.log(t))) + 5.0
    reg_dp, model_dp, _, lbl_dp = get_engineer_ground_truth(
        "random_file_xyz.csv", t_clean=t, dp_clean=dp_dp, bourdet_dp=derv_dp
    )
    assert 'Dual_Porosity' in reg_dp
    assert lbl_dp[FLOW_REGIMES.index('Dual_Porosity')] == 1.0
    assert "Hai Độ Xốp" in model_dp

    # Constant pressure (positive derivative falling with negative log-log slope late)
    derv_cp = np.where(t <= 10.0, 20.0, 20.0 * (10.0 / t) ** 0.9)
    dp_cp = np.cumsum(derv_cp * np.gradient(np.log(t))) + 5.0
    reg_cp, model_cp, _, lbl_cp = get_engineer_ground_truth(
        "another_name.csv", t_clean=t, dp_clean=dp_cp, bourdet_dp=derv_cp
    )
    assert 'Constant_Pressure' in reg_cp
    assert lbl_cp[FLOW_REGIMES.index('Constant_Pressure')] == 1.0
    assert "Áp Suất Không Đổi" in model_cp


def test_engineer_ground_truth_curve_nonpositive_deriv_not_constant_pressure():
    """Giá trị đạo hàm âm/0 do nhiễu không được tự gán thành biên áp suất không đổi (Constant_Pressure)."""
    t = np.logspace(-2, 2, 60)
    derv = np.full(60, 20.0)
    derv[-15:] = -5.0
    dp = np.linspace(10.0, 100.0, 60)
    regimes, _, notes, _ = get_engineer_ground_truth("noisy.csv", t_clean=t, dp_clean=dp, bourdet_dp=derv)
    assert 'Constant_Pressure' not in regimes
    assert "≤ 0" in notes

def test_evaluate_engineer_vs_ai_full_match():
    eng = ['WBS', 'IARF', 'Sealing_Fault']
    ai = ['WBS', 'IARF', 'Sealing_Fault']
    res = evaluate_engineer_vs_ai(eng, ai)
    assert res['status_code'] == 'FULL'
    assert res['jaccard_similarity_pct'] == 100.0
    assert res['precision_pct'] == 100.0
    assert res['recall_pct'] == 100.0
    assert res['f1_score'] == 1.0
    assert len(res['engineer_only']) == 0
    assert len(res['ai_only']) == 0

def test_evaluate_engineer_vs_ai_high_match():
    # Kỹ sư: 3 chế độ; AI phát hiện 2/3 chế độ (Jaccard = 2/3 = 66.7%)
    eng = ['WBS', 'IARF', 'Sealing_Fault']
    ai = ['WBS', 'IARF']
    res = evaluate_engineer_vs_ai(eng, ai)
    assert res['status_code'] == 'HIGH'
    assert res['jaccard_similarity_pct'] >= 65.0
    assert res['recall_pct'] == round(2/3 * 100, 1)
    assert res['precision_pct'] == 100.0

def test_evaluate_engineer_vs_ai_partial_and_mismatch():
    # Partial match: Jaccard trong khoảng [0.4, 0.65)
    eng = ['WBS', 'IARF', 'PSS', 'Sealing_Fault']
    ai = ['WBS', 'IARF']  # Jaccard = 2/4 = 50.0%
    res_partial = evaluate_engineer_vs_ai(eng, ai)
    assert res_partial['status_code'] == 'PARTIAL'
    assert 40.0 <= res_partial['jaccard_similarity_pct'] < 65.0
    
    # Mismatch: Jaccard < 0.4
    eng_m = ['Bilinear', 'Dual_Porosity']
    ai_m = ['Constant_Pressure']
    res_mismatch = evaluate_engineer_vs_ai(eng_m, ai_m)
    assert res_mismatch['status_code'] == 'MISMATCH'
    assert res_mismatch['jaccard_similarity_pct'] == 0.0
