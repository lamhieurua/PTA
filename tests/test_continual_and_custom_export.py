"""
Bộ kiểm thử đơn vị cho:
1. Động cơ Tự học Thực địa Liên tục & Chống quên thảm khốc (ContinualFieldLearner, PhysicsConsistencyValidator,
   BalancedExperienceReplayPool, ElasticWeightConsolidation - ANTIGRAVITY.md Mục 4 & 8.4).
2. Mô-đun scientific_pipeline_upgrade (locate_iarf_window_strict, compute_uq_95ci_bounds - ANTIGRAVITY.md Mục 5).
3. Cơ chế tùy biến tự động thêm hoặc loại bỏ bớt các chi tiết kỹ thuật khi xuất kết quả và tệp Excel
   (export_options: 'auto', 'full', 'compact', 'custom' trên Excel, Markdown, HTML, JSON, CSV).
"""

import os
import json
import numpy as np
import openpyxl
import pytest

from src.utils.continual_field_learning import (
    PhysicsConsistencyValidator,
    BalancedExperienceReplayPool,
    ElasticWeightConsolidation,
    ContinualFieldLearner,
)
from src.utils.scientific_pipeline_upgrade import (
    locate_iarf_window_strict,
    compute_uq_95ci_bounds,
)
from src.utils.excel_exporter import (
    export_engineer_verification_workbook,
    resolve_export_options,
)
from src.agents.coordinator_agent import PTACoordinatorAgent
from src.data.generator import FLOW_REGIMES


def test_physics_consistency_validator_and_replay_pool():
    t = np.logspace(-2, 2, 128)
    derv = np.full(128, 20.0)
    derv[:30] = 20.0 * (t[:30] / t[29])  # WBS slope +1
    dp = np.cumsum(derv * np.gradient(np.log(t)))

    res = PhysicsConsistencyValidator.validate_regime_slopes(t, dp, derv, ["WBS", "IARF"])
    assert 0.70 <= res["physics_score"] <= 1.0
    assert "WBS" in res["regime_physics_scores"]
    assert "IARF" in res["regime_physics_scores"]

    pool = BalancedExperienceReplayPool(seq_len=128)
    rx, ry = pool.sample_batch()
    assert rx.shape == (8, 2, 128)
    assert ry.shape == (8, 8)


def test_scientific_pipeline_upgrade_iarf_and_uq():
    t = np.logspace(-2, 2, 128)
    derv = np.full(128, 18.5)
    derv[:25] = np.linspace(2.0, 18.5, 25)
    t_s, t_e, dp_iarf, m_semi = locate_iarf_window_strict(t, derv, prob_iarf=0.95, slope_tol=0.08)
    assert t_e > t_s
    assert abs(dp_iarf - 18.5) < 1.0
    assert abs(m_semi - 2.302585 * dp_iarf) < 0.05

    ci_l, ci_h, rel_u = compute_uq_95ci_bounds(1000.0, agent_discrepancy=0.05)
    assert abs(rel_u - 0.098) < 1e-3
    assert ci_l < 1000.0 < ci_h


def test_continual_field_learner_ingest_and_ewc(tmp_path):
    coord = PTACoordinatorAgent(device="cpu")
    coord.resnet_agent.model_path = str(tmp_path / "r_ewc.pth")
    coord.transformer_agent.model_path = str(tmp_path / "t_ewc.pth")
    if getattr(coord, "mamba_agent", None) is not None:
        coord.mamba_agent.model_path = str(tmp_path / "m_ewc.pth")
    if getattr(coord, "kan_agent", None) is not None:
        coord.kan_agent.model_path = str(tmp_path / "k_ewc.pth")
    hist_file = str(tmp_path / "cl_history.json")
    weights_file = str(tmp_path / "adapted_weights.pth")
    learner = ContinualFieldLearner(coord, history_path=hist_file, adapted_weights_path=weights_file)

    t = np.logspace(-2, 2, 80)
    derv = np.full(80, 22.0)
    derv[:20] = np.linspace(3.0, 22.0, 20)
    dp = np.cumsum(derv * np.gradient(np.log(t))) + 5.0

    # 1. Chế độ chỉ chẩn đoán & phân luồng (auto_adapt=False)
    rec1 = learner.ingest_new_field_well(t, dp, well_name="well_test_01", auto_adapt=False)
    assert "routing_branch" in rec1
    assert "physics_score" in rec1
    assert rec1["adaptation_executed"] is False

    # 2. Chế độ kỹ sư ghi đè có kích hoạt EWC + Replay + Safety Guardrail
    rec2 = learner.ingest_new_field_well(
        t, dp, well_name="well_test_02", engineer_override=["WBS", "IARF"], auto_adapt=True
    )
    assert rec2["adaptation_executed"] is True
    assert rec2["routing_branch"] == "Branch_B_Engineer_Override_Supervised"
    assert os.path.exists(hist_file)


def test_excel_exporter_auto_full_vs_compact_and_custom(tmp_path):
    t = np.logspace(-2, 2, 30)
    dp = 40.0 * np.log10(t + 1.0) + 10.0
    derv = np.full(30, 18.0)
    sample_data = {
        "file_name": "well_custom_test.csv",
        "curve_info": {"t_grid": t, "dp_res": dp, "derv_res": derv},
        "physics_parameters": {
            "kh": 1450.0,
            "k": 48.3,
            "skin": 1.5,
            "wellbore_storage_bbl_psi": 0.012,
            "dimensionless_storage_CD": 950.0,
            "radius_of_investigation_ft": 1120.0,
            "apparent_wellbore_radius_ft": 0.08,
            "iarf_derivative_level_psi": 18.0,
            "relative_uncertainty_pct": 5.5,
        },
        "resnet_probs": {r: (0.92 if r in ["WBS", "IARF"] else 0.04) for r in FLOW_REGIMES},
        "trans_probs": {r: (0.94 if r in ["WBS", "IARF"] else 0.03) for r in FLOW_REGIMES},
        "mamba_probs": {r: (0.91 if r in ["WBS", "IARF"] else 0.05) for r in FLOW_REGIMES},
    }

    # A. Xuất ở chế độ Auto/Full (mặc định): có đầy đủ 15 cột Sheet 1, Input Deck Master trên Sheet 2, 4-Agent Dynamic Entropy trên Sheet 3, và Sheet 4 Nodal
    full_xlsx = str(tmp_path / "full_master.xlsx")
    export_engineer_verification_workbook(sample_data, full_xlsx, export_options={"mode": "full"})
    wb_full = openpyxl.load_workbook(full_xlsx)
    assert "Khai_Thac_Nodal" in wb_full.sheetnames
    ws1_f = wb_full["Du_Lieu_Va_Tinh_Toan"]
    assert ws1_f.max_column == 15
    ws2_f = wb_full["Ket_Qua_Thong_So_Via"]
    assert ws2_f.max_column == 8
    # Kiểm tra công thức giải tích Master Spec tại dòng 17..21 của Sheet 2
    assert str(ws2_f.cell(17, 6).value).startswith("=162.6*")
    assert str(ws2_f.cell(19, 6).value).startswith("=1.1513*")
    assert str(ws2_f.cell(20, 6).value).startswith("=0.8935*")
    assert str(ws2_f.cell(21, 6).value).startswith("=0.029*SQRT(")

    ws3_f = wb_full["Xac_Suat_Dong_Chay"]
    assert ws3_f.max_column == 15
    assert ws3_f.cell(1, 5).value == "WaveletKAN1D_Calib_Prob"
    assert ws3_f.cell(1, 6).value == "Pre_Gate_Entropy_Ensemble"
    assert ws3_f.cell(1, 15).value == "Diem_Nhat_Quan_Vat_Ly_Slope"
    assert ws3_f.cell(2, 6).value == "=$B$16*B2+$C$16*C2+$D$16*D2+$E$16*E2"
    assert "Fixed-Weight Reference" in str(ws3_f.cell(18, 1).value)

    # B. Xuất ở chế độ Compact (loại bỏ bớt các bảng/cột mở rộng theo yêu cầu người dùng)
    compact_xlsx = str(tmp_path / "compact_core.xlsx")
    export_engineer_verification_workbook(sample_data, compact_xlsx, export_options={"mode": "compact"})
    wb_comp = openpyxl.load_workbook(compact_xlsx)
    assert "Khai_Thac_Nodal" not in wb_comp.sheetnames
    ws1_c = wb_comp["Du_Lieu_Va_Tinh_Toan"]
    assert ws1_c.max_column == 7  # Chỉ giữ 7 cột cốt lõi A..G
    ws2_c = wb_comp["Ket_Qua_Thong_So_Via"]
    assert ws2_c.max_column == 6  # Loại bỏ 2 cột 95% CI và loại bỏ Input Deck mở rộng
    assert ws2_c.max_row == 13
    ws3_c = wb_comp["Xac_Suat_Dong_Chay"]
    assert ws3_c.max_column == 13  # 13 cột cốt lõi 4-Agent Dynamic Entropy (bỏ độ dốc lý thuyết & điểm vật lý)
