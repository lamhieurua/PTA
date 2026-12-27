"""
Bộ kiểm thử đơn vị cho Mô-đun Xuất Excel Kiểm Thử Kỹ Sư (Engineer Verification Excel).
Kiểm tra:
1. Tạo tệp Excel thành công với dữ liệu thử vỉa và thủy động lực học.
2. Cấu trúc bảng tính: Chỉ chứa Data, Cột tính toán, Bảng kết quả định lượng.
3. Nhúng biểu đồ native ScatterChart với thang đo Log-Log (cơ số 10).
4. Không chứa các ghi chú diễn giải lan man ngoài lề.
"""

import os
import pytest
import numpy as np
import openpyxl

from src.utils.excel_exporter import export_engineer_verification_workbook
from src.data.generator import FLOW_REGIMES


@pytest.fixture
def sample_diagnostic_data():
    t = np.logspace(-2, 2, 50)
    dp = 50.0 * np.log(1.0 + 10.0 * t)
    derv = t * (500.0 / (1.0 + 10.0 * t))
    
    return {
        'file_name': 'test_well_vsp_01.csv',
        'curve_info': {
            't_grid': t,
            'dp_res': dp,
            'derv_res': derv
        },
        'physics_parameters': {
            'kh': 1250.0,
            'k': 25.5,
            'skin': 2.1,
            'wellbore_storage_bbl_psi': 0.015,
            'dimensionless_storage_CD': 1200.0,
            'radius_of_investigation_ft': 850.0,
            'apparent_wellbore_radius_ft': 0.045,
            'fracture_half_length_ft': 150.0,
            'storativity_ratio_omega': 0.05,
            'interporosity_flow_lambda': 1e-6,
            'fault_distance_ft': 350.0
        },
        'resnet_probs': {r: 0.1 for r in FLOW_REGIMES},
        'trans_probs': {r: 0.1 for r in FLOW_REGIMES},
        'mamba_probs': {r: 0.1 for r in FLOW_REGIMES},
        'consensus_probs': {r: (0.95 if r in ['WBS', 'IARF'] else 0.05) for r in FLOW_REGIMES},
        'nodal_info': {
            'q_rates': [0, 500, 1000, 1500, 2000],
            'pwf_ipr': [3500, 3100, 2600, 2000, 1200],
            'pwf_vlp': [1800, 1950, 2150, 2450, 2850]
        }
    }


def test_export_engineer_verification_workbook_creates_file(tmp_path, sample_diagnostic_data):
    out_file = str(tmp_path / "test_verification.xlsx")
    res_path = export_engineer_verification_workbook(sample_diagnostic_data, out_file)
    
    assert os.path.exists(res_path)
    assert os.path.getsize(res_path) > 1000


def test_excel_structure_and_sheets(tmp_path, sample_diagnostic_data):
    out_file = str(tmp_path / "test_structure.xlsx")
    export_engineer_verification_workbook(sample_diagnostic_data, out_file)
    
    wb = openpyxl.load_workbook(out_file)
    
    # Kiểm tra các sheet bắt buộc
    expected_sheets = ["Du_Lieu_Va_Tinh_Toan", "Ket_Qua_Thong_So_Via", "Xac_Suat_Dong_Chay", "Khai_Thac_Nodal"]
    for s_name in expected_sheets:
        assert s_name in wb.sheetnames
        
    # Sheet 1: Data và các cột tính toán (15 cột đầy đủ gồm raw & cờ đạo hàm không dương)
    ws1 = wb["Du_Lieu_Va_Tinh_Toan"]
    assert ws1.cell(1, 1).value == "Thoi_Gian_dt_hr"
    assert ws1.cell(1, 2).value == "Chenh_Ap_dp_psi"
    assert ws1.cell(1, 3).value == "Dao_Ham_Bourdet_psi"
    assert ws1.cell(1, 4).value == "Log10_dt"
    assert ws1.cell(1, 5).value == "Log10_dp"
    assert ws1.cell(1, 6).value == "Log10_Dao_Ham"
    assert ws1.cell(1, 7).value == "Ty_So_dp_chia_derv"
    assert ws1.cell(1, 8).value == "Do_Doc_Dao_Ham_LogLog"
    assert ws1.cell(1, 9).value == "Do_Doc_Chenh_Ap_LogLog"
    assert ws1.cell(1, 10).value == "Dao_Ham_Tho_Kiem_Chung_psi"
    assert ws1.cell(1, 11).value == "Do_Lech_Bourdet_vs_Tho_Phan_Tram"
    assert ws1.cell(1, 12).value == "Thoi_Gian_Tuong_Duong_Agarwal_hr"
    assert ws1.cell(1, 13).value == "Ty_So_Thoi_Gian_Horner"
    assert ws1.cell(1, 14).value == "Dao_Ham_Bourdet_Tho_Raw_psi"
    assert ws1.cell(1, 15).value == "Co_Dao_Ham_Khong_Duong"
    
    # Kiểm tra các ô tính toán chứa công thức Excel native
    assert str(ws1.cell(2, 4).value).startswith("=LOG10(")
    assert str(ws1.cell(2, 5).value).startswith("=LOG10(")
    assert str(ws1.cell(2, 6).value).startswith("=LOG10(")
    assert str(ws1.cell(2, 7).value).startswith("=B2/")
    assert str(ws1.cell(3, 8).value).startswith("=(F3-F2)/")
    assert str(ws1.cell(3, 9).value).startswith("=(E3-E2)/")
    assert str(ws1.cell(3, 10).value).startswith("=A3*(B3-B2)/")
    assert str(ws1.cell(3, 11).value).startswith("=ABS(J3-C3)/")
    assert str(ws1.cell(2, 12).value).startswith("=(")
    assert str(ws1.cell(2, 13).value).startswith("=(")
    assert str(ws1.cell(2, 15).value).startswith("=IF(N2<=0")
    
    # Kiểm tra số dòng dữ liệu
    assert ws1.max_row == 51  # 1 header + 50 rows
    
    # Kiểm tra biểu đồ nhúng (Native Chart)
    assert len(ws1._charts) >= 1
    chart1 = ws1._charts[0]
    assert "Bourdet" in str(chart1.title)
    assert chart1.x_axis.scaling.logBase == 10
    assert chart1.y_axis.scaling.logBase == 10
    assert len(chart1.series) == 2  # dp và derv


def test_excel_parameters_and_probabilities(tmp_path, sample_diagnostic_data):
    out_file = str(tmp_path / "test_params.xlsx")
    export_engineer_verification_workbook(sample_diagnostic_data, out_file)
    
    wb = openpyxl.load_workbook(out_file)
    
    # Sheet 2: Thông số vỉa
    ws2 = wb["Ket_Qua_Thong_So_Via"]
    assert ws2.cell(1, 1).value == "Thong_So"
    assert ws2.cell(1, 2).value == "Ky_Hieu"
    assert ws2.cell(1, 3).value == "Gia_Tri"
    assert ws2.cell(1, 4).value == "Don_Vi"
    assert ws2.cell(1, 5).value == "Cong_Thuc_Khai_Niem"
    assert ws2.cell(1, 6).value == "Cong_Thuc_Excel_Truc_Tiep"
    assert ws2.cell(1, 7).value == "Can_Duoi_95CI_Min"
    assert ws2.cell(1, 8).value == "Can_Tren_95CI_Max"
    
    # Kiểm tra giá trị kh (70.6 trên ln t_e), k, skin và công thức Excel trực tiếp + 95% CI
    assert ws2.cell(2, 2).value == "kh"
    assert ws2.cell(2, 3).value == 1250.0
    assert str(ws2.cell(2, 6).value).startswith("=70.6*")
    assert str(ws2.cell(2, 7).value).startswith("=C2*")
    assert str(ws2.cell(2, 8).value).startswith("=C2*")
    assert ws2.cell(3, 2).value == "k"
    assert ws2.cell(3, 3).value == 25.5
    assert str(ws2.cell(3, 6).value).startswith("=C2/")
    assert str(ws2.cell(6, 6).value).startswith("=0.8936*")
    assert str(ws2.cell(7, 6).value).startswith("=C6*EXP(")
    assert str(ws2.cell(9, 6).value).startswith("=0.354*EXP(")
    
    # Sheet 3: Xác suất 4 tác tử + Dynamic Shannon Entropy (primary) & Fixed-Weight Reference (secondary)
    ws3 = wb["Xac_Suat_Dong_Chay"]
    assert ws3.cell(1, 1).value == "Che_Do_Dong_Chay"
    assert ws3.cell(1, 2).value == "ResNet1D_Calib_Prob"
    assert ws3.cell(1, 3).value == "Transformer1D_Calib_Prob"
    assert ws3.cell(1, 4).value == "Mamba1D_Calib_Prob"
    assert ws3.cell(1, 5).value == "WaveletKAN1D_Calib_Prob"
    assert ws3.cell(1, 6).value == "Pre_Gate_Entropy_Ensemble"
    assert ws3.cell(1, 7).value == "Physics_Gate_Delta"
    assert ws3.cell(1, 8).value == "Final_Consensus_Prob"
    assert ws3.cell(1, 9).value == "Calibrated_Threshold"
    assert ws3.cell(1, 10).value == "Nhan_Ket_Luan_0_hoac_1"
    assert ws3.cell(1, 11).value == "Xep_Hang_Xac_Suat"
    assert ws3.cell(1, 12).value == "Trang_Thai_Danh_Gia"
    assert ws3.cell(1, 13).value == "Do_Lech_Max_Min_4_Model"
    
    # Kiểm tra các ô công thức động 4 tác tử tham chiếu hàng 16
    wbs_row = next(r for r in range(2, 10) if ws3.cell(r, 1).value == "WBS")
    assert ws3.cell(wbs_row, 6).value == f"=$B$16*B{wbs_row}+$C$16*C{wbs_row}+$D$16*D{wbs_row}+$E$16*E{wbs_row}"
    assert ws3.cell(wbs_row, 8).value == f"=F{wbs_row}+G{wbs_row}"
    assert ws3.cell(wbs_row, 10).value == f"=IF(H{wbs_row}>=I{wbs_row}, 1, 0)"
    assert str(ws3.cell(wbs_row, 11).value).startswith(f"=RANK(H{wbs_row}")
    assert str(ws3.cell(wbs_row, 12).value).startswith(f'=IF(J{wbs_row}=1')
    assert ws3.cell(wbs_row, 13).value == f"=MAX(B{wbs_row}:E{wbs_row})-MIN(B{wbs_row}:E{wbs_row})"
    
    # Kiểm tra dòng tổng kết (Hàng 10)
    assert ws3.cell(10, 1).value == "TONG_HOP_THONG_KE"
    assert str(ws3.cell(10, 8).value).startswith("=AVERAGE(H2:H9)")
    assert str(ws3.cell(10, 10).value).startswith("=SUM(J2:J9)")

    # Kiểm tra khối trọng số động (Row 12..16) và khối đối chiếu "Fixed-Weight Reference" (Row 18..26)
    assert ws3.cell(16, 1).value == "Dynamic_Entropy_Weight_w_k"
    assert ws3.cell(16, 2).value == "=B15/$F$15"
    assert "Fixed-Weight Reference" in str(ws3.cell(18, 1).value)
    assert ws3.cell(19, 3).value == "=0.35*B2+0.40*C2+0.25*D2"


def test_excel_nodal_chart(tmp_path, sample_diagnostic_data):
    out_file = str(tmp_path / "test_nodal.xlsx")
    export_engineer_verification_workbook(sample_diagnostic_data, out_file)
    
    wb = openpyxl.load_workbook(out_file)
    ws4 = wb["Khai_Thac_Nodal"]
    assert len(ws4._charts) >= 1
    chart_nodal = ws4._charts[0]
    assert "Nodal" in str(chart_nodal.title)
    assert len(chart_nodal.series) == 2  # IPR and VLP
    
    # Kiểm tra công thức trong Sheet 4 (bao gồm kiểm tra ổn định dVLP/dq > dIPR/dq)
    assert ws4.cell(1, 4).value == "Chenh_Lech_Ap_Suat_IPR_VLP_psi"
    assert ws4.cell(1, 5).value == "Trang_Thai_Khai_Thac"
    assert ws4.cell(1, 6).value == "Chi_So_PI_STBD_psi"
    assert ws4.cell(1, 7).value == "Dao_Ham_dIPR_dq"
    assert ws4.cell(1, 8).value == "Dao_Ham_dVLP_dq"
    assert ws4.cell(1, 9).value == "Kiem_Tra_On_Dinh_Nut"
    assert str(ws4.cell(2, 4).value).startswith("=B2 - C2")
    assert str(ws4.cell(2, 5).value).startswith('=IF(D2>=0')
    assert str(ws4.cell(2, 6).value).startswith('=IF(A2>0')
    assert "GIAO_DIEM_ON_DINH" in str(ws4.cell(3, 9).value)


def test_excel_vs_coordinator_parity_under_1e6(tmp_path):
    """Đảm bảo công thức Excel Sheet 3 tái tạo chính xác PTACoordinatorAgent.diagnose_consensus() với sai số < 1e-6."""
    from src.agents.coordinator_agent import PTACoordinatorAgent

    t = np.logspace(-2, 2, 64)
    derv = np.full(64, 18.0)
    derv[:15] = 18.0 * (t[:15] / t[14])
    dp = np.cumsum(derv * np.gradient(np.log(t))) + 5.0

    coord = PTACoordinatorAgent(device="cpu", enable_mamba=True, enable_kan=True)
    diag = coord.diagnose_consensus(t, dp, bourdet_dp=derv)

    bundle = {
        "file_name": "parity_check.csv",
        "curve_info": {"t_grid": t, "dp_res": dp, "derv_res": derv},
        "physics_parameters": diag["physics_parameters"],
        "resnet_probs": diag["agent_details"]["resnet_expert"]["predictions"],
        "trans_probs": diag["agent_details"]["transformer_expert"]["predictions"],
        "mamba_probs": diag["agent_details"]["mamba_expert"]["predictions"],
        "kan_probs": diag["agent_details"]["kan_expert"]["predictions"],
        "consensus_probs": diag["consensus_predictions"],
        "pre_gate_consensus_predictions": diag["pre_gate_consensus_predictions"],
        "gate_adjustments": diag["gate_adjustments"],
        "class_thresholds_used": diag["class_thresholds_used"],
        "temperatures_used": diag["temperatures_used"],
        "weight_info": diag["weight_info"],
        "detected_regimes": diag["consensus_regimes"],
    }
    out_file = str(tmp_path / "parity.xlsx")
    export_engineer_verification_workbook(bundle, out_file)

    wb = openpyxl.load_workbook(out_file)
    ws3 = wb["Xac_Suat_Dong_Chay"]

    # Đánh giá đúng công thức Excel ghi trong Rows 14..16 và Rows 2..9
    h_vals = [float(ws3.cell(14, c).value) for c in (2, 3, 4, 5)]
    priors = [0.30, 0.35, 0.20, 0.15]
    unnorm = [p * float(np.exp(-1.5 * h)) for p, h in zip(priors, h_vals)]
    w_excel = [u / sum(unnorm) for u in unnorm]

    w_app = [
        float(diag["weight_info"]["resnet"]),
        float(diag["weight_info"]["transformer"]),
        float(diag["weight_info"]["mamba"]),
        float(diag["weight_info"]["kan"]),
    ]
    assert max(abs(a - b) for a, b in zip(w_excel, w_app)) < 1e-6

    max_pre_diff = 0.0
    max_fin_diff = 0.0
    for row_i in range(2, 10):
        reg = ws3.cell(row_i, 1).value
        probs = [float(ws3.cell(row_i, c).value) for c in (2, 3, 4, 5)]
        pre_excel = sum(w * p for w, p in zip(w_excel, probs))
        g_delta = float(ws3.cell(row_i, 7).value)
        fin_excel = pre_excel + g_delta
        th_excel = float(ws3.cell(row_i, 9).value)

        pre_app = float(diag["pre_gate_consensus_predictions"][reg])
        fin_app = float(diag["consensus_predictions"][reg])
        max_pre_diff = max(max_pre_diff, abs(pre_excel - pre_app))
        max_fin_diff = max(max_fin_diff, abs(fin_excel - fin_app))

        lbl_excel = 1 if fin_excel >= th_excel else 0
        lbl_app = 1 if reg in diag["consensus_regimes"] else 0
        assert lbl_excel == lbl_app, f"Mismatch label for {reg}: excel={lbl_excel} app={lbl_app}"

    assert max_pre_diff < 1e-6
    assert max_fin_diff < 1e-6
