"""
Unit Tests for Data Ingestion Flexibility & Variable Sample Counts in PTA FlowRegime Studio.
Kiểm thử tính linh hoạt dữ liệu không cố định số lượng điểm đo:
1. Dữ liệu thử vỉa thực tế 21 điểm (PBU shut-in tại t=0, P=3534).
2. Dữ liệu siêu ít điểm đo (N = 3 điểm, N = 4 điểm).
3. Dữ liệu phân tách dấu chấm phẩy (;) và số thập phân kiểu Việt Nam (0,15).
4. Dữ liệu không có tiêu đề (headerless numeric columns).
5. Tệp định dạng bảng tính Excel (.xlsx).
6. Tệp tiêu đề tiếng Việt (thời gian (giờ), áp suất (psia)).
7. Luồng phân tích đa tác tử hoàn chỉnh AnalysisWorker chạy thành công.
"""

import os
import pytest
import numpy as np
import pandas as pd
from src.data.preprocessor import (
    extract_clean_welltest_curves,
    read_any_welltest_file,
    ensure_positive_delta_p,
    log_resample_curve,
)
from src.ui.desktop_app import AnalysisWorker

USER_PBU_CSV = """time_hours,pressure_psia
0,3534
0.15,3680
0.2,3723
0.3,3800
0.4,3866
0.5,3920
1,4103
2,4250
4,4320
6,4340
7,4344
8,4350
12,4364
16,4373
20,4379
24,4384
30,4393
40,4398
50,4402
60,4405
72,4407"""


def test_user_actual_pbu_dataset(tmp_path):
    """Kiểm tra tệp dữ liệu 21 điểm của người dùng với mốc t=0."""
    csv_file = str(tmp_path / "user_test.csv")
    with open(csv_file, "w", encoding="utf-8") as f:
        f.write(USER_PBU_CSV)

    dt, dp, der = extract_clean_welltest_curves(csv_file)
    assert dt is not None
    assert len(dt) == 20
    assert len(dp) == 20
    assert len(der) == 20
    # Điểm delta P đầu tiên phải là 3680 - 3534 = 146.0 psia
    assert np.isclose(dp[0], 146.0)
    assert np.all(dp > 0)
    assert np.all(der > 0)


def test_sparse_dataset_3_points(tmp_path):
    """Kiểm tra khả năng tiếp nhận dữ liệu đo thưa chỉ có 3 điểm."""
    csv_file = str(tmp_path / "sparse_3pts.csv")
    with open(csv_file, "w", encoding="utf-8") as f:
        f.write("time,pressure\n0.5,100\n2.0,250\n10.0,400\n")

    dt, dp, der = extract_clean_welltest_curves(csv_file)
    assert dt is not None
    assert len(dt) == 3
    assert len(dp) == 3
    assert len(der) == 3

    # Resample sang 128 điểm vẫn trơn tru
    t_grid, p_res, d_res = log_resample_curve(dt, dp, der, target_points=128)
    assert len(t_grid) == 128
    assert len(p_res) == 128
    assert len(d_res) == 128


def test_sparse_dataset_4_points_with_t0(tmp_path):
    """Kiểm tra tệp 4 điểm có mốc t=0 ban đầu."""
    csv_file = str(tmp_path / "sparse_4pts_t0.csv")
    with open(csv_file, "w", encoding="utf-8") as f:
        f.write("t,p\n0,3000\n1,3200\n5,3500\n15,3800\n")

    dt, dp, der = extract_clean_welltest_curves(csv_file)
    assert dt is not None
    assert len(dt) == 3
    assert np.isclose(dp[0], 200.0)
    assert np.isclose(dp[1], 500.0)
    assert np.isclose(dp[2], 800.0)


def test_semicolon_and_decimal_comma(tmp_path):
    """Kiểm tra tệp phân tách bằng dấu chấm phẩy và số thập phân kiểu Việt Nam/Châu Âu (0,15)."""
    csv_file = str(tmp_path / "vietnam_format.csv")
    content = "thời gian (giờ);áp suất (psia)\n0;3534\n0,15;3680\n0,2;3723\n0,3;3800\n"
    with open(csv_file, "w", encoding="utf-8") as f:
        f.write(content)

    dt, dp, der = extract_clean_welltest_curves(csv_file)
    assert dt is not None
    assert len(dt) == 3
    assert np.isclose(dp[0], 146.0)


def test_headerless_numeric_file(tmp_path):
    """Kiểm tra tệp dữ liệu số thuần túy không có dòng tiêu đề header."""
    csv_file = str(tmp_path / "no_header.dat")
    content = "0,3534\n0.15,3680\n0.2,3723\n0.3,3800\n"
    with open(csv_file, "w", encoding="utf-8") as f:
        f.write(content)

    dt, dp, der = extract_clean_welltest_curves(csv_file)
    assert dt is not None
    assert len(dt) == 3
    assert np.isclose(dp[0], 146.0)


def test_excel_file_support(tmp_path):
    """Kiểm tra khả năng đọc trực tiếp tệp Excel (.xlsx)."""
    xlsx_file = str(tmp_path / "well_test_data.xlsx")
    df = pd.DataFrame({
        "time_hours": [0, 0.15, 0.2, 0.3, 1.0, 5.0, 24.0],
        "pressure_psia": [3534, 3680, 3723, 3800, 4103, 4330, 4384]
    })
    df.to_excel(xlsx_file, index=False)

    dt, dp, der = extract_clean_welltest_curves(xlsx_file)
    assert dt is not None
    assert len(dt) == 6
    assert np.isclose(dp[0], 146.0)


def test_analysis_worker_full_pipeline(tmp_path):
    """Kiểm tra toàn bộ luồng AnalysisWorker trên dữ liệu người dùng."""
    csv_file = str(tmp_path / "pbu_worker_test.csv")
    with open(csv_file, "w", encoding="utf-8") as f:
        f.write(USER_PBU_CSV)

    res_box = {}

    def on_finished(res):
        res_box["data"] = res

    def on_error(err):
        res_box["error"] = err

    worker = AnalysisWorker(csv_file)
    worker.finished_signal.connect(on_finished)
    worker.error_signal.connect(on_error)
    worker.run()

    assert "error" not in res_box, f"Lỗi xảy ra trong AnalysisWorker: {res_box.get('error')}"
    assert "data" in res_box
    res = res_box["data"]
    assert res["dominant_regime"] is not None
    assert len(res["detected_regimes"]) >= 1
    assert "permeability_md" in res["physics_parameters"]
    assert "review_commentary" in res
    rev = res["review_commentary"]
    assert "section_1_data_quality" in rev
    assert "section_2_flow_dynamics" in rev
    assert "section_3_ai_consensus" in rev
    assert "section_4_reservoir_physics" in rev
    assert "section_5_recommendations" in rev
    assert "full_commentary_text" in rev

    # Kiểm tra xuất Báo cáo PDF Phân tích Chuyên sâu 5 trang (kèm Trang 5 của Tác tử Nhận xét)
    from src.utils.pdf_exporter import export_comprehensive_pdf_report
    out_pdf = str(tmp_path / "deep_analysis_report.pdf")
    export_comprehensive_pdf_report(res, out_pdf)
    assert os.path.exists(out_pdf)
    assert os.path.getsize(out_pdf) > 25000
    with open(out_pdf, "rb") as pf:
        pdf_bytes = pf.read()
    # Xác nhận tệp PDF có đủ 5 trang
    assert pdf_bytes.count(b"/Type /Page\n") >= 5 or pdf_bytes.count(b"/Type /Page") >= 5


def test_xlsx_stdlib_fallback_and_banner_rows(tmp_path):
    """Kiểm tra bộ giải mã .xlsx thuần Python (không phụ thuộc openpyxl) và bỏ qua dòng tiêu đề gộp ở đầu."""
    from src.data.preprocessor import _read_xlsx_stdlib_fallback
    xlsx_banner = str(tmp_path / "banner_welltest.xlsx")
    rows = [
        ["BÁO CÁO ĐO ÁP SUẤT ĐÁY GIẾNG SLIDE 38", None, None],
        ["Ngày khảo sát: 2026", None, None],
        ["time_hours", "pressure_psia", "Ghi chú"],
        [0, 3534, "Đóng giếng"],
        [0.15, 3680, ""],
        [0.3, 3800, ""],
        [1.0, 4103, ""],
        [6.0, 4340, ""],
        [24.0, 4384, ""],
        [72.0, 4407, ""],
    ]
    pd.DataFrame(rows).to_excel(xlsx_banner, index=False, header=False)

    # 1. Kiểm tra trực tiếp stdlib XML parser
    df_std = _read_xlsx_stdlib_fallback(xlsx_banner)
    assert df_std is not None
    assert len(df_std) == 7

    # 2. Kiểm tra extract_clean_welltest_curves trên file Excel có dòng banner đầu trang
    dt, dp, der = extract_clean_welltest_curves(xlsx_banner)
    assert dt is not None
    assert len(dt) == 6
    assert np.isclose(dp[0], 146.0)


def test_custom_reservoir_inputs_propagation(tmp_path):
    """Kiểm tra thông số giếng & vỉa tùy chỉnh (ReservoirInputDialog) truyền xuyên suốt tới tính toán k, S và Excel."""
    from src.utils.excel_exporter import export_engineer_verification_workbook
    csv_file = str(tmp_path / "custom_res_well.csv")
    with open(csv_file, "w", encoding="utf-8") as f:
        f.write(USER_PBU_CSV)

    custom_in = {
        "q_bpd": 2400.0,
        "B_rb_stb": 1.32,
        "mu_cp": 0.95,
        "h_ft": 80.0,
        "phi": 0.21,
        "ct_psi_inv": 1.5e-5,
        "rw_ft": 0.354,
        "t_producing_hr": 240.0,
    }
    box = {}
    worker = AnalysisWorker(csv_file, reservoir_inputs=custom_in)
    worker.finished_signal.connect(lambda r: box.update({"res": r}))
    worker.run()

    assert "res" in box
    params = box["res"]["physics_parameters"]
    assert params["input_deck"]["q_bpd"] == 2400.0
    assert params["input_deck"]["h_ft"] == 80.0

    out_xlsx = str(tmp_path / "custom_res_verify.xlsx")
    export_engineer_verification_workbook(box["res"], out_xlsx)
    assert os.path.exists(out_xlsx)
    assert os.path.getsize(out_xlsx) > 5000

