"""
Kịch Bản Xuất Tệp Excel Kiểm Thử Kỹ Sư (Engineer Verification Excel CLI).
Cho phép tự động phân tích và tạo tệp Excel kiểm thử có nhúng biểu đồ ScatterChart native
cho bất kỳ tệp dữ liệu thử vỉa nào (Bạch Hổ, Volve, SPE, Petrobras...).

Cách dùng:
    python scripts/export_verification_excel.py --input data/raw/sample_field_test.csv --output reports/Kiem_Thu_Ket_Qua.xlsx
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Thêm đường dẫn project
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.agents.coordinator_agent import PTACoordinatorAgent
from src.utils.excel_exporter import export_engineer_verification_workbook
from src.utils.physics_parameters import estimate_reservoir_parameters


def run_export(input_file: str, output_file: str):
    print("=" * 75)
    print(" 📊 XUẤT TỆP EXCEL KIỂM THỬ KẾT QUẢ TÍNH TOÁN DÀNH CHO KỸ SƯ MỎ")
    print(f" • Tệp dữ liệu đầu vào: {input_file}")
    print(f" • Tệp Excel xuất ra:   {output_file}")
    print("=" * 75)

    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Không tìm thấy tệp đầu vào: {input_file}")

    # Đọc dữ liệu
    sep = '\t' if input_file.endswith('.tsv') else None
    df = pd.read_csv(input_file, sep=sep, engine='python')
    cols = {c.strip().lower(): c for c in df.columns}
    t_col = next((cols[k] for k in ['time_hours', 'time', 't_hr', 't', 'dt'] if k in cols), df.columns[0])
    p_col = next((cols[k] for k in ['pressure_psia', 'pressure', 'p_wf', 'p', 'dp'] if k in cols and cols[k] != t_col), df.columns[1] if len(df.columns) > 1 else df.columns[0])

    t_raw = df[t_col].values.astype(np.float64)
    p_raw = df[p_col].values.astype(np.float64)

    # Khởi tạo Coordinator Agent
    coordinator = PTACoordinatorAgent()
    diag_res = coordinator.diagnose_consensus(t_raw, p_raw, threshold=0.5, L_factor=0.25, use_adaptive=True)

    # Đảm bảo cấu trúc dữ liệu đầy đủ
    diag_res['file_name'] = os.path.basename(input_file)
    diag_res['t_raw'] = t_raw
    diag_res['dp_raw'] = np.abs(p_raw[0] - p_raw)

    out_abs = export_engineer_verification_workbook(diag_res, output_file)
    print("\n [THÀNH CÔNG] ĐÃ TẠO TỆP EXCEL KIỂM THỬ KỸ SƯ:")
    print(f" -> Đường dẫn: {out_abs}")
    print(" -> Nội dung: Chỉ gồm dữ liệu số, các cột tính toán, bảng kết quả và biểu đồ native.")
    return out_abs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Xuất tệp Excel kiểm thử kết quả thử vỉa.")
    parser.add_argument("--input", "-i", type=str, default="data/raw/sample_field_test.csv", help="Đường dẫn tệp dữ liệu gốc")
    parser.add_argument("--output", "-o", type=str, default="reports/Kiem_Thu_Ket_Qua_Thuc_Nghiem.xlsx", help="Đường dẫn tệp Excel đầu ra")
    args = parser.parse_args()

    run_export(args.input, args.output)
