"""
Script Kiểm thử & Xác minh Dữ liệu Thử vỉa Thực tế (Raw Field Data Verification Pipeline).
Thực hiện tiền xử lý dữ liệu đo thô, khử nhiễu Bourdet, resampling, kiểm tra độ đồng thuận Multi-Agent AI
và xuất báo cáo đồ thị chẩn đoán tại reports/field_data_verification.png.
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Đảm bảo UTF-8 encoding trên console Windows
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Append project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.bourdet import compute_bourdet_derivative
from src.data.preprocessor import log_resample_curve, minmax_scale_log_features
from src.agents.coordinator import PTACoordinatorAgent
from src.data.generator import FLOW_REGIMES

def detect_columns(df):
    """
    Tự động phát hiện tên cột thời gian và áp suất trong file CSV thô.
    """
    cols_lower = {c.strip().lower(): c for c in df.columns}
    
    # 1. Tìm cột thời gian
    time_keywords = ['time_hours', 'time', 't_hr', 't_hrs', 'time_hr', 't', 'dt', 'time_min', 'time_sec']
    time_col = None
    for kw in time_keywords:
        if kw in cols_lower:
            time_col = cols_lower[kw]
            break
    if time_col is None:
        time_col = df.columns[0]
        
    # 2. Tìm cột áp suất
    pressure_keywords = ['pressure_psia', 'pressure', 'p_wf', 'p_psia', 'pres', 'p', 'pwf', 'dp', 'delta_p']
    pressure_col = None
    for kw in pressure_keywords:
        if kw in cols_lower and cols_lower[kw] != time_col:
            pressure_col = cols_lower[kw]
            break
    if pressure_col is None:
        pressure_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]
        
    return time_col, pressure_col

def preprocess_field_data(df, time_col, pressure_col, L_factor=0.25, target_points=128):
    """
    Tiền xử lý dữ liệu thô:
    - Tính Delta t = t - t0, loại bỏ Delta t <= 0
    - Tính Delta p = |p0 - p(t)|, lọc bỏ Delta p <= 0, NaN, Inf
    - Đạo hàm Bourdet mượt hóa L_factor
    - Log-resampling N=128 điểm
    - Min-Max scaling [0, 1] cho Tensor (1, 2, 128)
    """
    t_raw = df[time_col].values.astype(np.float64)
    p_raw = df[pressure_col].values.astype(np.float64)
    
    # Sắp xếp theo thời gian tăng dần
    sort_idx = np.argsort(t_raw)
    t_raw = t_raw[sort_idx]
    p_raw = p_raw[sort_idx]
    
    # 1. Tính Delta t và lọc Delta t <= 0
    t0 = t_raw[0]
    dt_raw = t_raw - t0
    valid_t_mask = dt_raw > 0
    dt_raw = dt_raw[valid_t_mask]
    p_raw = p_raw[valid_t_mask]
    
    if len(dt_raw) < 10:
        dt_raw = t_raw[t_raw > 0]
        p_raw = p_raw[t_raw > 0]
        
    # 2. Tính Delta p và lọc Delta p <= 0, NaN, Inf
    p0 = p_raw[0]
    dp_raw = np.abs(p0 - p_raw)
    
    valid_dp_mask = (dp_raw > 0) & np.isfinite(dp_raw) & np.isfinite(dt_raw)
    dt_clean = dt_raw[valid_dp_mask]
    dp_clean = dp_raw[valid_dp_mask]
    
    if len(dt_clean) < 5:
        raise ValueError("Dữ liệu thô sau khi lọc không đủ số điểm hợp lệ (> 5 điểm).")
        
    # 3. Tính đạo hàm Bourdet mượt hóa L=0.25 - 0.3
    bourdet_dp = compute_bourdet_derivative(dt_clean, dp_clean, L=L_factor)
    
    # 4. Resampling về độ dài N=128 điểm log-grid
    t_grid, dp_resampled, bourdet_resampled = log_resample_curve(dt_clean, dp_clean, bourdet_dp, target_points=target_points)
    
    # 5. Chuẩn hóa Min-Max Tensor (1, 2, 128)
    X_sample = np.zeros((1, 2, target_points), dtype=np.float32)
    X_sample[0, 0, :] = dp_resampled
    X_sample[0, 1, :] = bourdet_resampled
    X_scaled = minmax_scale_log_features(X_sample)
    
    return dt_clean, dp_clean, bourdet_dp, t_grid, dp_resampled, bourdet_resampled, X_scaled

def run_verification(input_csv, L_factor=0.25, output_plot="reports/field_data_verification.png"):
    print("\n" + "="*70)
    print(" 🛠️  HỆ THỐNG KIỂM THỬ & XÁC MINH DỮ LIỆU THỬ VỈA THỰC TẾ (PTA FIELD VERIFICATION)")
    print("="*70)
    print(f" • File dữ liệu đầu vào: {input_csv}")
    print(f" • Logarithmic L-Factor: {L_factor}")
    print(f" • Báo cáo xuất ra:     {output_plot}")
    print("-" * 70)
    
    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {input_csv}")
        
    df = pd.read_csv(input_csv)
    time_col, pressure_col = detect_columns(df)
    print(f" -> Tự động nhận diện cột: Thời gian = [{time_col}], Áp suất = [{pressure_col}]")
    print(f" -> Tổng số điểm dữ liệu thô: {len(df)} dòng")
    
    # 1. Preprocessing
    dt_clean, dp_clean, bourdet_dp, t_grid, dp_resampled, bourdet_resampled, X_scaled = preprocess_field_data(
        df, time_col, pressure_col, L_factor=L_factor, target_points=128
    )
    print(f" -> Đã làm sạch & Resampling: {len(t_grid)} điểm trên dải log-time [{t_grid[0]:.4f} .. {t_grid[-1]:.2f}]")
    
    # 2. Multi-Agent AI Inference
    coordinator = PTACoordinatorAgent()
    consensus_res = coordinator.diagnose_consensus(t_grid, dp_resampled, threshold=0.5)
    explanation = coordinator.explain_consensus(t_grid, dp_resampled)
    
    consensus_probs = consensus_res['consensus_predictions']
    agreement_score = consensus_res['agreement_score']
    resnet_probs = consensus_res['agent_details']['resnet_expert']['predictions']
    trans_probs = consensus_res['agent_details']['transformer_expert']['predictions']
    detected_regimes = consensus_res['consensus_regimes']
    
    print("\n" + "="*70)
    print(" 🎯 KẾT QUẢ CHẨN ĐOÁN ĐỒNG THUẬN MULTI-AGENT AI CONSENSUS")
    print("="*70)
    print(f" • Inter-Agent Agreement Score: {agreement_score * 100:.2f}%")
    
    # Cảnh báo nếu điểm đồng thuận dưới 60%
    if agreement_score < 0.60:
        print("\n ⚠️ [WARNING] Low Confidence: Cần kỹ sư thử vỉa kiểm tra lại do nghi ngờ hiệu ứng phân tầng hoặc nhiễu nặng")
    else:
        print(" 🟢 [HIGH CONFIDENCE] Hai Agent đạt mức độ đồng thuận cao trên đặc trưng vỉa.")
        
    print("\n BẢNG XÁC SUẤT CHI TIẾT TỪNG CHẾ ĐỘ DÒNG CHẢY:")
    print(f" {'Chế độ Dòng chảy (Flow Regime)':<28} | {'Consensus':<10} | {'ResNet Expert':<14} | {'Transformer Expert':<18}")
    print("-" * 75)
    for regime in FLOW_REGIMES:
        c_p = consensus_probs[regime] * 100
        r_p = resnet_probs[regime] * 100
        t_p = trans_probs[regime] * 100
        flag = " [NHẬN DIỆN]" if c_p >= 50.0 else ""
        print(f"  {regime:<27} | {c_p:6.2f}%   | {r_p:8.2f}%       | {t_p:12.2f}% {flag}")
        
    print("-" * 75)
    print(f" Các chế độ dòng chảy chính được gán nhãn: {detected_regimes if detected_regimes else 'Không có (Áp suất biến động yếu)'}")
    
    # 3. Xuất đồ thị kiểm chứng Log-Log Diagnostic Plot
    os.makedirs(os.path.dirname(output_plot), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 9), sharex=False)
    
    # Ax1: Log-Log Diagnostic Plot
    ax1.loglog(dt_clean, dp_clean, 'k.', alpha=0.3, label=r'Dữ liệu áp suất thô $\Delta p$')
    ax1.loglog(t_grid, dp_resampled, 'b.-', linewidth=1.5, label=r'Áp suất tái lấy mẫu $\Delta p$')
    ax1.loglog(t_grid, bourdet_resampled, 'r.-', linewidth=2.0, label=r'Đạo hàm Bourdet mượt hóa $\Delta p^\prime$')
    
    ax1.set_ylabel(r'Biến thiên Áp suất $\Delta p$ & Đạo hàm $\Delta p^\prime$ (psi)', fontsize=11)
    title_str = f"Log-Log Diagnostic Plot - Multi-Agent Agreement: {agreement_score*100:.1f}%\n"
    title_str += f"Detected Regimes: {', '.join(detected_regimes)}" if detected_regimes else "No Dominant Regime"
    ax1.set_title(title_str, fontsize=12, fontweight='bold', color='navy')
    ax1.grid(True, which="both", ls="--", alpha=0.5)
    ax1.legend(loc='upper left', fontsize=10)
    
    # Ax2: Integrated Gradients Feature Importance Map
    attr_dp = np.array(explanation['consensus_attributions_dp'])
    log_t_grid = np.log10(t_grid)
    
    ax2.bar(log_t_grid, attr_dp, width=0.03, color='crimson', alpha=0.75, label='Attribution Importance (Integrated Gradients)')
    ax2.set_xlabel(r'Thang Thời gian Log10($\Delta t$ hours)', fontsize=11)
    ax2.set_ylabel('Mức độ Đóng góp Đặc trưng', fontsize=11)
    ax2.set_title('Feature Attribution Map across Log-Time Steps', fontsize=11, fontweight='bold')
    ax2.grid(True, ls="--", alpha=0.5)
    ax2.legend(loc='upper right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_plot, dpi=300)
    plt.close()
    
    print(f"\n 📸 Đã xuất đồ thị kiểm chứng chẩn đoán thành công tại: {output_plot}")
    print("="*70 + "\n")
    return consensus_res

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script verify_raw_field_data.py")
    parser.add_argument("--input", type=str, default="data/raw/sample_field_test.csv", help="Đường dẫn file CSV dữ liệu thô")
    parser.add_argument("--L_factor", type=float, default=0.25, help="Hệ số khoảng cách logarit Bourdet L")
    parser.add_argument("--output_plot", type=str, default="reports/field_data_verification.png", help="Đường dẫn lưu file ảnh báo cáo")
    args = parser.parse_args()
    
    run_verification(args.input, L_factor=args.L_factor, output_plot=args.output_plot)
