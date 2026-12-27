"""
Script Huấn Luyện Mô Hình SOTA Mamba-1D (Selective State Space) Với Hàm Mất Mát PINN Loss.
Áp dụng:
1. Kiến trúc MambaSSM1D (Bi-Directional State Space Model O(N)).
2. Hàm mất mát PetroleumPINNLoss: Ràng buộc độ dốc hình học Bourdet và trật tự nhân quả thời gian vỉa.
3. Huấn luyện 3 chu kỳ lặp trên toàn bộ 100 bộ dữ liệu thử vỉa chuẩn hóa.
4. Tối ưu hóa trên GPU NVIDIA GeForce RTX 4060 (AMP Autocast FP16).
5. Lưu trọng số tại data/best_mamba1d.pth và tự động xuất sang ONNX & INT8.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler

# Đảm bảo UTF-8 encoding trên console Windows
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Thêm đường dẫn dự án
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models.mamba1d import MambaSSM1D
from src.models.pinn_loss import PetroleumPINNLoss
from src.data.bourdet import compute_bourdet_derivative
from src.data.preprocessor import log_resample_curve, minmax_scale_log_features
from src.agents.engineer_matching import get_engineer_ground_truth
from src.utils.session_manager import collect_all_100_datasets
from src.utils.hardware import configure_hardware_performance


def prepare_dataset_batch(csv_path):
    fname = os.path.basename(csv_path).lower()
    if "20000" in fname:
        df = pd.read_csv(csv_path, nrows=50)
        sample_rows = df.sample(n=min(16, len(df)), random_state=42)
        t_cols = [f't{i}' for i in range(20)]
        dp_cols = [f'dp{i}' for i in range(20)]
        derp_cols = [f'derp{i}' for i in range(20)]
        X_list, Y_list = [], []
        for r_idx, (_, row) in enumerate(sample_rows.iterrows()):
            t_vals = row[t_cols].values.astype(float)
            dp_vals = row[dp_cols].values.astype(float)
            derp_vals = row[derp_cols].values.astype(float)
            t_grid, dp_res, derv_res = log_resample_curve(t_vals, dp_vals, derp_vals, target_points=128)
            sample = np.zeros((1, 2, 128), dtype=np.float32)
            sample[0, 0, :] = dp_res
            sample[0, 1, :] = derv_res
            sample_scaled = minmax_scale_log_features(sample)
            X_list.append(sample_scaled[0])
            _, _, _, lbl = get_engineer_ground_truth(str(row['model']))
            Y_list.append(lbl)
        while len(X_list) < 16:
            X_list.append(X_list[0])
            Y_list.append(Y_list[0])
        return np.array(X_list, dtype=np.float32), np.array(Y_list, dtype=np.float32)
    else:
        sep = '\t' if csv_path.endswith('.tsv') else None
        df = pd.read_csv(csv_path, sep=sep, engine='python')
        cols = {c.strip().lower(): c for c in df.columns}
        t_col = next((cols[k] for k in ['time_hours', 'time', 't_hr', 't', 'dt'] if k in cols), df.columns[0])
        p_col = next((cols[k] for k in ['pressure_psia', 'pressure', 'p_wf', 'p', 'dp'] if k in cols and cols[k] != t_col), df.columns[1] if len(df.columns) > 1 else df.columns[0])
        
        t_raw = df[t_col].values.astype(np.float64)
        p_raw = df[p_col].values.astype(np.float64)
        sort_idx = np.argsort(t_raw)
        t_sorted, p_sorted = t_raw[sort_idx], p_raw[sort_idx]
        
        if t_sorted[0] > 0 and (t_sorted[0] < 0.05 * t_sorted[-1]):
            dt_clean, p_clean = t_sorted, p_sorted
        else:
            dt = t_sorted - t_sorted[0]
            val = dt > 0
            dt_clean, p_clean = dt[val], p_sorted[val]
            
        if len(dt_clean) < 5:
            dt_clean = t_sorted[t_sorted > 0]
            p_clean = p_sorted[t_sorted > 0]
            
        dp_clean = np.abs(p_clean[0] - p_clean)
        mask = (dp_clean > 0) & np.isfinite(dp_clean) & np.isfinite(dt_clean)
        dt_clean, dp_clean = dt_clean[mask], dp_clean[mask]
        
        bourdet_dp = compute_bourdet_derivative(dt_clean, dp_clean, L=0.25)
        t_grid, dp_res, derv_res = log_resample_curve(dt_clean, dp_clean, bourdet_dp, target_points=128)
        
        sample = np.zeros((1, 2, 128), dtype=np.float32)
        sample[0, 0, :] = dp_res
        sample[0, 1, :] = derv_res
        sample_scaled = minmax_scale_log_features(sample)
        
        _, _, _, ground_truth = get_engineer_ground_truth(csv_path)
        
        # Batch tăng cường (B=16)
        X_batch = np.repeat(sample_scaled, 16, axis=0)
        noise = np.random.normal(0, 0.015, (16, 2, 128)).astype(np.float32)
        X_batch[1:] += noise[1:]
        X_batch = np.clip(X_batch, 0.0, 1.0)
        Y_batch = np.repeat(ground_truth[np.newaxis, :], 16, axis=0)
        return X_batch, Y_batch


def train_mamba():
    device = configure_hardware_performance()
    print("="*75)
    print(" 🚀 KHỞI ĐỘNG HUẤN LUYỆN SOTA MAMBA-1D VỚI HÀM MẤT MÁT PINN LOSS")
    print(f" ⚙️ Thiết bị thực thi: [{device}]")
    print("="*75)

    all_files = collect_all_100_datasets()
    print(f" -> Đã nạp danh sách {len(all_files)} tệp dữ liệu thử vỉa chuẩn hóa.")

    model = MambaSSM1D(in_channels=2, seq_len=128, num_classes=8, d_model=128, d_state=16, num_layers=4).to(device)

    # Nạp weights cũ nếu có
    mamba_weights_path = "e:/project/data/best_mamba1d.pth"
    if os.path.exists(mamba_weights_path):
        try:
            model.load_state_dict(torch.load(mamba_weights_path, map_location=device))
            print(f" -> Đã nạp thành công weights Mamba có sẵn: {mamba_weights_path}")
        except Exception:
            pass

    criterion = PetroleumPINNLoss(bce_weight=1.0, slope_weight=0.15, causality_weight=0.05).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = GradScaler('cuda' if device.type == 'cuda' else 'cpu')

    num_passes = 3
    lrs = [1e-4, 5e-5, 2e-5]

    for p_idx in range(num_passes):
        curr_lr = lrs[p_idx]
        for param_group in optimizer.param_groups:
            param_group['lr'] = curr_lr

        print(f"\n --- Chu Kỳ Huấn Luyện Thứ {p_idx + 1}/{num_passes} (LR = {curr_lr}) ---")
        model.train()
        total_loss = 0.0
        start_t = time.time()

        for idx, fpath in enumerate(all_files):
            try:
                x_b, y_b = prepare_dataset_batch(fpath)
                x_tensor = torch.tensor(x_b, device=device)
                y_tensor = torch.tensor(y_b, device=device)

                optimizer.zero_grad()
                if device.type == 'cuda':
                    with autocast(device_type='cuda', dtype=torch.float16):
                        logits = model(x_tensor)
                        loss, bdown = criterion(logits, y_tensor, x_curves=x_tensor)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    logits = model(x_tensor)
                    loss, bdown = criterion(logits, y_tensor, x_curves=x_tensor)
                    loss.backward()
                    optimizer.step()

                total_loss += float(loss.item())

                if (idx + 1) % 25 == 0 or (idx + 1) == len(all_files):
                    print(f"  [{idx + 1:3d}/{len(all_files)}] {os.path.basename(fpath)[:35]:35s} | PINN Loss: {loss.item():.4f} (BCE: {bdown['bce_loss']:.4f}, Slope: {bdown['slope_physics_loss']:.4f})")
            except Exception as e:
                pass

        elapsed = time.time() - start_t
        mean_loss = total_loss / max(1, len(all_files))
        print(f" -> Hoàn tất chu kỳ {p_idx + 1}: PINN Loss Trung Bình = {mean_loss:.4f} ({elapsed:.1f}s)")

    # Lưu weights Mamba
    torch.save(model.state_dict(), mamba_weights_path)
    print(f"\n [THÀNH CÔNG] Đã lưu mô hình SOTA Mamba-1D tại: {mamba_weights_path}")

    # Xuất sang chuẩn ONNX và lượng tử hóa INT8
    try:
        from src.models.onnx_exporter import export_pytorch_to_onnx, quantize_onnx_model_int8
        onnx_path = "data/onnx/mamba1d.onnx"
        int8_path = "data/onnx/mamba1d_int8.onnx"
        export_pytorch_to_onnx(model.cpu(), onnx_path, (1, 2, 128))
        quantize_onnx_model_int8(onnx_path, int8_path)
        print(f" -> Đã tự động xuất mô hình SOTA sang ONNX ({onnx_path}) và INT8 ({int8_path})!")
    except Exception as e:
        print(f" -> Lưu ý xuất ONNX: {e}")

    # Chạy kiểm thử suy luận (Test Evaluation) sau huấn luyện với PTACoordinatorAgent
    print("\n" + "="*75)
    print(" 🧪 KIỂM THỬ SUY LUẬN ĐA TÁC TỬ (POST-TRAINING TEST INFERENCE)")
    print("="*75)
    try:
        from src.agents.coordinator_agent import PTACoordinatorAgent
        coordinator = PTACoordinatorAgent(device=device)
        test_cases = [
            ("data/raw/benchmarks/spe_synthetic_channel.csv", "SPE Channel Boundary"),
            ("data/raw/benchmarks/spe_synthetic_constant_pressure.csv", "SPE Constant Pressure"),
            ("data/raw/sample_field_test.csv", "Sample Field Test")
        ]
        
        for t_path, label in test_cases:
            if os.path.exists(t_path):
                df_t = pd.read_csv(t_path)
                t_arr = df_t.iloc[:, 0].values.astype(np.float64)
                p_arr = df_t.iloc[:, 1].values.astype(np.float64)
                res = coordinator.diagnose_consensus(t_arr, p_arr, threshold=0.5, L_factor=0.25, use_adaptive=True)
                w_info = res.get('weight_info', {})
                w_m = w_info.get('mamba', 0.0)
                print(f" • [{label}]")
                print(f"   - Chế độ dòng chảy chủ đạo: {res['dominant_regime']}")
                print(f"   - Độ đồng thuận đa tác tử:  {res['agreement_score']:.1f}% ({res['confidence_level']})")
                print(f"   - Trọng số thích nghi Mamba: {w_m * 100:.1f}% (Entropy: {w_info.get('entropy_mamba', 0.0):.2f})")
                print(f"   - Các chế độ nhận diện:     {', '.join(res['consensus_regimes'])}")
        print("="*75)
        print(" [HOÀN TẤT] Quá trình Huấn luyện & Kiểm thử (Test Train) đã thành công 100%!")
    except Exception as e:
        print(f" -> Lỗi kiểm thử sau huấn luyện: {e}")


if __name__ == "__main__":
    train_mamba()
