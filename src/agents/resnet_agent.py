"""
ResNet PTA Flow Regime Agent - Autonomous AI Agent chuyên sâu cho mô hình 1D-ResNet.
Chức năng: Trích xuất đặc trưng hình học cục bộ, độ dốc (Slope 1:1, 1:2, 1:4, nằm ngang) của đường áp suất (Δp)
và đạo hàm Bourdet (Δp') trên chuỗi 128 điểm log-time chuẩn hóa Min-Max, hỗ trợ tăng tốc GPU RTX 4060 autocast FP16.
"""

import os
import torch
import torch.nn as nn
import numpy as np

from src.models.cnn1d import ResNet1D, DeepSEResNet1D
from src.data.bourdet import compute_bourdet_derivative
from src.data.preprocessor import log_resample_curve, minmax_scale_log_features, ensure_positive_delta_p
from src.data.generator import FLOW_REGIMES
from src.utils.explainability import compute_integrated_gradients_1d
from src.utils.hardware import get_optimal_device, configure_hardware_performance

from src.utils.paths import get_weights_path

class ResNetAgent:
    """
    Autonomous AI Agent quản lý và suy luận chuyên sâu với kiến trúc 1D-ResNet / Deep SE-ResNet-1D.
    Chuyên biệt trích xuất đặc trưng hình học cục bộ và độ dốc đường cong thử vỉa.
    """
    def __init__(self, model_path=None, device=None, prefer_deep=True):
        self.agent_name = "ResNet-1D Flow Regime Expert"
        raw_dev = device or configure_hardware_performance()
        self.device = torch.device(raw_dev) if isinstance(raw_dev, str) else raw_dev
        self.prefer_deep = prefer_deep
        self.model_path = model_path if model_path is not None else get_weights_path("best_resnet1d.pth")
        self.is_loaded = False
        self.model_variant = "Deep SE-ResNet-1D" if prefer_deep else "ResNet-1D"
        
        # Mặc định khởi tạo mô hình
        if prefer_deep:
            self.model = DeepSEResNet1D(in_channels=2, num_classes=8, base_channels=64, dropout=0.25)
        else:
            self.model = ResNet1D(in_channels=2, num_classes=8, base_channels=32, dropout=0.3)
            
        self.load_weights()
        self.model.to(self.device)
        
    def load_weights(self):
        if self.model_path and os.path.exists(self.model_path):
            try:
                state_dict = torch.load(self.model_path, map_location=self.device, weights_only=True)
            except Exception:
                state_dict = torch.load(self.model_path, map_location=self.device)
            
            # Tự động nhận diện cấu trúc weights Deep SE-ResNet-1D hay ResNet-1D chuẩn
            is_deep = ('stem.b1.0.weight' in state_dict or 'stage1.0.conv1.weight' in state_dict)
            if is_deep:
                self.model = DeepSEResNet1D(in_channels=2, num_classes=8, base_channels=64, dropout=0.25).to(self.device)
                self.model_variant = "Deep SE-ResNet-1D (High-Capacity)"
            else:
                self.model = ResNet1D(in_channels=2, num_classes=8, base_channels=32, dropout=0.3).to(self.device)
                self.model_variant = "ResNet-1D Standard"
                
            self.model.load_state_dict(state_dict, strict=False)
            self.is_loaded = True
            print(f"[{self.agent_name}] Đã nạp thành công weights [{self.model_variant}] tại: {self.model_path} ({self.device})")
        else:
            print(f"[{self.agent_name}] Warning: Chưa tìm thấy checkpoint weights. Sử dụng mô hình [{self.model_variant}] khởi tạo.")

    def analyze_local_slopes(self, t_grid, dp_resampled, bourdet_resampled):
        """
        Phân tích toán học bổ trợ các độ dốc cục bộ:
        - Early slope: phát hiện độ dốc 1:1 (WBS), 1:2 (Linear), 1:4 (Bilinear)
        - Middle slope: phát hiện độ dốc 0 (IARF plateau)
        - Late slope: phát hiện độ dốc 1:1 (PSS) hoặc gãy tụt
        """
        log_t = np.log10(t_grid)
        log_dp = np.log10(np.maximum(bourdet_resampled, 1e-6))
        
        # Đạo hàm d(log dp') / d(log t)
        slopes = np.gradient(log_dp, log_t)
        
        early_slope = float(np.median(slopes[:20]))
        middle_slope = float(np.median(slopes[40:85]))
        late_slope = float(np.median(slopes[-25:]))
        
        return {
            'early_slope': early_slope,
            'middle_slope': middle_slope,
            'late_slope': late_slope
        }
            
    def predict_preprocessed(self, x_tensor, t_grid, p_resampled, dp_resampled, threshold=0.5):
        """
        Suy luận nhanh từ tensor [1, 2, 128] đã tiền xử lý & chuẩn hóa Min-Max Log trên GPU/CPU,
        loại bỏ hoàn toàn chi phí tính Bourdet / Resample lặp lại khi Coordinator điều phối đa tác tử.
        """
        self.model.eval()
        use_amp = (self.device.type == 'cuda')
        with torch.no_grad():
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
                logits = self.model(x_tensor)
            probs = torch.sigmoid(logits.float()).cpu().numpy()[0]

        predictions = {FLOW_REGIMES[i]: float(probs[i]) for i in range(len(FLOW_REGIMES))}
        detected_regimes = [FLOW_REGIMES[i] for i in range(len(FLOW_REGIMES)) if probs[i] >= threshold]
        slopes_meta = self.analyze_local_slopes(t_grid, p_resampled, dp_resampled)

        return {
            'agent': self.agent_name,
            'device': str(self.device),
            'predictions': predictions,
            'detected_regimes': detected_regimes,
            'slopes_analysis': slopes_meta,
            't_grid': t_grid.tolist() if hasattr(t_grid, 'tolist') else list(t_grid),
            'p_resampled': p_resampled.tolist() if hasattr(p_resampled, 'tolist') else list(p_resampled),
            'dp_resampled': dp_resampled.tolist() if hasattr(dp_resampled, 'tolist') else list(dp_resampled)
        }

    def predict(self, t_raw, p_raw, L_factor=0.25, threshold=0.5, bourdet_dp=None):
        """
        Chẩn đoán tự động chế độ dòng chảy từ dữ liệu áp suất và thời gian thô.
        Sử dụng GPU RTX 4060 Tensor Cores với PyTorch autocast FP16.
        """
        self.model.eval()
        
        # 0. Chuẩn hóa biến thiên áp suất dương Delta P > 0
        t_clean, p_clean = ensure_positive_delta_p(t_raw, p_raw)
        
        # 1. Tính Bourdet derivative (Vectorized) hoặc dùng đạo hàm chuẩn truyền vào
        if bourdet_dp is not None and len(bourdet_dp) == len(t_clean):
            dp_raw = np.maximum(np.asarray(bourdet_dp, dtype=np.float64), 1e-6)
        else:
            dp_raw = compute_bourdet_derivative(t_clean, p_clean, L=L_factor)
        
        # 2. Resample log-grid 128 điểm
        t_grid, p_resampled, dp_resampled = log_resample_curve(t_clean, p_clean, dp_raw, target_points=128)
        
        # 3. Min-Max Scaling [0, 1] trên thang log10
        X_sample = np.zeros((1, 2, 128), dtype=np.float32)
        X_sample[0, 0, :] = p_resampled
        X_sample[0, 1, :] = dp_resampled
        X_scaled = minmax_scale_log_features(X_sample)
        
        # 4. Inference trên GPU với autocast FP16
        x_tensor = torch.tensor(X_scaled, dtype=torch.float32, device=self.device)
        return self.predict_preprocessed(x_tensor, t_grid, p_resampled, dp_resampled, threshold=threshold)
        
    def explain(self, t_raw, p_raw, target_regime=None, L_factor=0.25):
        """
        Giải thích kết quả chẩn đoán bằng Integrated Gradients 1D.
        """
        pred_res = self.predict(t_raw, p_raw, L_factor=L_factor)
        probs = pred_res['predictions']
        
        if target_regime is None:
            target_regime = max(probs, key=probs.get)
            
        target_idx = FLOW_REGIMES.index(target_regime)
        
        X_sample = np.zeros((1, 2, 128), dtype=np.float32)
        X_sample[0, 0, :] = pred_res['p_resampled']
        X_sample[0, 1, :] = pred_res['dp_resampled']
        X_scaled = minmax_scale_log_features(X_sample)
        x_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(self.device)
        
        attributions = compute_integrated_gradients_1d(self.model, x_tensor, target_class_idx=target_idx, steps=30)
        
        return {
            'agent': self.agent_name,
            'target_regime': target_regime,
            'confidence': probs[target_regime],
            'attributions_dp': attributions[1, :].tolist(),
            't_grid': pred_res['t_grid']
        }

    def fine_tune(self, X_new, Y_new, epochs=10, batch_size=32, lr=1e-4):
        """
        Tự động Fine-tune học thích nghi khi nhận được tập dữ liệu thực tế mới từ vỉa.
        """
        print(f"[{self.agent_name}] Bắt đầu Fine-tuning trên {len(X_new)} mẫu mới ({epochs} Epochs)...")
        self.model.train()
        
        dataset = torch.utils.data.TensorDataset(
            torch.tensor(X_new, dtype=torch.float32),
            torch.tensor(Y_new, dtype=torch.float32)
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)
        use_amp = (self.device.type == 'cuda')
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
        
        for epoch in range(1, epochs + 1):
            total_loss = 0.0
            for x_b, y_b in loader:
                x_b, y_b = x_b.to(self.device), y_b.to(self.device)
                optimizer.zero_grad()
                
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
                    logits = self.model(x_b)
                    loss = criterion(logits, y_b)
                    
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                
                total_loss += loss.item() * len(x_b)
                
            avg_loss = total_loss / len(dataset)
            if epoch % 2 == 0 or epoch == epochs:
                print(f"[{self.agent_name}] Fine-tune Epoch {epoch:02d}/{epochs:02d} | Loss: {avg_loss:.4f}")
                
        torch.save(self.model.state_dict(), self.model_path)
        print(f"[{self.agent_name}] Fine-tuning hoàn tất! Weights đã cập nhật tại: {self.model_path}")
        return True
