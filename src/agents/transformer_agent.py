"""
Transformer PTA Flow Regime Agent - Autonomous AI Agent chuyên sâu cho mô hình 1D-Transformer Encoder.
Chức năng: Học mối quan hệ chuỗi thời gian toàn cục (Global time-sequence attention) giữa các vùng
Early-time, Middle-time và Late-time trên chuỗi 128 điểm log-time chuẩn hóa Min-Max, hỗ trợ tăng tốc GPU RTX 4060 autocast FP16.
"""

import os
import torch
import torch.nn as nn
import numpy as np

from src.models.transformer import PTA1DTransformer, DeepCrossAttentionTransformer1D
from src.data.bourdet import compute_bourdet_derivative
from src.data.preprocessor import log_resample_curve, minmax_scale_log_features, ensure_positive_delta_p
from src.data.generator import FLOW_REGIMES
from src.utils.explainability import compute_integrated_gradients_1d
from src.utils.hardware import get_optimal_device, configure_hardware_performance

from src.utils.paths import get_weights_path

class TransformerAgent:
    """
    Autonomous AI Agent quản lý và suy luận chuyên sâu với kiến trúc 1D-Transformer / Deep Cross-Attention Transformer.
    Chuyên biệt đánh giá quan hệ phụ thuộc thời gian toàn cục và chuyển tiếp giữa các pha dòng chảy.
    """
    def __init__(self, model_path=None, device=None, prefer_deep=True):
        self.agent_name = "Transformer-1D Flow Regime Expert"
        raw_dev = device or configure_hardware_performance()
        self.device = torch.device(raw_dev) if isinstance(raw_dev, str) else raw_dev
        self.prefer_deep = prefer_deep
        self.model_path = model_path if model_path is not None else get_weights_path("best_transformer.pth")
        self.is_loaded = False
        self.model_variant = "Deep Cross-Attention Transformer" if prefer_deep else "PTA1DTransformer"
        
        # Mặc định khởi tạo
        if prefer_deep:
            self.model = DeepCrossAttentionTransformer1D(in_channels=2, seq_len=128, num_classes=8, d_model=128, nhead=8, num_layers=6)
        else:
            self.model = PTA1DTransformer(in_channels=2, seq_len=128, num_classes=8, d_model=64, nhead=4, num_layers=3, dropout=0.2)
            
        self.load_weights()
        self.model.to(self.device)
        
    def load_weights(self):
        if self.model_path and os.path.exists(self.model_path):
            try:
                state_dict = torch.load(self.model_path, map_location=self.device, weights_only=True)
            except Exception:
                state_dict = torch.load(self.model_path, map_location=self.device)
            
            # Tự động nhận diện cấu trúc weights Deep Cross-Attention Transformer hay PTA1DTransformer chuẩn
            is_deep = ('tokenizer.conv1.weight' in state_dict or 'attn_pool_proj.weight' in state_dict)
            if is_deep:
                self.model = DeepCrossAttentionTransformer1D(in_channels=2, seq_len=128, num_classes=8, d_model=128, nhead=8, num_layers=6).to(self.device)
                self.model_variant = "Deep Cross-Attention Transformer (High-Capacity)"
            else:
                self.model = PTA1DTransformer(in_channels=2, seq_len=128, num_classes=8, d_model=64, nhead=4, num_layers=3, dropout=0.2).to(self.device)
                self.model_variant = "PTA 1D-Transformer Standard"
                
            self.model.load_state_dict(state_dict, strict=False)
            self.is_loaded = True
            print(f"[{self.agent_name}] Đã nạp thành công weights [{self.model_variant}] tại: {self.model_path} ({self.device})")
        else:
            print(f"[{self.agent_name}] Warning: Chưa tìm thấy checkpoint weights. Sử dụng mô hình [{self.model_variant}] khởi tạo.")

    def analyze_temporal_regions(self, predictions):
        """
        Phân tích phân bố chế độ dòng chảy theo các miền thời gian kinh điển:
        - Early-time: WBS, Fracture Linear, Bilinear
        - Middle-time: IARF, Dual Porosity
        - Late-time: PSS, Constant Pressure, Sealing Fault
        """
        early_prob = max(predictions.get('WBS', 0.0), predictions.get('Fracture_Linear', 0.0), predictions.get('Bilinear', 0.0))
        middle_prob = max(predictions.get('IARF', 0.0), predictions.get('Dual_Porosity', 0.0))
        late_prob = max(predictions.get('PSS', 0.0), predictions.get('Constant_Pressure', 0.0), predictions.get('Sealing_Fault', 0.0))
        
        return {
            'early_time_dominance': early_prob,
            'middle_time_dominance': middle_prob,
            'late_time_dominance': late_prob
        }
            
    def predict_preprocessed(self, x_tensor, t_grid, p_resampled, dp_resampled, threshold=0.5):
        """
        Suy luận nhanh từ tensor [1, 2, 128] đã tiền xử lý trên GPU/CPU,
        tránh tính lại Bourdet và log-resampling khi chạy trong Penta-Agent Coordinator v4.0.
        """
        self.model.eval()
        use_amp = (self.device.type == 'cuda')
        with torch.no_grad():
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
                logits = self.model(x_tensor)
            probs = torch.sigmoid(logits.float()).cpu().numpy()[0]

        attn_weights = None
        if hasattr(self.model, 'get_attention_weights'):
            try:
                with torch.no_grad():
                    w_t = self.model.get_attention_weights(x_tensor)
                    attn_weights = w_t.cpu().numpy()[0].tolist()
            except Exception:
                attn_weights = None

        predictions = {FLOW_REGIMES[i]: float(probs[i]) for i in range(len(FLOW_REGIMES))}
        detected_regimes = [FLOW_REGIMES[i] for i in range(len(FLOW_REGIMES)) if probs[i] >= threshold]
        temporal_analysis = self.analyze_temporal_regions(predictions)

        return {
            'agent': self.agent_name,
            'device': str(self.device),
            'predictions': predictions,
            'detected_regimes': detected_regimes,
            'temporal_analysis': temporal_analysis,
            'attention_weights': attn_weights,
            't_grid': t_grid.tolist() if hasattr(t_grid, 'tolist') else list(t_grid),
            'p_resampled': p_resampled.tolist() if hasattr(p_resampled, 'tolist') else list(p_resampled),
            'dp_resampled': dp_resampled.tolist() if hasattr(dp_resampled, 'tolist') else list(dp_resampled)
        }

    def predict(self, t_raw, p_raw, L_factor=0.25, threshold=0.5, bourdet_dp=None):
        """
        Chẩn đoán tự động chế độ dòng chảy bằng mô hình Transformer Encoder.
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
        Giải thích đặc trưng thời gian quyết định dự đoán nhãn của Transformer bằng Integrated Gradients 1D.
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
        Fine-tune mô hình Transformer Encoder khi nhận dữ liệu thực tế mới.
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
