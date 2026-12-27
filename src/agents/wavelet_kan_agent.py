"""
Wavelet-KAN PTA Flow Regime Agent - Autonomous AI Agent chuyên sâu cho kiến trúc Wavelet Kolmogorov-Arnold Network (Wavelet-KAN 1D).
Chức năng: Phân tích đa phân giải thời gian - tần số sử dụng hàm cơ sở Mexican Hat & Morlet Wavelet học được,
bắt cực nhạy các điểm uốn đạo hàm bậc hai (Dual-Porosity / Dual-Permeability Dip, Bilinear m=1/4, Fracture Linear m=1/2).
"""

import os
import torch
import torch.nn as nn
import numpy as np

from src.models.wavelet_kan import WaveletKAN1D
from src.data.bourdet import compute_bourdet_derivative
from src.data.preprocessor import log_resample_curve, minmax_scale_log_features, ensure_positive_delta_p
from src.data.generator import FLOW_REGIMES
from src.utils.hardware import configure_hardware_performance
from src.utils.paths import get_weights_path


class WaveletKANAgent:
    """
    Autonomous AI Agent quản lý và suy luận chuyên sâu với kiến trúc Deep Wavelet-KAN-1D (Kolmogorov-Arnold Network).
    """

    def __init__(self, model_path=None, device=None):
        self.agent_name = "Wavelet-KAN-1D Multi-Resolution Expert"
        raw_dev = device or configure_hardware_performance()
        self.device = torch.device(raw_dev) if isinstance(raw_dev, str) else raw_dev
        self.model_path = model_path if model_path is not None else get_weights_path("best_wavelet_kan1d.pth")
        self.is_loaded = False
        self.model_variant = "Deep Wavelet-KAN-1D (Mexican Hat + Morlet)"

        self.model = WaveletKAN1D(
            in_channels=2,
            seq_len=128,
            num_classes=8,
            hidden_dim=64,
            wavelet_type="hybrid"
        )

        self.load_weights()
        self.model.to(self.device)

    def load_weights(self):
        if self.model_path and os.path.exists(self.model_path):
            try:
                state_dict = torch.load(self.model_path, map_location=self.device, weights_only=True)
            except Exception:
                state_dict = torch.load(self.model_path, map_location=self.device)

            self.model.load_state_dict(state_dict, strict=False)
            self.is_loaded = True
            print(f"[{self.agent_name}] Đã nạp thành công weights [{self.model_variant}] tại: {self.model_path} ({self.device})")
        else:
            print(f"[{self.agent_name}] Chưa tìm thấy file weights: {self.model_path}. Khởi tạo mô hình ngẫu nhiên.")

    def calculate_entropy(self, probs: np.ndarray) -> float:
        eps = 1e-7
        p_clipped = np.clip(probs, eps, 1.0 - eps)
        binary_entropy = -(p_clipped * np.log2(p_clipped) + (1.0 - p_clipped) * np.log2(1.0 - p_clipped))
        return float(np.mean(binary_entropy))

    def predict_preprocessed(self, tensor_in: torch.Tensor, t_grid: np.ndarray, dp_res: np.ndarray, derv_res: np.ndarray, threshold: float = 0.5) -> dict:
        """
        Suy luận nhanh từ tensor [1, 2, 128] đã tiền xử lý với autocast FP16.
        """
        self.model.eval()
        use_amp = (self.device.type == 'cuda')
        with torch.no_grad():
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
                logits = self.model(tensor_in)
            probs = torch.sigmoid(logits.float()).cpu().numpy()[0]

        detected_indices = np.where(probs >= threshold)[0]
        detected_regimes = [FLOW_REGIMES[idx] for idx in detected_indices]
        dominant_idx = int(np.argmax(probs))
        dominant_regime = FLOW_REGIMES[dominant_idx]
        entropy = self.calculate_entropy(probs)

        return {
            'agent': self.agent_name,
            'model_variant': self.model_variant,
            'probabilities': probs,
            'predictions': {FLOW_REGIMES[i]: float(probs[i]) for i in range(len(FLOW_REGIMES))},
            'detected_regimes': detected_regimes,
            'dominant_regime': dominant_regime,
            'dominant_confidence': float(probs[dominant_idx]),
            'entropy': entropy,
            't_grid': t_grid,
            'dp_res': dp_res,
            'derv_res': derv_res,
            'raw_input_tensor': tensor_in
        }

    def predict(self, dt: np.ndarray, dp: np.ndarray, threshold: float = 0.5, L_factor: float = 0.25, bourdet_dp: np.ndarray = None) -> dict:
        self.model.eval()
        dt_clean, dp_clean = ensure_positive_delta_p(dt, dp)

        if bourdet_dp is not None and len(bourdet_dp) == len(dt_clean):
            bourdet_dp = np.maximum(np.asarray(bourdet_dp, dtype=np.float64), 1e-6)
        else:
            bourdet_dp = compute_bourdet_derivative(dt_clean, dp_clean, L=L_factor)

        t_grid, dp_res, derv_res = log_resample_curve(dt_clean, dp_clean, bourdet_dp, target_points=128)

        raw_feat = np.zeros((1, 2, 128), dtype=np.float32)
        raw_feat[0, 0, :] = dp_res
        raw_feat[0, 1, :] = derv_res
        scaled_feat = minmax_scale_log_features(raw_feat)

        tensor_in = torch.tensor(scaled_feat, dtype=torch.float32, device=self.device)
        return self.predict_preprocessed(tensor_in, t_grid, dp_res, derv_res, threshold=threshold)

    def fine_tune(self, X_new, Y_new, epochs=10, batch_size=32, lr=1e-4):
        self.model.train()
        dataset = torch.utils.data.TensorDataset(
            torch.tensor(X_new, dtype=torch.float32),
            torch.tensor(Y_new, dtype=torch.float32)
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.BCEWithLogitsLoss()

        for _ in range(epochs):
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                out = self.model(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()

        if self.model_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.model_path)), exist_ok=True)
            torch.save(self.model.state_dict(), self.model_path)
        return True
