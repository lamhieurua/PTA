"""
Mamba PTA Flow Regime Agent - Autonomous AI Agent chuyên sâu cho mô hình Mamba-1D (Selective SSM).
Chức năng: Trích xuất và ghi nhớ trạng thái khuếch tán áp suất liên tục trên chuỗi thời gian siêu dài,
kết hợp cơ chế lọc chọn lọc trạng thái (Selective State Space) khử nhiễu đo đạc cảm biến đáy giếng PDG.
Tối ưu hóa chạy trên GPU NVIDIA RTX 4060 autocast FP16 và CPU đa nhân.
"""

import os
import torch
import torch.nn as nn
import numpy as np

from src.models.mamba1d import MambaSSM1D
from src.data.bourdet import compute_bourdet_derivative
from src.data.preprocessor import log_resample_curve, minmax_scale_log_features, ensure_positive_delta_p
from src.data.generator import FLOW_REGIMES
from src.utils.hardware import get_optimal_device, configure_hardware_performance


from src.utils.paths import get_weights_path

class MambaAgent:
    """
    Autonomous AI Agent quản lý và suy luận chuyên sâu với kiến trúc Mamba-1D (SOTA State-Space Models).
    Chuyên biệt ghi nhớ trạng thái chuyển tiếp áp suất phi tuyến và dội sóng phản xạ biên vỉa.
    """
    def __init__(self, model_path=None, device=None):
        self.agent_name = "Mamba-1D State Space Expert"
        raw_dev = device or configure_hardware_performance()
        self.device = torch.device(raw_dev) if isinstance(raw_dev, str) else raw_dev
        self.model_path = model_path if model_path is not None else get_weights_path("best_mamba1d.pth")
        self.is_loaded = False
        self.model_variant = "Deep Bi-Mamba-1D (SSM)"

        # Khởi tạo mô hình Mamba SOTA
        self.model = MambaSSM1D(
            in_channels=2,
            seq_len=128,
            num_classes=8,
            d_model=128,
            d_state=16,
            num_layers=4,
            dropout=0.15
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
        """
        Tính toán Shannon Entropy của phân phối xác suất dự đoán để đo lường độ bất định:
        H = - sum(p * log2(p) + (1-p) * log2(1-p)) / N
        Entropy thấp -> Mô hình rất chắc chắn về chẩn đoán.
        """
        eps = 1e-7
        p_clipped = np.clip(probs, eps, 1.0 - eps)
        binary_entropy = -(p_clipped * np.log2(p_clipped) + (1.0 - p_clipped) * np.log2(1.0 - p_clipped))
        return float(np.mean(binary_entropy))

    def predict_preprocessed(self, tensor_in: torch.Tensor, t_grid: np.ndarray, dp_res: np.ndarray, derv_res: np.ndarray, threshold: float = 0.5) -> dict:
        """
        Suy luận siêu tốc từ tensor [1, 2, 128] đã chuẩn hóa trên GPU/CPU
        kết hợp Bi-Mamba Parallel Prefix Scan v4.0 và Tensor Cores AMP FP16.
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
        """
        Quy trình tiền xử lý và suy luận chẩn đoán chế độ dòng chảy.
        """
        self.model.eval()

        # 0. Chuẩn hóa biến thiên áp suất dương Delta P > 0
        dt_clean, dp_clean = ensure_positive_delta_p(dt, dp)

        # 1. Tính đạo hàm Bourdet với hệ số làm mịn L hoặc dùng đạo hàm chuẩn truyền vào
        if bourdet_dp is not None and len(bourdet_dp) == len(dt_clean):
            bourdet_dp = np.maximum(np.asarray(bourdet_dp, dtype=np.float64), 1e-6)
        else:
            bourdet_dp = compute_bourdet_derivative(dt_clean, dp_clean, L=L_factor)

        # 2. Log-resampling 128 điểm chuẩn
        t_grid, dp_res, derv_res = log_resample_curve(dt_clean, dp_clean, bourdet_dp, target_points=128)

        # 3. Chuẩn hóa Min-Max
        raw_feat = np.zeros((1, 2, 128), dtype=np.float32)
        raw_feat[0, 0, :] = dp_res
        raw_feat[0, 1, :] = derv_res
        scaled_feat = minmax_scale_log_features(raw_feat)

        tensor_in = torch.tensor(scaled_feat, dtype=torch.float32, device=self.device)
        return self.predict_preprocessed(tensor_in, t_grid, dp_res, derv_res, threshold=threshold)

    def fine_tune_step(self, x_batch: torch.Tensor, y_batch: torch.Tensor, optimizer: torch.optim.Optimizer, criterion=None) -> float:
        """Thực hiện một bước tối ưu hóa tham số."""
        self.model.train()
        optimizer.zero_grad()
        logits = self.model(x_batch)
        if criterion is None:
            criterion = nn.BCEWithLogitsLoss()
        
        # Nếu là PetroleumPINNLoss
        if hasattr(criterion, 'forward') and 'x_curves' in criterion.forward.__code__.co_varnames:
            loss, _ = criterion(logits, y_batch, x_curves=x_batch)
        else:
            loss = criterion(logits, y_batch)

        loss.backward()
        optimizer.step()
        return float(loss.item())

    def fine_tune(self, X_new, Y_new, epochs=10, batch_size=32, lr=1e-4):
        """
        Fine-tune mô hình Bi-Mamba-1D khi nhận dữ liệu thực tế mới.
        """
        print(f"[{self.agent_name}] Bắt đầu Fine-tuning trên {len(X_new)} mẫu mới ({epochs} Epochs)...")
        self.model.train()
        dataset = torch.utils.data.TensorDataset(
            torch.tensor(X_new, dtype=torch.float32),
            torch.tensor(Y_new, dtype=torch.float32)
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)
        criterion = nn.BCEWithLogitsLoss()
        for epoch in range(1, epochs + 1):
            for x_b, y_b in loader:
                x_b, y_b = x_b.to(self.device), y_b.to(self.device)
                self.fine_tune_step(x_b, y_b, optimizer, criterion)
        if self.model_path and os.path.exists(os.path.dirname(self.model_path)):
            try:
                torch.save(self.model.state_dict(), self.model_path)
            except Exception:
                pass
        return True

