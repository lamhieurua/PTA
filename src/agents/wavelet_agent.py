"""
[LEGACY AGENT — KHÔNG ĐƯỢC PTACoordinatorAgent SỬ DỤNG]
Tác tử Wavelet-KAN chính (active) hiện nay là `src/agents/wavelet_kan_agent.py`
(sử dụng trọng số `data/best_wavelet_kan1d.pth` và hỗ trợ `predict_preprocessed` / FP16 AMP).
Giữ lại tệp này chỉ để tránh phá vỡ mã tham chiếu cũ.
"""

import os
from typing import Dict, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.models.wavelet_kan import WaveletKAN1D
from src.data.generator import FLOW_REGIMES


class WaveletKANAgent:
    """
    Tác tử chuyên gia Wavelet Kolmogorov-Arnold Network (Wavelet-KAN Expert).
    """
    def __init__(
        self,
        model_path: Optional[str] = "data/best_wavelet_kan.pth",
        device: Optional[str] = None,
        learning_rate: float = 1e-4
    ):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = WaveletKAN1D(in_channels=2, seq_len=128, num_classes=len(FLOW_REGIMES)).to(self.device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=1e-4)
        self.criterion = nn.BCEWithLogitsLoss()
        self.model_path = model_path

        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        else:
            self.model.eval()

    def predict_proba(self, x: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        """
        Dự báo phân phối xác suất cho 8 chế độ dòng chảy.
        """
        self.model.eval()
        if isinstance(x, np.ndarray):
            x_tensor = torch.tensor(x, dtype=torch.float32, device=self.device)
        else:
            x_tensor = x.to(self.device)

        if x_tensor.dim() == 2:
            x_tensor = x_tensor.unsqueeze(0)

        with torch.no_grad():
            logits = self.model(x_tensor)
            probs = torch.sigmoid(logits).cpu().numpy()

        return probs

    def fine_tune_step(
        self,
        x: Union[np.ndarray, torch.Tensor],
        y_true: Union[np.ndarray, torch.Tensor],
        epochs: int = 5,
        lr: float = 1e-5
    ) -> float:
        """
        Thực hiện bước fine-tune nhanh trong vòng lặp học chủ động (Active Learning).
        """
        self.model.train()
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

        if isinstance(x, np.ndarray):
            x_tensor = torch.tensor(x, dtype=torch.float32, device=self.device)
        else:
            x_tensor = x.to(self.device)

        if isinstance(y_true, np.ndarray):
            y_tensor = torch.tensor(y_true, dtype=torch.float32, device=self.device)
        else:
            y_tensor = y_true.to(self.device)

        if x_tensor.dim() == 2:
            x_tensor = x_tensor.unsqueeze(0)
        if y_tensor.dim() == 1:
            y_tensor = y_tensor.unsqueeze(0)

        last_loss = 0.0
        for _ in range(epochs):
            self.optimizer.zero_grad()
            logits = self.model(x_tensor)
            loss = self.criterion(logits, y_tensor)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            last_loss = float(loss.item())

        self.model.eval()
        return last_loss

    def save_model(self, path: Optional[str] = None):
        save_path = path or self.model_path
        if save_path:
            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
            torch.save(self.model.state_dict(), save_path)

    def load_model(self, path: str):
        if os.path.exists(path):
            self.model.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
            self.model.eval()
