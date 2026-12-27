"""
Wavelet Kolmogorov-Arnold Network (Wavelet-KAN) cho Phân tích Áp suất Chuyển tiếp Giếng Khoan (PTA).
Mô hình KAN tích hợp các hàm kích hoạt Wavelet học được (Morlet & Mexican Hat Wavelets)
cho phép biểu diễn các vùng chuyển tiếp tần số cao và điểm uốn cục bộ (Dual Porosity dip, đứt gãy hẹp).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class WaveletLinear1D(nn.Module):
    """
    Lớp Wavelet-KAN 1D:
    Mỗi kết nối nơ-ron học một hàm cơ sở wavelet kết hợp với trọng số tuyến tính:
    y = W_base * SiLU(x) + sum_k W_k * Wavelet( (x - mu_k) / s_k )
    """
    def __init__(self, in_features: int, out_features: int, wavelet_type: str = "mexican_hat"):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.wavelet_type = wavelet_type

        # Nhánh tuyến tính chuẩn hóa SiLU
        self.base_weight = nn.Parameter(torch.Tensor(out_features, in_features))
        
        # Tham số dịch chuyển (mu) và tỷ lệ (scale) cho Wavelets
        self.translation = nn.Parameter(torch.zeros(out_features, in_features))
        self.scale = nn.Parameter(torch.ones(out_features, in_features))
        self.wavelet_weight = nn.Parameter(torch.Tensor(out_features, in_features))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.uniform_(self.wavelet_weight, -0.1, 0.1)
        nn.init.uniform_(self.translation, -0.5, 0.5)
        nn.init.ones_(self.scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [Batch, in_features]
        base_out = F.linear(F.silu(x), self.base_weight)

        # Tính Wavelet transform
        # x_expanded: [Batch, 1, in_features], translation: [1, out_features, in_features]
        x_in = x.unsqueeze(1) # [B, 1, In]
        s = torch.clamp(torch.abs(self.scale.unsqueeze(0)), min=0.1) # [1, Out, In]
        t = self.translation.unsqueeze(0) # [1, Out, In]
        
        x_scaled = (x_in - t) / s

        if self.wavelet_type == "morlet":
            wavelet_val = torch.cos(1.75 * x_scaled) * torch.exp(-0.5 * x_scaled ** 2)
        elif self.wavelet_type == "hybrid":
            mexican = (1.0 - x_scaled ** 2) * torch.exp(-0.5 * x_scaled ** 2)
            morlet = torch.cos(1.75 * x_scaled) * torch.exp(-0.5 * x_scaled ** 2)
            wavelet_val = 0.6 * mexican + 0.4 * morlet
        else:
            # Mexican Hat + bậc hài Morlet phụ trợ bắt điểm uốn & dao động tần số cao
            mexican = (1.0 - x_scaled ** 2) * torch.exp(-0.5 * x_scaled ** 2)
            morlet = torch.cos(1.75 * x_scaled) * torch.exp(-0.5 * x_scaled ** 2)
            wavelet_val = 0.75 * mexican + 0.25 * morlet

        # Nhân với trọng số wavelet và cộng dồn trên trục in_features
        wavelet_out = torch.sum(wavelet_val * self.wavelet_weight.unsqueeze(0), dim=-1) # [B, Out]

        return base_out + wavelet_out


class WaveletKAN1D(nn.Module):
    """
    Kiến trúc Deep Wavelet-KAN 1D phân loại 8 chế độ dòng chảy thử vỉa:
    Đầu vào: Chuỗi [Batch, 2, 128]
    Stem tích chập rút gọn đặc trưng -> Các tầng WaveletLinear1D -> Head phân loại 8 nhãn.
    """
    def __init__(
        self,
        in_channels: int = 2,
        seq_len: int = 128,
        num_classes: int = 8,
        hidden_dim: int = 64,
        wavelet_type: str = "mexican_hat"
    ):
        super().__init__()
        self.num_classes = num_classes
        
        # Stem tích chập trích xuất vector đặc trưng không gian
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, stride=2, padding=2), # [B, 32, 64]
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),           # [B, 64, 32]
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(16)                                        # [B, 64, 16]
        )
        
        flattened_dim = 64 * 16 # 1024
        
        # Các tầng Wavelet-KAN
        self.kan1 = WaveletLinear1D(flattened_dim, hidden_dim, wavelet_type=wavelet_type)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(0.2)
        
        self.kan2 = WaveletLinear1D(hidden_dim, hidden_dim // 2, wavelet_type=wavelet_type)
        self.norm2 = nn.LayerNorm(hidden_dim // 2)
        
        self.head = nn.Linear(hidden_dim // 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [Batch, 2, 128]
        feat = self.stem(x)
        feat_flat = feat.flatten(start_dim=1)
        
        out = self.dropout1(self.norm1(self.kan1(feat_flat)))
        out = self.norm2(self.kan2(out))
        logits = self.head(out)
        return logits
