"""
Architectures 1D-CNN & ResNet-1D cho Phân loại Đa nhãn Chế độ Dòng chảy PTA.
Trích xuất đặc trưng cục bộ (độ dốc, điểm uốn, vùng nằm ngang) trên chuỗi áp suất & đạo hàm Bourdet.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ResNetBlock1D(nn.Module):
    """
    Khối 1D Residual Block có Conv1D -> BatchNorm -> ReLU -> Conv1D -> BatchNorm + Shortcut.
    """
    def __init__(self, in_channels, out_channels, stride=1, dropout=0.2):
        super(ResNetBlock1D, self).__init__()
        
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=5, stride=stride, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=dropout)
        
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=5, stride=1, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )
            
    def forward(self, x):
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out += residual
        out = self.relu(out)
        return out

class SEBlock1D(nn.Module):
    """
    Dual-Pool Squeeze-and-Excitation 1D Channel Attention Block (Avg + Max Pooling).
    Tự động tái cân chỉnh trọng số các kênh đặc trưng dựa trên cả xu thế trung bình (IARF plateau)
    và cực trị cục bộ (Dual Porosity dip, Boundary reflection):
    (Global Avg Pool + Global Max Pool) -> FC -> GELU -> FC -> Sigmoid -> Scale.
    """
    def __init__(self, channels, reduction=16):
        super(SEBlock1D, self).__init__()
        reduced_channels = max(channels // reduction, 8)
        self.fc1 = nn.Conv1d(channels, reduced_channels, kernel_size=1, bias=True)
        self.fc2 = nn.Conv1d(reduced_channels, channels, kernel_size=1, bias=True)
        self.act = nn.GELU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x shape: [Batch, C, L]
        w_avg = F.adaptive_avg_pool1d(x, 1)  # [Batch, C, 1]
        w_max = F.adaptive_max_pool1d(x, 1)  # [Batch, C, 1]
        w = self.fc2(self.act(self.fc1(w_avg))) + self.fc2(self.act(self.fc1(w_max)))
        w = self.sigmoid(w)                  # [Batch, C, 1]
        return x * w

class MultiScaleDilatedConv1D(nn.Module):
    """
    Khối tích chập đa tỷ lệ kết hợp Bộ Trích Xuất Vi Phân Vật Lý Nội Tại (Physics-Informed Differential Stem):
    - 4 nhánh Dilated Conv1D (dilation 1, 1, 2, 3) bắt đặc trưng đa chu kỳ log.
    - Nhánh vi phân vật lý nội tại tự động tính:
      + Đạo hàm bậc 1 (Local Log-Slope dx/dt)
      + Đạo hàm bậc 2 (Local Curvature d2x/dt2 bắt đáy chữ V Dual Porosity và điểm gãy Fault)
      + Độ lệch liên kênh (log(dp) - log(dp') phân biệt WBS 1:1, Linear 1:2, Bilinear 1:4, IARF)
    """
    def __init__(self, in_channels, out_channels):
        super(MultiScaleDilatedConv1D, self).__init__()
        branch_channels = out_channels // 4
        
        # Nhánh 1: Kernel 3, Dilation 1 (Vi mô cục bộ)
        self.b1 = nn.Sequential(
            nn.Conv1d(in_channels, branch_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(branch_channels),
            nn.GELU()
        )
        # Nhánh 2: Kernel 5, Dilation 1 (Chuyển tiếp trung gian)
        self.b2 = nn.Sequential(
            nn.Conv1d(in_channels, branch_channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(branch_channels),
            nn.GELU()
        )
        # Nhánh 3: Kernel 7, Dilation 2 (Đặc trưng trải rộng 1-2 chu kỳ log)
        self.b3 = nn.Sequential(
            nn.Conv1d(in_channels, branch_channels, kernel_size=7, dilation=2, padding=6, bias=False),
            nn.BatchNorm1d(branch_channels),
            nn.GELU()
        )
        # Nhánh 4: Kernel 11, Dilation 3 (Đặc trưng biên toàn cục)
        self.b4 = nn.Sequential(
            nn.Conv1d(in_channels, branch_channels, kernel_size=11, dilation=3, padding=15, bias=False),
            nn.BatchNorm1d(branch_channels),
            nn.GELU()
        )
        
        self.proj = nn.Conv1d(branch_channels * 4, out_channels, kernel_size=1, bias=False)
        
        # Nhánh đặc trưng vi phân vật lý nội tại (3 * in_channels + 1 kênh)
        phys_in_dim = in_channels * 3 + 1
        self.phys_stem = nn.Sequential(
            nn.Conv1d(phys_in_dim, out_channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()

    def _compute_physics_differentials(self, x):
        # Đạo hàm bậc 1 (sai phân hữu hạn tiến/lùi)
        dx = x[:, :, 1:] - x[:, :, :-1]
        dx = torch.cat([dx[:, :, :1], dx], dim=-1)
        # Đạo hàm bậc 2 (độ cong cục bộ)
        ddx = dx[:, :, 1:] - dx[:, :, :-1]
        ddx = torch.cat([ddx[:, :, :1], ddx], dim=-1)
        # Khoảng cách tỷ số giữa kênh 0 (log dp) và kênh 1 (log dp')
        ch_diff = x[:, :1, :] - x[:, -1:, :]
        return torch.cat([x, dx * 5.0, ddx * 10.0, ch_diff], dim=1)

    def forward(self, x):
        out = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)
        phys_feat = self.phys_stem(self._compute_physics_differentials(x))
        out = self.act(self.bn(self.proj(out) + phys_feat))
        return out

class SEResNetBlock1D(nn.Module):
    """
    Khối SE-ResNet-1D chuyên sâu kết hợp Residual Connection, Squeeze-and-Excitation Attention,
    và hàm kích hoạt GELU mượt mà.
    """
    def __init__(self, in_channels, out_channels, stride=1, dropout=0.2, reduction=16):
        super(SEResNetBlock1D, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=5, stride=stride, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act1 = nn.GELU()
        self.dropout = nn.Dropout(p=dropout)
        
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=5, stride=1, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.se = SEBlock1D(out_channels, reduction=reduction)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        self.act2 = nn.GELU()

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out += residual
        out = self.act2(out)
        return out

class DeepSEResNet1D(nn.Module):
    """
    Mô hình Deep SE-ResNet-1D SOTA Công Suất Cao dành riêng cho Thử Vỉa Dầu Khí:
    - Đầu vào: 2 kênh [log(Delta p), log(Delta p')] kích thước [Batch, 2, 128].
    - Tầng Stem: MultiScaleDilatedConv1D bắt trọn mọi thang đo chu kỳ Bourdet.
    - 4 Tầng ResNet Sâu với SE-Channel Attention: 64 -> 128 -> 256 -> 512 kênh.
    - Dual Pooling: Kết hợp đồng thời AdaptiveAvgPool1d và AdaptiveMaxPool1d (1024 chiều)
      giúp vừa nắm bắt xu thế trung bình vừa bắt các cực trị/điểm uốn cục bộ.
    - Phân loại đa nhãn 8 Flow Regimes với LayerNorm và Head 2 tầng.
    """
    def __init__(self, in_channels=2, num_classes=8, base_channels=64, dropout=0.25):
        super(DeepSEResNet1D, self).__init__()
        
        self.stem = MultiScaleDilatedConv1D(in_channels, base_channels)
        
        # Stage 1: [B, 64, 128]
        self.stage1 = nn.Sequential(
            SEResNetBlock1D(base_channels, base_channels, stride=1, dropout=dropout),
            SEResNetBlock1D(base_channels, base_channels, stride=1, dropout=dropout)
        )
        # Stage 2: [B, 128, 64]
        self.stage2 = nn.Sequential(
            SEResNetBlock1D(base_channels, base_channels * 2, stride=2, dropout=dropout),
            SEResNetBlock1D(base_channels * 2, base_channels * 2, stride=1, dropout=dropout)
        )
        # Stage 3: [B, 256, 32]
        self.stage3 = nn.Sequential(
            SEResNetBlock1D(base_channels * 2, base_channels * 4, stride=2, dropout=dropout),
            SEResNetBlock1D(base_channels * 4, base_channels * 4, stride=1, dropout=dropout)
        )
        # Stage 4: [B, 512, 16]
        self.stage4 = nn.Sequential(
            SEResNetBlock1D(base_channels * 4, base_channels * 8, stride=2, dropout=dropout),
            SEResNetBlock1D(base_channels * 8, base_channels * 8, stride=1, dropout=dropout)
        )
        
        final_channels = base_channels * 8
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        
        # Dual Pooling Head: final_channels * 2 = 1024
        self.head = nn.Sequential(
            nn.LayerNorm(final_channels * 2),
            nn.Linear(final_channels * 2, 256),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes)
        )
        
        # Nhánh phân tích chuyên biệt 3 vùng thời gian (Early / Middle / Late Temporal Pyramid Head)
        self.region_head = nn.Sequential(
            nn.LayerNorm(final_channels * 3),
            nn.Linear(final_channels * 3, 256),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes)
        )

    def _forward_backbone(self, x):
        out = self.stem(x)
        out = self.stage1(out)
        out = self.stage2(out)
        out = self.stage3(out)
        out = self.stage4(out)
        return out

    def extract_features(self, x):
        """Trích xuất vector đặc trưng tiềm ẩn (embedding) 1024 chiều trước phân loại."""
        out = self._forward_backbone(x)
        avg_f = self.avg_pool(out).squeeze(-1)
        max_f = self.max_pool(out).squeeze(-1)
        feats = torch.cat([avg_f, max_f], dim=1)
        return feats

    def forward(self, x):
        out = self._forward_backbone(x)
        avg_f = self.avg_pool(out).squeeze(-1)
        max_f = self.max_pool(out).squeeze(-1)
        feats = torch.cat([avg_f, max_f], dim=1)
        
        # Trích xuất đặc trưng 3 miền thời gian: Early [0:4], Middle [4:12], Late [12:16]
        early_f = torch.mean(out[:, :, :4], dim=-1)
        mid_f = torch.mean(out[:, :, 4:12], dim=-1)
        late_f = torch.mean(out[:, :, -4:], dim=-1)
        reg_feats = torch.cat([early_f, mid_f, late_f], dim=1)
        
        logits = self.head(feats) + 0.5 * self.region_head(reg_feats)
        return logits

class ResNet1D(nn.Module):
    """
    ResNet-1D Classifier chuẩn cho dữ liệu chuỗi 2 kênh [log(p), log(p')].
    """
    def __init__(self, in_channels=2, num_classes=8, base_channels=32, dropout=0.3):
        super(ResNet1D, self).__init__()
        
        self.prep = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True)
        )
        
        self.layer1 = ResNetBlock1D(base_channels, base_channels, stride=1, dropout=dropout)
        self.layer2 = ResNetBlock1D(base_channels, base_channels * 2, stride=2, dropout=dropout)
        self.layer3 = ResNetBlock1D(base_channels * 2, base_channels * 4, stride=2, dropout=dropout)
        self.layer4 = ResNetBlock1D(base_channels * 4, base_channels * 8, stride=2, dropout=dropout)
        
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(base_channels * 8, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        # x shape: [Batch, 2, Sequence_Length]
        out = self.prep(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        
        out = self.global_pool(out).squeeze(-1) # [Batch, Base*8]
        logits = self.classifier(out)          # [Batch, Num_Classes]
        return logits
