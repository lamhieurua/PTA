"""
Hàm Mất Mát Ràng Buộc Đặc Trưng Vật Lý (Physics-Informed Feature-Constrained Loss) cho PTA.
LƯU Ý MINH BẠCH KỸ THUẬT:
- Mô-đun này áp dụng ràng buộc đặc trưng hình học ở mức đầu ra/đầu vào gồm:
  (1) Focal-weighted BCE cho mất cân bằng lớp đa nhãn,
  (2) Phạt độ dốc hình học log-log Bourdet trên 3 miền Early/Middle/Late,
  (3) Phạt mâu thuẫn đồng thời biên loại trừ (ví dụ PSS vs Constant_Pressure).
- Mô-đun này KHÔNG giải PDE residual của phương trình khuếch tán áp suất.
Giữ alias `PetroleumPINNLoss` để tương thích ngược với các script và bộ kiểm thử hiện có.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsInformedFeatureConstrainedLoss(nn.Module):
    """
    Hàm mất mát ràng buộc đặc trưng vật lý (Physics-Informed Feature-Constrained Loss) cho PTA:
    Tổ hợp: BCE/Focal đa nhãn + ràng buộc độ dốc hình học Bourdet + ràng buộc loại trừ chế độ biên.
    (Không giải trực tiếp phương trình vi phân đạo hàm riêng PDE khuếch tán áp suất.)
    """
    def __init__(
        self,
        bce_weight: float = 1.0,
        slope_weight: float = 0.15,
        causality_weight: float = 0.05,
        pos_weight: Optional[torch.Tensor] = None,
        use_asymmetric_boost: bool = True,
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.slope_weight = slope_weight
        self.causality_weight = causality_weight
        self.use_asymmetric_boost = bool(use_asymmetric_boost)
        self.bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        # Các độ dốc lý thuyết chuẩn quốc tế theo từng chế độ dòng
        # 0: WBS (+1.0), 1: Linear (+0.5), 2: Bilinear (+0.25), 3: IARF (0.0)
        # 4: Dual Porosity (chữ V), 5: Closed Boundary (+1.0), 6: Constant Pressure (sụt nhanh), 7: Fault
        self.target_slopes = {
            0: 1.0,    # WBS (Early time)
            1: 0.5,    # Linear (1:2)
            2: 0.25,   # Bilinear (1:4)
            3: 0.0,    # IARF (Horizontal Plateau)
            4: -0.5,   # Spherical or Dual Porosity dip
            5: 1.0     # Closed Boundary (Late time)
        }

    def compute_bourdet_slopes(self, x_curves: torch.Tensor) -> torch.Tensor:
        """
        Tính đạo hàm độ dốc d(ln P') / d(ln t) từ chuỗi đầu vào [Batch, 2, L].
        Kênh 0: Áp suất hoặc log(t), Kênh 1: Đạo hàm Bourdet log scale.
        """
        B, C, L = x_curves.shape
        # Lấy kênh đạo hàm Bourdet (kênh 1)
        der_vals = x_curves[:, 1, :]  # [B, L]
        # Sai phân bậc một xấp xỉ độ dốc
        slopes = der_vals[:, 1:] - der_vals[:, :-1]  # [B, L - 1]
        return slopes

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        x_curves: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, dict]:
        """
        Tham số:
        - logits: [Batch, num_classes] (Đầu ra mạng nơ-ron trước Sigmoid)
        - targets: [Batch, num_classes] (Nhãn Ground Truth thực nghiệm)
        - x_curves: [Batch, 2, L] (Đặc trưng đường cong Δp và Δp' nạp vào mạng)
        """
        # 1. Mất mát phân loại đa nhãn kết hợp Asymmetric Focal Weighting (tăng độ nhạy cho các chế độ hiếm)
        bce_raw = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        probs_all = torch.sigmoid(logits)
        p_t = targets * probs_all + (1.0 - targets) * (1.0 - probs_all)
        focal_factor = (1.0 - p_t).pow(1.5)
        # Tăng trọng số cho các lớp dương hiếm (chỉ số 1, 2, 4, 5, 6, 7)
        class_boost = torch.ones_like(targets)
        if self.use_asymmetric_boost and targets.shape[-1] == 8:
            rare_weights = torch.tensor([1.0, 2.5, 3.0, 1.0, 2.8, 2.5, 2.8, 2.2], device=logits.device, dtype=logits.dtype)
            class_boost = 1.0 + targets * (rare_weights - 1.0)
        loss_bce = torch.mean(bce_raw * (0.5 + 0.5 * focal_factor) * class_boost)
        if self.bce_loss.pos_weight is not None:
            loss_bce = 0.5 * loss_bce + 0.5 * self.bce_loss(logits, targets)

        loss_slope = torch.tensor(0.0, device=logits.device)
        loss_causality = torch.tensor(0.0, device=logits.device)

        if x_curves is not None and self.slope_weight > 0:
            probs = probs_all  # [Batch, num_classes]
            slopes = self.compute_bourdet_slopes(x_curves)  # [B, L-1]
            L_slopes = slopes.shape[1]

            # Chia 3 vùng thời gian chuẩn thử vỉa
            early_end = max(1, L_slopes // 4)
            mid_start = early_end
            mid_end = max(mid_start + 1, int(L_slopes * 0.75))
            late_start = mid_end

            slope_penalties = []

            # A. Kiểm tra WBS: Độ dốc dương ở giai đoạn Early time
            if probs.shape[1] > 0:
                p_wbs = probs[:, 0]
                early_slopes = slopes[:, :early_end]
                dev_wbs = torch.min(torch.abs(early_slopes - 0.02), dim=-1).values
                slope_penalties.append(torch.mean(p_wbs * dev_wbs))

            # B. Kiểm tra IARF: Độ dốc ~ 0 (nằm ngang) ở giai đoạn Middle time
            if probs.shape[1] > 3:
                p_iarf = probs[:, 3]
                mid_slopes = slopes[:, mid_start:mid_end]
                dev_iarf = torch.min(torch.abs(mid_slopes - 0.0), dim=-1).values
                slope_penalties.append(torch.mean(p_iarf * dev_iarf))

            # C. Kiểm tra Closed Boundary (PSS): Độ dốc dương tăng mạnh ở Late time
            if probs.shape[1] > 5:
                p_closed = probs[:, 5]
                late_slopes = slopes[:, late_start:]
                dev_closed = torch.min(F.relu(0.01 - late_slopes), dim=-1).values
                slope_penalties.append(torch.mean(p_closed * dev_closed))

            # D. Kiểm tra Constant Pressure: Đạo hàm giảm ở Late time
            if probs.shape[1] > 6:
                p_cp = probs[:, 6]
                late_slopes = slopes[:, late_start:]
                dev_cp = torch.min(F.relu(late_slopes), dim=-1).values
                slope_penalties.append(torch.mean(p_cp * dev_cp))

            if slope_penalties:
                loss_slope = torch.stack(slope_penalties).mean()

            # 2. Ràng buộc nhân quả thời gian & loại trừ vật lý (Causality & Boundary Exclusivity):
            if probs.shape[1] > 6:
                # Không thể vừa biên kín hoàn toàn (PSS) vừa biên áp suất không đổi (Constant Pressure)
                inconsistency = (
                    probs[:, 0] * probs[:, 5] * (1.0 - probs[:, 3]) +
                    0.5 * probs[:, 5] * probs[:, 6]
                )
                loss_causality = torch.mean(inconsistency)

        # Tổng hợp hàm mất mát ràng buộc đặc trưng vật lý
        total_loss = (
            self.bce_weight * loss_bce +
            self.slope_weight * loss_slope +
            self.causality_weight * loss_causality
        )

        loss_breakdown = {
            'total_loss': float(total_loss.item()),
            'bce_loss': float(loss_bce.item()),
            'slope_physics_loss': float(loss_slope.item()),
            'causality_loss': float(loss_causality.item())
        }

        return total_loss, loss_breakdown


# Alias tương thích ngược cho các import cũ (không phá vỡ Colab/pytest)
PetroleumPINNLoss = PhysicsInformedFeatureConstrainedLoss
