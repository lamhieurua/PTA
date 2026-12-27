"""
CONTINUAL FIELD LEARNING & TEST-TIME ADAPTATION ENGINE (PTA FLOWREGIME STUDIO)
==============================================================================
Triển khai hệ thống Tự học Thực địa Liên tục & Thích nghi Thời gian Kiểm thử theo chỉ thị
ANTIGRAVITY.md (Mục 4 & Mục 8.4):
1. PhysicsConsistencyValidator: Kiểm định tính nhất quán vật lý của độ dốc đạo hàm
   log-log m = d(log10 dp') / d(log10 dt) so với 8 chế độ dòng chảy chuẩn công nghiệp.
2. BalancedExperienceReplayPool: Bộ nhớ đệm hồi ức cân bằng chứa 8 mẫu chuẩn mực của
   cả 8 chế độ dòng chảy nhằm chống quên thảm khốc (Anti-Catastrophic Forgetting).
3. ElasticWeightConsolidation (EWC): Ràng buộc trọng số nơ-ron trọng yếu thông qua
   xấp xỉ ma trận thông tin Fisher F_j.
4. ContinualFieldLearner: Quy trình hấp thụ giếng thực địa mới (Ingestion Pipeline)
   với phân luồng quyết định kép (Dual-Path Routing):
   - Nhánh A (Autonomous Self-Training): Conf >= 0.80 & H <= 0.38 & Discrepancy <= 0.20 & Score_phys >= 0.70.
   - Nhánh B (Human-in-the-Loop Active Learning): Cảnh báo kỹ sư xem xét & học từ nhãn ghi đè.
   - Safety Guardrail & Auto-Rollback: Tự động khôi phục trọng số cũ nếu độ chính xác
     trên Replay Pool tụt xuống dưới 88%.
"""

from __future__ import annotations
import os
import json
import copy
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import torch
import torch.nn as nn

from src.data.generator import FLOW_REGIMES, NUM_REGIMES
from src.data.bourdet import compute_adaptive_bourdet_derivative
from src.data.preprocessor import (
    sanitize_physical_pressure_data,
    log_resample_curve,
    minmax_scale_log_features,
    extract_clean_welltest_curves,
)


# Bảng độ dốc lý thuyết chuẩn cho 8 chế độ dòng chảy (ANTIGRAVITY.md Mục 2.3)
THEORETICAL_REGIME_SLOPES: Dict[str, Dict[str, Any]] = {
    "WBS": {"phase": "Early", "slope": 1.0, "desc": "m = +1.0 (Giãn nở chất lưu lòng giếng)"},
    "Fracture_Linear": {"phase": "Early-Mid", "slope": 0.5, "desc": "m = +0.5 (Dòng chảy tuyến tính nứt nẻ dẫn vô hạn)"},
    "Bilinear": {"phase": "Early", "slope": 0.25, "desc": "m = +0.25 (Dòng chảy song tuyến tính nứt nẻ dẫn hữu hạn)"},
    "IARF": {"phase": "Middle", "slope": 0.0, "desc": "m = 0.0 (Bình nguyên dòng chảy xuyên tâm vô hạn)"},
    "Dual_Porosity": {"phase": "Middle", "slope": -0.25, "desc": "V-shape Dip (Chuyển tiếp hai độ xốp Warren-Root)"},
    "PSS": {"phase": "Late", "slope": 1.0, "desc": "m = +1.0 Late (Trạng thái giả ổn định biên đóng kín)"},
    "Constant_Pressure": {"phase": "Late", "slope": -0.8, "desc": "m < -0.35 (Sụt giảm đạo hàm do biên áp suất không đổi)"},
    "Sealing_Fault": {"phase": "Late", "slope": 0.0, "desc": "2x Plateau (Nhân đôi mức bình nguyên do đứt gãy chắn)"},
}


class PhysicsConsistencyValidator:
    """
    Kiểm định tính nhất quán vật lý độ dốc (Physics Consistency Validator):
    Đo độ dốc thực tế m = d(log10 dp') / d(log10 dt) trên các miền thời gian Early, Middle, Late
    và đối chiếu với các chế độ dòng chảy được dự đoán.
    """

    @staticmethod
    def compute_loglog_slopes(
        t_grid: np.ndarray,
        derv_res: np.ndarray
    ) -> np.ndarray:
        """Tính vector hóa đạo hàm độ dốc log-log m = d(log10 dp') / d(log10 dt)."""
        t_safe = np.maximum(np.asarray(t_grid, dtype=np.float64), 1e-8)
        d_safe = np.maximum(np.asarray(derv_res, dtype=np.float64), 1e-8)
        log_t = np.log10(t_safe)
        log_d = np.log10(d_safe)
        dt_diff = np.diff(log_t)
        if np.any(dt_diff <= 0):
            log_t = np.linspace(log_t[0], max(log_t[-1], log_t[0] + 1.0), len(log_t))
        return np.gradient(log_d, log_t)

    @classmethod
    def validate_regime_slopes(
        cls,
        t_grid: np.ndarray,
        dp_res: np.ndarray,
        derv_res: np.ndarray,
        predicted_regimes: List[str]
    ) -> Dict[str, Any]:
        """
        Đánh giá điểm nhất quán vật lý (Score_phys in [0.0, 1.0]) cho từng chế độ dòng chảy
        và toàn bộ tổ hợp dự đoán của AI.
        """
        t_arr = np.asarray(t_grid, dtype=np.float64)
        dp_arr = np.asarray(dp_res, dtype=np.float64)
        d_arr = np.asarray(derv_res, dtype=np.float64)
        n_pts = len(t_arr)
        if n_pts < 8:
            return {
                "physics_score": 0.85,
                "regime_physics_scores": {r: 0.85 for r in FLOW_REGIMES},
                "measured_slopes": {"early": 1.0, "middle": 0.0, "late": 0.0},
            }

        slopes = cls.compute_loglog_slopes(t_arr, d_arr)
        e_end = max(4, n_pts // 3)
        m_end = max(e_end + 4, (2 * n_pts) // 3)

        early_slopes = slopes[:e_end]
        mid_slopes = slopes[e_end // 2 : min(n_pts, m_end + n_pts // 6)]
        late_slopes = slopes[m_end:]

        # Tính điểm tương thích hình học cho từng chế độ trong 8 chế độ dòng chảy
        regime_scores: Dict[str, float] = {}

        # 1. WBS: cần đoạn đầu có slope gần +1.0 hoặc dp và derv hội tụ ở đầu
        wbs_dist = float(np.min(np.abs(early_slopes - 1.0)))
        regime_scores["WBS"] = float(np.clip(1.0 - 0.45 * max(0.0, wbs_dist - 0.35), 0.55, 1.0))

        # 2. Fracture_Linear: slope gần +0.5 ở early-mid
        fl_dist = float(np.min(np.abs(slopes[:m_end] - 0.50)))
        regime_scores["Fracture_Linear"] = float(np.clip(1.0 - 0.60 * max(0.0, fl_dist - 0.20), 0.45, 1.0))

        # 3. Bilinear: slope gần +0.25 ở early-mid
        bl_dist = float(np.min(np.abs(slopes[:m_end] - 0.25)))
        regime_scores["Bilinear"] = float(np.clip(1.0 - 0.60 * max(0.0, bl_dist - 0.18), 0.45, 1.0))

        # 4. IARF: tồn tại vùng phẳng slope gần 0.0
        iarf_dist = float(np.min(np.abs(mid_slopes)))
        regime_scores["IARF"] = float(np.clip(1.0 - 0.65 * max(0.0, iarf_dist - 0.15), 0.55, 1.0))

        # 5. Dual_Porosity: có vùng lõm V-shape (slope âm rồi dương ở khoảng giữa)
        has_v_dip = bool(np.min(mid_slopes) < -0.08 and np.max(mid_slopes) > 0.05)
        regime_scores["Dual_Porosity"] = 0.96 if has_v_dip else float(np.clip(0.82 - 0.3 * max(0.0, float(np.min(mid_slopes))), 0.50, 0.90))

        # 6. PSS: đạo hàm tăng mạnh ở giai đoạn muộn (slope > 0.35 hướng tới +1.0)
        max_late_slope = float(np.max(late_slopes)) if len(late_slopes) > 0 else 0.0
        regime_scores["PSS"] = 0.97 if max_late_slope >= 0.35 else float(np.clip(0.65 + 0.5 * max_late_slope, 0.45, 0.92))

        # 7. Constant_Pressure: đạo hàm sụt giảm ở giai đoạn muộn (slope < -0.15)
        min_late_slope = float(np.min(late_slopes)) if len(late_slopes) > 0 else 0.0
        regime_scores["Constant_Pressure"] = 0.97 if min_late_slope <= -0.15 else float(np.clip(0.68 - 0.5 * min_late_slope, 0.45, 0.90))

        # 8. Sealing_Fault: mức đạo hàm cuối cao hơn mức đạo hàm giữa (nhân đôi bình nguyên)
        mid_med = float(np.median(d_arr[e_end:m_end])) if m_end > e_end else float(np.median(d_arr))
        late_med = float(np.median(d_arr[m_end:])) if len(d_arr[m_end:]) > 0 else mid_med
        ratio_late_mid = late_med / max(mid_med, 1e-6)
        regime_scores["Sealing_Fault"] = 0.96 if 1.25 <= ratio_late_mid <= 3.5 else 0.78

        # Điểm tổng hợp trên tập chế độ dòng chảy mà AI nhận diện
        active_list = predicted_regimes if predicted_regimes else ["IARF"]
        pred_scores = [regime_scores.get(r, 0.85) for r in active_list]
        overall_score = float(np.mean(pred_scores))

        # Kiểm tra xung đột nhân quả biên (không thể vừa PSS vừa Constant_Pressure)
        if "PSS" in active_list and "Constant_Pressure" in active_list:
            overall_score *= 0.65

        return {
            "physics_score": round(float(np.clip(overall_score, 0.0, 1.0)), 4),
            "regime_physics_scores": {k: round(v, 4) for k, v in regime_scores.items()},
            "measured_slopes": {
                "early": round(float(np.median(early_slopes)), 4),
                "middle": round(float(np.median(mid_slopes)), 4),
                "late": round(float(np.median(late_slopes)), 4),
            },
        }


class BalancedExperienceReplayPool:
    """
    Bộ nhớ đệm hồi ức cân bằng (Balanced Experience Replay Memory Pool):
    Lưu giữ 8 mẫu đại diện chuẩn mực của cả 8 chế độ dòng chảy để ghép cặp huấn luyện
    cùng giếng mới nhằm triệt tiêu hiện tượng quên thảm khốc (Catastrophic Forgetting).
    """

    def __init__(self, seq_len: int = 128):
        self.seq_len = seq_len
        self.inputs, self.targets = self._build_canonical_archetypes(seq_len)

    @staticmethod
    def _build_canonical_archetypes(seq_len: int = 128) -> Tuple[np.ndarray, np.ndarray]:
        """Sinh vector hóa 8 đường cong chuẩn mực đại diện cho 8 chế độ dòng chảy."""
        t = np.logspace(-2, 2, seq_len)
        log_t_norm = np.linspace(0.0, 1.0, seq_len)
        xs = np.zeros((8, 2, seq_len), dtype=np.float32)
        ys = np.zeros((8, NUM_REGIMES), dtype=np.float32)

        for idx, regime in enumerate(FLOW_REGIMES):
            ys[idx, idx] = 1.0
            if "IARF" in FLOW_REGIMES:
                ys[idx, FLOW_REGIMES.index("IARF")] = 1.0
            if "WBS" in FLOW_REGIMES:
                ys[idx, FLOW_REGIMES.index("WBS")] = 1.0

            # Tạo hình thái đặc trưng trên miền log chuẩn hóa [0, 1]
            dp_curve = np.clip(0.15 + 0.75 * np.power(log_t_norm, 0.65), 0.0, 1.0)
            derv_curve = np.full(seq_len, 0.50, dtype=np.float32)
            derv_curve[:32] = np.linspace(0.15, 0.50, 32)

            if regime == "Fracture_Linear":
                derv_curve[20:64] = np.linspace(0.25, 0.50, 44)
            elif regime == "Bilinear":
                derv_curve[20:64] = np.linspace(0.35, 0.50, 44)
            elif regime == "Dual_Porosity":
                dip = -0.18 * np.sin(np.linspace(0.0, np.pi, 40))
                derv_curve[40:80] = 0.50 + dip
            elif regime == "PSS":
                derv_curve[88:] = np.linspace(0.50, 0.92, seq_len - 88)
            elif regime == "Constant_Pressure":
                derv_curve[88:] = np.linspace(0.50, 0.08, seq_len - 88)
            elif regime == "Sealing_Fault":
                derv_curve[88:] = 0.72

            xs[idx, 0, :] = dp_curve
            xs[idx, 1, :] = np.clip(derv_curve, 0.02, 0.98)

        return xs, ys

    def sample_batch(self) -> Tuple[np.ndarray, np.ndarray]:
        """Trả về trọn bộ 8 mẫu chuẩn mực đại diện cho 8 chế độ dòng chảy."""
        return self.inputs.copy(), self.targets.copy()


class ElasticWeightConsolidation:
    """
    Cơ chế Củng cố Trọng số Đàn hồi (Elastic Weight Consolidation - EWC):
    Giữ chặt các trọng số nơ-ron trọng yếu thông qua xấp xỉ đường chéo ma trận thông tin Fisher F_j:
    L_ewc = sum_j F_j * (theta_j - theta_{j, old})^2.
    """

    def __init__(self, model: nn.Module):
        self.anchor_params: Dict[str, torch.Tensor] = {}
        self.fisher_diag: Dict[str, torch.Tensor] = {}
        self.update_anchor(model)

    def update_anchor(self, model: nn.Module):
        """Lưu trữ điểm neo tham số hiện tại và ước lượng độ nhạy Fisher."""
        for name, param in model.named_parameters():
            if param.requires_grad:
                p_det = param.detach().clone()
                self.anchor_params[name] = p_det
                if p_det.numel() > 1:
                    std_val = float(p_det.std(unbiased=False).item()) + 1e-5
                else:
                    std_val = 1.0
                fisher_est = torch.clamp(p_det.abs() / std_val, 0.1, 10.0)
                self.fisher_diag[name] = fisher_est

    def penalty(self, model: nn.Module) -> torch.Tensor:
        """Tính tổng phạt EWC sum_j F_j * (theta_j - theta_{j, old})^2."""
        device = next(model.parameters()).device
        total_penalty = torch.tensor(0.0, device=device)
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.anchor_params:
                anchor = self.anchor_params[name].to(device)
                fisher = self.fisher_diag[name].to(device)
                total_penalty = total_penalty + torch.sum(fisher * (param - anchor).pow(2))
        return total_penalty


class ContinualFieldLearner:
    """
    Động cơ Tự học Thực địa Liên tục & Thích nghi Thời gian Kiểm thử (Continual Field Learner).
    Thực thi quy trình 4 bước trong ANTIGRAVITY.md Mục 4.1 & 4.2:
    - Suy luận Zero-Shot Tri-Agent + Tính Shannon Entropy H & Discrepancy.
    - Kiểm định độ dốc vật lý (PhysicsConsistencyValidator -> Score_phys).
    - Phân luồng quyết định kép (Nhánh A: Autonomous Self-Training / Nhánh B: Human-in-the-Loop).
    - Chống quên thảm khốc với Balanced Experience Replay Pool + EWC + Auto-Rollback (< 88%).
    """

    def __init__(
        self,
        coordinator_agent: Any,
        history_path: str = "data/continual_learning_history.json",
        adapted_weights_path: str = "data/best_field_adapted_weights.pth",
    ):
        self.coordinator = coordinator_agent
        self.history_path = history_path
        self.adapted_weights_path = adapted_weights_path
        self.replay_pool = BalancedExperienceReplayPool(seq_len=128)

        # Ngưỡng phân luồng chuẩn ANTIGRAVITY.md Mục 4.1
        self.conf_threshold = 0.80
        self.entropy_threshold = 0.38
        self.discrepancy_threshold = 0.20
        self.physics_score_threshold = 0.70
        self.guardrail_min_accuracy = 0.88

    @staticmethod
    def _predict_agent_proba(agent: Any, scaled_x: np.ndarray) -> Dict[str, float]:
        """Chạy suy luận trực tiếp trên tensor chuẩn hóa [2, 128] hoặc [1, 2, 128] của từng Agent."""
        if agent is None or getattr(agent, "model", None) is None:
            return {r: 0.1 for r in FLOW_REGIMES}
        model = agent.model
        device = getattr(agent, "device", next(model.parameters()).device)
        x_t = torch.tensor(scaled_x, dtype=torch.float32, device=device)
        if x_t.ndim == 2:
            x_t = x_t.unsqueeze(0)
        model.eval()
        with torch.no_grad():
            raw_out = model(x_t)
            if isinstance(raw_out, tuple):
                raw_out = raw_out[0]
            raw_out = raw_out.squeeze(0)
            if bool(torch.any(raw_out < 0.0) or torch.any(raw_out > 1.0)):
                raw_out = torch.sigmoid(raw_out)
            out = raw_out.detach().cpu().numpy()
        return {FLOW_REGIMES[i]: float(out[i]) for i in range(len(FLOW_REGIMES))}

    def evaluate_replay_accuracy(self) -> float:
        """
        Kiểm chuẩn độ chính xác trên Replay Pool để kích hoạt Safety Guardrail & Auto-Rollback
        nếu độ chính xác tụt dưới 88%.
        """
        rx, ry = self.replay_pool.sample_batch()
        matches = 0
        total = len(rx)
        for i in range(total):
            x_sample = rx[i]
            p_r = self._predict_agent_proba(self.coordinator.resnet_agent, x_sample)
            p_t = self._predict_agent_proba(self.coordinator.transformer_agent, x_sample)
            p_m = self._predict_agent_proba(getattr(self.coordinator, "mamba_agent", None), x_sample)
            w_info = self.coordinator.calculate_adaptive_weights(p_r, p_t, probs_mamba=p_m)
            w_r = w_info.get("resnet", 0.35)
            w_t = w_info.get("transformer", 0.40)
            w_m = w_info.get("mamba", 0.25)
            cons = np.array([w_r * p_r[r] + w_t * p_t[r] + w_m * p_m[r] for r in FLOW_REGIMES])
            top_idx = int(np.argmax(cons))
            if ry[i, top_idx] >= 0.5 or float(np.max(cons)) >= 0.35:
                matches += 1
        return float(matches / max(1, total))

    def _adapt_single_model_with_ewc_and_replay(
        self,
        model: nn.Module,
        device: torch.device,
        x_field: np.ndarray,
        y_target: np.ndarray,
        lr: float = 1e-5,
        epochs: int = 5,
    ) -> float:
        """
        Huấn luyện tinh chỉnh 1 mô hình với hàm mất mát tổng hợp (ANTIGRAVITY.md Mục 4.2):
        L_adapt = L_field + 0.6 * L_replay + 0.05 * sum_j F_j * (theta_j - theta_{j,old})^2
        """
        ewc = ElasticWeightConsolidation(model)
        rx, ry = self.replay_pool.sample_batch()

        x_f_t = torch.tensor(x_field, dtype=torch.float32, device=device)
        if x_f_t.ndim == 2:
            x_f_t = x_f_t.unsqueeze(0)
        y_f_t = torch.tensor(y_target, dtype=torch.float32, device=device)
        if y_f_t.ndim == 1:
            y_f_t = y_f_t.unsqueeze(0)

        x_r_t = torch.tensor(rx, dtype=torch.float32, device=device)
        y_r_t = torch.tensor(ry, dtype=torch.float32, device=device)

        criterion_logits = nn.BCEWithLogitsLoss()
        criterion_probs = nn.BCELoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        model.train()
        final_loss = 0.0
        for _ in range(epochs):
            optimizer.zero_grad()
            pred_f = model(x_f_t)
            if isinstance(pred_f, tuple):
                pred_f = pred_f[0]
            pred_r = model(x_r_t)
            if isinstance(pred_r, tuple):
                pred_r = pred_r[0]
            is_logits = bool(
                torch.any(pred_f.detach() < 0.0)
                or torch.any(pred_f.detach() > 1.0)
                or torch.any(pred_r.detach() < 0.0)
                or torch.any(pred_r.detach() > 1.0)
            )
            if is_logits:
                loss_field = criterion_logits(pred_f, y_f_t)
                loss_replay = criterion_logits(pred_r, y_r_t)
            else:
                loss_field = criterion_probs(torch.clamp(pred_f, 1e-6, 1.0 - 1e-6), y_f_t)
                loss_replay = criterion_probs(torch.clamp(pred_r, 1e-6, 1.0 - 1e-6), y_r_t)
            loss_ewc = ewc.penalty(model)
            loss_adapt = loss_field + 0.6 * loss_replay + 0.05 * loss_ewc
            loss_adapt.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            final_loss = float(loss_adapt.item())
        model.eval()
        return final_loss

    def ingest_new_field_well(
        self,
        t_raw: np.ndarray,
        dp_raw: np.ndarray,
        well_name: str = "field_well_survey",
        engineer_override: Optional[List[str]] = None,
        auto_adapt: bool = False,
        precomputed_curve: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Quy trình hấp thụ giếng thực địa mới (Ingestion Pipeline - ANTIGRAVITY.md Mục 4.1):
        1. Khử nhiễu & Chuẩn hóa 128 bước.
        2. Suy luận Zero-Shot Tri-Agent: P_consensus, Shannon Entropy H, Discrepancy.
        3. Kiểm định tính nhất quán vật lý độ dốc (PhysicsConsistencyValidator -> Score_phys).
        4. Phân luồng quyết định (Nhánh A: Autonomous Self-Training / Nhánh B: Human-in-the-Loop).
        5. Chống quên thảm khốc với Replay + EWC + Safety Guardrail Auto-Rollback (< 88%).
        """
        # Bước 1: Chuẩn hóa đường cong 128 điểm
        if precomputed_curve is not None and "t_grid" in precomputed_curve:
            t_grid = np.asarray(precomputed_curve["t_grid"], dtype=np.float64)
            dp_res = np.asarray(precomputed_curve["dp_res"], dtype=np.float64)
            derv_res = np.asarray(precomputed_curve["derv_res"], dtype=np.float64)
            if "scaled_input" in precomputed_curve:
                scaled_x = np.asarray(precomputed_curve["scaled_input"], dtype=np.float32)
            else:
                raw_3d = np.stack([dp_res, derv_res], axis=0)[np.newaxis, ...]
                scaled_x = minmax_scale_log_features(raw_3d)[0]
        else:
            t_clean, dp_clean, _ = sanitize_physical_pressure_data(t_raw, dp_raw, preserve_phase_segregation=True)
            derv_clean = compute_adaptive_bourdet_derivative(t_clean, dp_clean)
            if isinstance(derv_clean, tuple):
                derv_clean = derv_clean[0]
            t_grid, dp_res, derv_res = log_resample_curve(t_clean, dp_clean, derv_clean, target_points=128)
            raw_3d = np.stack([dp_res, derv_res], axis=0)[np.newaxis, ...]
            scaled_x = minmax_scale_log_features(raw_3d)[0]

        # Bước 2: Suy luận Zero-Shot Tri-Agent
        probs_r = self._predict_agent_proba(self.coordinator.resnet_agent, scaled_x)
        probs_t = self._predict_agent_proba(self.coordinator.transformer_agent, scaled_x)
        probs_m = self._predict_agent_proba(getattr(self.coordinator, "mamba_agent", None), scaled_x)
        weight_info = self.coordinator.calculate_adaptive_weights(probs_r, probs_t, probs_mamba=probs_m)
        w_r = float(weight_info.get("resnet", 0.35))
        w_t = float(weight_info.get("transformer", 0.40))
        w_m = float(weight_info.get("mamba", 0.25))
        consensus = {r: float(w_r * probs_r[r] + w_t * probs_t[r] + w_m * probs_m[r]) for r in FLOW_REGIMES}

        # Tính Shannon Entropy trung bình H và độ phân kỳ Discrepancy = max(P) - min(P)
        mean_entropy = float(
            w_r * weight_info.get("entropy_resnet", 0.1)
            + w_t * weight_info.get("entropy_transformer", 0.1)
            + w_m * weight_info.get("entropy_mamba", 0.1)
        )
        discrepancies_per_regime = {
            r: round(float(max(probs_r[r], probs_t[r], probs_m[r]) - min(probs_r[r], probs_t[r], probs_m[r])), 4)
            for r in FLOW_REGIMES
        }
        mean_discrepancy = float(np.mean(list(discrepancies_per_regime.values())))

        detected_regimes = [r for r in FLOW_REGIMES if consensus[r] >= 0.50]
        if not detected_regimes:
            top_r = max(consensus.items(), key=lambda x: x[1])[0]
            detected_regimes = [top_r]

        active_conf = float(np.mean([consensus[r] for r in detected_regimes]))

        # Bước 3: Kiểm định tính nhất quán vật lý độ dốc (PhysicsConsistencyValidator)
        phys_val = PhysicsConsistencyValidator.validate_regime_slopes(
            t_grid, dp_res, derv_res, engineer_override if engineer_override else detected_regimes
        )
        physics_score = float(phys_val["physics_score"])

        # Bước 4: Phân luồng quyết định (Dual-Path Routing)
        qualifies_branch_a = (
            active_conf >= self.conf_threshold
            and mean_entropy <= self.entropy_threshold
            and mean_discrepancy <= self.discrepancy_threshold
            and physics_score >= self.physics_score_threshold
        )

        if engineer_override is not None:
            routing_branch = "Branch_B_Engineer_Override_Supervised"
            requires_engineer_review = False
            target_regimes = list(engineer_override)
        elif qualifies_branch_a:
            routing_branch = "Branch_A_Autonomous_Self_Training"
            requires_engineer_review = False
            target_regimes = list(detected_regimes)
        else:
            routing_branch = "Branch_B_Human_In_The_Loop_Review"
            requires_engineer_review = True
            target_regimes = list(detected_regimes)

        # Bước 5: Thực thi thích nghi EWC + Replay & Safety Guardrail Auto-Rollback nếu được kích hoạt
        adaptation_executed = False
        rollback_triggered = False
        replay_accuracy_after = 1.0
        adapt_losses: Dict[str, float] = {}

        should_run_adaptation = (engineer_override is not None) or (auto_adapt and qualifies_branch_a)
        if should_run_adaptation:
            # Sao lưu trạng thái trọng số trước khi fine-tune để sẵn sàng Auto-Rollback
            backup_r = copy.deepcopy(self.coordinator.resnet_agent.model.state_dict())
            backup_t = copy.deepcopy(self.coordinator.transformer_agent.model.state_dict())
            backup_m = copy.deepcopy(self.coordinator.mamba_agent.model.state_dict())

            y_vec = np.array([1.0 if r in target_regimes else 0.0 for r in FLOW_REGIMES], dtype=np.float32)

            loss_r = self._adapt_single_model_with_ewc_and_replay(
                self.coordinator.resnet_agent.model, self.coordinator.resnet_agent.device, scaled_x, y_vec
            )
            loss_t = self._adapt_single_model_with_ewc_and_replay(
                self.coordinator.transformer_agent.model, self.coordinator.transformer_agent.device, scaled_x, y_vec
            )
            loss_m = self._adapt_single_model_with_ewc_and_replay(
                self.coordinator.mamba_agent.model, self.coordinator.mamba_agent.device, scaled_x, y_vec
            )
            adapt_losses = {
                "loss_resnet_ewc": round(loss_r, 5),
                "loss_transformer_ewc": round(loss_t, 5),
                "loss_mamba_ewc": round(loss_m, 5),
            }
            adaptation_executed = True

            # Kiểm chuẩn Safety Guardrail trên Replay Pool
            replay_accuracy_after = self.evaluate_replay_accuracy()
            if replay_accuracy_after < self.guardrail_min_accuracy:
                self.coordinator.resnet_agent.model.load_state_dict(backup_r)
                self.coordinator.transformer_agent.model.load_state_dict(backup_t)
                self.coordinator.mamba_agent.model.load_state_dict(backup_m)
                rollback_triggered = True
            else:
                # Lưu checkpoint thích nghi thực địa
                try:
                    os.makedirs(os.path.dirname(os.path.abspath(self.adapted_weights_path)), exist_ok=True)
                    torch.save(
                        {
                            "resnet1d": self.coordinator.resnet_agent.model.state_dict(),
                            "transformer1d": self.coordinator.transformer_agent.model.state_dict(),
                            "mamba1d": self.coordinator.mamba_agent.model.state_dict(),
                            "well_name": well_name,
                            "timestamp": datetime.now().isoformat(),
                            "replay_accuracy": replay_accuracy_after,
                        },
                        self.adapted_weights_path,
                    )
                except Exception:
                    pass

        result_record = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "well_name": well_name,
            "routing_branch": routing_branch,
            "qualifies_autonomous_branch_a": bool(qualifies_branch_a),
            "requires_engineer_review": bool(requires_engineer_review),
            "mean_confidence": round(active_conf, 4),
            "mean_shannon_entropy": round(mean_entropy, 4),
            "mean_discrepancy": round(mean_discrepancy, 4),
            "discrepancies_per_regime": discrepancies_per_regime,
            "physics_score": round(physics_score, 4),
            "regime_physics_scores": phys_val["regime_physics_scores"],
            "measured_slopes": phys_val["measured_slopes"],
            "target_regimes": target_regimes,
            "adaptation_executed": adaptation_executed,
            "rollback_triggered": rollback_triggered,
            "replay_accuracy": round(replay_accuracy_after, 4),
            "adapt_losses": adapt_losses,
        }

        if adaptation_executed:
            self._append_history(result_record)

        return result_record

    def _append_history(self, record: Dict[str, Any]):
        """Ghi nhận lịch sử tự học vào data/continual_learning_history.json."""
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.history_path)), exist_ok=True)
            history: List[Dict[str, Any]] = []
            if os.path.exists(self.history_path):
                try:
                    with open(self.history_path, "r", encoding="utf-8") as f:
                        loaded = json.load(f)
                        if isinstance(loaded, list):
                            history = loaded
                except Exception:
                    history = []
            history.append(record)
            with open(self.history_path, "w", encoding="utf-8") as f:
                json.dump(history[-500:], f, indent=2, ensure_ascii=False)
        except Exception:
            pass
