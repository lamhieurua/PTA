"""
Mô-đun Thu Gom, Tách & Xử Lý Dầu Khí Bề Mặt (Surface Facility Processing & Pipeline Flow).
Triển khai theo chuẩn API Spec 12J và cơ học dòng đa pha:
1. Thiết kế và định cỡ bình tách (Separator Sizing):
   - Bình tách 2 pha (Dầu - Khí) và 3 pha (Dầu - Khí - Nước) nằm ngang / đứng.
   - Vận tốc lắng trọng lực giọt lỏng Souders-Brown:
     v_t = K_sb * sqrt((rho_l - rho_g) / rho_g)
   - Thời gian lưu giữ chất lỏng (Retention time) và kích thước bồn (Đường kính D, Chiều dài L).
2. Chẩn đoán chế độ dòng chảy đa pha trong đường ống dẫn (Multiphase Flow Regimes):
   - Dòng bọt (Bubble), Dòng nút khí (Slug/Plug), Dòng gợn sóng (Stratified/Wavy), Dòng phun sương (Mist).
3. Định cỡ thiết bị đón nút lỏng (Slug Catcher Sizing):
   - Tính toán thể tích xung nút lỏng thủy động học và bẫy phóng thoi làm sạch đường ống (Pigging Slug Volume).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import numpy as np


@dataclass
class SeparatorSizingResult:
    """Kết quả định cỡ bình tách công nghệ bề mặt."""
    separator_type: str                    # 'Horizontal 2-Phase', 'Horizontal 3-Phase', 'Vertical'
    vessel_diameter_in: float              # Đường kính trong của bình tách (inch)
    vessel_length_ft: float                # Chiều dài đường sinh bình tách (ft)
    length_to_diameter_ratio: float        # Tỷ số L/D (chuẩn thiết kế 3.0 - 5.0)
    liquid_volume_bbl: float               # Dung tích chứa chất lỏng của bình (thùng - bbl)
    retention_time_min: float              # Thời gian lưu giữ chất lỏng thực tế (phút)
    gas_capacity_mmscfd: float             # Công suất xử lý khí tối đa (MMSCFD)
    liquid_capacity_bpd: float             # Công suất xử lý chất lỏng tối đa (BPD)
    souders_brown_vt_fps: float            # Vận tốc giới hạn lắng trọng lực Souders-Brown (ft/s)
    is_design_valid: bool                  # Thiết kế đạt chuẩn kỹ thuật API 12J
    notes: str                             # Đánh giá kỹ thuật


@dataclass
class PipelineFlowRegimeResult:
    """Kết quả phân tích chế độ dòng chảy trong đường ống vận chuyển."""
    regime_name: str                       # Tên chế độ dòng chảy tiếng Việt & quốc tế
    flow_pattern: str                      # 'Segregated', 'Intermittent', 'Distributed', 'Transition'
    froude_number: float                   # Số Froude hỗn hợp N_Fr
    liquid_holdup: float                   # Độ lưu giữ chất lỏng không trượt Lambda_L
    mixture_velocity_fps: float            # Vận tốc hỗn hợp v_m (ft/s)
    pressure_drop_total_psi: float         # Tổng tổn thất áp suất trên đường ống (psi)
    wax_hydrate_risk: str                  # Cảnh báo rủi ro lắng đọng sáp dầu hoặc tạo hydrate
    recommendation: str                    # Biện pháp vận hành và phóng thoi (pigging)


@dataclass
class SlugCatcherResult:
    """Kết quả định cỡ cụm đón nút chất lỏng (Slug Catcher)."""
    hydrodynamic_slug_volume_bbl: float    # Thể tích nút lỏng thủy động lực học tự nhiên (bbl)
    pigging_slug_volume_bbl: float         # Thể tích nút lỏng lớn nhất khi phóng thoi cạo cặn (bbl)
    design_surge_volume_bbl: float         # Dung tích đệm thiết kế khuyến nghị (bbl)
    slug_catcher_type: str                 # 'Finger-Type' (dạng chùm ống) hoặc 'Vessel-Type' (bình áp lực)
    number_of_fingers: int                 # Số nhánh ống đón slug (nếu dùng finger type)
    finger_diameter_in: float              # Đường kính mỗi nhánh ngón (inch)
    finger_length_ft: float                # Chiều dài mỗi nhánh ngón (ft)


class SeparatorSizing:
    """
    Tính toán định cỡ bình tách công nghệ bề mặt theo tiêu chuẩn API Spec 12J.
    """
    @staticmethod
    def calculate_souders_brown_velocity(
        rho_liquid_lb_ft3: float,
        rho_gas_lb_ft3: float,
        k_factor: float = 0.22
    ) -> float:
        """
        Vận tốc giới hạn lắng trọng lực của giọt chất lỏng trong pha khí:
        v_t = K_sb * sqrt((rho_l - rho_g) / rho_g)
        """
        if rho_gas_lb_ft3 <= 0 or rho_liquid_lb_ft3 <= rho_gas_lb_ft3:
            return 1.5
        v_t = k_factor * np.sqrt((rho_liquid_lb_ft3 - rho_gas_lb_ft3) / rho_gas_lb_ft3)
        return float(v_t)

    @classmethod
    def size_horizontal_separator(
        cls,
        gas_rate_mmscfd: float,
        oil_rate_bpd: float,
        water_rate_bpd: float = 0.0,
        operating_p_psia: float = 100.0,
        operating_temp_f: float = 100.0,
        oil_api: float = 35.0,
        gas_sg: float = 0.70,
        retention_time_min: float = 3.0,
        target_ld_ratio: float = 4.0
    ) -> SeparatorSizingResult:
        """
        Định cỡ bình tách 2 pha / 3 pha nằm ngang (Horizontal Separator).
        """
        # Tỷ trọng các pha
        oil_sg = 141.5 / (oil_api + 131.5)
        rho_oil = oil_sg * 62.4
        rho_water = 62.4 * 1.05
        total_liquid_bpd = oil_rate_bpd + water_rate_bpd
        water_cut = water_rate_bpd / max(1.0, total_liquid_bpd)
        rho_liquid = (1.0 - water_cut) * rho_oil + water_cut * rho_water

        t_rankine = operating_temp_f + 460.0
        z_factor = 0.90
        rho_gas = (operating_p_psia * 28.97 * gas_sg) / (10.73 * t_rankine * z_factor)

        # 1. Tính vận tốc Souders-Brown
        v_t = cls.calculate_souders_brown_velocity(rho_liquid, rho_gas, k_factor=0.22)
        v_max = 0.75 * v_t  # Vận tốc thiết kế cho phép

        # Lưu lượng khí thực tế ở điều kiện vận hành (ft3/s)
        q_gas_cfs = (gas_rate_mmscfd * 1e6 * 14.7 * t_rankine * z_factor) / (operating_p_psia * 520.0 * 86400.0)

        # Diện tích dòng khí tối thiểu A_g (ft2) - giả định chiếm 50% diện tích mặt cắt ngang
        a_gas_req = q_gas_cfs / max(0.1, v_max)
        d_min_gas_ft = np.sqrt((4.0 * (a_gas_req / 0.5)) / np.pi)

        # 2. Thể tích chất lỏng cần lưu giữ V_l (bbl)
        v_l_req_bbl = (total_liquid_bpd * retention_time_min) / 1440.0
        v_l_req_ft3 = v_l_req_bbl * 5.615

        # Tìm đường kính thực tế D (làm tròn lên bội số 6 inch)
        d_cand_in = max(24.0, d_min_gas_ft * 12.0)
        d_in = np.ceil(d_cand_in / 6.0) * 6.0
        d_ft = d_in / 12.0

        # Chiều dài L dựa trên dung tích chứa chất lỏng ở mức 50% đầy: V_l = 0.5 * (pi/4 * D^2) * L
        a_cross = (np.pi / 4.0) * (d_ft ** 2)
        l_ft = max(10.0, (v_l_req_ft3 / (0.5 * a_cross)))
        
        # Điều chỉnh để tỷ số L/D tiệm cận mục tiêu (3.0 - 5.0)
        ld_ratio = l_ft / d_ft
        if ld_ratio < 2.5:
            l_ft = 3.0 * d_ft
            ld_ratio = l_ft / d_ft
        elif ld_ratio > 5.5:
            d_in += 6.0
            d_ft = d_in / 12.0
            a_cross = (np.pi / 4.0) * (d_ft ** 2)
            l_ft = max(10.0, (v_l_req_ft3 / (0.5 * a_cross)))
            ld_ratio = l_ft / d_ft

        liquid_vol_actual_bbl = (0.5 * a_cross * l_ft) / 5.615
        actual_retention_time = (liquid_vol_actual_bbl * 1440.0) / max(1.0, total_liquid_bpd)

        # Công suất giới hạn
        max_gas = (0.5 * a_cross * v_max * 86400.0 * operating_p_psia * 520.0) / (1e6 * 14.7 * t_rankine * z_factor)
        max_liquid = (liquid_vol_actual_bbl * 1440.0) / retention_time_min

        is_3phase = water_rate_bpd > 0
        sep_type = "Horizontal 3-Phase Separator" if is_3phase else "Horizontal 2-Phase Separator"

        notes = (
            f"Kích thước bình tách chuẩn: {d_in:.0f}\" x {l_ft:.1f} ft (L/D = {ld_ratio:.2f}). "
            f"Thời gian lưu giữ thực tế {actual_retention_time:.1f} phút (yêu cầu tối thiểu {retention_time_min:.1f} phút)."
        )

        return SeparatorSizingResult(
            separator_type=sep_type,
            vessel_diameter_in=round(d_in, 1),
            vessel_length_ft=round(l_ft, 1),
            length_to_diameter_ratio=round(ld_ratio, 2),
            liquid_volume_bbl=round(liquid_vol_actual_bbl, 2),
            retention_time_min=round(actual_retention_time, 2),
            gas_capacity_mmscfd=round(max_gas, 2),
            liquid_capacity_bpd=round(max_liquid, 1),
            souders_brown_vt_fps=round(v_t, 3),
            is_design_valid=bool(2.5 <= ld_ratio <= 6.0 and actual_retention_time >= retention_time_min),
            notes=notes
        )


class MultiphaseFlowPipeline:
    """
    Phân tích chế độ dòng chảy và thủy lực đường ống vận chuyển dầu khí đa pha.
    Triển khai bản đồ chế độ dòng Beggs & Brill:
    - Segregated (Phân tầng / Lượn sóng)
    - Intermittent (Nút lỏng / Bọt nút)
    - Distributed (Bọt phân tán / Sương mù)
    - Transition (Chuyển tiếp)
    """
    @classmethod
    def diagnose_flow_regime(
        cls,
        oil_rate_bpd: float,
        water_rate_bpd: float,
        gas_rate_mmscfd: float,
        pipe_id_in: float,
        pipe_length_km: float = 5.0,
        pressure_psia: float = 250.0,
        temp_f: float = 90.0,
        inclination_deg: float = 0.0
    ) -> PipelineFlowRegimeResult:
        """
        Xác định chế độ dòng chảy và dự báo sụt áp trên đường ống.
        """
        d_ft = float(pipe_id_in) / 12.0
        area_ft2 = (np.pi / 4.0) * (d_ft ** 2)

        total_liquid_bpd = float(oil_rate_bpd + water_rate_bpd)
        q_liquid_cfs = (total_liquid_bpd * 5.615) / 86400.0
        v_sl = q_liquid_cfs / area_ft2

        # Lưu lượng khí thực tế trong ống
        t_r = temp_f + 460.0
        q_gas_cfs = (gas_rate_mmscfd * 1e6 * 14.7 * t_r * 0.9) / (pressure_psia * 520.0 * 86400.0)
        v_sg = q_gas_cfs / area_ft2
        v_m = v_sl + v_sg

        # Độ lưu giữ chất lỏng không trượt (No-slip holdup)
        lambda_l = v_sl / max(1e-5, v_m)

        # Số Froude hỗn hợp
        g = 32.174
        n_fr = (v_m ** 2) / (g * d_ft)

        # Giới hạn Beggs & Brill
        l1 = 316.0 * (lambda_l ** 0.302)
        l2 = 0.0009252 * (lambda_l ** -2.4684)
        l3 = 0.10 * (lambda_l ** -1.4516)
        l4 = 0.50 * (lambda_l ** -6.738)

        # Phân loại chế độ dòng
        if (lambda_l < 0.01 and n_fr < l1) or (lambda_l >= 0.01 and n_fr < l2):
            pattern = "Segregated"
            regime_name = "Stratified / Wavy Flow (Dòng phân tầng gợn sóng)"
        elif (0.01 <= lambda_l < 0.4 and l3 <= n_fr <= l1) or (lambda_l >= 0.4 and l2 <= n_fr <= l4):
            pattern = "Intermittent"
            regime_name = "Slug / Plug Flow (Dòng nút chất lỏng va đập)"
        elif (lambda_l < 0.4 and n_fr >= l1) or (lambda_l >= 0.4 and n_fr > l4):
            pattern = "Distributed"
            regime_name = "Bubble / Mist Flow (Dòng bọt phân tán hoặc sương mù)"
        else:
            pattern = "Transition"
            regime_name = "Transition Flow (Vùng dòng chảy chuyển tiếp)"

        # Dự báo sụt áp trên toàn bộ chiều dài ống (psi)
        rho_liquid = 55.0  # lb/ft3
        rho_gas = 1.2      # lb/ft3
        rho_m = rho_liquid * lambda_l + rho_gas * (1.0 - lambda_l)
        
        length_ft = pipe_length_km * 3280.84
        f_darcy = 0.02
        dp_fric = (f_darcy * rho_m * (v_m ** 2) * length_ft) / (2.0 * g * d_ft * 144.0)
        dp_elev = (rho_m * length_ft * np.sin(np.radians(inclination_deg))) / 144.0
        dp_total = max(5.0, dp_fric + dp_elev)

        # Cảnh báo ăn mòn, lắng đọng sáp/hydrate
        wax_risk = "Thấp"
        rec = "Vận hành bình thường ở chế độ dòng chảy ổn định."
        if temp_f < 80.0:
            wax_risk = "Cao (Nhiệt độ dưới điểm kết tủa sáp WAT/Cloud point)"
            rec = "Khuyến nghị châm hóa phẩm ức chế sáp liên tục và định kỳ phóng thoi làm sạch (Pigging)."
        if pattern == "Intermittent":
            rec += " Lưu ý kiểm tra dung tích Slug Catcher để tránh tràn ngập bình tách bậc 1."

        return PipelineFlowRegimeResult(
            regime_name=regime_name,
            flow_pattern=pattern,
            froude_number=round(n_fr, 3),
            liquid_holdup=round(lambda_l, 4),
            mixture_velocity_fps=round(v_m, 2),
            pressure_drop_total_psi=round(dp_total, 1),
            wax_hydrate_risk=wax_risk,
            recommendation=rec
        )


class SlugCatcherSizing:
    """
    Định cỡ cụm đón nút lỏng (Slug Catcher) tại trạm tiếp nhận dầu khí bờ hoặc giàn công nghệ trung tâm (CPP).
    """
    @classmethod
    def calculate_slug_catcher(
        cls,
        pipe_id_in: float,
        pipe_length_km: float = 10.0,
        flow_regime: str = "Intermittent",
        gas_rate_mmscfd: float = 30.0,
        liquid_rate_bpd: float = 2000.0
    ) -> SlugCatcherResult:
        """
        Tính dung tích đệm chất lỏng cần thiết của Slug Catcher.
        """
        d_ft = float(pipe_id_in) / 12.0
        length_ft = pipe_length_km * 3280.84
        pipe_vol_bbl = ((np.pi / 4.0) * (d_ft ** 2) * length_ft) / 5.615

        # 1. Thể tích hydrodynamic slug (sinh ra tự nhiên từ tương tác hai pha): ~ 3 - 5% dung tích đường ống
        hydro_factor = 0.04 if flow_regime == "Intermittent" else 0.015
        v_hydro_slug = pipe_vol_bbl * hydro_factor

        # 2. Thể tích pigging slug (thoi đẩy toàn bộ chất lỏng tích tụ trên đường ống về):
        # Tỷ lệ tích tụ tùy thuộc vào holdup
        v_pig_slug = max(v_hydro_slug * 2.5, pipe_vol_bbl * 0.12)

        # 3. Dung tích thiết kế có hệ số dự phòng 1.25
        v_design_surge = v_pig_slug * 1.25

        # Chọn cấu hình Finger-Type (đa ống gom) nếu dung tích lớn (> 300 bbl)
        if v_design_surge > 300.0:
            sc_type = "Finger-Type (Cụm chùm ống phân nhánh đón Slug)"
            n_fingers = 6
            finger_id_in = 36.0
            finger_d_ft = finger_id_in / 12.0
            vol_per_finger_ft3 = (v_design_surge * 5.615) / n_fingers
            finger_length = vol_per_finger_ft3 / ((np.pi / 4.0) * (finger_d_ft ** 2))
            finger_length = max(60.0, np.ceil(finger_length / 10.0) * 10.0)
        else:
            sc_type = "Vessel-Type (Bình tích trữ áp lực đón Slug)"
            n_fingers = 1
            finger_id_in = 72.0
            finger_length = 35.0

        return SlugCatcherResult(
            hydrodynamic_slug_volume_bbl=round(v_hydro_slug, 1),
            pigging_slug_volume_bbl=round(v_pig_slug, 1),
            design_surge_volume_bbl=round(v_design_surge, 1),
            slug_catcher_type=sc_type,
            number_of_fingers=n_fingers,
            finger_diameter_in=round(finger_id_in, 1),
            finger_length_ft=round(finger_length, 1)
        )
