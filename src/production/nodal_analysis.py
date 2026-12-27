"""
Mô-đun Phân Tích Điểm Nút (Nodal Analysis System) cho Hệ Thống Khai Thác Dầu Khí.
Triển khai theo chuẩn Petroleum Engineering:
1. Đường dòng vào vỉa (Inflow Performance Relationship - IPR):
   - Darcy (vỉa chưa bão hòa Pwf >= Pb)
   - Vogel (vỉa bão hòa Pwf < Pb)
   - Composite Vogel (vỉa có Pb < PR)
   - Fetkovich / Backpressure (giếng khí)
2. Đường cong nâng chất lưu trong ống khai thác (Vertical Lift Performance - VLP / Outflow):
   - Tổ hợp 3 thành phần sụt áp: Thủy tĩnh (Elevation), Ma sát (Friction), Động năng (Acceleration).
   - Tương quan dòng đa pha nhiều pha Beggs & Brill / Hagedorn & Brown.
3. Hiệu suất đầu bóp bề mặt (Surface Choke Performance - Gilbert):
   - Chế độ dòng chảy tới hạn (Critical Flow) và dưới tới hạn (Subcritical Flow).
4. Bộ giải nghiệm điểm nút khai thác (Nodal Solver):
   - Xác định chính xác lưu lượng khai thác thực tế (q_operating), áp suất đáy giếng (Pwf_operating),
     độ sụt áp (drawdown) và lưu lượng tiềm năng tối đa (AOF).
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from scipy.optimize import brentq, minimize_scalar


@dataclass
class NodalOperatingPoint:
    """Kết quả tính toán điểm nút khai thác cân bằng hệ thống kèm kiểm định ổn định."""
    q_operating: float                     # Lưu lượng khai thác thực tế (STB/d hoặc Mscf/d)
    pwf_operating: float                   # Áp suất đáy giếng khi khai thác (psia)
    drawdown: float                        # Độ giảm áp P_R - P_wf (psi)
    drawdown_pct: float                    # Tỷ lệ sụt áp (%)
    aof: float                             # Khả năng khai thác tuyệt đối tiềm năng (AOF, STB/d)
    wellhead_pressure: float               # Áp suất miệng giếng P_wh (psia)
    is_critical_choke: bool                # Trạng thái đầu bóp có đạt dòng tới hạn hay không
    choke_dp: float                        # Độ sụt áp qua đầu bóp (psi)
    flow_regime: str                       # Chế độ dòng chảy trong ống nâng
    message: str                           # Thông báo đánh giá trạng thái khai thác
    equilibrium_status: str = "NO_INTERSECTION"  # NO_INTERSECTION | UNSTABLE_ONLY | MULTIPLE_INTERSECTIONS | STABLE_OPERATING_POINT
    d_pwf_ipr_dq: float = 0.0              # Đạo hàm IPR tại điểm nút (psi / (STB/d))
    d_pwf_vlp_dq: float = 0.0              # Đạo hàm VLP tại điểm nút (psi / (STB/d))
    stability_margin: float = 0.0          # d(pwf_VLP)/dq - d(pwf_IPR)/dq (> 0 là ổn định)
    intersections: List[Dict[str, Any]] = field(default_factory=list)


class BaseIPR:
    """Lớp cơ sở cho mô hình dòng vào IPR."""
    def compute_flow_rate(self, pwf: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        raise NotImplementedError

    def compute_pwf(self, q: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        raise NotImplementedError

    def get_aof(self) -> float:
        raise NotImplementedError


class DarcyIPR(BaseIPR):
    """
    Mô hình IPR tuyến tính Darcy cho vỉa dầu chưa bão hòa (Pwf >= Pb).
    Phương trình: q = J * (P_R - P_wf)
    """
    def __init__(self, p_res: float, pi_index: float):
        if p_res <= 0:
            raise ValueError("Áp suất vỉa P_res phải > 0")
        if pi_index <= 0:
            raise ValueError("Chỉ số năng suất J (Productivity Index) phải > 0")
        self.p_res = float(p_res)
        self.pi_index = float(pi_index)

    def compute_flow_rate(self, pwf: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        pwf_arr = np.asarray(pwf)
        q = self.pi_index * (self.p_res - pwf_arr)
        return np.maximum(0.0, q)

    def compute_pwf(self, q: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        q_arr = np.asarray(q)
        pwf = self.p_res - (q_arr / self.pi_index)
        return np.maximum(0.0, pwf)

    def get_aof(self) -> float:
        return self.pi_index * self.p_res


class VogelIPR(BaseIPR):
    """
    Mô hình Vogel (1968) cho vỉa dầu bão hòa khí hòa tan (P_wf <= P_b = P_R).
    Phương trình: q / q_max = 1 - 0.2*(P_wf/P_R) - 0.8*(P_wf/P_R)^2
    """
    def __init__(self, p_res: float, q_max: Optional[float] = None, pi_index: Optional[float] = None):
        if p_res <= 0:
            raise ValueError("Áp suất vỉa P_res phải > 0")
        self.p_res = float(p_res)
        if q_max is not None and q_max > 0:
            self.q_max = float(q_max)
        elif pi_index is not None and pi_index > 0:
            # Theo lý thuyết Vogel: J = 1.8 * q_max / P_res khi P_wf -> P_res
            self.q_max = float(pi_index * p_res / 1.8)
        else:
            raise ValueError("Cần cung cấp q_max hoặc chỉ số năng suất pi_index > 0")

    def compute_flow_rate(self, pwf: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        pwf_arr = np.asarray(pwf)
        ratio = np.clip(pwf_arr / self.p_res, 0.0, 1.0)
        q = self.q_max * (1.0 - 0.2 * ratio - 0.8 * (ratio ** 2))
        return np.maximum(0.0, q)

    def compute_pwf(self, q: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        q_arr = np.asarray(q)
        q_ratio = np.clip(q_arr / self.q_max, 0.0, 1.0)
        # 0.8 * x^2 + 0.2 * x - (1 - q_ratio) = 0
        # Nghiệm dương: x = (-1 + sqrt(81 - 80 * q_ratio)) / 8
        disc = np.maximum(0.0, 81.0 - 80.0 * q_ratio)
        ratio = (-1.0 + np.sqrt(disc)) / 8.0
        return np.maximum(0.0, self.p_res * ratio)

    def get_aof(self) -> float:
        return self.q_max


class CompositeVogelIPR(BaseIPR):
    """
    Mô hình Vogel kết hợp (Composite Vogel) khi áp suất bọt khí P_b < P_R:
    - Khi P_wf >= P_b: áp dụng Darcy (dòng một pha lỏng)
    - Khi P_wf < P_b: áp dụng bổ chính Vogel (dòng hai pha bọt khí xuất hiện)
    """
    def __init__(self, p_res: float, p_bubble: float, pi_index: float):
        if p_res <= 0 or p_bubble <= 0 or pi_index <= 0:
            raise ValueError("Các thông số P_res, P_bubble, pi_index phải > 0")
        self.p_res = float(p_res)
        self.p_bubble = min(float(p_bubble), self.p_res)
        self.pi_index = float(pi_index)
        
        # Lưu lượng tại điểm bọt khí
        self.q_b = self.pi_index * (self.p_res - self.p_bubble)
        # Biên độ Vogel dưới áp suất bọt
        self.q_vogel_max = (self.pi_index * self.p_bubble) / 1.8
        self.aof = self.q_b + self.q_vogel_max

    def compute_flow_rate(self, pwf: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        pwf_arr = np.asarray(pwf, dtype=np.float64)
        is_scalar = (pwf_arr.ndim == 0)
        pwf_1d = np.atleast_1d(pwf_arr)
        
        q_out = np.zeros_like(pwf_1d)
        mask_darcy = (pwf_1d >= self.p_bubble)
        mask_vogel = (pwf_1d < self.p_bubble)
        
        # Nhánh Darcy
        q_out[mask_darcy] = self.pi_index * (self.p_res - pwf_1d[mask_darcy])
        # Nhánh Vogel
        ratio = np.clip(pwf_1d[mask_vogel] / self.p_bubble, 0.0, 1.0)
        q_out[mask_vogel] = self.q_b + self.q_vogel_max * (1.0 - 0.2 * ratio - 0.8 * (ratio ** 2))
        
        q_out = np.maximum(0.0, q_out)
        return float(q_out[0]) if is_scalar else q_out

    def compute_pwf(self, q: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        q_arr = np.asarray(q, dtype=np.float64)
        is_scalar = (q_arr.ndim == 0)
        q_1d = np.atleast_1d(q_arr)
        
        pwf_out = np.zeros_like(q_1d)
        mask_darcy = (q_1d <= self.q_b)
        mask_vogel = (q_1d > self.q_b)
        
        # Nhánh Darcy
        pwf_out[mask_darcy] = self.p_res - (q_1d[mask_darcy] / self.pi_index)
        
        # Nhánh Vogel
        dq = np.clip(q_1d[mask_vogel] - self.q_b, 0.0, self.q_vogel_max)
        q_ratio = dq / self.q_vogel_max
        disc = np.maximum(0.0, 81.0 - 80.0 * q_ratio)
        ratio = (-1.0 + np.sqrt(disc)) / 8.0
        pwf_out[mask_vogel] = self.p_bubble * ratio
        
        pwf_out = np.maximum(0.0, pwf_out)
        return float(pwf_out[0]) if is_scalar else pwf_out

    def get_aof(self) -> float:
        return self.aof


class FetkovichGasIPR(BaseIPR):
    """
    Phương trình Backpressure / Fetkovich cho giếng khai thác khí tự nhiên:
    q = C * (P_R^2 - P_wf^2)^n
    """
    def __init__(self, p_res: float, c_coeff: float, n_exp: float = 0.85):
        if p_res <= 0 or c_coeff <= 0:
            raise ValueError("P_res và hệ số C phải > 0")
        if not (0.5 <= n_exp <= 1.0):
            raise ValueError("Số mũ n của phương trình Fetkovich phải nằm trong [0.5, 1.0]")
        self.p_res = float(p_res)
        self.c_coeff = float(c_coeff)
        self.n_exp = float(n_exp)

    def compute_flow_rate(self, pwf: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        pwf_arr = np.asarray(pwf)
        dp2 = np.maximum(0.0, (self.p_res ** 2) - (pwf_arr ** 2))
        return self.c_coeff * (dp2 ** self.n_exp)

    def compute_pwf(self, q: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        q_arr = np.asarray(q)
        term = (q_arr / self.c_coeff) ** (1.0 / self.n_exp)
        pwf2 = np.maximum(0.0, (self.p_res ** 2) - term)
        return np.sqrt(pwf2)

    def get_aof(self) -> float:
        return self.c_coeff * ((self.p_res ** 2) ** self.n_exp)


class VerticalLiftPerformance:
    """
    Mô hình đường cong nâng chất lưu trong giếng (Vertical Lift Performance - VLP).
    Tính toán phân bố áp suất dọc theo cần khai thác (Tubing Outflow Curve):
    Delta_P_total = Delta_P_elevation + Delta_P_friction + Delta_P_acceleration
    Áp dụng tương quan Beggs & Brill cải tiến cho dòng đa pha dầu - khí - nước.
    """
    def __init__(
        self,
        depth_ft: float,
        tubing_id_in: float,
        wellhead_p_psia: float = 200.0,
        oil_api: float = 35.0,
        water_cut: float = 0.1,
        gor_scf_stb: float = 400.0,
        gas_sg: float = 0.70,
        water_sg: float = 1.05,
        tubing_roughness: float = 0.0006
    ):
        self.depth = float(depth_ft)
        self.tubing_id = float(tubing_id_in)
        self.p_wh = float(wellhead_p_psia)
        self.oil_api = float(oil_api)
        self.water_cut = float(water_cut)
        self.gor = float(gor_scf_stb)
        self.gas_sg = float(gas_sg)
        self.water_sg = float(water_sg)
        self.roughness = float(tubing_roughness)

        # Tỷ trọng dầu thô (lb/ft3)
        self.oil_sg = 141.5 / (self.oil_api + 131.5)
        self.oil_density_lb_ft3 = self.oil_sg * 62.4
        self.water_density_lb_ft3 = self.water_sg * 62.4
        self.gas_density_scf = self.gas_sg * 0.0764

    def compute_pwf(self, q_liquid_stbd: Union[float, np.ndarray], gas_lift_rate_mscfd: float = 0.0) -> Union[float, np.ndarray]:
        """
        Tính áp suất đáy giếng P_wf cần thiết để đẩy lưu lượng q_liquid lên miệng giếng.
        Hỗ trợ tính toán hiệu quả khi có bơm ép khí Gas Lift (gas_lift_rate_mscfd).
        """
        q_arr = np.asarray(q_liquid_stbd, dtype=np.float64)
        is_scalar = (q_arr.ndim == 0)
        q_1d = np.atleast_1d(q_arr)

        pwf_results = []
        d_ft = self.tubing_id / 12.0
        area_ft2 = (np.pi / 4.0) * (d_ft ** 2)

        for q in q_1d:
            if q <= 0.0:
                # Khi đóng giếng: áp suất đáy bằng áp miệng giếng + cột thủy tĩnh tĩnh
                rho_liquid_static = (1.0 - self.water_cut) * self.oil_density_lb_ft3 + self.water_cut * self.water_density_lb_ft3
                p_static = self.p_wh + (rho_liquid_static * self.depth / 144.0)
                pwf_results.append(p_static)
                continue

            # Lưu lượng thể tích chất lỏng (ft3/s)
            q_liquid_cfs = (q * 5.615) / 86400.0
            v_sl = q_liquid_cfs / area_ft2

            # Khí hòa tan + khí tự do + gas lift
            total_gas_scfd = (q * self.gor) + (gas_lift_rate_mscfd * 1000.0)
            
            # Ước lượng áp suất trung bình cột giếng để tính tỷ trọng khí trung bình
            p_avg_est = self.p_wh + 0.25 * self.depth
            z_factor = 0.88
            t_avg_r = 520.0 + 0.015 * self.depth  # 60F bề mặt + gradient địa nhiệt
            bg_ft3_scf = 0.02827 * z_factor * t_avg_r / max(14.7, p_avg_est)

            q_gas_cfs = (total_gas_scfd * bg_ft3_scf) / 86400.0
            v_sg = q_gas_cfs / area_ft2
            v_m = v_sl + v_sg

            # Tỷ lệ chất lỏng không trượt (No-slip Liquid Holdup)
            lambda_l = v_sl / max(1e-5, v_m)

            # Tỷ trọng trung bình không trượt (No-slip mixture density)
            rho_l = (1.0 - self.water_cut) * self.oil_density_lb_ft3 + self.water_cut * self.water_density_lb_ft3
            rho_g = (p_avg_est * 28.97 * self.gas_sg) / (10.73 * t_avg_r)
            rho_m_noslip = rho_l * lambda_l + rho_g * (1.0 - lambda_l)

            # Số Froude hỗn hợp
            g_ft_s2 = 32.174
            n_fr = (v_m ** 2) / (g_ft_s2 * d_ft)

            # Hiệu chỉnh độ lưu giữ chất lỏng Beggs & Brill cho giếng đứng (vertical well)
            # Hệ số lưu giữ thực tế H_L
            c_factor = (1.0 - lambda_l) * np.log(max(1e-4, 0.011 * (n_fr ** -0.61) * (lambda_l ** -0.98)))
            psi = 1.0 + c_factor * (np.sin(1.8 * (np.pi / 2.0)) - 0.333 * (np.sin(1.8 * (np.pi / 2.0)) ** 3))
            psi = np.clip(psi, 0.5, 2.5)
            h_l = np.clip(lambda_l * psi, 0.05, 0.99)

            # Tỷ trọng thực tế hỗn hợp hai pha
            rho_m_actual = rho_l * h_l + rho_g * (1.0 - h_l)

            # 1. Gradient sụt áp thủy tĩnh (psi)
            dp_elev = (rho_m_actual * self.depth) / 144.0

            # 2. Hệ số ma sát Colebrook / Chen
            mu_liquid_cp = 1.5
            mu_gas_cp = 0.015
            mu_m_cp = mu_liquid_cp * lambda_l + mu_gas_cp * (1.0 - lambda_l)
            mu_m_lb_ft_s = mu_m_cp * 0.000672

            reynolds = (rho_m_noslip * v_m * d_ft) / max(1e-6, mu_m_lb_ft_s)
            
            # Công thức explicit Chen tính hệ số ma sát f
            rel_roughness = self.roughness / d_ft
            if reynolds < 2000.0:
                f_fanning = 16.0 / max(1.0, reynolds)
            else:
                a_term = (rel_roughness / 3.7065) - (5.0452 / reynolds) * np.log10((rel_roughness ** 1.1098) / 2.8257 + (5.8506 / (reynolds ** 0.8981)))
                f_fanning = (1.0 / (-4.0 * np.log10(a_term))) ** 2
            f_darcy = 4.0 * f_fanning

            # Gradient ma sát (psi)
            dp_fric = (f_darcy * rho_m_actual * (v_m ** 2) * self.depth) / (2.0 * g_ft_s2 * d_ft * 144.0)

            # 3. Gia tốc động năng (thường rất nhỏ, ước lượng)
            dp_acc = (rho_m_actual * v_m * (v_m * 0.1)) / (g_ft_s2 * 144.0)

            pwf_est = self.p_wh + dp_elev + dp_fric + dp_acc
            pwf_results.append(pwf_est)

        return float(pwf_results[0]) if is_scalar else np.array(pwf_results)


class GilbertChoke:
    """
    Mô hình đầu bóp bề mặt theo phương trình kinh nghiệm Gilbert (1954):
    P_wh = (10.0 * q * R^0.546) / (S^1.89)
    - P_wh: Áp suất miệng giếng trước đầu bóp (psia)
    - q: Lưu lượng chất lỏng (STB/d)
    - R: Tỷ số khí - chất lỏng GLR (Mscf/bbl)
    - S: Kích thước đầu bóp (1/64 inch)
    """
    def __init__(self, choke_size_64th: float, glr_scf_stb: float = 400.0):
        if choke_size_64th <= 0:
            raise ValueError("Kích thước đầu bóp S phải > 0 (tính bằng 1/64 inch)")
        self.choke_size = float(choke_size_64th)
        self.glr_mscf_bbl = float(glr_scf_stb) / 1000.0

    def compute_upstream_pressure(self, q_liquid_stbd: float) -> float:
        """Tính áp suất thượng lưu đầu bóp (P_wh) ứng với lưu lượng q."""
        if q_liquid_stbd <= 0:
            return 0.0
        r_term = max(1e-4, self.glr_mscf_bbl) ** 0.546
        s_term = self.choke_size ** 1.89
        p_wh = (10.0 * q_liquid_stbd * r_term) / s_term
        return float(p_wh)

    def compute_flow_rate(self, p_upstream_psia: float) -> float:
        """Tính lưu lượng chất lỏng qua đầu bóp theo áp suất P_wh."""
        if p_upstream_psia <= 0:
            return 0.0
        r_term = max(1e-4, self.glr_mscf_bbl) ** 0.546
        s_term = self.choke_size ** 1.89
        q = (p_upstream_psia * s_term) / (10.0 * r_term)
        return float(q)

    def is_critical_flow(self, p_upstream: float, p_downstream: float) -> bool:
        """
        Kiểm tra trạng thái dòng tới hạn (Critical Flow).
        Khi P_downstream / P_upstream <= 0.55, vận tốc khí tại họng đầu bóp đạt vận tốc âm thanh.
        Biến động áp suất hạ lưu không làm thay đổi lưu lượng khai thác.
        """
        if p_upstream <= 0:
            return False
        ratio = p_downstream / p_upstream
        return ratio <= 0.55


class NodalAnalysisSolver:
    """
    Bộ giải điểm nút khai thác (Nodal Analysis Equilibrium Solver).
    Tìm nghiệm cân bằng giữa khả năng cung cấp của vỉa (IPR) và lực cản của hệ thống ống nâng (VLP).
    Điểm nút được chọn tại: Đáy giếng (Bottomhole Node - P_wf).
    """
    def __init__(
        self,
        ipr_model: BaseIPR,
        vlp_model: VerticalLiftPerformance,
        choke_model: Optional[GilbertChoke] = None,
        p_separator_psia: float = 80.0
    ):
        self.ipr = ipr_model
        self.vlp = vlp_model
        self.choke = choke_model
        self.p_sep = float(p_separator_psia)

    def solve(self, gas_lift_rate_mscfd: float = 0.0) -> NodalOperatingPoint:
        """
        Tìm LIÊN TỤC toàn bộ giao điểm giữa IPR và VLP trên (0, AOF) bằng quét lưới lai log-linear + `brentq`,
        và kiểm định điều kiện ổn định tại từng giao điểm:
            Ổn định  <=>  d(pwf_VLP)/dq > d(pwf_IPR)/dq   (stability_margin > 0)
        Trả về đúng 1 trong 4 trạng thái:
        - `NO_INTERSECTION`
        - `UNSTABLE_ONLY`
        - `MULTIPLE_INTERSECTIONS` (chọn điểm ổn định lưu lượng cao nhất)
        - `STABLE_OPERATING_POINT` (giao điểm duy nhất ổn định)
        """
        aof = float(self.ipr.get_aof())
        p_res = float(getattr(self.ipr, 'p_res', 3000.0))

        def delta_p_node(q_val: float) -> float:
            p_ipr = float(self.ipr.compute_pwf(q_val))
            p_vlp = float(self.vlp.compute_pwf(q_val, gas_lift_rate_mscfd=gas_lift_rate_mscfd))
            return p_ipr - p_vlp

        q_lo = max(1e-3, aof * 1e-4)
        q_hi = max(q_lo * 10.0, aof * 0.9999)
        grid_log = np.geomspace(q_lo, q_hi, 200)
        grid_lin = np.linspace(q_lo, q_hi, 250)
        q_grid = np.unique(np.concatenate([grid_log, grid_lin]))
        f_vals = np.asarray([delta_p_node(float(qv)) for qv in q_grid], dtype=np.float64)

        raw_roots: List[float] = []
        for i in range(len(q_grid) - 1):
            f1, f2 = float(f_vals[i]), float(f_vals[i + 1])
            q1, q2 = float(q_grid[i]), float(q_grid[i + 1])
            if abs(f1) < 1e-7:
                raw_roots.append(q1)
            elif f1 * f2 < 0.0:
                try:
                    rq = float(brentq(delta_p_node, q1, q2, xtol=1e-6, maxiter=120))
                    raw_roots.append(rq)
                except Exception:
                    pass
        if abs(float(f_vals[-1])) < 1e-7:
            raw_roots.append(float(q_grid[-1]))

        # Khử trùng lặp nghiệm sát nhau
        dedup_roots: List[float] = []
        tol_dup = max(1e-2, 1e-4 * aof)
        for rq in sorted(raw_roots):
            if not dedup_roots or abs(rq - dedup_roots[-1]) > tol_dup:
                dedup_roots.append(rq)

        # Kiểm định độ dốc & tính ổn định tại từng giao điểm
        intersections: List[Dict[str, Any]] = []
        for rq in dedup_roots:
            dq = max(1e-3, min(rq * 0.005, (q_hi - q_lo) * 0.005))
            ql = max(1e-4, rq - dq)
            qr = min(aof * 0.99999, rq + dq)
            span_q = max(qr - ql, 1e-6)
            s_ipr = (float(self.ipr.compute_pwf(qr)) - float(self.ipr.compute_pwf(ql))) / span_q
            s_vlp = (
                float(self.vlp.compute_pwf(qr, gas_lift_rate_mscfd=gas_lift_rate_mscfd))
                - float(self.vlp.compute_pwf(ql, gas_lift_rate_mscfd=gas_lift_rate_mscfd))
            ) / span_q
            margin = float(s_vlp - s_ipr)
            is_stable = bool(margin > 0.0)
            pwf_r = float(self.ipr.compute_pwf(rq))
            intersections.append({
                "q": round(rq, 4),
                "pwf": round(pwf_r, 4),
                "d_pwf_ipr_dq": round(s_ipr, 6),
                "d_pwf_vlp_dq": round(s_vlp, 6),
                "stability_margin": round(margin, 6),
                "is_stable": is_stable,
            })

        stable_roots = [it for it in intersections if it["is_stable"]]
        q_sol = 0.0
        pwf_sol = p_res
        s_ipr_sel = 0.0
        s_vlp_sel = 0.0
        margin_sel = 0.0

        if len(intersections) == 0:
            eq_status = "NO_INTERSECTION"
            message = "NO_INTERSECTION: Đường IPR và VLP không có giao điểm cân bằng trên (0, AOF). Cần điều chỉnh ống nâng hoặc nâng áp nhân tạo (Gas Lift / ESP)."
        elif len(stable_roots) == 0:
            eq_status = "UNSTABLE_ONLY"
            first_u = intersections[0]
            s_ipr_sel = float(first_u["d_pwf_ipr_dq"])
            s_vlp_sel = float(first_u["d_pwf_vlp_dq"])
            margin_sel = float(first_u["stability_margin"])
            message = (
                f"UNSTABLE_ONLY: Chỉ tồn tại {len(intersections)} giao điểm không ổn định "
                f"(dVLP/dq ≤ dIPR/dq tại q ≈ {first_u['q']:.1f} STB/d). Giếng có nguy cơ tắt dòng / sập áp."
            )
        elif len(intersections) >= 2:
            eq_status = "MULTIPLE_INTERSECTIONS"
            chosen = stable_roots[-1]  # Điểm vận hành ổn định ở lưu lượng cao nhất
            q_sol = float(chosen["q"])
            pwf_sol = float(chosen["pwf"])
            s_ipr_sel = float(chosen["d_pwf_ipr_dq"])
            s_vlp_sel = float(chosen["d_pwf_vlp_dq"])
            margin_sel = float(chosen["stability_margin"])
            message = (
                f"MULTIPLE_INTERSECTIONS: Phát hiện {len(intersections)} giao điểm "
                f"({len(stable_roots)} ổn định); chọn điểm vận hành ổn định lưu lượng cao nhất q = {q_sol:.1f} STB/d."
            )
        else:
            eq_status = "STABLE_OPERATING_POINT"
            chosen = stable_roots[0]
            q_sol = float(chosen["q"])
            pwf_sol = float(chosen["pwf"])
            s_ipr_sel = float(chosen["d_pwf_ipr_dq"])
            s_vlp_sel = float(chosen["d_pwf_vlp_dq"])
            margin_sel = float(chosen["stability_margin"])
            message = f"STABLE_OPERATING_POINT: Đạt điểm nút cân bằng ổn định duy nhất (dVLP/dq > dIPR/dq, biên ổn định = {margin_sel:.4f})."

        drawdown = max(0.0, p_res - pwf_sol)
        drawdown_pct = (drawdown / p_res) * 100.0 if p_res > 0 else 0.0

        is_crit = False
        choke_dp = 0.0
        p_wh_actual = self.vlp.p_wh

        if self.choke is not None and q_sol > 0:
            p_wh_choke = self.choke.compute_upstream_pressure(q_sol)
            is_crit = self.choke.is_critical_flow(p_wh_choke, self.p_sep)
            choke_dp = max(0.0, p_wh_choke - self.p_sep)
            p_wh_actual = p_wh_choke

        flow_regime = "Đang khai thác ổn định" if q_sol > 0 else ("Không ổn định / Nguy cơ tắt dòng" if eq_status == "UNSTABLE_ONLY" else "No Flow (Không tự phun)")

        return NodalOperatingPoint(
            q_operating=round(float(q_sol), 2),
            pwf_operating=round(float(pwf_sol), 2),
            drawdown=round(float(drawdown), 2),
            drawdown_pct=round(float(drawdown_pct), 2),
            aof=round(float(aof), 2),
            wellhead_pressure=round(float(p_wh_actual), 2),
            is_critical_choke=is_crit,
            choke_dp=round(float(choke_dp), 2),
            flow_regime=flow_regime,
            message=message,
            equilibrium_status=eq_status,
            d_pwf_ipr_dq=round(s_ipr_sel, 6),
            d_pwf_vlp_dq=round(s_vlp_sel, 6),
            stability_margin=round(margin_sel, 6),
            intersections=intersections,
        )

    def generate_curves(
        self,
        num_points: int = 100,
        gas_lift_rate_mscfd: float = 0.0
    ) -> Dict[str, np.ndarray]:
        """
        Tạo dữ liệu tọa độ mượt mà cho 2 đường cong IPR và VLP để biểu diễn trên giao diện đồ họa.
        """
        aof = self.ipr.get_aof()
        q_max_eval = max(100.0, aof * 1.05)
        q_vals = np.linspace(0.0, q_max_eval, num_points)

        pwf_ipr = np.array([self.ipr.compute_pwf(q) for q in q_vals])
        pwf_vlp = self.vlp.compute_pwf(q_vals, gas_lift_rate_mscfd=gas_lift_rate_mscfd)

        return {
            'q': q_vals,
            'pwf_ipr': pwf_ipr,
            'pwf_vlp': pwf_vlp
        }
