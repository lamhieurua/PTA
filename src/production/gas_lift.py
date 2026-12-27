"""
Mô-đun Kỹ Thuật Khai Thác Bằng Ép Khí (Gas Lift Engineering & Optimization).
Triển khai toàn diện theo chuẩn kỹ thuật mỏ:
1. Cơ chế cơ học van Gas Lift (IPO & PPO Valves):
   - Phương trình cân bằng lực áp suất Bellow - Port:
     P_o = P_dvc * (1 - Ap/Ab) + P_t * (Ap/Ab)
   - Áp suất đóng van P_c = P_dvc
   - Áp suất thử trên giá kẹp (Test Rack Opening Pressure - P_tro)
   - Bổ chính nhiệt độ vỉa cho khí N2 trong buồng xếp (Temperature Correction Factor C_T).
2. Đường cong hiệu suất Gas Lift (Gas Lift Performance Curve - GLPC):
   - Mô phỏng quan hệ giữa lưu lượng khí ép q_inj và lưu lượng dầu khai thác q_o.
   - Xác định điểm cực đại khai thác (Maximum Oil Rate).
   - Tối ưu hóa kinh tế (Optimum Economic Injection Rate) theo đạo hàm giá dầu và chi phí khí:
     dq_o / dq_inj = Cost_gas / Price_oil.
3. Quy trình và tính toán khoảng cách van khởi động (Unloading Valve Spacing Design):
   - Tính toán chuỗi van từ bề mặt đến van vận hành đáy giếng (Operating Orifice/Valve).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from scipy.optimize import minimize_scalar


@dataclass
class GasLiftValveSpec:
    """Thông số kỹ thuật của một van Gas Lift."""
    valve_index: int                       # Thứ tự van (1, 2, 3...)
    valve_type: str                        # Loại van: 'IPO' hoặc 'PPO'
    depth_ft: float                        # Chiều sâu đặt van (ft)
    port_size_in: float                    # Đường kính họng van (inch, vd: 1/4" = 0.25")
    port_bellow_ratio: float               # Tỷ số diện tích Ap/Ab
    casing_pressure_psia: float            # Áp suất ống chống tại độ sâu đặt van (psia)
    tubing_pressure_psia: float            # Áp suất ống khai thác tại độ sâu đặt van (psia)
    dome_pressure_hot_psia: float          # Áp suất buồng chứa N2 ở nhiệt độ giếng (P_dvc)
    test_rack_pressure_psia: float         # Áp suất mở thử trên giá kẹp ở 60°F (P_tro)
    is_operating: bool                     # Là van vận hành dưới cùng hay van khởi động (unloading)


@dataclass
class GLPCOptimizationResult:
    """Kết quả phân tích và tối ưu hóa đường cong Gas Lift GLPC."""
    q_oil_natural: float                   # Lưu lượng dầu khi tự phun không ép khí (STB/d)
    q_oil_max: float                       # Lưu lượng dầu tối đa có thể đạt được (STB/d)
    q_inj_max: float                       # Lưu lượng khí ép ứng với điểm khai thác tối đa (Mscf/d)
    q_inj_economic: float                  # Lưu lượng khí ép tối ưu kinh tế (Mscf/d)
    q_oil_economic: float                  # Lưu lượng dầu tại điểm tối ưu kinh tế (STB/d)
    incremental_oil: float                 # Lượng dầu tăng thêm nhờ gas lift (STB/d)
    net_revenue_gain_per_day: float        # Doanh thu ròng gia tăng mỗi ngày ($/ngày)
    gas_oil_price_ratio: float             # Tỷ số giá khí / giá dầu (Cost_gas / Price_oil)
    message: str                           # Khuyến nghị vận hành kỹ thuật


class GasLiftValves:
    """
    Tính toán cơ chế cơ học van Gas Lift mở theo áp suất ống chống (IPO - Injection Pressure Operated)
    và van mở theo áp suất ống khai thác (PPO - Production Pressure Operated).
    """
    # Bảng chuẩn tỷ số Ap/Ab cho cỡ thân van 1.0 inch và 1.5 inch
    STANDARD_RATIOS = {
        '1/8': 0.015,
        '3/16': 0.035,
        '1/4': 0.063,
        '5/16': 0.098,
        '3/8': 0.141,
        '7/16': 0.192,
        '1/2': 0.250
    }

    @staticmethod
    def get_temperature_factor_ct(temp_f: float) -> float:
        """
        Tính hệ số giãn nở nhiệt độ của khí Nitơ (N2) trong bầu ống xếp từ 60°F lên nhiệt độ giếng.
        Xấp xỉ phương trình trạng thái N2 chuẩn API-11V1.
        """
        t = max(60.0, float(temp_f))
        # C_T xấp xỉ tuyến tính theo nhiệt độ Fahrenheit: ~ 1.0 tại 60°F, tăng ~ 0.00195 trên mỗi °F
        ct = 1.0 + 0.00195 * (t - 60.0)
        return float(ct)

    @classmethod
    def calculate_ipo_opening_pressure(
        cls,
        p_dvc: float,
        p_tubing: float,
        ap_ab_ratio: float = 0.063
    ) -> float:
        """
        Phương trình mở van IPO ở nhiệt độ vận hành đáy giếng:
        P_o = P_dvc * (1 - Ap/Ab) + P_t * (Ap/Ab)
        - P_o: Áp suất mở ống chống (psia)
        - P_dvc: Áp suất buồng chứa N2 ở nhiệt độ giếng (psia)
        - P_tubing: Áp suất trong cần nâng (psia)
        - Ap_ab_ratio: Tỷ số diện tích Ap/Ab
        """
        r = float(ap_ab_ratio)
        p_o = float(p_dvc) * (1.0 - r) + float(p_tubing) * r
        return float(p_o)

    @classmethod
    def calculate_test_rack_pressure(
        cls,
        p_dvc: float,
        temp_valve_f: float,
        ap_ab_ratio: float = 0.063
    ) -> float:
        """
        Tính áp suất kiểm tra mở trên giá kẹp bề mặt (Test Rack Opening Pressure - P_tro) ở 60°F:
        P_dvs = P_dvc / C_T
        P_tro = P_dvs / (1 - Ap/Ab)
        """
        ct = cls.get_temperature_factor_ct(temp_valve_f)
        p_dvs = float(p_dvc) / max(1e-4, ct)
        r = float(ap_ab_ratio)
        p_tro = p_dvs / max(1e-4, (1.0 - r))
        return float(p_tro)

    @classmethod
    def calculate_dvc_from_casing_tubing(
        cls,
        p_casing: float,
        p_tubing: float,
        ap_ab_ratio: float = 0.063
    ) -> float:
        """
        Tính áp suất buồng khí P_dvc cần thiết để van mở tại áp suất ống chống và ống khai thác xác định:
        P_dvc = [P_casing - P_tubing * (Ap/Ab)] / (1 - Ap/Ab)
        """
        r = float(ap_ab_ratio)
        num = float(p_casing) - float(p_tubing) * r
        den = max(1e-4, 1.0 - r)
        return float(num / den)


class GasLiftPerformanceCurve:
    """
    Mô hình đường cong hiệu suất ép khí Gas Lift (Gas Lift Performance Curve - GLPC).
    Mô phỏng chân thực đáp ứng lưu lượng dầu q_o khi thay đổi lưu lượng khí ép q_inj:
    1. Vùng hiệu quả cao: Khí ép làm nhẹ cột chất lưu, Pwf giảm mạnh, lưu lượng dầu tăng nhanh.
    2. Điểm cực đại: Đạt cân bằng tối ưu giữa giảm trọng lượng thủy tĩnh và tổn thất do ma sát.
    3. Vùng quá nén (Over-injection): Tăng thêm khí gây ma sát nghẹt ống và trượt pha làm lưu lượng dầu suy giảm.
    """
    def __init__(
        self,
        q_oil_base: float = 250.0,
        max_potential_gain: float = 850.0,
        k_saturation: float = 350.0,
        friction_decay_coeff: float = 0.00015
    ):
        self.q_base = float(q_oil_base)
        self.gain = float(max_potential_gain)
        self.k_sat = float(k_saturation)
        self.c_fric = float(friction_decay_coeff)

    def compute_oil_rate(self, q_inj_mscfd: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Tính lưu lượng dầu q_o (STB/d) theo lưu lượng khí ép q_inj (Mscf/d).
        """
        q_inj_arr = np.asarray(q_inj_mscfd, dtype=np.float64)
        is_scalar = (q_inj_arr.ndim == 0)
        q_inj_1d = np.atleast_1d(q_inj_arr)

        q_inj_pos = np.maximum(0.0, q_inj_1d)
        # Mô hình hàm nâng phi tuyến kết hợp ma sát động học
        lift_term = self.gain * (q_inj_pos / (q_inj_pos + self.k_sat))
        friction_loss = self.c_fric * (q_inj_pos ** 1.75)

        q_oil = self.q_base + lift_term - friction_loss
        q_oil = np.maximum(self.q_base, q_oil)

        return float(q_oil[0]) if is_scalar else q_oil

    def compute_derivative(self, q_inj_mscfd: float) -> float:
        """Đạo hàm bậc nhất dq_o / dq_inj biểu thị hiệu suất biên ép khí."""
        eps = 1.0
        q1 = self.compute_oil_rate(q_inj_mscfd - eps)
        q2 = self.compute_oil_rate(q_inj_mscfd + eps)
        return float((q2 - q1) / (2.0 * eps))


class GasLiftEconomicOptimizer:
    """
    Bộ tối ưu hóa kinh tế hệ thống khai thác Gas Lift.
    Tìm điểm lưu lượng khí ép tối ưu kinh tế (Economic Optimum Injection Rate):
    dq_o / dq_inj = Cost_gas / Price_oil ($/Mscf chia cho $/bbl)
    """
    def __init__(
        self,
        glpc_model: GasLiftPerformanceCurve,
        oil_price_usd_bbl: float = 75.0,
        gas_cost_usd_mscf: float = 2.50
    ):
        self.glpc = glpc_model
        self.oil_price = float(oil_price_usd_bbl)
        self.gas_cost = float(gas_cost_usd_mscf)
        self.ratio = self.gas_cost / max(1.0, self.oil_price)

    def optimize(self, q_inj_max_search: float = 3000.0) -> GLPCOptimizationResult:
        """
        Tìm điểm cực đại kỹ thuật và điểm tối ưu hóa lợi nhuận kinh tế.
        """
        q_base = self.glpc.compute_oil_rate(0.0)

        # 1. Tìm điểm cực đại kỹ thuật: Maximize q_oil(q_inj)
        res_tech = minimize_scalar(
            lambda q: -self.glpc.compute_oil_rate(q),
            bounds=(0.0, q_inj_max_search),
            method='bounded'
        )
        q_inj_peak = float(res_tech.x)
        q_oil_peak = float(-res_tech.fun)

        # 2. Tìm điểm tối ưu kinh tế: Maximize Lợi nhuận Ròng = q_oil * Price_oil - q_inj * Cost_gas
        def neg_profit(q_inj: float) -> float:
            q_o = self.glpc.compute_oil_rate(q_inj)
            profit = (q_o - q_base) * self.oil_price - q_inj * self.gas_cost
            return -profit

        res_econ = minimize_scalar(
            neg_profit,
            bounds=(0.0, q_inj_peak),
            method='bounded'
        )
        q_inj_econ = float(res_econ.x)
        q_oil_econ = float(self.glpc.compute_oil_rate(q_inj_econ))

        incremental_oil = max(0.0, q_oil_econ - q_base)
        net_profit_day = incremental_oil * self.oil_price - q_inj_econ * self.gas_cost

        msg = (
            f"Điểm tối ưu kinh tế đạt được tại lưu lượng ép {q_inj_econ:.1f} Mscf/d, "
            f"cho sản lượng {q_oil_econ:.1f} STB/d (tiết kiệm {q_inj_peak - q_inj_econ:.1f} Mscf/d khí "
            f"so với đỉnh cực đại kỹ thuật mà duy trì {q_oil_econ / q_oil_peak * 100:.1f}% công suất)."
        )

        return GLPCOptimizationResult(
            q_oil_natural=round(q_base, 2),
            q_oil_max=round(q_oil_peak, 2),
            q_inj_max=round(q_inj_peak, 2),
            q_inj_economic=round(q_inj_econ, 2),
            q_oil_economic=round(q_oil_econ, 2),
            incremental_oil=round(incremental_oil, 2),
            net_revenue_gain_per_day=round(net_profit_day, 2),
            gas_oil_price_ratio=round(self.ratio, 4),
            message=msg
        )


class UnloadingDesign:
    """
    Thiết kế bố trí khoảng cách chuỗi van xả áp (Unloading Valve Spacing Design)
    cho hệ thống Continuous Gas Lift.
    """
    def __init__(
        self,
        kickoff_casing_p_psia: float = 1200.0,
        operating_casing_p_psia: float = 1000.0,
        wellhead_p_psia: float = 150.0,
        total_depth_ft: float = 8000.0,
        kill_fluid_gradient_psi_ft: float = 0.465,
        flowing_tubing_gradient_psi_ft: float = 0.18,
        gas_gradient_psi_ft: float = 0.025,
        surface_temp_f: float = 75.0,
        bottomhole_temp_f: float = 180.0
    ):
        self.p_ko = float(kickoff_casing_p_psia)
        self.p_si_op = float(operating_casing_p_psia)
        self.p_wh = float(wellhead_p_psia)
        self.depth_total = float(total_depth_ft)
        self.g_kill = float(kill_fluid_gradient_psi_ft)
        self.g_flow = float(flowing_tubing_gradient_psi_ft)
        self.g_gas = float(gas_gradient_psi_ft)
        self.t_surf = float(surface_temp_f)
        self.t_bh = float(bottomhole_temp_f)
        self.t_grad = (self.t_bh - self.t_surf) / max(1.0, self.depth_total)

    def calculate_valves_schedule(
        self,
        max_valves: int = 6,
        safety_casing_drop_psi: float = 30.0
    ) -> List[GasLiftValveSpec]:
        """
        Tính toán chuỗi độ sâu lắp đặt các van xả áp từ bề mặt đến van vận hành.
        """
        valves: List[GasLiftValveSpec] = []

        # Van số 1: Chiều sâu tối đa mực chất lưu chết bị nén tụt xuống dưới áp suất Kickoff
        # D_1 = (P_ko - P_wh) / g_kill
        d1 = min(self.depth_total * 0.9, (self.p_ko - self.p_wh) / self.g_kill)
        d1 = max(800.0, d1)

        curr_d = d1
        curr_p_casing = self.p_ko

        for idx in range(1, max_valves + 1):
            temp_at_d = self.t_surf + self.t_grad * curr_d
            p_c_valve = curr_p_casing + self.g_gas * curr_d
            p_t_valve = self.p_wh + self.g_flow * curr_d

            # Van cuối cùng (hoặc van gần đáy) chọn họng lớn để vận hành
            is_last = (idx == max_valves or curr_d >= self.depth_total * 0.85)
            port_ratio = 0.098 if not is_last else 0.141
            port_size = 0.25 if not is_last else 0.375

            # Tính toán áp suất buồng khí P_dvc và P_tro
            p_dvc = GasLiftValves.calculate_dvc_from_casing_tubing(p_c_valve, p_t_valve, port_ratio)
            p_tro = GasLiftValves.calculate_test_rack_pressure(p_dvc, temp_at_d, port_ratio)

            valves.append(GasLiftValveSpec(
                valve_index=idx,
                valve_type="IPO",
                depth_ft=round(curr_d, 1),
                port_size_in=port_size,
                port_bellow_ratio=port_ratio,
                casing_pressure_psia=round(p_c_valve, 1),
                tubing_pressure_psia=round(p_t_valve, 1),
                dome_pressure_hot_psia=round(p_dvc, 1),
                test_rack_pressure_psia=round(p_tro, 1),
                is_operating=is_last
            ))

            if is_last:
                break

            # Tính độ sâu cho van tiếp theo:
            # Độ sụt áp suất ống chống giảm theo từng cấp van (vd 30-50 psi) để đảm bảo van trên đóng lại
            curr_p_casing = max(self.p_si_op, curr_p_casing - safety_casing_drop_psi)
            delta_d = (p_c_valve - p_t_valve) / self.g_kill
            next_d = curr_d + max(500.0, delta_d * 0.85)

            if next_d >= self.depth_total * 0.92:
                # Đã đạt vùng đáy giếng
                curr_d = self.depth_total * 0.90
                # Vòng lặp kế tiếp sẽ gán van vận hành
            else:
                curr_d = next_d

        return valves
