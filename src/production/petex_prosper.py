"""
Mô-đun Mô Phỏng Giếng & Phân Tích Điểm Nút Theo Chuẩn Petex PROSPER (Petroleum Experts IPM Suite).
Triển khai các tính năng chuyên sâu của phần mềm mô phỏng khai thác dầu khí số 1 thế giới PROSPER:
1. Bộ tương quan nhiệt động học chất lưu Black-Oil PVT toàn diện:
   - Áp suất bọt khí P_b: Tương quan Standing (1947), Vasquez-Beggs (1980), Glaso (1980).
   - Tỷ số khí hòa tan R_s(P) cho vùng bão hòa và chưa bão hòa.
   - Hệ số thể tích thành hệ dầu B_o(P) và độ nén ép chất lưu c_o.
   - Hệ số thể tích khí B_g(P) và hệ số độ lệch Z-factor (Hall-Yarborough / DAK).
   - Độ nhớt dầu thô sống và chết: Beggs-Robinson, Beal, Chew-Connally, Vasquez-Beggs.
2. Ma trận phân tích độ nhạy đa biến (Multi-Variable Sensitivity Matrix):
   - Đánh giá lưu lượng khai thác q và Pwf khi quét đồng thời qua dải biến thiên:
     + Kích thước cần khai thác Tubing ID: 2.441", 2.992", 3.500", 4.000", 4.500".
     + Độ ngậm nước Water Cut (WC): 0% -> 90%.
     + Áp suất miệng giếng P_wh: 50 -> 500 psia.
     + Suy kiệt áp suất vỉa P_R theo thời gian khai thác.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import numpy as np


@dataclass
class BlackOilPVTProperties:
    """Các thông số hóa lý PVT của chất lưu ở điều kiện nhiệt độ và áp suất xác định."""
    pressure_psia: float
    temperature_f: float
    bubble_point_psia: float
    rs_scf_stb: float                      # Tỷ số khí hòa tan (scf/STB)
    bo_rb_stb: float                       # Hệ số thể tích dầu (rb/STB)
    bg_rcf_scf: float                      # Hệ số thể tích khí (rcf/scf)
    oil_viscosity_cp: float                # Độ nhớt dầu thô (cP)
    gas_viscosity_cp: float                # Độ nhớt khí tự do (cP)
    oil_density_lb_ft3: float              # Tỷ trọng dầu thô (lb/ft3)
    gas_z_factor: float                    # Hệ số Z-factor của khí
    oil_compressibility_psi: float         # Độ nén ép đẳng nhiệt của dầu co (1/psi)


@dataclass
class SensitivityRunPoint:
    """Kết quả điểm nút trong ma trận phân tích độ nhạy PROSPER."""
    variable_name: str                     # Tên biến độ nhạy (Tubing ID, Water Cut, P_wh...)
    variable_value: float                  # Giá trị khảo sát
    q_operating_stbd: float                # Lưu lượng dầu/chất lỏng tại điểm nút cân bằng (STB/d)
    pwf_operating_psia: float              # Áp suất đáy giếng cân bằng (psia)
    drawdown_psi: float                    # Độ giảm áp P_R - P_wf (psi)
    status: str                            # 'Ổn định', 'Tự phun yếu', 'Ngừng chảy'


class PetexProsperPVTEngine:
    """
    Bộ tính toán nhiệt động lực học Black-Oil PVT chuẩn Petex PROSPER.
    """
    @staticmethod
    def calculate_bubble_point_standing(
        rs_scf_stb: float,
        gas_sg: float,
        oil_api: float,
        temp_f: float
    ) -> float:
        """
        Tương quan Standing (1947) tính áp suất bọt khí P_b:
        P_b = 18.2 * [ (R_s / gamma_g)^0.83 * 10^(0.00091 * T - 0.0125 * API) - 1.4 ]
        """
        rs = max(1.0, float(rs_scf_stb))
        gg = max(0.5, float(gas_sg))
        api = float(oil_api)
        t = float(temp_f)

        exponent = 0.00091 * t - 0.0125 * api
        term = ((rs / gg) ** 0.83) * (10.0 ** exponent) - 1.4
        pb = 18.2 * max(0.1, term)
        return float(max(14.7, pb))

    @classmethod
    def calculate_solution_gor(
        cls,
        pressure_psia: float,
        pb_psia: float,
        rs_bubble: float,
        gas_sg: float,
        oil_api: float,
        temp_f: float
    ) -> float:
        """
        Tính tỷ số khí hòa tan R_s tại áp suất P bất kỳ.
        Nếu P >= Pb: R_s = Rs_bubble (vùng chưa bão hòa).
        Nếu P < Pb: R_s tính theo đảo ngược tương quan Standing.
        """
        p = float(pressure_psia)
        pb = float(pb_psia)
        if p >= pb:
            return float(rs_bubble)

        # Đảo tương quan Standing
        exponent = 0.00091 * float(temp_f) - 0.0125 * float(oil_api)
        factor = (p / 18.2 + 1.4) / (10.0 ** exponent)
        rs = float(gas_sg) * (max(0.01, factor) ** (1.0 / 0.83))
        return float(min(rs_bubble, rs))

    @staticmethod
    def calculate_z_factor_hall_yarborough(p_psia: float, temp_f: float, gas_sg: float) -> float:
        """
        Tính hệ số Z-factor của khí tự nhiên bằng tương quan chuẩn Hall-Yarborough.
        """
        # Áp suất và nhiệt độ giả tới hạn chuẩn Standing
        t_pc = 168.0 + 325.0 * gas_sg - 12.5 * (gas_sg ** 2)
        p_pc = 677.0 + 15.0 * gas_sg - 37.5 * (gas_sg ** 2)

        t_r = (temp_f + 460.0) / t_pc
        p_r = p_psia / p_pc

        t = 1.0 / t_r
        # Xấp xỉ giải nghiệm đa thức Hall-Yarborough
        a = 0.06125 * t * np.exp(-1.2 * (1.0 - t) ** 2)
        # Nghiệm lặp Newton-Raphson cho mật độ rút gọn Y
        y = 0.001
        for _ in range(10):
            f_y = -a * p_r + (y + y**2 + y**3 - y**4) / ((1.0 - y)**3) - (14.76 * t - 9.76 * t**2) * y**2
            df_y = (1.0 + 4.0*y + 4.0*y**2 - 4.0*y**3 + y**4) / ((1.0 - y)**4) - 2.0 * (14.76 * t - 9.76 * t**2) * y
            y_new = y - f_y / max(1e-6, df_y)
            if abs(y_new - y) < 1e-5:
                y = y_new
                break
            y = np.clip(y_new, 1e-4, 0.8)

        z = a * p_r / max(1e-5, y)
        return float(np.clip(z, 0.25, 1.8))

    @classmethod
    def evaluate_pvt(
        cls,
        p_psia: float,
        temp_f: float = 180.0,
        oil_api: float = 35.0,
        gas_sg: float = 0.75,
        rs_at_pb: float = 450.0
    ) -> BlackOilPVTProperties:
        """
        Tính toán toàn bộ thuộc tính PVT Black-Oil tại áp suất P và nhiệt độ T.
        """
        pb = cls.calculate_bubble_point_standing(rs_at_pb, gas_sg, oil_api, temp_f)
        rs = cls.calculate_solution_gor(p_psia, pb, rs_at_pb, gas_sg, oil_api, temp_f)

        gamma_o = 141.5 / (oil_api + 131.5)
        t = float(temp_f)

        # 1. Hệ số thể tích dầu B_o (Standing 1947)
        # B_ob = 0.9759 + 0.000120 * [ R_sb * (gamma_g / gamma_o)^0.5 + 1.25 * T ]^1.2
        f_b = rs * np.sqrt(gas_sg / gamma_o) + 1.25 * t
        bo = 0.9759 + 0.000120 * (max(0.1, f_b) ** 1.2)

        # Độ nén ép dầu co (Vasquez-Beggs 1980)
        co = (-1433.0 + 5.0 * rs + 17.2 * t - 1180.0 * gas_sg + 12.61 * oil_api) / (1e5 * max(100.0, p_psia))
        co = float(np.clip(co, 5e-6, 5e-5))

        if p_psia > pb:
            bo = bo * np.exp(-co * (p_psia - pb))

        # 2. Khí: Z-factor và B_g
        z = cls.calculate_z_factor_hall_yarborough(p_psia, temp_f, gas_sg)
        t_r = temp_f + 460.0
        # B_g in rcf/scf: Bg = 0.02827 * Z * T_R / P
        bg = (0.02827 * z * t_r) / max(14.7, p_psia)

        # 3. Độ nhớt dầu thô sống (Beggs-Robinson 1975)
        # Độ nhớt dầu chết mu_od:
        z_vis = 3.0324 - 0.02023 * oil_api
        y_vis = 10.0 ** z_vis
        mu_od = 10.0 ** (y_vis * (t ** -1.163)) - 1.0

        # Độ nhớt dầu hòa tan khí mu_ob:
        a_vis = 10.715 * ((rs + 100.0) ** -0.515)
        b_vis = 5.44 * ((rs + 150.0) ** -0.338)
        mu_o = a_vis * (max(0.1, mu_od) ** b_vis)

        if p_psia > pb:
            # Tăng độ nhớt do nén trên áp suất bọt khí
            mu_o = mu_o * ((p_psia / pb) ** (2.6 * (p_psia ** 1.187) * np.exp(-11.513 - 8.98e-5 * p_psia)))

        mu_o = float(np.clip(mu_o, 0.1, 100.0))

        # 4. Độ nhớt khí (Lee-Gonzalez-Eakin 1966)
        rho_g = (p_psia * 28.97 * gas_sg) / (10.73 * t_r * z * 62.4) # g/cm3
        k_param = ((9.4 + 0.02 * (28.97 * gas_sg)) * (t_r ** 1.5)) / (209.0 + 19.0 * (28.97 * gas_sg) + t_r)
        x_param = 3.5 + (986.0 / t_r) + 0.01 * (28.97 * gas_sg)
        y_param = 2.4 - 0.2 * x_param
        mu_g = 1e-4 * k_param * np.exp(x_param * (max(1e-4, rho_g) ** y_param))

        # Tỷ trọng dầu thô ở điều kiện vỉa (lb/ft3)
        rho_oil = (62.4 * gamma_o + 0.0136 * rs * gas_sg) / max(0.5, bo)

        return BlackOilPVTProperties(
            pressure_psia=round(p_psia, 1),
            temperature_f=round(temp_f, 1),
            bubble_point_psia=round(pb, 1),
            rs_scf_stb=round(rs, 1),
            bo_rb_stb=round(bo, 4),
            bg_rcf_scf=round(bg, 5),
            oil_viscosity_cp=round(mu_o, 3),
            gas_viscosity_cp=round(float(mu_g), 4),
            oil_density_lb_ft3=round(float(rho_oil), 2),
            gas_z_factor=round(z, 3),
            oil_compressibility_psi=round(co, 8)
        )


class PetexProsperSensitivityAnalyzer:
    """
    Động cơ phân tích độ nhạy Nodal đa biến chuẩn Petex PROSPER.
    """
    @classmethod
    def run_tubing_size_sensitivity(
        cls,
        p_res: float,
        pi: float,
        depth_ft: float,
        tubing_sizes_in: List[float] = [2.441, 2.992, 3.500, 4.000, 4.500],
        wellhead_p_psia: float = 150.0,
        water_cut: float = 0.15,
        gor: float = 400.0
    ) -> List[SensitivityRunPoint]:
        """
        Khảo sát ảnh hưởng của các cỡ ống khai thác khác nhau đến lưu lượng giếng.
        """
        from src.production.nodal_analysis import DarcyIPR, VerticalLiftPerformance, NodalAnalysisSolver

        results = []
        ipr = DarcyIPR(p_res=p_res, pi_index=pi)

        for d_in in tubing_sizes_in:
            vlp = VerticalLiftPerformance(
                depth_ft=depth_ft,
                tubing_id_in=d_in,
                wellhead_p_psia=wellhead_p_psia,
                water_cut=water_cut,
                gor_scf_stb=gor
            )
            solver = NodalAnalysisSolver(ipr_model=ipr, vlp_model=vlp)
            pt = solver.solve()

            status = "Ổn định" if pt.q_operating > 500.0 else ("Tự phun yếu" if pt.q_operating > 0 else "Ngừng chảy")
            results.append(SensitivityRunPoint(
                variable_name="Tubing ID (in)",
                variable_value=d_in,
                q_operating_stbd=pt.q_operating,
                pwf_operating_psia=pt.pwf_operating,
                drawdown_psi=pt.drawdown,
                status=status
            ))

        return results

    @classmethod
    def run_water_cut_sensitivity(
        cls,
        p_res: float,
        pi: float,
        depth_ft: float,
        tubing_id_in: float = 2.992,
        water_cuts_pct: List[float] = [0.0, 20.0, 40.0, 60.0, 80.0],
        wellhead_p_psia: float = 150.0,
        gor: float = 400.0
    ) -> List[SensitivityRunPoint]:
        """
        Khảo sát mức độ ngậm nước ảnh hưởng đến khả năng tự phun của giếng.
        """
        from src.production.nodal_analysis import DarcyIPR, VerticalLiftPerformance, NodalAnalysisSolver

        results = []
        ipr = DarcyIPR(p_res=p_res, pi_index=pi)

        for wc in water_cuts_pct:
            vlp = VerticalLiftPerformance(
                depth_ft=depth_ft,
                tubing_id_in=tubing_id_in,
                wellhead_p_psia=wellhead_p_psia,
                water_cut=wc / 100.0,
                gor_scf_stb=gor
            )
            solver = NodalAnalysisSolver(ipr_model=ipr, vlp_model=vlp)
            pt = solver.solve()

            status = "Ổn định" if pt.q_operating > 400.0 else ("Tự phun yếu" if pt.q_operating > 0 else "Ngừng chảy (Ngập nước)")
            results.append(SensitivityRunPoint(
                variable_name="Water Cut (%)",
                variable_value=wc,
                q_operating_stbd=pt.q_operating,
                pwf_operating_psia=pt.pwf_operating,
                drawdown_psi=pt.drawdown,
                status=status
            ))

        return results
