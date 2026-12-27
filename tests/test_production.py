"""
Bộ kiểm thử đơn vị cho Mô-đun Khai Thác & Phân Tích Điểm Nút (Production Systems & Nodal Analysis).
Bao gồm:
- IPR: Darcy, Vogel, Composite Vogel, Fetkovich
- VLP: Beggs & Brill gradient đa pha
- Đầu bóp Gilbert: Critical flow & Subcritical flow
- Bộ giải điểm nút cân bằng Nodal Solver
- Kỹ thuật van Gas Lift IPO, GLPC và tối ưu hóa kinh tế
- Bình tách API 12J & Chế độ dòng chảy đa pha đường ống
"""

import pytest
import numpy as np

from src.production.nodal_analysis import (
    DarcyIPR, VogelIPR, CompositeVogelIPR, FetkovichGasIPR,
    VerticalLiftPerformance, GilbertChoke, NodalAnalysisSolver, NodalOperatingPoint
)
from src.production.gas_lift import (
    GasLiftValves, GasLiftPerformanceCurve, GasLiftEconomicOptimizer, UnloadingDesign
)
from src.production.surface_facility import (
    SeparatorSizing, MultiphaseFlowPipeline, SlugCatcherSizing
)


def test_darcy_ipr():
    p_res = 3500.0
    pi = 2.0
    ipr = DarcyIPR(p_res=p_res, pi_index=pi)
    
    assert ipr.get_aof() == pytest.approx(7000.0)
    assert ipr.compute_flow_rate(3500.0) == pytest.approx(0.0)
    assert ipr.compute_flow_rate(3000.0) == pytest.approx(1000.0)
    assert ipr.compute_pwf(1000.0) == pytest.approx(3000.0)
    assert ipr.compute_pwf(7000.0) == pytest.approx(0.0)


def test_vogel_ipr():
    p_res = 3000.0
    q_max = 2000.0
    ipr = VogelIPR(p_res=p_res, q_max=q_max)
    
    assert ipr.get_aof() == pytest.approx(2000.0)
    assert ipr.compute_flow_rate(3000.0) == pytest.approx(0.0)
    assert ipr.compute_flow_rate(0.0) == pytest.approx(2000.0)
    
    # Kiểm tra tính khả nghịch Pwf(q)
    test_rates = [100.0, 500.0, 1000.0, 1500.0, 1900.0]
    for q in test_rates:
        pwf = ipr.compute_pwf(q)
        q_recalc = ipr.compute_flow_rate(pwf)
        assert q_recalc == pytest.approx(q, rel=1e-3)


def test_composite_vogel_ipr():
    p_res = 3500.0
    p_bubble = 2500.0
    pi = 1.5
    ipr = CompositeVogelIPR(p_res=p_res, p_bubble=p_bubble, pi_index=pi)
    
    # Tại Pwf >= Pb: Darcy tuyến tính
    assert ipr.compute_flow_rate(3500.0) == pytest.approx(0.0)
    assert ipr.compute_flow_rate(2500.0) == pytest.approx(1500.0)
    
    # Tại Pwf < Pb: Vogel phi tuyến
    q_zero = ipr.compute_flow_rate(0.0)
    assert q_zero > 1500.0
    assert ipr.get_aof() == pytest.approx(q_zero)
    
    # Kiểm tra tính khả nghịch
    for q in [500.0, 1500.0, 2200.0]:
        pwf = ipr.compute_pwf(q)
        q_calc = ipr.compute_flow_rate(pwf)
        assert q_calc == pytest.approx(q, rel=1e-3)


def test_fetkovich_gas_ipr():
    p_res = 4000.0
    c_coeff = 0.0005
    n_exp = 0.85
    ipr = FetkovichGasIPR(p_res=p_res, c_coeff=c_coeff, n_exp=n_exp)
    
    aof = ipr.get_aof()
    assert aof > 0
    assert ipr.compute_flow_rate(4000.0) == pytest.approx(0.0)
    assert ipr.compute_flow_rate(0.0) == pytest.approx(aof)
    
    pwf = ipr.compute_pwf(aof * 0.5)
    assert 0 < pwf < 4000.0


def test_vertical_lift_performance_and_gas_lift():
    vlp = VerticalLiftPerformance(
        depth_ft=7000.0,
        tubing_id_in=2.992,
        wellhead_p_psia=150.0,
        water_cut=0.2,
        gor_scf_stb=500.0
    )
    
    pwf_0 = vlp.compute_pwf(0.0)
    pwf_1000 = vlp.compute_pwf(1000.0)
    pwf_2000 = vlp.compute_pwf(2000.0)
    pwf_5000 = vlp.compute_pwf(5000.0)
    
    # 1. Tại lưu lượng thấp, áp suất thủy tĩnh và hiện tượng tích tụ chất lỏng chiếm ưu thế (Pwf giảm khi tăng lưu lượng ban đầu)
    assert pwf_0 > pwf_1000
    
    # 2. Tại lưu lượng rất cao, tổn thất ma sát thành ống chiếm ưu thế (Pwf tăng mạnh khi lưu lượng tăng cao)
    assert pwf_5000 > pwf_2000
    
    # 3. Ép khí Gas Lift làm nhẹ cột chất lưu, giảm Pwf cần thiết
    pwf_gl = vlp.compute_pwf(1000.0, gas_lift_rate_mscfd=500.0)
    assert pwf_gl < pwf_1000


def test_gilbert_choke_performance():
    choke = GilbertChoke(choke_size_64th=32.0, glr_scf_stb=400.0)
    p_wh = choke.compute_upstream_pressure(1000.0)
    assert p_wh > 0
    
    q_recalc = choke.compute_flow_rate(p_wh)
    assert q_recalc == pytest.approx(1000.0, rel=1e-3)
    
    # Kiểm tra dòng tới hạn (Critical Flow)
    assert choke.is_critical_flow(p_upstream=200.0, p_downstream=100.0) is True   # ratio = 0.50 <= 0.55
    assert choke.is_critical_flow(p_upstream=200.0, p_downstream=150.0) is False  # ratio = 0.75 > 0.55


def test_nodal_analysis_solver_equilibrium():
    ipr = DarcyIPR(p_res=3800.0, pi_index=2.5)
    vlp = VerticalLiftPerformance(depth_ft=7500.0, tubing_id_in=2.992, wellhead_p_psia=150.0)
    solver = NodalAnalysisSolver(ipr_model=ipr, vlp_model=vlp, p_separator_psia=80.0)
    
    res = solver.solve()
    assert isinstance(res, NodalOperatingPoint)
    assert res.q_operating > 0
    assert 0 < res.pwf_operating < 3800.0
    assert res.drawdown == pytest.approx(3800.0 - res.pwf_operating, rel=1e-3)
    assert res.aof == pytest.approx(3800.0 * 2.5)
    assert res.equilibrium_status in ("STABLE_OPERATING_POINT", "MULTIPLE_INTERSECTIONS")
    assert res.d_pwf_vlp_dq > res.d_pwf_ipr_dq
    assert res.stability_margin > 0.0
    assert len(res.intersections) >= 1
    
    curves = solver.generate_curves(num_points=50)
    assert len(curves['q']) == 50
    assert len(curves['pwf_ipr']) == 50
    assert len(curves['pwf_vlp']) == 50


def test_nodal_analysis_four_equilibrium_states():
    """Kiểm định đầy đủ 4 trạng thái cân bằng IPR–VLP và tiêu chuẩn ổn định d(pwf_VLP)/dq > d(pwf_IPR)/dq."""

    class _CustomVLP:
        def __init__(self, fn, p_wh=150.0):
            self._fn = fn
            self.p_wh = p_wh

        def compute_pwf(self, q, gas_lift_rate_mscfd=0.0):
            arr = np.asarray(q, dtype=np.float64)
            out = self._fn(arr)
            return float(out) if arr.ndim == 0 else out

    # 1. NO_INTERSECTION: VLP luôn cao hơn IPR
    ipr1 = DarcyIPR(p_res=2000.0, pi_index=1.0)
    vlp_high = _CustomVLP(lambda q: 2500.0 + 0.2 * q)
    r1 = NodalAnalysisSolver(ipr1, vlp_high).solve()
    assert r1.equilibrium_status == "NO_INTERSECTION"
    assert r1.q_operating == 0.0
    assert len(r1.intersections) == 0

    # 2. UNSTABLE_ONLY: IPR có slope = -0.5, VLP dốc xuống mạnh hơn (slope = -1.5) -> dVLP/dq < dIPR/dq
    ipr2 = DarcyIPR(p_res=3000.0, pi_index=2.0)  # pwf = 3000 - 0.5*q
    vlp_unstable = _CustomVLP(lambda q: 4000.0 - 1.5 * q)  # giao duy nhất tại q = 1000
    r2 = NodalAnalysisSolver(ipr2, vlp_unstable).solve()
    assert r2.equilibrium_status == "UNSTABLE_ONLY"
    assert r2.q_operating == 0.0
    assert r2.stability_margin < 0.0
    assert r2.d_pwf_vlp_dq < r2.d_pwf_ipr_dq
    assert len(r2.intersections) == 1
    assert r2.intersections[0]["q"] == pytest.approx(1000.0, abs=1.0)
    assert r2.intersections[0]["is_stable"] is False

    # 3. MULTIPLE_INTERSECTIONS: VLP dạng chữ U cắt Darcy IPR tại 2 điểm (thấp không ổn định, cao ổn định)
    # Darcy: pwf = 3000 - 1.0*q; VLP: 2800 - 2.0*q + 0.001*q^2 => 0.001*q^2 - q - 200 = 0
    # Đổi sang VLP = 3400 - 2.0*q + 0.001*q^2 => 0.001*q^2 - q + 400 = 0 (không nghiệm thực)
    # Dùng VLP = 3200 - 2.0*q + 0.001*q^2 => 0.001*q^2 - q + 200 = 0 => q1 ≈ 276.4 (unstable), q2 ≈ 723.6 (stable)
    ipr3 = DarcyIPR(p_res=3000.0, pi_index=1.0)
    vlp_u = _CustomVLP(lambda q: 3200.0 - 2.0 * q + 0.001 * (q ** 2))
    r3 = NodalAnalysisSolver(ipr3, vlp_u).solve()
    assert r3.equilibrium_status == "MULTIPLE_INTERSECTIONS"
    assert len(r3.intersections) == 2
    assert r3.intersections[0]["is_stable"] is False
    assert r3.intersections[1]["is_stable"] is True
    assert r3.q_operating == pytest.approx(723.61, abs=1.0)
    assert r3.stability_margin > 0.0

    # 4. STABLE_OPERATING_POINT: giao điểm duy nhất ổn định tại q = 1000
    ipr4 = DarcyIPR(p_res=3000.0, pi_index=1.0)  # pwf = 3000 - q
    vlp_stable = _CustomVLP(lambda q: 1000.0 + q)  # giao duy nhất q = 1000, dVLP=1 > dIPR=-1
    r4 = NodalAnalysisSolver(ipr4, vlp_stable).solve()
    assert r4.equilibrium_status == "STABLE_OPERATING_POINT"
    assert len(r4.intersections) == 1
    assert r4.q_operating == pytest.approx(1000.0, abs=1.0)
    assert r4.pwf_operating == pytest.approx(2000.0, abs=1.0)
    assert r4.stability_margin == pytest.approx(2.0, abs=0.05)


def test_gas_lift_valves_mechanics():
    # Kiểm tra phương trình mở van IPO: Po = Pdvc*(1 - Ap/Ab) + Pt*(Ap/Ab)
    p_dvc = 950.0
    p_t = 400.0
    ratio = 0.098
    p_o = GasLiftValves.calculate_ipo_opening_pressure(p_dvc, p_t, ap_ab_ratio=ratio)
    expected_po = p_dvc * (1.0 - ratio) + p_t * ratio
    assert p_o == pytest.approx(expected_po)
    
    # Kiểm tra hệ số nhiệt độ N2 và áp suất thử P_tro
    ct = GasLiftValves.get_temperature_factor_ct(160.0)
    assert ct > 1.0
    p_tro = GasLiftValves.calculate_test_rack_pressure(p_dvc, temp_valve_f=160.0, ap_ab_ratio=ratio)
    assert p_tro > 0


def test_gas_lift_economic_optimizer():
    glpc = GasLiftPerformanceCurve(q_oil_base=250.0, max_potential_gain=900.0)
    opt = GasLiftEconomicOptimizer(glpc_model=glpc, oil_price_usd_bbl=75.0, gas_cost_usd_mscf=2.50)
    res = opt.optimize()
    
    assert res.q_oil_max > res.q_oil_natural
    assert res.q_inj_economic <= res.q_inj_max
    assert res.incremental_oil > 0
    assert res.net_revenue_gain_per_day > 0


def test_unloading_valve_spacing_design():
    design = UnloadingDesign(
        kickoff_casing_p_psia=1200.0,
        operating_casing_p_psia=1000.0,
        wellhead_p_psia=150.0,
        total_depth_ft=8000.0
    )
    valves = design.calculate_valves_schedule(max_valves=5)
    
    assert len(valves) >= 2
    assert valves[0].valve_index == 1
    assert valves[-1].is_operating is True
    # Độ sâu các van phải tăng dần
    depths = [v.depth_ft for v in valves]
    assert depths == sorted(depths)


def test_separator_sizing_api12j():
    res = SeparatorSizing.size_horizontal_separator(
        gas_rate_mmscfd=15.0,
        oil_rate_bpd=4000.0,
        water_rate_bpd=1000.0,
        operating_p_psia=120.0,
        retention_time_min=3.0
    )
    assert res.vessel_diameter_in >= 24.0
    assert res.vessel_length_ft > 0
    assert 2.5 <= res.length_to_diameter_ratio <= 6.0
    assert res.retention_time_min >= 3.0
    assert res.is_design_valid is True


def test_multiphase_flow_and_slug_catcher():
    pipe_res = MultiphaseFlowPipeline.diagnose_flow_regime(
        oil_rate_bpd=3000.0,
        water_rate_bpd=500.0,
        gas_rate_mmscfd=10.0,
        pipe_id_in=8.0,
        pipe_length_km=5.0
    )
    assert pipe_res.flow_pattern in ['Segregated', 'Intermittent', 'Distributed', 'Transition']
    assert pipe_res.froude_number > 0
    assert pipe_res.pressure_drop_total_psi > 0
    
    sc_res = SlugCatcherSizing.calculate_slug_catcher(
        pipe_id_in=8.0,
        pipe_length_km=5.0,
        flow_regime=pipe_res.flow_pattern
    )
    assert sc_res.hydrodynamic_slug_volume_bbl > 0
    assert sc_res.pigging_slug_volume_bbl >= sc_res.hydrodynamic_slug_volume_bbl
    assert sc_res.design_surge_volume_bbl > sc_res.pigging_slug_volume_bbl
