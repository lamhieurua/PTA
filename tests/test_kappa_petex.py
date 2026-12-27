"""
Bộ kiểm thử đơn vị cho các mô-đun chuẩn KAPPA Saphir, Petex PROSPER và KAPPA Topaze.
"""

import os
import sys
import pytest
import numpy as np

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from PyQt6.QtWidgets import QApplication

app = QApplication.instance()
if app is None:
    app = QApplication(sys.argv)

from src.production.kappa_saphir import (
    KappaSaphirTypeCurveEngine, KappaSaphirNonlinearRegressor, TypeCurveMatchResult
)
from src.production.petex_prosper import (
    PetexProsperPVTEngine, PetexProsperSensitivityAnalyzer, BlackOilPVTProperties
)
from src.production.kappa_topaze import (
    KappaTopazeRTAEngine, RTAResult
)
from src.ui.production_studio import ProductionStudioDialog


def test_kappa_saphir_type_curve_generation():
    cd_e2s = 1000.0
    curves = KappaSaphirTypeCurveEngine.generate_gringarten_bourdet_type_curve(cd_e2s=cd_e2s, num_points=40)

    assert 'td_cd' in curves
    assert 'p_d' in curves
    assert 'p_prime_d' in curves
    assert len(curves['td_cd']) == 40
    assert len(curves['p_d']) == 40
    assert len(curves['p_prime_d']) == 40

    # Tất cả các giá trị phải dương
    assert np.all(curves['p_d'] > 0)
    assert np.all(curves['p_prime_d'] > 0)

    # Đạo hàm Bourdet ở vùng thời gian muộn phải tiệm cận đường nằm ngang IARF plateau ~ 0.5
    late_idx = -3
    assert 0.45 < curves['p_prime_d'][late_idx] < 0.55


def test_kappa_saphir_nonlinear_regressor():
    # Tạo chuỗi dữ liệu thử vỉa
    dt = np.logspace(-2, 2, 50)
    dp = 50.0 * np.log(1.0 + 10.0 * dt)
    derv = dt * (500.0 / (1.0 + 10.0 * dt))

    reg = KappaSaphirNonlinearRegressor(
        dt_hr=dt,
        dp_psi=dp,
        derv_psi=derv,
        q_bopd=1500.0,
        h_ft=60.0
    )
    res = reg.match_homogeneous_model()

    assert isinstance(res, TypeCurveMatchResult)
    assert res.permeability_md > 0
    assert res.wellbore_storage_bbl_psi > 0
    assert res.total_match_quality_pct >= 50.0
    assert "Homogeneous" in res.reservoir_model_type


def test_petex_prosper_pvt():
    pb = PetexProsperPVTEngine.calculate_bubble_point_standing(
        rs_scf_stb=450.0, gas_sg=0.72, oil_api=36.0, temp_f=180.0
    )
    assert pb > 1000.0

    pvt = PetexProsperPVTEngine.evaluate_pvt(
        p_psia=3000.0, temp_f=180.0, oil_api=36.0, gas_sg=0.72, rs_at_pb=450.0
    )
    assert isinstance(pvt, BlackOilPVTProperties)
    assert pvt.bo_rb_stb > 1.0
    assert pvt.bg_rcf_scf > 0.0
    assert pvt.oil_viscosity_cp > 0.0
    assert 0.5 < pvt.gas_z_factor < 1.5
    assert pvt.oil_density_lb_ft3 > 30.0


def test_petex_prosper_sensitivities():
    tubing_runs = PetexProsperSensitivityAnalyzer.run_tubing_size_sensitivity(
        p_res=3500.0, pi=2.0, depth_ft=7000.0,
        tubing_sizes_in=[2.441, 2.992, 3.500]
    )
    assert len(tubing_runs) == 3
    for r in tubing_runs:
        assert r.variable_name == "Tubing ID (in)"
        assert r.q_operating_stbd >= 0.0

    wc_runs = PetexProsperSensitivityAnalyzer.run_water_cut_sensitivity(
        p_res=3500.0, pi=2.0, depth_ft=7000.0,
        water_cuts_pct=[0.0, 30.0, 60.0]
    )
    assert len(wc_runs) == 3
    for r in wc_runs:
        assert r.variable_name == "Water Cut (%)"


def test_kappa_topaze_rta():
    days = np.linspace(1.0, 200.0, 60)
    rates = 1200.0 * np.exp(-0.003 * days)
    pwf = 3500.0 - rates / 1.5 - 0.4 * days

    res = KappaTopazeRTAEngine.analyze_flowing_material_balance(
        time_days=days,
        rate_bopd=rates,
        pwf_psia=pwf,
        p_res_initial_psia=3800.0
    )
    assert isinstance(res, RTAResult)
    assert res.original_oil_in_place_mstb > 0.0
    assert res.drainage_area_acres > 0.0
    assert res.drainage_radius_ft > 0.0
    assert res.permeability_md > 0.0


def test_production_studio_tabs():
    dlg = ProductionStudioDialog()
    assert dlg.tab_widget.count() in [7, 8]
    # Kiểm tra các tab đã được nạp
    assert dlg.tbl_nodal_kpi.item(0, 0) is not None
    assert dlg.tbl_valves.rowCount() >= 2
    assert dlg.tbl_saphir_kpi.item(0, 0) is not None
    assert dlg.tbl_topaze_kpi.item(0, 0) is not None
    assert dlg.tbl_adv_kpi.item(0, 0) is not None
    if dlg.tab_widget.count() == 8:
        assert dlg.tbl_v4_ultra_kpi.rowCount() >= 4
    assert len(dlg.txt_prosper_res.toPlainText()) > 50
    dlg.close()
