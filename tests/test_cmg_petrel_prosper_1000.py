"""
Bộ kiểm thử tự động cho các nâng cấp thuật toán chuẩn công nghiệp CMG (IMEX/GEM/CMOST),
Schlumberger Petrel/ECLIPSE, Petex PROSPER (Hagedorn-Brown/Duns-Ros), Wavelet-KAN Agent
và Kho dữ liệu 1.000 bộ thử vỉa (1,000 Datasets Corpus).
"""

import numpy as np
import pytest

from src.production.cmg_petrel_prosper_advanced import (
    CMGSimulatorEngine,
    PetrelEclipseEngine,
    ProsperAdvancedMultiphaseEngine,
)
from src.agents.wavelet_kan_agent import WaveletKANAgent
from src.utils.session_manager import collect_all_100_datasets, collect_all_1000_datasets


def test_cmg_dual_permeability_and_real_gas():
    dp_res = CMGSimulatorEngine.evaluate_dual_permeability_system(
        k_fracture_md=120.0, k_matrix_md=2.5, h_ft=60.0, lx_ft=12.0, ly_ft=12.0, lz_ft=18.0
    )
    assert dp_res["shape_factor_sigma_ft2"] > 0.0
    assert 0.0 < dp_res["storativity_ratio_omega"] < 1.0
    assert 0.0 < dp_res["permeability_ratio_kappa"] < 1.0
    assert dp_res["model_type"] == "CMG_Gilman_Kazemi_Dual_Permeability"

    p_arr = np.linspace(500.0, 4000.0, 20)
    gas_res = CMGSimulatorEngine.compute_real_gas_pseudopressure(
        p_arr, temp_f=220.0, gas_gravity=0.70, q_mscfd=8000.0, k_md=25.0, skin_mech=2.0
    )
    assert len(gas_res["pseudopressure_m_p_psi2_cp"]) == 20
    assert gas_res["pseudopressure_max_psi2_cp"] > 1e6
    assert gas_res["total_apparent_skin"] > gas_res["mechanical_skin"]


def test_cmg_cmost_sensitivity_and_history_match():
    t_obs = np.logspace(-2, 2, 40)
    der_obs = 25.0 * (1.0 - np.exp(-t_obs / 0.1)) + 15.0 * (t_obs / 0.1) * np.exp(-t_obs / 0.1)
    dp_obs = np.cumsum(der_obs) * 0.2
    cmost = CMGSimulatorEngine.run_cmost_sensitivity_and_history_match(
        t_obs, dp_obs, der_obs, {"k": 45.0, "skin": 1.0, "wellbore_storage_bbl_psi": 0.01}
    )
    assert cmost["cmost_optimized_k_md"] > 0.0
    assert "tornado_sensitivity_ranking" in cmost
    ranking = cmost["tornado_sensitivity_ranking"]
    total_pct = (
        ranking["permeability_k_impact_pct"]
        + ranking["skin_factor_s_impact_pct"]
        + ranking["wellbore_storage_c_impact_pct"]
    )
    assert 99.0 <= total_pct <= 101.0


def test_petrel_eclipse_peaceman_and_heterogeneity():
    peaceman = PetrelEclipseEngine.compute_peaceman_wellblock_model(
        kx_md=100.0, ky_md=64.0, kz_md=10.0, dx_ft=200.0, dy_ft=200.0, dz_ft=50.0, rw_ft=0.354, skin=1.5
    )
    assert 30.0 <= peaceman["peaceman_equivalent_radius_ro_ft"] <= 80.0
    assert peaceman["eclipse_well_connection_transmissibility_tw"] > 0.0
    assert peaceman["effective_horizontal_permeability_md"] == pytest.approx(80.0, rel=1e-2)

    der_arr = np.concatenate([np.ones(25) * 20.0, np.ones(15) * 38.0])
    geo = PetrelEclipseEngine.evaluate_geostatistical_heterogeneity_and_fault_seal(
        der_arr, iarf_plateau_psi=20.0, detected_regimes=["WBS", "IARF", "Sealing_Fault"]
    )
    assert 0.0 < geo["dykstra_parsons_coefficient_vdp"] < 1.0
    assert 0.0 <= geo["eclipse_fault_transmissibility_multiplier_ftm"] <= 0.85


def test_prosper_hagedorn_brown_multiphase():
    prosper = ProsperAdvancedMultiphaseEngine.evaluate_hagedorn_brown_duns_ros(
        q_liquid_stb_d=1500.0, gor_scf_stb=750.0, water_cut_pct=20.0, tubing_id_in=2.992
    )
    assert prosper["liquid_velocity_number_nlv"] > 0.0
    assert prosper["gas_velocity_number_ngv"] > 0.0
    assert 0.0 < prosper["hagedorn_brown_liquid_holdup_hl"] <= 0.98
    assert "Flow" in prosper["prosper_multiphase_regime"]


def test_wavelet_kan_agent_and_1000_corpus():
    agent = WaveletKANAgent()
    dt = np.logspace(-2, 2, 50)
    dp = 30.0 * np.log1p(dt * 10.0)
    res = agent.predict(dt, dp)
    assert len(res["probabilities"]) == 8
    assert 0.0 <= res["entropy"] <= 1.0

    files_100 = collect_all_100_datasets()
    files_1000 = collect_all_1000_datasets()
    assert len(files_100) == 100
    assert len(files_1000) == 1000
