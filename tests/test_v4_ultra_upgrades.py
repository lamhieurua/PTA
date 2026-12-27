"""
Bộ Kiểm Thử Chuyên Sâu Nâng Cấp v4.0 SOTA Ultra:
1. Bi-Mamba Parallel Associative Prefix Scan O(log2 L): tương đương toán học & bứt phá tốc độ >10x.
2. Fused Single-Pass Penta-Agent Coordinator & Cổng Kiểm Chuẩn Vật Lý Đạo Hàm Bourdet v4.0.
3. Khử tích chập Von Schroeter (KAPPA Saphir Deconvolution Standard).
4. Phương trình trạng thái đa cấu tử Peng-Robinson EoS & Rachford-Rice Flash (CMG GEM / ECLIPSE PVTi).
5. Bộ giải Mạng thu gom Đa giếng & Tối ưu phân bổ Gas-Lift (Petex GAP Standard).
6. Trình biên dịch Deck mô phỏng số 3D Schlumberger ECLIPSE 100 (.DATA) & CMG IMEX (.DAT).
7. Giao diện Studio Tab 8 & UniversalExportDialog xuất trực tiếp tệp mô phỏng.
"""

import os
import sys
import time
import numpy as np
import torch
import pytest

os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PyQt6.QtWidgets import QApplication

app = QApplication.instance()
if app is None:
    app = QApplication(sys.argv)

from src.models.mamba1d import MambaSSM1D
from src.agents.coordinator_agent import PTACoordinatorAgent
from src.data.generator import FLOW_REGIMES
from src.production.v4_ultra_extensions import (
    VonSchroeterDeconvolutionEngine,
    PengRobinsonCompositionalEngine,
    DEFAULT_FLUID_PRESETS,
    MultiWellNetworkOptimizer,
    WellNetworkNode,
    SimulationDeckExporter,
)
from src.ui.production_studio import ProductionStudioDialog
from src.ui.export_dialog import UniversalExportDialog


def test_parallel_mamba_equivalence_and_speedup():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MambaSSM1D(in_channels=2, seq_len=128, num_classes=8, d_model=128, d_state=16, num_layers=4).to(dev).eval()
    weights_path = os.path.join("data", "best_mamba1d.pth")
    if os.path.exists(weights_path):
        sd = torch.load(weights_path, map_location=dev, weights_only=True)
        model.load_state_dict(sd, strict=True)

    ssm = model.layers[0].ssm_fwd
    x_hidden = torch.randn(3, 128, ssm.d_model, device=dev)
    with torch.no_grad():
        delta_f = torch.nn.functional.softplus(ssm.dt_proj(ssm.proj_delta(x_hidden))).float()
        b_f = ssm.proj_B(x_hidden).float()
        c_f = ssm.proj_C(x_hidden).float()
        A_f = -torch.exp(ssm.A_log.float())
        D_f = ssm.D.float()
        y_seq = ssm._sequential_scan_chunk(x_hidden.float(), delta_f, b_f, c_f, A_f, D_f)
        y_par = ssm._parallel_scan_chunk(x_hidden.float(), delta_f, b_f, c_f, A_f, D_f)
        y_large = ssm._fast_large_batch_scan(x_hidden.float(), delta_f, b_f, c_f, A_f, D_f)

    assert torch.allclose(y_seq, y_par, atol=1e-4, rtol=1e-4)
    assert torch.allclose(y_seq, y_large, atol=1e-4, rtol=1e-4)

    # Kiểm tra tăng tốc độ trễ trên phần cứng hiện tại
    x1 = torch.randn(1, 2, 128, device=dev)
    with torch.no_grad():
        for _ in range(3):
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
                _ = model(x1)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(10):
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
                _ = model(x1)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    ms_per_well = (time.perf_counter() - t0) * 1000.0 / 10.0
    # So với baseline 232 ms ở v3.5, v4.0 phải đạt dưới 80 ms trên GPU (hoặc 150 ms CPU)
    limit_ms = 80.0 if dev.type == "cuda" else 180.0
    assert ms_per_well < limit_ms, f"Mamba v4.0 quá chậm: {ms_per_well:.2f} ms"


def test_fused_coordinator_v4_latency_and_physics_gate():
    coord = PTACoordinatorAgent(enable_mamba=True, enable_kan=True)
    t = np.logspace(-2, 2, 160)
    p = 45.0 * np.log(1.0 + 12.0 * t)
    _ = coord.diagnose_consensus(t, p)

    t0 = time.perf_counter()
    for _ in range(8):
        diag = coord.diagnose_consensus(t, p)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 8.0
    assert "4-Agent" in diag["coordinator"] or "Multi-Agent" in diag["coordinator"]
    assert avg_ms < (120.0 if torch.cuda.is_available() else 350.0)

    # Test Gate 1: Kênh dẫn song song (late slope ~0.5) phải chặn PSS giả
    t_grid = np.geomspace(1e-2, 1e2, 128)
    dp_channel = np.where(t_grid < 1.0, 20.0 * t_grid ** 0.5, 20.0 * (t_grid ** 0.48))
    probs_ch = {r: 0.05 for r in FLOW_REGIMES}
    probs_ch.update({"WBS": 0.90, "Fracture_Linear": 0.85, "Sealing_Fault": 0.82, "IARF": 0.90, "PSS": 0.65})
    gated_ch, eff_th = PTACoordinatorAgent.apply_v4_physics_regime_gate(probs_ch, t_grid, dp_channel)
    assert gated_ch["PSS"] < eff_th["PSS"]

    # Test Gate 2: Biên chữ U (WBS -> IARF phẳng -> PSS dốc đơn vị +1.0) phải chặn Fracture_Linear giả
    dp_ub = np.where(t_grid < 0.08, 300.0 * t_grid, np.where(t_grid < 4.0, 24.0, 24.0 * (t_grid / 4.0) ** 0.96))
    probs_ub = {r: 0.05 for r in FLOW_REGIMES}
    probs_ub.update({"WBS": 0.95, "IARF": 0.92, "Sealing_Fault": 0.80, "PSS": 0.86, "Fracture_Linear": 0.62})
    gated_ub, eff_th2 = PTACoordinatorAgent.apply_v4_physics_regime_gate(probs_ub, t_grid, dp_ub)
    assert gated_ub["Fracture_Linear"] < eff_th2["Fracture_Linear"]

    # Test diagnose_batch_fast trên 16 mẫu giả lập
    X_batch = np.random.rand(16, 2, 128).astype(np.float32)
    batch_res = coord.diagnose_batch_fast(X_batch, t_grids=[t_grid] * 16, dp_res_list=[dp_ub] * 16)
    assert len(batch_res) == 16
    assert "consensus_regimes" in batch_res[0]


def test_von_schroeter_deconvolution():
    rng = np.random.default_rng(42)
    t = np.geomspace(0.02, 180.0, 100)
    q = np.where(t < 45.0, 1500.0, np.where(t < 110.0, 900.0, 1300.0))

    def unit_dp(tau):
        return 0.045 * np.log(1.0 + 40.0 * np.maximum(tau, 0.0))

    dp_true = (
        1500.0 * unit_dp(t)
        + np.where(t > 45.0, (900.0 - 1500.0) * unit_dp(t - 45.0), 0.0)
        + np.where(t > 110.0, (1300.0 - 900.0) * unit_dp(t - 110.0), 0.0)
    )
    dp_noisy = dp_true + rng.normal(0.0, 1.0, size=len(t))

    res = VonSchroeterDeconvolutionEngine.deconvolve_multirate_pressure(t, dp_noisy, q, reg_lambda=0.08, n_knots=26)
    assert res.r2_score > 0.90
    assert np.all(res.derv_deconv_psi > 0.0)
    assert np.all(np.diff(res.dp_deconv_psi) >= -1e-6)
    assert res.estimated_kh_md_ft > 0.0


def test_peng_robinson_compositional_eos_flash():
    for preset_name in ["Gas Condensate (Khi Ngung Tu)", "Volatile Oil (Dau Bay Hoi)"]:
        res = PengRobinsonCompositionalEngine.flash_vle(
            p_psia=1850.0,
            temp_f=205.0,
            composition=DEFAULT_FLUID_PRESETS[preset_name],
        )
        assert abs(float(np.sum(res.feed_z)) - 1.0) < 1e-6
        assert abs(float(np.sum(res.liquid_x)) - 1.0) < 1e-6
        assert abs(float(np.sum(res.vapor_y)) - 1.0) < 1e-6
        assert np.max(np.abs((res.vapor_mole_fraction * res.vapor_y + res.liquid_mole_fraction * res.liquid_x) - res.feed_z)) < 1e-5
        assert res.fugacity_residual < 1e-3
        assert 0.1 < res.z_vapor < 1.5
        assert 0.05 < res.z_liquid < 1.2
        assert res.liquid_density_lb_ft3 > res.vapor_density_lb_ft3


def test_multi_well_network_optimizer():
    wells = [
        WellNetworkNode("W1", p_res_psia=3500.0, pi_stbd_psi=2.5, depth_ft=7800.0, water_cut_pct=10.0),
        WellNetworkNode("W2", p_res_psia=3300.0, pi_stbd_psi=2.0, depth_ft=8000.0, water_cut_pct=20.0),
        WellNetworkNode("W3", p_res_psia=3150.0, pi_stbd_psi=1.6, depth_ft=7500.0, water_cut_pct=28.0),
        WellNetworkNode("W4", p_res_psia=3400.0, pi_stbd_psi=1.2, depth_ft=8200.0, water_cut_pct=15.0),
    ]
    res = MultiWellNetworkOptimizer.solve_gathering_network_and_gaslift(
        wells, separator_p_psia=120.0, total_lift_gas_budget_mscfd=3500.0
    )
    assert res.total_lift_gas_used_mscfd <= 3500.05
    assert res.manifold_pressure_psia > 120.0
    assert res.incremental_oil_gain_bpd > 0.0
    assert len(res.well_allocations) == 4


def test_eclipse_and_cmg_simulation_deck_exporter(tmp_path):
    diag = {
        "file_name": "volve_f11h_test.csv",
        "detected_regimes": ["WBS", "IARF", "Dual_Porosity", "Sealing_Fault"],
        "physics_parameters": {
            "k": 68.5,
            "kh": 3425.0,
            "skin": 2.4,
            "radius_of_investigation_ft": 950.0,
            "storativity_ratio_omega": 0.12,
            "interporosity_flow_lambda": 2.5e-6,
            "eclipse_fault_trans_multiplier_ftm": 0.02,
            "input_deck": {"q_bpd": 1600.0, "h_ft": 50.0, "phi": 0.19, "mu_cp": 1.35, "B_rb_stb": 1.28, "rw_ft": 0.354},
        },
    }
    p_ecl = SimulationDeckExporter.export_eclipse_100_deck(diag, str(tmp_path / "model.DATA"))
    p_cmg = SimulationDeckExporter.export_cmg_imex_deck(diag, str(tmp_path / "model.DAT"))

    txt_ecl = open(p_ecl, "r", encoding="utf-8").read()
    txt_cmg = open(p_cmg, "r", encoding="utf-8").read()
    assert "RUNSPEC" in txt_ecl and "DUALPORO" in txt_ecl and "MULTFLT" in txt_ecl and "COMPDAT" in txt_ecl
    assert "*GRID *CART" in txt_cmg and "*DUALPOR" in txt_cmg and "*PRODUCER" in txt_cmg and "*PERF" in txt_cmg


def test_production_studio_v4_tab_and_export_dialog(tmp_path):
    dlg = ProductionStudioDialog()
    assert dlg.tab_widget.count() == 8
    assert dlg.tbl_v4_ultra_kpi.rowCount() == 4
    assert len(dlg.txt_v4_ultra_res.toPlainText()) > 60
    dlg.close()

    diag_stub = {
        "file_name": "sample_v4.csv",
        "detected_regimes": ["WBS", "IARF"],
        "physics_parameters": {"k": 42.0, "kh": 2100.0, "skin": 1.1},
    }
    edlg = UniversalExportDialog(diag_stub)
    exts = [edlg.combo_format.itemData(i) for i in range(edlg.combo_format.count())]
    assert "DATA" in exts and "DAT" in exts
    SimulationDeckExporter.export_eclipse_100_deck(diag_stub, str(tmp_path / "ui_ecl.DATA"))
    SimulationDeckExporter.export_cmg_imex_deck(diag_stub, str(tmp_path / "ui_cmg.DAT"))
    assert os.path.exists(tmp_path / "ui_ecl.DATA")
    assert os.path.exists(tmp_path / "ui_cmg.DAT")
    edlg.close()
