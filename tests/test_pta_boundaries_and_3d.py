"""
Phase 5 Physics Benchmark & End-to-End 3D / Intent Verification Suite:
1. Single sealing fault late-time derivative doubling (2x IARF).
2. Parallel faults (channel) late-time +1/2 slope linear flow.
3. Intersecting faults (90 deg -> 4x, 60 deg -> 6x) & U-shaped 3-faults (~2x channel).
4. Constant pressure boundary (linear & circular) sharp late-time derivative drop.
5. Closed circular & rectangular reservoir late-time unit-slope (+1) PSS.
6. Dual-porosity Warren-Root PSS / Kazemi transient dip, ICVF (+1/2), FCVF (+1/4),
   partial penetration (-1/2), and radial composite (0.5 * M).
7. End-to-end raw CSV (incl. multi-rate deconvolution) -> AutoPTAIdentifier JSON
   -> lazy 3D scene spec -> glTF 2.0 + WebGL HTML + offscreen PyQt6 PNG snapshot.
8. VN/EN 3D chat intent router (positive hits + negative `.DATA`/export exclusions).
9. Lazy-import & 4-layer UI separation (no PyQt6 inside `core/`, no eager 3D import).
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from core.physics.pta_analytical_models import PTAAnalyticalSolver
from core.pipeline.auto_pta_identifier import AutoPTAIdentifier
from core.pipeline.chat_intent_router import detect_3d_reservoir_intent
from core.pipeline.synthetic_hierarchy_generator import generate_hierarchical_sample

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _log_slope(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    lt = np.log10(np.maximum(t, 1e-12))
    ly = np.log10(np.maximum(y, 1e-12))
    return np.gradient(ly, lt)


def test_single_sealing_fault_doubles_derivative():
    t_D = np.geomspace(1e1, 1e8, 80)
    res_inf = PTAAnalyticalSolver.solve_dimensionless(t_D, boundary_model="infinite", params={"C_D": 0.0, "skin": 0.0})
    res_flt = PTAAnalyticalSolver.solve_dimensionless(
        t_D, boundary_model="single_sealing_fault", params={"C_D": 0.0, "skin": 0.0, "L_1D": 100.0}
    )
    assert 0.48 <= float(res_inf["dp_D"][-5]) <= 0.52
    ratio = float(res_flt["dp_D"][-5] / res_inf["dp_D"][-5])
    assert 1.95 <= ratio <= 2.05, f"Expected ~2.0x late derivative for 1 sealing fault, got {ratio:.3f}"


def test_parallel_faults_channel_half_slope():
    t_D = np.geomspace(1e1, 1e9, 90)
    res = PTAAnalyticalSolver.solve_dimensionless(
        t_D, boundary_model="parallel_faults_channel", params={"C_D": 0.0, "skin": 0.0, "L_1D": 80.0, "L_2D": 120.0}
    )
    late_sl = float(np.median(_log_slope(t_D, res["dp_D"])[-12:-3]))
    assert 0.45 <= late_sl <= 0.55, f"Expected ~0.50 late slope for channel, got {late_sl:.3f}"


def test_intersecting_faults_and_u_shaped_channel():
    t_D = np.geomspace(1e1, 1e9, 90)
    r90 = PTAAnalyticalSolver.solve_dimensionless(
        t_D,
        boundary_model="intersecting_faults",
        params={"C_D": 0.0, "skin": 0.0, "L_1D": 60.0, "L_2D": 60.0, "theta_deg": 90.0},
    )
    r60 = PTAAnalyticalSolver.solve_dimensionless(
        t_D,
        boundary_model="intersecting_faults",
        params={"C_D": 0.0, "skin": 0.0, "L_1D": 60.0, "L_2D": 60.0, "theta_deg": 60.0},
    )
    assert 3.85 <= float(r90["dp_D"][-5] / 0.5) <= 4.15
    assert 5.75 <= float(r60["dp_D"][-5] / 0.5) <= 6.25

    r_ch = PTAAnalyticalSolver.solve_dimensionless(
        t_D, boundary_model="parallel_faults_channel", params={"C_D": 0.0, "skin": 0.0, "L_1D": 60.0, "L_2D": 60.0}
    )
    r_u = PTAAnalyticalSolver.solve_dimensionless(
        t_D,
        boundary_model="u_shaped_3_faults",
        params={"C_D": 0.0, "skin": 0.0, "L_1D": 60.0, "L_2D": 60.0, "L_3D": 100.0},
    )
    ratio_u = float(r_u["dp_D"][-5] / r_ch["dp_D"][-5])
    assert 1.85 <= ratio_u <= 2.15, f"Expected U-shaped channel ~2.0x infinite channel, got {ratio_u:.3f}"


def test_constant_pressure_boundary_sharp_drop():
    t_D = np.geomspace(1e1, 1e8, 80)
    r_lin = PTAAnalyticalSolver.solve_dimensionless(
        t_D, boundary_model="linear_constant_pressure", params={"C_D": 0.0, "skin": 0.0, "L_1D": 80.0}
    )
    r_circ = PTAAnalyticalSolver.solve_dimensionless(
        t_D, boundary_model="circular_constant_pressure", params={"C_D": 0.0, "skin": 0.0, "r_eD": 400.0}
    )
    assert 0.0 < float(r_lin["dp_D"][-5]) < 0.05
    assert 0.0 < float(r_circ["dp_D"][-5]) < 0.12


def test_closed_reservoir_pss_unit_slope():
    t_D = np.geomspace(1e2, 1e8, 80)
    r_circ = PTAAnalyticalSolver.solve_dimensionless(
        t_D, boundary_model="closed_circular", params={"C_D": 0.0, "skin": 0.0, "r_eD": 300.0}
    )
    r_rect = PTAAnalyticalSolver.solve_dimensionless(
        t_D, boundary_model="closed_rectangular", params={"C_D": 0.0, "skin": 0.0, "X_eD": 600.0, "Y_eD": 500.0}
    )
    sl_c = float(np.median(_log_slope(t_D, r_circ["dp_D"])[-12:-4]))
    sl_r = float(np.median(_log_slope(t_D, r_rect["dp_D"])[-12:-4]))
    assert 0.90 <= sl_c <= 1.12, f"Expected PSS unit slope (circ), got {sl_c:.3f}"
    assert 0.90 <= sl_r <= 1.15, f"Expected PSS unit slope (rect), got {sl_r:.3f}"


def test_dual_porosity_and_fracture_well_models():
    t_D = np.geomspace(1e-2, 1e8, 96)
    dp_pss = PTAAnalyticalSolver.solve_dimensionless(
        t_D, reservoir_model="dual_porosity_pss", params={"C_D": 0.0, "skin": 0.0, "omega": 0.02, "lambda_": 1e-5}
    )
    dp_tr = PTAAnalyticalSolver.solve_dimensionless(
        t_D, reservoir_model="dual_porosity_transient", params={"C_D": 0.0, "skin": 0.0, "omega": 0.02, "lambda_": 1e-5}
    )
    assert float(np.min(dp_pss["dp_D"][10:-10])) < 0.25
    assert float(np.min(dp_tr["dp_D"][10:-10])) < 0.35

    t_f = np.geomspace(1e-3, 1e5, 80)
    icvf = PTAAnalyticalSolver.solve_dimensionless(t_f, well_model="icvf", params={"C_D": 0.0, "skin": 0.0, "x_fD": 100.0})
    fcvf = PTAAnalyticalSolver.solve_dimensionless(
        t_f, well_model="fcvf", params={"C_D": 0.0, "skin": 0.0, "x_fD": 100.0, "F_CD": 0.5}
    )
    icvf_sl = float(np.median(_log_slope(t_f, icvf["dp_D"])[5:18]))
    fcvf_sl = float(np.median(_log_slope(t_f, fcvf["dp_D"])[5:18]))
    assert 0.42 <= icvf_sl <= 0.58, f"Expected ICVF early 1/2 slope, got {icvf_sl:.3f}"
    assert 0.18 <= fcvf_sl <= 0.34, f"Expected FCVF early 1/4 slope, got {fcvf_sl:.3f}"

    pp = PTAAnalyticalSolver.solve_dimensionless(
        t_D, well_model="partial_penetration", params={"C_D": 0.0, "skin": 0.0, "b": 0.25, "h_D": 300.0}
    )
    assert float(np.min(_log_slope(t_D, pp["dp_D"])[8:55])) < -0.25

    rc = PTAAnalyticalSolver.solve_dimensionless(
        t_D, reservoir_model="radial_composite", params={"C_D": 0.0, "skin": 0.0, "M": 3.0, "eta_r": 1.0, "r_cD": 120.0}
    )
    assert 1.40 <= float(rc["dp_D"][-5]) <= 1.60

    # Hierarchical generator sanity
    p_d, dp_d, lbl = generate_hierarchical_sample(t_D, seed=123)
    assert len(p_d) == len(t_D) and len(dp_d) == len(t_D) and lbl["regimes_8"].shape == (8,)


def test_end_to_end_csv_to_auto_pta_to_3d_gltf_html_and_dialog(tmp_path):
    t_hr = np.geomspace(0.02, 240.0, 48)
    sim = PTAAnalyticalSolver.solve_dimensional(
        t_hr,
        well_model="vertical_radial",
        reservoir_model="homogeneous",
        boundary_model="single_sealing_fault",
        k_md=50.0,
        h_ft=50.0,
        q_bpd=1000.0,
        B=1.2,
        mu_cp=1.0,
        phi=0.2,
        ct_psi_inv=1.2e-5,
        rw_ft=0.35,
        C_bbl_psi=0.01,
        skin=1.5,
        Pi_psia=3500.0,
        extra_params={"L1_ft": 250.0},
        test_type="drawdown",
    )
    rate = np.where(t_hr < 45.0, 1000.0, 500.0)
    csv_path = tmp_path / "synthetic_fault_multirate.csv"
    lines = ["time,pressure,rate"]
    for ti, pi, ri in zip(t_hr, 3500.0 - sim["dp_psi"], rate):
        lines.append(f"{ti:.6f},{pi:.4f},{ri:.1f}")
    csv_path.write_text("\n".join(lines), encoding="utf-8")

    ident = AutoPTAIdentifier()
    out = ident.identify(
        str(csv_path),
        pvt_rock_overrides={"q_bpd": 1000.0, "B_rb_stb": 1.2, "mu_cp": 1.0, "h_ft": 50.0, "phi": 0.2, "ct_psi_inv": 1.2e-5, "rw_ft": 0.35, "Pi_psia": 3500.0},
        enable_deconvolution=True,
        fast_mode=True,
    )
    assert out["period_info"]["period_type"] == "multi_rate"
    assert out["deconvolution"]["executed"] is True
    assert out["parameters"]["kh_md_ft"] > 0
    assert out["fit_quality"]["r2"] > 0.50

    from core.modeling3d.reservoir_3d_builder import (
        build_reservoir_3d_scene,
        export_scene_to_gltf,
        render_threejs_webgl_html,
    )

    scene = build_reservoir_3d_scene(out)
    assert scene["schema_version"] == "1.0.0"
    assert len(scene["pressure_field"]["mid_z_frames_psia"]) == 12

    gltf_path = tmp_path / "reservoir.gltf"
    export_scene_to_gltf(scene, str(gltf_path))
    gltf = json.loads(gltf_path.read_text(encoding="utf-8"))
    assert gltf["asset"]["version"] == "2.0" and len(gltf["meshes"]) >= 3

    html = render_threejs_webgl_html(scene)
    assert "SCENE_SPEC" in html and "canvas3d" in html and "btnPng" in html

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt6.QtWidgets import QApplication
    from src.ui.reservoir_3d_viewer import Reservoir3DViewerDialog

    app = QApplication.instance() or QApplication([])
    assert app is not None
    dlg = Reservoir3DViewerDialog(out)
    dlg.show()
    png_path = tmp_path / "reservoir_3d.png"
    assert dlg.save_snapshot_png(str(png_path)) is True
    assert png_path.stat().st_size > 2000
    dlg.close()


def test_chat_intent_router_vn_en_and_no_false_positives():
    r1 = detect_3d_reservoir_intent("vẽ mô hình 3D của vỉa từ trên xuống")
    assert r1["matched"] is True and r1["camera_preset"] == "top"

    r2 = detect_3d_reservoir_intent("hiển thị đứt gãy 3D mặt cắt ngang")
    assert r2["matched"] is True and r2["highlight_layer"] == "faults" and r2["camera_preset"] == "section"

    r3 = detect_3d_reservoir_intent("show 3D reservoir fractures")
    assert r3["matched"] is True and r3["highlight_layer"] == "fractures"

    # Must NOT false-positive on .DATA deck exports or negations
    assert detect_3d_reservoir_intent("Xuất file Eclipse .DATA cho mô phỏng 3D")["matched"] is False
    assert detect_3d_reservoir_intent("không cần 3D, chỉ xuất excel")["matched"] is False
    assert detect_3d_reservoir_intent("Giải thích diễn biến đạo hàm Bourdet")["matched"] is False


def test_3d_modules_are_strictly_lazy_and_core_has_no_pyqt6():
    # Static check: no PyQt6 import anywhere inside core/
    for py_file in (PROJECT_ROOT / "core").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("PyQt"), f"Forbidden PyQt import in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("PyQt"), f"Forbidden PyQt import in {py_file}"

    # Runtime check in fresh process: importing gemma_chat_dock must NOT eagerly import 3D modules
    code = (
        "import os, sys; os.environ['QT_QPA_PLATFORM']='offscreen'; "
        "import src.ui.gemma_chat_dock; "
        "assert 'core.modeling3d.reservoir_3d_builder' not in sys.modules; "
        "assert 'src.ui.reservoir_3d_viewer' not in sys.modules; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy check failed: {proc.stderr}"


def test_gemma_dock_3d_signal_and_prompt_context():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt6.QtWidgets import QApplication
    from src.agents.gemma_copilot_agent import GemmaServerManager, build_pta_system_prompt
    from src.ui.gemma_chat_dock import QUICK_PROMPTS, GemmaChatDock

    app = QApplication.instance() or QApplication([])
    assert app is not None

    prompt = build_pta_system_prompt(
        {
            "file_name": "well_test_fault.csv",
            "dominant_regime": "Sealing_Fault",
            "auto_pta_hierarchy": {
                "best_model": {"well_model": "vertical_radial", "reservoir_model": "homogeneous", "boundary_model": "single_sealing_fault"},
                "well_model": {"type": "vertical_radial", "confidence": 0.9},
                "reservoir_model": {"type": "homogeneous", "confidence": 0.85},
                "boundary_model": {"type": "single_sealing_fault", "confidence": 0.88},
                "parameters": {"L1_ft": 240.0, "drainage_radius_re_ft": 800.0},
                "fit_quality": {"r2": 0.998, "log_rmse": 0.012, "bic": -120.5},
            },
        }
    )
    assert "PHÂN CẤP MÔ HÌNH GIẾNG - VỈA - GIỚI HẠN ĐỊA CHẤT" in prompt
    assert "TUYỆT ĐỐI KHÔNG sao chép hay lặp lại" in prompt

    mgr = GemmaServerManager(engine_dir=str(PROJECT_ROOT / "__nonexistent_llm_engine__"))
    dock = GemmaChatDock(server_manager=mgr)
    assert [b.text() for b in dock.quick_prompt_buttons] == QUICK_PROMPTS

    received = []
    dock.request_3d_view_signal.connect(lambda payload: received.append(payload))
    dock.send_prompt("vẽ mô hình 3D của vỉa")
    assert len(received) == 1 and received[0]["matched"] is True
    dock.close()


def test_colab_03_hierarchical_notebook_valid():
    import nbformat

    nb_path = PROJECT_ROOT / "notebooks" / "Colab_03_Full_Boundary_Hierarchical_PTA_Training.ipynb"
    assert nb_path.is_file(), f"Missing {nb_path}"
    nb = nbformat.read(str(nb_path), as_version=4)
    nbformat.validate(nb)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 5
    for idx, cell in enumerate(code_cells):
        ast.parse(cell.source, filename=f"Colab_03:code_cell_{idx}")


def test_petrel_corner_point_grid_and_viewer_modes(tmp_path):
    import time
    from core.modeling3d.reservoir_3d_builder import (
        build_reservoir_3d_scene,
        export_scene_to_gltf,
        render_threejs_webgl_html,
    )

    spec = {
        "source_name": "petrel_demo_fault",
        "best_model": {
            "well_model": "icvf",
            "reservoir_model": "dual_porosity_pss",
            "boundary_model": "single_sealing_fault",
        },
        "parameters": {
            "k_md": 55.0,
            "kh_md_ft": 2750.0,
            "skin": -1.8,
            "Pi_psia": 3600.0,
            "xf_ft": 180.0,
            "L1_ft": 260.0,
            "re_ft": 920.0,
            "omega": 0.04,
            "lambda_": 1e-6,
        },
        "pvt_rock_used": {
            "h_ft": 55.0,
            "q_bpd": 1200.0,
            "B_rb_stb": 1.25,
            "mu_cp": 1.1,
            "phi": 0.19,
            "ct_psi_inv": 1.2e-5,
            "rw_ft": 0.354,
        },
    }

    t0 = time.perf_counter()
    sc_std = build_reservoir_3d_scene(spec)
    dt_std = time.perf_counter() - t0
    assert dt_std < 3.0, f"Scene build too slow: {dt_std:.3f}s"

    pg = sc_std["petrel_grid"]
    assert pg["grid_shape"] == [36, 36, 8]
    z_nodes = np.asarray(pg["z_nodes"], dtype=np.float32)
    assert z_nodes.shape == (37, 37, 9)
    assert float(np.ptp(z_nodes[:, :, 0])) > 1.0  # anticline + dip + fault throw relief
    for k in ("permeability_md", "porosity_frac", "saturation_oil", "pressure_4d_psia"):
        assert k in pg["properties"]

    # Quality preset "fine" -> (46, 46, 10)
    sc_fine = build_reservoir_3d_scene(spec, quality="fine")
    assert sc_fine["petrel_grid"]["grid_shape"] == [46, 46, 10]

    # glTF 2.0 includes COLOR_0 vertex colors for Petrel mesh
    gltf_p = tmp_path / "petrel.gltf"
    export_scene_to_gltf(sc_std, str(gltf_p))
    gltf = json.loads(gltf_p.read_text(encoding="utf-8"))
    assert gltf["asset"]["version"] == "2.0"
    assert any("COLOR_0" in prim["attributes"] for m in gltf["meshes"] for prim in m["primitives"])

    # Offline GPU WebGL HTML5 contains WebGL shader & Petrel controls
    html = render_threejs_webgl_html(sc_std)
    assert "webgl" in html and "selCutaway" in html and "selProperty" in html and "BabyLeeSiniuchi" in html

    # Verify all Petrel cutaway & property modes render cleanly offscreen
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt6.QtWidgets import QApplication
    from src.ui.reservoir_3d_viewer import Reservoir3DViewerDialog

    app = QApplication.instance() or QApplication([])
    assert app is not None
    dlg = Reservoir3DViewerDialog(spec)
    dlg.show()
    for cutaway in ("chair", "box", "fence"):
        dlg.canvas.cutaway_mode = cutaway
        for prop in ("pressure", "drawdown", "permeability", "porosity", "saturation"):
            dlg.canvas.property_mode = prop
            dlg.canvas.repaint()
    png_p = tmp_path / "petrel_chair_perm.png"
    dlg.canvas.cutaway_mode = "chair"
    dlg.canvas.property_mode = "permeability"
    assert dlg.save_snapshot_png(str(png_p)) is True
    assert png_p.stat().st_size > 5000
    dlg.close()


def test_hierarchical_pta_net_cpu_fallback_when_device_count_zero(monkeypatch):
    import torch
    from core.models.hierarchical_pta_net import clear_hierarchical_cache
    from core.pipeline.auto_pta_identifier import AutoPTAIdentifier

    clear_hierarchical_cache()
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    try:
        ident = AutoPTAIdentifier()
        sample = PROJECT_ROOT / "demo_samples" / "ANALYTICAL_DEMO_iarf_wbs_skin.csv"
        res = ident.identify(str(sample))
        nhp = res.get("neural_hierarchy_predictions")
        assert nhp and isinstance(nhp, dict), "Missing neural_hierarchy_predictions on CPU fallback"
        assert nhp.get("device") == "cpu"
        assert "boundary_model" in nhp and "well_model" in nhp and "reservoir_model" in nhp
    finally:
        clear_hierarchical_cache()
