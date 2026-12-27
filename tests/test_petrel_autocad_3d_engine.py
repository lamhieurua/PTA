"""
Automated Geometry, Shader, Physics, Viewport & Intent Tests for the Petrel x AutoCAD 3D Engine (Phase 3E).
Pure headless tests (QT_QPA_PLATFORM=offscreen) — fast, deterministic, zero network dependency.
"""

from __future__ import annotations

import ast
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ALL_BOUNDARY_SPECS = (
    ("single_sealing_fault", "vertical_radial", "homogeneous"),
    ("intersecting_faults", "fcvf", "dual_porosity_pss"),
    ("parallel_faults_channel", "icvf", "homogeneous"),
    ("circular_constant_pressure", "vertical_radial", "homogeneous"),
    ("closed_circular", "horizontal_well", "radial_composite"),
    ("closed_rectangular", "partial_penetration", "homogeneous"),
)


def _make_spec(boundary: str, well: str = "vertical_radial", res: str = "homogeneous") -> dict:
    return {
        "best_model": {
            "well_model": well,
            "reservoir_model": res,
            "boundary_model": boundary,
        },
        "parameters": {
            "k_md": 18.0,
            "kh_md_ft": 1080.0,
            "skin": -1.5 if well in ("icvf", "fcvf") else 1.2,
            "Pi_psia": 3800.0,
            "xf_ft": 200.0,
            "F_CD": 4.0,
            "omega": 0.05,
            "lambda_": 2e-6,
            "L1_ft": 320.0,
            "L2_ft": 360.0,
            "L3_ft": 520.0,
            "theta_deg": 60.0,
            "Xe_ft": 1200.0,
            "Ye_ft": 950.0,
            "re_ft": 900.0,
            "radius_of_investigation_ft": 850.0,
        },
        "pvt_rock_used": {
            "h_ft": 60.0,
            "q_bpd": 1200.0,
            "B_rb_stb": 1.22,
            "mu_cp": 1.0,
            "phi": 0.18,
            "ct_psi_inv": 1.2e-5,
            "rw_ft": 0.354,
            "Pi_psia": 3800.0,
        },
    }


@pytest.mark.parametrize("boundary,well,res", ALL_BOUNDARY_SPECS)
def test_corner_point_lgr_finite_unit_normals_and_uvs(boundary: str, well: str, res: str):
    from core.modeling3d.mesh_builder import ReservoirMeshBuilder

    spec = _make_spec(boundary, well, res)
    mesh = ReservoirMeshBuilder.build_corner_point_mesh(spec, quality="high", use_lgr=True)
    assert mesh.shape == (120, 120, 24)
    assert np.all(np.isfinite(mesh.z_nodes))
    assert np.all(np.isfinite(mesh.permeability_md))

    # Horizon topography must NOT be completely flat
    z_top = mesh.z_nodes[:, :, 0]
    assert float(np.max(z_top) - np.min(z_top)) > 0.5

    vb = ReservoirMeshBuilder.extract_exposed_quad_faces(mesh, mesh.permeability_md, cutaway_mode="chair")
    assert vb.ndim == 2 and vb.shape[1] == 10 and vb.shape[0] > 1000
    assert np.all(np.isfinite(vb))

    norms = np.linalg.norm(vb[:, 3:6], axis=1)
    assert float(np.max(np.abs(norms - 1.0))) < 1e-4
    assert float(np.min(vb[:, 6:8])) >= -1e-6 and float(np.max(vb[:, 6:8])) <= 1.0 + 1e-6


def test_lgr_refinement_and_ultra_200x200x40():
    from core.modeling3d.mesh_builder import ReservoirMeshBuilder, build_lgr_axis

    axis = build_lgr_axis(-1000.0, 1000.0, 60, focus_min=-10.0, focus_max=10.0, lgr_strength=3.0, use_lgr=True)
    dx = np.diff(axis)
    assert np.all(dx > 0.0)
    assert float(np.min(dx)) < float(np.max(dx)) * 0.25  # LGR concentrates cells near focus

    spec = _make_spec("single_sealing_fault", "fcvf", "homogeneous")
    ultra = ReservoirMeshBuilder.build_corner_point_mesh(spec, quality="ultra", use_lgr=True)
    assert ultra.shape == (200, 200, 40)
    vb_u = ReservoirMeshBuilder.extract_exposed_quad_faces(ultra, ultra.permeability_md, cutaway_mode="chair")
    assert vb_u.shape[0] > 50000 and np.all(np.isfinite(vb_u))

    pebi = ReservoirMeshBuilder.build_pebi_voronoi_mesh(_make_spec("intersecting_faults", "fcvf", "dual_porosity_pss"))
    assert pebi["polygon_count_2d"] > 40 and pebi["vertex_buffer"].shape[0] > 500
    assert np.all(np.isfinite(pebi["vertex_buffer"]))


def test_transient_wave_isosurfaces_and_streamlines():
    from core.modeling3d.mesh_builder import ReservoirMeshBuilder
    from core.modeling3d.transient_3d_physics import (
        evaluate_3d_transient_field,
        extract_3d_pressure_isosurfaces,
        trace_3d_fluid_streamlines,
    )

    spec = _make_spec("intersecting_faults", "fcvf", "dual_porosity_pss")
    mesh = ReservoirMeshBuilder.build_corner_point_mesh(spec, quality="standard", use_lgr=True)

    f_early = evaluate_3d_transient_field(mesh, t_hr=1e-3)
    f_late = evaluate_3d_transient_field(mesh, t_hr=1e3)
    assert f_late["dp_max"] > f_early["dp_max"] * 2.0
    assert np.all(np.isfinite(f_late["pressure_psia"]))
    assert len(f_late["histograms"]["pressure"]["counts"]) == 32

    iso = extract_3d_pressure_isosurfaces(mesh, f_late["drawdown_psi"])
    assert iso.ndim == 2 and iso.shape[1] == 10 and iso.shape[0] > 100 and np.all(np.isfinite(iso))

    st = trace_3d_fluid_streamlines(mesh, f_late["vx"], f_late["vy"], f_late["vz"], n_lines=36, n_steps=32)
    assert st["line_count"] >= 10 and st["segment_buffer"].shape[1] == 5 and np.all(np.isfinite(st["segment_buffer"]))
    # Verify streamlines stay inside wedge x bounds
    seg_x = st["segment_buffer"][:, 0]
    assert float(np.min(seg_x)) >= float(mesh.params["x_min"]) - 15.0
    assert float(np.max(seg_x)) <= float(mesh.params["x_max"]) + 15.0


def test_glb_obj_shaders_and_webgl2_exports(tmp_path: Path):
    from core.modeling3d.glsl_shaders import (
        COLORMAP_NAMES,
        RENDER_MODE_NAMES,
        build_subsurface_entity_buffers,
        get_cell_grid_shader_sources,
        get_iso_shell_shader_sources,
        get_solid_entity_shader_sources,
        get_streamline_shader_sources,
    )
    from core.modeling3d.mesh_builder import ReservoirMeshBuilder, export_mesh_to_glb, export_mesh_to_obj
    from core.modeling3d.reservoir_3d_builder import build_reservoir_3d_scene, render_threejs_webgl_html

    assert len(COLORMAP_NAMES) == 6 and len(RENDER_MODE_NAMES) == 4
    for target, tok in (("gl410", "#version 410 core"), ("es300", "#version 300 es")):
        for fn in (get_cell_grid_shader_sources, get_solid_entity_shader_sources, get_iso_shell_shader_sources, get_streamline_shader_sources):
            vs, fs = fn(target)
            assert tok in vs and tok in fs
        _, cell_fs = get_cell_grid_shader_sources(target)
        assert "fwidth(" in cell_fs

    spec = _make_spec("intersecting_faults", "fcvf", "dual_porosity_pss")
    scene = build_reservoir_3d_scene(spec, quality="standard")
    ents = build_subsurface_entity_buffers(scene)
    for k in ("wellbore", "hydraulic_fractures", "dfn", "sealing_faults"):
        assert ents[k].shape[0] > 0 and ents[k].shape[1] == 10 and np.all(np.isfinite(ents[k]))

    mesh = ReservoirMeshBuilder.build_corner_point_mesh(scene, quality="standard")
    vb = ReservoirMeshBuilder.extract_exposed_quad_faces(mesh, mesh.permeability_md)
    glb_path = tmp_path / "test_mesh.glb"
    obj_path = tmp_path / "test_mesh.obj"
    export_mesh_to_glb(vb, str(glb_path))
    export_mesh_to_obj(vb, str(obj_path), as_quads=True)
    raw = glb_path.read_bytes()
    magic, version, total_len = struct.unpack("<III", raw[:12])
    assert magic == 0x46546C67 and version == 2 and total_len == len(raw)
    obj_txt = obj_path.read_text(encoding="utf-8")
    assert "f " in obj_txt and "BabyLeeSiniuchi" in obj_txt

    html = render_threejs_webgl_html(scene)
    for tok in ("SCENE_SPEC", "canvas3d", "btnPng", "webgl2", "disposeGLResources", "BabyLeeSiniuchi"):
        assert tok in html


def test_dialog_quad_view_scene_tree_and_ruler_z_scale_invariance(tmp_path: Path):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt6.QtWidgets import QApplication
    from src.ui.reservoir_3d_viewer import Reservoir3DViewerDialog

    app = QApplication.instance() or QApplication([])
    assert app is not None
    dlg = Reservoir3DViewerDialog(_make_spec("single_sealing_fault", "fcvf", "homogeneous"), viewport_layout=4)
    dlg.show()

    assert dlg.tree_scene_layers.topLevelItemCount() == 10
    assert dlg.canvas.viewport_layout == 4
    assert dlg.cmb_colormap.count() == 6
    assert dlg.cmb_render_mode.count() == 4
    assert dlg.cmb_quality.count() == 4

    # CAD 2-Point Distance/Angle Ruler MUST be invariant to visual Z-Scale exaggeration
    dlg.canvas.z_exag_mult = 1.0
    m1 = dlg.canvas.set_ruler_points((0.0, 0.0, 0.0), (300.0, 400.0, 50.0))
    dlg.canvas.z_exag_mult = 10.0
    m2 = dlg.canvas.set_ruler_points((0.0, 0.0, 0.0), (300.0, 400.0, 50.0))
    assert abs(m1["distance"] - m2["distance"]) < 1e-6
    assert abs(m1["dip_deg"] - m2["dip_deg"]) < 1e-6
    assert abs(m1["azimuth_deg"] - m2["azimuth_deg"]) < 1e-6

    png = tmp_path / "quad_offscreen.png"
    assert dlg.save_snapshot_png(str(png)) is True and png.stat().st_size > 2000
    dlg.close()


def test_chat_intent_router_phase3e_and_zero_pyqt_in_core():
    from core.pipeline.chat_intent_router import detect_3d_reservoir_intent

    r_petrel = detect_3d_reservoir_intent("vẽ mô hình 3D kiểu Petrel chi tiết")
    assert r_petrel["matched"] is True and r_petrel["grid_mode"] == "lgr" and r_petrel["quality"] == "high"

    r_pebi = detect_3d_reservoir_intent("mở lưới PEBI Voronoi 3D")
    assert r_pebi["matched"] is True and r_pebi["grid_mode"] == "pebi"

    r_quad = detect_3d_reservoir_intent("hiển thị khung nhìn 4 cửa sổ CAD 3D")
    assert r_quad["matched"] is True and r_quad["viewport_layout"] == 4

    r_cut = detect_3d_reservoir_intent("cắt mặt cắt qua đứt gãy")
    assert r_cut["matched"] is True and r_cut["enable_cross_section"] is True and r_cut["highlight_layer"] == "faults"

    r_stream = detect_3d_reservoir_intent("hiển thị streamline đường dòng 3D")
    assert r_stream["matched"] is True and r_stream["highlight_layer"] == "streamlines"

    r_iso = detect_3d_reservoir_intent("mở mặt đẳng áp iso-surface 3D")
    assert r_iso["matched"] is True and r_iso["highlight_layer"] == "iso_surfaces"

    # Negatives must stay False
    for neg in (
        "Xuất file Eclipse .DATA cho mô phỏng 3D",
        "export Petrel .DATA deck",
        "không cần 3D, chỉ xuất excel",
        "Giải thích diễn biến đạo hàm Bourdet",
    ):
        assert detect_3d_reservoir_intent(neg)["matched"] is False, f"False positive on: {neg}"

    # Pure core layer invariant
    for py_file in (PROJECT_ROOT / "core" / "modeling3d").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("PyQt"), f"Forbidden PyQt import in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("PyQt"), f"Forbidden PyQt import in {py_file}"

    # Lazy-load check in isolated process
    code = (
        "import os, sys; os.environ['QT_QPA_PLATFORM']='offscreen'; "
        "import src.ui.gemma_chat_dock; "
        "assert 'core.modeling3d.mesh_builder' not in sys.modules; "
        "assert 'src.ui.reservoir_3d_viewer' not in sys.modules; "
        "print('LAZY_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and "LAZY_OK" in proc.stdout, proc.stderr
