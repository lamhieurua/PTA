"""
Workstation-Grade Petrel x AutoCAD 3D Reservoir Viewer (PyQt6 — Layer 4, Phase 3D).
Strictly lazy-loaded ONLY when toggled by the user or invoked via Gemma Chat.

Dual-Backend Architecture:
1. Hardware GPU Backend (`_ReservoirGLViewport`): OpenGL 4.1 Core (`#version 410 core`) on
   `QOpenGLWidget` with 4x MSAA, `fwidth()` razor-sharp anti-aliased quad/PEBI gridlines,
   6 GPU scientific colormaps, 4 render modes, arbitrary clip plane, Fresnel iso-pressure
   shells, animated Darcy streamlines, aquifer caustics, 1/2/4-pane CAD Quad View, and true
   4K (3840x2160) FBO PNG export. Explicit `cleanup_gl()` deletes all VAOs/VBOs/programs.
2. Headless Software Fallback (`_ReservoirSoftwareCanvas`): Vectorized `QPainter` engine
   used transparently when `QT_QPA_PLATFORM=offscreen` or OpenGL 4.1 Core is unavailable.

All widget styling is centralized in `src/ui/theme.py` (ZERO inline hex `setStyleSheet`).
"""

from __future__ import annotations

import math
import os
import tempfile
import webbrowser
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QMatrix4x4,
    QPainter,
    QPen,
    QPolygonF,
    QSurfaceFormat,
    QVector3D,
    QVector4D,
)
from PyQt6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLFramebufferObject,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLVersionFunctionsFactory,
    QOpenGLVersionProfile,
    QOpenGLVertexArrayObject,
)
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.modeling3d.glsl_shaders import (
    COLORMAP_NAMES,
    RENDER_MODE_NAMES,
    build_subsurface_entity_buffers,
    get_cell_grid_shader_sources,
    get_iso_shell_shader_sources,
    get_solid_entity_shader_sources,
    get_streamline_shader_sources,
)
from core.modeling3d.mesh_builder import (
    WORKSTATION_GRID_PRESETS,
    CornerPointMesh,
    ReservoirMeshBuilder,
    export_mesh_to_glb,
    export_mesh_to_obj,
)
from core.modeling3d.reservoir_3d_builder import (
    build_reservoir_3d_scene,
    export_scene_to_gltf,
    render_threejs_webgl_html,
)
from core.modeling3d.transient_3d_physics import (
    evaluate_3d_transient_field,
    extract_3d_pressure_isosurfaces,
    trace_3d_fluid_streamlines,
)

_GL_FLOAT = 0x1406
_GL_TRIANGLES = 0x0004
_GL_LINES = 0x0001
_GL_DEPTH_TEST = 0x0B71
_GL_BLEND = 0x0BE2
_GL_SCISSOR_TEST = 0x0C11
_GL_COLOR_BUFFER_BIT = 0x4000
_GL_DEPTH_BUFFER_BIT = 0x0100
_GL_SRC_ALPHA = 0x0302
_GL_ONE_MINUS_SRC_ALPHA = 0x0303

SCENE_LAYER_DEFS: Tuple[Tuple[str, str], ...] = (
    ("horizons", "Horizons (Top/Base)"),
    ("grid_mesh", "3D Grid Mesh (LGR / PEBI)"),
    ("wellbore", "Wellbore & Completion"),
    ("hydraulic_fractures", "Hydraulic Fractures (ICVF/FCVF)"),
    ("dfn", "Natural Fractures (DFN)"),
    ("sealing_faults", "Sealing Faults"),
    ("constant_pressure", "Constant Pressure Boundary"),
    ("iso_surfaces", "Pressure Iso-Surfaces"),
    ("streamlines", "3D Fluid Streamlines"),
    ("annotations", "Annotations, Cage & Rulers"),
)

PROPERTY_META: Dict[str, Tuple[str, str]] = {
    "pressure": ("Áp suất P", "psia"),
    "drawdown": ("Suy giảm ΔP", "psi"),
    "permeability": ("Độ thấm k", "mD"),
    "porosity": ("Độ rỗng φ", "v/v"),
    "saturation": ("Bão hòa dầu So", "v/v"),
    "flux": ("Lưu lượng Darcy |v|", "mD·psi/ft·cP"),
}

COLORMAP_LABELS: Tuple[Tuple[str, str], ...] = (
    ("petrel_rainbow", "Petrel Rainbow (E&P)"),
    ("turbo", "Turbo High-Contrast"),
    ("viridis", "Viridis Perceptual"),
    ("magma", "Magma Thermal"),
    ("seismic", "Seismic (Red-White-Blue)"),
    ("perm_log", "Permeability Log-Scale"),
)

RENDER_MODE_LABELS: Tuple[Tuple[str, str], ...] = (
    ("shaded_mesh", "Shaded + Fine Mesh"),
    ("smooth_contoured", "Smooth / Contoured"),
    ("autocad_blueprint", "AutoCAD Blueprint"),
    ("xray_ghosted", "X-Ray / Ghosted Matrix"),
)


def compute_cad_measurement(
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
) -> Dict[str, float]:
    """
    Compute exact unwarped physical 3D CAD distance & orientation between two reservoir points.
    Strictly independent of any visual Z-scale exaggeration.
    """
    dx = float(p1[0] - p0[0])
    dy = float(p1[1] - p0[1])
    dz = float(p1[2] - p0[2])
    horiz = math.hypot(dx, dy)
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    dip_deg = math.degrees(math.atan2(abs(dz), max(horiz, 1e-9))) if dist > 1e-9 else 0.0
    az_deg = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0 if horiz > 1e-9 else 0.0
    return {
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "horizontal": horiz,
        "distance": dist,
        "dip_deg": dip_deg,
        "azimuth_deg": az_deg,
    }


def _sample_colormap_rgb_vec(t: np.ndarray, cmap_name: str) -> np.ndarray:
    """Vectorized 6-colormap LUT returning float32 RGB array (..., 3) in [0, 255]."""
    tc = np.clip(np.asarray(t, dtype=np.float32), 0.0, 1.0)
    if cmap_name == "perm_log":
        tc = np.power(np.maximum(tc, 1e-4), 0.55)
    if cmap_name == "turbo":
        stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
        rs = np.array([48, 40, 164, 251, 122], dtype=np.float32)
        gs = np.array([18, 188, 252, 126, 4], dtype=np.float32)
        bs = np.array([59, 235, 60, 33, 3], dtype=np.float32)
    elif cmap_name == "viridis":
        stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
        rs = np.array([68, 59, 33, 94, 253], dtype=np.float32)
        gs = np.array([1, 82, 145, 201, 231], dtype=np.float32)
        bs = np.array([84, 139, 140, 98, 37], dtype=np.float32)
    elif cmap_name == "magma":
        stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
        rs = np.array([1, 59, 140, 222, 252], dtype=np.float32)
        gs = np.array([0, 15, 41, 73, 253], dtype=np.float32)
        bs = np.array([4, 112, 129, 104, 191], dtype=np.float32)
    elif cmap_name == "seismic":
        stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
        rs = np.array([13, 56, 242, 235, 173], dtype=np.float32)
        gs = np.array([31, 115, 242, 82, 20], dtype=np.float32)
        bs = np.array([166, 235, 245, 61, 31], dtype=np.float32)
    else:
        stops = np.array([0.0, 0.20, 0.45, 0.68, 0.85, 1.0], dtype=np.float32)
        rs = np.array([18, 13, 36, 240, 250, 214], dtype=np.float32)
        gs = np.array([56, 173, 204, 220, 122, 33], dtype=np.float32)
        bs = np.array([199, 240, 92, 31, 20, 46], dtype=np.float32)
    return np.stack(
        [np.interp(tc, stops, rs), np.interp(tc, stops, gs), np.interp(tc, stops, bs)],
        axis=-1,
    ).astype(np.float32)


def _colorbar_stops(cmap_name: str) -> List[Tuple[float, str]]:
    if cmap_name == "turbo":
        return [(0.0, "#7a0403"), (0.25, "#fb7e21"), (0.50, "#a4fc3c"), (0.75, "#28bceb"), (1.0, "#30123b")]
    if cmap_name == "viridis":
        return [(0.0, "#fde725"), (0.25, "#5ec962"), (0.50, "#21918c"), (0.75, "#3b528b"), (1.0, "#440154")]
    if cmap_name == "magma":
        return [(0.0, "#fcfdbf"), (0.25, "#de4968"), (0.50, "#8c2981"), (0.75, "#3b0f70"), (1.0, "#000004")]
    if cmap_name == "seismic":
        return [(0.0, "#ad141f"), (0.25, "#eb523d"), (0.50, "#f2f2f5"), (0.75, "#3873eb"), (1.0, "#0d1fa6")]
    return [(0.0, "#d6212e"), (0.18, "#fa7a14"), (0.38, "#f0dc1f"), (0.60, "#24cc5c"), (0.82, "#0dadf0"), (1.0, "#1238c7")]


def _build_mvp_matrix(
    aspect: float,
    yaw: float,
    pitch: float,
    zoom: float,
    pan_x: float,
    pan_y: float,
    ortho: bool,
) -> QMatrix4x4:
    """Shared Z-up projection-view matrix for both OpenGL 4.1 shaders and HUD projections."""
    proj = QMatrix4x4()
    if ortho:
        half_h = 1.12 / max(zoom, 0.25)
        half_w = half_h * max(aspect, 0.2)
        proj.ortho(-half_w, half_w, -half_h, half_h, -12.0, 12.0)
    else:
        proj.perspective(46.0, max(aspect, 0.2), 0.08, 25.0)
    view = QMatrix4x4()
    view.translate(pan_x * 0.0025, -pan_y * 0.0025, -2.95 / max(zoom, 0.25))
    view.rotate(-math.degrees(math.pi * 0.5 - pitch), 1.0, 0.0, 0.0)
    view.rotate(math.degrees(yaw), 0.0, 0.0, 1.0)
    return proj * view


def _build_cage_lines(mesh: CornerPointMesh) -> np.ndarray:
    """Build 3D coordinate bounding box + ground grid vertex array (N, 10) for SolidEntityShader."""
    p = mesh.params
    xn, xx = float(p["x_min"]), float(p["x_max"])
    yn, yx = float(p["y_min"]), float(p["y_max"])
    zn_min = float(np.min(mesh.z_nodes))
    zn_max = float(np.max(mesh.z_nodes))
    rows: List[List[float]] = []

    def _seg(a, b, r, g, bl, al):
        rows.append([a[0], a[1], a[2], 0.0, 0.0, 1.0, r, g, bl, al])
        rows.append([b[0], b[1], b[2], 0.0, 0.0, 1.0, r, g, bl, al])

    box_edges = [
        ((xn, yn, zn_min), (xx, yn, zn_min)),
        ((xx, yn, zn_min), (xx, yx, zn_min)),
        ((xx, yx, zn_min), (xn, yx, zn_min)),
        ((xn, yx, zn_min), (xn, yn, zn_min)),
        ((xn, yn, zn_max), (xx, yn, zn_max)),
        ((xx, yn, zn_max), (xx, yx, zn_max)),
        ((xx, yx, zn_max), (xn, yx, zn_max)),
        ((xn, yx, zn_max), (xn, yn, zn_max)),
        ((xn, yn, zn_min), (xn, yn, zn_max)),
        ((xx, yn, zn_min), (xx, yn, zn_max)),
        ((xx, yx, zn_min), (xx, yx, zn_max)),
        ((xn, yx, zn_min), (xn, yx, zn_max)),
    ]
    for a, b in box_edges:
        _seg(a, b, 0.45, 0.62, 0.80, 0.55)

    # Subtle AutoCAD ground reference grid under base horizon
    z_ref = zn_min - 0.12 * max(zn_max - zn_min, 10.0)
    for t in np.linspace(0.0, 1.0, 9):
        xv = xn + t * (xx - xn)
        yv = yn + t * (yx - yn)
        _seg((xv, yn, z_ref), (xv, yx, z_ref), 0.22, 0.36, 0.52, 0.28)
        _seg((xn, yv, z_ref), (xx, yv, z_ref), 0.22, 0.36, 0.52, 0.28)

    return np.asarray(rows, dtype=np.float32)


@dataclass
class _ViewportState:
    """Single source of truth shared between OpenGL 4.1, Software fallback, HUD & ViewCube."""

    scene_spec: Dict[str, Any] = field(default_factory=dict)
    mesh: Optional[CornerPointMesh] = None
    pebi: Optional[Dict[str, Any]] = None
    transient: Optional[Dict[str, Any]] = None
    iso_buffer: np.ndarray = field(default_factory=lambda: np.empty((0, 10), dtype=np.float32))
    stream_data: Dict[str, Any] = field(default_factory=lambda: {"segment_buffer": np.empty((0, 5), dtype=np.float32), "polylines": []})
    entities: Dict[str, np.ndarray] = field(default_factory=dict)
    cage_buffer: np.ndarray = field(default_factory=lambda: np.empty((0, 10), dtype=np.float32))
    grid_buffer: np.ndarray = field(default_factory=lambda: np.empty((0, 10), dtype=np.float32))

    # Camera & layout
    yaw: float = 0.74
    pitch: float = 0.50
    zoom: float = 1.0
    pan_x: float = 0.0
    pan_y: float = 0.0
    ortho_mode: bool = False
    viewport_layout: int = 1  # 1 | 2 | 4

    # Modeling controls
    grid_mode: str = "lgr"  # lgr | pebi
    quality: str = "standard"
    property_mode: str = "pressure"
    cutaway_mode: str = "chair"
    colormap_name: str = "petrel_rainbow"
    render_mode_name: str = "shaded_mesh"
    clamp_min: float = 0.0
    clamp_max: float = 1.0
    show_gridlines: bool = True
    show_contours: bool = True
    show_axes_cage: bool = True
    z_exag_mult: float = 1.0
    t_hr: float = 100.0
    anim_time: float = 0.0

    # Dual I/J/K slicers (fractions 0..1)
    i_min_frac: float = 0.0
    i_max_frac: float = 0.58
    j_min_frac: float = 0.0
    j_max_frac: float = 0.58
    k_min_frac: float = 0.0
    k_max_frac: float = 0.58

    # Arbitrary cross-section clip plane
    clip_enabled: bool = False
    clip_azimuth_deg: float = 35.0
    clip_offset_frac: float = 0.0  # -1..1

    # 10 Petrel Scene Tree layers: visible + opacity
    layer_visible: Dict[str, bool] = field(
        default_factory=lambda: {
            "horizons": True,
            "grid_mesh": True,
            "wellbore": True,
            "hydraulic_fractures": True,
            "dfn": True,
            "sealing_faults": True,
            "constant_pressure": True,
            "iso_surfaces": False,
            "streamlines": True,
            "annotations": True,
        }
    )
    layer_opacity: Dict[str, float] = field(
        default_factory=lambda: {k: (0.68 if k == "iso_surfaces" else 1.0) for k, _ in SCENE_LAYER_DEFS}
    )

    # 2-Point CAD Distance & Angle Ruler (stored in TRUE unwarped physical xyz)
    ruler_active: bool = False
    ruler_points_xyz: List[Tuple[float, float, float]] = field(default_factory=list)

    # Scalar range cache
    val_min: float = 0.0
    val_max: float = 3500.0

    def norm_params(self) -> Tuple[float, float, float, float]:
        if self.mesh is not None:
            p = self.mesh.params
            cx = 0.5 * (float(p["x_min"]) + float(p["x_max"]))
            cy = 0.5 * (float(p["y_min"]) + float(p["y_max"]))
            span = max(float(p["x_max"]) - float(p["x_min"]), float(p["y_max"]) - float(p["y_min"]), 200.0)
            z_base = float(p.get("z_exag_auto", 1.0))
            return cx, cy, 1.65 / span, float(np.clip(z_base * float(self.z_exag_mult), 0.5, 25.0))
        return 0.0, 0.0, 1.65 / 800.0, 1.0 * float(self.z_exag_mult)

    def active_scalar_volume(self) -> Tuple[np.ndarray, float, float, str, str]:
        label, unit = PROPERTY_META.get(self.property_mode, ("Áp suất P", "psia"))
        if self.mesh is None or self.transient is None:
            return np.zeros((1, 1, 1), dtype=np.float32), 0.0, 1.0, unit, label
        mode = self.property_mode
        if mode == "pressure":
            vol = self.transient["pressure_psia"]
        elif mode == "drawdown":
            vol = self.transient["drawdown_psi"]
        elif mode == "permeability":
            vol = self.mesh.permeability_md
        elif mode == "porosity":
            vol = self.mesh.porosity_frac
        elif mode == "saturation":
            vol = self.mesh.saturation_oil
        elif mode == "flux":
            vol = self.transient["flux_mag"]
        else:
            vol = self.transient["pressure_psia"]
        act3 = np.broadcast_to(self.mesh.active_2d[:, :, None], vol.shape)
        vals = vol[act3] if np.any(act3) else vol.ravel()
        lo = float(np.min(vals)) if vals.size else 0.0
        hi = float(np.max(vals)) if vals.size else 1.0
        if hi <= lo:
            hi = lo + 1.0
        self.val_min, self.val_max = lo, hi
        return vol, lo, hi, unit, label

    def active_histogram(self) -> List[float]:
        if not self.transient:
            return []
        hmap = self.transient.get("histograms") or {}
        key = "flux" if self.property_mode == "flux" else self.property_mode
        entry = hmap.get(key) or hmap.get("pressure") or {}
        return list(entry.get("counts") or [])

    def viewport_panes(self, width: int, height: int) -> List[Tuple[int, int, int, int, float, float, str]]:
        """Return list of (x, y, w, h, yaw, pitch, label) in Qt top-down coords."""
        if self.viewport_layout == 2:
            hw = width // 2
            return [
                (0, 0, hw, height, self.yaw, self.pitch, "3D ISO"),
                (hw, 0, width - hw, height, 0.0, 1.52, "TOP MAP"),
            ]
        if self.viewport_layout == 4:
            hw = width // 2
            hh = height // 2
            return [
                (0, 0, hw, hh, self.yaw, self.pitch, "3D ISO"),
                (hw, 0, width - hw, hh, 0.0, 1.52, "TOP MAP"),
                (0, hh, hw, height - hh, 0.0, 0.05, "FRONT SECTION"),
                (hw, hh, width - hw, height - hh, math.pi * 0.5, 0.05, "SIDE SECTION"),
            ]
        return [(0, 0, width, height, self.yaw, self.pitch, "")]

    def clip_plane_vec4(self) -> QVector4D:
        ang = math.radians(self.clip_azimuth_deg)
        nx, ny = math.cos(ang), math.sin(ang)
        d = float(self.clip_offset_frac) * 0.90
        return QVector4D(nx, ny, 0.0, d)

    def rebuild_grid_buffer(self) -> None:
        if self.mesh is None:
            self.grid_buffer = np.empty((0, 10), dtype=np.float32)
            return
        if self.grid_mode == "pebi" and self.pebi is not None:
            self.grid_buffer = self.pebi["vertex_buffer"]
            self.active_scalar_volume()
            return
        vol, _, _, _, _ = self.active_scalar_volume()
        nx, ny, nz = self.mesh.shape
        i0 = max(0, min(nx - 1, int(round(nx * self.i_min_frac))))
        i1 = max(i0 + 1, min(nx, int(round(nx * self.i_max_frac))))
        j0 = max(0, min(ny - 1, int(round(ny * self.j_min_frac))))
        j1 = max(j0 + 1, min(ny, int(round(ny * self.j_max_frac))))
        k0 = max(0, min(nz - 1, int(round(nz * self.k_min_frac))))
        k1 = max(k0 + 1, min(nz, int(round(nz * self.k_max_frac))))
        if self.cutaway_mode == "chair":
            # Chair cutaway uses upper cut limits on (i1, j1, k1)
            self.grid_buffer = ReservoirMeshBuilder.extract_exposed_quad_faces(
                self.mesh,
                vol,
                i_range=(0, i1),
                j_range=(0, j1),
                k_range=(0, k1),
                cutaway_mode="chair",
            )
        elif self.cutaway_mode == "fence":
            self.grid_buffer = ReservoirMeshBuilder.extract_exposed_quad_faces(
                self.mesh,
                vol,
                i_range=(i0, i1),
                j_range=(j0, j1),
                k_range=(k0, k1),
                cutaway_mode="fence",
            )
        else:
            self.grid_buffer = ReservoirMeshBuilder.extract_exposed_quad_faces(
                self.mesh,
                vol,
                i_range=(i0, i1),
                j_range=(j0, j1),
                k_range=(k0, k1),
                cutaway_mode="box",
            )


class _ViewCubeWidget(QWidget):
    """Compact clickable AutoCAD 3D ViewCube HUD overlay (top-right)."""

    camera_selected = pyqtSignal(str)

    _CELLS: Tuple[Tuple[str, str], ...] = (
        ("TOP", "top"),
        ("ISO", "iso"),
        ("FRT", "front"),
        ("LFT", "left"),
        ("BOT", "bottom"),
        ("RGT", "right"),
    )

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setFixedSize(114, 72)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("AutoCAD ViewCube — nhấn để chuyển góc nhìn nhanh")

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setBrush(QColor(10, 18, 34, 212))
        p.setPen(QPen(QColor(56, 189, 248, 128), 1.2))
        p.drawRoundedRect(1, 1, self.width() - 2, self.height() - 2, 7, 7)

        cw = (self.width() - 14) / 3.0
        ch = (self.height() - 12) / 2.0
        p.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        for idx, (lbl, _preset) in enumerate(self._CELLS):
            r = idx // 3
            c = idx % 3
            rect = QRectF(5 + c * (cw + 2), 5 + r * (ch + 2), cw, ch)
            p.setBrush(QColor(22, 42, 74, 230) if lbl != "ISO" else QColor(3, 105, 161, 240))
            p.setPen(QPen(QColor(56, 189, 248, 110), 0.9))
            p.drawRoundedRect(rect, 4, 4)
            p.setPen(QColor("#e2e8f0"))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, lbl)

    def mousePressEvent(self, event) -> None:
        pos = event.position()
        c = min(2, max(0, int((pos.x() - 5) / ((self.width() - 10) / 3.0))))
        r = min(1, max(0, int((pos.y() - 5) / ((self.height() - 8) / 2.0))))
        idx = r * 3 + c
        if 0 <= idx < len(self._CELLS):
            self.camera_selected.emit(self._CELLS[idx][1])


class _HUDOverlayWidget(QWidget):
    """Transparent CAD HUD layer painted cleanly above either OpenGL 4.1 or QPainter canvas."""

    def __init__(self, state: _ViewportState, backend_label: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.state = state
        self.backend_label = backend_label
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def _project_pt(self, x: float, y: float, z: float, mvp: QMatrix4x4, rx: int, ry: int, rw: int, rh: int) -> Optional[QPointF]:
        cx, cy, norm_s, z_s = self.state.norm_params()
        v = QVector4D((x - cx) * norm_s, (y - cy) * norm_s, z * z_s * norm_s, 1.0)
        clip = mvp * v
        if abs(clip.w()) < 1e-5:
            return None
        ndc_x = clip.x() / clip.w()
        ndc_y = clip.y() / clip.w()
        sx = rx + (ndc_x * 0.5 + 0.5) * rw
        sy = ry + (1.0 - (ndc_y * 0.5 + 0.5)) * rh
        return QPointF(sx, sy)

    def paintEvent(self, event) -> None:
        st = self.state
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()

        # Multi-viewport borders & labels
        panes = st.viewport_panes(w, h)
        if len(panes) > 1:
            p.setPen(QPen(QColor(56, 189, 248, 120), 1.2))
            for rx, ry, rw, rh, _yw, _pt, lbl in panes:
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(rx, ry, rw, rh)
                if lbl:
                    p.setBrush(QColor(9, 16, 31, 198))
                    p.setPen(QPen(QColor(30, 41, 59, 220), 1.0))
                    p.drawRoundedRect(rx + 8, ry + (78 if (rx == 0 and ry == 0) else 8), 118, 20, 4, 4)
                    p.setPen(QColor("#7dd3fc"))
                    p.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
                    p.drawText(rx + 14, ry + (92 if (rx == 0 and ry == 0) else 22), lbl)
                    p.setPen(QPen(QColor(56, 189, 248, 120), 1.2))

        # 2-Point CAD Distance & Angle Ruler overlay
        if len(st.ruler_points_xyz) >= 1 and st.layer_visible.get("annotations", True):
            rx, ry, rw, rh, vyw, vpt, _lbl = panes[0]
            mvp = _build_mvp_matrix(rw / max(1, rh), vyw, vpt, st.zoom, st.pan_x, st.pan_y, st.ortho_mode)
            pts_scr = [self._project_pt(pt[0], pt[1], pt[2], mvp, rx, ry, rw, rh) for pt in st.ruler_points_xyz[:2]]
            for sp in pts_scr:
                if sp is not None:
                    p.setBrush(QColor("#facc15"))
                    p.setPen(QPen(QColor("#0f172a"), 1.2))
                    p.drawEllipse(sp, 5.0, 5.0)
            if len(pts_scr) == 2 and pts_scr[0] is not None and pts_scr[1] is not None:
                p.setPen(QPen(QColor("#facc15"), 2.0, Qt.PenStyle.DashLine))
                p.drawLine(pts_scr[0], pts_scr[1])
                meas = compute_cad_measurement(st.ruler_points_xyz[0], st.ruler_points_xyz[1])
                txt = (
                    f"CAD L={meas['distance']:.1f} ft  "
                    f"(ΔX={meas['dx']:+.1f}, ΔY={meas['dy']:+.1f}, ΔZ={meas['dz']:+.1f} ft)  "
                    f"Dip={meas['dip_deg']:.1f}° | Az={meas['azimuth_deg']:.1f}°"
                )
                bw = min(w - 40, 520)
                bx = (w - bw) // 2
                p.setBrush(QColor(15, 23, 42, 224))
                p.setPen(QPen(QColor("#facc15"), 1.2))
                p.drawRoundedRect(bx, h - 42, bw, 28, 6, 6)
                p.setPen(QColor("#fef08a"))
                p.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
                p.drawText(QRectF(bx + 8, h - 42, bw - 16, 28), Qt.AlignmentFlag.AlignCenter, txt)

        # Top-left workstation HUD
        prop_lbl, unit_lbl = PROPERTY_META.get(st.property_mode, ("Áp suất P", "psia"))
        if st.mesh is not None:
            nx, ny, nz = st.mesh.shape
            act = int(np.sum(st.mesh.active_2d) * nz)
            grid_txt = f"{nx}×{ny}×{nz} ({act:,} active) [{st.grid_mode.upper()}]"
        else:
            grid_txt = "N/A"
        p.setPen(QPen(QColor(56, 189, 248, 105), 1.0))
        p.setBrush(QColor(10, 18, 34, 206))
        p.drawRoundedRect(10, 10, 360, 62, 6, 6)
        p.setPen(QColor("#38bdf8"))
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        p.drawText(18, 27, f"{self.backend_label}  |  {st.render_mode_name.replace('_', ' ').title()}")
        p.setPen(QColor("#e2e8f0"))
        p.setFont(QFont("Consolas", 8))
        p.drawText(18, 43, f"Grid: {grid_txt}  |  t = {st.t_hr:.3g} hr")
        p.setPen(QColor("#94a3b8"))
        p.drawText(18, 59, f"{prop_lbl} [{unit_lbl}]  |  Z-Exag {st.z_exag_mult:.1f}x  |  {'ORTHO' if st.ortho_mode else 'PERSP'}")

        # Petrel vertical colorbar + mini distribution histogram (Right edge)
        bar_w = 14
        hist_w = 34
        bar_h = min(230, max(120, h - 220))
        bx = w - 72
        by = max(96, (h - bar_h) // 2 + 12)
        p.setBrush(QColor(10, 18, 34, 210))
        p.setPen(QPen(QColor(30, 41, 59, 220), 1.0))
        p.drawRoundedRect(bx - hist_w - 8, by - 24, hist_w + bar_w + 68, bar_h + 42, 6, 6)

        grad = QLinearGradient(bx, by, bx, by + bar_h)
        for pos_s, col_h in _colorbar_stops(st.colormap_name):
            grad.setColorAt(pos_s, QColor(col_h))
        p.setPen(QPen(QColor("#475569"), 1.0))
        p.setBrush(grad)
        p.drawRect(bx, by, bar_w, bar_h)

        # Mini 32-bin histogram beside colorbar
        hist = st.active_histogram()
        if hist:
            nb = len(hist)
            bh = bar_h / float(nb)
            p.setPen(Qt.PenStyle.NoPen)
            for idx_b, frac_b in enumerate(hist):
                yy = by + bar_h - (idx_b + 1) * bh
                bw_bar = max(1.0, frac_b * (hist_w - 3))
                p.setBrush(QColor(56, 189, 248, 165))
                p.drawRect(QRectF(bx - 4 - bw_bar, yy, bw_bar, max(1.0, bh - 0.8)))

        # Clamp tick markers
        lo_eff = st.val_min + st.clamp_min * (st.val_max - st.val_min)
        hi_eff = st.val_min + st.clamp_max * (st.val_max - st.val_min)
        p.setPen(QPen(QColor("#facc15"), 1.6))
        y_hi = by + (1.0 - st.clamp_max) * bar_h
        y_lo = by + (1.0 - st.clamp_min) * bar_h
        p.drawLine(QPointF(bx - 2, y_hi), QPointF(bx + bar_w + 2, y_hi))
        p.drawLine(QPointF(bx - 2, y_lo), QPointF(bx + bar_w + 2, y_lo))

        p.setPen(QColor("#e2e8f0"))
        p.setFont(QFont("Consolas", 7, QFont.Weight.Bold))
        p.drawText(bx - 16, by - 8, unit_lbl[:10])
        fmt = "{:.3f}" if unit_lbl == "v/v" else "{:.1f}"
        p.setFont(QFont("Consolas", 7))
        for frac in (0.0, 0.25, 0.50, 0.75, 1.0):
            yy = by + frac * bar_h
            val_t = hi_eff - frac * (hi_eff - lo_eff)
            p.drawText(QPointF(bx + bar_w + 5, yy + 3), fmt.format(val_t))

        # Bottom-left UCS XYZ Compass Triad (North/East/TVDss)
        if st.show_axes_cage and st.layer_visible.get("annotations", True):
            ox, oy = 52.0, float(h - 48)
            cyw, syw = math.cos(st.yaw), math.sin(st.yaw)
            cp, sp = math.cos(st.pitch), math.sin(st.pitch)
            for vx, vy, vz, chx, lbl in (
                (1.0, 0.0, 0.0, "#38bdf8", "E"),
                (0.0, 1.0, 0.0, "#34d399", "N"),
                (0.0, 0.0, 1.0, "#f59e0b", "TVDss"),
            ):
                rx = vx * cyw - vy * syw
                ry = vx * syw + vy * cyw
                rz = ry * sp + vz * cp
                ex = ox + rx * 30.0
                ey = oy - rz * 30.0
                p.setPen(QPen(QColor(chx), 2.2))
                p.drawLine(QPointF(ox, oy), QPointF(ex, ey))
                p.setFont(QFont("Consolas", 7, QFont.Weight.Bold))
                p.drawText(QPointF(ex + 3, ey + 3), lbl)


class _ReservoirGLViewport(QOpenGLWidget):
    """Hardware GPU OpenGL 4.1 Core viewport (4x MSAA, fwidth(), 4K FBO export, leak-free)."""

    def __init__(self, state: _ViewportState, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.state = state
        fmt = QSurfaceFormat()
        fmt.setVersion(4, 1)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        fmt.setSamples(4)
        fmt.setDepthBufferSize(24)
        self.setFormat(fmt)

        self._gl = None
        self._gl_ready = False
        self._programs: Dict[str, QOpenGLShaderProgram] = {}
        self._vaos: Dict[str, QOpenGLVertexArrayObject] = {}
        self._vbos: Dict[str, QOpenGLBuffer] = {}
        self._counts: Dict[str, int] = {}
        self._dirty_buffers = True

    def _compile_prog(self, vs_src: str, fs_src: str) -> QOpenGLShaderProgram:
        prog = QOpenGLShaderProgram(self)
        prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, vs_src)
        prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, fs_src)
        if not prog.link():
            raise RuntimeError(f"GLSL 410 link failed: {prog.log()}")
        return prog

    def initializeGL(self) -> None:
        ctx = self.context()
        if ctx is None:
            return
        prof = QOpenGLVersionProfile()
        prof.setVersion(4, 1)
        prof.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        gl = QOpenGLVersionFunctionsFactory.get(prof, ctx)
        if gl is None:
            return
        self._gl = gl
        ctx.aboutToBeDestroyed.connect(self.cleanup_gl)

        self._programs["cell"] = self._compile_prog(*get_cell_grid_shader_sources("gl410"))
        self._programs["solid"] = self._compile_prog(*get_solid_entity_shader_sources("gl410"))
        self._programs["iso"] = self._compile_prog(*get_iso_shell_shader_sources("gl410"))
        self._programs["stream"] = self._compile_prog(*get_streamline_shader_sources("gl410"))

        self._gl_ready = True
        self._dirty_buffers = True
        self._upload_all_buffers()

    def _upload_mesh(self, key: str, arr: np.ndarray, prog: QOpenGLShaderProgram, layout: List[Tuple[int, int, int]], stride_floats: int) -> None:
        if arr is None or arr.size == 0:
            self._counts[key] = 0
            return
        data = np.ascontiguousarray(arr, dtype=np.float32)
        vao = self._vaos.get(key)
        if vao is None:
            vao = QOpenGLVertexArrayObject(self)
            vao.create()
            self._vaos[key] = vao
        vbo = self._vbos.get(key)
        if vbo is None:
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.create()
            self._vbos[key] = vbo
        vao.bind()
        vbo.bind()
        vbo.allocate(data.tobytes(), data.nbytes)
        stride_b = stride_floats * 4
        for loc, n_comp, off_f in layout:
            prog.enableAttributeArray(loc)
            prog.setAttributeBuffer(loc, _GL_FLOAT, off_f * 4, n_comp, stride_b)
        vbo.release()
        vao.release()
        self._counts[key] = int(data.shape[0])

    def _upload_all_buffers(self) -> None:
        if not self._gl_ready:
            return
        st = self.state
        self._upload_mesh("grid", st.grid_buffer, self._programs["cell"], [(0, 3, 0), (1, 3, 3), (2, 2, 6), (3, 1, 8), (4, 1, 9)], 10)
        for ent_key in ("wellbore", "hydraulic_fractures", "dfn", "sealing_faults", "constant_pressure", "composite_shells"):
            self._upload_mesh(
                ent_key,
                st.entities.get(ent_key, np.empty((0, 10), dtype=np.float32)),
                self._programs["solid"],
                [(0, 3, 0), (1, 3, 3), (2, 4, 6)],
                10,
            )
        self._upload_mesh("cage", st.cage_buffer, self._programs["solid"], [(0, 3, 0), (1, 3, 3), (2, 4, 6)], 10)
        self._upload_mesh("iso", st.iso_buffer, self._programs["iso"], [(0, 3, 0), (1, 3, 3), (2, 4, 6)], 10)
        self._upload_mesh(
            "stream",
            st.stream_data.get("segment_buffer", np.empty((0, 5), dtype=np.float32)),
            self._programs["stream"],
            [(0, 3, 0), (1, 1, 3), (2, 1, 4)],
            5,
        )
        self._dirty_buffers = False

    def mark_dirty(self) -> None:
        self._dirty_buffers = True
        self.update()

    def _draw_scene_in_viewport(self, vx: int, vy_gl: int, vw: int, vh: int, vyw: float, vpt: float) -> None:
        gl = self._gl
        st = self.state
        gl.glViewport(vx, vy_gl, vw, vh)
        gl.glScissor(vx, vy_gl, vw, vh)
        gl.glClearColor(0.025, 0.045, 0.095, 1.0)
        gl.glClear(_GL_COLOR_BUFFER_BIT | _GL_DEPTH_BUFFER_BIT)

        mvp = _build_mvp_matrix(vw / max(1, vh), vyw, vpt, st.zoom, st.pan_x, st.pan_y, st.ortho_mode)
        cx, cy, norm_s, z_s = st.norm_params()
        center_v = QVector3D(cx, cy, 0.0)
        cam_v = QVector3D(math.sin(vyw) * 2.6, math.cos(vyw) * 2.6, math.sin(vpt) * 2.6)
        cmap_id = COLORMAP_NAMES.index(st.colormap_name) if st.colormap_name in COLORMAP_NAMES else 0
        rm_id = RENDER_MODE_NAMES.index(st.render_mode_name) if st.render_mode_name in RENDER_MODE_NAMES else 0

        # 1) Corner-Point / PEBI Geocellular Grid (fwidth() shader)
        if st.layer_visible.get("grid_mesh", True) and self._counts.get("grid", 0) > 0:
            prog = self._programs["cell"]
            prog.bind()
            prog.setUniformValue("uMVP", mvp)
            prog.setUniformValue("uZScale", float(z_s))
            prog.setUniformValue("uCenter", center_v)
            prog.setUniformValue("uNormScale", float(norm_s))
            prog.setUniformValue("uValMin", float(st.val_min))
            prog.setUniformValue("uValMax", float(st.val_max))
            prog.setUniformValue("uClampMin", float(st.clamp_min))
            prog.setUniformValue("uClampMax", float(st.clamp_max))
            prog.setUniformValue("uColormap", int(cmap_id))
            prog.setUniformValue("uRenderMode", int(rm_id))
            prog.setUniformValue("uShowGrid", 1.0 if st.show_gridlines else 0.0)
            prog.setUniformValue("uShowContours", 1.0 if st.show_contours else 0.0)
            prog.setUniformValue("uContourCount", 10.0)
            prog.setUniformValue("uOpacity", float(st.layer_opacity.get("grid_mesh", 1.0)))
            prog.setUniformValue("uIsPebi", 1 if st.grid_mode == "pebi" else 0)
            prog.setUniformValue("uCamPos", cam_v)
            prog.setUniformValue("uClipEnabled", 1 if st.clip_enabled else 0)
            prog.setUniformValue("uClipPlane", st.clip_plane_vec4())
            self._vaos["grid"].bind()
            gl.glDrawArrays(_GL_TRIANGLES, 0, self._counts["grid"])
            self._vaos["grid"].release()
            prog.release()

        # 2) Solid Subsurface Engineering Entities + Cage Lines
        s_prog = self._programs["solid"]
        s_prog.bind()
        s_prog.setUniformValue("uMVP", mvp)
        s_prog.setUniformValue("uZScale", float(z_s))
        s_prog.setUniformValue("uCenter", center_v)
        s_prog.setUniformValue("uNormScale", float(norm_s))
        s_prog.setUniformValue("uTime", float(st.anim_time))
        s_prog.setUniformValue("uCamPos", cam_v)
        for key, layer_key, caustic, light, prim, depth_write in (
            ("wellbore", "wellbore", 0.0, 1.0, _GL_TRIANGLES, True),
            ("hydraulic_fractures", "hydraulic_fractures", 0.0, 1.0, _GL_TRIANGLES, True),
            ("cage", "annotations", 0.0, 0.0, _GL_LINES, True),
            ("dfn", "dfn", 0.0, 1.0, _GL_TRIANGLES, False),
            ("sealing_faults", "sealing_faults", 0.0, 1.0, _GL_TRIANGLES, False),
            ("constant_pressure", "constant_pressure", 1.0, 1.0, _GL_TRIANGLES, False),
            ("composite_shells", "sealing_faults", 0.0, 1.0, _GL_TRIANGLES, False),
        ):
            if key == "cage" and not st.show_axes_cage:
                continue
            if not st.layer_visible.get(layer_key, True) or self._counts.get(key, 0) == 0:
                continue
            gl.glDepthMask(depth_write)
            s_prog.setUniformValue("uUseCaustics", caustic)
            s_prog.setUniformValue("uUseLighting", light)
            s_prog.setUniformValue("uOpacityMult", float(st.layer_opacity.get(layer_key, 1.0)))
            self._vaos[key].bind()
            gl.glDrawArrays(prim, 0, self._counts[key])
            self._vaos[key].release()
        gl.glDepthMask(True)
        s_prog.release()

        # 3) Animated 3D Darcy Streamlines
        if st.layer_visible.get("streamlines", True) and self._counts.get("stream", 0) > 0:
            gl.glDepthMask(False)
            st_prog = self._programs["stream"]
            st_prog.bind()
            st_prog.setUniformValue("uMVP", mvp)
            st_prog.setUniformValue("uZScale", float(z_s))
            st_prog.setUniformValue("uCenter", center_v)
            st_prog.setUniformValue("uNormScale", float(norm_s))
            st_prog.setUniformValue("uTime", float(st.anim_time))
            st_prog.setUniformValue("uOpacityMult", float(st.layer_opacity.get("streamlines", 1.0)))
            self._vaos["stream"].bind()
            gl.glDrawArrays(_GL_LINES, 0, self._counts["stream"])
            self._vaos["stream"].release()
            st_prog.release()
            gl.glDepthMask(True)

        # 4) Fresnel Volumetric Iso-Pressure Shells (last for alpha blending)
        if st.layer_visible.get("iso_surfaces", False) and self._counts.get("iso", 0) > 0:
            gl.glDepthMask(False)
            i_prog = self._programs["iso"]
            i_prog.bind()
            i_prog.setUniformValue("uMVP", mvp)
            i_prog.setUniformValue("uZScale", float(z_s))
            i_prog.setUniformValue("uCenter", center_v)
            i_prog.setUniformValue("uNormScale", float(norm_s))
            i_prog.setUniformValue("uOpacityMult", float(st.layer_opacity.get("iso_surfaces", 0.72)))
            i_prog.setUniformValue("uCamPos", cam_v)
            self._vaos["iso"].bind()
            gl.glDrawArrays(_GL_TRIANGLES, 0, self._counts["iso"])
            self._vaos["iso"].release()
            i_prog.release()
            gl.glDepthMask(True)

    def paintGL(self) -> None:
        if not self._gl_ready:
            return
        if self._dirty_buffers:
            self._upload_all_buffers()
        gl = self._gl
        dpr = self.devicePixelRatioF()
        W = max(1, int(round(self.width() * dpr)))
        H = max(1, int(round(self.height() * dpr)))
        gl.glEnable(_GL_DEPTH_TEST)
        gl.glEnable(_GL_BLEND)
        gl.glBlendFunc(_GL_SRC_ALPHA, _GL_ONE_MINUS_SRC_ALPHA)
        gl.glEnable(_GL_SCISSOR_TEST)
        for rx, ry, rw, rh, vyw, vpt, _lbl in self.state.viewport_panes(W, H):
            vy_gl = H - (ry + rh)
            self._draw_scene_in_viewport(rx, vy_gl, rw, rh, vyw, vpt)
        gl.glDisable(_GL_SCISSOR_TEST)

    def render_to_fbo_image(self, width: int = 3840, height: int = 2160) -> Optional[QImage]:
        if not self._gl_ready:
            return None
        self.makeCurrent()
        try:
            if self._dirty_buffers:
                self._upload_all_buffers()
            fbo = QOpenGLFramebufferObject(width, height, QOpenGLFramebufferObject.Attachment.CombinedDepthStencil)
            fbo.bind()
            gl = self._gl
            gl.glEnable(_GL_DEPTH_TEST)
            gl.glEnable(_GL_BLEND)
            gl.glBlendFunc(_GL_SRC_ALPHA, _GL_ONE_MINUS_SRC_ALPHA)
            gl.glEnable(_GL_SCISSOR_TEST)
            for rx, ry, rw, rh, vyw, vpt, _lbl in self.state.viewport_panes(width, height):
                vy_gl = height - (ry + rh)
                self._draw_scene_in_viewport(rx, vy_gl, rw, rh, vyw, vpt)
            gl.glDisable(_GL_SCISSOR_TEST)
            img = fbo.toImage()
            fbo.release()
            return img
        finally:
            self.doneCurrent()

    def cleanup_gl(self) -> None:
        if not self._gl_ready:
            return
        try:
            self.makeCurrent()
            for vbo in self._vbos.values():
                vbo.destroy()
            for vao in self._vaos.values():
                vao.destroy()
            self._vbos.clear()
            self._vaos.clear()
            self._programs.clear()
            self._counts.clear()
            self._gl_ready = False
        except Exception:
            pass
        finally:
            try:
                self.doneCurrent()
            except Exception:
                pass


class _ReservoirSoftwareCanvas(QWidget):
    """Seamless headless vectorized QPainter fallback (used under offscreen Qt or non-GL systems)."""

    def __init__(self, state: _ViewportState, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.state = state

    def _project_arr(self, pts: np.ndarray, mvp: QMatrix4x4, rx: int, ry: int, rw: int, rh: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        cx, cy, norm_s, z_s = self.state.norm_params()
        px = (pts[..., 0] - cx) * norm_s
        py = (pts[..., 1] - cy) * norm_s
        pz = pts[..., 2] * z_s * norm_s
        m = np.array(mvp.copyDataTo(), dtype=np.float32).reshape(4, 4)
        xc = m[0, 0] * px + m[0, 1] * py + m[0, 2] * pz + m[0, 3]
        yc = m[1, 0] * px + m[1, 1] * py + m[1, 2] * pz + m[1, 3]
        wc = np.maximum(np.abs(m[3, 0] * px + m[3, 1] * py + m[3, 2] * pz + m[3, 3]), 1e-4)
        zc = (m[2, 0] * px + m[2, 1] * py + m[2, 2] * pz + m[2, 3]) / wc
        sx = rx + ((xc / wc) * 0.5 + 0.5) * rw
        sy = ry + (1.0 - ((yc / wc) * 0.5 + 0.5)) * rh
        return sx, sy, zc

    def _paint_pane(self, p: QPainter, rx: int, ry: int, rw: int, rh: int, vyw: float, vpt: float) -> None:
        st = self.state
        p.save()
        p.setClipRect(rx, ry, rw, rh)
        bg = QLinearGradient(rx, ry, rx, ry + rh)
        bg.setColorAt(0.0, QColor("#0d1a36"))
        bg.setColorAt(1.0, QColor("#060b16"))
        p.fillRect(rx, ry, rw, rh, bg)

        mvp = _build_mvp_matrix(rw / max(1, rh), vyw, vpt, st.zoom, st.pan_x, st.pan_y, st.ortho_mode)

        # Cage lines
        if st.show_axes_cage and st.layer_visible.get("annotations", True) and st.cage_buffer.size > 0:
            pts = st.cage_buffer[:, 0:3]
            sx, sy, _ = self._project_arr(pts, mvp, rx, ry, rw, rh)
            p.setPen(QPen(QColor(148, 163, 184, 70), 0.9, Qt.PenStyle.DashLine))
            for i in range(0, len(sx) - 1, 2):
                p.drawLine(QPointF(float(sx[i]), float(sy[i])), QPointF(float(sx[i + 1]), float(sy[i + 1])))

        # Grid quads (sampled cleanly if buffer is huge in software fallback)
        if st.layer_visible.get("grid_mesh", True) and st.grid_buffer.shape[0] >= 6:
            gb = st.grid_buffer
            is_quad = (gb.shape[0] % 6 == 0) and (st.grid_mode != "pebi")
            if is_quad:
                n_q = gb.shape[0] // 6
                q_all = gb.reshape(n_q, 6, 10)
                step = max(1, n_q // 1800)
                q_sub = q_all[::step]
                corners = q_sub[:, [0, 1, 2, 5], 0:3]
                norms = q_sub[:, 0, 3:6]
                vals = q_sub[:, 0, 8]
            else:
                n_t = gb.shape[0] // 3
                t_all = gb.reshape(n_t, 3, 10)
                step = max(1, n_t // 2200)
                t_sub = t_all[::step]
                corners = t_sub[:, :, 0:3]
                norms = t_sub[:, 0, 3:6]
                vals = t_sub[:, 0, 8]

            sx, sy, dz = self._project_arr(corners, mvp, rx, ry, rw, rh)
            order = np.argsort(np.mean(dz, axis=1))[::-1]
            lo_eff = st.val_min + st.clamp_min * (st.val_max - st.val_min)
            hi_eff = st.val_min + max(st.clamp_max, st.clamp_min + 0.005) * (st.val_max - st.val_min)
            t_norm = np.clip((vals - lo_eff) / max(hi_eff - lo_eff, 1e-6), 0.0, 1.0)
            rgb = _sample_colormap_rgb_vec(t_norm, st.colormap_name)
            light = np.array([0.45, -0.55, 0.85], dtype=np.float32)
            light /= np.linalg.norm(light)
            shade = np.clip(0.55 + 0.50 * np.abs(norms @ light), 0.52, 1.08)
            rgb_lit = np.clip(rgb * shade[:, None], 0, 255).astype(np.int32)
            alpha = int(242 * st.layer_opacity.get("grid_mesh", 1.0))
            is_bp = st.render_mode_name == "autocad_blueprint"
            is_xr = st.render_mode_name == "xray_ghosted"
            if is_xr:
                alpha = int(alpha * 0.34)
            pen = QPen(QColor("#22d3ee") if is_bp else QColor(15, 23, 42, 120), 0.65) if (st.show_gridlines or is_bp) else Qt.PenStyle.NoPen
            p.setPen(pen)
            nv = corners.shape[1]
            for idx in order:
                c = rgb_lit[idx]
                p.setBrush(QColor(8, 16, 30, 175) if is_bp else QColor(int(c[0]), int(c[1]), int(c[2]), alpha))
                poly = QPolygonF([QPointF(float(sx[idx, k]), float(sy[idx, k])) for k in range(nv)])
                p.drawPolygon(poly)

        # Subsurface entities (hydraulic fractures, sealing faults, constant pressure, wellbore)
        for ent_key, layer_key, alpha_ovr in (
            ("sealing_faults", "sealing_faults", 115),
            ("constant_pressure", "constant_pressure", 105),
            ("hydraulic_fractures", "hydraulic_fractures", 170),
            ("wellbore", "wellbore", 230),
        ):
            buf = st.entities.get(ent_key)
            if not st.layer_visible.get(layer_key, True) or buf is None or buf.shape[0] < 3:
                continue
            tris = buf.reshape(-1, 3, 10)
            step = max(1, tris.shape[0] // 260)
            ts = tris[::step]
            sx, sy, _ = self._project_arr(ts[:, :, 0:3], mvp, rx, ry, rw, rh)
            p.setPen(Qt.PenStyle.NoPen)
            for idx in range(ts.shape[0]):
                rgba = ts[idx, 0, 6:10]
                p.setBrush(QColor(int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255), int(alpha_ovr * st.layer_opacity.get(layer_key, 1.0))))
                p.drawPolygon(QPolygonF([QPointF(float(sx[idx, k]), float(sy[idx, k])) for k in range(3)]))

        # Darcy streamlines
        if st.layer_visible.get("streamlines", True):
            p.setPen(QPen(QColor(56, 240, 215, int(190 * st.layer_opacity.get("streamlines", 1.0))), 1.25))
            for pl in st.stream_data.get("polylines") or []:
                sx, sy, _ = self._project_arr(pl, mvp, rx, ry, rw, rh)
                for k in range(len(sx) - 1):
                    p.drawLine(QPointF(float(sx[k]), float(sy[k])), QPointF(float(sx[k + 1]), float(sy[k + 1])))

        p.restore()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for rx, ry, rw, rh, vyw, vpt, _lbl in self.state.viewport_panes(self.width(), self.height()):
            self._paint_pane(p, rx, ry, rw, rh, vyw, vpt)


class Reservoir3DCanvasWidget(QWidget):
    """Unified Dual-Backend Petrel x AutoCAD 3D Canvas host (GL 4.1 Core RTX + headless QPainter)."""

    cell_hovered_signal = pyqtSignal(str)
    ruler_updated_signal = pyqtSignal(str)

    def __init__(self, scene_spec: Dict[str, Any], quality: Optional[str] = None, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("reservoir_3d_canvas")
        self.setMinimumSize(700, 520)
        self.setMouseTracking(True)

        self._use_gl = self._should_use_hardware_gl()
        init_q = quality if quality in WORKSTATION_GRID_PRESETS else ("high" if self._use_gl else "standard")
        self.state = _ViewportState(scene_spec=scene_spec, quality=init_q)
        self.backend_name = "RTX OpenGL 4.1 Core (4x MSAA)" if self._use_gl else "Software QPainter (Headless)"

        self._dragging = False
        self._drag_btn = None
        self._last_pos = QPointF()

        # Child viewport backend + transparent HUD overlay + clickable ViewCube
        if self._use_gl:
            self._backend: QWidget = _ReservoirGLViewport(self.state, self)
        else:
            self._backend = _ReservoirSoftwareCanvas(self.state, self)
        self._hud = _HUDOverlayWidget(self.state, self.backend_name, self)
        self._viewcube = _ViewCubeWidget(self)
        self._viewcube.camera_selected.connect(self.set_camera_preset)

        # Animation timer (streamlines + aquifer caustics; skipped under offscreen headless)
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(33)
        self._anim_timer.timeout.connect(self._tick_anim)

        self.set_scene(scene_spec, quality=init_q)
        if self._use_gl:
            self._anim_timer.start()

    @staticmethod
    def _should_use_hardware_gl() -> bool:
        app = QApplication.instance()
        if app is None:
            return False
        plat = app.platformName().lower()
        if plat in ("offscreen", "minimal"):
            return False
        return os.environ.get("PTA_FORCE_SOFTWARE_3D", "0") != "1"

    def is_gl_active(self) -> bool:
        return self._use_gl

    # ---- Legacy & public property proxies ----
    @property
    def property_mode(self) -> str:
        return self.state.property_mode

    @property_mode.setter
    def property_mode(self, value: str) -> None:
        self.state.property_mode = str(value)
        self.refresh_grid_buffer()

    @property
    def cutaway_mode(self) -> str:
        return self.state.cutaway_mode

    @cutaway_mode.setter
    def cutaway_mode(self, value: str) -> None:
        self.state.cutaway_mode = str(value)
        self.refresh_grid_buffer()

    @property
    def colormap_name(self) -> str:
        return self.state.colormap_name

    @colormap_name.setter
    def colormap_name(self, value: str) -> None:
        self.state.colormap_name = str(value)
        self._repaint_all()

    @property
    def render_mode(self) -> str:
        return self.state.render_mode_name

    @render_mode.setter
    def render_mode(self, value: str) -> None:
        self.state.render_mode_name = str(value)
        self._repaint_all()

    @property
    def viewport_layout(self) -> int:
        return self.state.viewport_layout

    @viewport_layout.setter
    def viewport_layout(self, value: int) -> None:
        self.state.viewport_layout = value if value in (1, 2, 4) else 1
        self._repaint_all()

    @property
    def ortho_mode(self) -> bool:
        return self.state.ortho_mode

    @ortho_mode.setter
    def ortho_mode(self, value: bool) -> None:
        self.state.ortho_mode = bool(value)
        self._repaint_all()

    @property
    def z_exag_mult(self) -> float:
        return self.state.z_exag_mult

    @z_exag_mult.setter
    def z_exag_mult(self, value: float) -> None:
        self.state.z_exag_mult = float(np.clip(value, 0.25, 25.0))
        self._repaint_all()

    @property
    def ruler_active(self) -> bool:
        return self.state.ruler_active

    @ruler_active.setter
    def ruler_active(self, value: bool) -> None:
        self.state.ruler_active = bool(value)

    @property
    def ruler_points_xyz(self) -> List[Tuple[float, float, float]]:
        return self.state.ruler_points_xyz

    def set_scene(self, scene_spec: Dict[str, Any], quality: Optional[str] = None, grid_mode: Optional[str] = None) -> None:
        if quality in WORKSTATION_GRID_PRESETS:
            self.state.quality = quality
        if grid_mode in ("lgr", "pebi"):
            self.state.grid_mode = grid_mode
        self.state.scene_spec = scene_spec

        use_lgr = self.state.grid_mode != "pebi"
        self.state.mesh = ReservoirMeshBuilder.build_corner_point_mesh(
            scene_spec, quality=self.state.quality, use_lgr=use_lgr
        )
        self.state.pebi = ReservoirMeshBuilder.build_pebi_voronoi_mesh(scene_spec) if not use_lgr else None
        self.state.entities = build_subsurface_entity_buffers(scene_spec)
        self.state.cage_buffer = _build_cage_lines(self.state.mesh)
        self.update_transient_time(self.state.t_hr, rebuild_iso=True, rebuild_streams=True)

    def update_transient_time(self, t_hr: float, rebuild_iso: bool = True, rebuild_streams: bool = True) -> None:
        if self.state.mesh is None:
            return
        self.state.t_hr = float(np.clip(t_hr, 1e-3, 1e4))
        tr = evaluate_3d_transient_field(self.state.mesh, self.state.t_hr)
        self.state.transient = tr
        if rebuild_iso:
            self.state.iso_buffer = extract_3d_pressure_isosurfaces(self.state.mesh, tr["drawdown_psi"])
        if rebuild_streams:
            self.state.stream_data = trace_3d_fluid_streamlines(self.state.mesh, tr["vx"], tr["vy"], tr["vz"])
        self.refresh_grid_buffer()

    def refresh_grid_buffer(self) -> None:
        self.state.rebuild_grid_buffer()
        if self._use_gl and isinstance(self._backend, _ReservoirGLViewport):
            self._backend.mark_dirty()
        self._repaint_all()

    def set_camera_preset(self, preset: str) -> None:
        p = str(preset or "iso").lower()
        if p in ("top", "top_down", "map"):
            self.state.yaw, self.state.pitch, self.state.zoom, self.state.pan_x, self.state.pan_y = 0.0, 1.52, 1.0, 0.0, 0.0
        elif p in ("bottom", "bot"):
            self.state.yaw, self.state.pitch, self.state.zoom, self.state.pan_x, self.state.pan_y = 0.0, 0.05, 1.0, 0.0, 0.0
        elif p in ("section", "cross_section", "front", "frt"):
            self.state.yaw, self.state.pitch, self.state.zoom, self.state.pan_x, self.state.pan_y = 0.0, 0.06, 1.05, 0.0, 0.0
        elif p in ("left", "lft"):
            self.state.yaw, self.state.pitch, self.state.zoom, self.state.pan_x, self.state.pan_y = -math.pi * 0.5, 0.06, 1.05, 0.0, 0.0
        elif p in ("right", "rgt", "side"):
            self.state.yaw, self.state.pitch, self.state.zoom, self.state.pan_x, self.state.pan_y = math.pi * 0.5, 0.06, 1.05, 0.0, 0.0
        else:
            self.state.yaw, self.state.pitch, self.state.zoom, self.state.pan_x, self.state.pan_y = 0.74, 0.50, 1.0, 0.0, 0.0
        self._repaint_all()

    def set_ruler_points(self, p0: Tuple[float, float, float], p1: Tuple[float, float, float]) -> Dict[str, float]:
        self.state.ruler_points_xyz = [tuple(float(v) for v in p0), tuple(float(v) for v in p1)]
        meas = compute_cad_measurement(self.state.ruler_points_xyz[0], self.state.ruler_points_xyz[1])
        self.ruler_updated_signal.emit(
            f"CAD L={meas['distance']:.2f} ft | ΔX={meas['dx']:+.2f}, ΔY={meas['dy']:+.2f}, ΔZ={meas['dz']:+.2f} ft | "
            f"Dip={meas['dip_deg']:.1f}° | Az={meas['azimuth_deg']:.1f}°"
        )
        self._repaint_all()
        return meas

    def clear_ruler(self) -> None:
        self.state.ruler_points_xyz.clear()
        self.ruler_updated_signal.emit("CAD Ruler cleared.")
        self._repaint_all()

    def compute_cad_measurement(self, p0: Tuple[float, float, float], p1: Tuple[float, float, float]) -> Dict[str, float]:
        return compute_cad_measurement(p0, p1)

    def _pick_world_point(self, sx: float, sy: float) -> Optional[Tuple[float, float, float]]:
        """Approximate ray-plane pick on mid-horizon plane for CAD 2-point ruler & hover probe."""
        if self.state.mesh is None:
            return None
        w, h = max(1, self.width()), max(1, self.height())
        mvp = _build_mvp_matrix(w / h, self.state.yaw, self.state.pitch, self.state.zoom, self.state.pan_x, self.state.pan_y, self.state.ortho_mode)
        inv, ok = mvp.inverted()
        if not ok:
            return None
        nx = (sx / w) * 2.0 - 1.0
        ny = 1.0 - (sy / h) * 2.0
        p_near = inv.map(QVector3D(nx, ny, -1.0))
        p_far = inv.map(QVector3D(nx, ny, 1.0))
        dz = p_far.z() - p_near.z()
        if abs(dz) < 1e-6:
            return None
        t = -p_near.z() / dz
        hit = p_near + (p_far - p_near) * t
        cx, cy, norm_s, z_s = self.state.norm_params()
        wx = hit.x() / max(norm_s, 1e-8) + cx
        wy = hit.y() / max(norm_s, 1e-8) + cy
        p = self.state.mesh.params
        wx = float(np.clip(wx, p["x_min"], p["x_max"]))
        wy = float(np.clip(wy, p["y_min"], p["y_max"]))
        wz = float(np.mean(self.state.mesh.z_nodes[:, :, 0]))
        return (wx, wy, wz)

    def _tick_anim(self) -> None:
        if not self.isVisible():
            return
        if self.state.layer_visible.get("streamlines", True) or self.state.layer_visible.get("constant_pressure", True):
            self.state.anim_time += 0.033
            self._backend.update()

    def _repaint_all(self) -> None:
        self._backend.update()
        self._hud.update()

    def repaint(self) -> None:
        self._backend.repaint()
        self._hud.repaint()
        super().repaint()

    def resizeEvent(self, event) -> None:
        r = self.rect()
        self._backend.setGeometry(r)
        self._hud.setGeometry(r)
        self._viewcube.move(max(10, self.width() - self._viewcube.width() - 14), 12)
        super().resizeEvent(event)

    def mousePressEvent(self, event) -> None:
        pos = event.position()
        if self.state.ruler_active and event.button() == Qt.MouseButton.LeftButton:
            pt = self._pick_world_point(pos.x(), pos.y())
            if pt is not None:
                if len(self.state.ruler_points_xyz) >= 2:
                    self.state.ruler_points_xyz = [pt]
                else:
                    self.state.ruler_points_xyz.append(pt)
                if len(self.state.ruler_points_xyz) == 2:
                    self.set_ruler_points(self.state.ruler_points_xyz[0], self.state.ruler_points_xyz[1])
                else:
                    self._repaint_all()
            return
        self._dragging = True
        self._drag_btn = event.button()
        self._last_pos = pos

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        if not self._dragging:
            if self.state.mesh is not None and self.state.transient is not None:
                pt = self._pick_world_point(pos.x(), pos.y())
                if pt is not None:
                    m = self.state.mesh
                    p = m.params
                    ii = int(np.clip((pt[0] - p["x_min"]) / max(p["x_max"] - p["x_min"], 1.0) * (m.nx - 1), 0, m.nx - 1))
                    jj = int(np.clip((pt[1] - p["y_min"]) / max(p["y_max"] - p["y_min"], 1.0) * (m.ny - 1), 0, m.ny - 1))
                    pv = float(self.state.transient["pressure_psia"][ii, jj, 0])
                    kv = float(m.permeability_md[ii, jj, 0])
                    fv = float(self.state.transient["flux_mag"][ii, jj, 0])
                    phiv = float(m.porosity_frac[ii, jj, 0])
                    self.cell_hovered_signal.emit(
                        f"Ô [I={ii+1}, J={jj+1}, K=1]  |  X={pt[0]:+.0f} ft, Y={pt[1]:+.0f} ft, Z={pt[2]:+.1f} ft  |  "
                        f"P={pv:.1f} psia  |  k={kv:.2f} mD  |  φ={phiv:.3f}  |  |v|={fv:.3f}"
                    )
            return
        dx = pos.x() - self._last_pos.x()
        dy = pos.y() - self._last_pos.y()
        self._last_pos = pos
        if self._drag_btn == Qt.MouseButton.RightButton:
            self.state.pan_x += dx
            self.state.pan_y += dy
        else:
            self.state.yaw += dx * 0.008
            self.state.pitch = max(0.04, min(1.53, self.state.pitch + dy * 0.008))
        self._repaint_all()

    def mouseReleaseEvent(self, event) -> None:
        self._dragging = False
        self._drag_btn = None

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        self.state.zoom = max(0.40, min(4.2, self.state.zoom * (1.09 if delta > 0 else 0.91)))
        self._repaint_all()

    def render_to_image(self, width: Optional[int] = None, height: Optional[int] = None) -> QImage:
        if self._use_gl and isinstance(self._backend, _ReservoirGLViewport) and width and height:
            img = self._backend.render_to_fbo_image(width, height)
            if img is not None and not img.isNull():
                return img
        return self.grab().toImage()

    def cleanup_gl(self) -> None:
        self._anim_timer.stop()
        if isinstance(self._backend, _ReservoirGLViewport):
            self._backend.cleanup_gl()


class Reservoir3DViewerDialog(QDialog):
    """On-demand Petrel x AutoCAD 3D Reservoir Workstation Dialog."""

    def __init__(
        self,
        auto_pta_json: Dict[str, Any],
        initial_camera: str = "iso",
        highlight_layer: Optional[str] = None,
        grid_mode: Optional[str] = None,
        render_mode: Optional[str] = None,
        viewport_layout: Optional[int] = None,
        quality: Optional[str] = None,
        enable_cross_section: bool = False,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setObjectName("Reservoir3DViewerDialog")
        self.setWindowTitle("Petrel × AutoCAD 3D Reservoir Workstation — © BabyLeeSiniuchi")
        self.resize(1380, 860)

        self.auto_pta_json = auto_pta_json
        self.scene_spec = build_reservoir_3d_scene(auto_pta_json, quality="standard")

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(420)
        self._play_timer.timeout.connect(self._advance_time)

        self.canvas = Reservoir3DCanvasWidget(self.scene_spec, quality=quality, parent=self)
        self.canvas.set_camera_preset(initial_camera)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(6)

        # ---- AutoCAD Top Precision Toolbar ----
        tb = QFrame()
        tb.setObjectName("cad_top_toolbar")
        tbl = QHBoxLayout(tb)
        tbl.setContentsMargins(8, 4, 8, 4)
        tbl.setSpacing(6)

        lbl_brand = QLabel("🧊 Petrel × AutoCAD 3D")
        lbl_brand.setObjectName("reservoir_3d_title")
        tbl.addWidget(lbl_brand)

        self.cmb_layout = QComboBox()
        self.cmb_layout.addItem("1-Pane 3D View", 1)
        self.cmb_layout.addItem("2-Pane (3D + Map)", 2)
        self.cmb_layout.addItem("4-Pane CAD Quad", 4)
        self.cmb_layout.currentIndexChanged.connect(self._sync_cad_toolbar)
        tbl.addWidget(self.cmb_layout)

        self.btn_ortho = QPushButton("Perspective")
        self.btn_ortho.setObjectName("btn_secondary")
        self.btn_ortho.setCheckable(True)
        self.btn_ortho.toggled.connect(self._toggle_ortho)
        tbl.addWidget(self.btn_ortho)

        self.cmb_render_mode = QComboBox()
        for key, lbl in RENDER_MODE_LABELS:
            self.cmb_render_mode.addItem(lbl, key)
        self.cmb_render_mode.currentIndexChanged.connect(self._sync_cad_toolbar)
        tbl.addWidget(self.cmb_render_mode)

        self.btn_ruler = QPushButton("📏 CAD Ruler")
        self.btn_ruler.setObjectName("btn_secondary")
        self.btn_ruler.setCheckable(True)
        self.btn_ruler.toggled.connect(self._toggle_ruler)
        tbl.addWidget(self.btn_ruler)

        self.btn_ruler_clear = QPushButton("✕ Xóa thước")
        self.btn_ruler_clear.setObjectName("btn_secondary")
        self.btn_ruler_clear.clicked.connect(self.canvas.clear_ruler)
        tbl.addWidget(self.btn_ruler_clear)

        tbl.addStretch()

        self.btn_cam_iso = QPushButton("Iso")
        self.btn_cam_top = QPushButton("Top")
        self.btn_cam_section = QPushButton("Section")
        for b, preset in ((self.btn_cam_iso, "iso"), (self.btn_cam_top, "top"), (self.btn_cam_section, "section")):
            b.setObjectName("btn_secondary")
            b.clicked.connect(lambda _, pr=preset: self.canvas.set_camera_preset(pr))
            tbl.addWidget(b)
        outer.addWidget(tb)

        # ---- Main Split: Left Petrel Scene Tree + Right 3D Viewport ----
        body = QHBoxLayout()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(332)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        ctrl_panel = QFrame()
        ctrl_panel.setObjectName("reservoir_3d_controls")
        cl = QVBoxLayout(ctrl_panel)
        cl.setSpacing(7)

        models = self.scene_spec.get("models") or {}
        sm = self.scene_spec.get("summary_metrics") or {}
        self.lbl_info = QLabel(
            f"Giếng: {models.get('well_model')} | Vỉa: {models.get('reservoir_model')}\n"
            f"Biên: {models.get('boundary_model')}\n"
            f"k={sm.get('k_md')} mD | kh={sm.get('kh_md_ft')} mD·ft | S={sm.get('skin')}"
        )
        self.lbl_info.setWordWrap(True)
        self.lbl_info.setObjectName("reservoir_3d_summary")
        cl.addWidget(self.lbl_info)

        # Petrel Scene Tree (10 hierarchical layers + opacity sliders)
        gb_tree = QGroupBox("Petrel Scene Tree (10 Lớp & Độ Mờ)")
        trl = QVBoxLayout(gb_tree)
        self.tree_scene_layers = QTreeWidget()
        self.tree_scene_layers.setObjectName("tree_scene_layers")
        self.tree_scene_layers.setHeaderLabels(["Lớp 3D", "Opacity"])
        self.tree_scene_layers.setColumnWidth(0, 195)
        self.tree_scene_layers.setFixedHeight(215)
        self._layer_items: Dict[str, QTreeWidgetItem] = {}
        self._layer_opacity_sliders: Dict[str, QSlider] = {}
        for l_key, l_label in SCENE_LAYER_DEFS:
            item = QTreeWidgetItem([l_label, ""])
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(0, Qt.CheckState.Checked if self.canvas.state.layer_visible.get(l_key, True) else Qt.CheckState.Unchecked)
            self.tree_scene_layers.addTopLevelItem(item)
            op_s = QSlider(Qt.Orientation.Horizontal)
            op_s.setRange(10, 100)
            op_s.setValue(int(self.canvas.state.layer_opacity.get(l_key, 1.0) * 100))
            op_s.setFixedWidth(72)
            op_s.valueChanged.connect(lambda v, k=l_key: self._set_layer_opacity(k, v))
            self.tree_scene_layers.setItemWidget(item, 1, op_s)
            self._layer_items[l_key] = item
            self._layer_opacity_sliders[l_key] = op_s
        self.tree_scene_layers.itemChanged.connect(self._sync_tree_visibility)
        trl.addWidget(self.tree_scene_layers)
        cl.addWidget(gb_tree)

        # Property Inspector, Grid Mode, Quality & Colormap
        gb_prop = QGroupBox("Thuộc Tính, Lưới & Bảng Màu")
        pl = QVBoxLayout(gb_prop)
        self.cmb_property = QComboBox()
        for k, (lbl_p, u_p) in PROPERTY_META.items():
            self.cmb_property.addItem(f"{lbl_p} [{u_p}]", k)
        self.cmb_property.currentIndexChanged.connect(self._sync_petrel_opts)

        self.cmb_colormap = QComboBox()
        for k, lbl_c in COLORMAP_LABELS:
            self.cmb_colormap.addItem(lbl_c, k)
        self.cmb_colormap.currentIndexChanged.connect(self._sync_petrel_opts)

        self.cmb_grid_mode = QComboBox()
        self.cmb_grid_mode.addItem("Corner-Point + LGR (Structured)", "lgr")
        self.cmb_grid_mode.addItem("PEBI / Voronoi (Unstructured 2.5D)", "pebi")
        self.cmb_grid_mode.currentIndexChanged.connect(self._rebuild_mesh)

        self.cmb_quality = QComboBox()
        self.cmb_quality.addItem("Standard (48×48×12)", "standard")
        self.cmb_quality.addItem("Fine (80×80×18)", "fine")
        self.cmb_quality.addItem("High Workstation (120×120×24)", "high")
        self.cmb_quality.addItem("Ultra (200×200×40 — 1.6M cells)", "ultra")
        idx_q = self.cmb_quality.findData(self.canvas.state.quality)
        if idx_q >= 0:
            self.cmb_quality.setCurrentIndex(idx_q)
        self.cmb_quality.currentIndexChanged.connect(self._rebuild_mesh)

        self.cmb_cutaway = QComboBox()
        self.cmb_cutaway.addItem("Chair Cutaway (Petrel)", "chair")
        self.cmb_cutaway.addItem("I-J-K Box Sub-volume", "box")
        self.cmb_cutaway.addItem("Fence Diagram (I/J)", "fence")
        self.cmb_cutaway.currentIndexChanged.connect(self._sync_petrel_opts)

        for lbl_t, wdg in (
            ("Thuộc tính:", self.cmb_property),
            ("Bảng màu (6 LUT):", self.cmb_colormap),
            ("Chế độ lưới:", self.cmb_grid_mode),
            ("Độ phân giải:", self.cmb_quality),
            ("Kiểu cắt 3D:", self.cmb_cutaway),
        ):
            pl.addWidget(QLabel(lbl_t))
            pl.addWidget(wdg)

        self.slider_clamp_min = QSlider(Qt.Orientation.Horizontal)
        self.slider_clamp_max = QSlider(Qt.Orientation.Horizontal)
        self.slider_clamp_min.setRange(0, 90)
        self.slider_clamp_min.setValue(0)
        self.slider_clamp_max.setRange(10, 100)
        self.slider_clamp_max.setValue(100)
        self.slider_clamp_min.valueChanged.connect(self._sync_clamp)
        self.slider_clamp_max.valueChanged.connect(self._sync_clamp)
        for lbl_c, sld in (("Clamp Min", self.slider_clamp_min), ("Clamp Max", self.slider_clamp_max)):
            r = QHBoxLayout()
            r.addWidget(QLabel(lbl_c))
            r.addWidget(sld)
            pl.addLayout(r)
        cl.addWidget(gb_prop)

        # Legacy-named Layer Checkboxes (synchronized with Scene Tree for full backward compat)
        gb_leg = QGroupBox("Bật / Tắt Nhanh & Overlay")
        ll = QVBoxLayout(gb_leg)
        self.chk_layer_matrix = QCheckBox("Khối vỉa 3D (Matrix)")
        self.chk_layer_fractures = QCheckBox("Khe nứt & DFN")
        self.chk_layer_faults = QCheckBox("Đứt gãy & Biên địa chất")
        self.chk_layer_pressure = QCheckBox("Đường đẳng áp / Iso-Contours")
        self.chk_layer_wellbore = QCheckBox("Giếng & Skin Halo")
        self.chk_gridlines = QCheckBox("Viền lưới fwidth() (Quad/PEBI)")
        self.chk_axes_cage = QCheckBox("Khung thước 3D & La bàn UCS")
        for chk in (
            self.chk_layer_matrix,
            self.chk_layer_fractures,
            self.chk_layer_faults,
            self.chk_layer_pressure,
            self.chk_layer_wellbore,
            self.chk_gridlines,
            self.chk_axes_cage,
        ):
            chk.setChecked(True)
            chk.toggled.connect(self._sync_layers)
            ll.addWidget(chk)
        cl.addWidget(gb_leg)

        # Dual I/J/K Slicers, Arbitrary Fence Cross-Section & Z-Scale (1x..25x)
        gb_s = QGroupBox("Cắt Lớp I/J/K, Mặt Cắt Tự Do & Z-Scale")
        sl = QVBoxLayout(gb_s)
        self.slider_slice_x = QSlider(Qt.Orientation.Horizontal)
        self.slider_slice_y = QSlider(Qt.Orientation.Horizontal)
        self.slider_slice_z = QSlider(Qt.Orientation.Horizontal)
        self.slider_z_scale = QSlider(Qt.Orientation.Horizontal)
        self.chk_clip_plane = QCheckBox("Bật mặt cắt chéo tùy ý (Cross-Section)")
        self.chk_clip_plane.toggled.connect(self._sync_clip)
        self.slider_clip_az = QSlider(Qt.Orientation.Horizontal)
        self.slider_clip_off = QSlider(Qt.Orientation.Horizontal)
        for lbl_txt, sld, init_v, lo, hi in (
            ("Slice I", self.slider_slice_x, 58, 12, 100),
            ("Slice J", self.slider_slice_y, 58, 12, 100),
            ("Slice K", self.slider_slice_z, 58, 12, 100),
            ("Z-Scale (x)", self.slider_z_scale, 10, 4, 40),
        ):
            sld.setRange(lo, hi)
            sld.setValue(init_v)
            sld.valueChanged.connect(self._sync_slices)
            row = QHBoxLayout()
            row.addWidget(QLabel(lbl_txt))
            row.addWidget(sld)
            sl.addLayout(row)
        sl.addWidget(self.chk_clip_plane)
        for lbl_txt, sld, init_v, lo, hi in (
            ("Góc cắt (°)", self.slider_clip_az, 35, 0, 360),
            ("Vị trí cắt", self.slider_clip_off, 0, -90, 90),
        ):
            sld.setRange(lo, hi)
            sld.setValue(init_v)
            sld.valueChanged.connect(self._sync_clip)
            row = QHBoxLayout()
            row.addWidget(QLabel(lbl_txt))
            row.addWidget(sld)
            sl.addLayout(row)
        cl.addWidget(gb_s)

        # Logarithmic Time-Lapse Scrubber (1e-3 .. 1e4 hr)
        gb_t = QGroupBox("Lan Truyền Áp Suất (Log Time-Lapse)")
        tl = QVBoxLayout(gb_t)
        self.lbl_time = QLabel("t = 100.00 hr")
        self.slider_time = QSlider(Qt.Orientation.Horizontal)
        self.slider_time.setRange(0, 100)
        self.slider_time.setValue(71)  # ~100 hr on log10(-3..4)
        self.slider_time.valueChanged.connect(self._sync_time)
        self.btn_play_time = QPushButton("▶ Play / Pause Loop")
        self.btn_play_time.setObjectName("btn_secondary")
        self.btn_play_time.clicked.connect(self._toggle_play)
        tl.addWidget(self.lbl_time)
        tl.addWidget(self.slider_time)
        tl.addWidget(self.btn_play_time)
        cl.addWidget(gb_t)

        # Exports (4K PNG / .GLB / .OBJ / .GLTF / WebGL2)
        gb_exp = QGroupBox("Xuất Mô Hình & Snapshot 4K")
        el = QVBoxLayout(gb_exp)
        self.btn_export_png = QPushButton("📷 Xuất Ảnh 4K PNG (3840×2160)")
        self.btn_export_glb = QPushButton("🧱 Xuất Binary .GLB (glTF 2.0)")
        self.btn_export_obj = QPushButton("📐 Xuất Quad/PEBI .OBJ")
        self.btn_export_gltf = QPushButton("📦 Xuất Legacy .gltf")
        self.btn_open_webgl = QPushButton("🌐 Mở WebGL2 Studio HTML5")
        self.btn_open_webgl.setObjectName("btn_success")
        self.btn_export_png.clicked.connect(self._export_png_dialog)
        self.btn_export_glb.clicked.connect(self._export_glb_dialog)
        self.btn_export_obj.clicked.connect(self._export_obj_dialog)
        self.btn_export_gltf.clicked.connect(self._export_gltf_dialog)
        self.btn_open_webgl.clicked.connect(self._open_webgl_browser)
        for b in (self.btn_export_png, self.btn_export_glb, self.btn_export_obj, self.btn_export_gltf, self.btn_open_webgl):
            el.addWidget(b)
        cl.addWidget(gb_exp)
        cl.addStretch()
        scroll.setWidget(ctrl_panel)

        right = QVBoxLayout()
        right.addWidget(self.canvas, stretch=1)
        self.lbl_cell_probe = QLabel("Di chuột lên mô hình để soi thông số (I, J, K, X, Y, Z, P, k, φ, |v|) — Bật CAD Ruler để đo 3D...")
        self.lbl_cell_probe.setObjectName("reservoir_3d_cell_probe")
        right.addWidget(self.lbl_cell_probe)
        self.canvas.cell_hovered_signal.connect(self.lbl_cell_probe.setText)
        self.canvas.ruler_updated_signal.connect(self.lbl_cell_probe.setText)

        body.addWidget(scroll)
        body.addLayout(right, stretch=1)
        outer.addLayout(body, stretch=1)

        # Apply optional intent overrides passed from Chat Router (Phase 3E)
        if grid_mode in ("lgr", "pebi"):
            idx_g = self.cmb_grid_mode.findData(grid_mode)
            if idx_g >= 0:
                self.cmb_grid_mode.setCurrentIndex(idx_g)
        if render_mode in RENDER_MODE_NAMES:
            idx_r = self.cmb_render_mode.findData(render_mode)
            if idx_r >= 0:
                self.cmb_render_mode.setCurrentIndex(idx_r)
        if viewport_layout in (1, 2, 4):
            idx_l = self.cmb_layout.findData(viewport_layout)
            if idx_l >= 0:
                self.cmb_layout.setCurrentIndex(idx_l)
        if enable_cross_section:
            self.chk_clip_plane.setChecked(True)
        if highlight_layer == "faults":
            self._set_tree_checked("sealing_faults", True)
        elif highlight_layer == "fractures":
            self._set_tree_checked("hydraulic_fractures", True)
            self._set_tree_checked("dfn", True)
        elif highlight_layer == "iso_surfaces":
            self._set_tree_checked("iso_surfaces", True)
        elif highlight_layer == "streamlines":
            self._set_tree_checked("streamlines", True)

    def _set_tree_checked(self, key: str, checked: bool) -> None:
        item = self._layer_items.get(key)
        if item is not None:
            item.setCheckState(0, Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)

    def _sync_cad_toolbar(self) -> None:
        self.canvas.viewport_layout = int(self.cmb_layout.currentData() or 1)
        self.canvas.render_mode = str(self.cmb_render_mode.currentData() or "shaded_mesh")

    def _toggle_ortho(self, checked: bool) -> None:
        self.canvas.ortho_mode = checked
        self.btn_ortho.setText("Orthographic" if checked else "Perspective")
        self.btn_ortho.setObjectName("btn_cad_active" if checked else "btn_secondary")
        self.btn_ortho.style().unpolish(self.btn_ortho)
        self.btn_ortho.style().polish(self.btn_ortho)

    def _toggle_ruler(self, checked: bool) -> None:
        self.canvas.ruler_active = checked
        self.btn_ruler.setObjectName("btn_cad_active" if checked else "btn_secondary")
        self.btn_ruler.style().unpolish(self.btn_ruler)
        self.btn_ruler.style().polish(self.btn_ruler)
        if checked:
            self.lbl_cell_probe.setText("CAD Ruler ON: nhấn 2 điểm trên mô hình để đo ΔX, ΔY, ΔZ, Distance, Dip & Azimuth.")

    def _set_layer_opacity(self, key: str, val_pct: int) -> None:
        self.canvas.state.layer_opacity[key] = float(np.clip(val_pct / 100.0, 0.05, 1.0))
        self.canvas._repaint_all()

    def _sync_tree_visibility(self) -> None:
        for k, item in self._layer_items.items():
            self.canvas.state.layer_visible[k] = item.checkState(0) == Qt.CheckState.Checked
        self.canvas._repaint_all()

    def _sync_petrel_opts(self) -> None:
        self.canvas.state.property_mode = str(self.cmb_property.currentData() or "pressure")
        self.canvas.state.colormap_name = str(self.cmb_colormap.currentData() or "petrel_rainbow")
        self.canvas.state.cutaway_mode = str(self.cmb_cutaway.currentData() or "chair")
        self.canvas.refresh_grid_buffer()

    def _sync_clamp(self) -> None:
        lo = self.slider_clamp_min.value() / 100.0
        hi = max(lo + 0.02, self.slider_clamp_max.value() / 100.0)
        self.canvas.state.clamp_min = lo
        self.canvas.state.clamp_max = min(1.0, hi)
        self.canvas._repaint_all()

    def _rebuild_mesh(self) -> None:
        q_name = str(self.cmb_quality.currentData() or "standard")
        g_mode = str(self.cmb_grid_mode.currentData() or "lgr")
        self.canvas.set_scene(self.scene_spec, quality=q_name, grid_mode=g_mode)

    def _sync_layers(self) -> None:
        st = self.canvas.state
        st.layer_visible["grid_mesh"] = self.chk_layer_matrix.isChecked()
        st.layer_visible["hydraulic_fractures"] = self.chk_layer_fractures.isChecked()
        st.layer_visible["dfn"] = self.chk_layer_fractures.isChecked()
        st.layer_visible["sealing_faults"] = self.chk_layer_faults.isChecked()
        st.layer_visible["constant_pressure"] = self.chk_layer_faults.isChecked()
        st.layer_visible["wellbore"] = self.chk_layer_wellbore.isChecked()
        st.show_contours = self.chk_layer_pressure.isChecked()
        st.show_gridlines = self.chk_gridlines.isChecked()
        st.show_axes_cage = self.chk_axes_cage.isChecked()
        st.layer_visible["annotations"] = self.chk_axes_cage.isChecked()
        self.canvas._repaint_all()

    def _sync_slices(self) -> None:
        st = self.canvas.state
        st.i_max_frac = self.slider_slice_x.value() / 100.0
        st.j_max_frac = self.slider_slice_y.value() / 100.0
        st.k_max_frac = self.slider_slice_z.value() / 100.0
        st.z_exag_mult = self.slider_z_scale.value() / 10.0  # 1.0x .. 25.0x
        self.canvas.refresh_grid_buffer()

    def _sync_clip(self) -> None:
        st = self.canvas.state
        st.clip_enabled = self.chk_clip_plane.isChecked()
        st.clip_azimuth_deg = float(self.slider_clip_az.value())
        st.clip_offset_frac = self.slider_clip_off.value() / 100.0
        self.canvas._repaint_all()

    def _sync_time(self) -> None:
        frac = self.slider_time.value() / 100.0
        t_hr = 10.0 ** (-3.0 + 7.0 * frac)
        self.lbl_time.setText(f"t = {t_hr:.3g} hr")
        self.canvas.update_transient_time(t_hr, rebuild_iso=True, rebuild_streams=True)

    def _toggle_play(self) -> None:
        if self._play_timer.isActive():
            self._play_timer.stop()
        else:
            self._play_timer.start()

    def _advance_time(self) -> None:
        nxt = self.slider_time.value() + 2
        if nxt > self.slider_time.maximum():
            nxt = 0
        self.slider_time.setValue(nxt)

    def save_snapshot_png(self, output_path: str, width: Optional[int] = None, height: Optional[int] = None) -> bool:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        img = self.canvas.render_to_image(width=width, height=height)
        return img.save(output_path, "PNG")

    def _export_png_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Lưu ảnh 4K PNG", "pta_petrel_autocad_4k.png", "PNG Image (*.png)")
        if path and self.save_snapshot_png(path, width=3840, height=2160):
            QMessageBox.information(self, "Đã Xuất 4K PNG", f"Đã lưu ảnh 3D tại:\n{path}")

    def _export_glb_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Lưu mô hình Binary .GLB", "pta_petrel_autocad.glb", "GLB Binary (*.glb)")
        if path and self.canvas.state.grid_buffer.size > 0:
            _, _, norm_s, z_s = self.canvas.state.norm_params()
            export_mesh_to_glb(self.canvas.state.grid_buffer, path, z_exaggeration=max(z_s, 1.0))
            QMessageBox.information(self, "Đã Xuất .GLB", f"Đã lưu tệp glTF 2.0 binary (.glb) tại:\n{path}")

    def _export_obj_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Lưu mô hình Wavefront .OBJ", "pta_petrel_autocad.obj", "Wavefront OBJ (*.obj)")
        if path and self.canvas.state.grid_buffer.size > 0:
            _, _, _ns, z_s = self.canvas.state.norm_params()
            export_mesh_to_obj(
                self.canvas.state.grid_buffer,
                path,
                z_exaggeration=max(z_s, 1.0),
                as_quads=(self.canvas.state.grid_mode != "pebi"),
            )
            QMessageBox.information(self, "Đã Xuất .OBJ", f"Đã lưu tệp Wavefront .OBJ tại:\n{path}")

    def _export_gltf_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Lưu mô hình Legacy glTF 2.0", "pta_petrel_3d.gltf", "glTF 2.0 (*.gltf)")
        if path:
            export_scene_to_gltf(self.scene_spec, path)
            QMessageBox.information(self, "Đã Xuất glTF 2.0", f"Đã lưu tệp glTF 2.0 tại:\n{path}")

    def _open_webgl_browser(self) -> None:
        html = render_threejs_webgl_html(self.scene_spec)
        out = os.path.join(tempfile.gettempdir(), "pta_petrel_autocad_3d_studio.html")
        with open(out, "w", encoding="utf-8") as f:
            f.write(html)
        webbrowser.open(f"file:///{out.replace(os.sep, '/')}")

    def closeEvent(self, event) -> None:
        self._play_timer.stop()
        self.canvas.cleanup_gl()
        super().closeEvent(event)
