"""
Chat Intent Router for On-Demand 3D Reservoir View (Phase 4 — Pure Python).
Detects Vietnamese / English user requests to open or update the interactive 3D reservoir model,
extracting optional camera preset (`iso` / `top` / `section`) and layer focus (`faults` / `fractures` / `pressure` / `wellbore`).
Explicitly avoids false positives on Eclipse `.DATA` simulation export or 3D seismic-only questions.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

_NEGATION_OR_EXPORT_RE = re.compile(
    r"(\.data\b|eclipse|(?:xuất|xuat|export)\s+.*petrel|petrel\s+export|deck|xuat\s+file\s+data|xuất\s+file\s+data|tệp\s+\.data|chỉ\s+xuất\s+excel|export\s+excel|không\s+cần\s+3d|đừng\s+mở\s+3d|don't\s+show\s+3d|no\s+3d)",
    re.IGNORECASE,
)

_INTENT_3D_RE = re.compile(
    r"("
    r"mô\s+hình\s+3d|mo\s+hinh\s+3d|"
    r"vẽ\s+.*3d|ve\s+.*3d|"
    r"hiển\s+thị\s+.*3d|hien\s+thi\s+.*3d|"
    r"mở\s+.*3d|mo\s+.*3d|"
    r"xem\s+.*3d|"
    r"đứt\s+gãy\s+3d|dut\s+gay\s+3d|"
    r"vỉa\s+3d|via\s+3d|"
    r"show\s+.*3d|open\s+.*3d|render\s+.*3d|display\s+.*3d|plot\s+.*3d|3d\s+reservoir|3d\s+view|3d\s+model|3d\s+fault|"
    r"bật\s+lưới\s+mịn|bat\s+luoi\s+min|lưới\s+lgr|luoi\s+lgr|pebi\s*voronoi|lưới\s+pebi|luoi\s+pebi|"
    r"cắt\s+mặt\s+cắt\s+qua\s+đứt\s+gãy|cat\s+mat\s+cat\s+qua\s+dut\s+gay|"
    r"streamline.*đường\s+dòng|đường\s+dòng.*3d|mặt\s+đẳng\s+áp.*iso|iso-surface|"
    r"4\s+cửa\s+sổ\s+cad|quad\s+view|4-pane"
    r")",
    re.IGNORECASE,
)


def _empty_intent(reason: str) -> Dict[str, Any]:
    return {
        "matched": False,
        "camera_preset": "iso",
        "highlight_layer": None,
        "grid_mode": None,
        "render_mode": None,
        "viewport_layout": None,
        "quality": None,
        "enable_cross_section": False,
        "reason": reason,
    }


def detect_3d_reservoir_intent(text: str) -> Dict[str, Any]:
    """
    Parse a chat message for on-demand Petrel x AutoCAD 3D reservoir visualization intent.
    Returns dict with legacy keys (`matched`, `camera_preset`, `highlight_layer`, `reason`)
    plus additive Phase 3E options (`grid_mode`, `render_mode`, `viewport_layout`, `quality`,
    `enable_cross_section`).
    """
    raw = (text or "").strip()
    if not raw:
        return _empty_intent("empty_text")

    if _NEGATION_OR_EXPORT_RE.search(raw):
        return _empty_intent("excluded_export_or_negation")

    if not _INTENT_3D_RE.search(raw):
        return _empty_intent("no_action_pattern")

    low = raw.lower()
    camera = "iso"
    if any(k in low for k in ("top-down", "top down", "từ trên xuống", "mặt bằng", "map view", "bản đồ")):
        camera = "top"
    elif any(k in low for k in ("mặt cắt", "cross-section", "cross section", "cắt ngang", "side view", "chiều sâu")):
        camera = "section"

    highlight: Optional[str] = None
    if any(k in low for k in ("iso-surface", "isosurface", "mặt đẳng áp", "mat dang ap")):
        highlight = "iso_surfaces"
    elif any(k in low for k in ("streamline", "đường dòng", "duong dong")):
        highlight = "streamlines"
    elif any(k in low for k in ("đứt gãy", "dut gay", "fault", "chắn kín", "biên")):
        highlight = "faults"
    elif any(k in low for k in ("khe nứt", "khe nut", "nứt nẻ", "fracture", "dfn")):
        highlight = "fractures"
    elif any(k in low for k in ("áp suất", "ap suat", "pressure", "diffusion", "lan truyền")):
        highlight = "pressure"
    elif any(k in low for k in ("giếng", "wellbore", "skin", "ngang", "horizontal")):
        highlight = "wellbore"

    grid_mode: Optional[str] = None
    if any(k in low for k in ("pebi", "voronoi")):
        grid_mode = "pebi"
    elif any(k in low for k in ("lgr", "lưới mịn", "luoi min", "chi tiết", "chi tiet", "siêu mịn", "sieu min")):
        grid_mode = "lgr"

    render_mode: Optional[str] = None
    if any(k in low for k in ("blueprint", "wireframe", "autocad")):
        render_mode = "autocad_blueprint"
    elif any(k in low for k in ("x-ray", "xray", "trong suốt", "trong suot", "ghosted")):
        render_mode = "xray_ghosted"
    elif any(k in low for k in ("contoured", "đồng mức", "dong muc")):
        render_mode = "smooth_contoured"

    viewport_layout: Optional[int] = None
    if any(k in low for k in ("4 cửa sổ", "4 cua so", "bốn cửa sổ", "4-pane", "4 pane", "quad view", "quad-view")):
        viewport_layout = 4
    elif any(k in low for k in ("2 cửa sổ", "2 cua so", "2-pane", "2 pane")):
        viewport_layout = 2

    quality: Optional[str] = None
    if any(k in low for k in ("ultra", "siêu mịn", "sieu min")):
        quality = "ultra"
    elif any(k in low for k in ("chi tiết", "chi tiet", "lưới mịn", "luoi min", "lgr")):
        quality = "high"

    enable_cross = any(
        k in low for k in ("cắt mặt cắt", "cat mat cat", "mặt cắt qua đứt gãy", "cross-section", "cross section")
    )

    return {
        "matched": True,
        "camera_preset": camera,
        "highlight_layer": highlight,
        "grid_mode": grid_mode,
        "render_mode": render_mode,
        "viewport_layout": viewport_layout,
        "quality": quality,
        "enable_cross_section": enable_cross,
        "reason": "matched_3d_reservoir_intent",
    }
