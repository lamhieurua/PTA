"""
Custom GLSL Shader Library & High-Fidelity Subsurface Entity Builders (Phase 3B).
Pure Python / NumPy — ZERO PyQt6 imports (Layer 1).

Provides dual-target GLSL shaders:
- Desktop GPU OpenGL 4.1 Core (`#version 410 core`) for PyQt6 QOpenGLWidget (RTX 4060)
- Browser WebGL2 (`#version 300 es`) for standalone/Flask interactive studio

Shaders:
1. `CellGridShader`: anti-aliased quad/PEBI borders via `fwidth()`, smooth iso-contour lines,
   6 GPU scientific colormaps, live clamp [min, max], real-time Z-scale, arbitrary clip plane,
   and 4 render modes (Shaded+FineMesh, Smooth/Contoured, AutoCAD Blueprint, X-Ray Ghosted).
2. `IsoShellShader`: glossy Fresnel rim-highlighted translucent 3D iso-pressure shells.
3. `AquiferCausticShader`: animated GLSL hydrodynamic ripples for constant-pressure boundaries.
4. `StreamlineShader`: animated glowing directional pulses traveling along 3D streamlines.
5. `SolidEntityShader`: Blinn-Phong metallic/matte shader for wellbore, faults, fractures & CAD rulers.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

COLORMAP_NAMES: Tuple[str, ...] = (
    "petrel_rainbow",
    "turbo",
    "viridis",
    "magma",
    "seismic",
    "perm_log",
)

RENDER_MODE_NAMES: Tuple[str, ...] = (
    "shaded_mesh",
    "smooth_contoured",
    "autocad_blueprint",
    "xray_ghosted",
)

# ==================== SHARED GLSL COLORMAP & LIGHTING SNIPPET ====================
_GLSL_COLORMAP_FN = """
vec3 sampleColormap(float rawT, int cmapId) {
    float t = clamp(rawT, 0.0, 1.0);
    if (cmapId == 5) {
        // Permeability log-scale perceptually enhanced ramp
        t = pow(max(t, 1e-4), 0.55);
    }
    if (cmapId == 1) {
        // Google Turbo colormap
        const vec4 kRedVec4 = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
        const vec4 kGreenVec4 = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
        const vec4 kBlueVec4 = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
        const vec2 kRedVec2 = vec2(-152.94239396, 59.28637943);
        const vec2 kGreenVec2 = vec2(4.27729857, 2.82956604);
        const vec2 kBlueVec2 = vec2(-89.90310912, 27.34824973);
        vec4 v4 = vec4(1.0, t, t * t, t * t * t);
        vec2 v2 = v4.zw * v4.z;
        return clamp(vec3(
            dot(v4, kRedVec4) + dot(v2, kRedVec2),
            dot(v4, kGreenVec4) + dot(v2, kGreenVec2),
            dot(v4, kBlueVec4) + dot(v2, kBlueVec2)
        ), 0.0, 1.0);
    }
    if (cmapId == 2) {
        // Viridis
        vec3 c0 = vec3(0.267, 0.005, 0.329);
        vec3 c1 = vec3(0.230, 0.322, 0.546);
        vec3 c2 = vec3(0.128, 0.567, 0.551);
        vec3 c3 = vec3(0.369, 0.789, 0.383);
        vec3 c4 = vec3(0.993, 0.906, 0.144);
        if (t < 0.25) return mix(c0, c1, t * 4.0);
        if (t < 0.50) return mix(c1, c2, (t - 0.25) * 4.0);
        if (t < 0.75) return mix(c2, c3, (t - 0.50) * 4.0);
        return mix(c3, c4, (t - 0.75) * 4.0);
    }
    if (cmapId == 3) {
        // Magma
        vec3 c0 = vec3(0.002, 0.000, 0.014);
        vec3 c1 = vec3(0.232, 0.059, 0.439);
        vec3 c2 = vec3(0.550, 0.161, 0.506);
        vec3 c3 = vec3(0.871, 0.289, 0.409);
        vec3 c4 = vec3(0.987, 0.991, 0.750);
        if (t < 0.25) return mix(c0, c1, t * 4.0);
        if (t < 0.50) return mix(c1, c2, (t - 0.25) * 4.0);
        if (t < 0.75) return mix(c2, c3, (t - 0.50) * 4.0);
        return mix(c3, c4, (t - 0.75) * 4.0);
    }
    if (cmapId == 4) {
        // Seismic (Red - White - Blue)
        vec3 c0 = vec3(0.05, 0.12, 0.65);
        vec3 c1 = vec3(0.22, 0.46, 0.93);
        vec3 c2 = vec3(0.96, 0.96, 0.98);
        vec3 c3 = vec3(0.93, 0.32, 0.24);
        vec3 c4 = vec3(0.68, 0.08, 0.12);
        if (t < 0.25) return mix(c0, c1, t * 4.0);
        if (t < 0.50) return mix(c1, c2, (t - 0.25) * 4.0);
        if (t < 0.75) return mix(c2, c3, (t - 0.50) * 4.0);
        return mix(c3, c4, (t - 0.75) * 4.0);
    }
    // Default (0 & 5): Classic E&P Petrel Rainbow
    vec3 r0 = vec3(0.07, 0.22, 0.78);
    vec3 r1 = vec3(0.05, 0.68, 0.94);
    vec3 r2 = vec3(0.14, 0.80, 0.36);
    vec3 r3 = vec3(0.94, 0.86, 0.12);
    vec3 r4 = vec3(0.98, 0.48, 0.08);
    vec3 r5 = vec3(0.84, 0.13, 0.18);
    if (t < 0.20) return mix(r0, r1, t / 0.20);
    if (t < 0.45) return mix(r1, r2, (t - 0.20) / 0.25);
    if (t < 0.68) return mix(r2, r3, (t - 0.45) / 0.23);
    if (t < 0.85) return mix(r3, r4, (t - 0.68) / 0.17);
    return mix(r4, r5, (t - 0.85) / 0.15);
}
"""


def get_cell_grid_shader_sources(target: str = "gl410") -> Tuple[str, str]:
    """
    Razor-sharp anti-aliased quad/PEBI grid shader using fwidth() screen-space derivatives.
    Zero messy diagonal triangle lines; supports real-time Z-Scale, arbitrary clip plane,
    6 GPU colormaps, live min/max clamp, iso-pressure contours, and 4 render modes.
    """
    header = "#version 410 core\n" if target == "gl410" else "#version 300 es\nprecision highp float;\nprecision highp int;\n"
    vs = header + """
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNorm;
layout(location = 2) in vec2 aUV;
layout(location = 3) in float aScalar;
layout(location = 4) in float aFaceId;

uniform mat4 uMVP;
uniform float uZScale;
uniform vec3 uCenter;
uniform float uNormScale;

out vec3 vWorldPos;
out vec3 vNorm;
out vec2 vUV;
out float vScalar;
out float vFaceId;

void main() {
    vec3 p = vec3((aPos.x - uCenter.x) * uNormScale, (aPos.y - uCenter.y) * uNormScale, (aPos.z - uCenter.z) * uZScale * uNormScale);
    vec3 n = vec3(aNorm.x, aNorm.y, aNorm.z / max(uZScale, 0.1));
    vWorldPos = p;
    vNorm = normalize(n);
    vUV = aUV;
    vScalar = aScalar;
    vFaceId = aFaceId;
    gl_Position = uMVP * vec4(p, 1.0);
}
"""
    fs = header + _GLSL_COLORMAP_FN + """
in vec3 vWorldPos;
in vec3 vNorm;
in vec2 vUV;
in float vScalar;
in float vFaceId;

uniform float uValMin;
uniform float uValMax;
uniform float uClampMin;
uniform float uClampMax;
uniform int uColormap;
uniform int uRenderMode;      // 0: Shaded+Mesh, 1: Smooth+Contours, 2: AutoCAD Blueprint, 3: X-Ray Ghosted
uniform float uShowGrid;      // 0.0 or 1.0
uniform float uShowContours;  // 0.0 or 1.0
uniform float uContourCount;  // e.g., 10.0
uniform float uOpacity;       // layer opacity [0..1]
uniform int uIsPebi;          // 1 if PEBI polygonal edge-distance UV encoding
uniform vec3 uCamPos;
uniform int uClipEnabled;
uniform vec4 uClipPlane;      // (nx, ny, nz, d)

out vec4 fragColor;

void main() {
    if (uClipEnabled == 1) {
        float distPlane = dot(vWorldPos, uClipPlane.xyz) - uClipPlane.w;
        if (distPlane > 0.0) discard;
    }

    float lo = mix(uValMin, uValMax, uClampMin);
    float hi = mix(uValMin, uValMax, max(uClampMax, uClampMin + 0.005));
    float normS = clamp((vScalar - lo) / max(hi - lo, 1e-6), 0.0, 1.0);
    vec3 baseCol = sampleColormap(normS, uColormap);

    // Subtle geological shading (dual key + fill + rim)
    vec3 N = normalize(gl_FrontFacing ? vNorm : -vNorm);
    vec3 V = normalize(uCamPos - vWorldPos);
    vec3 L1 = normalize(vec3(0.55, -0.48, 0.78));
    vec3 L2 = normalize(vec3(-0.62, 0.58, 0.42));
    float diff1 = max(dot(N, L1), 0.0);
    float diff2 = max(dot(N, L2), 0.0) * 0.35;
    float spec = pow(max(dot(N, normalize(L1 + V)), 0.0), 34.0) * 0.16;
    float shade = 0.54 + 0.50 * diff1 + 0.28 * diff2;

    // Anti-aliased razor-thin quad/PEBI border using screen-space derivatives fwidth()
    float gridMask = 0.0;
    if (uShowGrid > 0.5 || uRenderMode == 2) {
        if (uIsPebi == 1) {
            float fw = max(fwidth(vUV.x), 1e-5);
            gridMask = 1.0 - smoothstep(0.0, fw * 1.45, vUV.x);
        } else {
            vec2 edgeDist = min(vUV, 1.0 - vUV);
            vec2 fw = max(fwidth(vUV), vec2(1e-5));
            vec2 lines = smoothstep(vec2(0.0), fw * 1.25, edgeDist);
            gridMask = 1.0 - min(lines.x, lines.y);
        }
    }

    // Anti-aliased smooth iso-contour lines directly on the 3D surface
    float contourMask = 0.0;
    if (uShowContours > 0.5 || uRenderMode == 1) {
        float scaled = normS * max(uContourCount, 2.0);
        float frac = abs(fract(scaled - 0.5) - 0.5);
        float fwC = max(fwidth(scaled), 1e-4);
        contourMask = 1.0 - smoothstep(0.0, fwC * 1.35, frac);
    }

    if (uRenderMode == 2) {
        // AutoCAD Blueprint Wireframe: deep technical slate + razor-thin glowing cyan/amber quad mesh
        vec3 cadFill = vec3(0.03, 0.06, 0.12);
        vec3 cadWire = mix(vec3(0.08, 0.85, 0.96), vec3(0.98, 0.72, 0.16), normS);
        vec3 col = mix(cadFill, cadWire, gridMask);
        col = mix(col, vec3(0.95, 0.98, 1.0), contourMask * 0.45);
        fragColor = vec4(col, uOpacity * mix(0.68, 1.0, gridMask));
        return;
    }

    if (uRenderMode == 3) {
        // X-Ray / Ghosted Matrix: Fresnel glass shell
        float fresnel = pow(1.0 - max(abs(dot(N, V)), 0.0), 2.4);
        vec3 col = mix(baseCol * 0.85, vec3(0.62, 0.90, 1.0), fresnel * 0.55);
        col = mix(col, vec3(0.08, 0.14, 0.24), gridMask * 0.35);
        float alpha = clamp(uOpacity * (0.14 + 0.52 * fresnel + 0.22 * gridMask), 0.05, 0.85);
        fragColor = vec4(col, alpha);
        return;
    }

    // Mode 0 (Petrel Shaded + Fine Mesh) & Mode 1 (Smooth Gouraud / Contoured)
    vec3 lit = clamp(baseCol * shade + vec3(spec), 0.0, 1.0);
    if (uRenderMode == 0) {
        vec3 gridCol = vec3(0.05, 0.08, 0.13);
        lit = mix(lit, gridCol, gridMask * 0.58);
        lit = mix(lit, vec3(0.96, 0.98, 1.0), contourMask * 0.42);
    } else {
        lit = mix(lit, vec3(0.04, 0.06, 0.10), contourMask * 0.75);
        lit = mix(lit, vec3(0.08, 0.10, 0.15), gridMask * 0.12);
    }
    fragColor = vec4(lit, uOpacity);
}
"""
    return vs, fs


def get_solid_entity_shader_sources(target: str = "gl410") -> Tuple[str, str]:
    """Blinn-Phong metallic/matte shader for wellbore assembly, fractures, faults, DFN & CAD lines."""
    header = "#version 410 core\n" if target == "gl410" else "#version 300 es\nprecision highp float;\n"
    vs = header + """
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNorm;
layout(location = 2) in vec4 aCol;

uniform mat4 uMVP;
uniform float uZScale;
uniform vec3 uCenter;
uniform float uNormScale;

out vec3 vWorldPos;
out vec3 vNorm;
out vec4 vCol;

void main() {
    vec3 p = vec3((aPos.x - uCenter.x) * uNormScale, (aPos.y - uCenter.y) * uNormScale, (aPos.z - uCenter.z) * uZScale * uNormScale);
    vec3 n = vec3(aNorm.x, aNorm.y, aNorm.z / max(uZScale, 0.1));
    vWorldPos = p;
    vNorm = normalize(n);
    vCol = aCol;
    gl_Position = uMVP * vec4(p, 1.0);
}
"""
    fs = header + """
in vec3 vWorldPos;
in vec3 vNorm;
in vec4 vCol;

uniform float uTime;
uniform float uUseCaustics;   // 1.0 for animated aquifer constant-pressure boundary
uniform float uUseLighting;   // 0.0 for CAD lines / rulers
uniform float uOpacityMult;
uniform vec3 uCamPos;

out vec4 fragColor;

void main() {
    if (uUseLighting < 0.5) {
        fragColor = vec4(vCol.rgb, vCol.a * uOpacityMult);
        return;
    }
    vec3 N = normalize(gl_FrontFacing ? vNorm : -vNorm);
    vec3 V = normalize(uCamPos - vWorldPos);
    vec3 L = normalize(vec3(0.45, -0.55, 0.80));
    float diff = max(dot(N, L), 0.0);
    float spec = pow(max(dot(N, normalize(L + V)), 0.0), 48.0) * 0.42;
    vec3 col = vCol.rgb * (0.48 + 0.62 * diff) + vec3(spec);

    float alpha = vCol.a * uOpacityMult;
    if (uUseCaustics > 0.5) {
        float wave = 0.5 + 0.5 * sin(vWorldPos.x * 16.0 + vWorldPos.z * 20.0 - uTime * 3.0);
        float wave2 = 0.5 + 0.5 * cos(vWorldPos.y * 14.0 - vWorldPos.z * 12.0 + uTime * 2.2);
        float caustic = pow(wave * wave2, 1.6);
        col = mix(col, vec3(0.45, 0.96, 1.0), caustic * 0.62);
        alpha = clamp(alpha * (0.75 + 0.45 * caustic), 0.12, 0.85);
    }
    fragColor = vec4(clamp(col, 0.0, 1.0), alpha);
}
"""
    return vs, fs


def get_iso_shell_shader_sources(target: str = "gl410") -> Tuple[str, str]:
    """Fresnel rim-highlighted glossy translucent 3D iso-pressure shells."""
    header = "#version 410 core\n" if target == "gl410" else "#version 300 es\nprecision highp float;\n"
    vs = header + """
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNorm;
layout(location = 2) in vec4 aCol;

uniform mat4 uMVP;
uniform float uZScale;
uniform vec3 uCenter;
uniform float uNormScale;

out vec3 vWorldPos;
out vec3 vNorm;
out vec4 vCol;

void main() {
    vec3 p = vec3((aPos.x - uCenter.x) * uNormScale, (aPos.y - uCenter.y) * uNormScale, (aPos.z - uCenter.z) * uZScale * uNormScale);
    vWorldPos = p;
    vNorm = normalize(vec3(aNorm.x, aNorm.y, aNorm.z / max(uZScale, 0.1)));
    vCol = aCol;
    gl_Position = uMVP * vec4(p, 1.0);
}
"""
    fs = header + """
in vec3 vWorldPos;
in vec3 vNorm;
in vec4 vCol;

uniform float uOpacityMult;
uniform vec3 uCamPos;

out vec4 fragColor;

void main() {
    vec3 N = normalize(gl_FrontFacing ? vNorm : -vNorm);
    vec3 V = normalize(uCamPos - vWorldPos);
    float fresnel = pow(1.0 - max(abs(dot(N, V)), 0.0), 2.1);
    vec3 L = normalize(vec3(0.4, -0.5, 0.85));
    float spec = pow(max(dot(N, normalize(L + V)), 0.0), 56.0) * 0.55;
    vec3 col = clamp(vCol.rgb * (0.72 + 0.38 * fresnel) + vec3(spec), 0.0, 1.0);
    float alpha = clamp(vCol.a * uOpacityMult * (0.38 + 0.72 * fresnel), 0.05, 0.88);
    fragColor = vec4(col, alpha);
}
"""
    return vs, fs


def get_streamline_shader_sources(target: str = "gl410") -> Tuple[str, str]:
    """Animated glowing directional pulse shader traveling along 3D Darcy fluid streamlines."""
    header = "#version 410 core\n" if target == "gl410" else "#version 300 es\nprecision highp float;\n"
    vs = header + """
layout(location = 0) in vec3 aPos;
layout(location = 1) in float aFlowPhase;
layout(location = 2) in float aSpeedNorm;

uniform mat4 uMVP;
uniform float uZScale;
uniform vec3 uCenter;
uniform float uNormScale;

out float vPhase;
out float vSpeed;

void main() {
    vec3 p = vec3((aPos.x - uCenter.x) * uNormScale, (aPos.y - uCenter.y) * uNormScale, (aPos.z - uCenter.z) * uZScale * uNormScale);
    vPhase = aFlowPhase;
    vSpeed = aSpeedNorm;
    gl_Position = uMVP * vec4(p, 1.0);
}
"""
    fs = header + """
in float vPhase;
in float vSpeed;

uniform float uTime;
uniform float uOpacityMult;

out vec4 fragColor;

void main() {
    float wave = fract(vPhase * 2.5 - uTime * (0.75 + 0.85 * vSpeed));
    float pulse = smoothstep(0.60, 0.96, wave) * (1.0 - smoothstep(0.96, 1.0, wave));
    vec3 baseCol = mix(vec3(0.06, 0.56, 0.92), vec3(0.22, 0.98, 0.85), clamp(vSpeed, 0.0, 1.0));
    vec3 col = mix(baseCol * 0.58, vec3(0.92, 1.0, 1.0), pulse);
    float alpha = (0.34 + 0.66 * pulse) * uOpacityMult;
    fragColor = vec4(col, alpha);
}
"""
    return vs, fs


# ==================== HIGH-FIDELITY SUBSURFACE ENTITY BUILDERS ====================
def _hex_to_rgba(hex_c: str, alpha: float = 1.0) -> Tuple[float, float, float, float]:
    h = str(hex_c).lstrip("#")
    if len(h) == 6:
        return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0, float(alpha))
    return (0.7, 0.8, 0.9, float(alpha))


def _append_tube(
    out_list: List[List[float]],
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    radius: float,
    rgba: Tuple[float, float, float, float],
    segments: int = 18,
) -> None:
    """Append a capped 3D metallic cylinder segment with smooth vertex normals [x,y,z,nx,ny,nz,r,g,b,a]."""
    a = np.asarray(p0, dtype=np.float32)
    b = np.asarray(p1, dtype=np.float32)
    axis = b - a
    length = float(np.linalg.norm(axis))
    if length < 1e-4:
        return
    t = axis / length
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(t[0]) < 0.8 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
    u = np.cross(t, ref)
    u /= max(float(np.linalg.norm(u)), 1e-6)
    v = np.cross(t, u)

    r0, g0, b0, a0 = rgba
    for k in range(segments):
        ang0 = (2.0 * math.pi * k) / segments
        ang1 = (2.0 * math.pi * (k + 1)) / segments
        n0 = math.cos(ang0) * u + math.sin(ang0) * v
        n1 = math.cos(ang1) * u + math.sin(ang1) * v
        q0 = a + radius * n0
        q1 = a + radius * n1
        q2 = b + radius * n1
        q3 = b + radius * n0
        for pt, nn in ((q0, n0), (q1, n1), (q2, n1), (q0, n0), (q2, n1), (q3, n0)):
            out_list.append([float(pt[0]), float(pt[1]), float(pt[2]), float(nn[0]), float(nn[1]), float(nn[2]), r0, g0, b0, a0])


def _append_subdivided_quad(
    out_list: List[List[float]],
    c0: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    c3: np.ndarray,
    nu: int,
    nv: int,
    color_fn,
    roughness_amp: float = 0.0,
    seed: int = 11,
) -> None:
    rng = np.random.default_rng(seed)
    n_base = np.cross(c1 - c0, c3 - c0)
    n_base /= max(float(np.linalg.norm(n_base)), 1e-6)
    grid = np.empty((nu + 1, nv + 1, 3), dtype=np.float32)
    for i in range(nu + 1):
        u = i / nu
        p_bot = (1 - u) * c0 + u * c1
        p_top = (1 - u) * c3 + u * c2
        for j in range(nv + 1):
            v = j / nv
            pt = (1 - v) * p_bot + v * p_top
            if roughness_amp > 0.0 and 0 < i < nu and 0 < j < nv:
                pt = pt + n_base * float(roughness_amp * math.sin(u * 14.0 + v * 7.0) + rng.normal(0.0, roughness_amp * 0.25))
            grid[i, j] = pt

    for i in range(nu):
        for j in range(nv):
            u_m = (i + 0.5) / nu
            v_m = (j + 0.5) / nv
            r, g, b, a = color_fn(u_m, v_m)
            p00, p10, p11, p01 = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
            nn = np.cross(p10 - p00, p01 - p00)
            nn /= max(float(np.linalg.norm(nn)), 1e-6)
            for pt in (p00, p10, p11, p00, p11, p01):
                out_list.append([float(pt[0]), float(pt[1]), float(pt[2]), float(nn[0]), float(nn[1]), float(nn[2]), r, g, b, a])


def build_subsurface_entity_buffers(scene_spec: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """
    Build high-fidelity GPU vertex buffers (N, 10: [x,y,z,nx,ny,nz,r,g,b,a]) for every
    subsurface engineering entity: wellbore assembly, hydraulic fractures, DFN, sealing faults,
    constant-pressure surfaces, and composite shells.
    """
    def _f(val: Any, default: float) -> float:
        if val is None:
            return default
        try:
            v = float(val)
            return v if math.isfinite(v) else default
        except (TypeError, ValueError):
            return default

    dom = scene_spec.get("domain") or {}
    wb = scene_spec.get("wellbore") or {}
    frac = scene_spec.get("fractures") or {}
    bnds = scene_spec.get("boundaries") or {}
    p = scene_spec.get("parameters") or scene_spec.get("summary_metrics") or {}

    span = max(_f(dom.get("x_max"), 500.0) - _f(dom.get("x_min"), -500.0), 400.0)
    h_ft = max(_f(dom.get("thickness_h_ft"), 60.0), 10.0)
    z_half = 0.5 * h_ft

    well_verts: List[List[float]] = []
    # Brushed steel casing + inner gold tubing + translucent cement + glowing perforation tunnels
    r_casing = max(span * 0.0085, 4.5)
    r_tubing = r_casing * 0.55
    r_cement = r_casing * 1.48
    for pts, rad, rgba in (
        (wb.get("surface_casing_xyz") or [[0, 0, z_half * 1.9], [0, 0, z_half]], r_casing * 1.15, (0.78, 0.84, 0.91, 1.0)),
        (wb.get("trajectory_xyz") or [[0, 0, z_half], [0, 0, -z_half]], r_casing, (0.62, 0.70, 0.79, 0.96)),
        (wb.get("trajectory_xyz") or [[0, 0, z_half], [0, 0, -z_half]], r_tubing, (0.98, 0.82, 0.18, 1.0)),
        (wb.get("trajectory_xyz") or [[0, 0, z_half], [0, 0, -z_half]], r_cement, (0.55, 0.62, 0.70, 0.28)),
    ):
        for i in range(len(pts) - 1):
            _append_tube(well_verts, tuple(pts[i]), tuple(pts[i + 1]), rad, rgba, segments=18)

    # Radial glowing perforation tunnels across perforated interval
    perf = wb.get("perforated_xyz") or wb.get("trajectory_xyz") or []
    if len(perf) >= 2:
        pa, pb = np.asarray(perf[0], dtype=np.float32), np.asarray(perf[-1], dtype=np.float32)
        for t_s in np.linspace(0.08, 0.92, 10):
            pc = (1.0 - t_s) * pa + t_s * pb
            for k in range(4):
                ang = (math.pi * 0.5 * k) + (t_s * math.pi)
                tip = pc + np.array([math.cos(ang) * r_casing * 3.4, math.sin(ang) * r_casing * 3.4, 0.0], dtype=np.float32)
                _append_tube(well_verts, tuple(pc), tuple(tip), r_casing * 0.24, (1.0, 0.62, 0.12, 0.95), segments=8)

    # Skin / stimulation halo
    halo = wb.get("skin_halo") or {}
    hr = _f(halo.get("radius_ft"), 22.0)
    h_rgba = _hex_to_rgba(halo.get("color", "#ef4444"), 0.24)
    _append_tube(well_verts, (0.0, 0.0, -z_half), (0.0, 0.0, z_half), hr, h_rgba, segments=28)

    # Hydraulic fractures (subdivided 40x16 bi-wing mesh with tip taper + F_CD gradient)
    hfrac_verts: List[List[float]] = []
    for w_i, wing in enumerate(frac.get("hydraulic_wings") or []):
        cs = [np.asarray(c, dtype=np.float32) for c in wing["corners_xyz"]]
        fcd = _f(wing.get("F_CD"), 5.0)
        def _fcol(u, v, _fcd=fcd):
            # Bright high-conductivity cyan center grading to amber/orange at low-FCD fracture tips
            dist = abs(u - 0.5) * 2.0
            taper_fade = 1.0 - 0.45 * (dist ** 2)
            base_r = 0.06 + 0.85 * dist * (1.0 / max(_fcd * 0.15 + 0.6, 0.6))
            base_g = 0.86 - 0.35 * dist
            base_b = 0.98 - 0.72 * dist
            return (min(1.0, base_r), max(0.2, base_g), max(0.1, base_b), 0.78 * taper_fade)

        _append_subdivided_quad(hfrac_verts, cs[0], cs[1], cs[2], cs[3], nu=36, nv=14, color_fn=_fcol, roughness_amp=span * 0.004, seed=41 + w_i)

    # High-density Natural Fractures (Dual-Porosity DFN) — clipped strictly inside reservoir boundary
    dfn_verts: List[List[float]] = []
    dfn_segs = list(frac.get("dfn_segments") or [])
    x_lo = _f(dom.get("x_min"), -600.0)
    x_hi = _f(dom.get("x_max"), 600.0)
    y_lo = _f(dom.get("y_min"), -600.0)
    y_hi = _f(dom.get("y_max"), 600.0)
    b_model = str((scene_spec.get("models") or {}).get("boundary_model") or "").lower()
    re_dom = max(_f(dom.get("radius_ft"), 600.0), 180.0)
    theta_half = math.radians(max(20.0, min(165.0, _f(dom.get("wedge_theta_deg"), 90.0))) * 0.5)

    def _inside_dom(px: float, py: float) -> bool:
        if px < x_lo * 0.96 or px > x_hi * 0.96 or py < y_lo * 0.96 or py > y_hi * 0.96:
            return False
        if b_model in ("infinite", "closed_circular", "circular_constant_pressure"):
            return (px * px + py * py) <= (re_dom * 0.92) ** 2
        if b_model == "intersecting_faults":
            # Wedge apex sits at (-L1_approx, 0); keep inside bounding sector around +X
            l1_est = max(-x_lo, 45.0)
            dx_w = px + l1_est
            if dx_w <= 12.0:
                return False
            return abs(math.atan2(py, dx_w)) <= theta_half * 0.92 and math.hypot(dx_w, py) <= (x_hi + l1_est) * 0.92
        return True

    dfn_segs = [s for s in dfn_segs if _inside_dom(0.5 * (s["x1"] + s["x2"]), 0.5 * (s["y1"] + s["y2"]))]
    if (frac.get("dfn_segments") or []) and len(dfn_segs) < 90:
        rng = np.random.default_rng(2026)
        attempts = 0
        while len(dfn_segs) < 110 and attempts < 900:
            attempts += 1
            cx_d = float(rng.uniform(x_lo * 0.90, x_hi * 0.90))
            cy_d = float(rng.uniform(y_lo * 0.90, y_hi * 0.90))
            if not _inside_dom(cx_d, cy_d):
                continue
            ang = math.radians((32.0 if len(dfn_segs) % 2 == 0 else 118.0) + float(rng.normal(0.0, 12.0)))
            hl = min(x_hi - x_lo, y_hi - y_lo) * float(rng.uniform(0.04, 0.09))
            dx, dy = hl * math.cos(ang), hl * math.sin(ang)
            if not (_inside_dom(cx_d - dx, cy_d - dy) and _inside_dom(cx_d + dx, cy_d + dy)):
                continue
            zb = float(rng.uniform(-0.44 * h_ft, 0.06 * h_ft))
            zt = min(0.44 * h_ft, zb + float(rng.uniform(0.28, 0.72)) * h_ft)
            dfn_segs.append({"x1": cx_d - dx, "y1": cy_d - dy, "x2": cx_d + dx, "y2": cy_d + dy, "z_bot": zb, "z_top": zt, "family": len(dfn_segs) % 2})

    for seg in dfn_segs:
        c0 = np.array([seg["x1"], seg["y1"], seg["z_bot"]], dtype=np.float32)
        c1 = np.array([seg["x2"], seg["y2"], seg["z_bot"]], dtype=np.float32)
        c2 = np.array([seg["x2"], seg["y2"], seg["z_top"]], dtype=np.float32)
        c3 = np.array([seg["x1"], seg["y1"], seg["z_top"]], dtype=np.float32)
        fam_col = (0.20, 0.78, 0.98, 0.22) if seg.get("family", 0) == 0 else (0.64, 0.44, 0.98, 0.18)
        _append_subdivided_quad(dfn_verts, c0, c1, c2, c3, nu=1, nv=1, color_fn=lambda _u, _v, fc=fam_col: fc)

    # Sculpted Sealing Faults with dip-slip slickenside striations & fault-stick ribs
    fault_verts: List[List[float]] = []
    for f_i, f_obj in enumerate(bnds.get("sealing_faults") or []):
        if f_obj.get("kind") == "cylinder":
            rad = _f(f_obj.get("radius_ft"), 600.0)
            _append_tube(fault_verts, (0.0, 0.0, -z_half * 1.18), (0.0, 0.0, z_half * 1.18), rad, (0.88, 0.14, 0.28, 0.24), segments=48)
        elif "corners_xyz" in f_obj:
            cs = [np.asarray(c, dtype=np.float32) for c in f_obj["corners_xyz"]]
            def _scol(u, v):
                striation = 0.08 * math.sin(u * 42.0 + v * 12.0)
                return (0.42 + striation + 0.28 * (1 - v), 0.12 + 0.06 * v, 0.18 + striation, 0.68)

            _append_subdivided_quad(fault_verts, cs[0], cs[1], cs[2], cs[3], nu=18, nv=8, color_fn=_scol, roughness_amp=span * 0.0025, seed=71 + f_i)
            # Fault-stick structural ribs
            for u_rib in (0.0, 0.25, 0.5, 0.75, 1.0):
                pb_r = (1 - u_rib) * cs[0] + u_rib * cs[1]
                pt_r = (1 - u_rib) * cs[3] + u_rib * cs[2]
                _append_tube(fault_verts, tuple(pb_r), tuple(pt_r), max(span * 0.004, 2.2), (0.95, 0.30, 0.32, 0.88), segments=8)

    # Constant-Pressure Boundaries (Aquifer / Gas Cap) — rendered with animated GLSL caustics
    cp_verts: List[List[float]] = []
    for cp_obj in bnds.get("constant_pressure_surfaces") or []:
        if cp_obj.get("kind") == "cylinder":
            rad = _f(cp_obj.get("radius_ft"), 600.0)
            _append_tube(cp_verts, (0.0, 0.0, -z_half * 1.15), (0.0, 0.0, z_half * 1.15), rad, (0.04, 0.74, 0.88, 0.34), segments=48)
        elif "corners_xyz" in cp_obj:
            cs = [np.asarray(c, dtype=np.float32) for c in cp_obj["corners_xyz"]]
            _append_subdivided_quad(cp_verts, cs[0], cs[1], cs[2], cs[3], nu=16, nv=8, color_fn=lambda _u, _v: (0.04, 0.74, 0.90, 0.42))

    # Composite mobility interface shell
    comp_verts: List[List[float]] = []
    for comp in bnds.get("composite_shells") or []:
        if comp.get("kind") == "cylinder":
            rad = _f(comp.get("radius_ft"), 300.0)
            _append_tube(comp_verts, (0.0, 0.0, -z_half * 1.05), (0.0, 0.0, z_half * 1.05), rad, (0.66, 0.33, 0.97, 0.25), segments=44)
        elif "corners_xyz" in comp:
            cs = [np.asarray(c, dtype=np.float32) for c in comp["corners_xyz"]]
            _append_subdivided_quad(comp_verts, cs[0], cs[1], cs[2], cs[3], nu=10, nv=6, color_fn=lambda _u, _v: (0.66, 0.33, 0.97, 0.30))

    def _to_arr(rows: List[List[float]]) -> np.ndarray:
        if not rows:
            return np.empty((0, 10), dtype=np.float32)
        return np.nan_to_num(np.asarray(rows, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    return {
        "wellbore": _to_arr(well_verts),
        "hydraulic_fractures": _to_arr(hfrac_verts),
        "dfn": _to_arr(dfn_verts),
        "sealing_faults": _to_arr(fault_verts),
        "constant_pressure": _to_arr(cp_verts),
        "composite_shells": _to_arr(comp_verts),
    }
