# UPGRADE_STATE.md — PTA Engine Major Upgrade

**Mission:** Full Well/Reservoir/Geological Boundary Identification & On-Demand 3D Reservoir Modeling  
**Last Updated:** 2026-12-22  
**Constraints:** No reading large binary/data files (`data/`, `llm_engine/`, `*.csv`, `*.gguf`, `*.pth`, `*.onnx`); no local DL training; preserve 4-layer UI separation (`docs/UI_DESIGN_FLOW_AND_SEPARATION.md`); preserve all existing 151 tests, RTX 4060 inference, Gemma 4 chat flow, and portable packaging.

---

## Phase Checklist

### Phase 0 — Repository Inspection & Checkpoint Initialization
- [x] Inspect `src/`, `app/`, `scripts/` trees and available Python 3D libraries (`scipy`, `PyQt6.QtOpenGLWidgets` available; `plotly`, `QtWebEngineWidgets`, `pyqtgraph` missing)
- [x] Create `UPGRADE_STATE.md` and `core/` namespace package `__init__.py` files

### Phase 1 — Analytical Physics Kernel (`core/physics/pta_analytical_models.py`)
- [x] Reservoir matrix transfer functions: `homogeneous`, `dual_porosity_pss` (Warren–Root), `dual_porosity_transient` (Kazemi/de Swaan), `dual_permeability`, `multilayer_commingled`, `radial_composite`, `linear_composite`
- [x] Inner boundary kernels: `vertical_radial`, `ufvf`, `icvf` (Gringarten–Ramey Gauss-Legendre cubic singularity removal), `fcvf` (Cinco-Ley bilinear + choke skin), `partial_penetration` (spherical -1/2), `horizontal_well`
- [x] Outer geological boundaries: `infinite`, `single_sealing_fault`, `linear_constant_pressure`, `circular_constant_pressure`, `closed_circular` (`i0e`/`i1e`/`k0e`/`k1e` scaled), `intersecting_faults` (arbitrary $\theta$), `parallel_faults_channel` (Poisson summation), `u_shaped_3_faults`, `closed_rectangular`, mixed sealing + constant-pressure & fault + fracture couplings
- [x] Constant & changing WBS (Fair 1981 / Hegeman 1993) + skin + multi-rate superposition wrapper (`PTAAnalyticalSolver`)
- [x] Phase 1 smoke verification passed (IARF=0.500, 1-Fault=2.000x, 90°=3.999x, 60°=5.998x, Channel slope=0.500, U-shaped=2.000x channel, Closed circ/rect PSS=0.979/1.045, CP circ/lin plunge=0.082x/0.0002x, DP PSS/Trans dip=0.028/0.254, ICVF=0.500, FCVF=0.259, RadComp M=3 -> 1.499)

### Phase 2 — End-to-End Auto-Identify Everything Pipeline
- [x] `core/pipeline/auto_pta_identifier.py`: ingestion, QC, adaptive Bourdet $L \in [0.05, 0.50]$, multi-rate period segmentation & Horner/Agarwal superposition, Von Schroeter deconvolution trigger
- [x] Hierarchical multi-label identification (`well_model`, `reservoir_model`, `boundary_model`, `detected_flow_regimes` timeline) combining 4-agent DL ensemble + deterministic physics-derivative slope classifier fallback
- [x] Multi-start TRF nonlinear inversion matching $\Delta p$ and $\log_{10} \Delta p'$, returning $k, kh, S, C, P_i/P^*, x_f, F_{CD}, b, \omega, \lambda, M, \eta, r_c, L_1, L_2, L_3, W, \theta, r_e, A$, pore volume, OOIP/OGIP, $R^2$, log-RMSE, residuals, AIC/BIC ranking
- [x] `core/pipeline/synthetic_hierarchy_generator.py` + backward-compatible re-export in `src/data/generator.py`
- [x] Update `scripts/build_colab_notebooks.py` with `_build_notebook_3_hierarchical_boundaries()` and validate `notebooks/Colab_03_Full_Boundary_Hierarchical_PTA_Training.ipynb` (NO local training)
- [x] Phase 2 verification passed (`1-Fault` 97.4 ms R2=0.9997, `Channel` 219.4 ms R2=0.9942, multi-rate deconv=True 60.2 ms, `test_data_harvest_and_notebooks.py` 6/6 passed)

### Phase 3 — On-Demand Interactive 3D Reservoir Modeling
- [x] `core/modeling3d/reservoir_3d_builder.py`: parametric domain (cylinder, box, channel corridor, wedge sector), wellbore & skin halo, hydraulic fractures & DFN, sealing vs constant-pressure faults + composite shells, fast 4D image-well pressure diffusion field $P(x, y, z, t)$, glTF 2.0 exporter, standalone Three.js WebGL HTML generator with offline Canvas2D isometric fallback
- [x] `src/ui/reservoir_3d_viewer.py`: lazy-loaded PyQt6 `QPainter` 3D depth-sorted interactive dialog (Orbit/Pan/Zoom, X/Y/Z slices, time playback, layer toggles, camera presets, PNG/GLTF/WebGL exports)
- [x] Add QSS styles to `src/ui/theme.py` (Dark & Light)
- [x] Add lazy `/api/build_3d_scene` + on-demand 3D toggle button in `app/app.py` and `app/templates/index.html`
- [x] Phase 3 lazy-import & offscreen render verification passed (`LAZY_CHECK: OK`, `wedge_sector`, DFN=36, faults=2, glTF=9181 B, HTML=187512 B, PNG=94676 B)

### Phase 4 — Agent Chat Routing & UI/Portable Integration
- [x] `core/pipeline/chat_intent_router.py`: VN/EN 3D intent detection + camera/layer focus parser (no false positives on `.DATA` export questions)
- [x] Additive prompt context in `src/agents/gemma_copilot_agent.py` + `request_3d_view_signal` routing in `src/ui/gemma_chat_dock.py` (preserving `QUICK_PROMPTS` exact list!)
- [x] Wire `AnalysisWorker`, toolbar `btn_tb_3d` (`F10`), lazy `open_3d_reservoir_viewer()`, `Setup.spec`, and `scripts/build_offline_zip.py` to include `core/`
- [x] Phase 4 verification passed (`test_gemma_copilot.py` & `test_desktop_app_logic.py`: 18/18 passed)

### Phase 5 — Physics Benchmark Verification & Final Handoff
- [x] Fixed Kummer-Poisson lattice summation continuity (`2.0 * np.pi * series` + `-log(2*sin(pi*b))` at `alpha < 0.5`) in `core/physics/pta_analytical_models.py` (`closed_rectangular` PSS slope = `1.0001`)
- [x] Create `tests/test_pta_boundaries_and_3d.py` covering all 7 benchmark groups + lazy import + intent routing + `Colab_03` validation
- [x] Pass `pytest tests/test_pta_boundaries_and_3d.py -v` (11/11 passed in 7.23s)
- [x] Pass full regression suite `pytest tests/ -v` (**162 passed, 0 failed** in 96.26s)

---

## Modified / Created Files Log
- **Created:**
  - `core/__init__.py`, `core/physics/__init__.py`, `core/pipeline/__init__.py`, `core/modeling3d/__init__.py`
  - `core/physics/pta_analytical_models.py`
  - `core/pipeline/auto_pta_identifier.py`
  - `core/pipeline/synthetic_hierarchy_generator.py`
  - `core/pipeline/chat_intent_router.py`
  - `core/modeling3d/reservoir_3d_builder.py`
  - `src/ui/reservoir_3d_viewer.py`
  - `notebooks/Colab_03_Full_Boundary_Hierarchical_PTA_Training.ipynb`
  - `tests/test_pta_boundaries_and_3d.py`
- **Modified:**
  - `src/data/generator.py` (backward-compatible lazy re-exports)
  - `scripts/build_colab_notebooks.py` (`_build_notebook_3_hierarchical_boundaries()`, `--only-v3`)
  - `src/ui/theme.py` (QSS Dark/Light for `Reservoir3DViewerDialog` & `btn_tb_3d`)
  - `app/app.py` (lazy `POST /api/build_3d_scene`)
  - `app/templates/index.html` (on-demand 3D toggle button & iframe)
  - `src/agents/gemma_copilot_agent.py` (additive `auto_pta_hierarchy` context section)
  - `src/ui/gemma_chat_dock.py` (`request_3d_view_signal`, `btn_open_3d_chat`, intent routing; `QUICK_PROMPTS` intact)
  - `src/ui/desktop_app.py` (`AnalysisWorker` Auto-PTA, `btn_tb_3d`/`F10`, lazy `open_3d_reservoir_viewer`)
  - `Setup.spec` & `scripts/build_offline_zip.py` (bundle `core/` directory)

## Test Results Log
- Baseline prior to upgrade: 151 passed, 0 failed (`verification/pytest_full.log`).
- Phase 1 physics smoke verification: ALL 11 benchmark model families verified numerically.
- Phase 2 verification: `1-Fault` 97.4 ms (`R2=0.9997`), `Channel` 219.4 ms (`R2=0.9942`), multi-rate deconv=True 60.2 ms, `test_data_harvest_and_notebooks.py` 6/6 passed.
- Phase 3 lazy-import & offscreen render: `LAZY_CHECK: OK`, `wedge_sector`, DFN=36, faults=2, glTF=9181 B, HTML=187512 B, PNG=94676 B.
- Phase 4 integration: `test_gemma_copilot.py` + `test_desktop_app_logic.py` 18/18 passed.
- Phase 5 benchmark & 3D suite: `test_pta_boundaries_and_3d.py` **11/11 passed** (7.23s).
- Full regression suite: `pytest tests/ -v` **162 passed, 0 failed, 3 warnings** (96.26s).

## NEXT_ACTION
`COMPLETE` — Phases `0–5` and `3A–3E` (Petrel × AutoCAD 3D Engine Upgrade) are complete and verified (`182 passed, 0 failed`; Ed25519 `124 / 124` verified). Portable ZIPs can be rebuilt upon user request.

---

## 3D PETREL-AUTOCAD UPGRADE

**Mission:** Upgrade 3D Reservoir Viewer to Workstation-Grade **Petrel × AutoCAD** Engine (No Hardware Throttling, RTX 4060 OpenGL 4.1 Core + WebGL2, `fwidth()` Quad/PEBI Wireframes, 3D Iso-Surfaces, Animated Streamlines, ViewCube, 4-Pane Quad View, CAD Rulers).  
**Last Updated:** 2026-12-23

### Sub-Phase Checklist
- [x] **Phase 3A** — Ultra-Fine Geological Mesh Generator (`core/modeling3d/mesh_builder.py`): `120×120×24` high / `200×200×40` ultra Corner-Point, conforming $C^\infty$ `sinh` LGR, domain-adapted boundaries (radial rim snap, wedge sector, faulted channel, rectangular, 1-fault), horizon relief + fault throw, 2.5D extruded PEBI/Voronoi mode, vectorized exposed quad-face buffer `(N, 10)`, `.GLB` & `.OBJ` export (`max_norm_err=0.0` across all 6 boundaries; `1.6M` Ultra cells in `0.30s`; GLB `672 KB`)
- [x] **Phase 3B** — Custom GLSL Shaders & High-Fidelity Subsurface Entities (`core/modeling3d/glsl_shaders.py`): dual-target GLSL (`#version 410 core` + `#version 300 es`), `fwidth()` quad/PEBI grid + iso-contours, 4 render modes, 6 colormaps, Fresnel iso-shell, aquifer caustics, streamline pulses, metallic wellbore/perforations/skin, bi-wing hydraulic fractures ($F_{CD}$ taper), dense DFN, sculpted sealing faults (all 4 GLSL 410 shaders compiled & linked `OK` on RTX 4060)
- [x] **Phase 3C** — GPU-Friendly 3D Transient Pressure Solver, Volumetric Iso-Surfaces & 3D Streamlines (`core/modeling3d/transient_3d_physics.py`): fast image-well 2D→3D pressure + Darcy flux $|\vec{v}|$ ($t \in [10^{-3}, 10^4]$ hr), 32-bin histograms, Marching-Tetrahedra iso-pressure shells (`10/30/60/85%`), RK2 3D streamlines deflecting around faults (`131.5 ms` for 2 full 120×120×24 steps; `dp_max 4.1 -> 882.3 psi`; `28,236` iso verts; `48` streamlines / `3,036` verts; all finite)
- [x] **Phase 3D** — AutoCAD Precision Viewport & Petrel Workspace UI (`core/modeling3d/webgl2_studio_template.py`, `core/modeling3d/reservoir_3d_builder.py`, `src/ui/reservoir_3d_viewer.py`, `src/ui/theme.py`): native OpenGL 4.1 Core RTX widget (4x MSAA, `glDepthMask(False)` for translucent overlays, seamless headless `QPainter` fallback), clickable 3D ViewCube, Perspective/Ortho toggle, UCS triad, bounding rulers, 2-point CAD Distance/Angle ruler (unwarped physical units independent of Z-scale), dual I/J/K + rotatable clip plane, 1/2/4-pane CAD Quad View, Petrel Scene Tree (10 layers + opacity sliders), 32-bin histogram colorbar with clamp sliders, 4K FBO PNG / `.GLB` / `.OBJ` / legacy `.gltf` / WebGL2 HTML5 exports, full `cleanup_gl()`/`disposeGLResources()` cleanup
- [x] **Phase 3E** — Performance QA, Chat Intent Expansion, Signature Sync & Verification (`core/pipeline/chat_intent_router.py`, `src/ui/desktop_app.py`, `tests/test_petrel_autocad_3d_engine.py`): lazy-load check, zero NaNs/unit normals across all 6 boundary models, `None`-safe float guards in `glsl_shaders.py`, GL resource disposal, `sign_and_verify_copyright.py --auto-sync --strict-extra` (`124 / 124` Ed25519 verified), full `pytest tests/ -v` (**182 passed, 0 failed, 3 warnings** in `125.97s`)

### 3D Petrel-AutoCAD Upgrade — Files & Verified Metrics
- **Created:**
  - `core/modeling3d/mesh_builder.py`
  - `core/modeling3d/glsl_shaders.py`
  - `core/modeling3d/transient_3d_physics.py`
  - `core/modeling3d/webgl2_studio_template.py`
  - `tests/test_petrel_autocad_3d_engine.py`
- **Modified:**
  - `core/modeling3d/reservoir_3d_builder.py` (delegates `render_threejs_webgl_html()` to WebGL2 studio + `build_workstation_mesh_bundle()`)
  - `core/pipeline/chat_intent_router.py` (tightened `petrel` export exclusion + additive `grid_mode`, `render_mode`, `viewport_layout`, `quality`, `enable_cross_section`)
  - `src/ui/reservoir_3d_viewer.py` (dual-backend RTX OpenGL 4.1 Core + headless `QPainter` workstation)
  - `src/ui/theme.py` (Dark/Light QSS for `#cad_top_toolbar`, `#tree_scene_layers`, `#btn_cad_active`)
  - `src/ui/desktop_app.py` (passes additive intent options into `Reservoir3DViewerDialog`)
- **RTX 4060 Hardware Verification (`120×120×24` intersecting-fault wedge, `241,920` exposed verts):**
  - Init time: `2,746.3 ms` | Streamlines: `2,248` verts (active-cell seeded inside wedge) | Iso-pressure shells: `31,800` verts
  - 4K FBO PNG (`3840×2160`): `1,217,921 B` | Hero 1080p PNG (`1920×1080`): `360,561 B`
  - `.GLB`: `10,645,680 B` | `.OBJ`: `7,575,866 B` | WebGL2 HTML5: `1,081,883 B` | PEBI switch: `10,944` verts
  - CAD Ruler invariance (`Z-Scale 1x` vs `10x`): `502.494 ft`, dip `5.71 deg` (delta `< 1e-6`)
- **Digital Signature (`BabyLeeSiniuchi`):** `VERIFIED` — `124 / 124` Ed25519 files, Key Fingerprint `BLS-209A-FE83-B5FB-F19E`, Manifest SHA-256 `ad691c118770ffa66775ecf1edf782a043df199ee3796e5da28739839ceb45a5`.
- **Test Verification:** Targeted 3 files (`31 passed in 16.70s`) | Full suite `pytest tests/ -v` (**182 passed, 0 failed, 3 warnings** in `125.97s`).
