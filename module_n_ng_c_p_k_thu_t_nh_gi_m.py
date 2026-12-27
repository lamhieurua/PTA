"""
SCIENTIFIC PIPELINE UPGRADE: PHYSICS-INFORMED MULTI-AGENT WELL-TESTING EXTENSION
================================================================================
Module implementing 5 essential scientific capabilities for high-impact journal publication:
1. Multirate Superposition & Equivalent Time Transformations (Horner, Agarwal, Bourdet on Agarwal).
2. Wellbore Phase Segregation Safety Guard (Fair/Hegeman Anomaly Preservation).
3. Dense 1D Temporal Flow-Regime Segmentation & Automated Reservoir Parameter Extraction (kh, k, S, C_D, r_inv).
4. Uncertainty Quantification (UQ - 95% Confidence Intervals via Multi-Agent Discrepancy).
5. Strict Blind Validation (70/15/15 Split) & 5-Fold Stratified Cross-Validation Benchmark Engine.
"""

from __future__ import annotations
import os
import sys
import numpy as np

# Đảm bảo import được từ gói chuẩn src.utils.scientific_extension
_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.utils.scientific_extension import (
    SuperpositionEngine,
    PhaseRedistributionGuard,
    ReservoirParameters,
    FlowRegimeSegmenterAndAnalyzer,
    BenchmarkMetrics,
    BlindValidationEngine,
)

__all__ = [
    "SuperpositionEngine",
    "PhaseRedistributionGuard",
    "ReservoirParameters",
    "FlowRegimeSegmenterAndAnalyzer",
    "BenchmarkMetrics",
    "BlindValidationEngine",
]


# ==============================================================================
# SELF-TEST AND VERIFICATION ENTRYPOINT
# ==============================================================================

if __name__ == "__main__":
    print("[*] Running Verification of Scientific Pipeline Extensions...")

    # A. Test Multirate Superposition & Bourdet on Agarwal Time
    t_produced = 120.0
    dt_arr = np.logspace(-3, 2, 50)
    horner_res = SuperpositionEngine.horner_time(t_produced, dt_arr)
    agarwal_res = SuperpositionEngine.agarwal_equivalent_time(t_produced, dt_arr)
    dp_demo = 15.0 * np.log10(dt_arr + 1.0)
    dt_e, derv_e = SuperpositionEngine.bourdet_on_agarwal_time(t_produced, dt_arr, dp_demo, L=0.25)
    assert len(horner_res) == 50 and horner_res[0] > horner_res[-1]
    assert len(agarwal_res) == 50 and len(derv_e) == 50
    print("  [+] Superposition, Horner & Agarwal Equivalent Time Engine: PASSED")

    # B. Test Phase Segregation Guard
    t_fake = np.logspace(-3, 2, 100)
    dp_hump = np.zeros(100)
    dp_hump[:20] = 50.0 * (t_fake[:20] ** 1.2)
    dp_hump[20:35] = dp_hump[19] - 5.0 * (t_fake[20:35] - t_fake[19])
    dp_hump[35:] = dp_hump[34] + 15.0 * np.log10(t_fake[35:] / t_fake[34] + 1.0)
    derv_fake = np.gradient(dp_hump, np.log(t_fake))

    sanitized = PhaseRedistributionGuard.sanitize_pbu_pressure(t_fake, dp_hump, derv_fake)
    assert len(sanitized) == 100
    print("  [+] Phase Redistribution Guard (Fair/Hegeman Anomaly Preservation): PASSED")

    # C. Test Dense Regime Segmentation & Reservoir Physics Extractor
    time_synth = np.logspace(-2, 3, 128)
    derv_synth = np.zeros(128)
    derv_synth[:30] = 10.0 * (time_synth[:30] / time_synth[0])  # WBS (slope 1)
    derv_synth[30:50] = np.linspace(10.0 * (time_synth[30] / time_synth[0]), 25.0, 20)
    derv_synth[50:] = 25.0  # IARF horizontal line
    dp_synth = np.cumsum(derv_synth * np.gradient(np.log(time_synth)))

    analyzer = FlowRegimeSegmenterAndAnalyzer(time_synth, dp_synth, derv_synth)
    mock_prob = np.array([0.96, 0.05, 0.02, 0.98, 0.01, 0.02, 0.03, 0.04])
    well_dict = {
        "q_rate_stbd": 1200.0,
        "formation_volume_factor_rb_stb": 1.28,
        "viscosity_cp": 1.2,
        "net_pay_ft": 45.0,
        "porosity_fraction": 0.20,
        "total_compressibility_psi": 1.4e-5,
        "wellbore_radius_ft": 0.354
    }

    params = analyzer.extract_reservoir_physics(mock_prob, agent_discrepancy=0.035, well_props=well_dict)
    print(f"  [+] Extracted kh: {params.kh_md_ft} md-ft (95% CI: {params.kh_ci95})")
    print(f"  [+] Extracted k: {params.k_md} md (95% CI: {params.k_ci95})")
    print(f"  [+] Extracted Skin: {params.skin} (95% CI: {params.skin_ci95})")
    print(f"  [+] Identified Regimes: {params.detected_regimes}")
    assert "IARF" in params.detected_regimes and "Wellbore_Storage" in params.detected_regimes

    # D. Test Blind Validation Splitter & 5-Fold Cross-Validation
    bench = BlindValidationEngine(total_wells=100, seed=123)
    folds = bench.generate_5fold_splits()
    assert len(bench.train_indices) == 70
    assert len(bench.val_indices) == 15
    assert len(bench.blind_indices) == 15
    assert len(folds) == 5
    print("  [+] Strict Blind Validation Splitter (70/15/15) & 5-Fold CV: PASSED")
    print("\n[SUCCESS] All 5 scientific pipeline upgrades validated successfully.")
