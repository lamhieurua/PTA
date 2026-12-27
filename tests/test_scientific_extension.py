"""
Bộ kiểm thử đơn vị cho Mô-đun Mở Rộng Khoa Học & Kỹ Thuật Đánh Giá Mỏ (Scientific Extension):
1. SuperpositionEngine (Horner time, Agarwal equivalent time, Generalized multirate superposition, Bourdet on Agarwal).
2. PhaseRedistributionGuard (Fair 1981 / Hegeman phase segregation protection in PBU sanitation).
3. FlowRegimeSegmenterAndAnalyzer & ReservoirParameters (Dense 1D segmentation + 95% Confidence Intervals UQ).
4. BlindValidationEngine (Strict 70/15/15 Split & 5-Fold Cross-Validation).
5. Tích hợp đồng bộ trong sanitize_physical_pressure_data() và estimate_reservoir_parameters().
"""

import numpy as np
import pytest

from src.utils.scientific_extension import (
    SuperpositionEngine,
    PhaseRedistributionGuard,
    ReservoirParameters,
    FlowRegimeSegmenterAndAnalyzer,
    BenchmarkMetrics,
    BlindValidationEngine,
)
from src.data.preprocessor import sanitize_physical_pressure_data
from src.utils.physics_parameters import estimate_reservoir_parameters


def test_superposition_engine_horner_and_agarwal():
    t_p = 120.0
    dt = np.logspace(-3, 2, 60)

    horner = SuperpositionEngine.horner_time(t_p, dt)
    agarwal = SuperpositionEngine.agarwal_equivalent_time(t_p, dt)

    assert len(horner) == 60
    assert len(agarwal) == 60
    # Horner ratio giảm dần khi delta_t tăng
    assert np.all(np.diff(horner) < 0)
    # Agarwal equivalent time tăng đơn điệu và nhỏ hơn t_p
    assert np.all(np.diff(agarwal) > 0)
    assert np.all(agarwal < t_p)


def test_superposition_engine_multirate_and_bourdet_on_agarwal():
    rates = np.array([800.0, 1200.0, 1500.0, 0.0])
    t_steps = np.array([24.0, 72.0, 120.0])
    dt = np.logspace(-2, 1.5, 40)

    t_sup = SuperpositionEngine.generalized_superposition_time(rates, t_steps, dt)
    assert len(t_sup) == 40
    assert np.all(np.isfinite(t_sup))

    # Kiểm tra đạo hàm Bourdet trên miền Agarwal equivalent time
    dp = 25.0 * np.log(dt + 0.01) + 150.0
    dt_e, derv_e = SuperpositionEngine.bourdet_on_agarwal_time(120.0, dt, dp, L=0.25)
    assert len(dt_e) == 40
    assert len(derv_e) == 40
    assert np.all(derv_e > 0)


def test_phase_redistribution_guard_preserves_fair_hegeman_hump():
    t_fake = np.logspace(-3, 2, 100)
    dp_hump = np.zeros(100)
    dp_hump[:20] = 50.0 * (t_fake[:20] ** 1.2)
    dp_hump[20:35] = dp_hump[19] - 5.0 * (t_fake[20:35] - t_fake[19])
    dp_hump[35:] = dp_hump[34] + 15.0 * np.log10(t_fake[35:] / t_fake[34] + 1.0)
    derv_fake = np.gradient(dp_hump, np.log(t_fake))

    is_seg, seg_window = PhaseRedistributionGuard.detect_phase_redistribution(t_fake, derv_fake)
    assert is_seg is True
    assert seg_window is not None
    s_idx, e_idx = seg_window
    assert e_idx > s_idx

    sanitized = PhaseRedistributionGuard.sanitize_pbu_pressure(t_fake, dp_hump, derv_fake)
    assert len(sanitized) == 100
    # Đảm bảo vùng đỉnh lồi phân tách pha không bị ép phẳng cứng nhắc
    assert np.allclose(sanitized[s_idx:e_idx + 1], dp_hump[s_idx:e_idx + 1], rtol=1e-2)


def test_preprocessor_integration_with_phase_redistribution_guard():
    t_fake = np.logspace(-3, 2, 80)
    dp_raw = 30.0 * np.log10(t_fake + 1.0) + 5.0
    t_clean, dp_clean, diag_info = sanitize_physical_pressure_data(t_fake, dp_raw, preserve_phase_segregation=True)

    assert len(t_clean) == 80
    assert len(dp_clean) == 80
    assert "phase_redistribution_detected" in diag_info
    assert "phase_redistribution_window" in diag_info


def test_flow_regime_segmenter_and_uq_confidence_intervals():
    time_synth = np.logspace(-2, 3, 128)
    derv_synth = np.zeros(128)
    derv_synth[:30] = 10.0 * (time_synth[:30] / time_synth[0])
    derv_synth[30:50] = np.linspace(10.0 * (time_synth[30] / time_synth[0]), 25.0, 20)
    derv_synth[50:] = 25.0
    dp_synth = np.cumsum(derv_synth * np.gradient(np.log(time_synth)))

    analyzer = FlowRegimeSegmenterAndAnalyzer(time_synth, dp_synth, derv_synth)
    mock_prob = np.array([0.96, 0.05, 0.02, 0.98, 0.01, 0.02, 0.03, 0.04])
    params = analyzer.extract_reservoir_physics(mock_prob, agent_discrepancy=0.04)

    assert isinstance(params, ReservoirParameters)
    assert params.kh_md_ft > 0
    assert params.kh_ci95[0] < params.kh_md_ft < params.kh_ci95[1]
    assert params.k_ci95[0] < params.k_md < params.k_ci95[1]
    assert params.skin_ci95[0] < params.skin < params.skin_ci95[1]
    assert "IARF" in params.detected_regimes

    # Kiểm tra tích hợp trực tiếp trong estimate_reservoir_parameters
    est_dict = estimate_reservoir_parameters(
        time_synth, dp_synth, derv_synth, ["WBS", "IARF"], agent_discrepancy=0.04
    )
    assert "kh_ci95" in est_dict
    assert "k_ci95" in est_dict
    assert "skin_ci95" in est_dict
    assert "cd_ci95" in est_dict
    assert "r_inv_ci95" in est_dict
    assert "relative_uncertainty_pct" in est_dict
    assert "agarwal_equivalent_time_max_hr" in est_dict
    assert "horner_time_ratio_min" in est_dict


def test_blind_validation_engine_70_15_15_and_5fold():
    engine = BlindValidationEngine(total_wells=100, seed=42)
    assert len(engine.train_indices) == 70
    assert len(engine.val_indices) == 15
    assert len(engine.blind_indices) == 15

    # Không có giếng nào bị trùng lặp giữa 3 tập Train / Val / Blind
    assert len(set(engine.train_indices).intersection(set(engine.val_indices))) == 0
    assert len(set(engine.train_indices).intersection(set(engine.blind_indices))) == 0
    assert len(set(engine.val_indices).intersection(set(engine.blind_indices))) == 0

    folds = engine.generate_5fold_splits()
    assert len(folds) == 5
    for tr_idx, te_idx in folds:
        assert len(tr_idx) == 80
        assert len(te_idx) == 20

    # Đánh giá trên tập Blind 15 giếng
    pred_labels = {i: ["WBS", "IARF"] for i in range(100)}
    gt_labels = {i: ["WBS", "IARF"] for i in range(100)}
    kh_pred = {i: 1200.0 for i in range(100)}
    kh_gt = {i: 1200.0 for i in range(100)}
    metrics = engine.evaluate_blind_subset(pred_labels, gt_labels, kh_pred, kh_gt, [6.2] * 15)

    assert isinstance(metrics, BenchmarkMetrics)
    assert metrics.full_match_rate == 1.0
    assert metrics.jaccard_similarity == 1.0
    assert metrics.f1_score == 1.0
    assert metrics.avg_kh_relative_error_pct == 0.0
