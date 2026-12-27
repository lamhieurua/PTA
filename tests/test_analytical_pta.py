"""
Unit Tests kiểm chứng độ chính xác giải tích của lõi vật lý PTA (Workstream 2 - GE4141):
1. Đường cong IARF + Skin (dương S=+4.0, âm S=-2.0) kiểm tra hằng số 70.6 (ln t_e) vs 162.6 (log10 t_e).
2. WBS kéo dài quá 1 giờ (ngoại suy đường thẳng bán logarit về t=1 hr).
3. Dual Porosity (Warren–Root, dòng cấp bù matrix -> fracture V-dip).
4. Single Sealing Fault (bình nguyên 1x vs bậc nhảy 2x và cự ly L_f).
5. Phân biệt WBS vs PSS (cùng độ dốc log-log +1).
6. Phase redistribution (Fair 1981) có Δp' <= 0 được giữ nguyên trên kênh raw và không gán nhầm Constant_Pressure.
7. Đồng nhất đơn vị Field / SI / Petrobras_Metric (< 1% sai số kh).
8. Bộ nạp và đối chiếu tham chiếu KAPPA Saphir (bao gồm trạng thái PENDING_USER_EXTERNAL_DATA).
"""

import numpy as np
import pytest

from src.agents.engineer_matching import get_engineer_ground_truth
from src.data.bourdet import compute_bourdet_channels
from src.data.preprocessor import extract_dual_welltest_curves
from src.utils.physics_parameters import (
    detect_regime_timeline,
    estimate_reservoir_parameters,
    find_iarf_plateau,
)
from src.utils.pta_constants import (
    BBL_PER_M3,
    FIELD_BOURDET_CONST,
    FIELD_DIFFUSIVITY_CONST,
    FIELD_SEMILOG_CONST_SPE,
    FT_PER_M,
    LN10,
    PSI_PER_BAR,
    PSI_PER_KGF_CM2,
)
from src.utils.saphir_comparator import compare_with_saphir, load_saphir_reference_export


def _make_line_source_iarf(q=1200.0, B=1.25, mu=1.1, k=45.0, h=40.0, phi=0.18, ct=1.5e-5, rw=0.354, skin=4.0):
    t = np.logspace(-1, 2.5, 90)
    kh = k * h
    t_d = (FIELD_DIFFUSIVITY_CONST * k * t) / (phi * mu * ct * (rw ** 2))
    dp_prime_true = (FIELD_BOURDET_CONST * q * B * mu) / kh
    dp = dp_prime_true * (np.log(t_d) + 0.80907 + 2.0 * skin)
    der = np.full_like(t, dp_prime_true)
    deck = dict(q_bpd=q, B_rb_stb=B, mu_cp=mu, h_ft=h, phi=phi, ct_psi_inv=ct, rw_ft=rw)
    return t, dp, der, kh, dp_prime_true, deck


def test_analytical_iarf_70_6_vs_162_6_and_positive_negative_skin():
    for skin_gt in (4.0, -2.0):
        t, dp, der, kh_gt, dp_p_gt, deck = _make_line_source_iarf(skin=skin_gt)
        res = estimate_reservoir_parameters(
            t, dp, der, detected_regimes=["IARF"], **deck, unit_system="Field"
        )
        assert abs(res["kh"] - kh_gt) / kh_gt < 0.01
        assert abs(res["kh_semilog_162_6_md_ft"] - kh_gt) / kh_gt < 0.01
        assert abs(res["semilog_slope_psi_per_cycle"] - LN10 * dp_p_gt) < 1e-2
        assert abs((FIELD_SEMILOG_CONST_SPE / LN10) - FIELD_BOURDET_CONST) < 0.05
        assert res["skin"] == pytest.approx(skin_gt, abs=0.05)
        assert res["ci_method"] == "student_t_iarf_plateau"


def test_analytical_wbs_past_1hr_recovers_kh_and_skin():
    t, dp_rad, der_rad, kh_gt, dp_p_gt, deck = _make_line_source_iarf(skin=3.0)
    # WBS kéo dài tới t ≈ 4 hr (> 1 hr)
    w_blend = 1.0 - np.exp(-((t / 4.0) ** 2))
    dp_wbs = dp_p_gt * 18.0 * (t / 4.0)
    dp = dp_wbs * (1.0 - w_blend) + dp_rad * w_blend
    der = compute_bourdet_channels(t, dp, L=0.15)["bourdet_processed"]

    res = estimate_reservoir_parameters(
        t, dp, der, detected_regimes=["WBS", "IARF"], **deck, unit_system="Field"
    )
    assert abs(res["kh"] - kh_gt) / kh_gt < 0.03
    assert res["skin"] == pytest.approx(3.0, abs=0.40)


def test_analytical_dual_porosity_matrix_to_fracture_avoids_dip():
    t, _, _, kh_gt, dp_p_gt, deck = _make_line_source_iarf(skin=1.0)
    # Hố lõm V-dip giữa kỳ (matrix -> fracture)
    der = dp_p_gt * (1.0 - 0.55 * np.exp(-((np.log10(t) - 0.7) ** 2) / 0.14))
    dp = np.cumsum(der * np.gradient(np.log(t))) + 15.0

    plat = find_iarf_plateau(t, dp, der, detected_regimes=["Dual_Porosity", "IARF"])
    assert plat["dp_prime_iarf"] == pytest.approx(dp_p_gt, rel=0.08)

    res = estimate_reservoir_parameters(
        t, dp, der, detected_regimes=["Dual_Porosity", "IARF"], **deck, unit_system="Field"
    )
    assert abs(res["kh"] - kh_gt) / kh_gt < 0.08
    tl = detect_regime_timeline(t, dp, der, ["Dual_Porosity", "IARF"])
    assert "matrix → fracture" in tl["Dual_Porosity"]["description"]


def test_analytical_sealing_fault_picks_1x_plateau_not_2x():
    t = np.logspace(-1, 3, 100)
    q, B, mu, k, h, phi, ct, rw = 1000.0, 1.2, 1.0, 50.0, 40.0, 0.2, 1.5e-5, 0.354
    kh_gt = k * h
    dp_p_gt = (FIELD_BOURDET_CONST * q * B * mu) / kh_gt
    # Nửa đầu phẳng 1x, chuyển mượt lên phẳng 2x từ t ≈ 25 hr
    trans = 1.0 / (1.0 + np.exp(-4.0 * (np.log10(t) - 1.4)))
    der = dp_p_gt * (1.0 + trans)
    dp = np.cumsum(der * np.gradient(np.log(t))) + 10.0

    plat = find_iarf_plateau(t, dp, der, detected_regimes=["IARF", "Sealing_Fault"])
    assert plat["dp_prime_iarf"] == pytest.approx(dp_p_gt, rel=0.05)

    res = estimate_reservoir_parameters(
        t, dp, der, detected_regimes=["IARF", "Sealing_Fault"],
        q_bpd=q, B_rb_stb=B, mu_cp=mu, h_ft=h, phi=phi, ct_psi_inv=ct, rw_ft=rw,
    )
    assert abs(res["kh"] - kh_gt) / kh_gt < 0.05


def test_analytical_wbs_vs_pss_distinguished_by_time_and_dp_ratio():
    t = np.logspace(-2, 2.5, 90)
    # Giai đoạn sớm WBS (slope +1, dp ≈ dp'), giữa IARF (slope 0), muộn PSS (slope +1, dp > dp')
    der = np.full_like(t, 20.0)
    early_m = t < 0.15
    late_m = t > 25.0
    der[early_m] = 20.0 * (t[early_m] / 0.15)
    der[late_m] = 20.0 * (t[late_m] / 25.0)
    dp = np.cumsum(der * np.gradient(np.log(t)))
    dp[: int(np.sum(early_m))] = der[: int(np.sum(early_m))]

    regs, _, _, _ = get_engineer_ground_truth("pair_test.csv", t_clean=t, dp_clean=dp, bourdet_dp=der)
    assert "WBS" in regs
    assert "IARF" in regs
    assert "PSS" in regs


def test_fair_phase_redistribution_preserves_negative_deriv_raw(tmp_path):
    t = np.logspace(-1, 2, 50)
    dp = np.maximum(
        1.0,
        20.0 * np.log(1.0 + 3.0 * t)
        + 35.0 * np.exp(-((np.log10(t) - 0.1) ** 2) / 0.08)
        - 25.0 * np.exp(-((np.log10(t) - 0.6) ** 2) / 0.08),
    )
    csv_fp = tmp_path / "phase_redist_pbu.csv"
    np.savetxt(csv_fp, np.column_stack([t, dp]), delimiter=",", header="dt_hr,dp_psi", comments="")

    dual = extract_dual_welltest_curves(str(csv_fp), L_factor=0.20)
    assert dual is not None
    assert np.any(dual["bourdet_raw"] <= 0.0)
    assert dual["nonpositive_count"] > 0
    assert dual["rate_history_provided"] is False
    assert len(dual["warnings"]) >= 1


def test_unit_system_equivalence_field_si_petrobras_metric():
    t, dp_f, der_f, kh_gt, _, deck_f = _make_line_source_iarf(skin=2.0)

    # 1. Field
    r_f = estimate_reservoir_parameters(t, dp_f, der_f, ["IARF"], **deck_f, unit_system="Field")

    # 2. SI (bar, m3/d, m, bar^-1)
    dp_si = dp_f / PSI_PER_BAR
    der_si = der_f / PSI_PER_BAR
    deck_si = dict(
        q_bpd=deck_f["q_bpd"] / BBL_PER_M3,
        B_rb_stb=deck_f["B_rb_stb"],
        mu_cp=deck_f["mu_cp"],
        h_ft=deck_f["h_ft"] / FT_PER_M,
        phi=deck_f["phi"],
        ct_psi_inv=deck_f["ct_psi_inv"] * PSI_PER_BAR,
        rw_ft=deck_f["rw_ft"] / FT_PER_M,
    )
    r_si = estimate_reservoir_parameters(t, dp_si, der_si, ["IARF"], **deck_si, unit_system="SI")

    # 3. Petrobras Metric (kgf/cm2, m3/d, m, (kgf/cm2)^-1)
    dp_pb = dp_f / PSI_PER_KGF_CM2
    der_pb = der_f / PSI_PER_KGF_CM2
    deck_pb = dict(
        q_bpd=deck_f["q_bpd"] / BBL_PER_M3,
        B_rb_stb=deck_f["B_rb_stb"],
        mu_cp=deck_f["mu_cp"],
        h_ft=deck_f["h_ft"] / FT_PER_M,
        phi=deck_f["phi"],
        ct_psi_inv=deck_f["ct_psi_inv"] * PSI_PER_KGF_CM2,
        rw_ft=deck_f["rw_ft"] / FT_PER_M,
    )
    r_pb = estimate_reservoir_parameters(t, dp_pb, der_pb, ["IARF"], **deck_pb, unit_system="Petrobras_Metric")

    assert abs(r_f["kh"] - kh_gt) / kh_gt < 0.01
    assert abs(r_si["kh"] - kh_gt) / kh_gt < 0.01
    assert abs(r_pb["kh"] - kh_gt) / kh_gt < 0.01


def test_saphir_reference_importer_and_pending_state(tmp_path):
    # Chưa có tệp tham chiếu -> PENDING_USER_EXTERNAL_DATA
    pend = compare_with_saphir({"kh": 1000.0}, None)
    assert pend["status"] == "PENDING_USER_EXTERNAL_DATA"

    ref_csv = tmp_path / "saphir_export.csv"
    ref_csv.write_text("parameter,value\nkh,1020.0\nk,25.5\nskin,1.8\n", encoding="utf-8")
    ref = load_saphir_reference_export(str(ref_csv))
    cmp_res = compare_with_saphir({"kh": 1000.0, "k": 25.0, "skin": 2.0}, ref)
    assert cmp_res["status"] == "COMPARED"
    assert cmp_res["comparisons"]["kh"]["rel_error_pct"] == pytest.approx(1.96, abs=0.05)
