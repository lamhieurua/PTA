"""
Chuẩn bị thư mục `demo_samples/`, `sample_outputs/` và đồng bộ bằng chứng vào `verification/`
phục vụ đóng gói 2 bộ cài di động PTA FlowRegime Studio v4.2 (GE4141).
Mọi tệp mẫu đều gắn tiền tố nguồn gốc trung thực:
- ANALYTICAL_DEMO_*.csv
- SYNTHETIC_DEMO_*.csv
- REAL_FIELD_DEMO_*.csv (chú thích rõ thuộc tập thực địa hiện có, không phải dữ liệu ngoại lai mới)
"""

from __future__ import annotations

import os
import shutil
import sys
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.agents.coordinator_agent import PTACoordinatorAgent
from src.agents.engineer_matching import get_engineer_ground_truth
from src.data.preprocessor import extract_dual_welltest_curves
from src.utils.excel_exporter import export_engineer_verification_workbook
from src.utils.pta_constants import FIELD_BOURDET_CONST, FIELD_DIFFUSIVITY_CONST


def main() -> None:
    demo_dir = os.path.join(PROJECT_ROOT, "demo_samples")
    sample_out_dir = os.path.join(PROJECT_ROOT, "sample_outputs")
    verif_dir = os.path.join(PROJECT_ROOT, "verification")
    os.makedirs(demo_dir, exist_ok=True)
    os.makedirs(sample_out_dir, exist_ok=True)
    os.makedirs(verif_dir, exist_ok=True)

    # 1. ANALYTICAL_DEMO_iarf_wbs_skin.csv
    t = np.logspace(-2, 2.5, 96)
    q, B, mu, k, h, phi, ct, rw, skin = 1200.0, 1.25, 1.1, 45.0, 40.0, 0.18, 1.5e-5, 0.354, 2.5
    kh = k * h
    t_d = (FIELD_DIFFUSIVITY_CONST * k * t) / (phi * mu * ct * (rw ** 2))
    dp_p = (FIELD_BOURDET_CONST * q * B * mu) / kh
    dp_rad = dp_p * (np.log(t_d) + 0.80907 + 2.0 * skin)
    w = 1.0 - np.exp(-((t / 0.35) ** 2))
    dp_wbs = dp_p * 10.0 * (t / 0.35)
    dp_1 = dp_wbs * (1.0 - w) + dp_rad * w
    p1 = os.path.join(demo_dir, "ANALYTICAL_DEMO_iarf_wbs_skin.csv")
    np.savetxt(p1, np.column_stack([t, dp_1]), delimiter=",", header="dt_hr,dp_psi", comments="")

    # 2. ANALYTICAL_DEMO_dual_porosity_matrix_to_fracture.csv
    der_2 = dp_p * (1.0 - 0.55 * np.exp(-((np.log10(t) - 0.6) ** 2) / 0.14))
    der_2[t < 0.08] = dp_p * (t[t < 0.08] / 0.08)
    dp_2 = np.cumsum(der_2 * np.gradient(np.log(t))) + 8.0
    p2 = os.path.join(demo_dir, "ANALYTICAL_DEMO_dual_porosity_matrix_to_fracture.csv")
    np.savetxt(p2, np.column_stack([t, dp_2]), delimiter=",", header="dt_hr,dp_psi", comments="")

    # 3. ANALYTICAL_DEMO_phase_redistribution_neg_deriv.csv (Fair 1981 hump -> dp' <= 0)
    dp_3 = np.maximum(
        1.0,
        20.0 * np.log(1.0 + 3.0 * t)
        + 35.0 * np.exp(-((np.log10(t) - 0.1) ** 2) / 0.08)
        - 25.0 * np.exp(-((np.log10(t) - 0.6) ** 2) / 0.08),
    )
    p3 = os.path.join(demo_dir, "ANALYTICAL_DEMO_phase_redistribution_neg_deriv.csv")
    np.savetxt(p3, np.column_stack([t, dp_3]), delimiter=",", header="dt_hr,dp_psi", comments="")

    # 4. Copy 1 SYNTHETIC_DEMO & 1 REAL_FIELD_DEMO từ locked_blind_test trong manifest đã kiểm toán
    manifest_csv = os.path.join(PROJECT_ROOT, "data", "data_manifest_audited.csv")
    if os.path.isfile(manifest_csv):
        df = pd.read_csv(manifest_csv)
        test_df = df[df["split"] == "locked_blind_test"]
        syn_rows = test_df[test_df["source_type"] == "physics_calibrated_synthetic"]
        if len(syn_rows) > 0:
            src_syn = os.path.join(PROJECT_ROOT, str(syn_rows.iloc[0]["filepath"]))
            if os.path.isfile(src_syn):
                shutil.copy2(src_syn, os.path.join(demo_dir, "SYNTHETIC_DEMO_" + os.path.basename(src_syn)))
        rf_rows = test_df[test_df["source_type"] == "real_field"]
        if len(rf_rows) > 0:
            src_rf = os.path.join(PROJECT_ROOT, str(rf_rows.iloc[0]["filepath"]))
            if os.path.isfile(src_rf):
                shutil.copy2(src_rf, os.path.join(demo_dir, "REAL_FIELD_DEMO_" + os.path.basename(src_rf)))

    # 5. Xuất 1 tệp Excel 4 sheet mẫu thật từ mã nguồn nâng cấp
    dual = extract_dual_welltest_curves(p1, L_factor=0.20)
    coord = PTACoordinatorAgent(device="cpu", enable_mamba=True, enable_kan=True)
    deck = dict(q_bpd=q, B_rb_stb=B, mu_cp=mu, h_ft=h, phi=phi, ct_psi_inv=ct, rw_ft=rw, t_producing_hr=120.0)
    diag = coord.diagnose_consensus(
        dual["dt_clean"],
        dual["dp_clean"],
        bourdet_dp=dual["bourdet_processed"],
        reservoir_inputs={**deck, "unit_system": "Field", "bourdet_raw": dual["bourdet_raw"], "has_explicit_deck": True},
        nonpositive_deriv_mask=dual["is_nonpositive_deriv"],
        phase_redistribution_detected=dual["phase_redistribution_detected"],
    )
    eng_r, eng_m, eng_n, _ = get_engineer_ground_truth(
        p1, t_clean=dual["dt_clean"], dp_clean=dual["dp_clean"], bourdet_dp=dual["bourdet_raw"]
    )
    from src.data.preprocessor import log_resample_curve
    t_grid_d, dp_res_d, derv_res_d = log_resample_curve(
        dual["dt_clean"], dual["dp_clean"], dual["bourdet_processed"], target_points=128
    )
    sample_bundle = {
        "file_name": os.path.basename(p1),
        "curve_info": {
            "t_grid": t_grid_d,
            "dp_res": dp_res_d,
            "derv_res": derv_res_d,
            "bourdet_raw": dual["bourdet_raw"],
        },
        "physics_parameters": diag["physics_parameters"],
        "resnet_probs": diag["agent_details"]["resnet_expert"]["predictions"],
        "trans_probs": diag["agent_details"]["transformer_expert"]["predictions"],
        "mamba_probs": diag["agent_details"]["mamba_expert"]["predictions"],
        "kan_probs": diag["agent_details"]["kan_expert"]["predictions"],
        "consensus_probs": diag["consensus_predictions"],
        "pre_gate_consensus_predictions": diag["pre_gate_consensus_predictions"],
        "gate_adjustments": diag["gate_adjustments"],
        "class_thresholds_used": diag["class_thresholds_used"],
        "temperatures_used": diag["temperatures_used"],
        "weight_info": diag["weight_info"],
        "detected_regimes": diag["consensus_regimes"],
        "continual_learning_info": diag.get("continual_learning_info", {}),
        "eng_regimes": eng_r,
        "eng_model": eng_m,
        "eng_notes": eng_n,
    }
    out_xlsx = os.path.join(sample_out_dir, "ANALYTICAL_DEMO_iarf_wbs_skin_verification_4sheet.xlsx")
    export_engineer_verification_workbook(sample_bundle, out_xlsx)

    # 6. Đồng bộ đầy đủ artifacts kiểm chứng vào verification/
    copies = [
        ("artifacts/blind_test_results.json", "blind_test_results.json"),
        ("artifacts/ablation_table.csv", "ablation_table.csv"),
        ("artifacts/confusion_per_class.csv", "confusion_per_class.csv"),
        ("artifacts/dataset_audit_summary.json", "dataset_audit_summary.json"),
        ("data/data_manifest_audited.csv", "data_manifest_audited.csv"),
        ("splits/locked_test_manifest.json", "locked_test_manifest.json"),
        ("docs/TECH_VERIFICATION_LOG.md", "TECH_VERIFICATION_LOG.md"),
    ]
    for src_rel, dst_name in copies:
        sp = os.path.join(PROJECT_ROOT, src_rel)
        if os.path.isfile(sp):
            shutil.copy2(sp, os.path.join(verif_dir, dst_name))

    print(f"[DEMO BUNDLE OK] demo_samples={sorted(os.listdir(demo_dir))}")
    print(f"[SAMPLE OUTPUT OK] {out_xlsx} ({os.path.getsize(out_xlsx):,} bytes)")
    print(f"[VERIFICATION DIR OK] {sorted(os.listdir(verif_dir))}")


if __name__ == "__main__":
    main()
