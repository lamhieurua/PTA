"""
Kịch bản kiểm chứng độc lập trên dữ liệu giếng thực ngoại lai (chưa từng vào train)
và tệp xuất tham chiếu từ phần mềm thương mại KAPPA Saphir.
Nếu chưa có tệp ngoại lai do người dùng cung cấp, trả về `PENDING_USER_EXTERNAL_DATA`.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.agents.coordinator_agent import PTACoordinatorAgent
from src.data.preprocessor import extract_dual_welltest_curves
from src.utils.saphir_comparator import compare_with_saphir, load_saphir_reference_export


def verify_external_directory(external_dir: str, saphir_ref_path: str = None):
    if not external_dir or not os.path.isdir(external_dir):
        report = {
            "status": "PENDING_USER_EXTERNAL_DATA",
            "message": "Chưa có thư mục dữ liệu giếng thực độc lập chưa từng vào train (CSV/TXT/XLSX) hoặc tệp xuất Saphir.",
            "expected_dir": external_dir or "data/external_field_unseen/",
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return report

    files = []
    for ext in ("*.csv", "*.txt", "*.xlsx", "*.xls"):
        files.extend(glob.glob(os.path.join(external_dir, ext)))
    files = sorted(set(files))
    if not files:
        report = {
            "status": "PENDING_USER_EXTERNAL_DATA",
            "message": f"Thư mục {external_dir} hiện trống.",
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return report

    saphir_ref = load_saphir_reference_export(saphir_ref_path) if (saphir_ref_path and os.path.isfile(saphir_ref_path)) else None
    coord = PTACoordinatorAgent(enable_mamba=True, enable_kan=True)
    results = []
    for fp in files:
        dual = extract_dual_welltest_curves(fp, L_factor=0.25)
        if dual is None:
            results.append({"file": fp, "status": "SKIPPED_INVALID_CURVE"})
            continue
        diag = coord.diagnose_consensus(
            dual["dt_clean"],
            dual["dp_clean"],
            bourdet_dp=dual["bourdet_processed"],
            reservoir_inputs={
                **dual["deck_inputs"],
                "unit_system": dual["detected_unit_system"],
                "bourdet_raw": dual["bourdet_raw"],
                "has_explicit_deck": dual["has_explicit_deck"],
            },
            nonpositive_deriv_mask=dual["is_nonpositive_deriv"],
            phase_redistribution_detected=dual["phase_redistribution_detected"],
        )
        results.append({
            "file": fp,
            "detected_regimes": diag["consensus_regimes"],
            "agreement_score": round(diag["agreement_score"] * 100.0, 2),
            "ood_flag_label": diag["ood_flag_label"],
            "physics_parameters": {
                k: diag["physics_parameters"].get(k)
                for k in ("kh", "k", "skin", "dimensionless_storage_CD", "radius_of_investigation_ft", "ci_method")
            },
            "saphir_comparison": compare_with_saphir(diag["physics_parameters"], saphir_ref),
            "warnings": dual["warnings"],
        })

    out = {"status": "COMPLETED", "count": len(results), "results": results}
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(PROJECT_ROOT, "data", "external_field_unseen"))
    ap.add_argument("--saphir", default=None)
    ap.add_argument("--check-pending", action="store_true")
    args = ap.parse_args()
    verify_external_directory(args.dir, args.saphir)
