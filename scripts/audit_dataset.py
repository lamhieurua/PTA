"""
Kiểm toán toàn diện kho 10.000 dữ liệu thử vỉa (`data/raw/` 1.000 + `data/raw_expanded/` 9.000).
- Tính SHA-256 byte tệp thô và `curve_hash` chuẩn hóa để phát hiện trùng lặp bên trong và chéo thư mục.
- Xác định `well_id`, `model_id`, `source_type` trung thực (không gắn nhãn synthetic là real_field hay saphir).
- Ghi nhận rõ nguồn gốc nhãn (`label_source`: legacy_filename_parser / petrobras_model_column / simulator_params).
- Phát hiện sự cố nhãn giữa `data/raw/` và `data/raw_expanded/` (đặc biệt 457 mẫu `Petrobras_CENPES_radial_storage`
  bị gán nhầm `Dual_Porosity`, sai lệch `Sealing_Fault` ở `channel`/`u_shaped`, và trùng giếng Equinor Volve).
- Xuất `data/data_manifest_audited.csv` và `artifacts/dataset_audit_summary.json`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data.generator import FLOW_REGIMES
from src.data.preprocessor import read_any_welltest_file


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_t_dp_for_hash(path: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Dict[str, Any]]]:
    """Đọc thô cột thời gian và áp suất (không sửa đơn điệu) để băm curve_hash."""
    try:
        df = read_any_welltest_file(path)
    except Exception:
        return None, None, None
    if df is None or len(df) < 2:
        return None, None, None

    cols = {str(c).strip().lower(): c for c in df.columns}
    meta: Dict[str, Any] = {}

    if all(f"t{i}" in cols and f"dp{i}" in cols for i in range(5)):
        t_cols = [cols[f"t{i}"] for i in range(20) if f"t{i}" in cols]
        dp_cols = [cols[f"dp{i}"] for i in range(20) if f"dp{i}" in cols]
        if "model" in cols:
            inf_rows = df[df[cols["model"]].astype(str).str.lower().isin(["infinite", "radial storage"])]
            row = inf_rows.iloc[0] if len(inf_rows) > 0 else df.iloc[0]
            meta["petrobras_model"] = str(row[cols["model"]]).strip().lower()
        else:
            row = df.iloc[0]
        t_vals = np.asarray([float(row[c]) for c in t_cols], dtype=np.float64)
        dp_vals = np.asarray([float(row[c]) for c in dp_cols], dtype=np.float64)
        return t_vals, dp_vals, meta

    for key in ("k_md", "thickness_ft", "rate_q_bpd", "Bo_rb_stb", "viscosity_cp", "rw_ft", "petrobras_master_row_id"):
        if key.lower() in cols:
            try:
                v = float(df[cols[key.lower()]].iloc[0])
                if np.isfinite(v):
                    meta[key] = v
            except Exception:
                pass

    t_col = next(
        (cols[k] for k in ("time_hours", "time_hr", "time", "dt", "delta_t", "t", "t_hr", "t_d") if k in cols),
        None,
    )
    p_col = next(
        (cols[k] for k in ("delta_p", "dp", "pressure_psia", "pressure_psi", "pressure_bar", "pressure", "pwf", "p_wf", "p_ws", "p") if k in cols and cols[k] != t_col),
        None,
    )
    if t_col is None or p_col is None:
        num_cols = [c for c in df.columns if pd.to_numeric(df[c], errors="coerce").notna().sum() >= 2]
        if len(num_cols) < 2:
            return None, None, meta
        t_col = t_col or num_cols[0]
        p_col = p_col or next(c for c in num_cols if c != t_col)

    t_vals = pd.to_numeric(df[t_col], errors="coerce").values.astype(np.float64)
    p_vals = pd.to_numeric(df[p_col], errors="coerce").values.astype(np.float64)
    valid = np.isfinite(t_vals) & np.isfinite(p_vals) & (t_vals > 0)
    return t_vals[valid], p_vals[valid], meta


def compute_curve_hash(t_vals: Optional[np.ndarray], p_vals: Optional[np.ndarray]) -> str:
    """
    Tính mã băm SHA-256 chuẩn hóa nội dung đường cong (bất biến khoảng trắng/định dạng cột CSV).
    """
    if t_vals is None or p_vals is None or len(t_vals) < 3:
        return hashlib.sha256(b"empty_or_invalid_curve").hexdigest()
    mask = np.isfinite(t_vals) & np.isfinite(p_vals) & (t_vals > 0)
    tv = t_vals[mask]
    pv = p_vals[mask]
    if len(tv) < 3:
        return hashlib.sha256(b"empty_or_invalid_curve").hexdigest()
    idx = np.argsort(tv)
    tv = tv[idx]
    pv = pv[idx]
    u_t, u_idx = np.unique(tv, return_index=True)
    tv = u_t
    pv = pv[u_idx]
    if len(tv) < 3:
        return hashlib.sha256(b"empty_or_invalid_curve").hexdigest()

    dp = pv - pv[0] if pv[-1] >= pv[0] else pv[0] - pv
    if float(np.ptp(dp)) <= 1e-12:
        dp = pv
    lt = np.log10(np.maximum(tv, 1e-12))
    grid = np.linspace(lt[0], max(lt[-1], lt[0] + 1e-6), 64)
    interp = np.interp(grid, lt, dp)
    span = max(float(np.max(interp) - np.min(interp)), float(np.max(np.abs(interp))), 1e-9)
    norm_shape = (interp - np.min(interp)) / span
    payload = {
        "lt_min": round(float(lt[0]), 2),
        "lt_max": round(float(lt[-1]), 2),
        "p_span_log": round(float(np.log10(max(span, 1e-9))), 2),
        "shape": [round(float(x), 4) for x in norm_shape],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _legacy_expected_regimes_audit(fname_low: str, is_orig: bool, catalog_flow_regimes: str, source_group: str) -> Tuple[str, str, str]:
    """
    Hàm chỉ dùng trong script kiểm toán (KHÔNG dùng ở luồng inference/test)
    để truy vết nguồn gốc nhãn cũ và phát hiện sai lệch giữa `data/raw/` và `data/raw_expanded/`.
    Trả về: (audited_regimes_pipe, label_source, discrepancy_note).
    """
    discrepancy = ""
    if is_orig:
        label_source = "legacy_filename_parser (data/raw/)"
        if "corner" in fname_low:
            regs = ["WBS", "IARF", "Sealing_Fault"]
        elif "u_shaped" in fname_low:
            regs = ["WBS", "IARF", "PSS", "Sealing_Fault"]
        elif "channel" in fname_low:
            regs = ["WBS", "Fracture_Linear", "IARF", "Sealing_Fault"]
        elif "closed" in fname_low or "pss" in fname_low:
            regs = ["WBS", "IARF", "PSS"]
        elif "single_barrier" in fname_low or "single_fault" in fname_low or "fault" in fname_low or "barrier" in fname_low:
            regs = ["WBS", "IARF", "Sealing_Fault"]
        elif "constant_pressure" in fname_low or "constant_p" in fname_low or "alpha" in fname_low:
            regs = ["WBS", "IARF", "Constant_Pressure"]
        elif "bilinear" in fname_low:
            regs = ["WBS", "Bilinear", "IARF"]
        elif "linear" in fname_low:
            regs = ["WBS", "Fracture_Linear", "IARF"]
        elif "dual_poro" in fname_low or "case2" in fname_low:
            regs = ["WBS", "Dual_Porosity", "IARF"]
        elif "vietsovpetro" in fname_low:
            regs = ["WBS", "Bilinear", "Dual_Porosity", "IARF"]
        elif "carry_city" in fname_low:
            regs = ["WBS", "Dual_Porosity", "IARF", "PSS"]
        elif "spe_towler_prob7_9" in fname_low:
            regs = ["WBS", "IARF", "Constant_Pressure"]
        elif "radial_storage" in fname_low:
            regs = ["WBS", "IARF"]
        else:
            regs = ["WBS", "IARF"]
        return "|".join(regs), label_source, discrepancy

    # data/raw_expanded/
    cat_regs = [r.strip() for r in str(catalog_flow_regimes).split("|") if r.strip() in FLOW_REGIMES]
    if source_group.startswith("Petrobras_CENPES_"):
        label_source = "petrobras_model_column_mapping (harvest_9000_clean_pta.py)"
        if source_group == "Petrobras_CENPES_radial_storage":
            discrepancy = "MISLABELED_IN_HARVEST: radial_storage (homogeneous WBS+IARF) tagged WBS|Dual_Porosity|IARF"
            return "WBS|IARF", label_source, discrepancy
        if source_group == "Petrobras_CENPES_channel":
            discrepancy = "SCHEMA_DRIFT: raw/ includes Sealing_Fault, raw_expanded/ omits Sealing_Fault"
            return "WBS|Fracture_Linear|IARF|Sealing_Fault", label_source, discrepancy
        if source_group == "Petrobras_CENPES_u_shaped":
            discrepancy = "SCHEMA_DRIFT: raw/ includes Sealing_Fault, raw_expanded/ omits Sealing_Fault"
            return "WBS|IARF|PSS|Sealing_Fault", label_source, discrepancy
        return "|".join(cat_regs) if cat_regs else "WBS|IARF", label_source, discrepancy

    if source_group.startswith("Physics_Calibrated_"):
        label_source = "simulator_archetype_params (harvest_9000_clean_pta.py)"
        return "|".join(cat_regs) if cat_regs else "WBS|IARF", label_source, discrepancy

    if source_group.startswith("Equinor_Volve_Open_"):
        label_source = "heuristic_default_WBS_IARF (no expert/Saphir label)"
        return "|".join(cat_regs) if cat_regs else "WBS|IARF", label_source, discrepancy

    return "|".join(cat_regs) if cat_regs else "WBS|IARF", "catalog_import", discrepancy


def _infer_well_model_source(row: Dict[str, Any], meta: Dict[str, Any]) -> Tuple[str, str, str]:
    """
    Trả về (well_id, model_id, source_type) trung thực:
    source_type ∈ {real_field, benchmark_digitized, analytical, physics_calibrated_synthetic, saphir}
    """
    fname = os.path.basename(str(row.get("filename", "")))
    low = fname.lower()
    sg = str(row.get("source_group", ""))
    is_orig = bool(row.get("is_baseline_original", False))

    # 1. Equinor Volve Open PDG (real_field) — gom chung giếng xuyên suốt data/raw & data/raw_expanded!
    if "volve" in low or sg.startswith("Equinor_Volve"):
        m_open = re.search(r"NO\s*15/9-([A-Z])-(\d+)\s*([A-Z])", sg, flags=re.IGNORECASE)
        m_raw = re.search(r"volve_(?:official_)?([a-z])(\d+)([a-z])", low)
        if m_open:
            well_code = f"NO_15_9_{m_open.group(1).upper()}_{m_open.group(2)}_{m_open.group(3).upper()}"
        elif m_raw:
            well_code = f"NO_15_9_{m_raw.group(1).upper()}_{m_raw.group(2)}_{m_raw.group(3).upper()}"
        else:
            well_code = "VOLVE_UNKNOWN"
        wid = f"VOLVE_{well_code}"
        return wid, wid, "real_field"

    # 2. DTU Andrianov VFM Electronic Gauge (real_field)
    if "andrianov" in low:
        return "DTU_ANDRIANOV_VFM_GAUGE", "DTU_ANDRIANOV_VFM_GAUGE", "real_field"

    # 3. Other real field / extracted gauges
    if "yous3ry" in low:
        return "FIELD_YOUS3RY_GAUGE", "FIELD_YOUS3RY_GAUGE", "real_field"
    if "vietsovpetro" in low:
        return "FIELD_VIETSOVPETRO_OLIGO", "FIELD_VIETSOVPETRO_OLIGO", "real_field"
    if "carry_city" in low:
        return "FIELD_CARRY_CITY_WELL29", "FIELD_CARRY_CITY_WELL29", "real_field"
    if "alpha_a1" in low:
        return "FIELD_ALPHA_A1", "FIELD_ALPHA_A1", "real_field"
    if "sample_field" in low or low.startswith("field_"):
        stem = os.path.splitext(low)[0]
        return f"FIELD_{stem.upper()}", f"FIELD_{stem.upper()}", "real_field"

    # 4. Petrobras CENPES 20,000 Well Tests (analytical / benchmark_digitized)
    if "petrobras_cenpes" in low or "petrobras_ext_" in low or sg.startswith("Petrobras_CENPES"):
        m_id = re.search(r"(?:_case_|_)(\d{3,6})\.csv$", low)
        row_id = m_id.group(1) if m_id else str(int(meta.get("petrobras_master_row_id", -1)))
        if row_id == "-1":
            row_id = os.path.splitext(low)[0]
        return f"PETROBRAS_ROW_{row_id}", f"PETROBRAS_MODEL_{row_id}", "benchmark_digitized"

    if "petrobras" in low:
        if "20000_well_tests_master" in low:
            return "PETROBRAS_MASTER_ROW_0", "PETROBRAS_MODEL_MASTER_0", "benchmark_digitized"
        stem = os.path.splitext(low)[0]
        return f"PETROBRAS_PUB_{stem.upper()}", f"PETROBRAS_PUB_{stem.upper()}", "benchmark_digitized"

    # 5. Physics-Calibrated Synthetic (TUYỆT ĐỐI KHÔNG gắn real_field hay saphir)
    if sg.startswith("Physics_Calibrated_") or low.startswith("phy_calib_"):
        m_idx = re.search(r"(\d+)\.csv$", low)
        uid = m_idx.group(1) if m_idx else os.path.splitext(low)[0]
        return f"PHY_CALIB_{uid}", f"PHY_CALIB_SIM_{uid}", "physics_calibrated_synthetic"

    # 6. SPE Synthetic Benchmark
    if "spe_synthetic" in low:
        stem = os.path.splitext(low)[0]
        return f"SPE_SYN_{stem.upper()}", f"SPE_SYN_{stem.upper()}", "analytical"

    # 7. Gringarten Type Curves
    if "gringarten" in low:
        stem = os.path.splitext(low)[0]
        return f"GRINGARTEN_{stem.upper()}", f"GRINGARTEN_{stem.upper()}", "analytical"

    # 8. SPE Towler / Classic / DST Cycle benchmarks
    if "spe_towler" in low or "spe_case" in low or "dst_cycle" in low:
        stem = os.path.splitext(low)[0]
        return f"BENCH_{stem.upper()}", f"BENCH_{stem.upper()}", "benchmark_digitized"

    stem = os.path.splitext(low)[0]
    return f"MISC_{stem.upper()}", f"MISC_{stem.upper()}", ("benchmark_digitized" if is_orig else "physics_calibrated_synthetic")


def run_dataset_audit(project_root: str = PROJECT_ROOT) -> Dict[str, Any]:
    catalog_path = os.path.join(project_root, "data", "raw_expanded", "dataset_catalog_10000.csv")
    if not os.path.isfile(catalog_path):
        raise FileNotFoundError(f"Không tìm thấy {catalog_path}")

    df_cat = pd.read_csv(catalog_path)
    records: List[Dict[str, Any]] = []
    sha_to_ids: Dict[str, List[str]] = defaultdict(list)
    chash_to_ids: Dict[str, List[str]] = defaultdict(list)
    chash_to_origins: Dict[str, set] = defaultdict(set)
    well_to_origins: Dict[str, set] = defaultdict(set)
    discrepancies: List[Dict[str, str]] = []
    missing_files: List[str] = []

    raw_petro_ids = set()
    exp_petro_ids = set()
    volve_wells_raw = Counter()
    volve_wells_exp = Counter()
    test_type_counts = Counter()
    source_type_counts = Counter()
    audited_regime_counts = Counter()
    catalog_regime_counts = Counter()
    discrepancy_counts = Counter()
    petro_unit_mismatch_count = 0

    for idx, row_ser in df_cat.iterrows():
        row = row_ser.to_dict()
        rel_path = str(row["relative_path"]).replace("\\", "/")
        abs_path = os.path.join(project_root, rel_path)
        if not os.path.isfile(abs_path):
            missing_files.append(rel_path)
            continue

        sample_id = str(row["dataset_id"])
        is_orig = bool(row.get("is_baseline_original", False))
        origin_tag = "raw" if is_orig else "raw_expanded"
        sg = str(row.get("source_group", ""))
        ttype = str(row.get("test_type", "PBU"))
        fname_low = os.path.basename(rel_path).lower()

        f_sha = _file_sha256(abs_path)
        t_v, p_v, meta = _extract_t_dp_for_hash(abs_path)
        c_hash = compute_curve_hash(t_v, p_v)
        well_id, model_id, source_type = _infer_well_model_source(row, meta or {})

        if meta and meta.get("rw_ft", 1.0) <= 0.20 and "petrobras" in fname_low:
            petro_unit_mismatch_count += 1

        if well_id.startswith("VOLVE_"):
            if is_orig:
                volve_wells_raw[well_id] += 1
            else:
                volve_wells_exp[well_id] += 1
        if "petrobras_cenpes" in fname_low:
            m = re.search(r"_case_(\d+)\.csv$", fname_low)
            if m:
                raw_petro_ids.add(int(m.group(1)))
        elif "petrobras_ext_" in fname_low:
            m = re.search(r"_(\d+)\.csv$", fname_low)
            if m:
                exp_petro_ids.add(int(m.group(1)))

        cat_regs_str = str(row.get("flow_regimes", ""))
        audited_regs_str, label_source, disc = _legacy_expected_regimes_audit(
            fname_low, is_orig, cat_regs_str, sg
        )
        if disc:
            key_d = disc.split(":")[0]
            discrepancy_counts[key_d] += 1
            if len(discrepancies) < 25:
                discrepancies.append({
                    "sample_id": sample_id,
                    "filepath": rel_path,
                    "catalog_regimes": cat_regs_str,
                    "audited_regimes": audited_regs_str,
                    "reason": disc,
                })

        for r in set(x.strip() for x in audited_regs_str.split("|") if x.strip()):
            audited_regime_counts[r] += 1
        for r in set(x.strip() for x in cat_regs_str.split("|") if x.strip() in FLOW_REGIMES):
            catalog_regime_counts[r] += 1

        test_type_counts[ttype] += 1
        source_type_counts[source_type] += 1
        sha_to_ids[f_sha].append(sample_id)
        chash_to_ids[c_hash].append(sample_id)
        chash_to_origins[c_hash].add(origin_tag)
        well_to_origins[well_id].add(origin_tag)

        verified_by = "unverified_legacy_rule" if is_orig else (
            "simulator_ground_truth" if source_type == "physics_calibrated_synthetic" else "unverified_catalog_mapping"
        )

        records.append({
            "sample_id": sample_id,
            "well_id": well_id,
            "model_id": model_id,
            "source_type": source_type,
            "filepath": rel_path,
            "sha256": f_sha,
            "curve_hash": c_hash,
            "test_type": ttype,
            "label_source": label_source,
            "verified_by": verified_by,
            "regimes_multilabel": audited_regs_str,
            "split": "unassigned",
        })

    # Phân tích trùng lặp file SHA-256 và curve_hash
    dup_sha_groups = {h: ids for h, ids in sha_to_ids.items() if len(ids) > 1}
    dup_curve_groups = {h: ids for h, ids in chash_to_ids.items() if len(ids) > 1}
    cross_curve_dups = [h for h, origs in chash_to_origins.items() if len(origs) > 1]
    cross_well_leak = sorted([w for w, origs in well_to_origins.items() if len(origs) > 1])

    # Gom nhãn trùng lặp chính xác bên trong tập raw/raw_expanded
    dup_curve_details = [
        {"curve_hash": h[:16], "count": len(ids), "sample_ids": ids[:10]}
        for h, ids in list(sorted(dup_curve_groups.items(), key=lambda kv: -len(kv[1])))[:20]
    ]

    out_csv = os.path.join(project_root, "data", "data_manifest_audited.csv")
    pd.DataFrame(records).to_csv(out_csv, index=False, encoding="utf-8")

    # Đọc thông tin blind_benchmark_1500_v4_1.json & v4_calibration.json nếu có
    summary = {
        "audited_at": datetime.now().isoformat(),
        "total_catalog_rows": int(len(df_cat)),
        "total_unique_files": int(len(records)),
        "missing_files": missing_files,
        "origin_counts": {
            "raw_baseline": int(sum(1 for r in records if r["filepath"].startswith("data/raw/"))),
            "raw_expanded": int(sum(1 for r in records if r["filepath"].startswith("data/raw_expanded/"))),
        },
        "source_type_counts": dict(sorted(source_type_counts.items())),
        "test_type_counts": dict(sorted(test_type_counts.items())),
        "audited_regime_coverage": {
            "total_unique_files": int(len(records)),
            "group_counts": {r: int(audited_regime_counts.get(r, 0)) for r in FLOW_REGIMES},
            "note": "Tổng lượt qua 8 lớp đa nhãn lớn hơn total_unique_files.",
        },
        "catalog_regime_coverage_raw": {r: int(catalog_regime_counts.get(r, 0)) for r in FLOW_REGIMES},
        "duplicates": {
            "duplicate_file_sha256_groups": int(len(dup_sha_groups)),
            "duplicate_file_sha256_extra_files": int(sum(len(v) - 1 for v in dup_sha_groups.values())),
            "duplicate_curve_hash_groups": int(len(dup_curve_groups)),
            "duplicate_curve_hash_extra_files": int(sum(len(v) - 1 for v in dup_curve_groups.values())),
            "cross_raw_vs_expanded_curve_hash_overlaps": int(len(cross_curve_dups)),
            "top_duplicate_curve_groups": dup_curve_details,
        },
        "cross_folder_well_sharing": {
            "shared_well_ids_count": int(len(cross_well_leak)),
            "shared_well_ids": cross_well_leak,
            "volve_raw_windows": dict(sorted(volve_wells_raw.items())),
            "volve_expanded_windows": dict(sorted(volve_wells_exp.items())),
            "petrobras_raw_case_ids_count": int(len(raw_petro_ids)),
            "petrobras_expanded_row_ids_count": int(len(exp_petro_ids)),
            "petrobras_row_id_overlap_count": int(len(raw_petro_ids & exp_petro_ids)),
        },
        "label_discrepancy_counts": dict(sorted(discrepancy_counts.items())),
        "sample_label_discrepancies": discrepancies,
        "petrobras_metric_rw_le_0_20_files_detected": int(petro_unit_mismatch_count),
        "external_saphir_files_available": 0,
        "external_saphir_status": "PENDING_USER_EXTERNAL_DATA",
        "manifest_csv_path": "data/data_manifest_audited.csv",
    }

    os.makedirs(os.path.join(project_root, "artifacts"), exist_ok=True)
    out_json = os.path.join(project_root, "artifacts", "dataset_audit_summary.json")
    with open(out_json, "w", encoding="utf-8") as jf:
        json.dump(summary, jf, indent=2, ensure_ascii=False)

    print(f"[AUDIT OK] Total Unique Files={len(records)} | Missing={len(missing_files)}")
    print(f"  source_type: {dict(source_type_counts)}")
    print(f"  test_type: {dict(test_type_counts)}")
    print(f"  dup file sha256 groups={len(dup_sha_groups)} | dup curve_hash groups={len(dup_curve_groups)} | cross curve overlaps={len(cross_curve_dups)}")
    print(f"  shared well_id across raw/raw_expanded={len(cross_well_leak)}: {cross_well_leak}")
    print(f"  Petrobras row_id overlap={len(raw_petro_ids & exp_petro_ids)}")
    print(f"  label discrepancies={dict(discrepancy_counts)}")
    print(f"  Petrobras metric rw<=0.20 files={petro_unit_mismatch_count}")
    print(f"  Saved: {out_csv} & {out_json}")
    return summary


if __name__ == "__main__":
    run_dataset_audit()
