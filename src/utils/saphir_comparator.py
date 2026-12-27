"""
Trình nạp và đối chiếu kết quả xuất từ phần mềm thương mại KAPPA Saphir (Schema Importer & Comparator).
Hỗ trợ tệp đường cong (.csv/.txt) và bảng tóm tắt thông số tham chiếu (.csv/.json/.txt).
Nếu chưa có tệp tham chiếu Saphir thực tế từ người dùng, trả về trạng thái `PENDING_USER_EXTERNAL_DATA`.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd


def load_saphir_reference_export(filepath: str) -> Dict[str, Any]:
    """
    Đọc tệp kết quả xuất từ KAPPA Saphir (JSON hoặc CSV dạng bảng thông số / chuỗi đo).
    Trả về từ điển chuẩn gồm `parameters` (kh, k, skin, C) và `curve` (dt, dp, dp_prime) nếu có.
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Không tìm thấy tệp tham chiếu Saphir: {filepath}")

    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".json":
        with open(filepath, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return {
            "source_file": filepath,
            "source_type": "saphir",
            "parameters": payload.get("parameters", payload),
            "curve": payload.get("curve"),
        }

    # Hỗ trợ CSV/TXT có dấu phân cách ',' ';' hoặc '\t'
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        head = f.read(1024)
    sep = "\t" if "\t" in head and "," not in head else (";" if head.count(";") > head.count(",") else ",")
    df = pd.read_csv(filepath, sep=sep)
    cols = {str(c).strip().lower(): c for c in df.columns}

    params: Dict[str, float] = {}
    curve: Optional[Dict[str, list]] = None

    # Trường hợp bảng key-value (parameter, value)
    if "parameter" in cols and "value" in cols:
        for _, row in df.iterrows():
            k = str(row[cols["parameter"]]).strip().lower()
            try:
                v = float(row[cols["value"]])
            except Exception:
                continue
            if k in ("kh", "k.h", "permeability_thickness"):
                params["kh"] = v
            elif k in ("k", "permeability"):
                params["k"] = v
            elif k in ("s", "skin", "skin_factor"):
                params["skin"] = v
            elif k in ("c", "storage", "wellbore_storage"):
                params["wellbore_storage_bbl_psi"] = v
    else:
        # Trường hợp chuỗi đo Saphir (dt, dp, derv) kèm tùy chọn cột thông số
        t_col = next((cols[k] for k in ("dt", "time", "elapsed_time", "delta_t", "time_hr") if k in cols), None)
        dp_col = next((cols[k] for k in ("dp", "delta_p", "p_diff", "pressure_drop") if k in cols), None)
        der_col = next((cols[k] for k in ("derv", "dp'", "dp_prime", "derivative", "bourdet_derivative") if k in cols), None)
        if t_col and dp_col:
            curve = {
                "dt": pd.to_numeric(df[t_col], errors="coerce").dropna().tolist(),
                "dp": pd.to_numeric(df[dp_col], errors="coerce").dropna().tolist(),
                "dp_prime": pd.to_numeric(df[der_col], errors="coerce").dropna().tolist() if der_col else [],
            }
        for target_k, aliases in (
            ("kh", ("kh", "kh_md_ft")),
            ("k", ("k", "k_md")),
            ("skin", ("skin", "s")),
            ("wellbore_storage_bbl_psi", ("c", "storage_c", "c_bbl_psi")),
        ):
            col = next((cols[a] for a in aliases if a in cols), None)
            if col is not None:
                try:
                    params[target_k] = float(pd.to_numeric(df[col], errors="coerce").dropna().iloc[0])
                except Exception:
                    pass

    return {
        "source_file": filepath,
        "source_type": "saphir",
        "parameters": params,
        "curve": curve,
    }


def compare_with_saphir(
    estimated_params: Dict[str, Any],
    saphir_ref: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Đối chiếu sai số tương đối và tuyệt đối giữa `estimate_reservoir_parameters` và kết quả Saphir."""
    if not saphir_ref or not saphir_ref.get("parameters"):
        return {
            "status": "PENDING_USER_EXTERNAL_DATA",
            "message": "Chưa có tệp tham chiếu xuất từ KAPPA Saphir để đối chiếu.",
            "comparisons": {},
        }

    ref_p = saphir_ref["parameters"]
    comps: Dict[str, Dict[str, float]] = {}
    for key in ("kh", "k", "skin", "wellbore_storage_bbl_psi"):
        if key not in ref_p or estimated_params.get(key) is None:
            continue
        ref_v = float(ref_p[key])
        est_v = float(estimated_params[key])
        abs_err = abs(est_v - ref_v)
        rel_err = (abs_err / max(abs(ref_v), 1e-6)) * 100.0
        comps[key] = {
            "estimated": round(est_v, 4),
            "saphir_ref": round(ref_v, 4),
            "abs_error": round(abs_err, 4),
            "rel_error_pct": round(rel_err, 2),
        }

    return {
        "status": "COMPARED",
        "source_file": saphir_ref.get("source_file"),
        "comparisons": comps,
    }
