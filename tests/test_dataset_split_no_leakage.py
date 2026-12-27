"""
Unit Tests kiểm định tính toàn vẹn chống rò rỉ dữ liệu của `data/data_manifest_audited.csv`
và `splits/locked_test_manifest.json` (Group Split theo well_id/model_id).
"""

import hashlib
import json
import os
import pandas as pd
import pytest


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANIFEST_CSV = os.path.join(PROJECT_ROOT, "data", "data_manifest_audited.csv")
LOCKED_JSON = os.path.join(PROJECT_ROOT, "splits", "locked_test_manifest.json")


def test_audited_manifest_exists_and_has_10000_unique_files():
    assert os.path.isfile(MANIFEST_CSV), "Thiếu data/data_manifest_audited.csv"
    df = pd.read_csv(MANIFEST_CSV)
    expected_cols = {
        "sample_id",
        "well_id",
        "model_id",
        "source_type",
        "filepath",
        "sha256",
        "curve_hash",
        "test_type",
        "label_source",
        "verified_by",
        "regimes_multilabel",
        "split",
    }
    assert expected_cols.issubset(set(df.columns))
    assert len(df) == 10000
    assert df["sample_id"].nunique() == 10000
    assert set(df["split"].unique()) == {"train", "val", "locked_blind_test"}
    # Đảm bảo tuyệt đối không gắn nhãn Physics_Calibrated synthetic thành real_field
    synth_mask = df["filepath"].astype(str).str.contains("Physics_Calibrated", case=False, na=False)
    if synth_mask.any():
        assert set(df.loc[synth_mask, "source_type"].unique()) == {"physics_calibrated_synthetic"}


def test_group_split_zero_overlap_and_locked_manifest_sha256():
    assert os.path.isfile(LOCKED_JSON), "Thiếu splits/locked_test_manifest.json"
    df = pd.read_csv(MANIFEST_CSV)

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "locked_blind_test"]

    assert len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0

    # Zero overlap across all 5 leakage keys
    for key in ("sample_id", "well_id", "model_id", "sha256", "curve_hash"):
        s_tr = set(train_df[key].dropna().astype(str))
        s_va = set(val_df[key].dropna().astype(str))
        s_te = set(test_df[key].dropna().astype(str))
        assert len(s_tr & s_va) == 0, f"Overlap train-val on {key}"
        assert len(s_tr & s_te) == 0, f"Overlap train-test on {key}"
        assert len(s_va & s_te) == 0, f"Overlap val-test on {key}"

    with open(LOCKED_JSON, "r", encoding="utf-8") as f:
        locked = json.load(f)

    assert locked["split_summary"]["locked_blind_test"]["count"] == len(test_df)
    for key in ("sample_id", "well_id", "model_id", "sha256", "curve_hash"):
        assert locked["overlaps"][key] == {
            "train_vs_val": 0,
            "train_vs_locked_blind_test": 0,
            "val_vs_locked_blind_test": 0,
        }
    assert "manifest_sha256" in locked and len(locked["manifest_sha256"]) == 64

    test_ids_sorted = sorted(test_df["sample_id"].astype(str).tolist())
    assert sorted(locked["locked_blind_test_sample_ids"]) == test_ids_sorted
