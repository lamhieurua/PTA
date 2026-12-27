"""
Kiểm thử đơn vị toàn diện (Zero-Network Pytest Suite) cho:
1. Bộ lọc Vật lý Nghiêm ngặt & Chống Trùng lặp SHA256 (`scripts/harvest_9000_clean_pta.py`).
2. Luồng Harvest Offline Mô phỏng (`allow_network=False`) & Toàn vẹn Kho 10.000 Dữ liệu Sạch.
3. Bảo toàn Tuyệt đối 1.000 Tệp Gốc (`data/raw/`) và Trọng số Hiện tại (`data/best_*.pth`).
4. Kho Hội thoại Huấn luyện Gemma 4 (`data/llm_finetune/gemma4_petroleum_sft.jsonl` >= 15.000 mẫu).
5. Kiểm định Cú pháp Python & Cấu trúc `nbformat v4` của 2 Google Colab Notebooks (`notebooks/`).
"""

import ast
import json
import os
import sys

import nbformat
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.build_petroleum_llm_corpus import validate_sft_record
from scripts.harvest_9000_clean_pta import (
    compute_canonical_curve_sha256,
    run_harvest_pipeline,
    strict_physics_gate,
)
from src.data.forward_solver import generate_analytical_curve
from src.utils.session_manager import collect_all_1000_datasets


def _strip_notebook_magics(src: str) -> str:
    """Loại bỏ dòng magic/shell (! hoặc %) nếu có trước khi phân tích AST."""
    kept = []
    for line in src.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            kept.append("")
        else:
            kept.append(line)
    return "\n".join(kept)


def test_strict_physics_gate_rejects_invalid_and_duplicates():
    """Kiểm định từ chối: < 15 điểm, NaN/Inf, tín hiệu suy biến toàn 0, và trùng SHA256."""
    # 1. Ít hơn 15 điểm đo
    t_short = np.geomspace(0.01, 10.0, 10)
    dp_short = 15.0 * np.log1p(t_short * 20.0)
    ok_short, reason_short, _ = strict_physics_gate(t_short, dp_short)
    assert not ok_short
    assert reason_short

    # 2. Chứa NaN / Inf trên phần lớn chuỗi hoặc khiến số điểm sạch không hợp lệ
    t_bad = np.geomspace(0.01, 10.0, 20)
    dp_bad = np.full(20, np.nan, dtype=np.float64)
    dp_bad[0] = np.inf
    ok_bad, _, _ = strict_physics_gate(t_bad, dp_bad)
    assert not ok_bad

    # 3. Chuỗi phẳng toàn 0 / suy biến đạo hàm không biến thiên
    t_flat = np.geomspace(0.01, 20.0, 40)
    dp_zero = np.zeros_like(t_flat)
    ok_zero, _, _ = strict_physics_gate(t_flat, dp_zero)
    assert not ok_zero

    dp_const = np.full_like(t_flat, 5.0)
    ok_const, _, _ = strict_physics_gate(t_flat, dp_const)
    assert not ok_const

    # 4. Chuỗi giải tích hợp lệ vượt cổng & bị chặn nếu SHA256 đã tồn tại (Zero-Leakage)
    t_valid = np.geomspace(0.05, 80.0, 60)
    t_D = np.maximum(t_valid * 500.0, 1e-2)
    dp_valid = 22.0 * generate_analytical_curve("homogeneous", t_D, C_D=150.0, skin=1.5)
    dp_valid = np.maximum(dp_valid, 1e-3)

    ok_clean, reason_clean, cleaned = strict_physics_gate(
        t_valid,
        dp_valid,
        known_hashes=set(),
        test_type="PBU",
        expected_regimes=["WBS", "IARF"],
        min_points=15,
        min_physics_score=0.65,
    )
    assert ok_clean, f"Đường cong giải tích sạch phải qua gate, lý do lỗi: {reason_clean}"
    assert cleaned is not None
    assert cleaned["num_points"] >= 15
    assert cleaned["physics_score"] >= 0.65

    sha = cleaned["sha256"]
    assert sha == compute_canonical_curve_sha256(cleaned["t_clean"], cleaned["dp_clean"])

    ok_dup, reason_dup, _ = strict_physics_gate(
        t_valid,
        dp_valid,
        known_hashes={sha},
        test_type="PBU",
        expected_regimes=["WBS", "IARF"],
    )
    assert not ok_dup
    assert "dup" in reason_dup.lower()


def test_offline_mini_harvest_zero_leakage(tmp_path):
    """Kiểm định pipeline harvest ngoại tuyến hoàn toàn (allow_network=False) vào tmp_path."""
    exp_dir = tmp_path / "raw_expanded_mock"
    summary = run_harvest_pipeline(
        project_root=PROJECT_ROOT,
        out_dir=str(exp_dir),
        target_new=10,
        allow_network=False,
        max_petrobras=4,
        max_workers=2,
        reset=True,
    )

    assert summary["baseline_count"] == 1000
    assert summary["new_count"] == 10
    assert summary["total_count"] == 1010

    manifest_file = exp_dir / "manifest_10000.json"
    catalog_file = exp_dir / "dataset_catalog_10000.csv"
    assert manifest_file.is_file()
    assert catalog_file.is_file()

    with open(manifest_file, "r", encoding="utf-8") as mf:
        manifest_obj = json.load(mf)
    assert manifest_obj["expanded_new_count"] == 10

    df_cat = pd.read_csv(catalog_file)
    assert len(df_cat) == 1010
    base_sub = df_cat[df_cat["is_baseline_original"] == True]
    new_rows = df_cat[df_cat["is_baseline_original"] == False]
    assert len(base_sub) == 1000
    assert len(new_rows) == 10
    assert new_rows["sha256"].nunique() == 10
    assert len(set(base_sub["sha256"]) & set(new_rows["sha256"])) == 0
    for fn in new_rows["filename"]:
        assert (exp_dir / str(fn)).is_file()


def test_expanded_10000_dataset_and_baseline_untouched():
    """Kiểm định 1.000 file gốc + trọng số không bị ghi đè và kho mở rộng đạt đủ 10.000 bộ sạch."""
    baseline_files = collect_all_1000_datasets(PROJECT_ROOT)
    assert len(baseline_files) == 1000

    for weight_name in (
        "best_resnet1d.pth",
        "best_transformer.pth",
        "best_mamba1d.pth",
        "best_wavelet_kan1d.pth",
        "v4_calibration.json",
    ):
        wp = os.path.join(PROJECT_ROOT, "data", weight_name)
        assert os.path.isfile(wp) and os.path.getsize(wp) > 0, f"Thiếu trọng số/cấu hình gốc: {wp}"

    manifest_path = os.path.join(PROJECT_ROOT, "data", "raw_expanded", "manifest_10000.json")
    catalog_path = os.path.join(PROJECT_ROOT, "data", "raw_expanded", "dataset_catalog_10000.csv")
    assert os.path.isfile(manifest_path), "Thiếu manifest_10000.json trong data/raw_expanded/"
    assert os.path.isfile(catalog_path), "Thiếu dataset_catalog_10000.csv trong data/raw_expanded/"

    with open(manifest_path, "r", encoding="utf-8") as jf:
        manifest = json.load(jf)
    assert manifest["baseline_count"] == 1000
    assert manifest["expanded_new_count"] == 9000
    assert manifest["total_count"] == 10000

    df = pd.read_csv(catalog_path)
    assert len(df) == 10000
    df_base = df[df["is_baseline_original"] == True]
    df_new = df[df["is_baseline_original"] == False]
    assert len(df_base) == 1000
    assert len(df_new) == 9000
    assert df_new["sha256"].nunique() == 9000, "Phát hiện trùng lặp SHA256 trong 9.000 bộ dữ liệu mới!"
    assert len(set(df_base["sha256"]) & set(df_new["sha256"])) == 0, "Phát hiện rò rỉ SHA256 giữa tập gốc và 9.000 tập mới!"


def test_gemma4_petroleum_sft_corpus_quality():
    """Kiểm định tập hội thoại Gemma 4 SFT >= 15.000 mẫu, role chuẩn & tuyệt đối không có <thought>."""
    sft_path = os.path.join(PROJECT_ROOT, "data", "llm_finetune", "gemma4_petroleum_sft.jsonl")
    assert os.path.isfile(sft_path), "Thiếu data/llm_finetune/gemma4_petroleum_sft.jsonl"

    total_lines = 0
    invalid_records = 0
    thought_leaks = 0
    allowed_roles = {"system", "user", "assistant"}

    with open(sft_path, "r", encoding="utf-8") as sf:
        for raw_line in sf:
            s = raw_line.strip()
            if not s:
                continue
            total_lines += 1
            if "<thought>" in s.lower() or "</thought>" in s.lower():
                thought_leaks += 1
            rec = json.loads(s)
            if not validate_sft_record(rec):
                invalid_records += 1
            roles = {m.get("role") for m in rec.get("messages", [])}
            assert roles.issubset(allowed_roles), f"Role không hợp lệ: {roles}"

    assert total_lines >= 15000, f"Số mẫu SFT chỉ đạt {total_lines}, yêu cầu tối thiểu 15.000"
    assert invalid_records == 0, f"Có {invalid_records} bản ghi SFT không hợp lệ"
    assert thought_leaks == 0, f"Phát hiện {thought_leaks} dòng rò rỉ thẻ <thought>"


@pytest.mark.parametrize(
    "nb_filename,required_markers",
    [
        (
            "Colab_01_PTA_MultiAgent_Continual_Training.ipynb",
            [
                "BlindValidationEngine",
                "PetroleumPINNLoss",
                "ElasticWeightConsolidation",
                "BalancedExperienceReplayPool",
                "v4_calibration.json",
                "DeepSEResNet1D",
                "DeepCrossAttentionTransformer1D",
                "MambaSSM1D",
                "WaveletKAN1D",
                "detected_regimes=",
                "permeability_thickness_md_ft",
            ],
        ),
        (
            "Colab_02_Finetune_Gemma4_26B_A4B_Q4K_XL_Petroleum.ipynb",
            [
                "gemma-4-26B-A4B-it-GGUF",
                "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
                "gguf_packed=True",
                "gate_up_proj",
                "down_proj",
                "finetune_vision_layers=False",
                "SFTTrainer",
                "q4_k_m",
                "gemma-4-26b-a4b-petroleum",
            ],
        ),
    ],
)
def test_colab_notebooks_nbformat_and_syntax(nb_filename, required_markers):
    """Kiểm định nbformat v4 + ast.parse từng cell code và thành phần bắt buộc trong 2 Colab notebooks."""
    nb_path = os.path.join(PROJECT_ROOT, "notebooks", nb_filename)
    assert os.path.isfile(nb_path), f"Không tìm thấy notebook: {nb_path}"

    with open(nb_path, "r", encoding="utf-8") as nf:
        nb = nbformat.read(nf, as_version=4)

    nbformat.validate(nb)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 5, f"{nb_filename} phải có ít nhất 5 cell code"

    all_code_text = []
    for idx, cell in enumerate(code_cells):
        cleaned_src = _strip_notebook_magics(cell.source)
        assert cleaned_src.strip(), f"Cell code #{idx} trong {nb_filename} bị rỗng"
        ast.parse(cleaned_src, filename=f"{nb_filename}:code_{idx}")
        all_code_text.append(cell.source)

    joined_code = "\n".join(all_code_text)
    for marker in required_markers:
        assert marker in joined_code, f"{nb_filename} thiếu thành phần bắt buộc: {marker}"
