"""
Sinh 2 tệp Google Colab Notebook hoàn chỉnh (chuẩn nbformat v4) cho hệ thống PTA v4.1+:
1. notebooks/Colab_01_PTA_MultiAgent_Continual_Training.ipynb
2. notebooks/Colab_02_Finetune_Gemma4_26B_A4B_Q4K_XL_Petroleum.ipynb

Mọi cell code đều được viết bằng Python thuần hợp lệ (có thể kiểm chứng trực tiếp bằng ast.parse)
và kiểm định cấu trúc bằng nbformat.validate().
"""

import ast
import os
import sys
from typing import List

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NOTEBOOKS_DIR = os.path.join(PROJECT_ROOT, "notebooks")


def _colab_metadata(accelerator: str = "GPU", gpu_type: str = "T4") -> dict:
    return {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11.0",
        },
        "accelerator": accelerator,
        "colab": {
            "provenance": [],
            "gpuType": gpu_type,
        },
    }


def _build_notebook_1() -> nbformat.NotebookNode:
    intro_md = new_markdown_cell(
        """# Colab 01 — Huấn luyện Liên tục Đa tác tử PTA (`10.000` Giếng Sạch, Zero-Leakage & EWC)

Notebook này thực hiện huấn luyện tiếp nối (`Continual Training`) trên GPU Google Colab (`T4` / `L4` / `A100`) cho hội đồng **4 mạng học sâu PTA FlowRegime Studio**:
- `SE-ResNet-1D` (`DeepSEResNet1D`)
- `Transformer-1D` (`DeepCrossAttentionTransformer1D`)
- `Bi-Mamba-1D` (`MambaSSM1D`)
- `Wavelet-KAN-1D` (`WaveletKAN1D`)

**Cơ chế Khoa học & Bảo toàn Tri thức:**
1. Giao thức phân tách chuẩn **Zero-Leakage (`7.000` Train / `1.500` Val / `1.500` Blind Test)** từ `data/raw_expanded/dataset_catalog_10000.csv`, khóa nguyên **`150` giếng mù gốc (`seed=42`)** để đối chuẩn công bằng với `v4.0`.
2. Huấn luyện tiếp nối với **`FP16 AMP`**, **`PetroleumPINNLoss`** (ràng buộc độ dốc đạo hàm Bourdet & tính nhân quả vật lý), **`BalancedExperienceReplayPool`** và **`ElasticWeightConsolidation` (`EWC`)** chống quên thảm khốc.
3. Hiệu chuẩn nhiệt độ xác suất (`Temperature Scaling`) + ngưỡng từng lớp trên tập `Validation` (`v4_calibration.json`) và đóng gói trọng số về Google Drive."""
    )

    cell1_md = new_markdown_cell(
        """## Cell 1 — Kiểm tra GPU, Mount Google Drive, Đồng bộ Mã nguồn & Cài đặt Thư viện Tối thiểu"""
    )
    cell1_code = new_code_cell(
        r'''# -*- coding: utf-8 -*-
import os
import shutil
import subprocess
import sys
import zipfile

print("=== [1/4] KIỂM TRA PHẦN CỨNG GPU COLAB ===")
try:
    gpu_out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
    print(gpu_out.stdout if gpu_out.stdout else gpu_out.stderr)
except FileNotFoundError:
    print("[CẢNH BÁO] Không tìm thấy nvidia-smi (đang chạy trên CPU hoặc ngoài Colab).")

print("=== [2/4] MOUNT GOOGLE DRIVE & THIẾT LẬP THƯ MỤC ===")
try:
    from google.colab import drive
    if not os.path.exists("/content/drive/MyDrive"):
        drive.mount("/content/drive", force_remount=False)
    ON_COLAB = True
except ImportError:
    ON_COLAB = False
    print("[INFO] Không chạy trong Google Colab -> dùng đường dẫn dự án cục bộ.")

if ON_COLAB:
    PROJECT_DIR = "/content/pta_project"
    DRIVE_CANDIDATES = [
        "/content/drive/MyDrive/projectbro",
        "/content/drive/MyDrive/pta_project",
        "/content/drive/MyDrive/PTA_Project",
    ]
    DRIVE_CKPT_DIR = "/content/drive/MyDrive/PTA_v4_Checkpoints/multiagent_10000"
else:
    PROJECT_DIR = os.path.abspath(".")
    DRIVE_CKPT_DIR = os.path.join(PROJECT_DIR, "outputs", "colab01_checkpoints")

os.makedirs(PROJECT_DIR, exist_ok=True)
os.makedirs(DRIVE_CKPT_DIR, exist_ok=True)

if ON_COLAB:
    # Tìm nguồn mã và dữ liệu trên Google Drive để đồng bộ vào SSD cục bộ /content/pta_project
    import csv
    from concurrent.futures import ThreadPoolExecutor

    src_drive_dir = next((d for d in DRIVE_CANDIDATES if os.path.isdir(d)), None)
    if src_drive_dir is not None:
        print(f"[SYNC] Phát hiện thư mục dự án trên Drive: {src_drive_dir}")
        for sub in ("src", "scripts"):
            src_sub = os.path.join(src_drive_dir, sub)
            dst_sub = os.path.join(PROJECT_DIR, sub)
            if os.path.isdir(src_sub):
                shutil.copytree(src_sub, dst_sub, dirs_exist_ok=True)

        os.makedirs(os.path.join(PROJECT_DIR, "data", "raw"), exist_ok=True)
        os.makedirs(os.path.join(PROJECT_DIR, "data", "raw_expanded"), exist_ok=True)

        # Kiểm tra cấu trúc chuẩn (data/raw + data/raw_expanded) hoặc cấu trúc phẳng (tất cả .csv nằm thẳng trong data/)
        drive_data_dir = os.path.join(src_drive_dir, "data")
        has_structured_subfolders = (
            os.path.isdir(os.path.join(drive_data_dir, "raw"))
            and os.path.isdir(os.path.join(drive_data_dir, "raw_expanded"))
        )

        if has_structured_subfolders:
            for data_sub in ("raw", "raw_expanded"):
                src_data = os.path.join(drive_data_dir, data_sub)
                dst_data = os.path.join(PROJECT_DIR, "data", data_sub)
                shutil.copytree(src_data, dst_data, dirs_exist_ok=True)
        elif os.path.isdir(drive_data_dir):
            print("[AUTO-ROUTE] Phát hiện tệp .csv nằm phẳng trong data/ -> tự động phân loại lại về data/raw/ và data/raw_expanded/...")
            catalog_candidates = [
                os.path.join(drive_data_dir, "dataset_catalog_10000.csv"),
                os.path.join(drive_data_dir, "raw_expanded", "dataset_catalog_10000.csv"),
                os.path.join(src_drive_dir, "dataset_catalog_10000.csv"),
                "/content/drive/MyDrive/dataset_catalog_10000.csv",
                "/content/dataset_catalog_10000.csv",
            ]
            found_cat = next((p for p in catalog_candidates if os.path.isfile(p)), None)
            rel_map = {}
            if found_cat is not None:
                dst_cat = os.path.join(PROJECT_DIR, "data", "raw_expanded", "dataset_catalog_10000.csv")
                shutil.copy2(found_cat, dst_cat)
                with open(found_cat, "r", encoding="utf-8-sig", newline="") as cf:
                    for row in csv.DictReader(cf):
                        fn = str(row.get("filename", "")).strip()
                        rp = str(row.get("relative_path", "")).strip().replace("\\", "/")
                        if fn and rp:
                            rel_map[fn] = rp
                print(f"  -> Đã nạp bảng ánh xạ {len(rel_map):,} tệp từ {found_cat}")
            else:
                print("  [CẢNH BÁO] Chưa thấy dataset_catalog_10000.csv trong projectbro/data/; sẽ phân loại theo tiền tố tên tệp.")

            copy_jobs = []
            for root_d, _, files_d in os.walk(drive_data_dir):
                for fn in files_d:
                    src_f = os.path.join(root_d, fn)
                    fn_l = fn.lower()
                    if fn in (
                        "best_resnet1d.pth",
                        "best_transformer.pth",
                        "best_mamba1d.pth",
                        "best_wavelet_kan1d.pth",
                        "v4_calibration.json",
                    ):
                        dst_f = os.path.join(PROJECT_DIR, "data", fn)
                    elif fn == "manifest_10000.json":
                        dst_f = os.path.join(PROJECT_DIR, "data", "raw_expanded", fn)
                    elif fn == "dataset_catalog_10000.csv":
                        continue
                    elif fn in rel_map:
                        dst_f = os.path.join(PROJECT_DIR, rel_map[fn])
                    elif fn_l.endswith(".csv"):
                        if fn_l.startswith(("phy_calib_", "petrobras_ext_", "volve_open_", "open_")):
                            dst_f = os.path.join(PROJECT_DIR, "data", "raw_expanded", fn)
                        else:
                            dst_f = os.path.join(PROJECT_DIR, "data", "raw", fn)
                    else:
                        continue
                    copy_jobs.append((src_f, dst_f))

            def _do_copy(pair):
                s_f, d_f = pair
                if not os.path.exists(d_f):
                    os.makedirs(os.path.dirname(d_f), exist_ok=True)
                    shutil.copy2(s_f, d_f)
                return 1

            with ThreadPoolExecutor(max_workers=8) as pool:
                copied_n = sum(pool.map(_do_copy, copy_jobs))
            print(f"  -> Đã tự động phân tuyến xong {copied_n:,} tệp vào đúng thư mục data/raw/ và data/raw_expanded/.")

        for wf in (
            "best_resnet1d.pth",
            "best_transformer.pth",
            "best_mamba1d.pth",
            "best_wavelet_kan1d.pth",
            "v4_calibration.json",
        ):
            for cand_w in (os.path.join(drive_data_dir, wf), os.path.join(src_drive_dir, wf)):
                dst_w = os.path.join(PROJECT_DIR, "data", wf)
                if os.path.isfile(cand_w) and not os.path.exists(dst_w):
                    shutil.copy2(cand_w, dst_w)

    # Hỗ trợ giải nén colab_code_only*.zip nếu người dùng tải tệp nén lên Drive hoặc /content
    if not os.path.isdir(os.path.join(PROJECT_DIR, "src")):
        zip_candidates = [
            "/content/drive/MyDrive/projectbro/colab_code_only.zip",
            "/content/drive/MyDrive/colab_code_only.zip",
            "/content/colab_code_only.zip",
        ]
        for z_dir in ("/content", "/content/drive/MyDrive", "/content/drive/MyDrive/projectbro"):
            if os.path.isdir(z_dir):
                for fn in sorted(os.listdir(z_dir)):
                    if fn.endswith(".zip") and ("pta" in fn.lower() or fn.startswith("colab_code_only")):
                        zip_candidates.append(os.path.join(z_dir, fn))
        for zp in zip_candidates:
            if os.path.isfile(zp):
                with zipfile.ZipFile(zp, "r") as zf:
                    zf.extractall(PROJECT_DIR)
                print(f"[OK] Đã giải nén mã nguồn từ {zp} -> {PROJECT_DIR}")
                break

os.chdir(PROJECT_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

print("=== [3/4] KIỂM TRA & CÀI ĐẶT THƯ VIỆN TỐI THIỂU ===")
REQUIRED_PKGS = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "openpyxl": "openpyxl",
    "tqdm": "tqdm",
    "onnx": "onnx",
    "onnxruntime": "onnxruntime",
}
missing_pkgs = []
for mod_name, pip_name in REQUIRED_PKGS.items():
    try:
        __import__(mod_name)
    except ImportError:
        missing_pkgs.append(pip_name)

if missing_pkgs:
    print(f"[PIP] Đang cài đặt các gói còn thiếu: {missing_pkgs}")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", *missing_pkgs],
        check=True,
    )
else:
    print("[OK] Toàn bộ thư viện tối thiểu đã sẵn sàng.")

import torch
print(
    f"[READY] Thư mục làm việc: {os.getcwd()} | PyTorch {torch.__version__} | "
    f"CUDA={torch.cuda.is_available()} | Thiết bị: "
    f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}"
)
'''
    )

    cell2_md = new_markdown_cell(
        """## Cell 2 — Phân tách Dữ liệu Chuẩn Zero-Leakage (`7.000` Train / `1.500` Val / `1.500` Blind Test)

- Giữ nguyên tuyệt đối **`150` giếng kiểm định mù gốc (`seed=42`)** của phiên bản `v4.0` nằm trọn trong tập `1.500` Blind Test để đối chuẩn công bằng giữa `v4.0` và bản nâng cấp `10.000` giếng.
- Chia phân tầng phần dữ liệu mới còn lại (`9.000` giếng) theo `dominant_regime` thành đúng `7.000` Train / `1.500` Val / `1.500` Blind Test, đồng thời kiểm định **0 giao nhau mã băm `SHA256`**.
- Tiền xử lý đa luồng chuẩn Bourdet + tái lấy mẫu 128 điểm miền Log (`minmax_scale_log_features`) và lưu cache lên Google Drive."""
    )
    cell2_code = new_code_cell(
        r'''# -*- coding: utf-8 -*-
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from src.agents.engineer_matching import get_engineer_ground_truth
from src.data.generator import FLOW_REGIMES, NUM_REGIMES
from src.data.preprocessor import (
    extract_clean_welltest_curves,
    log_resample_curve,
    minmax_scale_log_features,
)
from src.utils.scientific_extension import BlindValidationEngine

CATALOG_PATH = os.path.join(PROJECT_DIR, "data", "raw_expanded", "dataset_catalog_10000.csv")
CACHE_DIR = os.path.join(DRIVE_CKPT_DIR, "preprocessed_cache_v4_1")
os.makedirs(CACHE_DIR, exist_ok=True)

TRAIN_X_NPY = os.path.join(CACHE_DIR, "X_train_7000.npy")
TRAIN_Y_NPY = os.path.join(CACHE_DIR, "Y_train_7000.npy")
VAL_X_NPY = os.path.join(CACHE_DIR, "X_val_1500.npy")
VAL_Y_NPY = os.path.join(CACHE_DIR, "Y_val_1500.npy")
BLIND_X_NPY = os.path.join(CACHE_DIR, "X_blind_1500.npy")
BLIND_Y_NPY = os.path.join(CACHE_DIR, "Y_blind_1500.npy")
SPLIT_MANIFEST_JSON = os.path.join(CACHE_DIR, "split_10000_manifest.json")

if not os.path.isfile(CATALOG_PATH):
    raise FileNotFoundError(
        f"Không tìm thấy {CATALOG_PATH}. Hãy chạy scripts/harvest_9000_clean_pta.py và đồng bộ data/raw_expanded/."
    )

catalog_df = pd.read_csv(CATALOG_PATH)
print(f"[CATALOG] Tổng số bản ghi trong catalog: {len(catalog_df)}")

# 1. Phân tách Zero-Leakage bảo toàn đúng 150 giếng mù gốc từ v4.0 (seed=42)
base_df = catalog_df[catalog_df["is_baseline_original"] == True].reset_index(drop=False)
new_df = catalog_df[catalog_df["is_baseline_original"] == False].reset_index(drop=False)

engine_orig = BlindValidationEngine(total_wells=len(base_df), seed=42)
base_blind_idx = [int(base_df.loc[i, "index"]) for i in engine_orig.blind_indices]
base_blind_hashes = set(catalog_df.loc[base_blind_idx, "sha256"].astype(str))

# Loại bỏ khỏi Train/Val gốc mọi bản sao legacy trùng SHA256 với 150 giếng mù gốc (Zero-Leakage tuyệt đối)
base_train_idx = [
    int(base_df.loc[i, "index"])
    for i in engine_orig.train_indices
    if str(catalog_df.loc[int(base_df.loc[i, "index"]), "sha256"]) not in base_blind_hashes
]
base_val_idx = [
    int(base_df.loc[i, "index"])
    for i in engine_orig.val_indices
    if str(catalog_df.loc[int(base_df.loc[i, "index"]), "sha256"]) not in base_blind_hashes
]

# Giữ đúng 1.500 Val / 1.500 Blind Test và dồn toàn bộ phần sạch còn lại (~7.000 giếng) vào Train
need_new_val = 1500 - len(base_val_idx)
need_new_blind = 1500 - len(base_blind_idx)
need_new_train = len(new_df) - need_new_val - need_new_blind

rng_split = np.random.default_rng(42)
grouped = {}
for row_i, dom in zip(new_df["index"].tolist(), new_df["dominant_regime"].astype(str).tolist()):
    grouped.setdefault(dom, []).append(int(row_i))

new_train_idx, new_val_idx, new_blind_idx = [], [], []
leftover_pool = []
total_new = len(new_df)
for dom, idx_list in sorted(grouped.items()):
    arr = np.array(idx_list, dtype=int)
    rng_split.shuffle(arr)
    n_k = len(arr)
    n_tr = int(round(n_k * need_new_train / max(1, total_new)))
    n_va = int(round(n_k * need_new_val / max(1, total_new)))
    n_bl = int(round(n_k * need_new_blind / max(1, total_new)))
    while n_tr + n_va + n_bl > n_k:
        n_tr = max(0, n_tr - 1)
    new_train_idx.extend(arr[:n_tr].tolist())
    new_val_idx.extend(arr[n_tr:n_tr + n_va].tolist())
    new_blind_idx.extend(arr[n_tr + n_va:n_tr + n_va + n_bl].tolist())
    leftover_pool.extend(arr[n_tr + n_va + n_bl:].tolist())

rng_split.shuffle(leftover_pool)
for idx_extra in leftover_pool:
    if len(new_train_idx) < need_new_train:
        new_train_idx.append(idx_extra)
    elif len(new_val_idx) < need_new_val:
        new_val_idx.append(idx_extra)
    else:
        new_blind_idx.append(idx_extra)

# Cân bằng chính xác kích thước 7.000 / 1.500 / 1.500 nếu làm tròn phân tầng chênh 1-2 mẫu
while len(new_train_idx) > need_new_train and len(new_val_idx) < need_new_val:
    new_val_idx.append(new_train_idx.pop())
while len(new_train_idx) > need_new_train and len(new_blind_idx) < need_new_blind:
    new_blind_idx.append(new_train_idx.pop())
while len(new_val_idx) > need_new_val and len(new_train_idx) < need_new_train:
    new_train_idx.append(new_val_idx.pop())
while len(new_blind_idx) > need_new_blind and len(new_train_idx) < need_new_train:
    new_train_idx.append(new_blind_idx.pop())

train_indices = base_train_idx + new_train_idx
val_indices = base_val_idx + new_val_idx
blind_indices = base_blind_idx + new_blind_idx

assert len(set(train_indices) & set(val_indices)) == 0
assert len(set(train_indices) & set(blind_indices)) == 0
assert len(set(val_indices) & set(blind_indices)) == 0

# Kiểm định Zero-Leakage theo mã băm SHA256
sha_tr = set(catalog_df.loc[train_indices, "sha256"].astype(str))
sha_va = set(catalog_df.loc[val_indices, "sha256"].astype(str))
sha_bl = set(catalog_df.loc[blind_indices, "sha256"].astype(str))
if len(sha_tr & sha_bl) > 0 or len(sha_va & sha_bl) > 0:
    raise RuntimeError("Phát hiện rò rỉ SHA256 vào tập Blind Test!")

print(
    f"[SPLIT OK] Train={len(train_indices)} | Val={len(val_indices)} | "
    f"Blind Test={len(blind_indices)} (trong đó {len(base_blind_idx)} giếng mù gốc v4.0) | SHA256 Overlap=0"
)


def _resolve_multihot_label(row_dict, dt_clean, dp_clean, bourdet_dp):
    if bool(row_dict.get("is_baseline_original", False)):
        csv_abs = os.path.join(PROJECT_DIR, str(row_dict["relative_path"]))
        _, _, _, labels = get_engineer_ground_truth(csv_abs, dt_clean, dp_clean, bourdet_dp)
        return labels.astype(np.float32)
    reg_str = str(row_dict.get("flow_regimes", "")).strip()
    vec = np.zeros(NUM_REGIMES, dtype=np.float32)
    for tok in reg_str.split("|"):
        tok_c = tok.strip()
        if tok_c in FLOW_REGIMES:
            vec[FLOW_REGIMES.index(tok_c)] = 1.0
    if float(np.sum(vec)) == 0.0:
        vec[FLOW_REGIMES.index("IARF")] = 1.0
    return vec


def _preprocess_row(row_idx: int):
    row_dict = catalog_df.loc[row_idx].to_dict()
    csv_abs = os.path.join(PROJECT_DIR, str(row_dict["relative_path"]))
    dt_clean, dp_clean, bourdet_dp = extract_clean_welltest_curves(csv_abs, L_factor=0.25)
    if dt_clean is None or len(dt_clean) < 15:
        return None
    _, dp_res, derv_res = log_resample_curve(dt_clean, dp_clean, bourdet_dp, target_points=128)
    sample = np.zeros((1, 2, 128), dtype=np.float32)
    sample[0, 0, :] = dp_res
    sample[0, 1, :] = derv_res
    scaled = minmax_scale_log_features(sample)[0]
    y_vec = _resolve_multihot_label(row_dict, dt_clean, dp_clean, bourdet_dp)
    return {
        "row_idx": int(row_idx),
        "dataset_id": str(row_dict["dataset_id"]),
        "is_orig": bool(row_dict["is_baseline_original"]),
        "kh_gt": float(row_dict.get("kh_md_ft", 1000.0)),
        "x": scaled,
        "y": y_vec,
        "csv_abs": csv_abs,
    }


def _build_split_arrays(indices_list: list, split_name: str):
    xs, ys, metas = [], [], []
    max_w = min(16, (os.cpu_count() or 4) * 2)
    with ThreadPoolExecutor(max_workers=max_w) as pool:
        for res in pool.map(_preprocess_row, indices_list):
            if res is None:
                continue
            xs.append(res["x"])
            ys.append(res["y"])
            metas.append({
                "row_idx": res["row_idx"],
                "dataset_id": res["dataset_id"],
                "is_orig": res["is_orig"],
                "kh_gt": res["kh_gt"],
                "csv_abs": res["csv_abs"],
            })
    print(f"  -> Đã tiền xử lý tập {split_name}: {len(xs)}/{len(indices_list)} giếng hợp lệ")
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32), metas


if all(
    os.path.isfile(p)
    for p in (TRAIN_X_NPY, TRAIN_Y_NPY, VAL_X_NPY, VAL_Y_NPY, BLIND_X_NPY, BLIND_Y_NPY, SPLIT_MANIFEST_JSON)
):
    print("[CACHE HIT] Đang nạp tensor đã tiền xử lý từ Google Drive...")
    X_train = np.load(TRAIN_X_NPY)
    Y_train = np.load(TRAIN_Y_NPY)
    X_val = np.load(VAL_X_NPY)
    Y_val = np.load(VAL_Y_NPY)
    X_blind = np.load(BLIND_X_NPY)
    Y_blind = np.load(BLIND_Y_NPY)
    with open(SPLIT_MANIFEST_JSON, "r", encoding="utf-8") as mf:
        split_manifest = json.load(mf)
else:
    X_train, Y_train, train_meta = _build_split_arrays(train_indices, "Train")
    X_val, Y_val, val_meta = _build_split_arrays(val_indices, "Validation")
    X_blind, Y_blind, blind_meta = _build_split_arrays(blind_indices, "Blind_Test")
    np.save(TRAIN_X_NPY, X_train)
    np.save(TRAIN_Y_NPY, Y_train)
    np.save(VAL_X_NPY, X_val)
    np.save(VAL_Y_NPY, Y_val)
    np.save(BLIND_X_NPY, X_blind)
    np.save(BLIND_Y_NPY, Y_blind)
    split_manifest = {
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_blind": int(len(X_blind)),
        "orig_blind_pos": [i for i, m in enumerate(blind_meta) if m["is_orig"]],
        "blind_meta": blind_meta,
    }
    with open(SPLIT_MANIFEST_JSON, "w", encoding="utf-8") as mf:
        json.dump(split_manifest, mf, indent=2, ensure_ascii=False)

print(
    f"[TENSORS READY] X_train={X_train.shape} | X_val={X_val.shape} | X_blind={X_blind.shape} | "
    f"OrigBlind={len(split_manifest['orig_blind_pos'])} giếng"
)
'''
    )

    cell3_md = new_markdown_cell(
        """## Cell 3 — Huấn luyện Tiếp nối (`Continual Training`) với `FP16 AMP`, `PetroleumPINNLoss` & Điều chuẩn Chống quên `EWC`

Áp dụng hàm mất mát tổng hợp bảo toàn tri thức `v4.0`:
$$\\mathcal{L}_{\\text{continual}} = \\mathcal{L}_{\\text{PINN}}(\\text{batch}_{\\text{new}}) + 0.35\\,\\mathcal{L}_{\\text{PINN}}(\\text{ReplayPool}) + 0.05 \\sum_j F_j (\\theta_j - \\theta_{j,\\text{v4.0}})^2$$
Checkpoint tốt nhất của từng mô hình (`SE-ResNet-1D`, `Transformer-1D`, `Bi-Mamba-1D`, `Wavelet-KAN-1D`) được lưu trực tiếp lên Google Drive sau mỗi epoch để phục hồi an toàn nếu Colab ngắt phiên."""
    )
    cell3_code = new_code_cell(
        r'''# -*- coding: utf-8 -*-
import json
import os
import shutil
import time

import numpy as np
import pandas as pd
import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, TensorDataset

from src.models.cnn1d import DeepSEResNet1D
from src.models.mamba1d import MambaSSM1D
from src.models.pinn_loss import PetroleumPINNLoss
from src.models.transformer import DeepCrossAttentionTransformer1D
from src.models.wavelet_kan import WaveletKAN1D
from src.utils.continual_field_learning import (
    BalancedExperienceReplayPool,
    ElasticWeightConsolidation,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = (device.type == "cuda")
print(f"[TRAIN] Thiết bị: {device} | FP16 AMP: {use_amp}")

EPOCHS_PER_MODEL = 20
BATCH_SIZE = 128 if device.type == "cuda" else 64
EWC_LAMBDA = 0.05
REPLAY_WEIGHT = 0.35

replay_pool = BalancedExperienceReplayPool(seq_len=128)
rx_np, ry_np = replay_pool.sample_batch()
X_replay = torch.tensor(rx_np, dtype=torch.float32, device=device)
Y_replay = torch.tensor(ry_np, dtype=torch.float32, device=device)

X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
Y_val_t = torch.tensor(Y_val, dtype=torch.float32, device=device)

train_ds = TensorDataset(
    torch.tensor(X_train, dtype=torch.float32),
    torch.tensor(Y_train, dtype=torch.float32),
)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

pinn_criterion = PetroleumPINNLoss(bce_weight=1.0, slope_weight=0.15, causality_weight=0.05)

MODEL_SPECS = [
    (
        "resnet",
        "best_resnet1d.pth",
        lambda: DeepSEResNet1D(in_channels=2, num_classes=8, base_channels=64, dropout=0.20),
        3e-4,
    ),
    (
        "transformer",
        "best_transformer.pth",
        lambda: DeepCrossAttentionTransformer1D(in_channels=2, seq_len=128, num_classes=8, d_model=128, nhead=8, num_layers=6),
        2.5e-4,
    ),
    (
        "mamba",
        "best_mamba1d.pth",
        lambda: MambaSSM1D(in_channels=2, seq_len=128, num_classes=8, d_model=128, d_state=16, num_layers=4, dropout=0.12),
        3e-4,
    ),
    (
        "kan",
        "best_wavelet_kan1d.pth",
        lambda: WaveletKAN1D(in_channels=2, seq_len=128, num_classes=8, hidden_dim=64, wavelet_type="hybrid"),
        6e-4,
    ),
]

PROGRESS_JSON = os.path.join(DRIVE_CKPT_DIR, "continual_train_progress.json")
if os.path.isfile(PROGRESS_JSON):
    with open(PROGRESS_JSON, "r", encoding="utf-8") as pf:
        progress_state = json.load(pf)
else:
    progress_state = {"completed_models": [], "best_val_losses": {}}

DATA_DIR = os.path.join(PROJECT_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

for model_key, ckpt_name, builder_fn, base_lr in MODEL_SPECS:
    drive_ckpt_path = os.path.join(DRIVE_CKPT_DIR, ckpt_name)
    local_ckpt_path = os.path.join(DATA_DIR, ckpt_name)

    if model_key in progress_state.get("completed_models", []) and os.path.isfile(drive_ckpt_path):
        shutil.copy2(drive_ckpt_path, local_ckpt_path)
        print(f"[SKIP] {model_key} đã hoàn tất từ checkpoint trước: {drive_ckpt_path}")
        continue

    print(f"\n--- Huấn luyện tiếp nối mô hình: {model_key.upper()} ({ckpt_name}) ---")
    model = builder_fn().to(device)
    init_path = drive_ckpt_path if os.path.isfile(drive_ckpt_path) else local_ckpt_path
    if os.path.isfile(init_path):
        try:
            sd = torch.load(init_path, map_location=device, weights_only=True)
            model.load_state_dict(sd, strict=False)
            print(f"  -> Đã nạp trọng số tiền nhiệm v4.0 làm điểm neo EWC: {init_path}")
        except Exception as load_err:
            print(f"  -> Khởi tạo mới do lệch shape trọng số: {load_err}")

    ewc_anchor = ElasticWeightConsolidation(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS_PER_MODEL, eta_min=base_lr * 0.1
    )
    scaler = GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    t0 = time.time()
    for ep in range(1, EPOCHS_PER_MODEL + 1):
        model.train()
        ep_losses = []
        for xb_cpu, yb_cpu in train_loader:
            xb = xb_cpu.to(device, non_blocking=True)
            yb = yb_cpu.to(device, non_blocking=True)
            optimizer.zero_grad()
            with autocast(device_type=device.type, enabled=use_amp):
                logits_new = model(xb)
                if isinstance(logits_new, tuple):
                    logits_new = logits_new[0]
                loss_new, _ = pinn_criterion(logits_new, yb, x_curves=xb)

                logits_rep = model(X_replay)
                if isinstance(logits_rep, tuple):
                    logits_rep = logits_rep[0]
                loss_rep, _ = pinn_criterion(logits_rep, Y_replay, x_curves=X_replay)

                loss_ewc = ewc_anchor.penalty(model)
                total_loss = loss_new + REPLAY_WEIGHT * loss_rep + EWC_LAMBDA * loss_ewc

            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            ep_losses.append(float(total_loss.item()))

        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = []
            for v_i in range(0, len(X_val_t), 256):
                xv = X_val_t[v_i:v_i + 256]
                out_v = model(xv)
                if isinstance(out_v, tuple):
                    out_v = out_v[0]
                val_logits.append(out_v)
            val_logits_cat = torch.cat(val_logits, dim=0)
            val_loss_t, _ = pinn_criterion(val_logits_cat, Y_val_t, x_curves=X_val_t)
            val_loss = float(val_loss_t.item())

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), drive_ckpt_path)
            torch.save(model.state_dict(), local_ckpt_path)

        if ep % 5 == 0 or ep == 1 or ep == EPOCHS_PER_MODEL:
            print(
                f"  Epoch {ep:02d}/{EPOCHS_PER_MODEL} | TrainLoss={np.mean(ep_losses):.4f} | "
                f"ValPINNLoss={val_loss:.4f} (Best={best_val_loss:.4f}) | Elapsed={time.time() - t0:.1f}s"
            )

    progress_state["completed_models"].append(model_key)
    progress_state["best_val_losses"][model_key] = round(best_val_loss, 5)
    with open(PROGRESS_JSON, "w", encoding="utf-8") as pf:
        json.dump(progress_state, pf, indent=2, ensure_ascii=False)

    del model, ewc_anchor, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

print(f"\n[DONE] Hoàn tất Continual Training cả 4 kiến trúc! Tiến độ: {progress_state}")
'''
    )

    cell4_md = new_markdown_cell(
        """## Cell 4 — Hiệu chuẩn Nhiệt độ Xác suất (`Temperature Scaling`) trên `1.500` Giếng Validation & Cập nhật `v4_calibration.json`"""
    )
    cell4_code = new_code_cell(
        r'''# -*- coding: utf-8 -*-
import json
import os
import shutil

import numpy as np
import pandas as pd
import torch

from src.data.generator import FLOW_REGIMES

weights_ens = {"resnet": 0.30, "transformer": 0.35, "mamba": 0.20, "kan": 0.15}
val_logits_dict = {}

for model_key, ckpt_name, builder_fn, _ in MODEL_SPECS:
    m = builder_fn().to(device)
    ckpt_p = os.path.join(DATA_DIR, ckpt_name)
    m.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True), strict=False)
    m.eval()
    chunks = []
    with torch.no_grad():
        for i in range(0, len(X_val_t), 256):
            out = m(X_val_t[i:i + 256])
            if isinstance(out, tuple):
                out = out[0]
            chunks.append(out.float().cpu().numpy())
    val_logits_dict[model_key] = np.concatenate(chunks, axis=0)
    del m

# Tìm Temperature tối ưu cực tiểu hóa NLL trên 1.500 giếng Validation
temperatures = {}
probs_cal_val = {}
temp_grid = np.linspace(0.80, 1.30, 26)
for k, raw_lg in val_logits_dict.items():
    best_t, best_nll = 1.0, float("inf")
    for t_c in temp_grid:
        p_c = 1.0 / (1.0 + np.exp(-np.clip(raw_lg / t_c, -30.0, 30.0)))
        nll = float(-np.mean(Y_val * np.log(np.clip(p_c, 1e-6, 1.0)) + (1.0 - Y_val) * np.log(np.clip(1.0 - p_c, 1e-6, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_t = float(round(float(t_c), 4))
    temperatures[k] = best_t
    probs_cal_val[k] = 1.0 / (1.0 + np.exp(-np.clip(raw_lg / best_t, -30.0, 30.0)))

# Tổng hợp xác suất hội đồng hiệu chuẩn trên Validation để tối ưu ngưỡng từng lớp
ens_val_probs = np.zeros_like(Y_val, dtype=np.float32)
for k, w in weights_ens.items():
    ens_val_probs += w * probs_cal_val[k]

class_thresholds = {}
th_grid = np.linspace(0.42, 0.58, 17)
for c_idx, reg_name in enumerate(FLOW_REGIMES):
    y_true_c = Y_val[:, c_idx] >= 0.5
    best_th, best_f1 = 0.50, -1.0
    for th in th_grid:
        y_pred_c = ens_val_probs[:, c_idx] >= th
        tp = int(np.sum(y_true_c & y_pred_c))
        fp = int(np.sum((~y_true_c) & y_pred_c))
        fn = int(np.sum(y_true_c & (~y_pred_c)))
        f1 = (2.0 * tp) / max(1, (2 * tp + fp + fn))
        if f1 > best_f1 + 1e-6:
            best_f1 = f1
            best_th = float(round(float(th), 4))
    class_thresholds[reg_name] = best_th

calib_payload = {
    "version": "v4.1_Continual_10000_SOTA",
    "fitted_on": f"{len(X_val)}_validation_wells_seed42_zero_blind_leakage",
    "temperatures": temperatures,
    "class_thresholds": class_thresholds,
}
local_calib_path = os.path.join(DATA_DIR, "v4_calibration.json")
drive_calib_path = os.path.join(DRIVE_CKPT_DIR, "v4_calibration.json")
with open(local_calib_path, "w", encoding="utf-8") as cf:
    json.dump(calib_payload, cf, indent=2, ensure_ascii=False)
shutil.copy2(local_calib_path, drive_calib_path)

print("[CALIBRATION SAVED]")
print("  Temperatures:", temperatures)
print("  Class Thresholds:", class_thresholds)
'''
    )

    cell5_md = new_markdown_cell(
        """## Cell 5 — Đánh giá Mù Độc lập `1.500` Giếng, Đối chuẩn `150` Giếng Gốc `v4.0` & Đóng gói Trọng số về Google Drive"""
    )
    cell5_code = new_code_cell(
        r'''# -*- coding: utf-8 -*-
import json
import os
import zipfile

import numpy as np
import pandas as pd
import torch

from src.agents.coordinator_agent import PTACoordinatorAgent
from src.data.generator import FLOW_REGIMES
from src.data.preprocessor import extract_clean_welltest_curves, log_resample_curve
from src.models.onnx_exporter import export_all_trained_models
from src.utils.physics_parameters import estimate_reservoir_parameters


def _compute_metrics(y_pred_bin: np.ndarray, y_true_bin: np.ndarray, probs: np.ndarray):
    jaccards, full_matches = [], []
    tp = fp = fn = 0
    for i in range(len(y_true_bin)):
        p_set = set(np.where(y_pred_bin[i] == 1)[0].tolist())
        g_set = set(np.where(y_true_bin[i] == 1)[0].tolist())
        inter = len(p_set & g_set)
        union = max(1, len(p_set | g_set))
        jaccards.append(inter / union)
        full_matches.append(1.0 if p_set == g_set else 0.0)
        tp += inter
        fp += len(p_set - g_set)
        fn += len(g_set - p_set)

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2.0 * precision * recall) / max(1e-9, precision + recall)
    brier = float(np.mean((np.clip(probs.ravel(), 1e-6, 1.0 - 1e-6) - y_true_bin.ravel()) ** 2))

    # ECE 10 bins
    p_flat = np.clip(probs.ravel(), 1e-6, 1.0 - 1e-6)
    y_flat = y_true_bin.ravel()
    edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for bi in range(10):
        mask = (p_flat >= edges[bi]) & (p_flat <= edges[bi + 1] if bi == 9 else p_flat < edges[bi + 1])
        if np.any(mask):
            ece += (np.sum(mask) / float(len(p_flat))) * abs(float(np.mean(y_flat[mask])) - float(np.mean(p_flat[mask])))

    return {
        "jaccard_pct": round(float(np.mean(jaccards)) * 100.0, 2),
        "f1_pct": round(float(f1) * 100.0, 2),
        "precision_pct": round(float(precision) * 100.0, 2),
        "recall_pct": round(float(recall) * 100.0, 2),
        "full_match_pct": round(float(np.mean(full_matches)) * 100.0, 2),
        "brier_score": round(brier, 5),
        "ece_score": round(float(ece), 5),
    }


X_blind_t = torch.tensor(X_blind, dtype=torch.float32, device=device)
blind_probs_cal = np.zeros_like(Y_blind, dtype=np.float32)

for model_key, ckpt_name, builder_fn, _ in MODEL_SPECS:
    m = builder_fn().to(device)
    m.load_state_dict(torch.load(os.path.join(DATA_DIR, ckpt_name), map_location=device, weights_only=True), strict=False)
    m.eval()
    chunks = []
    with torch.no_grad():
        for i in range(0, len(X_blind_t), 256):
            out = m(X_blind_t[i:i + 256])
            if isinstance(out, tuple):
                out = out[0]
            chunks.append(out.float().cpu().numpy())
    lg = np.concatenate(chunks, axis=0)
    t_val = temperatures[model_key]
    p_m = 1.0 / (1.0 + np.exp(-np.clip(lg / t_val, -30.0, 30.0)))
    blind_probs_cal += weights_ens[model_key] * p_m
    del m

# Áp dụng ngưỡng từng lớp + Cổng kiểm chuẩn vật lý v4.0
blind_preds_bin = np.zeros_like(Y_blind, dtype=np.int32)
kh_rel_errors = []
for i, meta in enumerate(split_manifest["blind_meta"]):
    p_dict = {FLOW_REGIMES[c]: float(blind_probs_cal[i, c]) for c in range(len(FLOW_REGIMES))}
    dt_c, dp_c, bd_c = extract_clean_welltest_curves(meta["csv_abs"], L_factor=0.25)
    if dt_c is not None and len(dt_c) >= 5:
        tg, _, derv_r = log_resample_curve(dt_c, dp_c, bd_c, target_points=128)
        cons_dict, eff_th = PTACoordinatorAgent.apply_v4_physics_regime_gate(
            p_dict, tg, derv_r, base_threshold=0.50, class_thresholds=class_thresholds
        )
        gated_regs = [r for r in FLOW_REGIMES if cons_dict.get(r, 0.0) >= eff_th.get(r, 0.50)]
        if not gated_regs:
            gated_regs = [FLOW_REGIMES[int(np.argmax([cons_dict.get(r, 0.0) for r in FLOW_REGIMES]))]]

        # Đọc thông số giếng từ CSV (nếu có) để ước lượng k*h chính xác theo chuẩn thực địa
        deck_kwargs = {}
        try:
            df_meta_csv = pd.read_csv(meta["csv_abs"], nrows=1)
            col_map = {
                "rate_q_bpd": "q_bpd",
                "Bo_rb_stb": "B_rb_stb",
                "viscosity_cp": "mu_cp",
                "thickness_ft": "h_ft",
                "porosity": "phi",
                "ct_psi_inv": "ct_psi_inv",
                "rw_ft": "rw_ft",
            }
            for csv_c, kw_c in col_map.items():
                if csv_c in df_meta_csv.columns:
                    val_c = float(df_meta_csv[csv_c].iloc[0])
                    if np.isfinite(val_c) and val_c > 0:
                        deck_kwargs[kw_c] = val_c
        except Exception:
            pass

        phys = estimate_reservoir_parameters(dt_c, dp_c, bd_c, detected_regimes=gated_regs, **deck_kwargs)
        kh_est = float(phys.get("permeability_thickness_md_ft", meta["kh_gt"]))
        kh_gt = max(float(meta.get("kh_gt", kh_est)), 1e-3)
        kh_rel_errors.append(min(100.0, abs(kh_est - kh_gt) / kh_gt * 100.0))
    else:
        gated_regs = [FLOW_REGIMES[c] for c in range(len(FLOW_REGIMES)) if p_dict[FLOW_REGIMES[c]] >= class_thresholds[FLOW_REGIMES[c]]]
        if not gated_regs:
            gated_regs = [FLOW_REGIMES[int(np.argmax([p_dict[r] for r in FLOW_REGIMES]))]]
    for r in gated_regs:
        if r in FLOW_REGIMES:
            blind_preds_bin[i, FLOW_REGIMES.index(r)] = 1

metrics_1500 = _compute_metrics(blind_preds_bin, (Y_blind >= 0.5).astype(np.int32), blind_probs_cal)
metrics_1500["avg_kh_rel_error_pct"] = round(float(np.mean(kh_rel_errors)) if kh_rel_errors else 0.0, 3)

orig_pos = split_manifest.get("orig_blind_pos", [])
metrics_orig_150 = {}
if orig_pos:
    metrics_orig_150 = _compute_metrics(
        blind_preds_bin[orig_pos],
        (Y_blind[orig_pos] >= 0.5).astype(np.int32),
        blind_probs_cal[orig_pos],
    )

bench_report = {
    "version": "v4.1_Continual_10000_SOTA",
    "blind_1500_metrics": metrics_1500,
    "baseline_150_blind_metrics": metrics_orig_150,
    "calibration": calib_payload,
}
report_path = os.path.join(DRIVE_CKPT_DIR, "blind_benchmark_1500_v4_1.json")
with open(report_path, "w", encoding="utf-8") as rf:
    json.dump(bench_report, rf, indent=2, ensure_ascii=False)

print("=== KẾT QUẢ ĐÁNH GIÁ MÙ ĐỘC LẬP 1.500 GIẾNG ===")
print(json.dumps(bench_report, indent=2, ensure_ascii=False))

# Xuất ONNX (FP32 / INT8) nếu onnxruntime sẵn sàng
onnx_out_dir = os.path.join(DATA_DIR, "onnx")
try:
    exported_onnx = export_all_trained_models(weights_dir=DATA_DIR, output_dir=onnx_out_dir, device="cpu")
    print(f"[ONNX] Đã xuất: {list(exported_onnx.keys())}")
except Exception as onnx_err:
    print(f"[ONNX WARN] Bỏ qua xuất ONNX: {onnx_err}")

# Đóng gói release bundle lên Google Drive để tải về máy cục bộ
release_zip = os.path.join(DRIVE_CKPT_DIR, "pta_v4_continual_weights_release.zip")
pack_files = [
    os.path.join(DATA_DIR, "best_resnet1d.pth"),
    os.path.join(DATA_DIR, "best_transformer.pth"),
    os.path.join(DATA_DIR, "best_mamba1d.pth"),
    os.path.join(DATA_DIR, "best_wavelet_kan1d.pth"),
    os.path.join(DATA_DIR, "v4_calibration.json"),
    report_path,
]
with zipfile.ZipFile(release_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fp in pack_files:
        if os.path.isfile(fp):
            arc = f"data/{os.path.basename(fp)}" if fp.endswith((".pth", ".json")) and "benchmark" not in fp else os.path.basename(fp)
            zf.write(fp, arcname=arc)

print(f"\n[PACKAGE READY] Đã đóng gói trọng số mới tại: {release_zip}")
print("-> Tải tệp zip này về máy cục bộ và giải nén đè vào thư mục gốc dự án e:/project/ để dùng ngay trong PTA FlowRegime Studio!")
'''
    )

    nb = new_notebook(
        cells=[
            intro_md,
            cell1_md,
            cell1_code,
            cell2_md,
            cell2_code,
            cell3_md,
            cell3_code,
            cell4_md,
            cell4_code,
            cell5_md,
            cell5_code,
        ],
        metadata=_colab_metadata(accelerator="GPU", gpu_type="T4"),
    )
    return nb


def _build_notebook_2() -> nbformat.NotebookNode:
    intro_md = new_markdown_cell(
        """# Colab 02 — Tinh chỉnh Chuyên sâu **Gemma 4 26B A4B (`UD-Q4_K_XL`)** cho Kỹ thuật Dầu khí (Unsloth MoE QLoRA)

Notebook này chuyên biệt hóa mô hình **Gemma 4 26B-A4B-it** (kiến trúc *Mixture-of-Experts* `26B` tổng tham số, `4B` tham số kích hoạt mỗi token) bằng dữ liệu `data/llm_finetune/gemma4_petroleum_sft.jsonl` (`16.000` mẫu hội thoại PTA / Khai thác / Mô phỏng Vỉa) trên GPU Google Colab **A100 40GB/80GB** hoặc **L4**:
- Áp dụng QLoRA chuyên biệt cho **Attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`)** và **MoE Experts (`target_parameters=["gate_up_proj", "down_proj"]`)**.
- Khóa **`finetune_vision_layers=False`** để bảo toàn nguyên vẹn khả năng đọc biểu đồ Log-Log gốc của Gemma 4.
- Lưu checkpoint tự động mỗi 100 bước lên Google Drive, kiểm thử đối chứng 5 bài toán phức tạp và xuất thẳng tệp GGUF **`gemma-4-26b-a4b-petroleum-UD-Q4_K_XL.gguf`** về Google Drive."""
    )

    cell1_md = new_markdown_cell(
        """## Cell 1 — Kiểm tra Tài nguyên VRAM/RAM & Cài đặt `unsloth`, `transformers`, `trl`, `peft`, `llama.cpp` Tương thích Gemma 4 MoE"""
    )
    cell1_code = new_code_cell(
        r'''# -*- coding: utf-8 -*-
import os
import subprocess
import sys

print("=== [1/4] KIỂM TRA TÀI NGUYÊN GPU / VRAM / RAM ===")
try:
    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
    print(smi.stdout if smi.stdout else smi.stderr)
except FileNotFoundError:
    print("[CẢNH BÁO] Không tìm thấy GPU NVIDIA. Colab 02 khuyến nghị A100 40GB/80GB hoặc L4 24GB.")

import torch
if torch.cuda.is_available():
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[GPU] {torch.cuda.get_device_name(0)} | VRAM: {vram_gb:.2f} GB | BF16 Supported={torch.cuda.is_bf16_supported()}")
else:
    vram_gb = 0.0

print("=== [2/4] MOUNT GOOGLE DRIVE ===")
try:
    from google.colab import drive
    if not os.path.exists("/content/drive/MyDrive"):
        drive.mount("/content/drive", force_remount=False)
    ON_COLAB = True
except ImportError:
    ON_COLAB = False

if ON_COLAB:
    WORK_DIR = "/content/gemma4_petroleum_ft"
    DRIVE_ROOT = "/content/drive/MyDrive/PTA_v4_Checkpoints/gemma4_26b_a4b_petroleum"
    SFT_CANDIDATES = [
        "/content/drive/MyDrive/projectbro/data/llm_finetune/gemma4_petroleum_sft.jsonl",
        "/content/drive/MyDrive/projectbro/data/gemma4_petroleum_sft.jsonl",
        "/content/drive/MyDrive/projectbro/gemma4_petroleum_sft.jsonl",
        "/content/drive/MyDrive/pta_project/data/llm_finetune/gemma4_petroleum_sft.jsonl",
        "/content/drive/MyDrive/PTA_Project/data/llm_finetune/gemma4_petroleum_sft.jsonl",
        "/content/drive/MyDrive/gemma4_petroleum_sft.jsonl",
        "/content/gemma4_petroleum_sft.jsonl",
    ]
else:
    WORK_DIR = os.path.abspath("./outputs/gemma4_petroleum_ft")
    DRIVE_ROOT = os.path.abspath("./outputs/gemma4_drive_release")
    SFT_CANDIDATES = [os.path.abspath("./data/llm_finetune/gemma4_petroleum_sft.jsonl")]

CKPT_DIR = os.path.join(DRIVE_ROOT, "qlora_checkpoints")
RELEASE_DIR = os.path.join(DRIVE_ROOT, "gguf_release")
os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(RELEASE_DIR, exist_ok=True)
os.chdir(WORK_DIR)

print("=== [3/4] CÀI ĐẶT UNSLOTH, TRL, PEFT, TRANSFORMERS MỚI NHẤT CHO GEMMA 4 MoE ===")
if ON_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "pip"], check=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--no-deps",
            "bitsandbytes",
            "accelerate",
            "xformers==0.0.29.post3",
            "peft",
            "trl",
            "triton",
            "cut_cross_entropy",
            "unsloth_zoo",
        ],
        check=False,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--upgrade",
            "unsloth",
            "unsloth_zoo",
            "transformers>=4.51.0",
            "trl>=0.15.0",
            "peft>=0.14.0",
            "gguf>=0.17.0",
            "datasets",
            "sentencepiece",
            "protobuf",
            "huggingface_hub",
            "hf_transfer",
            "matplotlib",
        ],
        check=True,
    )

print("=== [4/4] CHUẨN BỊ LLAMA.CPP CHO XUẤT GGUF UD-Q4_K_XL ===")
LLAMA_CPP_DIR = os.path.join(WORK_DIR, "llama.cpp")
if ON_COLAB and not os.path.isdir(LLAMA_CPP_DIR):
    subprocess.run(["apt-get", "update", "-qq"], check=False)
    subprocess.run(["apt-get", "install", "-y", "-qq", "cmake", "build-essential", "libcurl4-openssl-dev"], check=False)
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", LLAMA_CPP_DIR], check=False)

print(f"[READY] WORK_DIR={WORK_DIR} | CKPT_DIR={CKPT_DIR} | RELEASE_DIR={RELEASE_DIR}")
'''
    )

    cell2_md = new_markdown_cell(
        """## Cell 2 — Nạp Trực tiếp GGUF **Gemma 4 26B A4B (`UD-Q4_K_XL`)** Bằng Unsloth Direct GGUF Fine-Tuning

- Nạp thẳng tệp GGUF **`unsloth/gemma-4-26B-A4B-it-GGUF`** (`gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`) thông qua `gguf_file`, `gguf_packed=True` và `offload_layers="auto"` để tiết kiệm VRAM tối đa thay vì tải bản `gemma-4-26B-A4B-it` đầy đủ.
- Áp dụng chuẩn hội thoại **`chat_template="gemma-4"`**."""
    )
    cell2_code = new_code_cell(
        r'''# -*- coding: utf-8 -*-
import os
import torch
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template

MAX_SEQ_LENGTH = 2048 if vram_gb < 35.0 else 4096
GGUF_REPO_ID = "unsloth/gemma-4-26B-A4B-it-GGUF"
GGUF_BASE_FILENAME = "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"

print(f"[LOAD DIRECT GGUF] Đang nạp trực tiếp {GGUF_REPO_ID} / {GGUF_BASE_FILENAME} (max_seq_length={MAX_SEQ_LENGTH})...")
try:
    model, tokenizer = FastModel.from_pretrained(
        model_name=GGUF_REPO_ID,
        gguf_file=GGUF_BASE_FILENAME,
        gguf_packed=True,        # Giữ khối GGUF nén trên GPU/RAM giúp tiết kiệm VRAM
        offload_layers="auto",   # Tự động đẩy bớt layer sang RAM nếu vượt ngưỡng VRAM GPU
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,              # Tự chọn BF16 trên A100/L4 hoặc FP16 trên T4
        load_in_4bit=False,      # False vì GGUF UD-Q4_K_XL đã được lượng tử hóa sẵn
        full_finetuning=False,
    )
except TypeError:
    model, tokenizer = FastModel.from_pretrained(
        model_name=GGUF_REPO_ID,
        gguf_file=GGUF_BASE_FILENAME,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=False,
        full_finetuning=False,
    )

tokenizer = get_chat_template(
    tokenizer,
    chat_template="gemma-4",
)

text_tok = getattr(tokenizer, "tokenizer", tokenizer)
if text_tok.pad_token is None:
    text_tok.pad_token = text_tok.eos_token

if torch.cuda.is_available():
    alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"[OK] Đã nạp trực tiếp Gemma 4 26B A4B (UD-Q4_K_XL). VRAM đang chiếm: {alloc_gb:.2f} GB")
'''
    )

    cell3_md = new_markdown_cell(
        """## Cell 3 — Cấu hình QLoRA Chuyên biệt cho Kiến trúc Mixture-of-Experts (**26B A4B**)

- **Attention Layers:** `q_proj`, `k_proj`, `v_proj`, `o_proj`
- **MoE Expert Layers:** `target_parameters=["gate_up_proj", "down_proj"]`
- **Bảo toàn Thị giác (`Vision Encoder`):** `finetune_vision_layers=False` để giữ nguyên 100% năng lực đọc ảnh đồ thị Log-Log Bourdet gốc của Gemma 4 mà không làm lệch trọng số thị giác.
- Checkpoint tự động mỗi **100 bước** lưu lên Google Drive để huấn luyện liên tục qua nhiều phiên Colab."""
    )
    cell3_code = new_code_cell(
        r'''# -*- coding: utf-8 -*-
LORA_R = 16
LORA_ALPHA = 32

peft_kwargs = dict(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=0,
    bias="none",
    random_state=3407,
    use_rslora=False,
    loftq_config=None,
    use_gradient_checkpointing="unsloth",
    finetune_vision_layers=False,
    finetune_language_layers=True,
    finetune_attention_modules=True,
    finetune_mlp_modules=True,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    target_parameters=["gate_up_proj", "down_proj"],
)

try:
    model = FastModel.get_peft_model(model, **peft_kwargs)
except TypeError:
    # Dự phòng nếu phiên bản Unsloth đang cài chưa nhận một số khóa MoE phụ
    fallback_kwargs = {
        k: v
        for k, v in peft_kwargs.items()
        if k in ("r", "lora_alpha", "lora_dropout", "bias", "random_state", "use_gradient_checkpointing", "target_modules", "target_parameters", "finetune_vision_layers")
    }
    model = FastModel.get_peft_model(model, **fallback_kwargs)

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(
    f"[QLORA MoE READY] Tham số huấn luyện: {trainable_params:,} / {total_params:,} "
    f"({100.0 * trainable_params / max(1, total_params):.3f}%) | Vision Frozen=True | Save every 100 steps -> {CKPT_DIR}"
)
'''
    )

    cell4_md = new_markdown_cell(
        """## Cell 4 — Nạp Tập `gemma4_petroleum_sft.jsonl`, Format Chuẩn Gemma 4, Chạy `SFTTrainer` & Vẽ Đồ thị Loss / VRAM"""
    )
    cell4_code = new_code_cell(
        r'''# -*- coding: utf-8 -*-
import glob
import json
import os
import matplotlib.pyplot as plt
import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
from unsloth.chat_templates import train_on_responses_only

sft_jsonl_path = next((p for p in SFT_CANDIDATES if os.path.isfile(p)), None)
if sft_jsonl_path is None:
    raise FileNotFoundError(
        f"Không tìm thấy gemma4_petroleum_sft.jsonl tại các đường dẫn: {SFT_CANDIDATES}. "
        "Hãy tải data/llm_finetune/gemma4_petroleum_sft.jsonl lên Google Drive."
    )

raw_records = []
with open(sft_jsonl_path, "r", encoding="utf-8") as sf:
    for line in sf:
        line_s = line.strip()
        if not line_s:
            continue
        obj = json.loads(line_s)
        msgs = obj.get("messages", [])
        if msgs and all(m.get("role") in ("system", "user", "assistant") for m in msgs):
            raw_records.append({"messages": msgs})

print(f"[DATA] Đã nạp {len(raw_records):,} mẫu hội thoại hợp lệ từ {sft_jsonl_path}")

# Hàm định dạng văn bản chuẩn Gemma 4 (chấp nhận mọi biến thể processor/tokenizer)
def _format_gemma4_example(batch):
    texts = []
    for msgs in batch["messages"]:
        try:
            rendered = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:
            # Fallback chuẩn đa phương thức nếu tokenizer yêu cầu danh sách content [{"type":"text","text":...}]
            mm_msgs = [
                {"role": m["role"], "content": [{"type": "text", "text": str(m["content"])}]}
                for m in msgs
            ]
            rendered = tokenizer.apply_chat_template(
                mm_msgs,
                tokenize=False,
                add_generation_prompt=False,
            )
        # Bỏ prefix <bos> trùng nếu tokenizer tự thêm lại trong collator
        if rendered.startswith("<bos>"):
            rendered = rendered[len("<bos>"):]
        texts.append(rendered)
    return {"text": texts}


hf_dataset = Dataset.from_list(raw_records).map(
    _format_gemma4_example,
    batched=True,
    remove_columns=["messages"],
    desc="Formatting Gemma 4 ChatML",
)
print(f"[TEMPLATE SAMPLE]\n{hf_dataset[0]['text'][:450]}\n---")

# Chụp phản hồi Trước Fine-Tuning cho 5 bài toán đối chứng ở Cell 5
TEST_PROBLEMS_5 = [
    (
        "Bài toán 1 (Dual Porosity + Sealing Fault)",
        "Giếng dầu đá phiến nứt nẻ tự nhiên có ω = 0.04, λ = 2.5e-6, kh = 1850 mD.ft. Đạo hàm Bourdet xuất hiện hố lõm chữ V tại Δt = 0.8 - 6.0 giờ, bình nguyên IARF ở t*dp' = 14.2 psi và vọt lên gấp đôi 28.5 psi từ Δt = 40 giờ. Giải thích cơ chế vật lý và tính khoảng cách tới đứt gãy L_f?",
    ),
    (
        "Bài toán 2 (Deconvolution đa lưu lượng Von Schroeter)",
        "Thử vỉa biến thiên 4 bậc lưu lượng q = [420, 860, 0, 610] STB/ngày gặp hiện tượng chồng chập áp suất sai lệch độ dốc IARF trên đồ thị áp suất thô. Trình bày quy trình giải chập Von Schroeter để khôi phục đáp ứng xung đơn vị và kiểm định tính đơn điệu vật lý?",
    ),
    (
        "Bài toán 3 (Skin âm do kích thích thủy lực)",
        "Giếng sau nứt vỉa thủy lực có độ dốc Bilinear m = 0.25 chuyển sang Linear m = 0.50 rồi mới đạt IARF. Độ dẫn khe nứt thứ nguyên C_fD ≈ 8.5 và hệ số biểu bì S = -4.2. Đánh giá hiệu quả nứt vỉa, bán kính hiệu dụng r_w' và nguy cơ hỏng ống nứt (proppant crush)?",
    ),
    (
        "Bài toán 4 (Nodal IPR/VLP & Gas Lift PROSPER)",
        "Giếng khai thác nước ngập 42%, Pr = 3100 psia, Pwf hiện tại = 2150 psia, lưu lượng Q = 1150 STB/ngày với độ sâu van Gas Lift tại 6200 ft. Đề xuất tối ưu tỷ lệ bơm khí GLR và nhận diện hiện tượng casing heading nếu có.",
    ),
    (
        "Bài toán 5 (FMB Topaze & Phân giải biên muộn PSS vs Constant Pressure)",
        "Phân tích cân bằng vật chất động FMB ghi nhận đường áp suất quy chuẩn giảm tuyến tính theo lưu lượng tích lũy chuẩn hóa, đồng thời đạo hàm Bourdet cuối kỳ vỉa dầu có độ dốc m = +0.94 (thay vì giảm âm). Hãy phân biệt biên khép kín PSS với biên hỗ trợ áp suất không đổi và ước tính OOIP tối thiểu.",
    ),
]


def _run_inference_5_cases(active_model):
    FastModel.for_inference(active_model)
    answers = {}
    for title, q in TEST_PROBLEMS_5:
        msgs = [
            {
                "role": "system",
                "content": "Bạn là Chuyên gia Cấp cao Kỹ thuật Mỏ & Thử Vỉa Dầu Khí (SPE Petroleum Expert). Trả lời chính xác vật lý, có phương trình và khuyến nghị kỹ thuật rõ ràng.",
            },
            {"role": "user", "content": q},
        ]
        try:
            prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            mm = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in msgs]
            prompt_str = tokenizer.apply_chat_template(mm, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text=prompt_str, return_tensors="pt").to(active_model.device)
        with torch.no_grad():
            gen = active_model.generate(
                **inputs,
                max_new_tokens=320,
                temperature=0.25,
                top_p=0.90,
                do_sample=True,
                use_cache=True,
            )
        gen_only = gen[0][inputs["input_ids"].shape[1]:]
        answers[title] = tokenizer.decode(gen_only, skip_special_tokens=True).strip()
    return answers


print("[BENCHMARK BEFORE] Đang sinh câu trả lời đối chứng TRƯỚC Fine-Tuning...")
BEFORE_ANSWERS = _run_inference_5_cases(model)

FastModel.for_training(model)
use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
batch_per_dev = 4 if vram_gb >= 70.0 else (2 if vram_gb >= 35.0 else 1)
grad_accum = max(1, 16 // batch_per_dev)

sft_args = SFTConfig(
    output_dir=CKPT_DIR,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    per_device_train_batch_size=batch_per_dev,
    gradient_accumulation_steps=grad_accum,
    warmup_ratio=0.04,
    num_train_epochs=1,
    learning_rate=1.5e-4,
    fp16=not use_bf16,
    bf16=use_bf16,
    logging_steps=10,
    save_strategy="steps",
    save_steps=100,
    save_total_limit=3,
    optim="adamw_8bit",
    weight_decay=0.01,
    lr_scheduler_type="cosine",
    seed=3407,
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    tokenizer=text_tok,
    train_dataset=hf_dataset,
    args=sft_args,
)
trainer = train_on_responses_only(
    trainer,
    instruction_part="<|turn>user\n",
    response_part="<|turn>model\n",
)

existing_ckpts = sorted(glob.glob(os.path.join(CKPT_DIR, "checkpoint-*")))
resume_ckpt = existing_ckpts[-1] if existing_ckpts else None
print(f"[TRAIN START] Resume checkpoint={resume_ckpt} | Batch={batch_per_dev}x{grad_accum}")
train_stats = trainer.train(resume_from_checkpoint=resume_ckpt)

# Lưu Adapter LoRA lên Drive ngay khi kết thúc
LORA_SAVE_DIR = os.path.join(DRIVE_ROOT, "gemma4_petroleum_lora_adapter")
model.save_pretrained(LORA_SAVE_DIR)
tokenizer.save_pretrained(LORA_SAVE_DIR)

peak_vram_gb = (torch.cuda.max_memory_reserved() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
print(f"[TRAIN DONE] GlobalSteps={train_stats.global_step} | TrainLoss={train_stats.training_loss:.4f} | PeakVRAM={peak_vram_gb:.2f} GB")

# Vẽ đồ thị Loss thực tế & lưu lên Drive
loss_logs = [x for x in trainer.state.log_history if "loss" in x]
if loss_logs:
    steps = [x["step"] for x in loss_logs]
    losses = [x["loss"] for x in loss_logs]
    plt.figure(figsize=(9, 4.5))
    plt.plot(steps, losses, color="#0D9488", linewidth=2.0, label="SFT Training Loss")
    plt.title(f"Gemma 4 26B A4B MoE QLoRA — Tiến trình Hội tụ Loss (Peak VRAM: {peak_vram_gb:.1f} GB)")
    plt.xlabel("Step")
    plt.ylabel("Cross-Entropy Loss (Response-Only)")
    plt.grid(True, linestyle="--", alpha=0.45)
    plt.legend()
    plt.tight_layout()
    loss_plot_path = os.path.join(DRIVE_ROOT, "gemma4_petroleum_loss_curve.png")
    plt.savefig(loss_plot_path, dpi=150)
    plt.show()
    print(f"[PLOT SAVED] {loss_plot_path}")
'''
    )

    cell5_md = new_markdown_cell(
        """## Cell 5 — Kiểm thử Đối chứng (`Before` vs `After Fine-tuning`) trên 5 Bài toán Thử vỉa & Khai thác Phức tạp"""
    )
    cell5_code = new_code_cell(
        r'''# -*- coding: utf-8 -*-
import json
import os

print("[BENCHMARK AFTER] Đang sinh câu trả lời SAU Fine-Tuning trên 5 bài toán chuyên sâu...")
AFTER_ANSWERS = _run_inference_5_cases(model)

comparison_records = []
for title, prompt_text in TEST_PROBLEMS_5:
    before_txt = BEFORE_ANSWERS.get(title, "")
    after_txt = AFTER_ANSWERS.get(title, "")
    comparison_records.append({
        "case": title,
        "prompt": prompt_text,
        "before_finetuning": before_txt,
        "after_finetuning": after_txt,
    })
    print("=" * 88)
    print(f"📌 {title}")
    print(f"[TRƯỚC FINE-TUNE (Tóm tắt)]: {before_txt[:260]}...")
    print(f"[SAU FINE-TUNE  (Chuyên sâu)]: {after_txt[:420]}...")

cmp_json_path = os.path.join(DRIVE_ROOT, "before_after_5_cases_comparison.json")
with open(cmp_json_path, "w", encoding="utf-8") as jf:
    json.dump(comparison_records, jf, indent=2, ensure_ascii=False)
print(f"\n[SAVED] Báo cáo đối chứng Before vs After đã lưu tại: {cmp_json_path}")
'''
    )

    cell6_md = new_markdown_cell(
        """## Cell 6 — Xuất LoRA Adapter GGUF (Siêu nhanh) & Gộp Xuất Tệp GGUF Hoàn Chỉnh (`q4_k_m`) lên Google Drive

- **Bước 6A:** Xuất trực tiếp LoRA GGUF (`save_method="lora"`) chỉ nặng vài trăm MB về Google Drive (gắn chạy kèm ngay với `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` sẵn có trong `e:\\project\\llm_engine\\`).
- **Bước 6B:** Gộp LoRA + lượng tử hóa chuẩn **`q4_k_m`** (vì `save_pretrained_gguf` của Unsloth chỉ chấp nhận tên chuẩn `llama.cpp` như `q4_k_m`, `q5_k_m`, `q8_0` thay vì chuỗi `ud-q4_k_xl`) và đồng bộ lên Google Drive."""
    )
    cell6_code = new_code_cell(
        r'''# -*- coding: utf-8 -*-
import glob
import hashlib
import os
import shutil

LOCAL_LORA_GGUF = os.path.join(WORK_DIR, "gguf_lora_tmp")
LOCAL_GGUF_WORK = os.path.join(WORK_DIR, "gguf_export_tmp")
FINAL_LORA_GGUF_NAME = "gemma-4-26b-a4b-petroleum-lora.gguf"
FINAL_MERGED_GGUF_NAME = "gemma-4-26b-a4b-petroleum-Q4_K_M.gguf"
DRIVE_LORA_GGUF = os.path.join(RELEASE_DIR, FINAL_LORA_GGUF_NAME)
DRIVE_FINAL_GGUF = os.path.join(RELEASE_DIR, FINAL_MERGED_GGUF_NAME)
os.makedirs(LOCAL_LORA_GGUF, exist_ok=True)
os.makedirs(LOCAL_GGUF_WORK, exist_ok=True)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# Bước 6A: Xuất LoRA Adapter sang GGUF trước (nhanh, ít tốn RAM, giữ nguyên chất lượng UD-Q4_K_XL gốc)
print("[6A] Đang xuất LoRA Adapter định dạng GGUF (save_method='lora')...")
try:
    model.save_pretrained_gguf(
        LOCAL_LORA_GGUF,
        tokenizer,
        save_method="lora",
    )
    lora_ggufs = sorted(glob.glob(os.path.join(LOCAL_LORA_GGUF, "*.gguf")))
    if not lora_ggufs:
        lora_ggufs = sorted(glob.glob(os.path.join(WORK_DIR, "*lora*.gguf")))
    if lora_ggufs:
        shutil.copy2(lora_ggufs[-1], DRIVE_LORA_GGUF)
        print(
            f"[OK 6A] Đã lưu LoRA GGUF tại: {DRIVE_LORA_GGUF} "
            f"({os.path.getsize(DRIVE_LORA_GGUF) / (1024 ** 2):.1f} MB | SHA256={_sha256_file(DRIVE_LORA_GGUF)})"
        )
except Exception as lora_err:
    print(f"[WARN 6A] Không thể xuất LoRA GGUF riêng: {lora_err}")

# Bước 6B: Gộp hoàn chỉnh sang GGUF đơn lẻ chuẩn q4_k_m (tương thích hoàn toàn llama-server.exe)
print("\n[6B] Đang gộp trọng số MoE QLoRA và lượng tử hóa chuẩn q4_k_m (Unsloth supported)...")
try:
    model.save_pretrained_gguf(
        LOCAL_GGUF_WORK,
        tokenizer,
        quantization_method="q4_k_m",
    )
    produced_ggufs = sorted(glob.glob(os.path.join(LOCAL_GGUF_WORK, "*.gguf")))
    if not produced_ggufs:
        produced_ggufs = sorted(glob.glob(os.path.join(WORK_DIR, "*Q4_K*.gguf")))
    if not produced_ggufs:
        raise FileNotFoundError("Không tìm thấy tệp .gguf sau save_pretrained_gguf().")

    preferred = [p for p in produced_ggufs if "q4_k" in os.path.basename(p).lower()]
    src_gguf_path = preferred[0] if preferred else produced_ggufs[-1]

    print(f"[COPY TO DRIVE] Đang sao chép {src_gguf_path} -> {DRIVE_FINAL_GGUF} ...")
    shutil.copy2(src_gguf_path, DRIVE_FINAL_GGUF)

    size_gb = os.path.getsize(DRIVE_FINAL_GGUF) / (1024 ** 3)
    print("=" * 88)
    print("✅ HOÀN TẤT XUẤT GEMMA 4 26B A4B PETROLEUM EDITION (Q4_K_M + LORA GGUF)")
    print(f" • GGUF Gộp hoàn chỉnh: {DRIVE_FINAL_GGUF} ({size_gb:.2f} GB)")
    print(f" • SHA256: {_sha256_file(DRIVE_FINAL_GGUF)}")
    if os.path.isfile(DRIVE_LORA_GGUF):
        print(f" • LoRA GGUF (dùng kèm UD-Q4_K_XL gốc): {DRIVE_LORA_GGUF}")
    print(" • Hướng dẫn cục bộ: Tải tệp về đặt vào e:/project/llm_engine/ rồi trỏ PTA_LLM_MODEL_PATH.")
    print("=" * 88)
except Exception as merge_err:
    print(f"[WARN 6B] Gộp toàn phần q4_k_m cần RAM/Disk lớn hoặc gặp lỗi: {merge_err}")
    if os.path.isfile(DRIVE_LORA_GGUF):
        print(
            f"-> KHÔNG SAO CẢ: Bạn đã có sẵn tệp LoRA GGUF tại {DRIVE_LORA_GGUF}! "
            "Chép về máy dùng kèm llama-server --lora hoặc gộp vào UD-Q4_K_XL.gguf bằng llama-export-lora."
        )
'''
    )

    nb = new_notebook(
        cells=[
            intro_md,
            cell1_md,
            cell1_code,
            cell2_md,
            cell2_code,
            cell3_md,
            cell3_code,
            cell4_md,
            cell4_code,
            cell5_md,
            cell5_code,
            cell6_md,
            cell6_code,
        ],
        metadata=_colab_metadata(accelerator="GPU", gpu_type="A100"),
    )
    return nb


def _build_notebook_3_hierarchical_boundaries() -> nbformat.NotebookNode:
    intro_md = new_markdown_cell(
        """# Colab 03 — Huấn luyện Phân cấp Toàn diện Giếng × Vỉa × Giới hạn Địa chất (PTA Engine v5)

Notebook này huấn luyện mô hình học sâu **Đa đầu (Multi-Head Hierarchical PTA Classifier)** trên GPU Google Colab (`T4` / `L4` / `A100`) từ bộ sinh dữ liệu giải tích `core/pipeline/synthetic_hierarchy_generator.py`:
- **Đầu 1 (`well_model` — 6 lớp):** `vertical_radial`, `ufvf`, `icvf`, `fcvf`, `partial_penetration`, `horizontal_well`
- **Đầu 2 (`reservoir_model` — 7 lớp):** `homogeneous`, `dual_porosity_pss`, `dual_porosity_transient`, `dual_permeability`, `multilayer_commingled`, `radial_composite`, `linear_composite`
- **Đầu 3 (`boundary_model` — 9 lớp):** `infinite`, `single_sealing_fault`, `intersecting_faults`, `parallel_faults_channel`, `u_shaped_3_faults`, `closed_circular`, `closed_rectangular`, `linear_constant_pressure`, `circular_constant_pressure`
- **Đầu 4 (`regimes_8` — 8 nhãn đa chế độ):** Tương thích ngược hoàn toàn với 8 chế độ dòng chảy chuẩn (`WBS`, `Fracture_Linear`, `Bilinear`, `IARF`, `Dual_Porosity`, `PSS`, `Constant_Pressure`, `Sealing_Fault`).

**Lưu ý:** Không chạy huấn luyện nặng trên máy cục bộ. Toàn bộ checkpoint được tự động lưu về Google Drive."""
    )

    cell1_md = new_markdown_cell(
        """## Cell 1 — Kiểm tra GPU, Mount Google Drive & Nạp Mã nguồn `core/`"""
    )
    cell1_code = new_code_cell(
        r'''# -*- coding: utf-8 -*-
import os
import subprocess
import sys

print("=== [1/3] KIỂM TRA GPU ===")
try:
    out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
    print(out.stdout if out.stdout else out.stderr)
except FileNotFoundError:
    print("[CẢNH BÁO] Không tìm thấy nvidia-smi -> chạy CPU.")

print("=== [2/3] MOUNT GOOGLE DRIVE ===")
try:
    from google.colab import drive
    if not os.path.exists("/content/drive/MyDrive"):
        drive.mount("/content/drive", force_remount=False)
    ON_COLAB = True
except ImportError:
    ON_COLAB = False
    print("[INFO] Đang chạy ngoài Colab -> dùng thư mục hiện tại.")

if ON_COLAB:
    PROJECT_DIR = "/content/pta_project"
    DRIVE_OUT_DIR = "/content/drive/MyDrive/PTA_v5_Hierarchical_Checkpoints"
    os.makedirs(PROJECT_DIR, exist_ok=True)
    os.makedirs(DRIVE_OUT_DIR, exist_ok=True)
else:
    PROJECT_DIR = os.path.abspath(".")
    DRIVE_OUT_DIR = os.path.join(PROJECT_DIR, "outputs", "hierarchical_checkpoints")
    os.makedirs(DRIVE_OUT_DIR, exist_ok=True)

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
os.chdir(PROJECT_DIR)
print(f"[OK] PROJECT_DIR={PROJECT_DIR} | DRIVE_OUT_DIR={DRIVE_OUT_DIR}")

import torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[OK] Thiết bị PyTorch: {DEVICE}")
'''
    )

    cell2_md = new_markdown_cell(
        """## Cell 2 — Sinh Tập Dữ liệu Giải tích Phân cấp (Zero-Leakage Train / Val / Test)"""
    )
    cell2_code = new_code_cell(
        r'''# -*- coding: utf-8 -*-
import numpy as np
from core.pipeline.synthetic_hierarchy_generator import generate_hierarchical_dataset

NUM_SAMPLES = int(os.environ.get("PTA_HIER_SAMPLES", "6000"))
NUM_POINTS = 128
SEED = 2026

print(f"[GEN] Đang sinh {NUM_SAMPLES} đường cong PTA phân cấp (Well x Reservoir x Boundary)...")
ds = generate_hierarchical_dataset(
    num_samples=NUM_SAMPLES,
    num_points=NUM_POINTS,
    t_min=1e-1,
    t_max=1e8,
    seed=SEED,
)

X_raw = ds["X"]  # (N, 2, 128): [p_D, dp_D]
# Chuẩn hóa không gian log10 bảo toàn độ dốc hình học
X_log = np.log10(np.clip(X_raw, 1e-8, 1e12)).astype(np.float32)
X_mean = X_log.mean(axis=(0, 2), keepdims=True)
X_std = X_log.std(axis=(0, 2), keepdims=True) + 1e-6
X_norm = (X_log - X_mean) / X_std

y_well = ds["y_well"]
y_res = ds["y_reservoir"]
y_bnd = ds["y_boundary"]
y_reg8 = ds["y_regimes_8"]

WELL_CLASSES = ds["well_classes"]
RES_CLASSES = ds["reservoir_classes"]
BND_CLASSES = ds["boundary_classes"]

rng = np.random.default_rng(SEED)
perm = rng.permutation(NUM_SAMPLES)
n_train = int(0.75 * NUM_SAMPLES)
n_val = int(0.15 * NUM_SAMPLES)
idx_tr, idx_va, idx_te = perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]

print(f"[OK] Split: Train={len(idx_tr)} | Val={len(idx_va)} | Test={len(idx_te)}")
print(f"     Classes: Well={len(WELL_CLASSES)} | Reservoir={len(RES_CLASSES)} | Boundary={len(BND_CLASSES)}")
'''
    )

    cell3_md = new_markdown_cell(
        """## Cell 3 — Định nghĩa Kiến trúc Mạng Đa đầu (Multi-Head 1D SE-ResNet) & Hàm Loss"""
    )
    cell3_code = new_code_cell(
        r'''# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class SEBlock1D(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        mid = max(ch // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(ch, mid),
            nn.SiLU(),
            nn.Linear(mid, ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1)
        return x * w


class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.10):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=5, stride=stride, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch)
        self.drop = nn.Dropout(dropout)
        self.skip = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False), nn.BatchNorm1d(out_ch))
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.se(self.bn2(self.conv2(h)))
        return F.silu(h + self.skip(x))


class HierarchicalPTANet(nn.Module):
    """Mạng phân cấp 4 đầu ra: well_model, reservoir_model, boundary_model, regimes_8."""

    def __init__(self, n_well: int, n_res: int, n_bnd: int, n_reg8: int = 8):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(),
        )
        self.b1 = ResBlock1D(64, 128, stride=2)
        self.b2 = ResBlock1D(128, 192, stride=2)
        self.b3 = ResBlock1D(192, 256, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head_shared = nn.Sequential(nn.Flatten(), nn.Linear(256, 256), nn.SiLU(), nn.Dropout(0.20))
        self.head_well = nn.Linear(256, n_well)
        self.head_res = nn.Linear(256, n_res)
        self.head_bnd = nn.Linear(256, n_bnd)
        self.head_reg8 = nn.Linear(256, n_reg8)

    def forward(self, x: torch.Tensor):
        h = self.stem(x)
        h = self.b3(self.b2(self.b1(h)))
        z = self.head_shared(self.pool(h))
        return self.head_well(z), self.head_res(z), self.head_bnd(z), self.head_reg8(z)


def make_loader(idxs, batch_size=64, shuffle=False):
    ds_t = TensorDataset(
        torch.tensor(X_norm[idxs], dtype=torch.float32),
        torch.tensor(y_well[idxs], dtype=torch.long),
        torch.tensor(y_res[idxs], dtype=torch.long),
        torch.tensor(y_bnd[idxs], dtype=torch.long),
        torch.tensor(y_reg8[idxs], dtype=torch.float32),
    )
    return DataLoader(ds_t, batch_size=batch_size, shuffle=shuffle)


train_loader = make_loader(idx_tr, batch_size=64, shuffle=True)
val_loader = make_loader(idx_va, batch_size=128, shuffle=False)
test_loader = make_loader(idx_te, batch_size=128, shuffle=False)

model = HierarchicalPTANet(len(WELL_CLASSES), len(RES_CLASSES), len(BND_CLASSES), n_reg8=8).to(DEVICE)
print(f"[OK] Tổng số tham số: {sum(p.numel() for p in model.parameters()):,}")
'''
    )

    cell4_md = new_markdown_cell(
        """## Cell 4 — Huấn luyện AMP + Lưu Checkpoint Tốt Nhất lên Google Drive"""
    )
    cell4_code = new_code_cell(
        r'''# -*- coding: utf-8 -*-
import json
import torch
import torch.nn as nn

EPOCHS = int(os.environ.get("PTA_HIER_EPOCHS", "35"))
LR = 1.2e-3
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
ce = nn.CrossEntropyLoss()
bce = nn.BCEWithLogitsLoss()
scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

best_score = -1.0
ckpt_path = os.path.join(DRIVE_OUT_DIR, "best_hierarchical_pta_v5.pth")
meta_path = os.path.join(DRIVE_OUT_DIR, "hierarchical_meta_v5.json")

for epoch in range(1, EPOCHS + 1):
    model.train()
    tr_loss = 0.0
    for xb, yw, yr, yb, y8 in train_loader:
        xb, yw, yr, yb, y8 = xb.to(DEVICE), yw.to(DEVICE), yr.to(DEVICE), yb.to(DEVICE), y8.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            lw, lr_, lb, l8 = model(xb)
            loss = ce(lw, yw) + ce(lr_, yr) + 1.35 * ce(lb, yb) + 0.80 * bce(l8, y8)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        tr_loss += float(loss.item()) * len(xb)
    scheduler.step()

    model.eval()
    c_w = c_r = c_b = n_tot = 0
    with torch.no_grad():
        for xb, yw, yr, yb, y8 in val_loader:
            xb, yw, yr, yb = xb.to(DEVICE), yw.to(DEVICE), yr.to(DEVICE), yb.to(DEVICE)
            lw, lr_, lb, _ = model(xb)
            c_w += int((lw.argmax(1) == yw).sum().item())
            c_r += int((lr_.argmax(1) == yr).sum().item())
            c_b += int((lb.argmax(1) == yb).sum().item())
            n_tot += len(xb)

    acc_w, acc_r, acc_b = c_w / n_tot, c_r / n_tot, c_b / n_tot
    score = (acc_w + acc_r + acc_b) / 3.0
    if epoch == 1 or epoch % 5 == 0 or score > best_score:
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | loss={tr_loss / len(idx_tr):.4f} "
            f"| Val Well={acc_w:.3f} Res={acc_r:.3f} Bnd={acc_b:.3f} Mean={score:.3f}"
        )
    if score > best_score:
        best_score = score
        torch.save(
            {
                "state_dict": model.state_dict(),
                "X_mean": X_mean,
                "X_std": X_std,
                "well_classes": WELL_CLASSES,
                "reservoir_classes": RES_CLASSES,
                "boundary_classes": BND_CLASSES,
                "best_val_mean_acc": float(best_score),
            },
            ckpt_path,
        )

with open(meta_path, "w", encoding="utf-8") as mf:
    json.dump(
        {
            "well_classes": WELL_CLASSES,
            "reservoir_classes": RES_CLASSES,
            "boundary_classes": BND_CLASSES,
            "best_val_mean_acc": float(best_score),
            "num_samples": NUM_SAMPLES,
            "num_points": NUM_POINTS,
        },
        mf,
        indent=2,
        ensure_ascii=False,
    )
print(f"[OK] Đã lưu checkpoint tốt nhất tại: {ckpt_path} (Mean Acc={best_score:.4f})")
'''
    )

    cell5_md = new_markdown_cell(
        """## Cell 5 — Đánh giá Mù trên Tập Test & Báo cáo Ma trận Nhầm lẫn Biên Địa chất"""
    )
    cell5_code = new_code_cell(
        r'''# -*- coding: utf-8 -*-
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score

ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
model.load_state_dict(ckpt["state_dict"])
model.eval()

pw, pr, pb, tw, tr, tb = [], [], [], [], [], []
p8, t8 = [], []
with torch.no_grad():
    for xb, yw, yr, yb, y8 in test_loader:
        lw, lr_, lb, l8 = model(xb.to(DEVICE))
        pw.extend(lw.argmax(1).cpu().numpy().tolist())
        pr.extend(lr_.argmax(1).cpu().numpy().tolist())
        pb.extend(lb.argmax(1).cpu().numpy().tolist())
        p8.append((torch.sigmoid(l8).cpu().numpy() >= 0.5).astype(np.int32))
        tw.extend(yw.numpy().tolist())
        tr.extend(yr.numpy().tolist())
        tb.extend(yb.numpy().tolist())
        t8.append(y8.numpy().astype(np.int32))

p8 = np.vstack(p8)
t8 = np.vstack(t8)

print("=== KẾT QUẢ KIỂM ĐỊNH TRÊN TẬP TEST MÙ ===")
print(f"Well Model Acc       : {accuracy_score(tw, pw):.4f} | Macro-F1: {f1_score(tw, pw, average='macro'):.4f}")
print(f"Reservoir Model Acc  : {accuracy_score(tr, pr):.4f} | Macro-F1: {f1_score(tr, pr, average='macro'):.4f}")
print(f"Boundary Model Acc   : {accuracy_score(tb, pb):.4f} | Macro-F1: {f1_score(tb, pb, average='macro'):.4f}")
print(f"Legacy 8-Regime Micro-F1: {f1_score(t8, p8, average='micro', zero_division=0):.4f}")
print("\n--- Chi tiết từng loại Giới hạn Địa chất (Boundary Model) ---")
print(classification_report(tb, pb, target_names=BND_CLASSES, zero_division=0))
'''
    )

    return new_notebook(
        cells=[
            intro_md,
            cell1_md,
            cell1_code,
            cell2_md,
            cell2_code,
            cell3_md,
            cell3_code,
            cell4_md,
            cell4_code,
            cell5_md,
            cell5_code,
        ],
        metadata=_colab_metadata(accelerator="GPU", gpu_type="T4"),
    )


def _write_and_validate_notebook(out_dir: str, fname: str, nb: nbformat.NotebookNode) -> str:
    os.makedirs(out_dir, exist_ok=True)
    nbformat.validate(nb)
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            ast.parse(cell.source, filename=f"{fname}:cell_{idx}")
    out_path = os.path.join(out_dir, fname)
    with open(out_path, "w", encoding="utf-8") as nf:
        nbformat.write(nb, nf)
    print(f"[OK] Đã tạo & kiểm định cú pháp + nbformat: {out_path} ({len(nb.cells)} cells)")
    return out_path


def build_notebook_3(out_dir: str = NOTEBOOKS_DIR) -> str:
    return _write_and_validate_notebook(
        out_dir,
        "Colab_03_Full_Boundary_Hierarchical_PTA_Training.ipynb",
        _build_notebook_3_hierarchical_boundaries(),
    )


def build_all_notebooks(out_dir: str = NOTEBOOKS_DIR) -> List[str]:
    specs = [
        ("Colab_01_PTA_MultiAgent_Continual_Training.ipynb", _build_notebook_1()),
        ("Colab_02_Finetune_Gemma4_26B_A4B_Q4K_XL_Petroleum.ipynb", _build_notebook_2()),
        ("Colab_03_Full_Boundary_Hierarchical_PTA_Training.ipynb", _build_notebook_3_hierarchical_boundaries()),
    ]
    return [_write_and_validate_notebook(out_dir, fname, nb) for fname, nb in specs]


if __name__ == "__main__":
    if "--only-v3" in sys.argv:
        build_notebook_3()
    else:
        build_all_notebooks()
