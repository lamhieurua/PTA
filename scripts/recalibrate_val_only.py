"""
Hiệu chuẩn hậu kiểm (post-hoc calibration — KHÔNG re-train trọng số!) chỉ trên tập `val`
từ `data/data_manifest_audited.csv`. Tuyệt đối không đọc hay tối ưu trên `locked_blind_test`.
Lưu ứng viên vào `data/v4_calibration_val_posthoc.json`, bảo toàn nguyên vẹn `data/v4_calibration.json`.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data.generator import FLOW_REGIMES
from src.data.preprocessor import extract_clean_welltest_curves, log_resample_curve, minmax_scale_log_features
from src.models.cnn1d import DeepSEResNet1D
from src.models.mamba1d import MambaSSM1D
from src.models.transformer import DeepCrossAttentionTransformer1D
from src.models.wavelet_kan import WaveletKAN1D
from src.utils.metrics import compute_brier_and_ece, compute_comprehensive_pta_metrics


def _load_val_tensors(df_val: pd.DataFrame, project_root: str):
    def _prep(row_dict):
        fp = os.path.join(project_root, str(row_dict["filepath"]))
        dt_c, dp_c, der_c = extract_clean_welltest_curves(fp, L_factor=0.25)
        if dt_c is None or len(dt_c) < 3:
            return None
        _, dp_r, der_r = log_resample_curve(dt_c, dp_c, der_c, target_points=128)
        arr = np.zeros((1, 2, 128), dtype=np.float32)
        arr[0, 0, :] = dp_r
        arr[0, 1, :] = der_r
        sc = minmax_scale_log_features(arr)[0]
        y = np.zeros(len(FLOW_REGIMES), dtype=np.float32)
        for tok in str(row_dict["regimes_multilabel"]).split("|"):
            t_s = tok.strip()
            if t_s in FLOW_REGIMES:
                y[FLOW_REGIMES.index(t_s)] = 1.0
        return sc, y

    xs, ys = [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_prep, df_val.to_dict(orient="records")):
            if res is not None:
                xs.append(res[0])
                ys.append(res[1])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def run_val_only_recalibration(project_root: str = PROJECT_ROOT) -> Dict[str, Any]:
    manifest_csv = os.path.join(project_root, "data", "data_manifest_audited.csv")
    df = pd.read_csv(manifest_csv)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    X_val, Y_val = _load_val_tensors(df_val, project_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    specs = [
        ("resnet", "best_resnet1d.pth", lambda: DeepSEResNet1D(2, 8, 64, 0.20)),
        ("transformer", "best_transformer.pth", lambda: DeepCrossAttentionTransformer1D(2, 128, 8, 128, 8, 6)),
        ("mamba", "best_mamba1d.pth", lambda: MambaSSM1D(2, 128, 8, 128, 16, 4, 0.12)),
        ("kan", "best_wavelet_kan1d.pth", lambda: WaveletKAN1D(2, 128, 8, 64, "hybrid")),
    ]
    base_w = {"resnet": 0.30, "transformer": 0.35, "mamba": 0.20, "kan": 0.15}

    X_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    logits_map: Dict[str, np.ndarray] = {}
    for k, ckpt, fn in specs:
        m = fn().to(device)
        m.load_state_dict(torch.load(os.path.join(project_root, "data", ckpt), map_location=device, weights_only=True), strict=False)
        m.eval()
        chunks = []
        with torch.no_grad():
            for i in range(0, len(X_t), 256):
                chunks.append(m(X_t[i:i + 256]).float().cpu().numpy())
        logits_map[k] = np.concatenate(chunks, axis=0)

    # Tối ưu nhiệt độ T trong [0.50, 2.00] cực tiểu hóa NLL trên tập val
    temp_grid = np.linspace(0.50, 2.00, 61)
    temps: Dict[str, float] = {}
    probs_map: Dict[str, np.ndarray] = {}
    for k, lg in logits_map.items():
        best_t, best_nll = 1.0, float("inf")
        for tc in temp_grid:
            p = 1.0 / (1.0 + np.exp(-np.clip(lg / tc, -30.0, 30.0)))
            pc = np.clip(p, 1e-6, 1.0 - 1e-6)
            nll = float(-np.mean(Y_val * np.log(pc) + (1.0 - Y_val) * np.log(1.0 - pc)))
            if nll < best_nll:
                best_nll = nll
                best_t = float(round(float(tc), 4))
        temps[k] = best_t
        probs_map[k] = 1.0 / (1.0 + np.exp(-np.clip(lg / best_t, -30.0, 30.0)))

    # Tổng hợp entropy weights trên tập val
    ens_val = np.zeros_like(Y_val, dtype=np.float64)
    w_sum = np.zeros((len(Y_val), 1), dtype=np.float64)
    for k, bw in base_w.items():
        pk = np.clip(probs_map[k], 1e-6, 1.0 - 1e-6)
        hk = -np.mean(pk * np.log2(pk) + (1.0 - pk) * np.log2(1.0 - pk), axis=1, keepdims=True)
        wk = bw * np.exp(-1.5 * hk)
        ens_val += wk * pk
        w_sum += wk
    ens_val /= np.maximum(w_sum, 1e-12)

    # Tối ưu ngưỡng từng lớp theo F1 + hình phạt nhỏ tránh lệch Recall cực đoan hại Full Match
    th_grid = np.linspace(0.35, 0.70, 36)
    cls_th: Dict[str, float] = {}
    for ci, rname in enumerate(FLOW_REGIMES):
        yt = (Y_val[:, ci] >= 0.5)
        best_th, best_obj = 0.50, -1.0
        for th in th_grid:
            yp = (ens_val[:, ci] >= th)
            tp = int(np.sum(yt & yp))
            fp = int(np.sum((~yt) & yp))
            fn = int(np.sum(yt & (~yp)))
            f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
            acc = float(np.mean(yt == yp))
            # Cân bằng F1 và exact accuracy để bảo vệ Full Match (Subset Accuracy)
            obj = 0.65 * f1 + 0.35 * acc
            if obj > best_obj + 1e-7:
                best_obj = obj
                best_th = float(round(float(th), 4))
        cls_th[rname] = best_th

    pred_val = np.column_stack([(ens_val[:, ci] >= cls_th[FLOW_REGIMES[ci]]).astype(np.int32) for ci in range(len(FLOW_REGIMES))])
    val_metrics = compute_comprehensive_pta_metrics(Y_val, pred_val, ens_val, n_boot=300, seed=42)
    cal_stats = compute_brier_and_ece(Y_val, ens_val)

    payload = {
        "version": "v4.2_val_only_posthoc_calibration",
        "created_at": datetime.now().isoformat(),
        "fitted_on": f"val_split_only ({len(X_val)} samples, zero_blind_test_touch)",
        "temperatures": temps,
        "class_thresholds": cls_th,
        "val_metrics_summary": {
            "full_match_pct": val_metrics["full_match_pct"],
            "sample_jaccard_pct": val_metrics["sample_jaccard_pct"],
            "macro_f1_pct": val_metrics["macro_f1_pct"],
            "micro_f1_pct": val_metrics["micro_f1_pct"],
            "brier_score": cal_stats["brier_score"],
            "ece_score": cal_stats["ece_score"],
        },
    }
    out_p = os.path.join(project_root, "data", "v4_calibration_val_posthoc.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[RECALIBRATE VAL-ONLY OK] Saved {out_p}")
    print(f"  Temperatures: {temps}")
    print(f"  Thresholds:   {cls_th}")
    print(f"  Val metrics:  {payload['val_metrics_summary']}")
    return payload


if __name__ == "__main__":
    run_val_only_recalibration()
