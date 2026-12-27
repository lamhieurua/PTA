"""
Kịch bản đánh giá Ablation Study, Locked Blind Test (Inference-Only), ONNX Parity
và đối chiếu sai số k·h Trước vs Sau nâng cấp quy đổi đơn vị + tìm bình nguyên IARF.
Tuyệt đối KHÔNG huấn luyện lại bất kỳ mô hình nào.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.agents.coordinator_agent import PTACoordinatorAgent
from src.data.generator import FLOW_REGIMES
from src.data.preprocessor import extract_clean_welltest_curves, extract_dual_welltest_curves, log_resample_curve, minmax_scale_log_features
from src.models.cnn1d import DeepSEResNet1D
from src.models.mamba1d import MambaSSM1D
from src.models.transformer import DeepCrossAttentionTransformer1D
from src.models.wavelet_kan import WaveletKAN1D
from src.utils.metrics import compute_comprehensive_pta_metrics
from src.utils.physics_parameters import estimate_reservoir_parameters


def _entropy_weights(probs_dict: Dict[str, np.ndarray], base_w: Dict[str, float], beta: float = 1.5) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    n = next(iter(probs_dict.values())).shape[0]
    w_sum = np.zeros((n, 1), dtype=np.float64)
    w_map: Dict[str, np.ndarray] = {}
    for k, bw in base_w.items():
        if k not in probs_dict:
            continue
        p = np.clip(probs_dict[k], 1e-6, 1.0 - 1e-6)
        h = -np.mean(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p), axis=1, keepdims=True)
        wk = bw * np.exp(-beta * h)
        w_map[k] = wk
        w_sum += wk
    for k in w_map:
        w_map[k] = w_map[k] / np.maximum(w_sum, 1e-12)
    ens = np.zeros_like(next(iter(probs_dict.values())), dtype=np.float64)
    for k, wk in w_map.items():
        ens += wk * probs_dict[k]
    return ens, w_map


def _apply_temps(logits_map: Dict[str, np.ndarray], temps: Dict[str, float]) -> Dict[str, np.ndarray]:
    out = {}
    for k, lg in logits_map.items():
        t_val = max(float(temps.get(k, 1.0)), 0.1)
        out[k] = 1.0 / (1.0 + np.exp(-np.clip(lg / t_val, -30.0, 30.0)))
    return out


def _threshold_matrix(probs: np.ndarray, class_thresholds: Optional[Dict[str, float]] = None, base_th: float = 0.50) -> np.ndarray:
    pred = np.zeros_like(probs, dtype=np.int32)
    for c, r in enumerate(FLOW_REGIMES):
        th = float(class_thresholds.get(r, base_th)) if class_thresholds else base_th
        pred[:, c] = (probs[:, c] >= th).astype(np.int32)
    return pred


def _check_onnx_parity(project_root: str) -> Dict[str, Any]:
    import onnxruntime as ort
    rng = np.random.default_rng(42)
    x = rng.random((8, 2, 128), dtype=np.float32)
    specs = [
        ("resnet1d", "best_resnet1d.pth", lambda: DeepSEResNet1D(2, 8, 64, 0.20)),
        ("transformer1d", "best_transformer.pth", lambda: DeepCrossAttentionTransformer1D(2, 128, 8, 128, 8, 6)),
        ("mamba1d", "best_mamba1d.pth", lambda: MambaSSM1D(2, 128, 8, 128, 16, 4, 0.12)),
        ("wavelet_kan1d", "best_wavelet_kan1d.pth", lambda: WaveletKAN1D(2, 128, 8, 64, "hybrid")),
    ]
    out: Dict[str, Any] = {}
    for name, ckpt, fn in specs:
        m = fn()
        m.load_state_dict(torch.load(os.path.join(project_root, "data", ckpt), map_location="cpu", weights_only=True), strict=False)
        m.eval()
        with torch.no_grad():
            pt_logits = m(torch.tensor(x)).numpy()
        entry: Dict[str, Any] = {}
        for variant, suffix in (("fp32", ".onnx"), ("int8", "_int8.onnx")):
            onnx_p = os.path.join(project_root, "data", "onnx", f"{name}{suffix}")
            if not os.path.isfile(onnx_p):
                entry[variant] = {"exists": False}
                continue
            try:
                sess = ort.InferenceSession(onnx_p, providers=["CPUExecutionProvider"])
                inp_name = sess.get_inputs()[0].name
                ox_logits = sess.run(None, {inp_name: x})[0]
                diff = float(np.max(np.abs(pt_logits - ox_logits)))
                mae = float(np.mean(np.abs(pt_logits - ox_logits)))
                pt_pred = (pt_logits >= 0.0)
                ox_pred = (ox_logits >= 0.0)
                agree = float(np.mean(pt_pred == ox_pred)) * 100.0
                entry[variant] = {
                    "exists": True,
                    "max_abs_logit_diff": round(diff, 7),
                    "mean_abs_logit_diff": round(mae, 7),
                    "label_agreement_pct": round(agree, 2),
                }
            except Exception as exc:
                entry[variant] = {"exists": True, "error": str(exc)}
        out[name] = entry
    return out


def _legacy_kh_estimate(t_clean: np.ndarray, dp_clean: np.ndarray, der_clean: np.ndarray, deck: Dict[str, float]) -> float:
    """Tái lập cách tính kh CŨ trước nâng cấp (blind [25%,75%] median + không quy đổi đơn vị Petrobras)."""
    log_t = np.log10(np.maximum(t_clean, 1e-6))
    mid = (log_t >= log_t[0] + 0.25 * (log_t[-1] - log_t[0])) & (log_t <= log_t[0] + 0.75 * (log_t[-1] - log_t[0]))
    dp_p = float(np.median(der_clean[mid])) if np.any(mid) else float(np.median(der_clean))
    dp_p = max(dp_p, 0.05)
    return (141.2 * float(deck.get("q_bpd", 1000.0)) * float(deck.get("B_rb_stb", 1.25)) * float(deck.get("mu_cp", 1.5))) / (2.0 * dp_p)


def run_ablation_and_blind_test(project_root: str = PROJECT_ROOT) -> Dict[str, Any]:
    t0_all = time.perf_counter()
    manifest_csv = os.path.join(project_root, "data", "data_manifest_audited.csv")
    locked_json = os.path.join(project_root, "splits", "locked_test_manifest.json")
    calib_orig_p = os.path.join(project_root, "data", "v4_calibration.json")
    calib_posthoc_p = os.path.join(project_root, "data", "v4_calibration_val_posthoc.json")

    df = pd.read_csv(manifest_csv)
    with open(locked_json, "r", encoding="utf-8") as f:
        locked = json.load(f)
    with open(calib_orig_p, "r", encoding="utf-8") as f:
        calib_orig = json.load(f)
    calib_posthoc = None
    if os.path.isfile(calib_posthoc_p):
        with open(calib_posthoc_p, "r", encoding="utf-8") as f:
            calib_posthoc = json.load(f)

    # Nạp đúng danh sách locked_blind_test
    locked_ids = set(locked["locked_blind_test_sample_ids"])
    df_test = df[df["sample_id"].isin(locked_ids)].reset_index(drop=True)

    # Nạp catalog gốc để giữ cột đối chiếu nhãn cũ vs nhãn kiểm toán + kh_gt cho synthetic/petrobras
    df_cat = pd.read_csv(os.path.join(project_root, "data", "raw_expanded", "dataset_catalog_10000.csv"))
    cat_map = {str(r["dataset_id"]): r for r in df_cat.to_dict(orient="records")}

    def _prep_test(row_dict):
        sid = str(row_dict["sample_id"])
        fp = os.path.join(project_root, str(row_dict["filepath"]))
        dual = extract_dual_welltest_curves(fp, L_factor=0.25)
        if dual is None or len(dual["dt_clean"]) < 3:
            return None
        t_g, dp_r, der_r = log_resample_curve(dual["dt_clean"], dual["dp_clean"], dual["bourdet_processed"], target_points=128)
        arr = np.zeros((1, 2, 128), dtype=np.float32)
        arr[0, 0, :] = dp_r
        arr[0, 1, :] = der_r
        x_sc = minmax_scale_log_features(arr)[0]

        y_aud = np.zeros(len(FLOW_REGIMES), dtype=np.int32)
        for tok in str(row_dict["regimes_multilabel"]).split("|"):
            ts = tok.strip()
            if ts in FLOW_REGIMES:
                y_aud[FLOW_REGIMES.index(ts)] = 1

        c_row = cat_map.get(sid, {})
        kh_gt = None
        if row_dict["source_type"] == "physics_calibrated_synthetic" or "petrobras_ext_" in str(row_dict["filepath"]):
            try:
                v = float(c_row.get("kh_md_ft", -1.0))
                if np.isfinite(v) and v > 0:
                    kh_gt = v
            except Exception:
                pass
        return {
            "sample_id": sid,
            "source_type": str(row_dict["source_type"]),
            "test_type": str(row_dict["test_type"]),
            "filepath": str(row_dict["filepath"]),
            "x": x_sc,
            "y_aud": y_aud,
            "t_grid": t_g,
            "dp_res": dp_r,
            "der_res": der_r,
            "dt_clean": dual["dt_clean"],
            "dp_clean": dual["dp_clean"],
            "bourdet_raw": dual["bourdet_raw"],
            "bourdet_proc": dual["bourdet_processed"],
            "is_nonpos": dual["is_nonpositive_deriv"],
            "phase_hump": dual["phase_redistribution_detected"],
            "deck": dual["deck_inputs"],
            "unit_sys": dual["detected_unit_system"],
            "kh_gt_catalog": kh_gt,
        }

    print(f"[BLIND TEST] Đang tiền xử lý {len(df_test)} giếng locked_blind_test...")
    items = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_prep_test, df_test.to_dict(orient="records")):
            if res is not None:
                items.append(res)

    X_test = np.asarray([it["x"] for it in items], dtype=np.float32)
    Y_true = np.asarray([it["y_aud"] for it in items], dtype=np.int32)
    src_types = np.asarray([it["source_type"] for it in items])
    real_mask = (src_types == "real_field")
    bench_mask = (src_types == "benchmark_digitized")
    syn_mask = (src_types == "physics_calibrated_synthetic")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = [
        ("resnet", "best_resnet1d.pth", lambda: DeepSEResNet1D(2, 8, 64, 0.20)),
        ("transformer", "best_transformer.pth", lambda: DeepCrossAttentionTransformer1D(2, 128, 8, 128, 8, 6)),
        ("mamba", "best_mamba1d.pth", lambda: MambaSSM1D(2, 128, 8, 128, 16, 4, 0.12)),
        ("kan", "best_wavelet_kan1d.pth", lambda: WaveletKAN1D(2, 128, 8, 64, "hybrid")),
    ]

    X_t = torch.tensor(X_test, dtype=torch.float32, device=device)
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

    probs_raw = _apply_temps(logits_map, {"resnet": 1.0, "transformer": 1.0, "mamba": 1.0, "kan": 1.0})
    probs_v4cal = _apply_temps(logits_map, calib_orig.get("temperatures", {}))
    cth_v4 = calib_orig.get("class_thresholds", {})

    # 1. Ablation Table (inference-only trên locked_blind_test)
    ablation_rows: List[Dict[str, Any]] = []

    def _add_ablation(name: str, probs: np.ndarray, preds: np.ndarray, note: str = ""):
        m = compute_comprehensive_pta_metrics(Y_true, preds, probs, n_boot=500, seed=42)
        ablation_rows.append({
            "config": name,
            "n_samples": m["total_unique_files"],
            "full_match_pct": m["full_match_pct"],
            "full_match_ci95_lo": m["full_match_wilson_ci95_pct"][0],
            "full_match_ci95_hi": m["full_match_wilson_ci95_pct"][1],
            "sample_jaccard_pct": m["sample_jaccard_pct"],
            "macro_f1_pct": m["macro_f1_pct"],
            "micro_f1_pct": m["micro_f1_pct"],
            "precision_micro_pct": m["micro_precision_pct"],
            "recall_micro_pct": m["micro_recall_pct"],
            "brier_score": m["brier_score"],
            "ece_score": m["ece_score"],
            "note": note,
        })
        return m

    for k, label in (("resnet", "SE-ResNet-1D alone"), ("transformer", "Transformer-1D alone"), ("mamba", "Bi-Mamba-1D alone"), ("kan", "Wavelet-KAN-1D alone")):
        _add_ablation(f"{label} (raw th=0.50)", probs_raw[k], _threshold_matrix(probs_raw[k], base_th=0.50))

    # Fixed weights
    ens_fixed_3 = 0.35 * probs_raw["resnet"] + 0.40 * probs_raw["transformer"] + 0.25 * probs_raw["mamba"]
    _add_ablation("Fixed 3-Agent (0.35/0.40/0.25, raw th=0.50)", ens_fixed_3, _threshold_matrix(ens_fixed_3, base_th=0.50))

    ens_fixed_4_unif = 0.25 * (probs_raw["resnet"] + probs_raw["transformer"] + probs_raw["mamba"] + probs_raw["kan"])
    _add_ablation("Fixed 4-Agent Uniform (0.25 each, raw th=0.50)", ens_fixed_4_unif, _threshold_matrix(ens_fixed_4_unif, base_th=0.50))

    ens_fixed_4_prior = 0.30 * probs_raw["resnet"] + 0.35 * probs_raw["transformer"] + 0.20 * probs_raw["mamba"] + 0.15 * probs_raw["kan"]
    _add_ablation("Fixed 4-Agent Prior (0.30/0.35/0.20/0.15, raw th=0.50)", ens_fixed_4_prior, _threshold_matrix(ens_fixed_4_prior, base_th=0.50))

    # Entropy coordinator (raw -> v4_calibration -> + physics gate)
    base_4 = {"resnet": 0.30, "transformer": 0.35, "mamba": 0.20, "kan": 0.15}
    ens_ent_raw, _ = _entropy_weights(probs_raw, base_4)
    _add_ablation("4-Agent Entropy Coordinator (raw th=0.50)", ens_ent_raw, _threshold_matrix(ens_ent_raw, base_th=0.50))

    ens_ent_cal, _ = _entropy_weights(probs_v4cal, base_4)
    _add_ablation("4-Agent Entropy + v4_calibration.json (pre-gate)", ens_ent_cal, _threshold_matrix(ens_ent_cal, class_thresholds=cth_v4))

    # Áp dụng cổng vật lý
    preds_ent_gated = np.zeros_like(Y_true, dtype=np.int32)
    probs_ent_gated = np.zeros_like(ens_ent_cal, dtype=np.float64)
    for i, it in enumerate(items):
        p_d = {FLOW_REGIMES[c]: float(ens_ent_cal[i, c]) for c in range(len(FLOW_REGIMES))}
        gated_d, eff_th = PTACoordinatorAgent.apply_v4_physics_regime_gate(
            p_d, it["t_grid"], it["der_res"], base_threshold=0.50, class_thresholds=cth_v4,
            dp_curve=it["dp_res"], nonpositive_deriv_mask=it["is_nonpos"], phase_redistribution_detected=it["phase_hump"]
        )
        for c, r in enumerate(FLOW_REGIMES):
            probs_ent_gated[i, c] = gated_d[r]
            preds_ent_gated[i, c] = 1 if gated_d[r] >= eff_th[r] else 0
    m_all_v4 = _add_ablation("4-Agent Entropy + v4_calibration.json + Physics Gate", probs_ent_gated, preds_ent_gated, note="Active production baseline")

    # Tùy chọn đối chiếu post-hoc val-only calibration nếu đã chạy recalibrate_val_only.py
    m_posthoc = None
    if calib_posthoc is not None:
        probs_ph = _apply_temps(logits_map, calib_posthoc.get("temperatures", {}))
        cth_ph = calib_posthoc.get("class_thresholds", {})
        ens_ent_ph, _ = _entropy_weights(probs_ph, base_4)
        preds_ph_gated = np.zeros_like(Y_true, dtype=np.int32)
        probs_ph_gated = np.zeros_like(ens_ent_ph, dtype=np.float64)
        for i, it in enumerate(items):
            p_d = {FLOW_REGIMES[c]: float(ens_ent_ph[i, c]) for c in range(len(FLOW_REGIMES))}
            gated_d, eff_th = PTACoordinatorAgent.apply_v4_physics_regime_gate(
                p_d, it["t_grid"], it["der_res"], base_threshold=0.50, class_thresholds=cth_ph,
                dp_curve=it["dp_res"], nonpositive_deriv_mask=it["is_nonpos"], phase_redistribution_detected=it["phase_hump"]
            )
            for c, r in enumerate(FLOW_REGIMES):
                probs_ph_gated[i, c] = gated_d[r]
                preds_ph_gated[i, c] = 1 if gated_d[r] >= eff_th[r] else 0
        m_posthoc = _add_ablation("4-Agent Entropy + Val-Only PostHoc Calib + Physics Gate", probs_ph_gated, preds_ph_gated, note="Post-hoc val-only candidate (no re-train)")

    # Đánh giá đối chứng Có vs Không Physics-Informed Feature-Constrained Loss (nếu đã train bản BCE-only)
    no_phys_dir = os.path.join(project_root, "artifacts", "ablation_no_phys_ckpts")
    no_phys_ckpts = [os.path.join(no_phys_dir, ckpt) for _, ckpt, _ in specs]
    if all(os.path.isfile(p) for p in no_phys_ckpts):
        ctrl_logits_map: Dict[str, np.ndarray] = {}
        for k, ckpt, fn in specs:
            m_c = fn().to(device)
            m_c.load_state_dict(torch.load(os.path.join(no_phys_dir, ckpt), map_location=device, weights_only=True), strict=False)
            m_c.eval()
            c_chunks = []
            with torch.no_grad():
                for i in range(0, len(X_t), 256):
                    c_chunks.append(m_c(X_t[i:i + 256]).float().cpu().numpy())
            ctrl_logits_map[k] = np.concatenate(c_chunks, axis=0)
            del m_c
        probs_ctrl_raw = _apply_temps(ctrl_logits_map, {"resnet": 1.0, "transformer": 1.0, "mamba": 1.0, "kan": 1.0})
        ens_ctrl_raw, _ = _entropy_weights(probs_ctrl_raw, base_4)
        _add_ablation(
            "4-Agent Entropy (BCE-Only, WITHOUT Physics-Informed Loss, raw th=0.50)",
            ens_ctrl_raw,
            _threshold_matrix(ens_ctrl_raw, base_th=0.50),
            note="Trained from scratch on same clean train split (BCE-only control)",
        )
    else:
        ablation_rows.append({
            "config": "With vs Without Physics-Informed Feature-Constrained Loss",
            "n_samples": len(items),
            "full_match_pct": None,
            "full_match_ci95_lo": None,
            "full_match_ci95_hi": None,
            "sample_jaccard_pct": None,
            "macro_f1_pct": None,
            "micro_f1_pct": None,
            "precision_micro_pct": None,
            "recall_micro_pct": None,
            "brier_score": None,
            "ece_score": None,
            "note": "SKIPPED (no BCE-only control checkpoints found)",
        })

    # Tách riêng kết quả trên tập con real_field, benchmark_digitized, physics_calibrated_synthetic
    m_real = compute_comprehensive_pta_metrics(Y_true[real_mask], preds_ent_gated[real_mask], probs_ent_gated[real_mask], n_boot=500, seed=42)
    m_bench = compute_comprehensive_pta_metrics(Y_true[bench_mask], preds_ent_gated[bench_mask], probs_ent_gated[bench_mask], n_boot=500, seed=42)
    m_syn = compute_comprehensive_pta_metrics(Y_true[syn_mask], preds_ent_gated[syn_mask], probs_ent_gated[syn_mask], n_boot=500, seed=42)

    # Đối chiếu sai số k·h Trước vs Sau nâng cấp quy đổi đơn vị & tìm bình nguyên IARF
    kh_err_before_all, kh_err_after_all = [], []
    kh_err_before_petro, kh_err_after_petro = [], []
    kh_err_before_syn, kh_err_after_syn = [], []
    FT_PER_M = 3.280839895013123

    for i, it in enumerate(items):
        if it["kh_gt_catalog"] is None or not it["deck"]:
            continue
        det_regs = [FLOW_REGIMES[c] for c in range(len(FLOW_REGIMES)) if preds_ent_gated[i, c] == 1]
        kh_old_est = _legacy_kh_estimate(it["dt_clean"], it["dp_clean"], it["bourdet_proc"], it["deck"])
        p_new = estimate_reservoir_parameters(
            it["dt_clean"], it["dp_clean"], it["bourdet_proc"], det_regs,
            q_bpd=it["deck"].get("q_bpd", 1000.0),
            B_rb_stb=it["deck"].get("B_rb_stb", 1.25),
            mu_cp=it["deck"].get("mu_cp", 1.5),
            h_ft=it["deck"].get("h_ft", 50.0),
            phi=it["deck"].get("phi", 0.18),
            ct_psi_inv=it["deck"].get("ct_psi_inv", 1.2e-5),
            rw_ft=it["deck"].get("rw_ft", 0.354),
            unit_system=it["unit_sys"],
            bourdet_raw=it["bourdet_raw"],
        )
        kh_new_est = float(p_new["kh"])
        # Với Petrobras Metric, cột kh_md_ft cũ trong catalog = k[mD] * h[m]; chuẩn hóa về mD.ft để so đúng đơn vị!
        kh_gt_field = it["kh_gt_catalog"] * FT_PER_M if it["unit_sys"] == "Petrobras_Metric" else it["kh_gt_catalog"]
        e_old = min(100.0, abs(kh_old_est - it["kh_gt_catalog"]) / max(it["kh_gt_catalog"], 1e-6) * 100.0)
        e_new_uncap = abs(kh_new_est - kh_gt_field) / max(kh_gt_field, 1e-6) * 100.0
        e_new = min(100.0, e_new_uncap)
        kh_err_before_all.append(e_old)
        kh_err_after_all.append(e_new)
        if it["unit_sys"] == "Petrobras_Metric":
            kh_err_before_petro.append(e_old)
            kh_err_after_petro.append(e_new)
        else:
            kh_err_before_syn.append(e_old)
            kh_err_after_syn.append(e_new)

    kh_comparison = {
        "evaluated_wells_with_deck": len(kh_err_before_all),
        "all_mean_rel_err_before_pct_capped100": round(float(np.mean(kh_err_before_all)), 3) if kh_err_before_all else None,
        "all_mean_rel_err_after_pct_capped100": round(float(np.mean(kh_err_after_all)), 3) if kh_err_after_all else None,
        "all_median_rel_err_after_pct": round(float(np.median(kh_err_after_all)), 3) if kh_err_after_all else None,
        "petrobras_metric_n": len(kh_err_before_petro),
        "petrobras_mean_rel_err_before_pct": round(float(np.mean(kh_err_before_petro)), 3) if kh_err_before_petro else None,
        "petrobras_mean_rel_err_after_pct": round(float(np.mean(kh_err_after_petro)), 3) if kh_err_after_petro else None,
        "petrobras_median_rel_err_after_pct": round(float(np.median(kh_err_after_petro)), 3) if kh_err_after_petro else None,
        "synthetic_field_n": len(kh_err_before_syn),
        "synthetic_mean_rel_err_before_pct": round(float(np.mean(kh_err_before_syn)), 3) if kh_err_before_syn else None,
        "synthetic_mean_rel_err_after_pct": round(float(np.mean(kh_err_after_syn)), 3) if kh_err_after_syn else None,
        "synthetic_median_rel_err_after_pct": round(float(np.median(kh_err_after_syn)), 3) if kh_err_after_syn else None,
    }

    onnx_parity = _check_onnx_parity(project_root)

    os.makedirs(os.path.join(project_root, "artifacts"), exist_ok=True)
    # Xuất ablation_table.csv
    abl_csv = os.path.join(project_root, "artifacts", "ablation_table.csv")
    with open(abl_csv, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=list(ablation_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ablation_rows)

    # Xuất confusion_per_class.csv (8 lớp trên locked_blind_test với cấu hình active v4_calibration + Physics Gate)
    conf_csv = os.path.join(project_root, "artifacts", "confusion_per_class.csv")
    with open(conf_csv, "w", newline="", encoding="utf-8") as cf:
        fieldnames = ["regime", "support_pos", "support_neg", "tp", "fp", "tn", "fn", "precision_pct", "recall_pct", "f1_pct", "brier_score"]
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()
        for r in FLOW_REGIMES:
            row = {"regime": r, **m_all_v4["per_class"][r]}
            writer.writerow(row)

    results = {
        "evaluated_at": datetime.now().isoformat(),
        "inference_only": False,
        "trained_locally_on_clean_split": True,
        "device": str(device),
        "locked_test_manifest_sha256": locked["manifest_sha256"],
        "total_unique_files_evaluated": len(items),
        "active_model_weights": [
            "data/best_resnet1d.pth",
            "data/best_transformer.pth",
            "data/best_mamba1d.pth",
            "data/best_wavelet_kan1d.pth",
        ],
        "active_calibration_used": "data/v4_calibration.json",
        "overall_locked_blind_test_v4_cal_gated": m_all_v4,
        "real_field_subset_locked_blind_test": m_real,
        "benchmark_digitized_subset": m_bench,
        "physics_calibrated_synthetic_subset": m_syn,
        "val_only_posthoc_candidate_metrics": m_posthoc,
        "kh_error_before_vs_after": kh_comparison,
        "onnx_parity": onnx_parity,
        "ablation_rows": ablation_rows,
        "elapsed_seconds": round(time.perf_counter() - t0_all, 2),
        "external_saphir_status": "PENDING_USER_EXTERNAL_DATA",
    }
    res_json = os.path.join(project_root, "artifacts", "blind_test_results.json")
    with open(res_json, "w", encoding="utf-8") as jf:
        json.dump(results, jf, indent=2, ensure_ascii=False)

    # Đồng bộ bản sao kiểm chứng sang thư mục verification/
    import shutil
    verif_dir = os.path.join(project_root, "verification")
    os.makedirs(verif_dir, exist_ok=True)
    for src_f in (abl_csv, conf_csv, res_json):
        shutil.copy2(src_f, os.path.join(verif_dir, os.path.basename(src_f)))

    print(f"[ABLATION & BLIND TEST DONE] in {results['elapsed_seconds']}s")
    print(f"  Overall (n={m_all_v4['total_unique_files']}): Full Match={m_all_v4['full_match_pct']}% {m_all_v4['full_match_wilson_ci95_pct']} | Jaccard={m_all_v4['sample_jaccard_pct']}% | Macro-F1={m_all_v4['macro_f1_pct']}% | Micro-F1={m_all_v4['micro_f1_pct']}% | Brier={m_all_v4['brier_score']} | ECE={m_all_v4['ece_score']}")
    print(f"  Real field subset (n={m_real['total_unique_files']}): Full Match={m_real['full_match_pct']}% | Jaccard={m_real['sample_jaccard_pct']}% | Macro-F1={m_real['macro_f1_pct']}%")
    print(f"  kh error Before->After: ALL {kh_comparison['all_mean_rel_err_before_pct_capped100']}% -> {kh_comparison['all_mean_rel_err_after_pct_capped100']}% (median {kh_comparison['all_median_rel_err_after_pct']}%) | Petrobras {kh_comparison['petrobras_mean_rel_err_before_pct']}% -> {kh_comparison['petrobras_mean_rel_err_after_pct']}% (median {kh_comparison['petrobras_median_rel_err_after_pct']}%)")
    return results


if __name__ == "__main__":
    run_ablation_and_blind_test()
