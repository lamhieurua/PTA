"""
Local GPU Training Pipeline (RTX 4060 CUDA FP16 AMP) for PTA FlowRegime Studio.
Trains ALL non-Gemma neural models cleanly from scratch on the audited zero-leakage split:
  1. 4 Production Multi-Agent models (PhysicsInformedFeatureConstrainedLoss, use_asymmetric_boost=False)
     -> data/best_{resnet1d,transformer,mamba1d,wavelet_kan1d}.pth
  2. 4 Ablation Control models (BCEWithLogitsLoss only, NO slope/causality physics penalties)
     -> artifacts/ablation_no_phys_ckpts/best_{resnet1d,transformer,mamba1d,wavelet_kan1d}.pth
  3. Val-only Temperature Scaling & Post-Gate Per-Class Threshold Calibration
     -> data/v4_calibration.json (& data/v4_calibration_val_posthoc.json)
  4. Phase 2 Multi-Head HierarchicalPTANet v5 (5,400 analytical curves)
     -> data/best_hierarchical_pta_v5.pth & data/hierarchical_meta_v5.json
  5. Re-export all 8 ONNX models (FP32 + INT8) matching the newly trained checkpoints
     -> data/onnx/*.onnx

Strictly excludes Gemma 4 and NEVER loads or reads `locked_blind_test` samples during training.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.models.hierarchical_pta_net import HierarchicalPTANet
from core.physics.pta_analytical_models import BOUNDARY_MODELS, RESERVOIR_MODELS, WELL_MODELS
from core.pipeline.synthetic_hierarchy_generator import generate_hierarchical_sample
from src.agents.coordinator_agent import PTACoordinatorAgent
from src.data.generator import FLOW_REGIMES
from src.data.preprocessor import extract_dual_welltest_curves, log_resample_curve, minmax_scale_log_features
from src.models.cnn1d import DeepSEResNet1D
from src.models.mamba1d import MambaSSM1D
from src.models.onnx_exporter import export_all_trained_models
from src.models.pinn_loss import PhysicsInformedFeatureConstrainedLoss
from src.models.transformer import DeepCrossAttentionTransformer1D
from src.models.wavelet_kan import WaveletKAN1D


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_fast_val_metrics(y_true: np.ndarray, probs: np.ndarray, th: float = 0.50) -> Dict[str, float]:
    yt = (y_true >= 0.5).astype(np.int32)
    yp = (probs >= th).astype(np.int32)
    full_match = float(np.mean(np.all(yt == yp, axis=1))) * 100.0
    f1_list = []
    for c in range(yt.shape[1]):
        tp = int(np.sum((yt[:, c] == 1) & (yp[:, c] == 1)))
        fp = int(np.sum((yt[:, c] == 0) & (yp[:, c] == 1)))
        fn = int(np.sum((yt[:, c] == 1) & (yp[:, c] == 0)))
        denom = 2 * tp + fp + fn
        f1_list.append((2.0 * tp / denom * 100.0) if denom > 0 else 100.0)
    macro_f1 = float(np.mean(f1_list))
    brier = float(np.mean((probs - yt) ** 2))
    return {
        "full_match_pct": round(full_match, 3),
        "macro_f1_pct": round(macro_f1, 3),
        "brier_score": round(brier, 5),
    }


def _prep_one_sample(row_dict: Dict[str, Any]):
    fp = os.path.join(PROJECT_ROOT, str(row_dict["filepath"]))
    dual = extract_dual_welltest_curves(fp, L_factor=0.25)
    if dual is None or len(dual["dt_clean"]) < 3:
        return None
    t_g, dp_r, der_r = log_resample_curve(dual["dt_clean"], dual["dp_clean"], dual["bourdet_processed"], target_points=128)
    arr = np.zeros((1, 2, 128), dtype=np.float32)
    arr[0, 0, :] = dp_r
    arr[0, 1, :] = der_r
    x_sc = minmax_scale_log_features(arr)[0].astype(np.float32)

    y = np.zeros(len(FLOW_REGIMES), dtype=np.float32)
    for tok in str(row_dict["regimes_multilabel"]).split("|"):
        ts = tok.strip()
        if ts in FLOW_REGIMES:
            y[FLOW_REGIMES.index(ts)] = 1.0

    return {
        "x": x_sc,
        "y": y,
        "t_grid": t_g,
        "dp_res": dp_r,
        "der_res": der_r,
        "is_nonpos": dual["is_nonpositive_deriv"],
        "phase_hump": bool(dual["phase_redistribution_detected"]),
    }


def _load_clean_train_val(project_root: str) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]], np.ndarray, np.ndarray]:
    manifest_csv = os.path.join(project_root, "data", "data_manifest_audited.csv")
    locked_json = os.path.join(project_root, "splits", "locked_test_manifest.json")

    df = pd.read_csv(manifest_csv)
    with open(locked_json, "r", encoding="utf-8") as f:
        locked = json.load(f)

    locked_sids = set(locked["locked_blind_test_sample_ids"])
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_test_meta = df[df["sample_id"].isin(locked_sids)]

    # Strict Zero-Leakage assertions on sample_id and well_id (never loads blind test curve files!)
    tr_s, va_s, te_s = set(df_train["sample_id"]), set(df_val["sample_id"]), set(df_test_meta["sample_id"])
    tr_w, va_w, te_w = set(df_train["well_id"]), set(df_val["well_id"]), set(df_test_meta["well_id"])
    assert len(tr_s & va_s) == 0 and len(tr_s & te_s) == 0 and len(va_s & te_s) == 0, "sample_id overlap detected!"
    assert len(tr_w & va_w) == 0 and len(tr_w & te_w) == 0 and len(va_w & te_w) == 0, "well_id overlap detected!"
    print(
        f"[SPLIT CHECK OK] train={len(df_train)}, val={len(df_val)}, locked_test={len(df_test_meta)} "
        "(overlap=0 on sample_id & well_id; locked_blind_test files NOT read)",
        flush=True,
    )

    t0 = time.perf_counter()
    train_items, val_items = [], []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for res in pool.map(_prep_one_sample, df_train.to_dict(orient="records")):
            if res is not None:
                train_items.append(res)
        for res in pool.map(_prep_one_sample, df_val.to_dict(orient="records")):
            if res is not None:
                val_items.append(res)

    X_train = np.asarray([it["x"] for it in train_items], dtype=np.float32)
    Y_train = np.asarray([it["y"] for it in train_items], dtype=np.float32)
    X_val = np.asarray([it["x"] for it in val_items], dtype=np.float32)
    Y_val = np.asarray([it["y"] for it in val_items], dtype=np.float32)
    print(
        f"[PREPROC DONE] X_train={X_train.shape} | X_val={X_val.shape} | elapsed={time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return X_train, Y_train, val_items, X_val, Y_val


def _augment_batch(xb: torch.Tensor) -> torch.Tensor:
    """Light train-only augmentation: Gaussian jitter sigma=0.010 clamped to [0,1] + shared scale ±0.02."""
    mask = (torch.rand((xb.shape[0], 1, 1), device=xb.device) < 0.50).to(xb.dtype)
    noise = torch.randn_like(xb) * 0.010
    scale = 1.0 + (torch.rand((xb.shape[0], 1, 1), device=xb.device) * 2.0 - 1.0) * 0.02
    x_aug = torch.clamp(xb * scale + noise, 0.0, 1.0)
    return torch.where(mask > 0.5, x_aug, xb)


def _train_single_model(
    key: str,
    save_path: str,
    builder_fn: Callable[[], nn.Module],
    lr: float,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    device: torch.device,
    use_physics_loss: bool,
    epochs: int = 45,
    batch_size: int = 128,
    seed: int = 42,
) -> Dict[str, Any]:
    _seed_everything(seed)
    use_amp = (device.type == "cuda")
    model = builder_fn().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if use_physics_loss:
        criterion = PhysicsInformedFeatureConstrainedLoss(
            bce_weight=1.0,
            slope_weight=0.08,
            causality_weight=0.04,
            use_asymmetric_boost=False,
        )
    else:
        criterion = nn.BCEWithLogitsLoss()

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(Y_train)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=use_amp,
    )
    X_val_t = torch.tensor(X_val, device=device)

    best_score = -1e9
    best_metrics: Dict[str, float] = {}
    best_epoch = 0
    history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss_sum = 0.0
        n_seen = 0
        for xb_cpu, yb_cpu in train_loader:
            xb = xb_cpu.to(device, non_blocking=True)
            yb = yb_cpu.to(device, non_blocking=True)
            xb = _augment_batch(xb)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                if use_physics_loss:
                    loss, _ = criterion(logits, yb, x_curves=xb)
                else:
                    loss = criterion(logits, yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in {key} (phys={use_physics_loss}) at epoch {ep}: {loss}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
            scaler.step(optimizer)
            scaler.update()
            ep_loss_sum += float(loss.item()) * xb.shape[0]
            n_seen += xb.shape[0]
        scheduler.step()

        model.eval()
        val_chunks = []
        with torch.no_grad():
            for i in range(0, len(X_val_t), 256):
                xv = X_val_t[i:i + 256]
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    lg = model(xv)
                val_chunks.append(lg.float().cpu().numpy())
        val_logits = np.concatenate(val_chunks, axis=0)
        val_probs = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -30.0, 30.0)))
        vm = _compute_fast_val_metrics(Y_val, val_probs, th=0.50)
        score = 0.55 * (vm["full_match_pct"] / 100.0) + 0.35 * (vm["macro_f1_pct"] / 100.0) - 0.10 * vm["brier_score"]
        train_loss = ep_loss_sum / max(n_seen, 1)

        if score > best_score:
            best_score = score
            best_metrics = vm
            best_epoch = ep
            torch.save(model.state_dict(), save_path)

        if ep == 1 or ep % 10 == 0 or ep == epochs:
            history.append({"epoch": ep, "train_loss": round(train_loss, 5), **vm})
            print(
                f"  [{key}|phys={use_physics_loss}] Ep {ep:02d}/{epochs} | loss={train_loss:.4f} | "
                f"FM={vm['full_match_pct']:.2f}% F1={vm['macro_f1_pct']:.2f}% Brier={vm['brier_score']:.5f} "
                f"(best@{best_epoch}: {best_metrics['full_match_pct']:.2f}%) | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    del model, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model_key": key,
        "use_physics_loss": use_physics_loss,
        "save_path": save_path,
        "best_epoch": best_epoch,
        "best_val_score": round(best_score, 5),
        "best_val_metrics": best_metrics,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "history_samples": history,
    }


def _entropy_ensemble(probs_map: Dict[str, np.ndarray], base_w: Dict[str, float], beta: float = 1.5) -> np.ndarray:
    n = next(iter(probs_map.values())).shape[0]
    w_sum = np.zeros((n, 1), dtype=np.float64)
    ens = np.zeros_like(next(iter(probs_map.values())), dtype=np.float64)
    for k, bw in base_w.items():
        p = np.clip(probs_map[k], 1e-6, 1.0 - 1e-6)
        h = -np.mean(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p), axis=1, keepdims=True)
        wk = bw * np.exp(-beta * h)
        ens += wk * p
        w_sum += wk
    return ens / np.maximum(w_sum, 1e-12)


def _calibrate_on_val(
    specs: List[Tuple[str, str, Callable[[], nn.Module], float]],
    val_items: List[Dict[str, Any]],
    X_val: np.ndarray,
    Y_val: np.ndarray,
    device: torch.device,
    data_dir: str,
) -> Dict[str, Any]:
    print("\n=== [CALIBRATION] Hiệu chuẩn Temperature & Ngưỡng hậu cổng trên VAL (1,519 giếng) ===", flush=True)
    base_w = {"resnet": 0.30, "transformer": 0.35, "mamba": 0.20, "kan": 0.15}
    X_val_t = torch.tensor(X_val, device=device)
    logits_map: Dict[str, np.ndarray] = {}
    for k, ckpt_name, fn, _lr in specs:
        m = fn().to(device)
        m.load_state_dict(torch.load(os.path.join(data_dir, ckpt_name), map_location=device, weights_only=True), strict=True)
        m.eval()
        chunks = []
        with torch.no_grad():
            for i in range(0, len(X_val_t), 256):
                chunks.append(m(X_val_t[i:i + 256]).float().cpu().numpy())
        logits_map[k] = np.concatenate(chunks, axis=0)
        del m

    # Temperature scaling grid [0.50, 2.00] (61 points) minimizing NLL on val
    temp_grid = np.linspace(0.50, 2.00, 61)
    temps: Dict[str, float] = {}
    probs_cal: Dict[str, np.ndarray] = {}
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
        probs_cal[k] = 1.0 / (1.0 + np.exp(-np.clip(lg / best_t, -30.0, 30.0)))

    ens_val = _entropy_ensemble(probs_cal, base_w, beta=1.5)
    pre_050 = _compute_fast_val_metrics(Y_val, ens_val, th=0.50)

    # Optimize per-class thresholds on val (pre-gate probabilities first, then validate post-gate)
    th_grid = np.linspace(0.30, 0.72, 43)
    cls_th: Dict[str, float] = {}
    for ci, rname in enumerate(FLOW_REGIMES):
        yt = (Y_val[:, ci] >= 0.5)
        grid_use = np.linspace(0.35, 0.50, 16) if rname in ("WBS", "IARF") else th_grid
        best_th, best_obj = 0.50, -1.0
        for th in grid_use:
            yp = (ens_val[:, ci] >= th)
            tp = int(np.sum(yt & yp))
            fp = int(np.sum((~yt) & yp))
            fn = int(np.sum(yt & (~yp)))
            f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
            acc = float(np.mean(yt == yp))
            obj = 0.60 * f1 + 0.40 * acc
            if obj > best_obj + 1e-7:
                best_obj = obj
                best_th = float(round(float(th), 4))
        cls_th[rname] = best_th

    # Evaluate post-gate on val with optimized thresholds vs uniform 0.50
    def _eval_post_gate(th_map: Dict[str, float]) -> Dict[str, float]:
        p_out = np.zeros_like(ens_val)
        y_out = np.zeros_like(Y_val, dtype=np.int32)
        for i, it in enumerate(val_items):
            p_d = {FLOW_REGIMES[c]: float(ens_val[i, c]) for c in range(len(FLOW_REGIMES))}
            gated_d, eff_th = PTACoordinatorAgent.apply_v4_physics_regime_gate(
                p_d, it["t_grid"], it["der_res"], base_threshold=0.50, class_thresholds=th_map,
                dp_curve=it["dp_res"], nonpositive_deriv_mask=it["is_nonpos"], phase_redistribution_detected=it["phase_hump"],
            )
            for c, r in enumerate(FLOW_REGIMES):
                p_out[i, c] = gated_d[r]
                y_out[i, c] = 1 if gated_d[r] >= eff_th[r] else 0
        fm = float(np.mean(np.all((Y_val >= 0.5).astype(np.int32) == y_out, axis=1))) * 100.0
        f1s = []
        for c in range(len(FLOW_REGIMES)):
            yt_c = (Y_val[:, c] >= 0.5).astype(np.int32)
            tp = int(np.sum((yt_c == 1) & (y_out[:, c] == 1)))
            fp = int(np.sum((yt_c == 0) & (y_out[:, c] == 1)))
            fn = int(np.sum((yt_c == 1) & (y_out[:, c] == 0)))
            d = 2 * tp + fp + fn
            f1s.append((2.0 * tp / d * 100.0) if d > 0 else 100.0)
        return {
            "full_match_pct": round(fm, 3),
            "macro_f1_pct": round(float(np.mean(f1s)), 3),
            "brier_score": round(float(np.mean((p_out - Y_val) ** 2)), 5),
        }

    # Refine thresholds post-gate via coordinate search on val
    best_th_map = dict(cls_th)
    best_post = _eval_post_gate(best_th_map)
    post_050 = _eval_post_gate({r: 0.50 for r in FLOW_REGIMES})
    for _pass in range(2):
        for rname in FLOW_REGIMES:
            grid_use = np.linspace(0.35, 0.50, 7) if rname in ("WBS", "IARF") else np.linspace(0.32, 0.70, 20)
            cur_obj = 0.55 * best_post["full_match_pct"] + 0.45 * best_post["macro_f1_pct"]
            for th in grid_use:
                cand = dict(best_th_map)
                cand[rname] = float(round(float(th), 4))
                cm = _eval_post_gate(cand)
                obj = 0.55 * cm["full_match_pct"] + 0.45 * cm["macro_f1_pct"]
                if obj > cur_obj + 1e-4:
                    cur_obj = obj
                    best_post = cm
                    best_th_map = cand

    if (best_post["full_match_pct"] + best_post["macro_f1_pct"]) < (post_050["full_match_pct"] + post_050["macro_f1_pct"]):
        best_th_map = {r: 0.50 for r in FLOW_REGIMES}
        best_post = post_050

    calib_payload = {
        "version": "v4.2_Local_RTX4060_Clean_Audited",
        "created_at": datetime.now().isoformat(),
        "fitted_on": f"{len(X_val)}_validation_wells_seed42_zero_blind_leakage",
        "temperatures": temps,
        "class_thresholds": best_th_map,
        "val_summary": {
            "pre_gate_th050": pre_050,
            "post_gate_th050": post_050,
            "post_gate_calibrated": best_post,
        },
    }
    calib_p = os.path.join(data_dir, "v4_calibration.json")
    posthoc_p = os.path.join(data_dir, "v4_calibration_val_posthoc.json")
    with open(calib_p, "w", encoding="utf-8") as f:
        json.dump(calib_payload, f, indent=2, ensure_ascii=False)
    shutil.copy2(calib_p, posthoc_p)
    print(f"  Temperatures: {temps}")
    print(f"  Thresholds:   {best_th_map}")
    print(f"  Val pre-gate@0.50={pre_050} | post-gate@0.50={post_050} | post-gate cal={best_post}", flush=True)
    return calib_payload


def _gen_hier_chunk(args_tuple):
    seeds, num_points, t_min, t_max = args_tuple
    t_D = np.logspace(np.log10(t_min), np.log10(t_max), num_points)
    xs, yw, yr, yb, y8 = [], [], [], [], []
    for sd in seeds:
        p_d, dp_d, lbl = generate_hierarchical_sample(t_D, seed=int(sd))
        xs.append(np.stack([p_d, dp_d], axis=0))
        yw.append(lbl["well_class"])
        yr.append(lbl["reservoir_class"])
        yb.append(lbl["boundary_class"])
        y8.append(lbl["regimes_8"])
    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(yw, dtype=np.int64),
        np.asarray(yr, dtype=np.int64),
        np.asarray(yb, dtype=np.int64),
        np.asarray(y8, dtype=np.float32),
    )


def _train_hierarchical_v5(device: torch.device, data_dir: str, num_samples: int = 5400, epochs: int = 40) -> Dict[str, Any]:
    print(f"\n=== [HIERARCHICAL v5] Sinh {num_samples} đường cong & huấn luyện HierarchicalPTANet ===", flush=True)
    t0 = time.perf_counter()
    seed = 2026
    num_points = 128
    workers = min(10, max(2, (os.cpu_count() or 4) - 2))
    all_seeds = [seed + i for i in range(num_samples)]
    chunks = [all_seeds[i::workers] for i in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_gen_hier_chunk, [(ch, num_points, 1e-1, 1e8) for ch in chunks]))

    X_raw = np.concatenate([p[0] for p in parts], axis=0)
    y_well = np.concatenate([p[1] for p in parts], axis=0)
    y_res = np.concatenate([p[2] for p in parts], axis=0)
    y_bnd = np.concatenate([p[3] for p in parts], axis=0)
    y_reg8 = np.concatenate([p[4] for p in parts], axis=0)
    gen_sec = time.perf_counter() - t0
    print(f"  Generated {X_raw.shape} in {gen_sec:.1f}s using {workers} workers", flush=True)

    # Split 75% train / 15% val / 10% test BEFORE computing normalization stats (zero leakage)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_samples)
    n_tr = int(0.75 * num_samples)
    n_va = int(0.15 * num_samples)
    idx_tr, idx_va, idx_te = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]

    X_log = np.log10(np.clip(X_raw, 1e-8, 1e12)).astype(np.float32)
    X_mean = X_log[idx_tr].mean(axis=(0, 2), keepdims=True).astype(np.float32)
    X_std = (X_log[idx_tr].std(axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32)
    X_norm = (X_log - X_mean) / X_std

    def _loader(idxs, bs, shuf):
        ds = TensorDataset(
            torch.tensor(X_norm[idxs]),
            torch.tensor(y_well[idxs]),
            torch.tensor(y_res[idxs]),
            torch.tensor(y_bnd[idxs]),
            torch.tensor(y_reg8[idxs]),
        )
        return DataLoader(ds, batch_size=bs, shuffle=shuf)

    tr_loader = _loader(idx_tr, 64, True)
    va_loader = _loader(idx_va, 128, False)
    te_loader = _loader(idx_te, 128, False)

    _seed_everything(seed)
    use_amp = (device.type == "cuda")
    model = HierarchicalPTANet(len(WELL_MODELS), len(RESERVOIR_MODELS), len(BOUNDARY_MODELS), n_reg8=8).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    ce = nn.CrossEntropyLoss()
    bce = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = os.path.join(data_dir, "best_hierarchical_pta_v5.pth")
    meta_path = os.path.join(data_dir, "hierarchical_meta_v5.json")
    best_score = -1.0
    t_tr = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, yw, yr, yb, y8 in tr_loader:
            xb, yw, yr, yb, y8 = xb.to(device), yw.to(device), yr.to(device), yb.to(device), y8.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                lw, lr_, lb, l8 = model(xb)
                loss = ce(lw, yw) + ce(lr_, yr) + 1.35 * ce(lb, yb) + 0.80 * bce(l8, y8)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += float(loss.item()) * len(xb)
        scheduler.step()

        model.eval()
        cw = cr = cb = n_tot = 0
        with torch.no_grad():
            for xb, yw, yr, yb, _y8 in va_loader:
                xb, yw, yr, yb = xb.to(device), yw.to(device), yr.to(device), yb.to(device)
                lw, lr_, lb, _ = model(xb)
                cw += int((lw.argmax(1) == yw).sum().item())
                cr += int((lr_.argmax(1) == yr).sum().item())
                cb += int((lb.argmax(1) == yb).sum().item())
                n_tot += len(xb)
        aw, ar, ab = cw / n_tot, cr / n_tot, cb / n_tot
        score = (aw + ar + ab) / 3.0
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "X_mean": X_mean,
                    "X_std": X_std,
                    "well_classes": list(WELL_MODELS),
                    "reservoir_classes": list(RESERVOIR_MODELS),
                    "boundary_classes": list(BOUNDARY_MODELS),
                    "best_val_mean_acc": float(best_score),
                },
                ckpt_path,
            )
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(
                f"  [Hier-v5] Ep {ep:02d}/{epochs} | loss={tr_loss/len(idx_tr):.4f} | "
                f"Val W={aw:.3f} R={ar:.3f} B={ab:.3f} Mean={score:.3f} (best={best_score:.3f})",
                flush=True,
            )

    # Evaluate held-out test split (10% = 540 analytical curves)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    pw, pr, pb, tw, tr, tb, p8, t8 = [], [], [], [], [], [], [], []
    with torch.no_grad():
        for xb, yw, yr, yb, y8 in te_loader:
            lw, lr_, lb, l8 = model(xb.to(device))
            pw.extend(lw.argmax(1).cpu().numpy().tolist())
            pr.extend(lr_.argmax(1).cpu().numpy().tolist())
            pb.extend(lb.argmax(1).cpu().numpy().tolist())
            tw.extend(yw.numpy().tolist())
            tr.extend(yr.numpy().tolist())
            tb.extend(yb.numpy().tolist())
            p8.append((torch.sigmoid(l8).cpu().numpy() >= 0.5).astype(np.int32))
            t8.append(y8.numpy().astype(np.int32))
    p8_arr = np.concatenate(p8, axis=0)
    t8_arr = np.concatenate(t8, axis=0)

    test_metrics = {
        "n_test": int(len(idx_te)),
        "well_acc_pct": round(float(accuracy_score(tw, pw)) * 100.0, 2),
        "well_macro_f1_pct": round(float(f1_score(tw, pw, average="macro", zero_division=0)) * 100.0, 2),
        "reservoir_acc_pct": round(float(accuracy_score(tr, pr)) * 100.0, 2),
        "reservoir_macro_f1_pct": round(float(f1_score(tr, pr, average="macro", zero_division=0)) * 100.0, 2),
        "boundary_acc_pct": round(float(accuracy_score(tb, pb)) * 100.0, 2),
        "boundary_macro_f1_pct": round(float(f1_score(tb, pb, average="macro", zero_division=0)) * 100.0, 2),
        "regimes8_full_match_pct": round(float(np.mean(np.all(p8_arr == t8_arr, axis=1))) * 100.0, 2),
    }
    meta = {
        "version": "v5_hierarchical_local_rtx4060",
        "trained_at": datetime.now().isoformat(),
        "well_classes": list(WELL_MODELS),
        "reservoir_classes": list(RESERVOIR_MODELS),
        "boundary_classes": list(BOUNDARY_MODELS),
        "num_samples": num_samples,
        "num_points": num_points,
        "split_sizes": {"train": int(len(idx_tr)), "val": int(len(idx_va)), "test": int(len(idx_te))},
        "best_val_mean_acc": round(float(best_score), 5),
        "test_metrics": test_metrics,
        "gen_elapsed_sec": round(gen_sec, 2),
        "train_elapsed_sec": round(time.perf_counter() - t_tr, 2),
    }
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2, ensure_ascii=False)
    print(f"  [HIER v5 TEST] {test_metrics}", flush=True)
    return meta


def main() -> int:
    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 76)
    print(f"LOCAL GPU TRAINING PIPELINE (NON-GEMMA) — Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    print("=" * 76, flush=True)

    data_dir = os.path.join(PROJECT_ROOT, "data")
    abl_dir = os.path.join(PROJECT_ROOT, "artifacts", "ablation_no_phys_ckpts")
    os.makedirs(abl_dir, exist_ok=True)

    X_train, Y_train, val_items, X_val, Y_val = _load_clean_train_val(PROJECT_ROOT)

    specs: List[Tuple[str, str, Callable[[], nn.Module], float]] = [
        ("resnet", "best_resnet1d.pth", lambda: DeepSEResNet1D(2, 8, 64, 0.20), 6e-4),
        ("transformer", "best_transformer.pth", lambda: DeepCrossAttentionTransformer1D(2, 128, 8, 128, 8, 6), 4e-4),
        ("mamba", "best_mamba1d.pth", lambda: MambaSSM1D(2, 128, 8, 128, 16, 4, 0.12), 6e-4),
        ("kan", "best_wavelet_kan1d.pth", lambda: WaveletKAN1D(2, 128, 8, 64, "hybrid"), 1e-3),
    ]

    print("\n=== [STAGE 1/4] Huấn luyện 4 Tác tử Chính (Physics-Informed Feature-Constrained Loss) ===", flush=True)
    prod_runs = []
    for key, ckpt_name, fn, lr in specs:
        res = _train_single_model(
            key=key,
            save_path=os.path.join(data_dir, ckpt_name),
            builder_fn=fn,
            lr=lr,
            X_train=X_train,
            Y_train=Y_train,
            X_val=X_val,
            Y_val=Y_val,
            device=device,
            use_physics_loss=True,
            epochs=45,
            batch_size=128,
            seed=42,
        )
        prod_runs.append(res)

    print("\n=== [STAGE 2/4] Huấn luyện 4 Mô hình Đối chứng (BCE-Only, NO Physics Penalty) ===", flush=True)
    ctrl_runs = []
    for key, ckpt_name, fn, lr in specs:
        res = _train_single_model(
            key=key,
            save_path=os.path.join(abl_dir, ckpt_name),
            builder_fn=fn,
            lr=lr,
            X_train=X_train,
            Y_train=Y_train,
            X_val=X_val,
            Y_val=Y_val,
            device=device,
            use_physics_loss=False,
            epochs=45,
            batch_size=128,
            seed=42,
        )
        ctrl_runs.append(res)

    calib = _calibrate_on_val(specs, val_items, X_val, Y_val, device, data_dir)

    print("\n=== [STAGE 3/4] Huấn luyện HierarchicalPTANet v5 (Well x Reservoir x Boundary) ===", flush=True)
    hier_meta = _train_hierarchical_v5(device, data_dir, num_samples=5400, epochs=40)

    print("\n=== [STAGE 4/4] Xuất đồng bộ 8 mô hình ONNX (FP32 + INT8) ===", flush=True)
    onnx_res = export_all_trained_models(weights_dir=data_dir, output_dir=os.path.join(data_dir, "onnx"), device="cpu")
    print(f"  ONNX exported: {list(onnx_res.keys())}", flush=True)

    summary = {
        "completed_at": datetime.now().isoformat(),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "gemma4_trained": False,
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "locked_blind_test_touched": False,
        "production_runs": prod_runs,
        "ablation_bce_only_runs": ctrl_runs,
        "calibration": calib,
        "hierarchical_v5": hier_meta,
        "onnx_exported_models": list(onnx_res.keys()),
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
    }
    os.makedirs(os.path.join(PROJECT_ROOT, "artifacts"), exist_ok=True)
    out_sum = os.path.join(PROJECT_ROOT, "artifacts", "local_training_summary.json")
    with open(out_sum, "w", encoding="utf-8") as sf:
        json.dump(summary, sf, indent=2, ensure_ascii=False)
    print(f"\n[ALL LOCAL TRAINING DONE] Total elapsed: {summary['total_elapsed_sec']:.1f}s -> {out_sum}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
