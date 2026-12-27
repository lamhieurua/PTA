"""
Evaluation Metrics, Calibration & Statistical Uncertainty (95% CI) cho Phân loại Đa nhãn PTA.
Tách bạch tường minh:
- Full Match (Subset Accuracy — khớp chính xác toàn bộ tập nhãn)
- Sample-wise Jaccard (IoU trung bình theo mẫu)
- Macro / Micro / Per-class Precision, Recall, F1 cho đủ 8 chế độ dòng chảy
- Error decomposition (over-prediction, under-prediction, mixed) & Hamming loss
- Brier Score & Expected Calibration Error (ECE)
- Wilson score 95% CI cho tỷ lệ & Bootstrap 95% CI cho F1 / Jaccard
"""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    multilabel_confusion_matrix,
    precision_score,
    recall_score,
)

from src.data.generator import FLOW_REGIMES


def compute_multilabel_metrics(y_true, y_pred_logits, threshold=0.5):
    """
    Giữ nguyên chữ ký tương thích ngược cho bài toán Multi-Label từ logits.
    """
    logits_arr = np.asarray(y_pred_logits, dtype=np.float64)
    y_probs = 1.0 / (1.0 + np.exp(-np.clip(logits_arr, -30.0, 30.0)))
    y_pred = (y_probs >= threshold).astype(np.float32)

    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    micro_f1 = f1_score(y_true, y_pred, average='micro', zero_division=0)
    precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    exact_match_acc = accuracy_score(y_true, y_pred)
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)

    metrics = {
        'macro_f1': float(macro_f1),
        'micro_f1': float(micro_f1),
        'precision': float(precision),
        'recall': float(recall),
        'exact_match_acc': float(exact_match_acc),
        'per_class_f1': per_class_f1.tolist(),
    }
    return metrics, y_pred, y_probs


def compute_confusion_matrices(y_true, y_pred):
    """Tính ma trận nhầm lẫn đa nhãn (2x2 cho từng nhãn)."""
    return multilabel_confusion_matrix(y_true, y_pred)


def wilson_score_ci(successes: int, total: int, confidence: float = 0.95) -> Tuple[float, float]:
    """
    Tính khoảng tin cậy Wilson score (mặc định 95% CI, z = 1.959964) cho tỷ lệ nhị phân p = k / n.
    Trả về tuple (low, high) nằm trong [0.0, 1.0].
    """
    n = int(total)
    if n <= 0:
        return (0.0, 0.0)
    k = max(0, min(n, int(successes)))
    # Hỗ trợ chuẩn z cho 90%, 95%, 99% (dự phòng scipy nếu khác)
    if abs(confidence - 0.95) < 1e-6:
        z = 1.959963984540054
    elif abs(confidence - 0.99) < 1e-6:
        z = 2.5758293035489004
    elif abs(confidence - 0.90) < 1e-6:
        z = 1.6448536269514722
    else:
        from scipy.stats import norm
        z = float(norm.ppf(0.5 + confidence / 2.0))

    p_hat = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    margin = (z * np.sqrt((p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * n * n)))) / denom
    return (float(max(0.0, center - margin)), float(min(1.0, center + margin)))


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> Tuple[float, float]:
    """
    Tính khoảng tin cậy phi tham số percentile Bootstrap cho các chỉ số đa nhãn (F1, Jaccard...).
    """
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    n = len(yt)
    if n == 0 or n_boot <= 0:
        return (0.0, 0.0)
    if n == 1:
        v = float(metric_fn(yt, yp))
        return (v, v)

    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[b] = float(metric_fn(yt[idx], yp[idx]))

    alpha = (1.0 - confidence) / 2.0
    lo = float(np.quantile(vals, alpha))
    hi = float(np.quantile(vals, 1.0 - alpha))
    return (lo, hi)


def _sample_jaccard(yt: np.ndarray, yp: np.ndarray) -> float:
    yt_b = (yt >= 0.5)
    yp_b = (yp >= 0.5)
    inter = np.sum(yt_b & yp_b, axis=1)
    union = np.sum(yt_b | yp_b, axis=1)
    j = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    return float(np.mean(j))


def _macro_f1(yt: np.ndarray, yp: np.ndarray) -> float:
    return float(f1_score(yt, yp, average='macro', zero_division=0))


def _micro_f1(yt: np.ndarray, yp: np.ndarray) -> float:
    return float(f1_score(yt, yp, average='micro', zero_division=0))


def compute_brier_and_ece(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, float]:
    """Tính Brier Score và Expected Calibration Error (ECE) trên toàn bộ nhãn."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.clip(np.asarray(y_probs, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
    if len(yt) == 0:
        return {"brier_score": 0.0, "ece_score": 0.0}
    brier = float(np.mean((yp - yt) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = float(len(yt))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        if np.any(mask):
            acc = float(np.mean(yt[mask]))
            conf = float(np.mean(yp[mask]))
            ece += (float(np.sum(mask)) / n_total) * abs(acc - conf)
    return {
        "brier_score": round(brier, 5),
        "ece_score": round(float(ece), 5),
    }


def compute_comprehensive_pta_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: Optional[np.ndarray] = None,
    regime_names: Optional[List[str]] = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Tính bộ chỉ số kiểm định đa nhãn đầy đủ chuẩn xác, tách bạch hoàn toàn:
    - Full Match (Subset Accuracy) + Wilson 95% CI
    - Sample-wise Jaccard (IoU) + Bootstrap 95% CI
    - Macro / Micro / Per-class Precision, Recall, F1 + Bootstrap 95% CI
    - Phân rã lỗi đa nhãn (exact, over-predicted superset, under-predicted subset, mixed)
    - Hamming loss, Brier Score và ECE
    """
    yt = (np.asarray(y_true) >= 0.5).astype(np.int32)
    yp = (np.asarray(y_pred) >= 0.5).astype(np.int32)
    names = list(regime_names) if regime_names is not None else list(FLOW_REGIMES[: yt.shape[1]])
    n_samples, n_classes = yt.shape if yt.ndim == 2 else (0, len(names))

    if n_samples == 0:
        return {
            "total_unique_files": 0,
            "full_match_count": 0,
            "full_match_pct": 0.0,
            "full_match_wilson_ci95_pct": [0.0, 0.0],
            "sample_jaccard_pct": 0.0,
            "sample_jaccard_boot_ci95_pct": [0.0, 0.0],
            "macro_precision_pct": 0.0,
            "macro_recall_pct": 0.0,
            "macro_f1_pct": 0.0,
            "macro_f1_boot_ci95_pct": [0.0, 0.0],
            "micro_precision_pct": 0.0,
            "micro_recall_pct": 0.0,
            "micro_f1_pct": 0.0,
            "micro_f1_boot_ci95_pct": [0.0, 0.0],
            "hamming_loss": 0.0,
            "error_decomposition": {
                "exact_match_count": 0,
                "over_predicted_only_count": 0,
                "under_predicted_only_count": 0,
                "mixed_error_count": 0,
            },
            "brier_score": None,
            "ece_score": None,
            "per_class": {},
        }

    # Exact subset match (Full Match)
    row_exact = np.all(yt == yp, axis=1)
    full_match_count = int(np.sum(row_exact))
    full_match_pct = 100.0 * full_match_count / n_samples
    fm_lo, fm_hi = wilson_score_ci(full_match_count, n_samples, confidence=0.95)

    # Error decomposition
    fp_per_row = np.sum((yp == 1) & (yt == 0), axis=1)
    fn_per_row = np.sum((yp == 0) & (yt == 1), axis=1)
    over_only = int(np.sum((fp_per_row > 0) & (fn_per_row == 0)))
    under_only = int(np.sum((fp_per_row == 0) & (fn_per_row > 0)))
    mixed_err = int(np.sum((fp_per_row > 0) & (fn_per_row > 0)))
    hamming = float(np.mean(yt != yp))

    # Sample-wise Jaccard (IoU)
    jac_val = _sample_jaccard(yt, yp)
    jac_lo, jac_hi = bootstrap_metric_ci(yt, yp, _sample_jaccard, n_boot=n_boot, seed=seed)

    # Macro & Micro P/R/F1
    macro_p = float(precision_score(yt, yp, average='macro', zero_division=0))
    macro_r = float(recall_score(yt, yp, average='macro', zero_division=0))
    macro_f1 = _macro_f1(yt, yp)
    mf1_lo, mf1_hi = bootstrap_metric_ci(yt, yp, _macro_f1, n_boot=n_boot, seed=seed + 1)

    micro_p = float(precision_score(yt, yp, average='micro', zero_division=0))
    micro_r = float(recall_score(yt, yp, average='micro', zero_division=0))
    micro_f1 = _micro_f1(yt, yp)
    mif1_lo, mif1_hi = bootstrap_metric_ci(yt, yp, _micro_f1, n_boot=n_boot, seed=seed + 2)

    # Calibration
    cal_info = {"brier_score": None, "ece_score": None}
    yp_prob_arr = None
    if y_probs is not None:
        yp_prob_arr = np.clip(np.asarray(y_probs, dtype=np.float64), 0.0, 1.0)
        cal_info = compute_brier_and_ece(yt, yp_prob_arr)

    # Per-class metrics (tất cả 8 lớp)
    per_class: Dict[str, Dict[str, Any]] = {}
    for c_idx in range(n_classes):
        cname = names[c_idx] if c_idx < len(names) else f"class_{c_idx}"
        tc = yt[:, c_idx]
        pc = yp[:, c_idx]
        tp = int(np.sum((tc == 1) & (pc == 1)))
        fp = int(np.sum((tc == 0) & (pc == 1)))
        tn = int(np.sum((tc == 0) & (pc == 0)))
        fn = int(np.sum((tc == 1) & (pc == 0)))
        prec_c = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec_c = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_c = (2.0 * prec_c * rec_c / (prec_c + rec_c)) if (prec_c + rec_c) > 0 else 0.0
        cls_brier = None
        if yp_prob_arr is not None:
            cls_brier = round(float(np.mean((yp_prob_arr[:, c_idx] - tc.astype(np.float64)) ** 2)), 5)
        per_class[cname] = {
            "support_pos": int(np.sum(tc == 1)),
            "support_neg": int(np.sum(tc == 0)),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision_pct": round(prec_c * 100.0, 2),
            "recall_pct": round(rec_c * 100.0, 2),
            "f1_pct": round(f1_c * 100.0, 2),
            "brier_score": cls_brier,
        }

    return {
        "total_unique_files": int(n_samples),
        "full_match_count": full_match_count,
        "full_match_pct": round(full_match_pct, 2),
        "full_match_wilson_ci95_pct": [round(fm_lo * 100.0, 2), round(fm_hi * 100.0, 2)],
        "sample_jaccard_pct": round(jac_val * 100.0, 2),
        "sample_jaccard_boot_ci95_pct": [round(jac_lo * 100.0, 2), round(jac_hi * 100.0, 2)],
        "macro_precision_pct": round(macro_p * 100.0, 2),
        "macro_recall_pct": round(macro_r * 100.0, 2),
        "macro_f1_pct": round(macro_f1 * 100.0, 2),
        "macro_f1_boot_ci95_pct": [round(mf1_lo * 100.0, 2), round(mf1_hi * 100.0, 2)],
        "micro_precision_pct": round(micro_p * 100.0, 2),
        "micro_recall_pct": round(micro_r * 100.0, 2),
        "micro_f1_pct": round(micro_f1 * 100.0, 2),
        "micro_f1_boot_ci95_pct": [round(mif1_lo * 100.0, 2), round(mif1_hi * 100.0, 2)],
        "hamming_loss": round(hamming, 5),
        "error_decomposition": {
            "exact_match_count": full_match_count,
            "over_predicted_only_count": over_only,
            "under_predicted_only_count": under_only,
            "mixed_error_count": mixed_err,
        },
        "brier_score": cal_info["brier_score"],
        "ece_score": cal_info["ece_score"],
        "per_class": per_class,
    }


def summarize_by_regime_groups(records: Sequence[Dict[str, Any]], label_key: str = "regimes") -> Dict[str, Any]:
    """
    Thống kê số lượng mẫu theo từng chế độ dòng chảy đa nhãn.
    Luôn ghi tường minh `total_unique_files` để tránh nhầm lẫn tổng lượt qua các lớp > tổng số tệp duy nhất.
    """
    unique_ids = set()
    counts: Dict[str, int] = {r: 0 for r in FLOW_REGIMES}
    for idx, rec in enumerate(records):
        sid = rec.get("sample_id") or rec.get("filepath") or rec.get("filename") or idx
        unique_ids.add(sid)
        regs = rec.get(label_key, [])
        if isinstance(regs, str):
            regs = [x.strip() for x in regs.replace(",", "|").split("|") if x.strip()]
        for r in set(regs):
            counts[r] = counts.get(r, 0) + 1

    return {
        "total_unique_files": len(unique_ids),
        "sum_of_regime_memberships": int(sum(counts.values())),
        "group_counts": counts,
        "note": "Tổng số lượt thành viên qua các nhóm đa nhãn có thể lớn hơn Total Unique Files.",
    }
