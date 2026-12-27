"""
Vectorized & C++20 Accelerated Bourdet Logarithmic Derivative Engine cho Phân tích Áp suất Chuyển tiếp (PTA).
Hỗ trợ:
- Đạo hàm Bourdet chuẩn theo thời gian tương đương / chồng chập `t_e` (Horner / Agarwal / multi-rate):
  dp' = d(dp) / d(ln t_e) = (1 / ln 10) * d(dp) / d(log10 t_e)
- Cửa sổ làm mượt thích nghi L_i in [0.15, 0.45] theo ln(t_e) (Bourdet et al., 1989)
- Bảo toàn kênh `raw` (giữ nguyên điểm dp' <= 0 để chẩn đoán nhiễu / phase redistribution)
  và kênh `processed` (an toàn vẽ log-log & nạp mạng học sâu).
"""

from typing import Any, Dict, Optional
import numpy as np

# Cố gắng nạp module C++20 Native Engine đã biên dịch
_HAS_NATIVE_CXX = False
try:
    import bourdet_fast
    _HAS_NATIVE_CXX = True
except ImportError:
    try:
        from src.native import bourdet_fast
        _HAS_NATIVE_CXX = True
    except ImportError:
        _HAS_NATIVE_CXX = False


def has_native_cxx_engine() -> bool:
    """Trả về True nếu C++20 Native Engine đã được liên kết và sẵn sàng hoạt động."""
    return _HAS_NATIVE_CXX


def _repair_nonpositive_derivative(ln_t: np.ndarray, dp_dlnt: np.ndarray) -> np.ndarray:
    """
    Tạo kênh `processed` dương an toàn cho đồ thị Log-Log và đầu vào log10 của mô hình AI:
    Nội suy mượt trên miền log-time tại các vị trí dp' <= 2e-4 từ các điểm đạo hàm dương hợp lệ lân cận.
    Lưu ý: KHÔNG thay thế kênh `raw`; caller cần lưu riêng `bourdet_raw` để hiển thị & kiểm toán.
    """
    arr = np.asarray(dp_dlnt, dtype=np.float64)
    pos_mask = np.isfinite(arr) & (arr > 2e-4)
    if np.any(pos_mask) and not np.all(pos_mask):
        pos_vals = arr[pos_mask]
        floor_val = max(2e-4, float(np.percentile(pos_vals, 5)) * 0.25)
        log_pos = np.log10(np.maximum(pos_vals, floor_val))
        interp_log = np.interp(ln_t[~pos_mask], ln_t[pos_mask], log_pos)
        out = arr.copy()
        out[~pos_mask] = np.maximum(10.0 ** interp_log, floor_val)
        return np.maximum(out, 1e-6)
    if not np.any(pos_mask):
        return np.full_like(arr, 1e-4, dtype=np.float64)
    return np.maximum(arr, 1e-6)


def _weighted_bourdet_on_lnx(ln_x: np.ndarray, p: np.ndarray, L_vec: np.ndarray) -> np.ndarray:
    """
    Công thức đạo hàm Bourdet 3 điểm có trọng số theo Bourdet et al. (1989) trên trục X = ln(t_e):
        w_L = (p_i - p_i1) / (X_i - X_i1)
        w_R = (p_i2 - p_i) / (X_i2 - X_i)
        p'_i = (w_L * dX_R + w_R * dX_L) / (dX_L + dX_R)
    Tại biên trái/phải chỉ có 1 nhánh hợp lệ -> dùng sai phân một phía w_R hoặc w_L.
    """
    n = len(ln_x)
    i1 = np.clip(np.searchsorted(ln_x, ln_x - L_vec, side='right') - 1, 0, n - 1)
    i2 = np.clip(np.searchsorted(ln_x, ln_x + L_vec, side='left'), 0, n - 1)

    d_x1 = ln_x - ln_x[i1]
    d_p1 = p - p[i1]
    d_x2 = ln_x[i2] - ln_x
    d_p2 = p[i2] - p

    w1 = np.zeros(n, dtype=np.float64)
    w2 = np.zeros(n, dtype=np.float64)
    valid1 = d_x1 > 1e-12
    valid2 = d_x2 > 1e-12

    w1[valid1] = d_p1[valid1] / d_x1[valid1]
    w2[valid2] = d_p2[valid2] / d_x2[valid2]

    dp_dlnt = np.zeros(n, dtype=np.float64)
    both_valid = valid1 & valid2
    dp_dlnt[both_valid] = (
        w1[both_valid] * d_x2[both_valid] + w2[both_valid] * d_x1[both_valid]
    ) / (d_x1[both_valid] + d_x2[both_valid])
    dp_dlnt[~valid1 & valid2] = w2[~valid1 & valid2]
    dp_dlnt[valid1 & ~valid2] = w1[valid1 & ~valid2]
    return dp_dlnt


def _prepare_ln_axis(t: np.ndarray, t_equiv: Optional[np.ndarray] = None) -> np.ndarray:
    if t_equiv is not None:
        te = np.ascontiguousarray(t_equiv, dtype=np.float64)
        if len(te) == len(t) and np.all(np.isfinite(te)) and np.all(te > 0):
            return np.log(np.maximum(te, 1e-12))
    return np.log(np.maximum(t, 1e-12))


def compute_bourdet_derivative(
    t,
    p,
    L: float = 0.25,
    adaptive: bool = False,
    t_equiv: Optional[np.ndarray] = None,
    repair_nonpositive: bool = True,
):
    """
    Tính đạo hàm Bourdet log-log:
        dp' = d(dp) / d(ln t_e) = (1 / ln 10) * d(dp) / d(log10 t_e)
    Nếu `repair_nonpositive=False`, giữ nguyên toàn bộ giá trị <= 0 (kênh `raw`).
    """
    if adaptive:
        return compute_adaptive_bourdet_derivative(
            t, p, L_base=L, t_equiv=t_equiv, repair_nonpositive=repair_nonpositive
        )

    t = np.ascontiguousarray(t, dtype=np.float64)
    p = np.ascontiguousarray(p, dtype=np.float64)
    n = len(t)
    if n < 3:
        raise ValueError("Chuỗi thời gian phải có ít nhất 3 điểm.")

    # Hỗ trợ tự động cả đường cong suy giảm (Drawdown: p giảm theo t) và phục hồi (Buildup: p tăng theo t)
    if p[-1] < p[0]:
        p = np.ascontiguousarray(p[0] - p, dtype=np.float64)

    ln_x = _prepare_ln_axis(t, t_equiv=t_equiv)

    # 1. C++20 Engine chỉ dùng khi không có trục t_equiv tùy biến và cần đầu ra processed
    if _HAS_NATIVE_CXX and t_equiv is None and repair_nonpositive:
        try:
            res_cxx = bourdet_fast.compute_bourdet_derivative(t, p, L=L, adaptive=False)
            return _repair_nonpositive_derivative(ln_x, np.asarray(res_cxx, dtype=np.float64))
        except Exception:
            pass

    # 2. Vectorized NumPy chuẩn Bourdet (1989)
    L_vec = np.full(n, float(L), dtype=np.float64)
    dp_dlnt = _weighted_bourdet_on_lnx(ln_x, p, L_vec)
    if repair_nonpositive:
        return _repair_nonpositive_derivative(ln_x, dp_dlnt)
    return dp_dlnt


def compute_adaptive_bourdet_derivative(
    t,
    p,
    L_base: float = 0.25,
    L_min: float = 0.15,
    L_max: float = 0.45,
    t_equiv: Optional[np.ndarray] = None,
    repair_nonpositive: bool = True,
):
    """
    Tính đạo hàm Bourdet với cửa sổ làm mượt thích nghi cục bộ L_i ∈ [0.15, 0.45] theo ln(t_e)
    dựa trên độ phân tán trung vị tuyệt đối (MAD) cục bộ.
    """
    t = np.ascontiguousarray(t, dtype=np.float64)
    p = np.ascontiguousarray(p, dtype=np.float64)
    n = len(t)
    if n < 3:
        raise ValueError("Chuỗi thời gian phải có ít nhất 3 điểm.")

    if p[-1] < p[0]:
        p = np.ascontiguousarray(p[0] - p, dtype=np.float64)

    ln_x = _prepare_ln_axis(t, t_equiv=t_equiv)

    if _HAS_NATIVE_CXX and t_equiv is None and repair_nonpositive:
        try:
            res_cxx = bourdet_fast.compute_adaptive_bourdet_derivative(
                t, p, L_base=L_base, L_min=L_min, L_max=L_max
            )
            return _repair_nonpositive_derivative(ln_x, np.asarray(res_cxx, dtype=np.float64))
        except Exception:
            pass

    # 1. Sai phân sơ bộ trên trục ln(t_e) để ước lượng độ ồn cục bộ
    d_lnx = np.diff(ln_x)
    dp = np.diff(p)
    raw_slope = np.zeros(n, dtype=np.float64)
    raw_slope[:-1] = dp / np.maximum(d_lnx, 1e-12)
    raw_slope[-1] = raw_slope[-2] if n > 1 else 0.0

    # 2. Độ nhiễu cục bộ MAD
    win = min(7, max(3, n // 10))
    if win % 2 == 0:
        win += 1
    half_w = win // 2

    noise_score = np.zeros(n, dtype=np.float64)
    for i in range(n):
        i_s = max(0, i - half_w)
        i_e = min(n, i + half_w + 1)
        sub = raw_slope[i_s:i_e]
        if len(sub) > 2:
            med = np.median(sub)
            mad = np.median(np.abs(sub - med))
            noise_score[i] = mad / (np.abs(med) + 1e-2)

    p85 = np.percentile(noise_score, 85) if n > 5 else 1.0
    if p85 > 1e-6:
        norm_noise = np.clip(noise_score / p85, 0.0, 1.0)
    else:
        norm_noise = np.zeros(n, dtype=np.float64)

    L_vec = np.clip(L_min + (L_max - L_min) * (norm_noise ** 0.8), L_min, L_max)
    dp_dlnt = _weighted_bourdet_on_lnx(ln_x, p, L_vec)
    if repair_nonpositive:
        return _repair_nonpositive_derivative(ln_x, dp_dlnt)
    return dp_dlnt


def compute_bourdet_channels(
    t,
    dp_raw,
    t_equiv: Optional[np.ndarray] = None,
    L: float = 0.25,
    adaptive: bool = True,
) -> Dict[str, Any]:
    """
    Tính song song hai kênh đạo hàm Bourdet:
    - `bourdet_raw`: giữ nguyên giá trị gốc kể cả <= 0 (không ép cắt, không nội suy).
    - `bourdet_processed`: dương an toàn để vẽ Log-Log và nạp mô hình mạng nơ-ron.
    - `is_nonpositive_deriv`: mặt nạ boolean đánh dấu vị trí bourdet_raw <= 0.
    """
    t_arr = np.ascontiguousarray(t, dtype=np.float64)
    p_arr = np.ascontiguousarray(dp_raw, dtype=np.float64)
    ln_x = _prepare_ln_axis(t_arr, t_equiv=t_equiv)
    bourdet_raw = compute_bourdet_derivative(
        t_arr, p_arr, L=L, adaptive=adaptive, t_equiv=t_equiv, repair_nonpositive=False
    )
    is_nonpos = (~np.isfinite(bourdet_raw)) | (bourdet_raw <= 0.0)
    bourdet_proc = _repair_nonpositive_derivative(ln_x, bourdet_raw)
    return {
        "bourdet_raw": bourdet_raw,
        "bourdet_processed": bourdet_proc,
        "is_nonpositive_deriv": is_nonpos,
        "nonpositive_count": int(np.sum(is_nonpos)),
    }
