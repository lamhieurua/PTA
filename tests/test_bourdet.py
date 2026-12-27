"""
Unit Tests cho thuat toan tinh dao ham Bourdet Log-Log.
"""

import numpy as np
import pytest
from src.data.bourdet import compute_bourdet_derivative

def test_bourdet_linear_function():
    """
    Kiem tra dao ham log-log cua ham p = C * t (Slope 1:1 trong WBS).
    Khi p = t, dp/d(ln t) = t * (dp/dt) = t * 1 = t = p.
    """
    t = np.logspace(-2, 2, 50)
    p = 5.0 * t
    dp_dlnt = compute_bourdet_derivative(t, p, L=0.1)
    
    # dp_dlnt phai xap xi bang 5.0 * t
    rel_err = np.abs(dp_dlnt - p) / p
    assert np.mean(rel_err) < 0.05

def test_bourdet_logarithmic_function():
    """
    Kiem tra dao ham log-log cua ham p = A * ln(t) + B (Doi voi IARF).
    dp/d(ln t) = A (hang so).
    """
    t = np.logspace(1, 5, 50)
    A = 0.5
    p = A * np.log(t) + 3.0
    dp_dlnt = compute_bourdet_derivative(t, p, L=0.2)
    
    # dp_dlnt phai xap xi bang A = 0.5
    assert np.allclose(dp_dlnt, A, rtol=0.05)


def test_adaptive_bourdet_derivative():
    """
    Kiem tra dao ham Bourdet thich nghi voi du lieu co nhieu nhieu (noisy field data).
    Dao ham phai on dinh, khong bi dao dong am phi ly.
    """
    from src.data.bourdet import compute_adaptive_bourdet_derivative
    np.random.seed(42)
    t = np.logspace(-1, 3, 60)
    # Ham IARF ket hop nhieu ngau nhien
    p_true = 0.8 * np.log(t) + 10.0
    noise = np.random.normal(0, 0.05, size=len(t))
    p_noisy = p_true + noise
    
    derv_adapt = compute_adaptive_bourdet_derivative(t, p_noisy, L_base=0.25, L_min=0.15, L_max=0.45)
    
    assert len(derv_adapt) == len(t)
    assert np.all(derv_adapt > 0)
    # Gia tri dao ham phai nam gan gia tri dung 0.8 hon so voi du lieu chua khu nhieu
    assert np.median(derv_adapt) == pytest.approx(0.8, rel=0.20)


def test_sanitize_physical_pressure_data():
    """
    Kiểm tra bộ lọc vật lý sanitize_physical_pressure_data:
    - Loại bỏ thời gian và áp suất âm/bằng 0
    - Mặc định enforce_monotonic=False: bảo toàn hiện tượng tụt áp phi đơn điệu (phase redistribution)
    - Khi bật tường minh enforce_monotonic=True: ép đơn điệu không giảm
    """
    from src.data.preprocessor import sanitize_physical_pressure_data

    t_raw = np.array([-1.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    p_raw = np.array([100.0, 50.0, 10.0, 15.0, 1.0, 25.0, 30.0, 28.0, 40.0])  # spike tụt 1.0 và dip nhẹ 28.0

    # 1. Mặc định mới: enforce_monotonic=False bảo toàn dip 28.0, chỉ khử spike cực đoan 1.0
    t_def, p_def, diag_def = sanitize_physical_pressure_data(t_raw, p_raw, is_buildup=True)
    assert np.all(t_def > 0)
    assert np.all(p_def > 0)
    assert diag_def["dropped_points"] == 2  # -1.0 va 0.0
    assert diag_def["clean_points"] == 7
    assert np.any(np.diff(p_def) < 0)  # Bảo toàn dip phi đơn điệu (28.0 < 30.0)

    # 2. Khi bật tường minh enforce_monotonic=True (legacy option)
    t_mono, p_mono, diag_mono = sanitize_physical_pressure_data(
        t_raw, p_raw, is_buildup=True, enforce_monotonic=True
    )
    assert np.all(t_mono > 0)
    assert np.all(np.diff(p_mono) >= 0)
    assert diag_mono["dropped_points"] == 2


def test_bourdet_channels_preserve_nonpositive_raw_and_t_equiv():
    """Kiểm tra song song kênh raw/processed giữ nguyên đạo hàm âm và tính theo thời gian tương đương t_equiv."""
    from src.data.bourdet import compute_bourdet_channels

    t = np.logspace(-1, 2, 40)
    # Đường cong có đoạn tụt áp cục bộ (Fair 1981 phase redistribution)
    dp = 20.0 * np.log(1.0 + 3.0 * t) - 18.0 * np.exp(-((np.log10(t) - 0.4) ** 2) / 0.05)
    dp = np.maximum(dp, 1.0)
    tp = 120.0
    t_equiv = (tp * t) / (tp + t)

    ch = compute_bourdet_channels(t, dp, L=0.20, t_equiv=t_equiv)
    assert "bourdet_raw" in ch and "bourdet_processed" in ch
    assert "is_nonpositive_deriv" in ch
    assert ch["nonpositive_count"] > 0
    assert np.any(ch["bourdet_raw"] <= 0.0)
    assert np.all(ch["bourdet_processed"] > 0.0)
    assert np.sum(ch["is_nonpositive_deriv"]) == ch["nonpositive_count"]

    # Khi gọi với repair_nonpositive=False trực tiếp (khớp adaptive=True mặc định của compute_bourdet_channels)
    raw_only = compute_bourdet_derivative(t, dp, L=0.20, adaptive=True, t_equiv=t_equiv, repair_nonpositive=False)
    assert np.allclose(raw_only, ch["bourdet_raw"], equal_nan=True)


