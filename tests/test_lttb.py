"""
Bộ kiểm thử đơn vị cho Động cơ LTTB Downsampling (Largest Triangle Three Buckets).
Kiểm tra khả năng bảo toàn đỉnh cực trị, độ dốc Bourdet và tính đồng bộ đa kênh.
"""

import pytest
import numpy as np

from src.data.lttb import lttb_downsample, lttb_downsample_multichannel


def test_lttb_downsample_preserves_extrema():
    # Tạo chuỗi dữ liệu 100.000 điểm với các đỉnh xung rõ rệt
    n = 100000
    t = np.linspace(0.1, 1000.0, n)
    # Hàm có 1 đỉnh cực đại rất hẹp tại t=500 và cực tiểu tại t=250
    p = np.log(t) + 10.0
    p[25000] = -50.0  # Cực tiểu
    p[50000] = 150.0  # Cực đại

    t_sampled, p_sampled, indices = lttb_downsample(t, p, n_out=5000)

    assert len(t_sampled) == 5000
    assert len(p_sampled) == 5000
    assert len(indices) == 5000

    # Điểm đầu và điểm cuối phải được giữ nguyên
    assert t_sampled[0] == t[0]
    assert t_sampled[-1] == t[-1]

    # Các điểm cực trị nhân tạo phải được LTTB giữ lại
    assert 25000 in indices
    assert 50000 in indices
    assert np.min(p_sampled) == -50.0
    assert np.max(p_sampled) == 150.0


def test_lttb_small_array_passthrough():
    t = np.array([1.0, 2.0, 3.0, 4.0])
    p = np.array([10.0, 20.0, 15.0, 30.0])

    t_out, p_out, indices = lttb_downsample(t, p, n_out=50)
    assert len(t_out) == 4
    np.testing.assert_array_equal(t_out, t)
    np.testing.assert_array_equal(p_out, p)


def test_lttb_multichannel_synchronization():
    n = 20000
    t = np.linspace(0.1, 100.0, n)
    p = np.sin(t / 10.0) * 100.0
    dp = np.cos(t / 10.0) * 10.0
    derv = np.abs(dp)

    channels = {
        'pressure': p,
        'delta_p': dp,
        'bourdet_derv': derv
    }

    t_down, ch_down = lttb_downsample_multichannel(t, channels, primary_channel_key='pressure', n_out=2000)

    assert len(t_down) == 2000
    for k in channels.keys():
        assert len(ch_down[k]) == 2000

    # Kiểm tra tính khớp nối mẫu
    np.testing.assert_array_almost_equal(ch_down['bourdet_derv'], np.abs(ch_down['delta_p']))
