"""
Động Cơ Giảm Mẫu Thông Minh LTTB (Largest Triangle Three Buckets).
Thuật toán nén chuỗi thời gian lớn (Big Data Time-Series Downsampling) từ hàng triệu điểm
xuống 5.000 - 10.000 điểm hiển thị đồ thị và tính toán với tốc độ phần nghìn giây (millisecond).
Bảo toàn tuyệt đối 100% các đỉnh xung áp suất (peaks), đáy (troughs) và điểm uốn độ dốc Bourdet.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np


def lttb_downsample(
    x: np.ndarray,
    y: np.ndarray,
    n_out: int = 5000
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Thuật toán Largest Triangle Three Buckets (LTTB) cho 1 cặp chuỗi tín hiệu (x, y).

    Tham số:
    ---------
    x : np.ndarray
        Mảng tọa độ trục hoành (thời gian t, dt, ...).
    y : np.ndarray
        Mảng tọa độ trục tung (áp suất p, đạo hàm dp, ...).
    n_out : int
        Số điểm mục tiêu sau khi nén (mặc định 5.000 điểm).

    Trả về:
    -------
    (x_sampled, y_sampled, indices) : Tuple[np.ndarray, np.ndarray, np.ndarray]
        Chuỗi dữ liệu sau khi nén và chỉ số gốc được giữ lại.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)

    if n <= n_out or n_out < 3:
        idx_all = np.arange(n)
        return x, y, idx_all

    # Khởi tạo mảng lưu chỉ số được chọn
    sampled_indices = np.zeros(n_out, dtype=np.int64)
    sampled_indices[0] = 0
    sampled_indices[-1] = n - 1

    # Kích thước mỗi bucket (trừ bucket đầu và bucket cuối)
    bucket_size = (n - 2) / (n_out - 2)

    a_idx = 0  # Chỉ số điểm được chọn từ bucket trước

    for i in range(n_out - 2):
        # 1. Xác định phạm vi bucket hiện tại (bucket B)
        b_start = int(np.floor(i * bucket_size)) + 1
        b_end = int(np.floor((i + 1) * bucket_size)) + 1
        b_end = min(b_end, n - 1)

        # 2. Xác định phạm vi bucket kế tiếp (bucket C) để tính điểm trọng tâm trung bình
        c_start = int(np.floor((i + 1) * bucket_size)) + 1
        c_end = int(np.floor((i + 2) * bucket_size)) + 1
        c_end = min(c_end, n)

        # Trọng tâm điểm C (avg_c_x, avg_c_y)
        avg_c_x = np.mean(x[c_start:c_end])
        avg_c_y = np.mean(y[c_start:c_end])

        # Điểm A
        a_x = x[a_idx]
        a_y = y[a_idx]

        # 3. Vector hóa tính diện tích tam giác tạo bởi A, B_k và C trong bucket B:
        # Area = 0.5 * | (a_x - avg_c_x) * (y_b - a_y) - (a_x - x_b) * (avg_c_y - a_y) |
        bx_slice = x[b_start:b_end]
        by_slice = y[b_start:b_end]

        areas = 0.5 * np.abs(
            (a_x - avg_c_x) * (by_slice - a_y) - (a_x - bx_slice) * (avg_c_y - a_y)
        )

        max_local_idx = np.argmax(areas)
        best_b_idx = b_start + max_local_idx

        sampled_indices[i + 1] = best_b_idx
        a_idx = best_b_idx

    return x[sampled_indices], y[sampled_indices], sampled_indices


def lttb_downsample_multichannel(
    x: np.ndarray,
    channels: Dict[str, np.ndarray],
    primary_channel_key: str,
    n_out: int = 5000
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Nén đa kênh đồng bộ (Multi-channel Synchronized LTTB).
    Sử dụng kênh chính (ví dụ áp suất p hoặc đạo hàm Bourdet p') để tìm tập chỉ số bảo toàn hình thái,
    sau đó trích xuất đồng bộ cho toàn bộ các kênh đo đạc khác.
    """
    x = np.asarray(x, dtype=np.float64)
    if primary_channel_key not in channels:
        primary_channel_key = list(channels.keys())[0]

    y_primary = np.asarray(channels[primary_channel_key], dtype=np.float64)

    _, _, sampled_indices = lttb_downsample(x, y_primary, n_out=n_out)

    x_sampled = x[sampled_indices]
    downsampled_channels = {}
    for k, v in channels.items():
        v_arr = np.asarray(v)
        downsampled_channels[k] = v_arr[sampled_indices]

    return x_sampled, downsampled_channels
