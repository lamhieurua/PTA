"""
Mô phỏng đường cong áp suất chuyển tiếp và đạo hàm Bourdet cho giếng vỉa đồng nhất
có hiệu ứng tích lũy giếng (Wellbore Storage) và Skin.
"""

import numpy as np
import matplotlib.pyplot as plt

def simulate_homogeneous_well(t_min=1e-4, t_max=1e4, num_points=128, C_D=1e3, skin=3.0):
    """
    Tạo dữ liệu áp suất không chiều p_D và đạo hàm Bourdet p'_D
    theo mô hình xấp xỉ giải tích đồng nhất vô hạn có WBS và Skin.
    """
    t_D = np.logspace(np.log10(t_min), np.log10(t_max), num_points)
    
    # Mô hình tích lũy đáy giếng và skin (xấp xỉ Agarwal / Bourdet type curve)
    # Giai đoạn đầu: p_D = t_D / C_D
    # Giai đoạn sau: p_D = 0.5 * (ln(t_D) + 0.80907) + skin
    p_D_pure_wbs = t_D / C_D
    p_D_infinite = 0.5 * (np.log(np.maximum(t_D, 1e-12)) + 0.80907) + skin
    
    # Chuyển tiếp mượt mà giữa WBS và IARF
    weight = 1.0 / (1.0 + (t_D / (C_D * np.exp(2 * skin + 1e-6))) ** 1.1)
    p_D = weight * p_D_pure_wbs + (1.0 - weight) * p_D_infinite
    p_D = np.maximum(p_D, 1e-5)
    
    # Tính đạo hàm Bourdet: t * dp / dt trên trục log
    ln_t = np.log(t_D)
    bourdet_derivative = np.gradient(p_D, ln_t)
    bourdet_derivative = np.maximum(bourdet_derivative, 1e-6)
    
    return t_D, p_D, bourdet_derivative

if __name__ == "__main__":
    t_D, p_D, p_prime = simulate_homogeneous_well(C_D=2000, skin=2.5)
    print(f"Da sinh thanh cong {len(t_D)} diem du lieu thu via.")
    print("Diem dau:", t_D[0], p_D[0], p_prime[0])
    print("Diem cuoi:", t_D[-1], p_D[-1], p_prime[-1])
