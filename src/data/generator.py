"""
Monte Carlo Synthetic Data Generator cho Phân tích Áp suất Chuyển tiếp (PTA).
Sinh tập dữ liệu quy mô lớn (15,000+ mẫu) đa dạng hóa toàn bộ tham số vỉa và hiệu ứng biên,
kèm Augmentation (time-warping, jitter noise, missing data points) để huấn luyện GPU.
"""

import numpy as np
from src.data.forward_solver import generate_analytical_curve
from src.data.bourdet import compute_bourdet_derivative

FLOW_REGIMES = [
    'WBS',                # 0: Wellbore Storage
    'Fracture_Linear',    # 1: Fracture Linear Flow (1:2)
    'Bilinear',           # 2: Bilinear Flow (1:4)
    'IARF',               # 3: Infinite-Acting Radial Flow (Horizontal plateau)
    'Dual_Porosity',      # 4: Dual Porosity Interporosity Flow (Dip/Valley)
    'PSS',                # 5: Pseudo-Steady State / Closed Boundary
    'Constant_Pressure',  # 6: Constant Pressure Outer Boundary (Derivative drop)
    'Sealing_Fault'       # 7: Sealing Fault (Double derivative level)
]

NUM_REGIMES = len(FLOW_REGIMES)

def generate_single_sample(t_D, seed=None):
    """
    Sinh 1 mẫu đường cong áp suất + đạo hàm Bourdet với tổ hợp ngẫu nhiên các đặc trưng vỉa.
    """
    if seed is not None:
        np.random.seed(seed)
        
    labels = np.zeros(NUM_REGIMES, dtype=np.float32)
    
    # Phân bố đều giữa các mô hình vỉa vật lý chính
    model_choice = np.random.choice([
        'homogeneous', 'dual_porosity', 'closed_boundary', 
        'constant_pressure', 'sealing_fault', 'vertical_fracture'
    ], p=[0.20, 0.20, 0.15, 0.15, 0.15, 0.15])
    
    # Biến thiên tham số rộng rãi qua Monte Carlo
    C_D = 10.0 ** np.random.uniform(0.5, 4.8)      # 3.16 đến 63,000
    skin = np.random.uniform(-3.0, 12.0)            # -3 đến 12
    omega = 10.0 ** np.random.uniform(-4.0, -1.0)   # 0.0001 đến 0.1
    lambda_ = 10.0 ** np.random.uniform(-9.0, -3.0) # 1e-9 đến 1e-3
    r_eD = 10.0 ** np.random.uniform(2.0, 4.3)      # 100 đến 20,000
    L_fD = 10.0 ** np.random.uniform(1.0, 3.3)      # 10 đến 2,000
    fracture_type = np.random.choice(['infinite_capacity', 'finite_capacity'])
    
    # 2. Gọi forward solver tương ứng
    if model_choice == 'homogeneous':
        p_D = generate_analytical_curve('homogeneous', t_D, C_D=C_D, skin=skin)
        labels[0] = 1.0  # WBS
        labels[3] = 1.0  # IARF
        
    elif model_choice == 'dual_porosity':
        p_D = generate_analytical_curve('dual_porosity', t_D, C_D=C_D, skin=skin, omega=omega, lambda_=lambda_)
        labels[0] = 1.0  # WBS
        labels[3] = 1.0  # IARF
        labels[4] = 1.0  # Dual Porosity dip
        
    elif model_choice == 'closed_boundary':
        has_dp = np.random.rand() > 0.5
        p_D = generate_analytical_curve('closed_boundary', t_D, C_D=C_D, skin=skin, r_eD=r_eD, omega=omega if has_dp else 1.0, lambda_=lambda_)
        labels[0] = 1.0  # WBS
        labels[3] = 1.0  # IARF
        labels[5] = 1.0  # PSS
        if has_dp:
            labels[4] = 1.0
            
    elif model_choice == 'constant_pressure':
        p_D = generate_analytical_curve('constant_pressure', t_D, C_D=C_D, skin=skin, r_eD=r_eD, omega=1.0, lambda_=1.0)
        labels[0] = 1.0  # WBS
        labels[3] = 1.0  # IARF
        labels[6] = 1.0  # Constant pressure drop
        
    elif model_choice == 'sealing_fault':
        p_D = generate_analytical_curve('sealing_fault', t_D, C_D=C_D, skin=skin, L_fD=L_fD)
        labels[0] = 1.0  # WBS
        labels[3] = 1.0  # IARF
        labels[7] = 1.0  # Sealing fault
        
    elif model_choice == 'vertical_fracture':
        p_D = generate_analytical_curve('vertical_fracture', t_D, C_D=C_D, skin=skin, fracture_type=fracture_type)
        labels[0] = 1.0  # WBS
        if fracture_type == 'infinite_capacity':
            labels[1] = 1.0  # Linear
        else:
            labels[2] = 1.0  # Bilinear
        labels[3] = 1.0  # IARF
        
    # 3. Tính đạo hàm Bourdet với hệ số L biến thiên
    L_factor = np.random.uniform(0.1, 0.35)
    p_prime = compute_bourdet_derivative(t_D, p_D, L=L_factor)
    
    # 4. Data Augmentation: Gaussian jitter (0.5% - 4%), Random spike noise
    noise_level = np.random.uniform(0.005, 0.04)
    noise_p = np.random.normal(0, noise_level * np.abs(p_D), size=len(p_D))
    noise_dp = np.random.normal(0, noise_level * np.abs(p_prime), size=len(p_prime))
    
    p_D_noisy = np.maximum(p_D + noise_p, 1e-5)
    p_prime_noisy = np.maximum(p_prime + noise_dp, 1e-6)
    
    # Giả lập khuyết thiếu điểm ngẫu nhiên (Gauge dropout 2%-5%)
    if np.random.rand() > 0.6:
        missing_mask = np.random.rand(len(t_D)) > 0.04
        if missing_mask.sum() > 20:
            p_D_noisy = np.interp(t_D, t_D[missing_mask], p_D_noisy[missing_mask])
            p_prime_noisy = np.interp(t_D, t_D[missing_mask], p_prime_noisy[missing_mask])
            
    metadata = {
        'model_choice': model_choice,
        'C_D': C_D,
        'skin': skin,
        'omega': omega,
        'lambda_': lambda_,
        'r_eD': r_eD,
        'L_fD': L_fD
    }
    
    return p_D_noisy, p_prime_noisy, labels, metadata

def generate_dataset(num_samples=15000, num_points=128, t_min=1e-3, t_max=1e5, seed=42):
    """
    Sinh tập dữ liệu tổng hợp quy mô lớn (15,000+ mẫu) cho GPU training.
    """
    np.random.seed(seed)
    t_D = np.logspace(np.log10(t_min), np.log10(t_max), num_points)
    
    X = np.zeros((num_samples, 2, num_points), dtype=np.float32)
    Y = np.zeros((num_samples, NUM_REGIMES), dtype=np.float32)
    
    for i in range(num_samples):
        p_D, p_prime, labels, _ = generate_single_sample(t_D)
        X[i, 0, :] = p_D
        X[i, 1, :] = p_prime
        Y[i, :] = labels
        
        if (i + 1) % 2500 == 0 or i == num_samples - 1:
            print(f"Progress: Da sinh {i+1}/{num_samples} mau synthetic curves...")
            
    return t_D, X, Y


def generate_hierarchical_sample(t_D, seed=None, well_model=None, reservoir_model=None, boundary_model=None):
    """Backward-compatible re-export of hierarchical Well x Reservoir x Boundary sample generator."""
    from core.pipeline.synthetic_hierarchy_generator import (
        generate_hierarchical_sample as _gen_sample,
    )

    return _gen_sample(
        t_D,
        seed=seed,
        well_model=well_model,
        reservoir_model=reservoir_model,
        boundary_model=boundary_model,
    )


def generate_hierarchical_dataset(num_samples=2000, num_points=128, t_min=1e-2, t_max=1e6, seed=42):
    """Backward-compatible re-export of hierarchical multi-label synthetic PTA dataset generator."""
    from core.pipeline.synthetic_hierarchy_generator import (
        generate_hierarchical_dataset as _gen_dataset,
    )

    return _gen_dataset(
        num_samples=num_samples,
        num_points=num_points,
        t_min=t_min,
        t_max=t_max,
        seed=seed,
    )
