"""
Forward Solver cho Phân tích Áp suất Chuyển tiếp (PTA).
Giải phương trình khuếch tán áp suất trong miền Laplace và đảo ngược số Stehfest về miền thời gian.
"""

import numpy as np
import scipy.special as sp

def stehfest_coefficients(N=12):
    """
    Tính các hệ số Stehfest V_i cho N điểm (thường N = 12 cho độ chính xác float64).
    """
    if N % 2 != 0:
        raise ValueError("N phai la so duong cap.")
    
    V = np.zeros(N)
    half_N = N // 2
    
    for i in range(1, N + 1):
        k_min = (i + 1) // 2
        k_max = min(i, half_N)
        sum_val = 0.0
        for k in range(k_min, k_max + 1):
            num = (k ** half_N) * sp.factorial(2 * k)
            den = (sp.factorial(half_N - k) * sp.factorial(k) * 
                   sp.factorial(k - 1) * sp.factorial(i - k) * sp.factorial(2 * k - i))
            sum_val += num / den
        V[i - 1] = ((-1) ** (i + half_N)) * sum_val
        
    return V

# Pre-computed Stehfest V_i for N=12
V_STEHFEST_12 = stehfest_coefficients(12)

def stehfest_invert(laplace_func, t_D, N=12, **kwargs):
    """
    Đảo Laplace giải tích P_D(s) về P_D(t_D) sử dụng giải thuật Stehfest.
    """
    t_D = np.asarray(t_D, dtype=np.float64)
    if N == 12:
        V = V_STEHFEST_12
    else:
        V = stehfest_coefficients(N)
        
    ln2_over_t = np.log(2.0) / t_D
    p_D = np.zeros_like(t_D, dtype=np.float64)
    
    for i in range(1, N + 1):
        s = i * ln2_over_t
        f_s = laplace_func(s, **kwargs)
        f_s = np.nan_to_num(f_s, nan=1e-5, posinf=1e5, neginf=1e-5)
        p_D += V[i - 1] * f_s
        
    return np.maximum(ln2_over_t * p_D, 1e-5)

# --- MÔ HÌNH VỈA TRONG MIỀN LAPLACE (LAPLACE DOMAIN RESERVOIR MODELS) ---

def laplace_homogeneous_infinite(s, C_D=1000.0, skin=2.0):
    s = np.maximum(s, 1e-12)
    sqrt_s = np.sqrt(s)
    K0 = sp.k0(sqrt_s)
    K1 = sp.k1(sqrt_s)
    
    num = K0 + skin * sqrt_s * K1
    den = s * (sqrt_s * K1 + C_D * s * num)
    return np.where(den != 0, num / den, 1e-5)

def laplace_dual_porosity(s, C_D=1000.0, skin=2.0, omega=0.01, lambda_=1e-5):
    s = np.maximum(s, 1e-12)
    f_s = (omega * (1.0 - omega) * s + lambda_) / ((1.0 - omega) * s + lambda_)
    sf = s * f_s
    sqrt_sf = np.sqrt(sf)
    
    K0 = sp.k0(sqrt_sf)
    K1 = sp.k1(sqrt_sf)
    
    num = K0 + skin * sqrt_sf * K1
    den = s * (sqrt_sf * K1 + C_D * s * num)
    return np.where(den != 0, num / den, 1e-5)

def laplace_closed_boundary(s, C_D=1000.0, skin=2.0, r_eD=1000.0, omega=1.0, lambda_=1.0):
    s = np.maximum(s, 1e-12)
    if omega < 1.0:
        f_s = (omega * (1.0 - omega) * s + lambda_) / ((1.0 - omega) * s + lambda_)
        sf = s * f_s
    else:
        sf = s
        
    sqrt_sf = np.sqrt(sf)
    
    arg_e = np.minimum(sqrt_sf * r_eD, 500.0) # Tránh overflow exp trong Bessel
    
    I0_1 = sp.i0(sqrt_sf)
    I1_1 = sp.i1(sqrt_sf)
    K0_1 = sp.k0(sqrt_sf)
    K1_1 = sp.k1(sqrt_sf)
    
    I1_e = sp.i1(arg_e)
    K1_e = sp.k1(arg_e)
    
    num_p = K0_1 * I1_e + I0_1 * K1_e
    den_p = sqrt_sf * (K1_1 * I1_e - I1_1 * K1_e)
    
    den_p = np.where(np.abs(den_p) < 1e-12, 1e-12, den_p)
    p_sandface = num_p / den_p + skin
    num_final = p_sandface
    den_final = s * (1.0 + C_D * s * p_sandface)
    return np.where(den_final != 0, num_final / den_final, 1e-5)

def laplace_constant_pressure_boundary(s, C_D=1000.0, skin=2.0, r_eD=1000.0, omega=1.0, lambda_=1.0):
    s = np.maximum(s, 1e-12)
    if omega < 1.0:
        f_s = (omega * (1.0 - omega) * s + lambda_) / ((1.0 - omega) * s + lambda_)
        sf = s * f_s
    else:
        sf = s
        
    sqrt_sf = np.sqrt(sf)
    
    arg_e = np.minimum(sqrt_sf * r_eD, 500.0)
    
    I0_1 = sp.i0(sqrt_sf)
    I1_1 = sp.i1(sqrt_sf)
    K0_1 = sp.k0(sqrt_sf)
    K1_1 = sp.k1(sqrt_sf)
    
    I0_e = sp.i0(arg_e)
    K0_e = sp.k0(arg_e)
    
    num_p = K0_1 * I0_e - I0_1 * K0_e
    den_p = sqrt_sf * (K1_1 * I0_e + I1_1 * K0_e)
    
    den_p = np.where(np.abs(den_p) < 1e-12, 1e-12, den_p)
    p_sandface = num_p / den_p + skin
    num_final = p_sandface
    den_final = s * (1.0 + C_D * s * p_sandface)
    return np.where(den_final != 0, num_final / den_final, 1e-5)

def laplace_sealing_fault(s, C_D=1000.0, skin=2.0, L_fD=500.0):
    s = np.maximum(s, 1e-12)
    sqrt_s = np.sqrt(s)
    
    K0_1 = sp.k0(sqrt_s)
    K1_1 = sp.k1(sqrt_s)
    K0_fault = sp.k0(np.minimum(2.0 * sqrt_s * L_fD, 500.0))
    
    den_p = sqrt_s * K1_1
    den_p = np.where(den_p == 0, 1e-12, den_p)
    p_sandface = (K0_1 + K0_fault) / den_p + skin
    
    den_final = s * (1.0 + C_D * s * p_sandface)
    return np.where(den_final != 0, p_sandface / den_final, 1e-5)

def laplace_vertical_fracture(s, C_D=100.0, skin=0.0, F_cD=10.0, fracture_type='infinite_capacity'):
    s = np.maximum(s, 1e-12)
    sqrt_s = np.sqrt(s)
    
    if fracture_type == 'infinite_capacity':
        p_sandface = np.sqrt(np.pi / s) / (2.0 * sqrt_s) + skin
    else:
        p_sandface = np.pi / (F_cD * np.sqrt(2.0 * sqrt_s)) + skin
        
    den_final = s * (1.0 + C_D * s * p_sandface)
    return np.where(den_final != 0, p_sandface / den_final, 1e-5)

def generate_analytical_curve(model_type, t_D, **params):
    model_map = {
        'homogeneous': laplace_homogeneous_infinite,
        'dual_porosity': laplace_dual_porosity,
        'closed_boundary': laplace_closed_boundary,
        'constant_pressure': laplace_constant_pressure_boundary,
        'sealing_fault': laplace_sealing_fault,
        'vertical_fracture': laplace_vertical_fracture
    }
    
    if model_type not in model_map:
        raise ValueError(f"Model type '{model_type}' khong hop le.")
        
    func = model_map[model_type]
    return stehfest_invert(func, t_D, N=12, **params)
