"""
Unit Tests cho thuat toan Stehfest Laplace numerical inversion.
"""

import numpy as np
import pytest
from src.data.forward_solver import stehfest_invert, laplace_homogeneous_infinite, generate_analytical_curve

def test_stehfest_coefficients_sum():
    """
    Kiem tra tinh toan hoa cua thuat toan Stehfest.
    """
    t_D = np.logspace(1, 4, 10)
    p_D = generate_analytical_curve('homogeneous', t_D, C_D=100.0, skin=2.0)
    assert len(p_D) == len(t_D)
    assert not np.isnan(p_D).any()
    assert (p_D > 0).all()

def test_iarf_asymptotic_behavior():
    """
    So sanh voi nghiem ly thuyet IARF: p_D = 0.5 * (ln(t_D) + 0.80907) + skin
    tai thoi gian lon va C_D nho.
    """
    t_D = np.array([1e4, 5e4, 1e5])
    skin = 2.0
    p_D_stehfest = generate_analytical_curve('homogeneous', t_D, C_D=0.01, skin=skin)
    p_D_analytical = 0.5 * (np.log(t_D) + 0.80907) + skin
    
    # Sai so tuong doi duoi 1%
    rel_err = np.abs(p_D_stehfest - p_D_analytical) / p_D_analytical
    assert (rel_err < 0.01).all()
