"""
Kiem Chuan Thoi Gian Chay Toan Bo Pipeline (test_run_time).
Do luong va giam sat dinh luong do tre (latency ms) va thong luong (throughput) cua:
1. Thuat toan tinh dao ham Bourdet (Vectorized va Adaptive Local Smoothing Window).
2. Tien xu ly loc nhieu vat ly tu dong (Physics Monotonic & Sensor Sanitation).
3. Suy luan mo hinh mang no-ron da tac tu (ResNet-1D, Transformer-1D, Bi-Mamba-1D, Consensus).
4. Trich xuat ban do nhiet chu y (Attention Heatmaps extraction).
5. Vong lap hoc chu dong tinh chinh nhe (Active Learning fine-tuning loop).
6. Xuat file Excel kiem thu ky su day du cong thuc native tren tat ca cac sheet va bieu do.
"""

import time
import os
import sys
import pytest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.bourdet import compute_bourdet_derivative, compute_adaptive_bourdet_derivative
from src.data.preprocessor import sanitize_physical_pressure_data, log_resample_curve, minmax_scale_log_features
from src.agents.resnet_agent import ResNetAgent
from src.agents.transformer_agent import TransformerAgent
from src.agents.mamba_agent import MambaAgent
from src.agents.coordinator_agent import PTACoordinatorAgent
from src.utils.excel_exporter import export_engineer_verification_workbook
from src.data.generator import FLOW_REGIMES


def test_runtime_bourdet_derivatives():
    """Kiem tra thoi gian chay dao ham Bourdet tieu chuan va thich nghi."""
    n_points = 5000
    t = np.logspace(-2, 3, n_points)
    p = 50.0 * np.log(1.0 + 10.0 * t) + np.random.normal(0, 0.05, size=n_points)
    
    # 1. Vectorized Bourdet standard
    t0 = time.perf_counter()
    derv_std = compute_bourdet_derivative(t, p, L=0.25, adaptive=False)
    t_std_ms = (time.perf_counter() - t0) * 1000.0
    
    # 2. Adaptive Bourdet
    t0 = time.perf_counter()
    derv_adapt = compute_adaptive_bourdet_derivative(t, p, L_base=0.25, L_min=0.15, L_max=0.45)
    t_adapt_ms = (time.perf_counter() - t0) * 1000.0
    
    print(f"\n[BENCHMARK] Bourdet Standard (5,000 pts): {t_std_ms:.2f} ms")
    print(f"[BENCHMARK] Bourdet Adaptive (5,000 pts): {t_adapt_ms:.2f} ms")
    
    assert len(derv_std) == n_points
    assert len(derv_adapt) == n_points
    assert t_std_ms < 100.0, "Bourdet Vectorized standard phai chay duoi 100ms"
    assert t_adapt_ms < 200.0, "Bourdet Adaptive phai chay duoi 200ms"


def test_runtime_physics_sanitation():
    """Kiem tra thoi gian chay tien xu ly loc nhieu va bao toan don dieu vat ly."""
    n_points = 5000
    t = np.linspace(0.01, 100.0, n_points)
    p = 100.0 * np.log(1.0 + 2.0 * t)
    # Chen them 50 sensor dropouts va cac buoc giat lui nho
    p[::100] = 5.0
    p += np.random.normal(0, 0.2, size=n_points)
    
    t0 = time.perf_counter()
    t_clean, p_clean, diag = sanitize_physical_pressure_data(
        t, p, is_buildup=True, remove_negatives=True, enforce_monotonic=True
    )
    t_sanitize_ms = (time.perf_counter() - t0) * 1000.0
    
    print(f"\n[BENCHMARK] Physics Sanitation (5,000 pts): {t_sanitize_ms:.2f} ms | Dropouts corrected: {diag['spikes_corrected']}")
    assert len(t_clean) > 0
    assert np.all(np.diff(p_clean) >= 0)
    assert t_sanitize_ms < 100.0, "Physics sanitation phai chay duoi 100ms"


def test_runtime_neural_inference():
    """Kiem tra thoi gian suy luan (Inference Latency) cua tung tac tu AI."""
    t = np.logspace(-2, 2, 200)
    p = 50.0 * np.log(1.0 + 10.0 * t)
    
    # 1. ResNet-1D
    r_agent = ResNetAgent(model_path="data/best_resnet1d.pth")
    # Warmup CUDA
    _ = r_agent.predict(t, p)
    t0 = time.perf_counter()
    res_r = r_agent.predict(t, p)
    t_r_ms = (time.perf_counter() - t0) * 1000.0
    
    # 2. Transformer-1D (bao gom trich xuat Attention Weights)
    t_agent = TransformerAgent(model_path="data/best_transformer.pth")
    _ = t_agent.predict(t, p)
    t0 = time.perf_counter()
    res_t = t_agent.predict(t, p)
    t_t_ms = (time.perf_counter() - t0) * 1000.0
    
    # 3. Mamba-1D (neu co)
    t_m_ms = 0.0
    if os.path.exists("data/best_mamba1d.pth"):
        m_agent = MambaAgent(model_path="data/best_mamba1d.pth")
        _ = m_agent.predict(t, p)
        t0 = time.perf_counter()
        res_m = m_agent.predict(t, p)
        t_m_ms = (time.perf_counter() - t0) * 1000.0
        
    # 4. Multi-Agent Coordinator Consensus
    coord = PTACoordinatorAgent()
    _ = coord.diagnose_consensus(t, p)
    t0 = time.perf_counter()
    diag = coord.diagnose_consensus(t, p)
    t_coord_ms = (time.perf_counter() - t0) * 1000.0
    
    print(f"\n[BENCHMARK] ResNet-1D Latency (warm):        {t_r_ms:.2f} ms")
    print(f"[BENCHMARK] Transformer-1D Latency (warm):   {t_t_ms:.2f} ms (kem Attention weights)")
    if t_m_ms > 0:
        print(f"[BENCHMARK] Mamba-1D Latency (warm):         {t_m_ms:.2f} ms")
    print(f"[BENCHMARK] Coordinator Tri-Agent (warm):    {t_coord_ms:.2f} ms")
    
    assert 'predictions' in res_r
    assert 'predictions' in res_t
    assert 'consensus_predictions' in diag
    assert diag['attention_weights'] is not None
    assert t_r_ms < 100.0, "ResNet suy luan phai < 100ms"
    assert t_t_ms < 100.0, "Transformer suy luan phai < 100ms"
    assert t_coord_ms < 400.0, "Coordinator tri-agent ensemble kem thong so vat ly phai < 400ms"


def test_runtime_active_learning_step(tmp_path):
    """Kiem tra thoi gian thuc thi vong lap hoc chu dong Active Learning (fine-tune nhe va ghi checkpoint)."""
    t = np.logspace(-1, 2, 50)
    p = 40.0 * np.log(1.0 + 8.0 * t)
    coord = PTACoordinatorAgent()
    coord.resnet_agent.model_path = str(tmp_path / "r_rt.pth")
    coord.transformer_agent.model_path = str(tmp_path / "t_rt.pth")
    if getattr(coord, "mamba_agent", None) is not None:
        coord.mamba_agent.model_path = str(tmp_path / "m_rt.pth")
    if getattr(coord, "kan_agent", None) is not None:
        coord.kan_agent.model_path = str(tmp_path / "k_rt.pth")
    feedback_file = str(tmp_path / "fb_benchmark.json")
    
    t0 = time.perf_counter()
    updated = coord.active_learning_step(
        t, p, ['WBS', 'IARF'], feedback_file=feedback_file, epochs=2, lr=1e-5
    )
    t_al_ms = (time.perf_counter() - t0) * 1000.0
    
    print(f"\n[BENCHMARK] Active Learning Step (2 Epochs fine-tune + Checkpoints): {t_al_ms:.2f} ms")
    assert 'dominant_regime' in updated
    max_al_ms = 8000.0 if str(coord.device) == 'cuda' else 20000.0
    assert t_al_ms < max_al_ms, f"Active learning step tren {coord.device} kem luu file phai hoan tat duoi {max_al_ms}ms"



def test_runtime_excel_export(tmp_path):
    """Kiem tra thoi gian tao va xuat tep Excel chua day du cong thuc tren tat ca cac sheet."""
    t = np.logspace(-2, 2, 100)
    dp = 50.0 * np.log(1.0 + 10.0 * t)
    derv = t * (500.0 / (1.0 + 10.0 * t))
    
    dummy_data = {
        'file_name': 'benchmark_well.csv',
        'curve_info': {
            't_grid': t,
            'dp_res': dp,
            'derv_res': derv
        },
        'physics_parameters': {
            'kh': 1250.0, 'k': 25.5, 'skin': 2.1, 'wellbore_storage_bbl_psi': 0.015,
            'dimensionless_storage_CD': 1200.0, 'radius_of_investigation_ft': 850.0,
            'apparent_wellbore_radius_ft': 0.045, 'fracture_half_length_ft': 150.0,
            'storativity_ratio_omega': 0.05, 'interporosity_flow_lambda': 1e-6,
            'fault_distance_ft': 350.0
        },
        'resnet_probs': {r: 0.1 for r in FLOW_REGIMES},
        'trans_probs': {r: 0.1 for r in FLOW_REGIMES},
        'mamba_probs': {r: 0.1 for r in FLOW_REGIMES},
        'consensus_probs': {r: (0.95 if r in ['WBS', 'IARF'] else 0.05) for r in FLOW_REGIMES},
        'nodal_info': {
            'q_rates': [0, 500, 1000, 1500, 2000],
            'pwf_ipr': [3500, 3100, 2600, 2000, 1200],
            'pwf_vlp': [1800, 1950, 2150, 2450, 2850]
        }
    }
    
    out_xlsx = str(tmp_path / "benchmark_formulas.xlsx")
    t0 = time.perf_counter()
    res_path = export_engineer_verification_workbook(dummy_data, out_xlsx)
    t_excel_ms = (time.perf_counter() - t0) * 1000.0
    
    print(f"\n[BENCHMARK] Excel Full Workbook Export (4 Sheets + Formulas + Chart): {t_excel_ms:.2f} ms")
    assert os.path.exists(res_path)
    assert t_excel_ms < 500.0, "Xuat file Excel day du cong thuc phai hoan tat duoi 500ms"
