"""
Unit & Integration Tests cho Hệ Thống Vật Lý Vỉa AI và SOTA Deep Models.
Kiểm thử ước tính thông số động học vỉa, phân đoạn timeline dòng chảy,
và kiến trúc Deep SE-ResNet-1D / Deep Multi-Head Cross-Attention Transformer.
"""

import os
import pytest
import numpy as np
import torch

from src.models.cnn1d import DeepSEResNet1D, SEBlock1D, MultiScaleDilatedConv1D
from src.models.transformer import DeepCrossAttentionTransformer1D, ConvTokenizer1D
from src.utils.physics_parameters import (
    estimate_reservoir_parameters,
    detect_regime_timeline,
    generate_ai_executive_summary
)
from src.agents.coordinator_agent import PTACoordinatorAgent

def test_deep_se_resnet_architecture():
    """Kiểm tra forward pass và tính toán gradient của DeepSEResNet1D."""
    model = DeepSEResNet1D(in_channels=2, num_classes=8, base_channels=32, dropout=0.1)
    model.eval()
    
    x = torch.randn(3, 2, 128)
    out = model(x)
    assert out.shape == (3, 8), f"Expected shape (3, 8), got {out.shape}"
    
    # Feature extractor test
    feats = model.extract_features(x)
    assert feats.shape == (3, 32 * 8 * 2), f"Expected feature shape (3, {32*16}), got {feats.shape}"
    
    # Backprop test
    model.train()
    logits = model(x)
    loss = logits.sum()
    loss.backward()
    
    # Check gradients exist
    assert model.stem.b1[0].weight.grad is not None

def test_deep_transformer_architecture_and_attention():
    """Kiểm tra forward pass và trích xuất attention weights của DeepCrossAttentionTransformer1D."""
    model = DeepCrossAttentionTransformer1D(
        in_channels=2, seq_len=128, num_classes=8, d_model=64, nhead=4, num_layers=2
    )
    model.eval()
    
    x = torch.randn(2, 2, 128)
    out = model(x)
    assert out.shape == (2, 8), f"Expected shape (2, 8), got {out.shape}"
    
    # Test attention weights
    attn = model.get_attention_weights(x)
    assert attn.shape == (2, 128), f"Expected shape (2, 128), got {attn.shape}"
    # Softmax sums to 1 across sequence
    sum_attn = attn.sum(dim=-1)
    assert torch.allclose(sum_attn, torch.ones_like(sum_attn), atol=1e-4)

def test_physics_parameters_estimation():
    """Kiểm tra các công thức ước tính thông số động học vỉa (kh, k, S, C, r_inv)."""
    t = np.logspace(-2, 2, 100)
    # Khởi tạo đường cong áp suất tổng hợp có bình nguyên đạo hàm
    p = 3000.0 - 50.0 * np.log(1.0 + 10.0 * t)
    dp = np.abs(p[0] - p)
    der = np.full_like(t, 25.0) # Flat derivative = 25 psi
    
    regimes = ['WBS', 'IARF', 'Sealing_Fault']
    params = estimate_reservoir_parameters(t, dp, der, regimes, q_bpd=1000.0, B_rb_stb=1.25, mu_cp=1.0, h_ft=50.0)
    
    assert 'kh' in params
    assert 'k' in params
    assert 'skin' in params
    assert 'wellbore_storage_bbl_psi' in params
    assert 'radius_of_investigation_ft' in params
    assert 'radius_of_investigation_m' in params
    
    # Permeability-thickness: kh = (141.2 * q * B * mu) / (2 * der_iarf)
    expected_kh = (141.2 * 1000.0 * 1.25 * 1.0) / (2.0 * 25.0)
    assert np.isclose(params['kh'], expected_kh, rtol=0.05)
    assert params['k'] == round(params['kh'] / 50.0, 2)
    assert params['radius_of_investigation_m'] > 0
    assert np.isfinite(params['skin'])

def test_regime_timeline_detection():
    """Kiểm tra phân đoạn tiến trình thời gian của các chế độ dòng chảy."""
    t = np.logspace(-2, 2, 100)
    p = 2500.0 - 40.0 * np.log(1.0 + 8.0 * t)
    der = np.ones_like(t) * 20.0
    
    regimes = ['WBS', 'IARF']
    timeline = detect_regime_timeline(t, p, der, regimes)
    
    assert isinstance(timeline, dict)
    assert 'IARF' in timeline
    assert 'time_range_hours' in timeline['IARF']
    tr = timeline['IARF']['time_range_hours']
    assert tr[0] >= t[0] and tr[1] <= t[-1]
    assert tr[1] > tr[0]

def test_ai_executive_summary_content():
    """Kiểm tra nội dung tóm tắt tiếng Việt của AI Expert."""
    regimes = ['WBS', 'IARF']
    params = {
        'kh': 1500.0,
        'k': 30.0,
        'skin': 1.5,
        'radius_of_investigation_m': 350.0
    }
    timeline = {'IARF': {'time_range_hours': [0.1, 10.0], 'phase': 'Middle-time'}}
    
    summary = generate_ai_executive_summary(regimes, params, timeline, 95.0)
    assert isinstance(summary, str)
    assert "95.0%" in summary
    assert "1500.0 mD.ft" in summary or "1500" in summary
    assert "350.0 mét" in summary or "350" in summary
    assert "Hệ thống Đa Tác Tử AI" in summary

def test_coordinator_full_physics_integration():
    """Kiểm tra điều phối viên PTACoordinatorAgent tích hợp trọn vẹn thông số vỉa và timeline."""
    coord = PTACoordinatorAgent()
    t = np.logspace(-2, 2, 80)
    p = 2800.0 - 35.0 * np.log(1.0 + 12.0 * t)
    
    res = coord.diagnose_consensus(t, p)
    assert 'physics_parameters' in res
    assert 'timeline' in res
    assert 'executive_summary' in res
    assert res['physics_parameters']['kh'] > 0
    assert len(res['executive_summary']) > 50
    assert res['dominant_regime'] in coord.flow_regimes
