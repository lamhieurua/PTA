"""
Unit tests cho mô hình Wavelet-KAN và WaveletKANAgent.
Kiểm tra forward pass, hình dạng tensor [B, 8], phân phối xác suất và bước fine-tune.
"""

import numpy as np
import torch
import pytest

from src.models.wavelet_kan import WaveletKAN1D, WaveletLinear1D
from src.agents.wavelet_agent import WaveletKANAgent


def test_wavelet_linear_forward():
    layer = WaveletLinear1D(in_features=16, out_features=32, wavelet_type="mexican_hat")
    x = torch.randn(4, 16)
    out = layer(x)
    assert out.shape == (4, 32)
    assert not torch.isnan(out).any()


def test_wavelet_kan_model_forward():
    model = WaveletKAN1D(in_channels=2, seq_len=128, num_classes=8, hidden_dim=32)
    x = torch.randn(2, 2, 128)
    logits = model(x)
    assert logits.shape == (2, 8)
    assert not torch.isnan(logits).any()


def test_wavelet_agent_prediction_and_fine_tune():
    agent = WaveletKANAgent(model_path=None, device="cpu")
    x = np.random.randn(2, 128).astype(np.float32)
    probs = agent.predict_proba(x)
    assert probs.shape == (1, 8)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)

    y_target = np.array([1, 0, 0, 1, 0, 0, 0, 0], dtype=np.float32)
    loss = agent.fine_tune_step(x, y_target, epochs=2, lr=1e-4)
    assert isinstance(loss, float)
    assert loss >= 0.0
