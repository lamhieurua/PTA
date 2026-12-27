"""
Bộ kiểm thử đơn vị cho Mô hình Mamba-1D (Selective State Space) và PINN Loss.
Kiểm tra:
1. Kiến trúc MambaSSM1D và BiMambaBlock1D (Forward pass tensor shapes).
2. PetroleumPINNLoss: Ràng buộc độ dốc hình học Bourdet và quan hệ nhân quả.
3. MambaAgent: Dự đoán, tính toán Shannon Entropy và fine-tune với PINN Loss.
"""

import pytest
import torch
import numpy as np

from src.models.mamba1d import MambaSSM1D, BiMambaBlock1D
from src.models.pinn_loss import PetroleumPINNLoss
from src.agents.mamba_agent import MambaAgent


def test_mamba_ssm_forward_shape():
    batch_size = 4
    seq_len = 128
    num_classes = 8
    model = MambaSSM1D(in_channels=2, seq_len=seq_len, num_classes=num_classes, d_model=64, num_layers=2)
    model.eval()

    x = torch.randn(batch_size, 2, seq_len)
    with torch.no_grad():
        logits = model(x)

    assert logits.shape == (batch_size, num_classes)
    assert not torch.isnan(logits).any()


def test_bimamba_block_forward():
    batch_size = 2
    seq_len = 32
    d_model = 32
    block = BiMambaBlock1D(d_model=d_model, d_state=8, expand=2)
    block.eval()

    x = torch.randn(batch_size, seq_len, d_model)
    with torch.no_grad():
        out = block(x)

    assert out.shape == (batch_size, seq_len, d_model)


def test_pinn_loss_physics_penalties():
    criterion = PetroleumPINNLoss(bce_weight=1.0, slope_weight=0.2, causality_weight=0.1)

    batch_size = 2
    num_classes = 8
    seq_len = 128

    logits = torch.randn(batch_size, num_classes, requires_grad=True)
    targets = torch.zeros(batch_size, num_classes)
    targets[:, 0] = 1.0  # WBS
    targets[:, 3] = 1.0  # IARF

    # Giả lập đường cong [B, 2, L]
    t = torch.linspace(0.1, 100.0, seq_len)
    dp = torch.log(t) + 1.0
    der = torch.ones(seq_len) * 0.5  # Plateau IARF
    x_curves = torch.zeros(batch_size, 2, seq_len)
    x_curves[:, 0, :] = dp
    x_curves[:, 1, :] = der

    loss, breakdown = criterion(logits, targets, x_curves=x_curves)

    assert loss > 0
    assert 'total_loss' in breakdown
    assert 'bce_loss' in breakdown
    assert 'slope_physics_loss' in breakdown
    assert 'causality_loss' in breakdown

    # Kiểm tra backward autograd
    loss.backward()
    assert logits.grad is not None


def test_mamba_agent_prediction_and_entropy():
    agent = MambaAgent(model_path="e:/project/data/non_existent.pth")
    assert agent.agent_name == "Mamba-1D State Space Expert"

    t = np.logspace(-2, 3, 100)
    p = np.log(t) + 2000.0

    res = agent.predict(t, p, threshold=0.4, L_factor=0.25)
    assert 'probabilities' in res
    assert len(res['probabilities']) == 8
    assert 'entropy' in res
    assert res['entropy'] >= 0.0
    assert 'dominant_regime' in res
    assert 'dp_res' in res
    assert len(res['dp_res']) == 128


def test_mamba_agent_fine_tune_step():
    agent = MambaAgent(model_path="e:/project/data/non_existent.pth")
    optimizer = torch.optim.AdamW(agent.model.parameters(), lr=1e-3)
    pinn_criterion = PetroleumPINNLoss()

    x_b = torch.randn(4, 2, 128).to(agent.device)
    y_b = torch.zeros(4, 8).to(agent.device)
    y_b[:, 0] = 1.0

    loss_val = agent.fine_tune_step(x_b, y_b, optimizer, criterion=pinn_criterion)
    assert loss_val > 0.0
    assert not np.isnan(loss_val)
