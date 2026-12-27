"""
Unit Tests cho PTA Autonomous Agents (ResNetAgent, TransformerAgent va PTACoordinatorAgent).
"""

import numpy as np
import pytest
import torch

from src.agents.resnet_agent import ResNetAgent
from src.agents.transformer_agent import TransformerAgent
from src.agents.coordinator import PTACoordinatorAgent

def test_resnet_agent_predict():
    agent = ResNetAgent()
    t_raw = np.logspace(-3, 5, 100)
    p_raw = 50.0 * np.sqrt(t_raw)
    
    res = agent.predict(t_raw, p_raw)
    assert res['agent'] == "ResNet-1D Flow Regime Expert"
    assert 'predictions' in res
    assert len(res['predictions']) == 8
    assert 'detected_regimes' in res

def test_transformer_agent_predict():
    agent = TransformerAgent()
    t_raw = np.logspace(-3, 5, 100)
    p_raw = 50.0 * np.sqrt(t_raw)
    
    res = agent.predict(t_raw, p_raw)
    assert res['agent'] == "Transformer-1D Flow Regime Expert"
    assert 'predictions' in res
    assert len(res['predictions']) == 8

def test_coordinator_consensus():
    coord = PTACoordinatorAgent()
    t_raw = np.logspace(-3, 5, 100)
    p_raw = 50.0 * np.sqrt(t_raw)
    
    res = coord.diagnose_consensus(t_raw, p_raw)
    assert 'consensus_predictions' in res
    assert 'agreement_score' in res
    assert 0.0 <= res['agreement_score'] <= 1.0
    assert 'resnet_expert' in res['agent_details']
    assert 'transformer_expert' in res['agent_details']

def test_agent_fine_tune(tmp_path):
    coord = PTACoordinatorAgent()
    coord.resnet_agent.model_path = str(tmp_path / "r.pth")
    coord.transformer_agent.model_path = str(tmp_path / "t.pth")
    if getattr(coord, "mamba_agent", None) is not None:
        coord.mamba_agent.model_path = str(tmp_path / "m.pth")
    if getattr(coord, "kan_agent", None) is not None:
        coord.kan_agent.model_path = str(tmp_path / "k.pth")
    X_fake = np.random.randn(10, 2, 128).astype(np.float32)
    Y_fake = np.random.choice([0.0, 1.0], size=(10, 8)).astype(np.float32)
    
    ok = coord.auto_fine_tune_all(X_fake, Y_fake, epochs=1, batch_size=4)
    assert ok is True
