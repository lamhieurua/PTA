"""
Unit Tests cho Neural Network Architectures (ResNet1D va Transformer Encoder).
"""

import torch
import pytest
from src.models.cnn1d import ResNet1D
from src.models.transformer import PTA1DTransformer

def test_resnet1d_forward_shape():
    batch_size = 4
    seq_len = 128
    x = torch.randn(batch_size, 2, seq_len)
    
    model = ResNet1D(in_channels=2, num_classes=8)
    logits = model(x)
    
    assert logits.shape == (batch_size, 8)
    assert not torch.isnan(logits).any()

def test_transformer_forward_shape():
    batch_size = 4
    seq_len = 128
    x = torch.randn(batch_size, 2, seq_len)
    
    model = PTA1DTransformer(in_channels=2, seq_len=seq_len, num_classes=8)
    logits = model(x)
    
    assert logits.shape == (batch_size, 8)
    assert not torch.isnan(logits).any()
