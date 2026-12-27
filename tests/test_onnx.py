"""
Bộ kiểm thử đơn vị cho Mô-đun Xuất ONNX & Lượng Tử Hóa INT8 (Cross-Hardware Engine).
"""

import os
import pytest
import numpy as np
import torch

from src.models.cnn1d import DeepSEResNet1D
from src.models.transformer import DeepCrossAttentionTransformer1D
from src.models.onnx_exporter import (
    export_pytorch_to_onnx,
    quantize_onnx_model_int8,
    ONNXInferenceSession,
    HAS_ONNX
)


@pytest.mark.skipif(not HAS_ONNX, reason="Bỏ qua nếu thiếu thư viện onnxruntime")
def test_export_and_quantize_resnet_onnx(tmp_path):
    model = DeepSEResNet1D(in_channels=2, num_classes=8, base_channels=32, dropout=0.0)
    model.eval()

    onnx_file = str(tmp_path / "test_res.onnx")
    onnx_int8_file = str(tmp_path / "test_res_int8.onnx")

    # 1. Xuất ONNX
    export_pytorch_to_onnx(model, onnx_file, input_shape=(1, 2, 128))
    assert os.path.exists(onnx_file)
    assert os.path.getsize(onnx_file) > 1000

    # 2. Lượng tử hóa INT8
    int8_path = quantize_onnx_model_int8(onnx_file, onnx_int8_file)
    assert int8_path is not None
    assert os.path.exists(int8_path)
    # File INT8 phải nhẹ hơn FP32 đáng kể
    assert os.path.getsize(int8_path) < os.path.getsize(onnx_file)

    # 3. Phiên suy luận ONNX Runtime
    session = ONNXInferenceSession(int8_path)
    x = np.random.randn(2, 2, 128).astype(np.float32)
    probs = session.predict_probabilities(x)
    assert probs.shape == (2, 8)
    np.testing.assert_allclose(np.sum(probs, axis=1), [1.0, 1.0], rtol=1e-5)


@pytest.mark.skipif(not HAS_ONNX, reason="Bỏ qua nếu thiếu thư viện onnxruntime")
def test_export_and_quantize_transformer_onnx(tmp_path):
    model = DeepCrossAttentionTransformer1D(in_channels=2, seq_len=128, num_classes=8, d_model=64, nhead=4, num_layers=2)
    model.eval()

    onnx_file = str(tmp_path / "test_trans.onnx")
    onnx_int8_file = str(tmp_path / "test_trans_int8.onnx")

    export_pytorch_to_onnx(model, onnx_file, input_shape=(1, 2, 128))
    assert os.path.exists(onnx_file)

    int8_path = quantize_onnx_model_int8(onnx_file, onnx_int8_file)
    assert int8_path is not None
    assert os.path.exists(int8_path)

    session = ONNXInferenceSession(int8_path)
    x = np.random.randn(1, 2, 128).astype(np.float32)
    logits = session.predict_logits(x)
    assert logits.shape == (1, 8)
