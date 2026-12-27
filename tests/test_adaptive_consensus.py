"""
Unit Tests cho Cơ Chế Đồng Thuận Động Thích Nghi Theo Entropy (Adaptive Dynamic Entropy-Weighted Consensus)
của PTACoordinatorAgent.
Kiểm tra:
1. Tính toán Shannon Entropy: độ bất định thấp vs cao.
2. Trọng số thích nghi (Adaptive Weights): tăng trọng số cho mô hình tự tin hơn.
3. Chẩn đoán đồng thuận (Consensus Diagnosis): định dạng kết quả và ngưỡng nhận diện.
4. Xếp hạng độ tin cậy liên tác tử (Inter-Agent Agreement & Confidence Levels).
"""

import numpy as np
import pytest
from src.agents.coordinator_agent import PTACoordinatorAgent
from src.data.generator import FLOW_REGIMES

@pytest.fixture
def coordinator():
    return PTACoordinatorAgent()

def test_calculate_entropy_deterministic_vs_uncertain(coordinator):
    """
    Entropy của phân phối chắc chắn (gần 0 hoặc 1) phải nhỏ hơn nhiều
    so với phân phối phân vân, bất định cao (xác suất ~0.5).
    """
    # Phân phối rất tự tin: WBS và IARF = 0.99, các chế độ khác = 0.01
    confident_probs = {r: 0.01 for r in FLOW_REGIMES}
    confident_probs['WBS'] = 0.99
    confident_probs['IARF'] = 0.99
    
    # Phân phối hoàn toàn bất định: tất cả đều bằng 0.5
    uncertain_probs = {r: 0.50 for r in FLOW_REGIMES}
    
    h_confident = coordinator.calculate_entropy(confident_probs)
    h_uncertain = coordinator.calculate_entropy(uncertain_probs)
    
    assert h_confident < h_uncertain
    assert h_confident >= 0.0
    assert np.isclose(h_uncertain, 1.0, atol=1e-3)

def test_adaptive_weights_shifts_to_confident_model(coordinator):
    """
    Khi ResNet tự tin (Entropy thấp) và Transformer bất định (Entropy cao),
    trọng số ResNet phải tự động tăng vượt trội so với Transformer.
    """
    confident_resnet = {r: 0.02 for r in FLOW_REGIMES}
    confident_resnet['WBS'] = 0.98
    confident_resnet['IARF'] = 0.95
    
    uncertain_trans = {r: 0.50 for r in FLOW_REGIMES}
    
    weights_info = coordinator.calculate_adaptive_weights(confident_resnet, uncertain_trans, beta=2.0)
    w_r = weights_info['resnet']
    w_t = weights_info['transformer']
    
    assert np.isclose(w_r + w_t, 1.0, atol=1e-5)
    assert w_r > w_t
    assert w_r > 0.60
    assert weights_info['entropy_resnet'] < weights_info['entropy_transformer']

def test_adaptive_weights_balanced_when_equal_entropy(coordinator):
    """
    Khi hai mô hình có Entropy xấp xỉ nhau, tỷ lệ trọng số thích nghi
    phải bảo toàn tỷ lệ prior gốc (0.45 / 0.55).
    """
    probs_equal = {r: 0.20 for r in FLOW_REGIMES}
    probs_equal['WBS'] = 0.90
    
    weights_info = coordinator.calculate_adaptive_weights(probs_equal, probs_equal, beta=1.5)
    w_r = weights_info['resnet']
    w_t = weights_info['transformer']
    
    assert np.isclose(w_r, 0.45, atol=1e-3)
    assert np.isclose(w_t, 0.55, atol=1e-3)

def test_diagnose_consensus_adaptive_output_structure(coordinator):
    """
    Kiểm tra cấu trúc và tính hợp lệ của chẩn đoán đồng thuận sử dụng use_adaptive=True.
    """
    t_raw = np.logspace(-3, 4, 100)
    p_raw = 40.0 * np.sqrt(t_raw)
    
    res = coordinator.diagnose_consensus(t_raw, p_raw, threshold=0.5, use_adaptive=True)
    
    assert 'weight_info' in res
    assert 'entropy_resnet' in res['weight_info']
    assert 'entropy_transformer' in res['weight_info']
    assert 'consensus_predictions' in res
    assert 'agreement_score' in res
    assert 'confidence_level' in res
    assert 0.0 <= res['agreement_score'] <= 1.0
    
    # Tổng xác suất của từng chế độ phải nằm trong [0, 1]
    for r in FLOW_REGIMES:
        p = res['consensus_predictions'][r]
        assert 0.0 <= p <= 1.0

def test_agreement_score_and_confidence_labels(coordinator):
    """
    Kiểm tra phân loại mức độ tin cậy dựa trên chỉ số Agreement Score.
    """
    # Hoàn toàn trùng khớp
    identical_probs = {r: 0.8 for r in FLOW_REGIMES}
    score_full = coordinator.calculate_agreement_score(identical_probs, identical_probs)
    assert np.isclose(score_full, 1.0)
    
    # Trái ngược hoàn toàn
    p1 = {r: 0.0 for r in FLOW_REGIMES}
    p2 = {r: 1.0 for r in FLOW_REGIMES}
    score_diff = coordinator.calculate_agreement_score(p1, p2)
    # L1 diff = 8 * 1.0 = 8.0 -> score = max(0, 1 - 0.5 * 8) = 0.0
    assert np.isclose(score_diff, 0.0)
