"""
Explainability Module: Integrated Gradients cho 1D Neural Networks (ResNet1D & Transformer).
Xác định mức độ đóng góp (feature attribution / importance) của từng điểm thời gian trên đường áp suất và đạo hàm Bourdet đối với kết quả nhận diện chế độ dòng chảy.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt

def compute_integrated_gradients_1d(model, input_tensor, target_class_idx, steps=50, baseline=None):
    """
    Tính Integrated Gradients cho 1 mẫu 1D Tensor: [1, 2, Seq_Len].
    
    Parameters:
    -----------
    model : nn.Module
    input_tensor : torch.Tensor [1, 2, Seq_Len]
    target_class_idx : int (chỉ số lớp cần giải thích)
    steps : int (số bước Riemann sum interpolation)
    baseline : torch.Tensor (mẫu nền baseline, mặc định 0 tensor)
    
    Returns:
    --------
    attributions : np.ndarray shape [2, Seq_Len]
    """
    model.eval()
    if baseline is None:
        baseline = torch.zeros_like(input_tensor)
        
    # Tạo các bước nội suy tuyến tính từ baseline đến input
    scaled_inputs = [baseline + (float(i) / steps) * (input_tensor - baseline) for i in range(steps + 1)]
    scaled_inputs = torch.cat(scaled_inputs, dim=0).requires_grad_(True) # [steps+1, 2, Seq_Len]
    
    # Forward pass
    logits = model(scaled_inputs)
    target_logits = logits[:, target_class_idx]
    
    # Backward pass để lấy gradients
    grads = torch.autograd.grad(torch.unbind(target_logits), scaled_inputs)[0]
    
    # Riemann approximation
    avg_grads = torch.mean(grads[:-1], dim=0) # [2, Seq_Len]
    delta = input_tensor.squeeze(0) - baseline.squeeze(0) # [2, Seq_Len]
    
    attributions = (delta * avg_grads).detach().cpu().numpy()
    return attributions

def plot_integrated_gradients_1d(t_grid, p_D, p_prime, attributions, class_name, save_path=None):
    """
    Vẽ biểu đồ Log-Log Diagnostic Plot phủ dải màu Feature Importance (Integrated Gradients).
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    attr_p = attributions[0, :]
    attr_dp = attributions[1, :]
    
    # Normalizing attribution visualization
    attr_dp_norm = (attr_dp - attr_dp.min()) / (attr_dp.max() - attr_dp.min() + 1e-8)
    
    # Plot 1: Pressure & Bourdet Derivative
    ax1.loglog(t_grid, p_D, 'b.-', label=r'Pressure Change $\Delta p$')
    ax1.loglog(t_grid, p_prime, 'r.-', label=r'Bourdet Derivative $\Delta p\'$')
    ax1.set_ylabel(r'Dimensionless Pressure $\Delta p_D, \Delta p_D\'$')
    ax1.set_title(f'Feature Attribution (Integrated Gradients — Gợi ý soi xét vùng chú ý, không phải bằng chứng nhân quả duy nhất) - Target Class: {class_name}', fontsize=11, fontweight='bold')
    ax1.grid(True, which="both", ls="--", alpha=0.5)
    ax1.legend()
    
    # Plot 2: Importance Bar / Gradient Map over time
    ax2.bar(np.log10(t_grid), attr_dp, width=0.03, color='crimson', alpha=0.7, label=r'Bourdet Derivative Attribution')
    ax2.set_xlabel(r'Log10(Dimensionless Time $t_D$)')
    ax2.set_ylabel('Attribution Importance')
    ax2.grid(True, ls="--", alpha=0.5)
    ax2.legend()
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    return fig
