"""
Training Pipeline cho Deep Learning Multi-Label Classification trên dữ liệu PTA.
Tự động phát hiện và tối ưu hóa trên phần cứng mạnh nhất (GPU CUDA / RTX 4060).
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.data.generator import generate_dataset, FLOW_REGIMES
from src.data.preprocessor import process_and_save_dataset
from src.models.cnn1d import ResNet1D, DeepSEResNet1D
from src.models.transformer import PTA1DTransformer, DeepCrossAttentionTransformer1D
from src.utils.metrics import compute_multilabel_metrics
from src.utils.hardware import print_hardware_report, configure_hardware_performance

class PTADataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

def train_model(model_name="resnet1d", num_samples=3000, epochs=25, batch_size=64, lr=1e-3, force_rebuild=False, device=None):
    # 0. Kiếm tra phần cứng & Tối ưu hóa GPU/CPU
    print_hardware_report()
    if device is None:
        device = configure_hardware_performance()
        
    print(f"⚡ Đang sử dụng thiết bị tính toán tối ưu: [{device}]")
    
    # 1. Kiểm tra và sinh dataset
    dataset_path = "e:/project/data/processed/pta_dataset.npz"
    if force_rebuild or not os.path.exists(dataset_path):
        print("Sinh tập dữ liệu synthetic Monte Carlo quy mô lớn...")
        t_D, X_raw, Y_raw = generate_dataset(num_samples=num_samples, num_points=128)
        dataset_path = process_and_save_dataset(X_raw, Y_raw, t_D, output_path=dataset_path)
    else:
        data_check = np.load(dataset_path)
        if np.isnan(data_check['X_train']).any():
            print("Phát hiện dữ liệu cũ không hợp lệ. Sinh lại dataset...")
            t_D, X_raw, Y_raw = generate_dataset(num_samples=num_samples, num_points=128)
            dataset_path = process_and_save_dataset(X_raw, Y_raw, t_D, output_path=dataset_path)
        
    data = np.load(dataset_path)
    X_train, Y_train = data['X_train'], data['Y_train']
    X_val, Y_val = data['X_val'], data['Y_val']
    X_test, Y_test = data['X_test'], data['Y_test']
    
    # Điều chỉnh batch size nếu chạy trên GPU mạnh
    if device.type == 'cuda':
        batch_size = max(batch_size, 64)
        pin_memory = True
    else:
        pin_memory = False
        
    train_loader = DataLoader(PTADataset(X_train, Y_train), batch_size=batch_size, shuffle=True, pin_memory=pin_memory)
    val_loader = DataLoader(PTADataset(X_val, Y_val), batch_size=batch_size, shuffle=False, pin_memory=pin_memory)
    test_loader = DataLoader(PTADataset(X_test, Y_test), batch_size=batch_size, shuffle=False, pin_memory=pin_memory)
    
    # 2. Khởi tạo model SOTA Công Suất Cao
    if model_name.lower() in ["resnet1d", "deep_resnet1d", "deep_se_resnet"]:
        model = DeepSEResNet1D(in_channels=2, num_classes=8, base_channels=64, dropout=0.25).to(device)
        model_display = "Deep SE-ResNet-1D (SOTA High-Capacity)"
        save_stem = "resnet1d"
    elif model_name.lower() in ["transformer", "deep_transformer", "deep_cross_transformer"]:
        model = DeepCrossAttentionTransformer1D(in_channels=2, seq_len=128, num_classes=8, d_model=128, nhead=8, num_layers=6).to(device)
        model_display = "Deep Cross-Attention Transformer (SOTA High-Capacity)"
        save_stem = "transformer"
    elif model_name.lower() == "legacy_resnet":
        model = ResNet1D(in_channels=2, num_classes=8, base_channels=32, dropout=0.3).to(device)
        model_display = "ResNet-1D Legacy Standard"
        save_stem = "resnet1d"
    elif model_name.lower() == "legacy_transformer":
        model = PTA1DTransformer(in_channels=2, seq_len=128, num_classes=8, d_model=64, nhead=4, num_layers=3, dropout=0.2).to(device)
        model_display = "PTA 1D-Transformer Legacy Standard"
        save_stem = "transformer"
    else:
        raise ValueError(f"Model {model_name} không hợp lệ.")
        
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    use_amp = (device.type == 'cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    
    best_val_f1 = -1.0
    checkpoint_path = f"e:/project/data/best_{save_stem}.pth"
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    
    print(f"\n--- BẮT ĐẦU HUẤN LUYỆN MODEL: [{model_display}] TRÊN {device} ({epochs} Epochs) ---")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for X_batch, Y_batch in train_loader:
            X_batch, Y_batch = X_batch.to(device), Y_batch.to(device)
            
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(X_batch)
                loss = criterion(logits, Y_batch)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item() * len(X_batch)
            
        scheduler.step()
        train_loss /= len(train_loader.dataset)
        
        # Validation evaluation
        model.eval()
        val_logits_list = []
        val_y_list = []
        with torch.no_grad():
            for X_batch, Y_batch in val_loader:
                X_batch = X_batch.to(device)
                logits = model(X_batch)
                val_logits_list.append(logits.cpu().numpy())
                val_y_list.append(Y_batch.numpy())
                
        val_logits = np.vstack(val_logits_list)
        val_y = np.vstack(val_y_list)
        
        metrics, _, _ = compute_multilabel_metrics(val_y, val_logits)
        val_f1 = metrics['macro_f1']
        
        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), checkpoint_path)
            
        if epoch % 5 == 0 or epoch == epochs or epoch == 1:
            print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Val Macro F1: {val_f1*100:.2f}% | Best F1: {best_val_f1*100:.2f}%")
            
    print(f"\nHuấn luyện hoàn tất! Model đã lưu tại: {checkpoint_path}")
    
    # Kiểm thử cuối cùng
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    test_logits_list = []
    test_y_list = []
    with torch.no_grad():
        for X_batch, Y_batch in test_loader:
            X_batch = X_batch.to(device)
            logits = model(X_batch)
            test_logits_list.append(logits.cpu().numpy())
            test_y_list.append(Y_batch.numpy())
            
    test_logits = np.vstack(test_logits_list)
    test_y = np.vstack(test_y_list)
    
    test_metrics, _, _ = compute_multilabel_metrics(test_y, test_logits)
    print("\n=== KẾT QUẢ EVALUATION TRÊN TEST SET ===")
    print(f"Macro F1-Score: {test_metrics['macro_f1']*100:.2f}%")
    print(f"Micro F1-Score: {test_metrics['micro_f1']*100:.2f}%")
    print(f"Precision:      {test_metrics['precision']*100:.2f}%")
    print(f"Recall:         {test_metrics['recall']*100:.2f}%")
    print(f"Exact Match Acc:{test_metrics['exact_match_acc']*100:.2f}%")
    
    for idx, regime in enumerate(FLOW_REGIMES):
        print(f" - {regime:20s}: F1 = {test_metrics['per_class_f1'][idx]*100:.2f}%")
        
    return model, test_metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="resnet1d", choices=["resnet1d", "transformer", "deep_resnet1d", "deep_transformer", "legacy_resnet", "legacy_transformer"])
    parser.add_argument("--samples", type=int, default=3000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    
    train_model(model_name=args.model, num_samples=args.samples, epochs=args.epochs, force_rebuild=args.rebuild)
