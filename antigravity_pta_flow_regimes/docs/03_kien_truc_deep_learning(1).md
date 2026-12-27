# 03. Thiết kế Kiến trúc Deep Learning

## 1. Định dạng Đầu vào (Input Representation)
Có hai hướng tiếp cận chính:

### Cách 1: Chuỗi thời gian 1D (Khuyến nghị cho bài toán định lượng)
- Kích thước Tensor: `[Batch_Size, 2, L]`, trong đó:
  - Kênh 0: $\log_{10}(\Delta p)$
  - Kênh 1: $\log_{10}(\Delta p')$
  - $L$: Số điểm lấy mẫu logarit đồng khoảng cách ($L = 128$ hoặc $256$).

### Cách 2: Ảnh biểu đồ chẩn đoán 2D (Computer Vision)
- Xuất đồ thị Log-Log thành ảnh RGB $224 \times 224$.
- Sử dụng mô hình tiền huấn luyện (Pretrained ResNet18, EfficientNet-B0).

---

## 2. Các Kiến trúc Mô hình 1D Đề xuất

```
[Input: (Batch, 2, 128)]
         │
         ▼
┌──────────────────┐
│  Conv1D Block 1  │ -> Conv1d(32, k=5) + BatchNorm + ReLU + MaxPool1d
└──────────────────┘
         │
         ▼
┌──────────────────┐
│  Conv1D Block 2  │ -> Conv1d(64, k=5) + BatchNorm + ReLU + MaxPool1d
└──────────────────┘
         │
         ▼
┌──────────────────┐
│ Residual / Bi-GRU│ -> 2 lớp Bidirectional GRU (Hidden=64) bắt liên kết pha
└──────────────────┘
         │
         ▼
┌──────────────────┐
│ Attention Layer  │ -> Self-Attention tập trung vào các đoạn đặc trưng
└──────────────────┘
         │
         ▼
┌──────────────────┐
│  Dense Output    │ -> Multi-label Sigmoid hoặc Time-step Softmax
└──────────────────┘
```

## 3. Hàm mất mát & Tối ưu
- **Hàm mất mát:** `BCEWithLogitsLoss` (phân loại nhãn xuất hiện) hoặc `CrossEntropyLoss` (phân loại từng điểm chuỗi).
- **Optimizer:** `AdamW` với learning rate ban đầu $10^{-3}$, kèm `CosineAnnealingLR`.
