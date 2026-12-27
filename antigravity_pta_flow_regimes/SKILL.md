---
name: pta-flow-regime-recognition
description: Hướng dẫn và tiêu chuẩn cho Agent thực hiện đề tài Ứng dụng Deep Learning và Dữ liệu mô phỏng để tự động nhận diện chế độ dòng chảy trong Phân tích Áp suất Chuyển tiếp (Well Test Analysis / PTA).
version: 1.0.0
author: Well Testing & DL Research Team
tags:
  - petroleum-engineering
  - well-testing
  - pressure-transient-analysis
  - bourdet-derivative
  - deep-learning
  - 1d-cnn
  - transformer
---

# Well Test Analysis (PTA) Flow Regime Recognition Skill

## 1. Mục tiêu & Phạm vi (Scope & Objective)
Skill này cung cấp chỉ dẫn kỹ thuật và quy trình chuẩn cho Agent trong Google Antigravity nhằm:
- Xây dựng pipeline sinh dữ liệu mô phỏng áp suất chuyển tiếp ($\Delta p$) và đạo hàm Bourdet ($\Delta p'$).
- Tiền xử lý, chuẩn hóa không chiều và phân đoạn các chế độ dòng chảy (Flow Regimes).
- Thiết kế, huấn luyện và đánh giá các mô hình Deep Learning (1D-CNN, Bi-LSTM, Transformer, 2D-CNN Diagnostic Plot).
- Đánh giá khả năng suy luận, độ tin cậy và thử nghiệm trên dữ liệu giếng thực tế.

---

## 2. Tiêu chuẩn Kỹ thuật Dầu khí (Domain Knowledge Standards)
Agent phải tuân thủ nghiêm ngặt các định nghĩa vật lý vỉa và thử vỉa:
1. **Đạo hàm Bourdet:**
   $$\Delta p' = \frac{d(\Delta p)}{d(\ln \Delta t)} = \Delta t \cdot \frac{d(\Delta p)}{d(\Delta t)}$$
2. **Các chế độ dòng chảy chuẩn trên biểu đồ Log-Log:**
   - **Wellbore Storage (Tích lũy giếng):** Độ dốc $1:1$ ($\Delta p \propto \Delta t$ và $\Delta p' \propto \Delta t$).
   - **Fracture Linear Flow (Dòng chảy tuyến tính vết nứt):** Độ dốc $1:2$ trên cả $\Delta p$ và $\Delta p'$.
   - **Bilinear Flow (Dòng chảy song tuyến tính):** Độ dốc $1:4$ trên cả $\Delta p$ và $\Delta p'$.
   - **Radial Flow / IARF (Dòng chảy tỏa tròn vô hạn):** Đường nằm ngang hoàn toàn trên đường cong đạo hàm ($\Delta p' = const = \frac{141.2 q B \mu}{2 k h}$).
   - **Spherical / Hemispherical Flow (Dòng chảy bán cầu):** Độ dốc âm $-1:2$ trên đạo hàm.
   - **Dual Porosity (Vỉa nứt nẻ đôi Warren-Root):** Xuất hiện đoạn võng chữ "V" hoặc "U" trên đường đạo hàm (tham số $\omega$ và $\lambda$).
   - **Closed Boundary / Pseudo-steady State (Biên kín):** Đường đạo hàm dốc đứng lên theo tỉ lệ $1:1$.
   - **Constant Pressure Boundary (Biên duy trì áp suất):** Đạo hàm đổ dốc cắm thẳng xuống trục hoành.

---

## 3. Quy trình làm việc của Agent (Agent Workflow)

### Bước 1: Khởi tạo & Kiểm tra Môi trường
- Ngôn ngữ: Python 3.10+
- Thư viện cốt lõi: `numpy`, `scipy`, `pandas`, `torch` (hoặc `tensorflow`), `matplotlib`, `scikit-learn`.
- Đọc các tài liệu hướng dẫn trong thư mục `docs/`.

### Bước 2: Sinh dữ liệu mô phỏng (Synthetic Generation)
- Chạy module trong `scripts/simulate_bourdet.py`.
- Tạo tối thiểu $10.000$ mẫu với phân phối tham số ngẫu nhiên (Monte Carlo):
  - $k$ (permeability): $[0.1, 1000]$ mD (log-uniform).
  - $C_D$ (dimensionless storage): $[10^1, 10^6]$.
  - $s$ (skin factor): $[-3, 20]$.
  - $\omega$ (storativity ratio): $[10^{-4}, 10^{-1}]$.
  - $\lambda$ (interporosity flow coefficient): $[10^{-9}, 10^{-3}]$.
- Thêm nhiễu Gaussian ($\sigma \in [0.01, 0.05]$) để kiểm thử độ bền.

### Bước 3: Chuẩn hóa & Gán nhãn (Feature Engineering)
- Chuyển đổi sang hệ trục logarit đồng khoảng cách thời gian ($N = 100$ hoặc $200$ điểm).
- Chuẩn hóa Min-Max trên dải $[0, 1]$ cho từng đường cong hoặc chuẩn hóa z-score theo log-scale.
- Nhãn: Phân loại đa nhãn (Multi-label) hoặc bài toán Semantic Segmentation 1D theo từng mốc thời gian.

### Bước 4: Xây dựng & Tinh chỉnh Mô hình
- Ưu tiên triển khai baseline 1D-CNN (ResNet-1D).
- Đánh giá mô hình bằng Macro F1-score, Precision, Recall và Confusion Matrix.
- Sử dụng Grad-CAM / Integrated Gradients để đối chiếu vùng chú ý của mạng với các đặc trưng giải tích.

---

## 4. Ràng buộc & Lưu ý cốt lõi (Constraints & Best Practices)
- **Không ảo tưởng dữ liệu:** Luôn kiểm tra tính vật lý của đường cong giải tích (đạo hàm không thể có giá trị âm đối với drawdown trong điều kiện bình thường).
- **Tránh rò rỉ dữ liệu (Data Leakage):** Chia tập train/val/test trước khi áp dụng bất kỳ bước chuẩn hóa nhóm nào.
- **Code sạch, có docstring:** Mọi hàm trong `scripts/` phải có chú thích input/output và công thức liên quan.
