# Skill Specification: PTA Flow Regime Identification Agent (Antigravity Upgrade)

## 1. Skill Metadata & Overview
- **Skill Name**: `pta-flow-regime-identification`
- **Version**: `2.0.0-Antigravity`
- **Category**: `Petroleum Engineering / Artificial Intelligence / Well Testing`
- **Target Framework**: `Antigravity AI Agent System`
- **Description**: Skill tự động hóa end-to-end quy trình Nhận diện Chế độ Dòng chảy (Flow Regime Identification) trong Phân tích Áp suất Chuyển tiếp (Pressure Transient Analysis - PTA / Well Testing). Sử dụng dữ liệu mô phỏng Laplace-Stehfest, đạo hàm Bourdet, mô hình học sâu kép (1D-ResNet + 1D-Transformer) và hệ thống Multi-Agent AI tăng tốc GPU NVIDIA RTX 4060.

---

## 2. Multi-Agent System Architecture
Hệ thống vận hành dựa trên 3 Agents phối hợp linh hoạt theo cơ chế đồng thuận (Ensemble Consensus):

### 2.1. ResNetAgent (`src/agents/resnet_agent.py`)
- **Vai trò**: Chuyên gia phân tích đặc trưng hình dáng đường áp suất ($\Delta p$) và đường đạo hàm Bourdet ($\Delta p'$) cục bộ (Local shape & slope features).
- **Kiến trúc**: 1D Convolutional ResNet với Residual Connections.
- **Nhiệm vụ**: Phát hiện nhanh các dải độ dốc đặc trưng ($1:1$, $1:2$, $1:4$, nằm ngang) và các biến đổi đường cong biên.

### 2.2. TransformerAgent (`src/agents/transformer_agent.py`)
- **Vai trò**: Chuyên gia trích xuất mối quan hệ phụ thuộc chuỗi thời gian toàn cục (Global time-sequence attention).
- **Kiến trúc**: 1D-Transformer Encoder với Multi-Head Self-Attention.
- **Nhiệm vụ**: Đánh giá sự chuyển tiếp liên tục giữa các giai đoạn Early-time, Middle-time và Late-time, học ngữ cảnh toàn đồ thị Log-Log.

### 2.3. PTACoordinatorAgent (`src/agents/coordinator.py`)
- **Vai trò**: Tổng hợp dự đoán từ các Sub-Agents, tính điểm tin cậy và quyết định kết quả cuối cùng.
- **Thuật toán**: Weighted Soft Voting Ensemble.
- **Chỉ số kiểm soát**: `Inter-Agent Agreement Score` (Độ đồng thuận giữa các Agent):
  $$\text{Agreement Score} = 1 - \frac{1}{2} \sum_{k=1}^{K} |P_{\text{ResNet}}(k) - P_{\text{Transformer}}(k)|$$
- **Hành động**:
  - Nếu Agreement $\ge 80\%$: Chấp nhận kết quả với nhãn HIGH CONFIDENCE.
  - Nếu Agreement $< 80\%$: Kích hoạt cơ chế Fine-Tuning / Human-in-the-loop review.

---

## 3. Flow Regimes Taxonomy (8 Chế độ Dòng chảy)
Skill quy định nhận diện chính xác 8 chế độ dòng chảy chuẩn mực trong kỹ thuật thử giếng:

| STT | Chế độ Dòng chảy (Flow Regime) | Giai đoạn (Region) | Đặc trưng Đạo hàm Bourdet ($\Delta p'$) | Biểu thức Toán học / Slope |
|:---:|:---|:---:|:---|:---|
| **1** | Wellbore Storage (WBS) | Early-time | Đường $\Delta p$ và $\Delta p'$ trùng nhau, độ dốc $1:1$ | $\Delta p' \propto t^1$ |
| **2** | Fracture Linear Flow | Early-time | Đạo hàm tăng với độ dốc $1:2$ | $\Delta p' \propto t^{0.5}$ |
| **3** | Bilinear Flow | Early-time | Đạo hàm tăng với độ dốc $1:4$ (nứt nệ song độ thấm) | $\Delta p' \propto t^{0.25}$ |
| **4** | Infinite Acting Radial Flow (IARF) | Middle-time | Đạo hàm nằm ngang (Horizontal plateau) | $\Delta p' = \text{const} = \frac{141.2 q B \mu}{2 k h}$ |
| **5** | Dual Porosity Interporosity Flow | Middle-time | Vùng lõm (Dip/Valley) trên đường đạo hàm | Đặc trưng $(\omega, \lambda)$ Warren & Root |
| **6** | Pseudo-Steady State (PSS / Closed Boundary) | Late-time | Đạo hàm tăng vọt với độ dốc $1:1$ | Biên khép kín ($r_{eD}$) |
| **7** | Constant Pressure Boundary | Late-time | Đạo hàm tụt nhanh xuống 0 | Biên duy trì áp suất cố định |
| **8** | Sealing Fault Boundary | Late-time | Đạo hàm tăng gấp đôi (2x level plateau) | Đứt gãy dẫn dòng / kín |

---

## 4. Operational Workflow & Execution Protocol

### Bước 1: Forward Simulation & Dataset Generation (`src/data/forward_solver.py`, `generator.py`)
1. Giải phương trình vi phân dòng chảy trong miền Laplace $\bar{p}_D(p)$ cho các mô hình vỉa (Homogeneous, Dual Porosity, Fault, Closed, Constant Pressure, Fracture).
2. Biến đổi ngược Laplace về miền thời gian bằng thuật toán Stehfest ($N=12$).
3. Tính đạo hàm Bourdet Log-Log với hệ số khoảng cách $L \in [0.1, 0.35]$:
   $$\Delta p' = \frac{d(\Delta p)}{d(\ln t)} = t \cdot \frac{d(\Delta p)}{dt}$$
4. Kích hoạt Monte Carlo Simulation sinh 15.000+ mẫu synthetic data kèm nhiễu Gaussian jitter.

### Bước 2: Feature Engineering & Preprocessing (`src/data/preprocessor.py`)
1. Resampling dữ liệu về $N = 128$ điểm thời gian logarit đồng đều ($t_D \in [10^{-2}, 10^4]$).
2. Min-Max Scaling độc lập trên thang $\log_{10}$ cho 2 kênh đầu vào:
   $$X = [\log_{10} \Delta p_{\text{norm}}, \log_{10} \Delta p'_{\text{norm}}] \in \mathbb{R}^{128 \times 2}$$
3. Đóng gói dữ liệu chuẩn Train/Val/Test ($80\% / 10\% / 10\%$).

### Bước 3: Model Training & Hardware Acceleration (`src/train.py`, `hardware.py`)
1. Kích hoạt phần cứng: Tự động nhận diện GPU NVIDIA GeForce RTX 4060 (8GB VRAM), kích hoạt Tensor Cores (TF32 Precision) và cuDNN Auto-tuner.
2. Huấn luyện song song 1D-ResNet và 1D-Transformer.
3. Tự động kiểm thử benchmark đạt Micro F1 > 90% (Thực tế đạt 90.81%).

### Bước 4: Field Verification & Real Data Testing (`scripts/verify_markdown_field_data.py`)
1. Đọc số liệu thực tế từ bộ dữ liệu `bo_so_lieu_thuc_te.md` (Vietsovpetro Oligocene, Carry City Well 29, PROSPER Alpha A-1).
2. Xử lý lọc nhiễu Bourdet, resampling $N=128$, truyền vào Multi-Agent Ensemble.
3. Xuất kết quả phân tích, biểu đồ Log-Log Diagnostic Plot và báo cáo độ đồng thuận Agreement Score.

---

## 5. Hardware & Runtime Optimization Standard
- **Device Targeted**: NVIDIA GeForce RTX 4060 (8GB GDDR6)
- **PyTorch Precision**: `torch.set_float32_matmul_precision('high')` (TF32)
- **Batch Size**: 64 (tối ưu hóa băng thông GPU memory)
- **Inference Latency**: < 15ms per sample
- **Memory Footprint**: < 2.1 GB VRAM

---

## 6. Integration API & CLI Interface

### CLI Execution Commands:
```bash
# 1. Sinh dữ liệu mô phỏng Laplace-Stehfest
python src/data/generator.py --samples 15000 --stehfest 12 --output data/processed/pta_dataset.npz

# 2. Train mô hình Deep Learning trên GPU
python src/train.py --model ensemble --device cuda --epochs 50

# 3. Running Multi-Agent Field Data Verification
python scripts/verify_markdown_field_data.py --input data/raw/bo_so_lieu_thuc_te.md

# 4. Kích hoạt Web Dashboard
python app/app.py
```

### Python API Integration Code:
```python
from src.agents.coordinator import PTACoordinatorAgent

# Khởi tạo Coordinator Agent
coordinator = PTACoordinatorAgent(
    resnet_weights="models/resnet1d_best.pth",
    transformer_weights="models/transformer1d_best.pth",
    device="cuda"
)

# Chạy phân tích trên dữ liệu thử giếng thực tế
result = coordinator.analyze_well_test(
    time_array=t_field,
    pressure_array=p_field,
    smoothing_L=0.2
)

print(f"Detected Flow Regime: {result['predicted_regime']}")
print(f"Inter-Agent Agreement: {result['agreement_score']:.2f}%")
print(f"Confidence Level: {result['confidence_level']}")
```
