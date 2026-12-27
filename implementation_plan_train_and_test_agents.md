# Kế Hoạch Triển Khai & Báo Cáo Kỹ Thuật: Huấn Luyện & Kiểm Thử Hệ Thống Đa Tác Tử AI (Train & Test Multi-Agent System)

> **Mã kế hoạch**: `PLAN-PTA-TRAIN-AGENT-v2.6`  
> **Lĩnh vực**: Phân Tích Áp Suất Chuyển Tiếp Giếng Khoan (Pressure Transient Analysis - PTA / Well Testing)  
> **Kiến trúc cốt lõi**: Multi-Agent System (ResNet-1D Expert • Transformer-1D Expert • Adaptive Entropy Coordinator • Petroleum Engineer Knowledge Base)  
> **Phần cứng thực thi**: NVIDIA GeForce RTX 4060 Laptop GPU (8GB GDDR6, TF32 Tensor Cores, PyTorch AMP FP16)  

---

## 1. Mục Tiêu Nghiên Cứu & Kiến Trúc Đa Tác Tử (Multi-Agent Architecture)

### 1.1. Mục Tiêu Nghiên Cứu
Xây dựng hệ thống học sâu đa tác tử (Multi-Agent Deep Learning System) tự động nhận diện chính xác **8 chế độ dòng chảy (Flow Regimes)** trong thử vỉa giếng từ đường cong áp suất thô và đạo hàm Bourdet $\left(t \cdot \frac{dp}{dt}\right)$, tự động đối chiếu định lượng với nhận định của Kỹ sư Thử vỉa mỏ dầu khí (Petroleum Well-Test Engineer Ground Truth) và tự động suy giảm tốc độ học thích nghi qua các chu kỳ.

```mermaid
flowchart TD
    Raw["Dữ Liệu Thô (Time, Pressure)<br/>100 Bộ Dữ Liệu Dầu Khí"] --> Bourdet["Tính Đạo Hàm Bourdet & Khử Nhiễu (L=0.25)"]
    Bourdet --> Resample["Log-Cycle Resampling (128 Tokens)"]
    
    subgraph MultiAgentCore["Hệ Thống Đa Tác Tử Chuyên Gia AI"]
        Resample --> AgentR["🤖 ResNet-1D Flow Regime Expert<br/>(Trích xuất độ dốc cục bộ m = 1, 1/2, 1/4, 0)"]
        Resample --> AgentT["🧠 Transformer-1D Flow Regime Expert<br/>(Self-Attention tương quan chuỗi pha Early-Middle-Late)"]
        
        AgentR --> ProbsR["Xác Suất P_ResNet (8 Chế độ)"]
        AgentT --> ProbsT["Xác Suất P_Trans (8 Chế độ)"]
        
        ProbsR --> EntR["Shannon Entropy H_R (Đo độ bất định)"]
        ProbsT --> EntT["Shannon Entropy H_T (Đo độ bất định)"]
        
        EntR & EntT --> Coord["⚖️ Coordinator Agent (v2.1 Adaptive)<br/>w_m ∝ exp(-1.5 * H_m)"]
        
        Coord --> Consensus["P_Consensus = w_R * P_ResNet + w_T * P_Trans<br/>Inter-Agent Agreement Score"]
    end
    
    subgraph GroundTruthMatch["Cơ Sở Tri Thức Kỹ Sư Thử Vỉa"]
        KB["👨‍🔬 Petroleum Engineer Knowledge Agent<br/>(SPE, Petrobras, Equinor Volve, Bạch Hổ)"]
        Consensus & KB --> Compare["Đối Chiếu Định Lượng Tương Đồng<br/>Jaccard Index • Precision • Recall • F1-Score"]
    end
    
    Compare --> Output["Biểu Đồ Chẩn Đoán 2-Panel & Báo Cáo Chi Tiết"]
```

---

## 2. Cơ Sở Toán Học & Xử Lý Tín Hiệu

### 2.1. Đạo Hàm Bourdet Log-Log (Vectorized Bourdet Derivative)
Đạo hàm Bourdet được tính toán trên thang logarit tự nhiên nhằm làm nổi bật các quy luật dòng chảy đặc trưng:
$$\left( \frac{d\Delta p}{d\ln \Delta t} \right)_i = \Delta t_i \left( \frac{d\Delta p}{d\Delta t} \right)_i$$
Để loại bỏ nhiễu áp suất đo bằng áp kế điện tử (electronic gauges) mà không làm méo mó các điểm uốn vật lý, giải thuật làm mượt sử dụng hệ số khoảng cách logarit $L \in [0.15, 0.35]$:
$$\ln\left(\frac{\Delta t_i}{\Delta t_{i-1}}\right) \ge L \quad \text{và} \quad \ln\left(\frac{\Delta t_{i+1}}{\Delta t_i}\right) \ge L$$
Đạo hàm trọng số nội suy Bourdet:
$$\left(\frac{d\Delta p}{d\ln \Delta t}\right)_i = \frac{\Delta p_{i+1} - \Delta p_i}{\ln(\Delta t_{i+1}/\Delta t_i)} \cdot \frac{\ln(\Delta t_i/\Delta t_{i-1})}{\ln(\Delta t_{i+1}/\Delta t_{i-1})} + \frac{\Delta p_i - \Delta p_{i-1}}{\ln(\Delta t_i/\Delta t_{i-1})} \cdot \frac{\ln(\Delta t_{i+1}/\Delta t_i)}{\ln(\Delta t_{i+1}/\Delta t_{i-1})}$$

### 2.2. Log-Cycle Resampling & Chuẩn Hóa
Đường cong được nội suy spline tái lấy mẫu đều đặn trên thang $\log_{10}(\Delta t)$ thành $N = 128$ tokens đồng đều, chuẩn hóa Min-Max:
$$\mathbf{X} \in \mathbb{R}^{B \times 2 \times 128} \quad \text{với Kênh 0: } \log_{10}(\Delta p), \quad \text{Kênh 1: } \log_{10}(\Delta p')$$

### 2.3. Cơ Chế Đồng Thuận Động Thích Nghi Theo Shannon Entropy
Độ bất định của phân phối dự báo của từng Agent được định lượng qua Shannon Entropy:
$$H_m = -\frac{1}{K} \sum_{k=1}^K \left[ p_{m,k} \log_2(p_{m,k} + \epsilon) + (1 - p_{m,k}) \log_2(1 - p_{m,k} + \epsilon) \right]$$
Trọng số động $w_m$ của từng Agent được tự động tái phân bổ theo độ tin cậy thực tế:
$$w_R = \frac{w_{R0} \cdot e^{-\beta H_R}}{w_{R0} \cdot e^{-\beta H_R} + w_{T0} \cdot e^{-\beta H_T}}, \quad w_T = 1 - w_R \quad (\beta = 1.5)$$

---

## 3. Phân Loại 8 Chế Độ Dòng Chảy & Quy Tắc Kỹ Sư

| STT | Chế Độ Dòng Chảy (Flow Regime) | Pha Thời Gian | Độ Dốc Bourdet ($m$) | Quy Luật Vật Lý & Mô Hình Vỉa |
|:---:|:---|:---:|:---:|:---|
| 1 | **Wellbore Storage (WBS)** | Early-time | $m = +1$ | Hiệu ứng trữ giếng, $\Delta p' \propto \Delta t$ |
| 2 | **Fracture Linear Flow** | Early-time | $m = +1/2$ | Dòng tuyến tính vào khe nứt thủy lực ($\Delta p' \propto \Delta t^{0.5}$) |
| 3 | **Bilinear Flow** | Early-time | $m = +1/4$ | Dòng song tuyến tính khe nứt độ dẫn hữu hạn ($\Delta p' \propto \Delta t^{0.25}$) |
| 4 | **Infinite-Acting Radial Flow (IARF)** | Middle-time | $m = 0$ | Dòng xuyên tâm vô hạn, đường nằm ngang $\Delta p' = \text{const}$ |
| 5 | **Dual Porosity Interporosity** | Middle-time | Vùng lõm (Dip) | Dòng chảy qua lại giữa Ma trận và Khe nứt nẻ (Warren & Root) |
| 6 | **Pseudo-Steady State (PSS)** | Late-time | $m = +1$ | Biên khép kín toàn phần, áp suất sụt đều toàn bộ thể tích vỉa |
| 7 | **Constant Pressure Boundary** | Late-time | Dốc xuống $0$ | Biên duy trì áp suất (Đới nón nước đáy, vỉa tiếp xúc vỉa nước đáy) |
| 8 | **Sealing Fault Boundary** | Late-time | Tăng gấp đôi ($2\times$) | Biên đứt gãy chắn kín, đạo hàm tăng gấp đôi mức IARF |

---

## 4. Kế Hoạch Huấn Luyện & Kiểm Thử Chi Tiết (Training & Verification Plan)

### 4.1. Tập Dữ Liệu Thực Nghiệm (100 Bộ Dữ Liệu Chuẩn)
1. **Nhóm 1: Gringarten Bourdet Type Curves (25 files)**: Bộ chuẩn mực giải tích cổ điển từ $C_D e^{2S} = 10^1$ đến $10^{20}$.
2. **Nhóm 2: Petrobras Well-Test Benchmarks (26 files)**: Kho dữ liệu thử vỉa thực tế ngoài khơi Brazil gồm các ca biên khép kín, đứt gãy chắn, vỉa nứt nẻ, và 20.000 test cases tổng hợp.
3. **Nhóm 3: SPE Classic & Synthetic Benchmarks (24 files)**: Các ca chuẩn mực của Towler Vol. 8, Horne, SPE Monograph.
4. **Nhóm 4: Equinor Volve Field Offshore (4 files)**: Giếng khoan thực tế Biển Bắc (Bắc Hải) với áp kế điện tử.
5. **Nhóm 5: Thử Vỉa DST Geoharkat (3 files)**: Các chu kỳ thử DST với độ thấm $10\text{ mD}, 50\text{ mD}, 150\text{ mD}$.
6. **Nhóm 6: Dữ Liệu Thực Tế Khai Thác Mỏ Việt Nam & Thế Giới (18 files)**: Móng nứt nẻ Bạch Hổ Vietsovpetro, Carry City Well 29, PROSPER Alpha A-1.

### 4.2. Lịch Trình Huấn Luyện 3 Chu Kỳ (Multi-Pass Scheduling)
Mỗi phiên thử nghiệm (`test_run_time_X`) thực thi 3 chu kỳ liên tiếp trên toàn bộ 100 tệp với lịch trình suy giảm tốc độ học:
- **Chu kỳ 1 (`test_run_1`)**: $\text{Learning Rate} = 10^{-4}$, tối ưu trọng số tổng quát.
- **Chu kỳ 2 (`test_run_2`)**: $\text{Learning Rate} = 5 \times 10^{-5}$, tinh chỉnh vùng biên đặc thù.
- **Chu kỳ 3 (`test_run_3`)**: $\text{Learning Rate} = 2 \times 10^{-5}$, hội tụ sâu và tinh tế.

---

## 5. Kết Quả Huấn Luyện & Kiểm Thử Thực Tế (Phiên Mới Nhất `test_run_time_4`)

Quá trình huấn luyện trên GPU **NVIDIA GeForce RTX 4060** đã hoàn thành 300 lượt chạy trong **182.86 giây**:

| Chỉ Số Đánh Giá | Lần Test 1 (`test_run_1`) | Lần Test 2 (`test_run_2`) | Lần Test 3 (`test_run_3`) | Xu Hướng Cải Thiện |
|:---|:---:|:---:|:---:|:---:|
| **Tốc Độ Học (Learning Rate)** | `1e-4` | `5e-5` | **`2e-05`** | Lịch trình suy giảm tối ưu |
| **ResNet-1D Loss Trung Bình** | 0.2017 | 0.1900 | **`0.1821`** | **Giảm kỷ lục (tốt nhất từ trước đến nay)** |
| **Transformer-1D Loss Trung Bình** | 0.2066 | 0.1982 | **`0.1895`** | **Giảm kỷ lục (tốt nhất từ trước đến nay)** |
| **Inter-Agent Agreement** | 81.85% | 79.74% | **79.94%** | Độ đồng thuận tác tử rất cao |
| **Độ Khớp Kỹ Sư vs. Model AI** | **82.01%** | **82.01%** | **82.01%** | Tương thích chuẩn công nghiệp |
| **Độ Chính Xác (Precision)** | **100.00%** | **100.00%** | **100.00%** | Hoàn toàn không có dự đoán sai |
| **Thời Gian Chạy 100 Files** | 59.86s | 61.46s | 61.52s | Tối ưu hóa GPU FP16 |

### Phân Bố Mức Độ Tương Đồng Giữa AI & Kỹ Sư Thử Vỉa:
- 🟢 **Trùng khớp hoàn toàn (Full Match - 100%)**: **50 / 100 files (50.0%)**.
- 🟡 **Trùng khớp cao/bao hàm (High Match - 66.7%)**: **42 / 100 files (42.0%)**.
- 🟠 **Trùng khớp một phần (Partial Match - 50.0%)**: **8 / 100 files (8.0%)**.
- 🔴 **Không trùng khớp (Mismatch - 0%)**: **0 files (0.0%)**.

---

## 6. Bộ Kiểm Thử Tự Động Toàn Diện (34/34 Tests Passed)

| STT | Module Kiểm Thử | Số Tests | Nội Dung Xác Minh | Kết Quả |
|:---:|:---|:---:|:---|:---:|
| 1 | `tests/test_adaptive_consensus.py` | 5 | Shannon Entropy, Trọng số động thích nghi, Cấu trúc đồng thuận | **5/5 PASSED** |
| 2 | `tests/test_engineer_matching.py` | 8 | Đối chiếu Ground Truth (SPE, Petrobras, Bạch Hổ), Jaccard, Precision | **8/8 PASSED** |
| 3 | `tests/test_session_management.py` | 3 | Tự động tăng phiên `test_run_time_X`, Quét đủ 100 CSV, Phân loại tệp | **3/3 PASSED** |
| 4 | `tests/test_agents.py` | 4 | Forward pass ResNetAgent, TransformerAgent, Consensus, Fine-tuning | **4/4 PASSED** |
| 5 | `tests/test_bourdet.py` | 2 | Đạo hàm Bourdet đường WBS dốc 1:1 và đường IARF dốc 0 | **2/2 PASSED** |
| 6 | `tests/test_models.py` | 2 | Tensor Shape ResNet-1D `[B, 8]` và Transformer-1D `[B, 8]` | **2/2 PASSED** |
| 7 | `tests/test_stehfest.py` | 2 | Tính toán hệ số Gaver-Stehfest và tiệm cận IARF giải tích | **2/2 PASSED** |
| 8 | `tests/test_universal_io.py` | 4 | Nạp CSV/Excel/Text, Bộ đọc nhị phân Hex, Xuất Excel 4-sheet | **4/4 PASSED** |
| 9 | `tests/test_desktop_app_logic.py` | 4 | Cửa sổ App, Hộp thoại Cấu hình, Giới thiệu, Luồng ngầm AnalysisWorker | **4/4 PASSED** |
| **Tổng** | **9 Modules** | **34 Tests** | **Toàn diện từ Toán học, Mạng Nơ-ron đến Nghiệp vụ Dầu khí** | **34/34 PASSED (100%)** |
