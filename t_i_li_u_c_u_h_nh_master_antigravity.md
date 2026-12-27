# ANTIGRAVITY MASTER PROJECT DIRECTIVE & SYSTEM ARCHITECTURE
## PTA FLOWREGIME STUDIO - INDUSTRIAL PHYSICS-INFORMED MULTI-AGENT PLATFORM

> **File Designation**: `ANTIGRAVITY.md`  
> **Target Environment**: Google Antigravity / Cursor / Autonomous AI Agent Development  
> **System Class**: Industrial Petroleum Reservoir Engineering & Physics-Informed Machine Learning  
> **Repository Root**: `e:/project/`  
> **Model Checkpoint Directory**: `data/`  
> **Runtime Performance SLA**: $< 85.0\text{ ms}$ per transient well survey  

---

## 1. AGENT MISSION & ROLE DEFINITION

You are the **Lead Petroleum AI Software Architect & Senior Reservoir Physicist** operating inside the Antigravity agentic environment. Your primary mission is to maintain, develop, scale, and debug the **PTA FlowRegime Studio** platform.

### Core Principles You Must Enforce:
1. **Physics-First Invariant**: Machine learning representations must never violate the physical principles of porous media fluid dynamics (Darcy flow, radial diffusivity, pressure monotonicity during buildup, and boundary reflection).
2. **Explainable AI Over Black-Box**: Never output raw predictions without attention heatmaps, local Bourdet slope validations, and inter-agent Shannon entropy discrepancy quantification.
3. **100% Native Formula Excel Delivery**: Any generated `.xlsx` calculation workbook must contain **live native Excel formulas** (`=162.6*...`, `=LOG10(...)`, `=RANK(...)`) in all computation cells. Hardcoded static float values in calculation columns are strictly prohibited.
4. **Anti-Catastrophic Forgetting**: Every online adaptation or fine-tuning step must be constrained by Elastic Weight Consolidation (EWC) and the Balanced Experience Replay Memory Pool.

---

## 2. RESERVOIR PHYSICS & MATHEMATICAL FOUNDATIONS

### 2.1. Radial Diffusivity Equation
Fluid flow in a slightly compressible, homogeneous, isotropic reservoir is governed by:
$$\frac{\partial^2 p}{\partial r^2} + \frac{1}{r} \frac{\partial p}{\partial r} = \frac{\phi \mu c_t}{k} \frac{\partial p}{\partial t}$$

Line-source analytical drawdown solution under Infinite-Acting Radial Flow (IARF):
$$\Delta p(t) = \frac{162.6 q B \mu}{k h} \left[ \log_{10}(t) + \log_{10}\left(\frac{k}{\phi \mu c_t r_w^2}\right) - 3.2275 + 0.8686 S \right]$$

### 2.2. Adaptive Bourdet Logarithmic Derivative
Bourdet derivative definition:
$$\Delta p'_i = \left( \frac{d\Delta p}{d\ln \Delta t} \right)_i = \Delta t_i \left( \frac{d\Delta p}{d\Delta t} \right)_i$$

The adaptive differentiation window $L_i \in [0.15, 0.45]$ dynamically modulates based on Median Absolute Deviation ($\text{MAD}$):
$$\text{MAD}_i = \text{median}\left( \left| \Delta p_j - \text{median}(\Delta p_{\text{window}}) \right| \right)$$
$$L_i = \text{clip}\left( 0.15 + 0.30 \cdot \frac{\text{MAD}_i - \text{MAD}_{\min}}{\text{MAD}_{\max} - \text{MAD}_{\min} + \epsilon}, 0.15, 0.45 \right)$$

### 2.3. The 8 Industrial Flow Regimes & Diagnostic Log-Log Slopes ($m$)

$$\text{Diagnostic Slope: } m = \frac{d\log_{10}(\Delta p')}{d\log_{10}(\Delta t)}$$

| ID | Flow Regime Key | Standard Label | Time Phase | Theoretical Slope ($m$) | Identifying Physics |
|:---:|:---|:---|:---:|:---:|:---|
| 1 | `WBS` | Wellbore Storage | Early | $m = +1.0$ | Pure wellbore fluid expansion / level drop: $\Delta p = \Delta p' \propto \Delta t$. |
| 2 | `Fracture_Linear` | Fracture Linear Flow | Early-Mid | $m = +0.5$ | 1D linear flow into infinite-conductivity hydraulic fracture. |
| 3 | `Bilinear` | Bilinear Flow | Early | $m = +0.25$ | Simultaneous flow inside finite-conductivity fracture and from formation. |
| 4 | `IARF` | Infinite-Acting Radial Flow | Middle | $m = 0.0$ (Flat) | Radial waves propagate freely: $\Delta p' = \frac{70.6 q B \mu}{kh} = \text{const}$. |
| 5 | `Dual_Porosity` | Dual Porosity (Warren-Root) | Middle | $V$-shape Dip | Crossflow transition from matrix blocks into natural fractures ($\omega, \lambda$). |
| 6 | `PSS` | Pseudo-Steady State | Late | $m = +1.0$ (Late) | Depletion against all-closed drainage boundaries (Reservoir volume limit). |
| 7 | `Constant_Pressure` | Constant Pressure Boundary | Late | Steep drop ($\to 0$) | Active aquifer water drive, gas cap expansion, or water injection support. |
| 8 | `Sealing_Fault` | Sealing Fault Boundary | Late | Doubling ($2\times$) | No-flow fault restricts drainage angle by half, doubling derivative plateau. |

### 2.4. Signal Conditioning & Preprocessing Pipeline
1. **Monotonic Physical Regularization (PBU)**:
   $$\Delta p_k^* = \max_{j \le k}(\Delta p_j)$$
   Triệt tiêu hoàn toàn hiện tượng đạo hàm âm ($\Delta p' \le 0$) do nhiễu số.
2. **Phase Redistribution Guard**:
   Phát hiện đỉnh gù phân tách pha giếng sủi bọt/gas-lift ($m > 1.05$ sau đó cắm dốc âm ở thời gian sớm) để miễn áp dụng hàm làm sạch đơn điệu cục bộ, tránh làm mất tín hiệu vật lý thực của mô hình Fair/Hegeman.
3. **Hybrid Joint + Local Logarithmic Scaling**:
   $$X_{\text{norm}} = 0.5 \cdot \text{scale}_{\text{local}} + 0.5 \cdot \text{scale}_{\text{joint}}$$
   Bảo toàn tuyệt đối đường nằm ngang $m = 0$ của IARF và khoảng cách tách kênh $\log_{10}(\Delta p / \Delta p')$.

---

## 3. TRI-AGENT DEEP LEARNING ARCHITECTURE

```
                      ┌───────────────────────────┐
                      │ Input 128 Log-Time Points │
                      │ [log(t), log(dp), log(d')]│
                      └─────────────┬─────────────┘
                                    │
           ┌────────────────────────┼────────────────────────┐
           ▼                        ▼                        ▼
┌──────────────────────┐ ┌──────────────────────┐ ┌──────────────────────┐
│  Agent 1: SE-ResNet  │ │ Agent 2: Transformer │ │  Agent 3: Bi-Mamba   │
│ 5-Channel Phys-Stem  │ │ 8 Class-Query Cross  │ │ O(N) Selective State │
│  Dilated Convolutions│ │  Attention Heatmaps  │ │ Physics-Loss Constrain│
└──────────┬───────────┘ └──────────┬───────────┘ └──────────┬───────────┘
           │                        │                        │
       P_r, H_r                 P_t, H_t                 P_m, H_m
           │                        │                        │
           └────────────────────────┼────────────────────────┘
                                    ▼
                      ┌───────────────────────────┐
                      │ Adaptive Entropy Coord.   │
                      │ w_k ∝ w_base * exp(-1.5 H)│
                      └─────────────┬─────────────┘
                                    ▼
                      ┌───────────────────────────┐
                      │ Consensus Output P_ens    │
                      │ Dense 1D Segmentation     │
                      │ Automated kh, S, C_D, UQ  │
                      └───────────────────────────┘
```

### 3.1. Agent 1: Physics-Differential SE-ResNet-1D (`src/models/cnn1d.py`)
* **Physics Stem (5 Kênh Vi Phân)**:
  $$\mathbf{X}_{\text{phys}} = \left[ \Delta p, \Delta p', \nabla \Delta p', \nabla^2 \Delta p', (\Delta p - \Delta p') \right] \in \mathbb{R}^{B \times 5 \times 128}$$
* **Multi-Scale Dilated Convolutions**: Dilation rates $d \in \{1, 2, 4, 8\}$ giúp bao quát cả biến thiên độ dốc vi mô lẫn xu hướng đường cong vĩ mô.
* **Dual-Pool SE Attention**: Kết hợp AvgPool1D và MaxPool1D tái hiệu chỉnh trọng số kênh.
* **Temporal Region Head**: Tách riêng 3 đầu ra cho Early-, Middle- và Late-time.

### 3.2. Agent 2: Class-Query Cross-Attention Transformer-1D (`src/models/transformer.py`)
* **8 Vector Truy Vấn Khả Học (`class_queries`)**: Khởi tạo $\mathbf{Q} \in \mathbb{R}^{8 \times d_{\text{model}}}$, mỗi query đại diện cho 1 chế độ dòng chảy để truy vấn vào chuỗi thời gian 128 điểm.
* **Attention Heatmap Extraction**:
  $$\mathbf{a}_i = \frac{1}{H} \sum_{h=1}^H \text{Softmax}\left( \frac{\mathbf{Q}_h \mathbf{K}_h^T}{\sqrt{d_k}} \right)$$
  Ánh xạ dải màu trực tiếp lên đồ thị đạo hàm Bourdet để giải thích quyết định của AI.

### 3.3. Agent 3: Physics-Guided Bi-Mamba-1D PINN (`src/models/mamba1d.py`)
* **Bidirectional Selective State Space Model (SSM)**: Độ phức tạp tính toán tuyến tính $\mathcal{O}(N)$ quét xuôi ($t_{\text{early}} \to t_{\text{late}}$) và quét ngược ($t_{\text{late}} \to t_{\text{early}}$) mô phỏng sóng áp suất phản xạ từ biên vỉa.
* **Asymmetric Focal PINN Loss (`src/models/pinn_loss.py`)**:
  $$\mathcal{L} = \mathcal{L}_{\text{Focal}} + \lambda_{\text{slope}}\mathcal{L}_{\text{slope}} + \lambda_{\text{causal}}\mathcal{L}_{\text{causality}}$$
  Phạt nặng sai lệch độ dốc lý thuyết và triệt tiêu xung đột nhân quả (không thể đồng thời vừa có biên khép kín vừa có biên áp suất không đổi).

### 3.4. Adaptive Shannon Entropy Coordinator (`src/agents/coordinator_agent.py`)
* **Shannon Entropy của từng tác tử**:
  $$H_k = -\frac{1}{8}\sum_{c=1}^8 \left[ P_{k, c}\ln(P_{k, c} + \epsilon) + (1 - P_{k, c})\ln(1 - P_{k, c} + \epsilon) \right]$$
* **Quyền biểu quyết mềm thích nghi**:
  $$w_k = \frac{w_{\text{base}, k} \cdot e^{-\beta H_k}}{\sum_{j \in \{r, t, m\}} w_{\text{base}, j} \cdot e^{-\beta H_j}}, \quad w_{\text{base}} = [0.35, 0.40, 0.25], \quad \beta = 1.5$$
* **Đồng thuận Ensemble**:
  $$\mathbf{P}_{\text{consensus}} = w_r \mathbf{P}_r + w_t \mathbf{P}_t + w_m \mathbf{P}_m$$

---

## 4. CONTINUAL FIELD LEARNING & TEST-TIME ADAPTATION ENGINE

File triển khai: `src/utils/continual_field_learning.py`

### 4.1. Quy Trình Hấp Thụ Giếng Thực Địa Mới (Ingestion Pipeline)
Khi bất kỳ tệp dữ liệu giếng mới nào được nạp vào hệ thống (`t_raw`, `p_raw`):
1. **Khử nhiễu & Chuẩn hóa 128 bước**: Tự động lấy đạo hàm Bourdet thích nghi MAD, lọc đơn điệu an toàn, và chuyển đổi tensor 128 bước.
2. **Suy luận Zero-Shot Tri-Agent**: Tính xác suất đồng thuận $\mathbf{P}_{\text{consensus}}$, Shannon Entropy $H$, và độ phân kỳ $\text{Discrepancy} = \max(P) - \min(P)$.
3. **Kiểm định tính nhất quán vật lý độ dốc (`PhysicsConsistencyValidator`)**:
   Đo độ dốc thực tế trên các miền thời gian. Nếu chế độ dòng chảy dự đoán không có bằng chứng độ dốc hình học tương ứng, trừ điểm vật lý $\text{Score}_{\text{phys}}$.
4. **Phân luồng quyết định (Dual-Path Routing)**:
   * **Nhánh A (Autonomous Self-Training)**: Nếu $\text{Conf} \ge 0.80 \land H \le 0.38 \land \text{Discrepancy} \le 0.20 \land \text{Score}_{\text{phys}} \ge 0.70$ $\to$ Tự động sinh `pseudo_labels` và kích hoạt tự học.
   * **Nhánh B (Human-in-the-Loop Active Learning)**: Nếu có dị thường, cảnh báo kỹ sư xem xét, cho phép tích chọn ghi đè (`engineer_override`) trên giao diện rồi mới học.

### 4.2. Cơ Chế Chống Quên Thảm Khốc (Anti-Catastrophic Forgetting)
$$\mathcal{L}_{\text{adapt}} = \mathcal{L}_{\text{field}} + 0.6 \cdot \mathcal{L}_{\text{replay}} + 0.05 \cdot \sum_j F_j (\theta_j - \theta_{j, \text{old}})^2$$
* **Balanced Experience Replay Memory Pool**: Luôn bốc kèm 8 mẫu đại diện chuẩn mực của cả 8 chế độ dòng chảy từ bộ nhớ đệm khi huấn luyện giếng mới.
* **Elastic Weight Consolidation (EWC)**: Giữ chặt các trọng số nơ-ron trọng yếu thông qua ma trận thông tin Fisher $F_j$.
* **Safety Guardrail & Auto-Rollback**: Chạy kiểm chuẩn trên Replay Pool sau 5 Epochs fine-tune. Nếu độ chính xác tụt dưới $88\%$, lập tức khôi phục nguyên trạng bộ trọng số cũ.

---

## 5. DENSE 1D SEGMENTATION & THÔNG SỐ VỈA KÈM UQ

File triển khai: `src/utils/scientific_pipeline_upgrade.py`

### 5.1. Tự Động Định Vị Cửa Sổ IARF $[t_{\text{start}}, t_{\text{end}}]$
1. Tìm phân đoạn liên tục thỏa mãn $\text{Prob}(\text{IARF}) \ge 0.85$ và $\left| \frac{d\log \Delta p'}{d\log \Delta t} \right| \le 0.08$.
2. Trích xuất mức đạo hàm phẳng trung vị: $\Delta p'_{IARF}$.
3. Độ dốc đường bán logarit: $m = 2.302585 \cdot \Delta p'_{IARF}$.

### 5.2. Công Thức Tính Toán Thông Số Động Lực Vỉa
* **Năng suất dẫn vỉa ($kh$)**:
  $$kh = \frac{162.6 \cdot q \cdot B_o \cdot \mu}{m} \quad (\text{md}\cdot\text{ft})$$
* **Độ thấm hiệu dụng ($k$)**:
  $$k = \frac{kh}{h} \quad (\text{md})$$
* **Hệ số Skin cận đáy giếng ($S$)**:
  $$S = 1.1513 \left[ \frac{\Delta p_{1\text{hr}}}{m} - \log_{10}\left( \frac{k}{\phi \mu c_t r_w^2} \right) + 3.2275 \right]$$
* **Hệ số trữ giếng không thứ nguyên ($C_D$)**:
  $$C_D = \frac{0.8935 \cdot C}{\phi c_t h r_w^2}, \quad C = \frac{q B_o}{24} \left( \frac{\Delta t}{\Delta p} \right)_{\text{early}}$$
* **Bán kính ảnh hưởng vỉa ($r_{inv}$)**:
  $$r_{inv} = 0.029 \sqrt{\frac{k \cdot t_{\max}}{\phi \mu c_t}} \quad (\text{ft})$$

### 5.3. Định Lượng Độ Bất Định (Uncertainty Quantification - 95% CI)
Biên độ bất định tương đối được mở rộng theo độ phân kỳ giữa các tác tử:
$$\text{RelUncertainty} = \text{clip}(1.96 \cdot \text{Discrepancy}, 0.04, 0.35)$$
$$kh_{\text{CI95}} = \left[ kh \cdot (1 - \text{RelUncertainty}), \; kh \cdot (1 + \text{RelUncertainty}) \right]$$

---

## 6. QUY CHUẨN XUẤT TỆP EXCEL KIỂM THỬ KỸ SƯ NATIVE

Mỗi giếng phân tích bắt buộc phải xuất ra tệp `verification_[well_name].xlsx` gồm đúng 4 Sheet với **100% công thức native**:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       verification_[well_name].xlsx                         │
├─────────────────────┬─────────────────────┬─────────────────────┬───────────┤
│ Sheet 1: Bourdet &  │ Sheet 2: Reservoir  │ Sheet 3: Multi-Agent│ Sheet 4:  │
│ Gringarten Verify   │ Properties Formulas │ Consensus FlowRegime│ Production│
│ (Công Thức Native + │ (Công thức kh, k,   │ (Công thức Ensemble │ Nodal     │
│ Biểu Đồ ScatterChart│ Skin, C_D, r_inv,   │ xác suất, IF phân   │ Analysis  │
│ LogLog nhúng sẵn)   │ 95% CI Bounds)      │ loại, RANK thứ hạng)│ (IPR/VLP) │
└─────────────────────┴─────────────────────┴─────────────────────┴───────────┘
```

### Chi Tiết Công Thức Cần Ghi Vào Ô:
* **Sheet 1**:
  * Cột D: `=LOG10(A2)` | Cột E: `=LOG10(B2)` | Cột F: `=LOG10(C2)`
  * Cột G: `=B2/C2`
  * Cột H: `=(LOG10(C3)-LOG10(C2))/(LOG10(A3)-LOG10(A2))`
* **Sheet 2**:
  * Cell F2 ($kh$): `=162.6*C2*C3*C4/C10`
  * Cell F3 ($k$): `=F2/C5`
  * Cell F4 ($S$): `=1.1513*((C11/C10)-LOG10(F3/(C6*C4*C7*C8^2))+3.2275)`
  * Cell F5 ($C_D$): `=0.8935*C12/(C6*C7*C5*C8^2)`
  * Cell F6 ($r_{inv}$): `=0.029*SQRT(F3*A2/(C6*C4*C7))`
* **Sheet 3**:
  * Cột E (`Consensus`): `=0.35*B2 + 0.40*C2 + 0.25*D2`
  * Cột F (`Classification`): `=IF(E2>=0.5, 1, 0)`
  * Cột G (`Rank`): `=RANK(E2, E$2:E$9, 0)`
  * Cột H (`Discrepancy`): `=MAX(B2:D2) - MIN(B2:D2)`

---

## 7. CẤU TRÚC THƯ MỤC DỰ ÁN CHO ANTIGRAVITY

```
e:/project/
├── ANTIGRAVITY.md                              <- [BẠN ĐANG ĐỌC FILE NÀY] Tài liệu chỉ thị Master
├── Setup.exe                                   <- Tệp cài đặt Windows độc lập
├── PTA_FlowRegime_Studio.exe                   <- Tệp thực thi chạy ứng dụng trực tiếp
├── Run_Portable.bat                            <- Khởi chạy Portable
├── Install_Dependencies.bat                    <- Cài đặt tự động thư viện phụ thuộc
├── requirements.txt                            <- Danh mục thư viện Python bắt buộc
│
├── data/                                       <- Thư mục dữ liệu & trọng số mô hình
│   ├── best_resnet1d.pth                       <- Checkpoint SE-ResNet-1D
│   ├── best_transformer.pth                    <- Checkpoint Cross-Attention Transformer
│   ├── best_mamba1d.pth                        <- Checkpoint Bi-Mamba-1D PINN
│   ├── best_field_adapted_weights.pth          <- Checkpoint thích nghi giếng thực địa
│   ├── active_learning_feedback.json           <- Log phản hồi ghi đè từ kỹ sư mỏ
│   ├── continual_learning_history.json         <- Lịch sử tự học tất cả các giếng nạp mới
│   └── raw/                                    <- 100 bộ dữ liệu thử vỉa chuẩn hóa
│
├── src/                                        <- Mã nguồn hệ thống
│   ├── agents/                                 <- Các tác tử AI chuyên gia
│   │   ├── resnet_agent.py                     <- SE-ResNet-1D Agent
│   │   ├── transformer_agent.py                <- Transformer Agent & Attention Heatmap
│   │   ├── mamba_agent.py                      <- Bi-Mamba PINN Agent
│   │   ├── coordinator_agent.py                <- Shannon Entropy Coordinator
│   │   └── engineer_matching.py                <- Ground-truth matcher & Jaccard
│   ├── data/                                   <- Xử lý tín hiệu & vật lý mỏ
│   │   ├── bourdet.py                          <- Adaptive Bourdet & MAD Window
│   │   ├── preprocessor.py                     <- Physics Sanitation, Monotonic, Hybrid Scale
│   │   ├── generator.py                        <- Bộ sinh dữ liệu thử vỉa tổng hợp
│   │   └── lttb.py                             <- Downsampling LTTB 128 điểm
│   ├── models/                                 <- Kiến trúc mạng nơ-ron PyTorch
│   │   ├── cnn1d.py                            <- MultiScale Dilated SE-ResNet-1D
│   │   ├── transformer.py                      <- Class-Query Transformer-1D
│   │   ├── mamba1d.py                          <- Bi-Mamba-1D SSM
│   │   ├── wavelet_kan.py                      <- Dual-Basis Mexican Hat + Morlet KAN
│   │   ├── pinn_loss.py                        <- Asymmetric Focal PINN Loss
│   │   └── onnx_exporter.py                    <- Xuất mô hình ONNX & INT8
│   ├── ui/                                     <- Giao diện người dùng Desktop PyQt6
│   │   ├── desktop_app.py                      <- Cửa sổ chính PyQt6
│   │   ├── interactive_plot.py                 <- Canvas tương tác Matplotlib & Heatmap
│   │   ├── universal_viewer.py                 <- Trình đọc file CSV, Text, Hex
│   │   ├── export_dialog.py                    <- Hộp thoại xuất đa định dạng
│   │   └── preferences_dialog.py               <- Cấu hình GPU, Theme, Đường dẫn
│   └── utils/                                  <- Tiện ích kỹ thuật mỏ & tự học
│       ├── continual_field_learning.py         <- ĐỘNG CƠ TỰ HỌC THỰC ĐỊA & EWC
│       ├── scientific_pipeline_upgrade.py      <- Superposition, Segmentation, UQ & Blind Test
│       ├── excel_exporter.py                   <- Xuất tệp Excel native 100% công thức
│       ├── physics_parameters.py               <- Tính toán kh, k, Skin, C_D, r_inv
│       ├── production_system.py                <- Nodal analysis IPR/VLP
│       └── session_manager.py                  <- Quản lý thư mục phiên kiểm thử
│
├── scripts/                                    <- Kịch bản kiểm thử & vận hành tự động
│   ├── run_100_datasets_3runs.py               <- Chạy 300 lượt kiểm thử trên 100 giếng
│   └── build_offline_zip.py                    <- Đóng gói bộ cài đặt ngoại tuyến
│
├── tests/                                      <- 89 ca kiểm thử tự động pytest
│   ├── test_run_time.py                        <- Benchmark tốc độ thực thi (< 85 ms)
│   ├── test_excel_exporter.py                  <- Kiểm thử 100% công thức native Excel
│   ├── test_adaptive_consensus.py              <- Kiểm thử điều phối Entropy
│   └── test_mamba_pinn.py                      <- Kiểm thử Bi-Mamba và Loss PINN
│
└── reports/                                    <- Bản thảo bài báo & Báo cáo kiểm chuẩn
    ├── MANUSCRIPT_SPE_Q1_FULL_DRAFT.md         <- Bản thảo bài báo chuẩn SPE Journal / Q1
    ├── KE_HOACH_NANG_CAP_XUAT_BAN_BAI_BAO.md   <- Lộ trình nghiên cứu & xuất bản
    └── test_run_time_11/                       <- Phiên kiểm chuẩn mới nhất (#11 - 100% Match)
```

---

## 8. QUY TẮC THI HÀNH KHI AGENT CODE HOẶC CHỈNH SỬA

Khi bạn (AI Agent) nhận lệnh refactor, tối ưu hoặc viết thêm tính năng:
1. **Tuyệt đối không phá vỡ tính tương thích ngược**: Không sửa đổi chữ ký hàm của `extract_clean_welltest_curves()` hoặc giao thức truyền tensor `[B, 2, 128]` / `[B, 5, 128]`.
2. **Bảo toàn vector hóa NumPy/PyTorch**: Tuyệt đối không dùng vòng lặp Python thuần (`for i in range(N)`) khi tính đạo hàm hoặc nội suy; mọi phép tính phải được vector hóa bằng NumPy hoặc PyTorch Tensor để đảm bảo độ trễ $< 85\text{ ms/well}$.
3. **Quy tắc Kiểm thử Hồi quy (Regression Testing)**:
   Sau mỗi lần thay đổi mã nguồn, bắt buộc kích hoạt:
   ```powershell
   pytest tests -v
   ```
   Tất cả 89 tests phải đạt trạng thái `PASSED`.
4. **Quy tắc Tự Học (Continual Learning Trigger)**:
   Mọi dữ liệu giếng mới nạp vào phải đi qua `ContinualFieldLearner.ingest_new_field_well()` để vừa chẩn đoán vừa tích lũy tri thức vào kho hồi ức lâu dài.