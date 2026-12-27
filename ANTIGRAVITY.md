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

File triển khai: `src/utils/scientific_pipeline_upgrade.py` & `src/utils/scientific_extension.py`

### 5.1. Tự Động Định Vị Cửa Sổ IARF $[t_{\text{start}}, t_{\text{end}}]$
1. Tìm phân đoạn liên tục thỏa mãn $\text{Prob}(\text{IARF}) \ge 0.85$ và $\left| \frac{d\log \Delta p'}{d\log \Delta t} \right| \le 0.08$.
2. Trích xuất mức đạo hàm phẳng trung vị: $\Delta p'_{IARF}$.
3. Độ dốc đường bán logarit: $m = 2.302585 \cdot \Delta p'_{IARF}$.

### 5.2. Công Thức Tính Toán Thông Số Động Lực Vỉa
* **Năng suất dẫn vỉa ($kh$)**: $kh = \frac{162.6 \cdot q \cdot B_o \cdot \mu}{m} \quad (\text{md}\cdot\text{ft})$
* **Độ thấm hiệu dụng ($k$)**: $k = \frac{kh}{h} \quad (\text{md})$
* **Hệ số Skin cận đáy giếng ($S$)**: $S = 1.1513 \left[ \frac{\Delta p_{1\text{hr}}}{m} - \log_{10}\left( \frac{k}{\phi \mu c_t r_w^2} \right) + 3.2275 \right]$
* **Hệ số trữ giếng không thứ nguyên ($C_D$)**: $C_D = \frac{0.8935 \cdot C}{\phi c_t h r_w^2}, \quad C = \frac{q B_o}{24} \left( \frac{\Delta t}{\Delta p} \right)_{\text{early}}$
* **Bán kính ảnh hưởng vỉa ($r_{inv}$)**: $r_{inv} = 0.029 \sqrt{\frac{k \cdot t_{\max}}{\phi \mu c_t}} \quad (\text{ft})$

### 5.3. Định Lượng Độ Bất Định (Uncertainty Quantification - 95% CI)
$$\text{RelUncertainty} = \text{clip}(1.96 \cdot \text{Discrepancy}, 0.04, 0.35)$$
$$kh_{\text{CI95}} = \left[ kh \cdot (1 - \text{RelUncertainty}), \; kh \cdot (1 + \text{RelUncertainty}) \right]$$

---

## 6. QUY CHUẨN XUẤT TỆP EXCEL KIỂM THỬ KỸ SƯ NATIVE & TÙY BIẾN CHI TIẾT

Mỗi giếng phân tích xuất ra tệp `verification_[well_name].xlsx` với **100% công thức native**, hỗ trợ tự động thêm đầy đủ chi tiết hoặc loại bỏ bớt theo tùy chọn người dùng (`export_options`):
* **Sheet 1 (`Du_Lieu_Va_Tinh_Toan`)**:
  * Cột D: `=LOG10(...)` | Cột E: `=LOG10(...)` | Cột F: `=LOG10(...)` | Cột G: `=B2/C2`
  * Cột H-K (Mở rộng): Độ dốc Log-Log, Đạo hàm thô kiểm chứng, Sai lệch phần trăm.
  * Cột L-M (Chồng chập): Thời gian tương đương Agarwal $\Delta t_e$ và Tỷ số Horner.
* **Sheet 2 (`Ket_Qua_Thong_So_Via`)**:
  * Bảng kết quả thông số vỉa ($kh, k, S, C, C_D, r_{inv}, r_{wa}, x_f, \omega, \lambda, L_f$), Khoảng tin cậy 95% CI (`Can_Duoi_95CI_Min`, `Can_Tren_95CI_Max`), và Bảng thông số đầu vào giải tích chuẩn mỏ (`=162.6*...`, `=1.1513*...`, `=0.8935*...`, `=0.029*SQRT(...)`).
* **Sheet 3 (`Xac_Suat_Dong_Chay`)**:
  * Xác suất 3 tác tử, Đồng thuận Ensemble (`=0.35*B2 + 0.40*C2 + 0.25*D2`), Nhãn quyết định (`=IF(E2>=0.5, 1, 0)`), Xếp hạng (`=RANK(...)`), Độ lệch phân kỳ (`=MAX(B2:D2) - MIN(B2:D2)`), Độ dốc lý thuyết, Điểm nhất quán vật lý (`Physics_Slope_Score`), và Dòng tổng kết (`=AVERAGE`, `=SUM`).
* **Sheet 4 (`Khai_Thac_Nodal`)**:
  * Phân tích IPR/VLP, Chênh áp (`=B2-C2`), Trạng thái tự phun (`=IF(...)`), Chỉ số PI (`=IF(...)`) và đồ thị ScatterChart.
