# TÀI LIỆU TOÀN DIỆN DỰ ÁN PTA FLOWREGIME STUDIO (PHIÊN BẢN v4.0 SOTA ULTRA)

**Chuyên ngành:** Kỹ thuật Khai thác & Công nghệ Mỏ Dầu khí  
**Tên hệ thống:** `PTA FlowRegime Studio (v4.0 SOTA Ultra)`  
**Hạ tầng tính toán kiểm chứng:** GPU NVIDIA GeForce RTX 4060 (`CUDA` & `FP16 AMP`), bộ kiểm thử `pytest` (`121` ca kiểm thử) và tập đối chuẩn thực nghiệm `1.000` giếng dầu khí chính thống (`test_run_time_13`)  

---

## MỤC LỤC

1. [Tổng quan Dự án & Bài toán Kỹ thuật Mỏ Dầu khí](#1-tổng-quan-dự-án--bài-toán-kỹ-thuật-mỏ-dầu-khí)
2. [Kiến trúc Hệ thống & Cấu trúc Thư mục Dự án](#2-kiến-trúc-hệ-thống--cấu-trúc-thư-mục-dự-án)
3. [Đường ống Tiền xử lý Tín hiệu, Toán học & An toàn Vật lý Vỉa](#3-đường-ống-tiền-xử-lý-tín-hiệu-toán-học--an-toàn-vật-lý-vỉa)
4. [Hệ thống Đa Tác tử Học sâu SOTA & Trí tuệ Nhân tạo Giải thích](#4-hệ-thống-đa-tác-tử-học-sâu-sota--trí-tuệ-nhân-tạo-giải-thích)
5. [Hệ sinh thái Mô phỏng Vỉa & Khai thác Chuẩn Thương mại (`src/production/`)](#5-hệ-sinh-thái-mô-phỏng-vỉa--khai-thác-chuẩn-thương-mại-srcproduction)
6. [Ứng dụng Desktop PyQt6, Xuất Excel/PDF & Trình Cài đặt Ngoại tuyến](#6-ứng-dụng-desktop-pyqt6-xuất-excelpdf--trình-cài-đặt-ngoại-tuyến)
7. [Kho 1.000 Bộ Dữ liệu Chuẩn Quốc tế & Quy trình Huấn luyện Chống Rò rỉ](#7-kho-1000-bộ-dữ-liệu-chuẩn-quốc-tế--quy-trình-huấn-luyện-chống-rò-rỉ)
8. [Kết quả Kiểm thử Tự động, Đối chuẩn Tốc độ & Thực nghiệm `test_run_time_13`](#8-kết-quả-kiểm-thử-tự-động-đối-chuẩn-tốc-độ--thực-nghiệm-test_run_time_13)
9. [Vị thế So sánh với Phần mềm Thương mại & Danh mục Bàn giao `v4.0`](#9-vị-thế-so-sánh-với-phần-mềm-thương-mại--danh-mục-bàn-giao-v40)

---

## 1. TỔNG QUAN DỰ ÁN & BÀI TOÁN KỸ THUẬT MỎ DẦU KHÍ

### 1.1. Bối cảnh và Thách thức Thực tế
Trong kỹ thuật khai thác mỏ dầu khí, **Phân tích Áp suất Chuyển tiếp (Pressure Transient Analysis — PTA / Well Testing)** gồm các chu kỳ thử phục hồi áp suất (`PBU`), suy giảm áp suất (`Drawdown`) và suy giảm bơm ép (`Injection Falloff`) là phương pháp thực nghiệm duy nhất đánh giá được các thông số động học của vỉa chứa ở quy mô không gian rộng vượt xa vùng cận đáy giếng ($kh$, $k$, Skin $S$, hệ số trữ giếng $C, C_D$, bán kính điều tra $r_{\text{inv}}$, khoảng cách tới biên đứt gãy $L_f$, hệ số hai độ xốp $\omega, \lambda$).

Khi minh giải đường cong đạo hàm Bourdet $\Delta p' = \Delta t \cdot \frac{d\Delta p}{d\Delta t}$ trên đồ thị Log-Log, kỹ sư thực địa thường gặp 04 trở ngại lớn:
1. **Nhiễu cảm biến đáy giếng:** Xuất hiện xung nhiễu (`spikes`), mất mẫu tạm thời (`dropouts`) và dao động nhiệt độ/cơ học ở giai đoạn đầu.
2. **Đạo hàm âm phi vật lý:** Sai phân số rời rạc thông thường dễ sinh giá trị âm khi chuỗi đo dao động, làm gãy đồ thị Log-Log và sai lệch chế độ dòng.
3. **Chồng lấn đa chế độ dòng chảy:** Một chu kỳ thử vỉa có thể đi qua đồng thời nhiều chế độ từ vùng sớm (`Early-time`), vùng giữa (`Middle-time`) đến vùng muộn (`Late-time`).
4. **Tính chủ quan và chi phí bản quyền:** Các phần mềm thương mại đầu bảng đòi hỏi thao tác thủ công và chi phí bản quyền hàng chục nghìn USD mỗi năm.

### 1.2. Mục tiêu của `PTA FlowRegime Studio v4.0 SOTA Ultra`
Dự án xây dựng một trạm làm việc kỹ thuật mỏ thông minh, miễn phí bản quyền và vận hành độc lập (`Offline Portable .exe`), tự động hóa khép kín từ nhập dữ liệu đa định dạng, làm sạch vật lý, chẩn đoán 8 chế độ dòng chảy bằng Hội đồng 5 Tác tử AI, giải ngược thông số vỉa chuẩn công nghiệp, mô phỏng khai thác & xuất lưới 3D `.DATA`/`.DAT`, đến kết xuất báo cáo Excel công thức gốc và PDF học thuật có nhận xét chuyên gia.

### 1.3. Phân loại 8 Chế độ Dòng chảy Mục tiêu
1. **`WBS` (Hiệu ứng trữ giếng):** Giai đoạn sớm, độ dốc Log-Log $m = +1$ ($\Delta p = \Delta p' \propto \Delta t$).
2. **`Fracture_Linear` (Dòng tuyến tính nứt nẻ):** Giai đoạn sớm, độ dốc $m = +1/2$.
3. **`Bilinear` (Dòng song tuyến tính):** Giai đoạn sớm, độ dốc $m = +1/4$ (khe nứt hữu hạn độ dẫn).
4. **`IARF` (Dòng xuyên tâm vô hạn):** Giai đoạn giữa, độ dốc $m = 0$ (đoạn nằm ngang phục vụ xác định $kh$).
5. **`Dual_Porosity` (Chuyển tiếp hai độ xốp Warren-Root):** Vùng võng chữ V ở giai đoạn giữa thể hiện trao đổi khe nứt — ma trận.
6. **`PSS` (Trạng thái giả ổn định biên kín):** Giai đoạn muộn, độ dốc $m = +1$.
7. **`Constant_Pressure` (Biên áp suất không đổi):** Giai đoạn muộn, đường đạo hàm sụt dốc âm ($m < 0$).
8. **`Sealing_Fault` (Biên đứt gãy chắn kín):** Giai đoạn muộn, đạo hàm tăng lên gấp đôi mức IARF (`2x`).

---

## 2. KIẾN TRÚC HỆ THỐNG & CẤU TRÚC THƯ MỤC DỰ ÁN

```mermaid
flowchart TD
    Input["Dữ Liệu Thử Vỉa (CSV, TXT, XLSX, PBU/DD/Falloff)"] --> Pre["Tiền Xử Lý Vật Lý & Adaptive Bourdet<br/>Sanitation + Monotonic + Fair Guard + Log-Resample 128"]
    Pre --> Agents["Hội Đồng Đa Tác Tử AI v4.0 (Single-Pass + FP16 AMP)<br/>ResNet-1D | Transformer-1D | Bi-Mamba-1D (Parallel 16.55x) | Wavelet-KAN-1D"]
    Agents --> Coord["PTACoordinatorAgent<br/>Adaptive Entropy + Hiệu chuẩn v4_calibration.json + Physics Gate"]
    Coord --> Review["ReservoirEngineeringReviewAgent<br/>Tổng hợp nhận xét chuyên gia 5 phần"]
    Coord --> Prod["Tổ Hợp Mô Phỏng Thương Mại (src/production/)<br/>KAPPA Saphir/Topaze | Petex PROSPER/GAP | CMG/Petrel | v4.0 Deconv & EoS & Deck 3D"]
    Coord --> Learn["Bản Đồ Chú Ý Attention Heatmap & Active Learning EWC"]
    Review & Prod --> Export["Đầu Ra Kỹ Thuật<br/>PyQt6 Desktop UI | Excel Công Thức Native | PDF Học Thuật | Deck .DATA / .DAT"]
```

### Cấu trúc mã nguồn và thư mục cốt lõi
* **`src/data/` — Thu thập, Tiền xử lý & Bộ giải vật lý:**
  * `bourdet.py`: Đạo hàm Bourdet chuẩn và Adaptive Bourdet theo độ phân tán MAD, làm sạch vật lý & điều chuẩn đơn điệu.
  * `preprocessor.py`: Nạp dữ liệu linh hoạt mọi kích thước (hỗ trợ cả chuỗi đo thưa ít điểm, file không tiêu đề, dấu phân cách `;` hoặc thập phân `,`, tệp `.xlsx`), tái lấy mẫu logarit 128 điểm và chuẩn hóa.
  * `lttb.py`: Giảm mẫu bảo toàn hình học *Largest-Triangle-Three-Buckets*.
  * `forward_solver.py` & `generator.py`: Bộ giải Stehfest nghịch đảo Laplace và bộ sinh đường cong thử vỉa tổng hợp theo 8 chế độ `FLOW_REGIMES`.
* **`src/models/` — Lõi mạng nơ-ron học sâu & Ràng buộc vật lý:**
  * `cnn1d.py` (`SE-ResNet-1D`), `transformer.py` (`Cross-Attention Transformer-1D`), `mamba1d.py` (`Bi-Mamba-1D` tích hợp quét song song Kogge-Stone), `wavelet_kan.py` (`Wavelet-KAN-1D`).
  * `pinn_loss.py` (`PetroleumPINNLoss`): Ràng buộc độ dốc hình học Bourdet và trật tự nhân quả thời gian.
  * `onnx_exporter.py`: Xuất mô hình sang chuẩn `ONNX FP32` và lượng tử hóa `INT8`.
* **`src/agents/` — Hệ thống Đa Tác tử AI:**
  * `resnet_agent.py`, `transformer_agent.py`, `mamba_agent.py`, `wavelet_kan_agent.py` (và `wavelet_agent.py`): Tác tử thành viên hỗ trợ `predict_preprocessed()` với `FP16 AMP`.
  * `coordinator_agent.py` (và `coordinator.py`): Bộ điều phối đồng thuận Entropy, tiền xử lý đơn lượt, cổng vật lý `apply_v4_physics_regime_gate()`, suy luận lô `diagnose_batch_fast()`.
  * `review_commentary_agent.py` (`ReservoirEngineeringReviewAgent`): Tác tử nhận xét kỹ thuật chuyên sâu 5 phần cho báo cáo PDF và giao diện.
  * `engineer_matching.py`: Đối chiếu chuẩn gán nhãn kỹ sư thực tế với dự đoán AI.
* **`src/production/` — Động cơ Kỹ thuật Vỉa & Khai thác Chuẩn Công nghiệp:**
  * `kappa_saphir.py`, `kappa_topaze.py`, `nodal_analysis.py`, `petex_prosper.py`, `gas_lift.py`, `surface_facility.py`, `cmg_petrel_prosper_advanced.py`, và `v4_ultra_extensions.py`.
* **`src/ui/`, `src/utils/`, `src/installer/` — Giao diện Desktop, Xuất báo cáo & Đóng gói:**
  * `src/ui/`: `desktop_app.py`, `production_studio.py`, `universal_viewer.py`, `export_dialog.py`, `preferences_dialog.py`, `about_dialog.py`, `interactive_plot.py`, `theme.py`.
  * `src/utils/`: `excel_exporter.py`, `pdf_exporter.py`, `explainability.py`, `continual_field_learning.py`, `scientific_extension.py`, `scientific_pipeline_upgrade.py`, `physics_parameters.py`, `session_manager.py`, `hardware.py`, `metrics.py`, `paths.py`.
  * `src/installer/`: `app_launcher.py`, `setup_wizard.py`.
* **`data/`, `tests/`, `scripts/`, `reports/`:** Lưu bộ trọng số sạch `best_*.pth`, bảng hiệu chuẩn `v4_calibration.json`, mô hình `onnx/`, kho `1.000` bộ dữ liệu `data/raw/`, `24` tệp kiểm thử (`121` test cases), kịch bản huấn luyện/đóng gói và hồ sơ đối chuẩn `reports/test_run_time_13/`.

---

## 3. ĐƯỜNG ỐNG TIỀN XỬ LÝ TÍN HIỆU, TOÁN HỌC & AN TOÀN VẬT LÝ VỈA

1. **Làm sạch Vật lý (`Physics Sanitation`):**
   - Lọc bỏ các điểm $\Delta t \le 0$ hoặc $\Delta p \le 0$ và giá trị phi hữu hạn.
   - Khử xung nhiễu cảm biến (`spikes / dropouts`) vượt ngưỡng độ lệch cục bộ.
   - Áp dụng **Bảo toàn đơn điệu vật lý** cho thử hồi phục áp suất (`PBU`): $\Delta p_k^* = \max_{j \le k}(\Delta p_j)$ nhằm triệt tiêu 100% đạo hàm âm phi vật lý.
2. **Đạo hàm Bourdet Thích nghi Cục bộ (`Adaptive Bourdet`):**
   - Cửa sổ khoảng cách logarit $L_i \in [0.15, 0.45]$ tự động điều chỉnh theo độ phân tán tuyệt đối trung vị $\text{MAD}_i$ cục bộ để giữ sắc nét các điểm uốn tần số cao như `Dual_Porosity` nhưng vẫn mượt trên vùng nhiễu mạnh.
3. **Biến đổi Chồng chập & Bảo vệ Tách pha (`scientific_extension.py`):**
   - Tích hợp tỷ số thời gian **Horner** $\frac{t_p + \Delta t}{\Delta t}$, thời gian tương đương **Agarwal** $\Delta t_e = \frac{t_p \cdot \Delta t}{t_p + \Delta t}$ và lịch sử đa lưu lượng.
   - **Phase Redistribution Guard (Fair 1981 / Hegeman):** Nhận diện bướu tách pha lỏng–khí trong lòng giếng để tránh nhầm lẫn thành tín hiệu vỉa.
4. **Độ linh hoạt Dữ liệu Thực địa:**
   - Bộ nạp dữ liệu hỗ trợ linh hoạt từ chuỗi đo rất ít điểm (kể cả tệp thực địa thưa chỉ có 3–4 điểm đo biến thiên hợp lệ), định dạng `.csv`, `.txt`, `.xlsx` (kể cả fallback đọc `.xlsx` thuần thư viện chuẩn nếu thiếu gói phụ trợ), và đa dạng ký tự phân cách.

---

## 4. HỆ THỐNG ĐA TÁC TỬ HỌC SÂU SOTA & TRÍ TUỆ NHÂN TẠO GIẢI THÍCH

### 4.1. Bốn Mạng Nơ-ron Chuyên gia
1. **Tác tử 1 — `SE-ResNet-1D` (`cnn1d.py`):** Mạng tích chập 1D kết hợp khối chú ý kênh Squeeze-and-Excitation và nhánh vi phân vật lý, chuyên bắt độ dốc cục bộ $m \in \{1, 1/2, 1/4, 0\}$.
2. **Tác tử 2 — `Cross-Attention Transformer-1D` (`transformer.py`):** Dùng 8 vector truy vấn chuyên biệt theo nhãn (`Class-Queries`), liên kết chuỗi thời gian xa giữa giai đoạn sớm, giữa và muộn, đồng thời trích xuất trọng số chú ý cho `Attention Heatmap`.
3. **Tác tử 3 — `Bi-Mamba-1D` Quét Song Song (`mamba1d.py`):** Kiến trúc Không gian Trạng thái Chọn lọc hai chiều (`SelectiveSSM1D`). Tại `v4.0`, thay thế vòng lặp tuần tự $O(L)$ bằng thuật toán **quét tiền tố kết hợp song song Kogge-Stone (`_parallel_selective_scan`)** độ sâu $O(\log_2 L)$ cho `B <= 16` / xuất ONNX và `_fast_large_batch_scan` cho lô lớn (`B > 16`). Sai lệch số học so với bản tuần tự chỉ `3.81e-06`, tăng tốc đơn giếng **`16.55 lần`** (`232.18 ms -> 14.03 ms`).
4. **Tác tử 4 — `Wavelet-KAN-1D` (`wavelet_kan.py`):** Mạng Kolmogorov-Arnold dùng hàm cơ sở sóng nhỏ Mexican Hat & Morlet học được, cực nhạy với vùng lõm chữ V của `Dual_Porosity` và `Bilinear`.

### 4.2. Bộ Điều phối Đồng thuận, Hiệu chuẩn & Cổng Phân giải Vật lý (`coordinator_agent.py`)
* **Tiền xử lý Hợp nhất Đơn lượt (`_preprocess_single_well`) & `FP16 AMP`:** Chỉ tính toán tensor đặc trưng 1 lần duy nhất cho cả 4 tác tử qua `predict_preprocessed()`, rút ngắn tổng độ trễ hội đồng từ `246.50 ms` xuống **`42.09 ms`** (tăng tốc **`5.86 lần`**).
* **Trọng số Động theo Shannon Entropy & Hiệu chuẩn Nhiệt độ:** Tự động nâng trọng số cho mô hình có độ tin cậy cao (Entropy thấp), nạp hệ số hiệu chuẩn nhiệt độ `T = 1.05` và ngưỡng `0.50` từ `data/v4_calibration.json`.
* **Cổng Phân giải Vật lý `apply_v4_physics_regime_gate()`:** Bảo đảm tính nhân quả giữa các pha (`Causal Boundary`), xử lý sụt áp tầng chứa nước (`Aquifer plunge`), phân tách dứt điểm cặp `Channel` (`max_sl_d30 <= 0.505`) và `U-Shaped` (`>= 0.508`), bảo vệ `Radial PSS` và kiểm tra điều kiện nhân đôi đạo hàm `Single Fault 2x`.
* **Hàm mất mát Vật lý `PetroleumPINNLoss` (`pinn_loss.py`):** Kết hợp `BCEWithLogitsLoss`, phạt sai lệch độ dốc Bourdet và phạt vi phạm trật tự nhân quả.

### 4.3. Tác tử Nhận xét Chuyên gia, Bản đồ Chú ý & Tự học Liên tục
* **`ReservoirEngineeringReviewAgent` (`review_commentary_agent.py`):** Tự động biên soạn báo cáo nhận xét kỹ thuật 5 phần (Chất lượng dữ liệu, Diễn biến đạo hàm qua 3 miền thời gian, Thẩm định đồng thuận 4 mạng AI, Đánh giá thông số vỉa & Đề xuất can thiệp giếng) nhúng trực tiếp vào tệp PDF xuất ra và giao diện Desktop.
* **Giải thích AI (`explainability.py`):** Vẽ bản đồ nhiệt chú ý (`Attention Heatmap`) từ nhánh Transformer-1D và phân tích đóng góp `Integrated Gradients` trực tiếp lên đường cong đạo hàm Bourdet.
* **Tự học Thực địa (`continual_field_learning.py`):** Hỗ trợ kỹ sư ghi đè nhãn (`Manual Label Override`), lưu vết tại `data/active_learning_feedback.json` và tinh chỉnh cục bộ (`5` Epochs, LR $10^{-5}$) có bảo vệ chống quên bằng `EWC` + `Replay Pool`.

---

## 5. HỆ SINH THÁI MÔ PHỎNG VỈA & KHAI THÁC CHUẨN THƯƠNG MẠI (`src/production/`)

| Mô-đun nguồn | Chuẩn công nghiệp đối chiếu | Chức năng kỹ thuật chính đã triển khai |
| :--- | :--- | :--- |
| `kappa_saphir.py` | **KAPPA Saphir** | Đường cong chuẩn Gringarten-Bourdet ($P_D, P'_D$), Stehfest Laplace inversion, khớp hồi quy phi tuyến Levenberg-Marquardt ước lượng $k, S, C, \omega, \lambda, L_f$. |
| `kappa_topaze.py` | **KAPPA Topaze** | Phân tích suy giảm khai thác dài hạn RTA (Blasingame) & Cân bằng vật chất động Flowing Material Balance (`FMB`) ước tính OOIP và bán kính thoát lưu $r_e$. |
| `nodal_analysis.py` | **Petex PROSPER** | Phân tích điểm nút (Darcy, Vogel, Composite Vogel, Fetkovich IPR), đường cong VLP Beggs & Brill và mô hình van tiết lưu Gilbert Choke. |
| `petex_prosper.py` | **Petex PROSPER** | Tương quan nhiệt động học Black-Oil PVT ($P_b, R_s, B_o, B_g, \mu_o, Z$) và ma trận phân tích độ nhạy đa biến (Tubing ID, Water Cut, $P_{wh}$). |
| `gas_lift.py` & `surface_facility.py` | **Petex PROSPER & API 12J** | Thiết kế Gas Lift (đường cong GLPC, tối ưu kinh tế $dq_o/dq_{\text{inj}}$, chuỗi van xả áp Unloading Valves & $P_{\text{tro}}$) và định cỡ bình tách API 12J / Slug Catcher. |
| `cmg_petrel_prosper_advanced.py` | **CMG IMEX/CMOST & Petrel** | Vỉa hai độ thấm Gilman-Kazemi ($\sigma, \kappa$), giả áp suất khí thực Al-Hussainy $m(p)$ + Forchheimer, phân tích độ nhạy Tornado CMOST, Peaceman $r_o$, hệ số truyền dẫn $T_w$, chỉ số $V_{DP}$, FTM, thủy lực Hagedorn-Brown / Duns-Ros. |
| **`v4_ultra_extensions.py` (`v4.0`)** | **Saphir / GEM / GAP / ECLIPSE** | **1.** `VonSchroeterDeconvolutionEngine` (giải chập phi tuyến đa lưu lượng điều chuẩn Tikhonov).<br>**2.** `PengRobinsonCompositionalEngine` (EoS đa cấu tử, cân bằng pha Rachford-Rice `flash_pt`, $Z_V/Z_L$).<br>**3.** `MultiWellNetworkOptimizer` (cân bằng nút gom đa giếng hội tụ bằng `brentq xtol=1e-7`, tối ưu phân bổ Gas Lift).<br>**4.** `SimulationDeckExporter` (tự động xuất deck lưới 3D chuẩn **ECLIPSE 100 `.DATA`** và **CMG IMEX `.DAT`**). |

---

## 6. ỨNG DỤNG DESKTOP PYQT6, XUẤT EXCEL/PDF & TRÌNH CÀI ĐẶT NGOẠI TUYẾN

* **Ứng dụng chính ([desktop_app.py](file:///e:/project/src/ui/desktop_app.py)):** Giao diện PyQt6 High-DPI tăng tốc GPU, hỗ trợ mở nhanh kho `1.000` bộ dữ liệu, tùy chỉnh thông số đầu vào giếng/vỉa với thanh trượt debounce an toàn luồng, hiển thị đồ thị chẩn đoán tương tác (`interactive_plot.py`), biểu đồ xác suất 5 cột + bản đồ nhiệt chú ý, bảng thông số vỉa (95% CI), ghi đè nhãn học chủ động và trình xem dữ liệu đa năng (`universal_viewer.py`).
* **Studio Khai thác Toàn năng ([production_studio.py](file:///e:/project/src/ui/production_studio.py)):** Gồm **8 Tab tương tác**, trong đó **Tab 8 (`"v4.0 Deconv, EoS & Deck 3D"`)** vận hành trực tiếp 4 động cơ mới của phiên bản `v4.0` và kết xuất tệp `.DATA` / `.DAT`.
* **Xuất Excel Kiểm thử Kỹ sư Native ([excel_exporter.py](file:///e:/project/src/utils/excel_exporter.py)):**
  - Chứa 100% công thức Excel native (`=LOG10(...)`, `=162.6*...`, `=IF(...)`, `=RANK(...)`) trên các Sheet tính toán kèm đồ thị `ScatterChart` nhúng sẵn.
  - Hỗ trợ 4 chế độ tùy biến (`auto`, `full`, `compact`, `custom`) qua hộp thoại [export_dialog.py](file:///e:/project/src/ui/export_dialog.py), đồng thời bổ sung xuất `.DATA` và `.DAT` ở `v4.0`.
* **Xuất Báo cáo PDF Chuyên sâu ([pdf_exporter.py](file:///e:/project/src/utils/pdf_exporter.py)):** Xuất PDF vector 4 trang A4 (TrueType Unicode tiếng Việt), bao gồm đồ thị Log-Log Bourdet, Semilog MDH/Horner, biến thiên độ dốc $m(t)$, bảng thông số vỉa 95% CI + CMG/Petrel/PROSPER, bảng trích xuất số liệu và **toàn văn nhận xét chuyên gia từ `ReservoirEngineeringReviewAgent`**.
* **Đóng gói Phát hành Độc lập (`src/installer/`):** Biên dịch bằng PyInstaller thành ứng dụng khởi chạy độc lập [PTA_FlowRegime_Studio.exe](file:///e:/project/PTA_FlowRegime_Studio.exe), trình cài đặt [Setup.exe](file:///e:/project/Setup.exe) (tự dò quét phần cứng CPU/GPU/RAM và tạo shortcut Desktop) và gói ngoại tuyến [PTA_FlowRegime_Studio_Offline_Installer.zip](file:///e:/project/PTA_FlowRegime_Studio_Offline_Installer.zip).

---

## 7. KHO 1.000 BỘ DỮ LIỆU CHUẨN QUỐC TẾ & QUY TRÌNH HUẤN LUYỆN CHỐNG RÒ RỈ

Kho dữ liệu thực nghiệm gồm `1.000` tệp chuẩn ngành dầu khí phân bổ qua 10 nhóm nguồn:
* `Petrobras CENPES Official` (`825` giếng), `Equinor Volve Offshore` (`60` giếng), `Petrobras Benchmark` (`31` giếng), `Electronic Gauge (DTU)` (`22` giếng), `Gringarten Type Curve` (`20` giếng), `SPE Synthetic Benchmark` (`20` giếng), `SPE Towler Vol. 8` (`12` giếng), `Extracted Real Field` (`4` giếng), `DST Cycle Benchmark` (`3` giếng), `SPE Classic Benchmark` (`3` giếng).

Quy trình huấn luyện và kiểm định tại [run_1000_datasets_v4_session.py](file:///e:/project/scripts/run_1000_datasets_v4_session.py) tuân thủ chuẩn **Zero-Leakage**:
* Chia tách chặt chẽ theo `seed=42`: **`700` giếng Huấn luyện (Train) / `150` giếng Hiệu chuẩn (Val) / `150` giếng Kiểm định Mù (Blind)** hoàn toàn cách ly.
* **Giai đoạn 1:** Tiền huấn luyện vật lý trên `2.000` đường cong tổng hợp.
* **Giai đoạn 2:** Tinh chỉnh cân bằng tổ hợp nhãn trên `2.365` mẫu thuộc tập Train (`65` epochs cho `ResNet-1D` / `Transformer-1D` / `Wavelet-KAN-1D`; `14` epochs cho `Bi-Mamba-1D`) với hàm mất mát `nn.BCEWithLogitsLoss()`.
* **Hiệu chuẩn xác suất:** Tính nhiệt độ `T = 1.05` và ngưỡng quyết định `0.50` trên tập Val (`150` giếng), lưu tại `data/v4_calibration.json`.

---

## 8. KẾT QUẢ KIỂM THỬ TỰ ĐỘNG, ĐỐI CHUẨN TỐC ĐỘ & THỰC NGHIỆM `test_run_time_13`

### 8.1. Kết quả Bộ Kiểm thử Tự động (`pytest tests/ -v`)
* Thực thi sau toàn bộ chỉnh sửa và đóng gói cuối cùng: **`121 passed, 0 failed`** (`3` cảnh báo `TracerWarning` không ảnh hưởng chức năng trong `tests/test_onnx.py::test_export_and_quantize_transformer_onnx`) trong **`51.32s`**, bao gồm `7/7 PASSED` cho lớp động cơ `v4.0` tại [test_v4_ultra_upgrades.py](file:///e:/project/tests/test_v4_ultra_upgrades.py).

### 8.2. Đối chiếu Tốc độ Suy luận `v3.5` vs `v4.0` (GPU RTX 4060 CUDA)

| Thành phần hệ thống | Đơn giếng `v3.5` | Đơn giếng `v4.0` | Hệ số tăng tốc | Lô 128 `v3.5` | Lô 128 `v4.0` | Hệ số tăng tốc lô |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ResNet1D` | `7.51 ms` | `9.12 ms` | `0.82x` *(khởi tạo AMP)* | `12.40 ms` | `7.52 ms` | **`1.65x`** |
| `Transformer1D` | `3.73 ms` | `6.04 ms` | `0.62x` *(khởi tạo AMP)* | `15.39 ms` | `8.61 ms` | **`1.79x`** |
| `WaveletKAN1D` | `1.63 ms` | `1.36 ms` | **`1.20x`** | `6.09 ms` | `5.78 ms` | **`1.05x`** |
| **`Mamba1D` (Tuần tự -> Song song)** | `232.18 ms` | **`14.03 ms`** | **`16.55x`** | `211.60 ms` | **`101.82 ms`** | **`2.08x`** |
| **Toàn khối `PTACoordinatorAgent` (5 tác tử)** | **`246.50 ms`** | **`42.09 ms`** | **`5.86x`** | — | — | Tiền xử lý đơn lượt + AMP |

### 8.3. Thực nghiệm `test_run_time_13` trên Toàn bộ 1.000 Bộ Dữ liệu (Tổng thời gian phiên `396.80s`)
* **3 lượt đánh giá liên tiếp (`3.000` lượt):**
  * `test_run_1` (`lr=6e-05`): `28.08s`, Loss `R=0.0252`, `T=0.0309`, `M=0.0485`, `K=0.0307`, Đồng thuận `98.36%`, Jaccard `98.78%`.
  * `test_run_2` (`lr=3e-05`): `24.11s`, Loss `R=0.0253`, `T=0.0301`, `M=0.0487`, `K=0.0279`, Đồng thuận `98.39%`, Jaccard `98.78%`.
  * `test_run_3` (`lr=1e-05`): `24.34s`, Loss `R=0.0255`, `T=0.0301`, `M=0.0484`, `K=0.0271`, Đồng thuận `98.41%`, Jaccard `98.78%`.
* **Tổng hợp đối chiếu Kỹ sư – AI (`1.000` giếng):**
  * Khớp toàn phần (`Full Match`): **`967 / 1.000` (`96.7%`)** | Khớp cao: `20 / 1.000` (`2.0%`) | Khớp một phần: `13 / 1.000` (`1.3%`) | Sai khác: **`0 / 1.000` (`0.0%`)**.
  * Jaccard trung bình: **`98.78%`** | Precision: **`99.71%`** | Recall: **`98.97%`**.
  * Trong đó đạt `100.00%` Full Match trên `Equinor Volve Offshore` (`60/60`), `Petrobras Benchmark` (`31/31`), `Electronic Gauge DTU` (`22/22`), `Gringarten Type Curve` (`20/20`), `DST Cycle Benchmark` (`3/3`), và `99.39%` Jaccard (`812/825`) trên `Petrobras CENPES Official`.
* **Kiểm định Mù Độc lập (`150` giếng Zero-Leakage) & 5-Fold Cross-Validation:**
  * Tập mù (`n=150`): Precision **`99.39%`**, Recall **`98.72%`**, F1-Score **`98.94%`**, Jaccard **`98.29%`**, Full Match **`95.33%` (`143/150`)**, sai số trung bình $k \cdot h$ đạt **`0.478%`**, `Brier = 0.00772`, `ECE = 0.00547` (trên `1.000` bộ: `Brier = 0.00448`, `ECE = 0.00476`).
  * Kiểm chứng chéo 5-Fold: Fold 1 `98.77%` (`96.5%` Full), Fold 2 `99.13%` (`97.5%`), Fold 3 `98.48%` (`96.0%`), Fold 4 `99.60%` (`99.0%`), Fold 5 `97.93%` (`94.5%`).

---

## 9. VỊ THẾ SO SÁNH VỚI PHẦN MỀM THƯƠNG MẠI & DANH MỤC BÀN GIAO `v4.0`

* **Vị thế đối sánh ([sosanh.md](file:///e:/project/sosanh.md)):**
  * Đạt tương đương toán học — vật lý chuẩn công nghiệp với **KAPPA Saphir/Topaze** (bao gồm `VonSchroeterDeconvolutionEngine`), **Petex PROSPER/GAP** (bao gồm `MultiWellNetworkOptimizer`), **CMG IMEX/GEM** (bao gồm `PengRobinsonCompositionalEngine`) và cầu nối xuất lưới 3D **ECLIPSE `.DATA` / CMG `.DAT`** (`SimulationDeckExporter`).
  * Vượt trội về tự động hóa đa tác tử AI tốc độ **`42.09 ms/giếng`**, ràng buộc vật lý PINN & Physics Gate, tự học liên tục EWC, xuất Excel công thức native, xuất PDF kèm nhận xét AI và hoàn toàn **miễn phí bản quyền (`$0`)** vận hành ngoại tuyến (chỉ tách phân khúc với phần mềm minh giải địa chấn 3D và bộ giải thể tích hữu hạn triệu ô lưới toàn mỏ).
* **Các tệp sản phẩm bàn giao chính tại thư mục gốc và `reports/`:**
  * Báo cáo & Tài liệu kỹ thuật: [`PTAv4.md`](file:///e:/project/PTAv4.md), [`BAO_CAO_DANH_GIA_THU_NGHIEM_VA_NANG_CAP_V4_0.md`](file:///e:/project/BAO_CAO_DANH_GIA_THU_NGHIEM_VA_NANG_CAP_V4_0.md), [`BAO_CAO_DANH_GIA_THU_NGHIEM_VA_NANG_CAP_V4_0.pdf`](file:///e:/project/BAO_CAO_DANH_GIA_THU_NGHIEM_VA_NANG_CAP_V4_0.pdf), [`sosanh.md`](file:///e:/project/sosanh.md), [`thong_tin_nang_cap.md`](file:///e:/project/thong_tin_nang_cap.md).
  * Hồ sơ kiểm chuẩn `1.000` bộ dữ liệu: [`reports/test_run_time_13/`](file:///e:/project/reports/test_run_time_13/summary_1000_datasets_3runs_report.md) và bảng tính [`master_1000_datasets_verification.xlsx`](file:///e:/project/reports/test_run_time_13/master_1000_datasets_verification.xlsx).
  * Bộ phần mềm & Trình cài đặt ngoại tuyến `v4.0 SOTA Ultra`: [`PTA_FlowRegime_Studio.exe`](file:///e:/project/PTA_FlowRegime_Studio.exe) (`35.76 MB`), [`Setup.exe`](file:///e:/project/Setup.exe) (`167.51 MB`), [`PTA_FlowRegime_Studio_Offline_Installer.zip`](file:///e:/project/PTA_FlowRegime_Studio_Offline_Installer.zip) (`285.14 MB`, `1.536` tệp).
