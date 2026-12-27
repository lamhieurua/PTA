# TỔNG QUAN VÀ ĐÁNH GIÁ TOÀN DIỆN DỰ ÁN PTA FLOWREGIME STUDIO (v4.0 SOTA ULTRA / v4.1 CONTINUAL & GEMMA 4 26B)

**Chuyên ngành:** Kỹ thuật Khai thác & Công nghệ Mỏ Dầu khí  
**Tên hệ thống:** `PTA FlowRegime Studio` (`v4.0 SOTA Ultra`, trọng số học liên tục `v4.1_Continual_10000_SOTA`, trợ lý chuyên gia ngoại tuyến `Gemma 4 26B A4B`)  
**Thời điểm cập nhật hồ sơ:** `20/12/2026`  
**Hạ tầng tính toán kiểm chứng:** GPU NVIDIA GeForce RTX 4060 (`CUDA`, `FP16 AMP`), kho dữ liệu chuẩn hóa `10.000` giếng dầu khí (`1.000` gốc + `9.000` mở rộng), kho SFT `16.000` hội thoại chuyên ngành dầu khí và `26` mô-đun kiểm thử tự động `pytest`

---

## MỤC LỤC

1. [Tổng quan Dự án & Bài toán Kỹ thuật Mỏ Dầu khí](#1-tổng-quan-dự-án--bài-toán-kỹ-thuật-mỏ-dầu-khí)
2. [Kiến trúc Hệ thống & Cấu trúc Mã nguồn Hiện hành](#2-kiến-trúc-hệ-thống--cấu-trúc-mã-nguồn-hiện-hành)
3. [Đường ống Tiền xử lý Tín hiệu, Đạo hàm Thích nghi & An toàn Vật lý](#3-đường-ống-tiền-xử-lý-tín-hiệu-đạo-hàm-thích-nghi--an-toàn-vật-lý)
4. [Hội đồng Đa Tác tử Học sâu, Học Liên tục & Tác tử Nhận xét](#4-hội-đồng-đa-tác-tử-học-sâu-học-liên-tục--tác-tử-nhận-xét)
5. [Trợ lý Kỹ sư Dầu khí Ngoại tuyến Gemma 4 26B A4B & Các Nâng cấp Trọng tâm](#5-trợ-lý-kỹ-sư-dầu-khí-ngoại-tuyến-gemma-4-26b-a4b--các-nâng-cấp-trọng-tâm)
6. [Hệ sinh thái Mô phỏng Vỉa & Khai thác Chuẩn Công nghiệp](#6-hệ-sinh-thái-mô-phỏng-vỉa--khai-thác-chuẩn-công-nghiệp)
7. [Kho Dữ liệu 10.000 Giếng & Bộ Huấn luyện SFT 16.000 Hội thoại](#7-kho-dữ-liệu-10000-giếng--bộ-huấn-luyện-sft-16000-hội-thoại)
8. [Quy trình Huấn luyện Google Colab & Kết quả Đối chuẩn Mù](#8-quy-trình-huấn-luyện-google-colab--kết-quả-đối-chuẩn-mù)
9. [Ứng dụng Desktop PyQt6, Xuất Báo cáo & Bộ Cài đặt Ngoại tuyến](#9-ứng-dụng-desktop-pyqt6-xuất-báo-cáo--bộ-cài-đặt-ngoại-tuyến)
10. [Danh mục Kiểm thử & Tệp Sản phẩm Bàn giao Hiện tại](#10-danh-mục-kiểm-thử--tệp-sản-phẩm-bàn-giao-hiện-tại)

---

## 1. TỔNG QUAN DỰ ÁN & BÀI TOÁN KỸ THUẬT MỎ DẦU KHÍ

### 1.1. Bối cảnh Kỹ thuật
Trong kỹ thuật khai thác mỏ dầu khí, **Phân tích Áp suất Chuyển tiếp (`PTA` / Well Testing)** bao gồm các phép thử phục hồi áp suất (`PBU`), suy giảm áp suất (`DD` / Drawdown) và suy giảm bơm ép (`Falloff`) là phương pháp thực nghiệm nền tảng để xác định các thông số động học của vỉa chứa vượt xa vùng cận đáy giếng ($kh$, $k$, Skin $S$, hệ số trữ giếng $C, C_D$, bán kính điều tra $r_{\text{inv}}$, khoảng cách tới biên đứt gãy $L_f$, hệ số hai độ xốp $\omega, \lambda$).

Khi phân tích đường cong đạo hàm Bourdet $\Delta p' = \Delta t \cdot \frac{d\Delta p}{d\Delta t}$ trên đồ thị Log-Log, kỹ sư thực địa thường đối mặt với các thách thức chính:
1. **Nhiễu cảm biến đáy giếng:** Xung nhiễu (`spikes`), mất mẫu tạm thời (`dropouts`), trôi nhiệt độ và nhiễu tách pha sớm.
2. **Đạo hàm âm phi vật lý:** Sai phân rời rạc thông thường dễ phát sinh giá trị âm khi tín hiệu dao động, phá vỡ hiển thị Log-Log.
3. **Chồng lấn đa chế độ dòng chảy:** Một chu kỳ thử vỉa đi qua nhiều chế độ nối tiếp hoặc đồng thời từ miền sớm (`Early-time`), miền giữa (`Middle-time`) đến miền muộn (`Late-time`).
4. **Tính chủ quan và giới hạn vận hành ngoại tuyến:** Việc minh giải phụ thuộc nhiều vào kinh nghiệm cá nhân, trong khi các phần mềm thương mại có chi phí bản quyền cao và yêu cầu môi trường triển khai chuyên biệt.

### 1.2. Mục tiêu và Phạm vi Hệ thống
`PTA FlowRegime Studio` là trạm làm việc kỹ thuật mỏ hoạt động độc lập (`Offline Portable`), tích hợp khép kín từ:
- Tiền xử lý tín hiệu đa định dạng (`.csv`, `.txt`, `.xlsx`) với cơ chế khử nhiễu thích nghi và bảo toàn vật lý.
- Chẩn đoán 8 chế độ dòng chảy bằng Hội đồng Đa Tác tử Học sâu (`SE-ResNet-1D`, `Transformer-1D`, `Bi-Mamba-1D`, `Wavelet-KAN-1D`) điều phối bởi `PTACoordinatorAgent`.
- Tự động sinh báo cáo nhận xét kỹ thuật qua `ReservoirEngineeringReviewAgent`.
- Hỏi đáp, giải thích cơ chế vật lý và rà soát công thức trực tiếp ngoại tuyến qua trợ lý chuyên gia **Gemma 4 26B A4B** (`llama-server.exe` + `LoRA` chuyên ngành dầu khí).
- Mô phỏng vỉa, giải chập đa lưu lượng, nhiệt động `EoS`, tối ưu mạng lưới khai thác đa giếng và xuất tệp lưới mô phỏng 3D `.DATA` / `.DAT`.
- Xuất bảng tính Excel kiểm thử kỹ sư chứa công thức gốc OpenPyXL, báo cáo PDF học thuật và gói cài đặt di động ngoại tuyến `ZIP64`.

### 1.3. Danh mục 8 Chế độ Dòng chảy Mục tiêu
1. **`WBS` (Hiệu ứng trữ giếng):** Vùng sớm, độ dốc Log-Log $m = +1$.
2. **`Fracture_Linear` (Dòng tuyến tính nứt nẻ):** Vùng sớm, độ dốc $m = +1/2$.
3. **`Bilinear` (Dòng song tuyến tính):** Vùng sớm, độ dốc $m = +1/4$.
4. **`IARF` (Dòng xuyên tâm vô hạn):** Vùng giữa, độ dốc $m = 0$ (xác định $kh$).
5. **`Dual_Porosity` (Hai độ xốp Warren-Root):** Vùng võng chữ V ở giai đoạn giữa thể hiện trao đổi khe nứt — ma trận.
6. **`PSS` (Trạng thái giả ổn định biên kín):** Vùng muộn, độ dốc $m = +1$.
7. **`Constant_Pressure` (Biên áp suất không đổi):** Vùng muộn, đạo hàm sụt dốc âm ($m < 0$).
8. **`Sealing_Fault` (Biên đứt gãy chắn kín):** Vùng muộn, đạo hàm tăng gấp đôi mức IARF (`2x`).

---

## 2. KIẾN TRÚC HỆ THỐNG & CẤU TRÚC MÃ NGUỒN HIỆN HÀNH

```mermaid
flowchart TD
    Input["Dữ Liệu Thử Vỉa (CSV, TXT, XLSX, PBU/DD/Falloff)"] --> Pre["Tiền Xử Lý Vật Lý & Adaptive Bourdet<br/>Sanitation + Monotonic + Fair Guard + Log-Resample 128"]
    Pre --> Agents["Hội Đồng Đa Tác Tử AI (Single-Pass + FP16 AMP)<br/>ResNet-1D | Transformer-1D | Bi-Mamba-1D | Wavelet-KAN-1D"]
    Agents --> Coord["PTACoordinatorAgent<br/>Entropy + Hiệu chuẩn v4_calibration.json + Physics Gate"]
    Coord --> Review["ReservoirEngineeringReviewAgent<br/>Nhận xét kỹ thuật chuyên sâu 5 phần"]
    Coord --> Gemma["GemmaPTACopilot & llama-server.exe<br/>Gemma 4 26B A4B (UD-Q4_K_XL) + LoRA scale=0.38"]
    Gemma --> MathUI["math_markdown_renderer.py<br/>Matplotlib Mathtext 160 DPI + Cambria Math"]
    Coord --> Prod["Mô Phỏng Công Nghiệp (src/production/)<br/>Saphir/Topaze | PROSPER/GAP | CMG/Petrel | v4.0 Ultra"]
    Coord --> Learn["Attention Heatmap & Active Learning EWC"]
    Review & Prod & MathUI --> Export["Đầu Ra Kỹ Thuật<br/>PyQt6 Desktop | Excel Native | PDF Học Thuật | .DATA / .DAT"]
```

### Phân rã cấu trúc thư mục chính của dự án (`E:\project\`)
- **`src/data/`:** `bourdet.py`, `preprocessor.py`, `lttb.py`, `forward_solver.py`, `generator.py`.
- **`src/models/`:** `cnn1d.py` (`SE-ResNet-1D`), `transformer.py` (`Transformer-1D`), `mamba1d.py` (`Bi-Mamba-1D` song song Kogge-Stone), `wavelet_kan.py` (`Wavelet-KAN-1D`), `pinn_loss.py` (`PetroleumPINNLoss`), `onnx_exporter.py`.
- **`src/agents/`:** `resnet_agent.py`, `transformer_agent.py`, `mamba_agent.py`, `wavelet_kan_agent.py`, `wavelet_agent.py`, `coordinator_agent.py`, `coordinator.py`, `review_commentary_agent.py`, `gemma_copilot_agent.py`, `engineer_matching.py`.
- **`src/production/`:** `kappa_saphir.py`, `kappa_topaze.py`, `nodal_analysis.py`, `petex_prosper.py`, `gas_lift.py`, `surface_facility.py`, `cmg_petrel_prosper_advanced.py`, `v4_ultra_extensions.py`.
- **`src/ui/`:** `desktop_app.py`, `production_studio.py`, `gemma_chat_dock.py`, `math_markdown_renderer.py`, `export_dialog.py`, `universal_viewer.py`, `interactive_plot.py`, `preferences_dialog.py`, `about_dialog.py`, `theme.py`.
- **`src/utils/`:** `excel_exporter.py`, `pdf_exporter.py`, `continual_field_learning.py`, `explainability.py`, `physics_parameters.py`, `scientific_extension.py`, `scientific_pipeline_upgrade.py`, `session_manager.py`, `hardware.py`, `metrics.py`, `paths.py`.
- **`src/installer/`:** `app_launcher.py`, `setup_wizard.py`.
- **`app/`:** Giao diện web nội bộ nhẹ (`app/app.py`, `app/templates/index.html`).
- **`data/`:**
  - `best_resnet1d.pth` (`28.3 MB`), `best_transformer.pth` (`5.6 MB`), `best_mamba1d.pth` (`2.6 MB`), `best_wavelet_kan1d.pth` (`1.1 MB`), `v4_calibration.json` (cập nhật `12/12/2026` theo bản huấn luyện liên tục `v4.1_Continual_10000_SOTA`).
  - `adapted_periodic_weights.pth` (`36.6 MB`), `continual_learning_history.json`, `active_learning_feedback.json`.
  - `onnx/`: đủ 8 tệp `FP32` và `INT8` (`resnet1d`, `transformer1d`, `mamba1d`, `wavelet_kan1d`).
  - `raw/` (`1.005` tệp, gồm `1.000` giếng gốc chuẩn hóa) và `raw_expanded/` (`9.002` tệp, gồm `9.000` giếng mới, `manifest_10000.json`, `dataset_catalog_10000.csv`).
  - `llm_finetune/`: `gemma4_petroleum_sft.jsonl` (`102.34 MB`, `16.000` hội thoại) và `corpus_summary.json`.
- **`llm_engine/`:** Chạy cục bộ `llama-server.exe` (CUDA `13.5`, `cublas64_13.dll`, `cublasLt64_13.dll`, `ggml-cuda.dll`), mô hình nền `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (`16.222,94 MB`), bộ chiếu thị giác `mmproj-BF16.gguf` (`1.139,48 MB`) và bộ thích nghi `gemma-4-26b-a4b-petroleum-lora.gguf` (`929,44 MB`, đồng bộ từ `llm_engine-trained/`).
- **`notebooks/`:** `Colab_01_PTA_MultiAgent_Continual_Training.ipynb`, `Colab_02_Finetune_Gemma4_26B_A4B_Q4K_XL_Petroleum.ipynb`, `PTA_Flow_Regime_Recognition.ipynb`.
- **`scripts/`:** Gồm `24` kịch bản tự động hóa thu thập dữ liệu (`harvest_9000_clean_pta.py`), xây dựng kho SFT (`build_petroleum_llm_corpus.py`), tạo notebook (`build_colab_notebooks.py`), chạy kiểm chuẩn `1.000` giếng (`run_1000_datasets_v4_session.py`), xuất PDF/Excel và đóng gói ngoại tuyến (`build_offline_zip.py`).
- **`tests/`:** `26` mô-đun kiểm thử tự động `test_*.py`.

---

## 3. ĐƯỜNG ỐNG TIỀN XỬ LÝ TÍN HIỆU, ĐẠO HÀM THÍCH NGHI & AN TOÀN VẬT LÝ

1. **Làm sạch Vật lý (`Physics Sanitation`):** Lọc bỏ các giá trị $\Delta t \le 0$, $\Delta p \le 0$, `NaN`/`Inf`; khử xung nhiễu cảm biến (`spikes / dropouts`); áp dụng điều chuẩn đơn điệu vật lý cho thử hồi phục áp suất (`PBU`) để loại bỏ đạo hàm âm phi vật lý.
2. **Đạo hàm Bourdet Thích nghi (`Adaptive Bourdet`):** Tự động điều chỉnh hệ số cửa sổ $L_i \in [0.15, 0.45]$ dựa trên độ phân tán tuyệt đối trung vị $\text{MAD}_i$ cục bộ để giữ sắc nét điểm uốn `Dual_Porosity` nhưng vẫn mượt trên vùng nhiễu mạnh.
3. **Biến đổi Chồng chập & Bảo vệ Tách pha (`scientific_extension.py`):** Hỗ trợ tỷ số thời gian Horner, thời gian tương đương Agarwal, lịch sử đa lưu lượng và nhận diện bướu tách pha Fair (1981) trong lòng giếng.
4. **Độ linh hoạt Dữ liệu Thực địa:** Hỗ trợ nạp tệp `.csv`, `.txt`, `.xlsx` với số lượng điểm đo biến thiên linh hoạt (không cố định độ dài mẫu), đa dạng ký tự phân cách và dự phòng đọc tệp Excel thuần thư viện chuẩn.

---

## 4. HỘI ĐỒNG ĐA TÁC TỬ HỌC SÂU, HỌC LIÊN TỤC & TÁC TỬ NHẬN XÉT

### 4.1. Kiến trúc 4 Mạng Thành viên & Tối ưu hóa Tốc độ
- **`SE-ResNet-1D` (`cnn1d.py`):** Trích xuất đặc trưng hình học cục bộ kết hợp tái cân bằng kênh Squeeze-and-Excitation.
- **`Transformer-1D` (`transformer.py`):** Tự chú ý toàn cục và cung cấp **Bản đồ nhiệt Chú ý (`Attention Heatmap`)** chiếu trực tiếp lên đường cong đạo hàm Bourdet trên đồ thị Log-Log.
- **`Bi-Mamba-1D` (`mamba1d.py`):** Cài đặt quét tiền tố song song Kogge-Stone (`_parallel_selective_scan`, độ sâu $O(\log_2 L)$) giúp tăng tốc đơn giếng **`16.55x`** (từ `232.18 ms` xuống `14.03 ms` trên RTX 4060).
- **`Wavelet-KAN-1D` (`wavelet_kan.py`):** Khai thác biểu diễn đa phân giải Wavelet và hàm kích hoạt học được.

### 4.2. Điều phối Đồng thuận, Hiệu chuẩn & Học Liên tục
- **`PTACoordinatorAgent` (`coordinator_agent.py`):** Thực hiện tiền xử lý hợp nhất đơn lượt (`_preprocess_single_well()`), chia sẻ tensor cho 4 mạng với `FP16 AMP` (tổng độ trễ đơn giếng `v4.0` đạt **`42.09 ms`**, tăng tốc **`5.86x`** so với `246.50 ms` của `v3.5`), nạp tham số hiệu chuẩn từ `data/v4_calibration.json` và áp dụng cổng phân giải vật lý `apply_v4_physics_regime_gate()`.
- **Học Chủ động (`Active Learning`) & Chống quên (`EWC`):** Cho phép kỹ sư ghi đè nhãn trực tiếp, lưu vết tại `data/active_learning_feedback.json` (`learning_rate = 1e-5`, `5` epochs) và chống quên thảm khốc bằng `continual_field_learning.py` (lưu lịch sử tại `data/continual_learning_history.json`).
- **Tác tử Nhận xét (`ReservoirEngineeringReviewAgent`):** Tổng hợp nhận xét kỹ thuật 5 phần chuyên sâu phục vụ trực tiếp báo cáo PDF và bảng điều khiển giao diện.

---

## 5. TRỢ LÝ KỸ SƯ DẦU KHÍ NGOẠI TUYẾN GEMMA 4 26B A4B & CÁC NÂNG CẤP TRỌNG TÂM

### 5.1. Kiến trúc Triển khai Cục bộ
- Vận hành hoàn toàn ngoại tuyến qua `GemmaServerManager` và `GemmaPTACopilot` (`src/agents/gemma_copilot_agent.py`), gọi `llm_engine/llama-server.exe` (CUDA `13.5`).
- Mô hình nền: `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (`16.222,94 MB`) kết hợp bộ chiếu thị giác `mmproj-BF16.gguf` (`1.139,48 MB`) và bộ thích nghi chuyên ngành dầu khí `gemma-4-26b-a4b-petroleum-lora.gguf` (`929,44 MB`).

### 5.2. Khắc phục Triệt để Lỗi Lặp Câu trả lời (Cập nhật `17/12/2026`)
- **Nguyên nhân:** `build_pta_system_prompt()` trước đây dán nguyên đoạn báo cáo mẫu dài tới `3.500` ký tự cùng tiêu đề `## 4. TÓM TẮT NHẬN XÉT CHUYÊN GIA`, khiến LoRA ở hệ số `scale = 1.0` kích hoạt quá mức khuôn mẫu SFT đơn lượt và lặp lại cùng một câu trả lời cho các câu hỏi khác nhau.
- **Giải pháp đã triển khai:**
  - Thiết lập `DEFAULT_LORA_SCALE = 0.38`, tự động truyền cờ `--lora-scaled <rel_path>:0.38` và `--reasoning off` khi khởi chạy `llama-server.exe` (hoặc điều chỉnh qua `POST /lora-adapters` bằng `set_lora_scale()`).
  - Tái cấu trúc `build_pta_system_prompt()`: giữ toàn bộ số liệu giếng đang phân tích, giới hạn ghi chú tham khảo tối đa `550` ký tự, bổ sung chỉ thị chống lặp văn mẫu, bám sát câu hỏi, chuẩn định dạng LaTeX và hệ công thức chuẩn đơn vị mỏ (`SPE Oilfield Units`).
  - Bổ sung các tham số phạt lặp trong `GemmaPTACopilot.stream_chat()`: `temperature = 0.35`, `top_p = 0.90`, `repeat_penalty = 1.12`, `presence_penalty = 0.25`, `frequency_penalty = 0.20`.
  - Cập nhật phân nhánh `a1` trong `scripts/build_petroleum_llm_corpus.py` thành 4 nhóm câu trả lời chuyên biệt (`q_variant = 0..3`) phục vụ các đợt fine-tune tiếp theo trên Colab.

### 5.3. Trình Dựng Công thức Toán học & Markdown Offline (Cập nhật `17/12/2026`)
- **Tạo mới `src/ui/math_markdown_renderer.py`:** Chứa `latex_to_rich_html`, `render_markdown_with_math`, `format_streaming_preview`. Tách riêng khối code và toán học trước khi xử lý Markdown để dấu `_` trong chỉ số dưới không bị biến thành chữ in nghiêng; kết xuất phương trình khối bằng `matplotlib.mathtext` độ phân giải `160 DPI` (có LRU cache và văn bản Unicode thay thế) kết hợp phông CSS `Cambria Math` cho công thức nội dòng.
- **Cập nhật `src/ui/gemma_chat_dock.py`:** Tích hợp `ChatMessageBubble` dùng `QFont("Segoe UI", 10)`, làm mới HTML theo nhịp `18` chunk khi stream và sửa `_adjust_height` / `resizeEvent` (`doc.setTextWidth(...)`) để công thức nhiều dòng không bị cắt cụt chiều cao.
- **Kiểm chứng thực tế trên GPU RTX 4060 (`3` lượt hỏi khác nhau liên tiếp):**
  - Lượt 1 (Diễn biến đạo hàm Bourdet): phân tích đúng `WBS` và `IARF`.
  - Lượt 2 (Đánh giá Skin & trữ giếng): đi thẳng vào nhiễm bẩn vùng cận giếng `Skin S = 4.85 (95% CI: [4.1, 5.6])` và `WBS (91.0%)`, không lặp văn mẫu.
  - Lượt 3 (Công thức $r_{\text{inv}}$ và $L_f$): xuất chính xác hai phương trình đơn vị mỏ (`845.2 ft` và `185.0 ft`) với **0 lỗi rò rỉ** mã thô (`\frac`, `\text{`, `\cdot`, `$$`) qua `render_markdown_with_math()`.

---

## 6. HỆ SINH THÁI MÔ PHỎNG VỈA & KHAI THÁC CHUẨN CÔNG NGHIỆP

Thư mục `src/production/` cung cấp đầy đủ các mô-đun kỹ thuật mỏ chuyên sâu:
- **`kappa_saphir.py` & `kappa_topaze.py`:** Phân tích đường cong thử vỉa và cân bằng vật chất động (`FMB` / `RTA`).
- **`nodal_analysis.py`, `petex_prosper.py`, `gas_lift.py`, `surface_facility.py`:** Phân tích điểm nút `IPR/VLP`, thiết kế Gas Lift và mô phỏng hệ thống công nghệ bề mặt.
- **`cmg_petrel_prosper_advanced.py`:** Hỗ trợ mô hình hóa vỉa nứt nẻ hai độ thấm và liên kết mô phỏng mỏ.
- **`v4_ultra_extensions.py`:**
  1. `VonSchroeterDeconvolutionEngine`: Giải chập đa lưu lượng biến thiên liên tục với điều chuẩn Tikhonov.
  2. `PengRobinsonCompositionalEngine`: Cân bằng pha nhiệt động EoS đa cấu tử (`flash_pt`).
  3. `MultiWellNetworkOptimizer`: Tối ưu mạng lưới khai thác đa giếng về bình tách bằng `brentq`.
  4. `SimulationDeckExporter`: Xuất tự động tệp lưới mô phỏng 3D `.DATA` (ECLIPSE) và `.DAT` (CMG IMEX).

---

## 7. KHO DỮ LIỆU 10.000 GIẾNG & BỘ HUẤN LUYỆN SFT 16.000 HỘI THOẠI

### 7.1. Kho Dữ liệu 10.000 Bộ Thử vỉa Sạch (`Zero-Leakage`)
- `data/raw/`: Bảo toàn nguyên vẹn `1.000` giếng chuẩn đối chuẩn ban đầu (`1.005` tệp cả metadata).
- `data/raw_expanded/`: Mở rộng thêm `9.000` giếng sạch qua `scripts/harvest_9000_clean_pta.py` (tổng `9.002` tệp gồm `manifest_10000.json` và `dataset_catalog_10000.csv`).
- **Phân bố theo loại thử vỉa (`dataset_catalog_10000.csv`, tổng `10.000` dòng):**
  - `PBU`: `7.982` giếng
  - `Falloff`: `1.866` giếng
  - `DD` (Drawdown): `152` giếng
- **Cơ cấu nguồn dữ liệu chính:**
  - `1.000` giếng nền gốc (`Petrobras CENPES Official`: `825`, `Equinor Volve Offshore`: `60`, `Petrobras Benchmark`: `31`, `Electronic Gauge`: `22`, `Gringarten Type Curve`: `20`, `SPE Synthetic Benchmark`: `20`, `SPE Towler Vol. 8`: `12`, `Extracted Real Field`: `4`, `DST Cycle Benchmark`: `3`, `SPE Classic Benchmark`: `3`).
  - `41` cửa sổ `Equinor_Volve_Open_*` từ dữ liệu mở thực địa (`NO 15/9-F-14 H`, `F-15 D`, `F-11 H`, `F-1 C`, `F-12 H`).
  - `3.199` giếng `Petrobras_CENPES_*` theo 7 dạng biên hình học (`infinite`, `1_barrier`, `corner`, `channel`, `u_shaped`, `closed`, `radial_storage` — mỗi dạng `457` giếng).
  - `5.760` giếng `Physics_Calibrated_*` sinh hiệu chuẩn từ phân bố thực địa, bao phủ cả các tổ hợp đa chế độ hiếm (`dual_porosity`, `constant_pressure`, `sealing_fault`, `vertical_fracture_linear`, `rare_dual_por_pss`, `rare_dual_por_const_p`, `rare_dual_por_fault`, `rare_bilinear_fault`, `homogeneous`, `closed_boundary`, `vertical_fracture_bilinear`).

### 7.2. Kho Dữ liệu Huấn luyện SFT cho Gemma 4 (`data/llm_finetune/corpus_summary.json`)
- **Tệp kết xuất:** `data/llm_finetune/gemma4_petroleum_sft.jsonl` (`102.34 MB`, sinh ngày `12/12/2026`).
- **Tổng số mẫu hội thoại:** **`16.000` mẫu** (`4.000` đa lượt, `12.000` đơn lượt).
- **Cơ cấu chuyên môn:**
  - `PTA_Diagnostics`: `10.000` mẫu
  - `Nodal_Analysis`: `1.000` mẫu
  - `Gas_Lift`: `1.000` mẫu
  - `Von_Schroeter_Deconvolution`: `1.000` mẫu
  - `RTA_FMB`: `1.000` mẫu
  - `EoS_GAP_Facility`: `1.000` mẫu
  - `CMG_Petrel`: `1.000` mẫu

---

## 8. QUY TRÌNH HUẤN LUYỆN GOOGLE COLAB & KẾT QUẢ ĐỐI CHUẨN MÙ

### 8.1. Bộ 2 Notebook Google Colab (`notebooks/`)
1. **`Colab_01_PTA_MultiAgent_Continual_Training.ipynb`:** Huấn luyện liên tục chống quên `EWC` cho cả 4 mạng (`SE-ResNet-1D`, `Transformer-1D`, `Bi-Mamba-1D`, `Wavelet-KAN-1D`) trên phân chia chống rò rỉ `7.000 Train / 1.500 Val / 1.500 Blind Test` (giữ nguyên `150` giếng mù gốc), hiệu chuẩn nhiệt độ `v4_calibration.json` và đóng gói kết quả `pta_v4_continual_weights_release.zip` (`33.21 MB`).
2. **`Colab_02_Finetune_Gemma4_26B_A4B_Q4K_XL_Petroleum.ipynb`:** Chuyên biệt hóa **Gemma 4 26B A4B (`UD-Q4_K_XL`)** bằng QLoRA cho kiến trúc Mixture-of-Experts (bảo toàn lớp thị giác `finetune_vision_layers=False`), xuất bộ thích nghi LoRA GGUF đưa vào `llm_engine/`.

### 8.2. Kết quả Đối chuẩn `v4.0` (1.000 giếng) và `v4.1_Continual_10000_SOTA` (1.500 giếng mù)

| Chỉ số kiểm định | `v4.0` (`150` giếng mù gốc) | `v4.1` (`150` giếng mù gốc) | `v4.1` (`1.500` giếng mù mở rộng) |
| :--- | :---: | :---: | :---: |
| **Jaccard** | `98.29%` | `83.50%` | `84.57%` |
| **F1-Score** | `98.94%` | `91.18%` | `90.35%` |
| **Precision** | `99.39%` | `88.31%` | `87.55%` |
| **Recall** | `98.72%` | `94.24%` | `93.34%` |
| **Full Match** | `95.33%` | `61.07%` | `55.70%` |
| **Brier Score** | `0.00772` | `0.06631` | `0.06441` |
| **ECE** | `0.00547` | `0.07282` | `0.05455` |
| **Sai số tương đối $k \cdot h$** | `0.478%` | — | `66.321%` |

*Nguồn số liệu:* `BAO_CAO_DANH_GIA_THU_NGHIEM_VA_NANG_CAP_V4_0.md` (mục `4.4`) và `blind_benchmark_1500_v4_1.json` (bảng hiệu chuẩn `data/v4_calibration.json`: nhiệt độ `resnet: 1.3`, `transformer: 1.3`, `mamba: 0.92`, `kan: 1.3`; ngưỡng lớp từ `0.42` cho `WBS`/`Fracture_Linear`/`IARF` đến `0.58` cho `PSS`).  
*Nhận xét kỹ thuật:* Phiên bản `v4.1_Continual_10000_SOTA` được mở rộng lên `10.000` giếng đa dạng với nhiều tổ hợp biên hiếm và nhiễu thực địa phức tạp; chỉ số `blind_benchmark_1500_v4_1.json` cho thấy độ nhạy (`Recall` `93.34%`–`94.24%`) duy trì cao nhưng `Full Match` (`55.70%`–`61.07%`), độ hiệu chuẩn (`Brier`/`ECE`) và sai số $k \cdot h$ (`66.321%` trên `1.500` giếng mù đa nguồn) cần tiếp tục được tinh chỉnh chặt hơn về ngưỡng phân lớp và bộ giải ước lượng $k \cdot h$ trong vòng huấn luyện kế tiếp.

---

## 9. ỨNG DỤNG DESKTOP PYQT6, XUẤT BÁO CÁO & BỘ CÀI ĐẶT NGOẠI TUYẾN

- **Giao diện chính (`src/ui/desktop_app.py`):** Tích hợp đồ thị Log-Log tương tác, trực quan hóa `Attention Heatmap`, ghi đè nhãn `Manual Label Override`, bảng điều khiển `ProductionStudioDialog` (`src/ui/production_studio.py`), và ngăn hội thoại chuyên gia `GemmaChatDock` (`src/ui/gemma_chat_dock.py`) có hiển thị công thức toán học chuẩn.
- **Xuất báo cáo kỹ thuật:**
  - `src/utils/excel_exporter.py`: Xuất `.xlsx` kiểm thử kỹ sư với công thức tính toán Excel gốc (OpenPyXL) và biểu đồ `ScatterChart` trực tiếp.
  - `src/utils/pdf_exporter.py`: Xuất báo cáo PDF phân tích chuyên sâu tích hợp nhận xét 5 phần của `ReservoirEngineeringReviewAgent`.
- **Bộ cài đặt và đóng gói ngoại tuyến (`src/installer/`, `scripts/build_offline_zip.py`):**
  - `PTA_FlowRegime_Studio.exe` (`34.1 MB`, cập nhật `17/12/2026 22:13:33`).
  - `Setup.exe` (`159.54 MB`, cập nhật `17/12/2026 22:14:02`).
  - `PTA_FlowRegime_Studio_Offline_Installer.zip` (`19,210.4 MB` / `18.76 GB`, `1.344` tệp, cập nhật `17/12/2026 22:18:50` ở cả thư mục gốc và `reports/`) — đóng gói trọn bộ ứng dụng, `4` trọng số `.pth`, `v4_calibration.json`, `data/onnx/`, `data/raw/` và toàn bộ `llm_engine/`.

---

## 10. DANH MỤC KIỂM THỬ & TỆP SẢN PHẨM BÀN GIAO HIỆN TẠI

### 10.1. Kết quả Kiểm thử Tự động Gần nhất
- Tổng số mô-đun kiểm thử hiện có: **`26` tệp `tests/test_*.py`**.
- Lượt kiểm thử hồi quy trọng tâm gần nhất (`17/12/2026`):  
  `python -m pytest tests/test_gemma_copilot.py tests/test_desktop_app_logic.py tests/test_data_harvest_and_notebooks.py -v`  
  -> **`24 passed in 34.29s`** (`0 failed`, `0 skipped`).
- Kiểm tra toàn vẹn gói cài `PTA_FlowRegime_Studio_Offline_Installer.zip` (`17/12/2026`): xác nhận **`1.344` tệp**, **`MISSING: []`** (đủ `Setup.exe`, `PTA_FlowRegime_Studio.exe`, `math_markdown_renderer.py`, `gemma_chat_dock.py`, `gemma_copilot_agent.py`, `4` tệp `.pth`, `v4_calibration.json` và trọn bộ `llm_engine/`).
- Kiểm tra tiến trình hệ thống: không còn tiến trình `llama-server.exe` chạy ngầm sau kiểm thử.

### 10.2. Danh mục Tệp Sản phẩm & Tài liệu Chính
- **Báo cáo & tài liệu:** `PTAv4review.md`, `PTAv4.md`, `BAO_CAO_DANH_GIA_THU_NGHIEM_VA_NANG_CAP_V4_0.md` & `.pdf`, `De_Cuong_Nghien_Cuu_De_Tai_VSP_Volve.md` & `.pdf`, `sosanh.md`.
- **Trọng số & hiệu chuẩn:** `data/best_resnet1d.pth`, `data/best_transformer.pth`, `data/best_mamba1d.pth`, `data/best_wavelet_kan1d.pth`, `data/v4_calibration.json`, `data/onnx/*.onnx`, `blind_benchmark_1500_v4_1.json`.
- **LLM ngoại tuyến:** `llm_engine/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`, `llm_engine/mmproj-BF16.gguf`, `llm_engine/gemma-4-26b-a4b-petroleum-lora.gguf`, `llm_engine/llama-server.exe` (bản gốc adapter lưu tại `llm_engine-trained/`).
- **Kho dữ liệu & SFT:** `data/raw/`, `data/raw_expanded/dataset_catalog_10000.csv`, `data/raw_expanded/manifest_10000.json`, `data/llm_finetune/gemma4_petroleum_sft.jsonl`.
- **Notebook Colab:** `notebooks/Colab_01_PTA_MultiAgent_Continual_Training.ipynb`, `notebooks/Colab_02_Finetune_Gemma4_26B_A4B_Q4K_XL_Petroleum.ipynb`.
- **Bộ phát hành:** `PTA_FlowRegime_Studio.exe`, `Setup.exe`, `PTA_FlowRegime_Studio_Offline_Installer.zip`, `reports/PTA_FlowRegime_Studio_Offline_Installer.zip`, `pta_v4_continual_weights_release.zip`, `colab_code_only.zip`.
