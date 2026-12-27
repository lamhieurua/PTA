# TÀI LIỆU PHÂN LUỒNG KIẾN TRÚC & QUY CHUẨN THIẾT KẾ GIAO DIỆN ĐỒ HỌA (UI/UX)

**Ứng dụng:** `PTA FlowRegime Studio` (PyQt6 Desktop Application — Phiên bản hiện hành `v4.2`)  
**Mục đích:** Tách biệt rạch ròi giữa **lõi thuật toán AI/Vật lý dầu khí**, **tầng cầu nối dữ liệu**, **hệ thống chủ đề (Design System)** và **giao diện hiển thị (Views)**. Nhờ đó:
1. Người thiết kế giao diện (UI/UX Designer / Frontend PyQt6) có thể thiết kế lại toàn bộ màu sắc, bố cục, thẻ, biểu tượng, kiểu chữ và trải nghiệm người dùng mà **không làm hỏng logic tính toán AI/vật lý hay bộ kiểm thử tự động**.
2. Ở mọi đợt nâng cấp sau (thêm mô hình AI mới, thêm thông số vỉa, thêm mô-đun mô phỏng khai thác hoặc trợ lý LLM), nhóm chỉ cần cắm thêm dữ liệu đúng theo **Hợp đồng Dữ liệu** và **Thành phần hiển thị**, **không bao giờ phải vẽ lại hay làm lại giao diện từ đầu**.

---

## 1. Sơ đồ Phân luồng 4 Tầng (Nguyên tắc Phụ thuộc Một Chiều)

Mọi thay đổi trong dự án **bắt buộc** tuân theo kiến trúc 4 luồng tách biệt theo nguyên tắc phụ thuộc một chiều từ ngoài vào trong (`Luồng 4 → Luồng 3 & Luồng 2 → Luồng 1`):

```mermaid
flowchart TD
    L4["Luồng 4: Tầng Giao Diện & Màn Hình (Views / Dialogs / Docks)<br/>src/ui/desktop_app.py, production_studio.py, gemma_chat_dock.py, export_dialog.py, ..."]
    L3["Luồng 3: Tầng Hệ Thống Thiết Kế & Tài Nguyên (Design Tokens / QSS / Assets)<br/>src/ui/theme.py, src/ui/assets/, src/ui/math_markdown_renderer.py"]
    L2["Luồng 2: Tầng Cầu Nối, Luồng Nền & Hợp Đồng Dữ Liệu (Workers / Signals / Contracts)<br/>AnalysisWorker, GemmaStreamWorker, DiagnosticResultBundle, config.json"]
    L1["Luồng 1: Tầng Lõi Nghiệp Vụ (AI / Vật Lý PTA / Khai Thác / Xuất Tệp / LLM)<br/>src/agents/, src/data/, src/models/, src/production/, src/utils/"]

    L4 -->|"Đọc màu, font, QSS, icon"| L3
    L4 -->|"Gửi yêu cầu & nhận Signal"| L2
    L2 -->|"Gọi hàm thuần Python/PyTorch"| L1
```

### Quy tắc ranh giới cứng giữa 4 luồng

| Luồng | Thư mục / Tệp đại diện | Ai phụ trách | Quy tắc bất biến (Cấm vi phạm) |
|---|---|---|---|
| **Luồng 1 — Lõi Nghiệp vụ (Core Engine)** | `src/agents/`, `src/data/`, `src/models/`, `src/production/`, `src/utils/` | Kỹ sư AI & Kỹ thuật Dầu khí | **TUYỆT ĐỐI KHÔNG** `import PyQt6` hoặc trả về widget Qt. Chỉ nhận/trả dữ liệu chuẩn (`dict`, `numpy.ndarray`, `dataclass`, chuỗi, đường dẫn tệp). |
| **Luồng 2 — Cầu nối & Hợp đồng Dữ liệu (Contract / Worker)** | `AnalysisWorker`, `GemmaStreamWorker`, `load_config()` / `save_config()`, từ điển kết quả `res` | Phối hợp Backend + Frontend | **Chỉ mở rộng thêm khóa mới (Additive Only)**, không xóa hay đổi tên các khóa đang dùng. Mọi xử lý nặng chạy trên `QThread`, giao tiếp lên UI duy nhất qua `pyqtSignal`. |
| **Luồng 3 — Hệ thống Thiết kế (Design System & Theme)** | `src/ui/theme.py`, `src/ui/assets/`, `src/ui/math_markdown_renderer.py` | Người thiết kế UI/UX | Tập trung 100% bảng màu Dark/Light, kích thước chữ, bo góc, khoảng cách, QSS và bảng màu đồ thị Matplotlib tại đây. **Cấm viết cứng mã màu hex (`#0f172a`, `#38bdf8`...) rải rác trong `setStyleSheet()` của từng widget.** |
| **Luồng 4 — Giao diện & Thành phần (Views / Components)** | `src/ui/desktop_app.py`, `interactive_plot.py`, `gemma_chat_dock.py`, `production_studio.py`, `export_dialog.py`, `universal_viewer.py`, `preferences_dialog.py`, `about_dialog.py` | Người thiết kế UI/UX | Tự do thay đổi bố cục, thẻ, icon, hiệu ứng, kích thước, cách nhóm thông tin; **bắt buộc giữ nguyên tên lớp, tên thuộc tính widget công khai, `objectName` chuẩn và các Signal/Slot trong Mục 4 & Mục 5**. |

---

## 2. Bản đồ Toàn bộ Màn hình & Tệp Giao diện Hiện có (`src/ui/`)

Người thiết kế giao diện chỉ cần làm việc trong phạm vi các tệp sau (cộng thêm giao diện cài đặt nếu muốn đồng bộ nhận diện):

| Tệp mã nguồn | Lớp chính | Vai trò hiển thị trên ứng dụng | Mức độ ưu tiên thiết kế lại |
|---|---|---|---|
| `src/ui/theme.py` | `DARK_THEME`, `LIGHT_THEME`, `apply_theme()` | Toàn bộ Qt Style Sheet (QSS) cho chế độ Tối (Dark Petroleum Slate) và Sáng (Light Academic). | **Ưu tiên 1 (Làm đầu tiên)** |
| `src/ui/assets/` | `icon.ico`, `icon.png` | Biểu tượng ứng dụng, cửa sổ và bộ cài đặt. Có thể bổ sung thư mục `icons/` chứa SVG/PNG cho toolbar & tab. | **Ưu tiên 1** |
| `src/ui/desktop_app.py` | `PTAFlowRegimeStudio` (Main Window) + 3 hộp thoại phụ (`ReservoirInputDialog`, `BatchSummaryDialog`, `ManualOverrideDialog`) | Cửa sổ làm việc chính: Menu Bar, Tool Bar, Bố cục 3 cột (`QSplitter`: Cột trái duyệt tệp & tham số Bourdet, Cột giữa đồ thị Log-Log + thanh cảnh báo, Cột phải 3 tab Chẩn đoán / Đặc trưng vỉa / Xuất báo cáo), Status Bar. | **Ưu tiên 1** |
| `src/ui/interactive_plot.py` | `InteractivePTACanvas` | Canvas đồ thị Matplotlib nhúng Qt: biểu đồ Log-Log Bourdet (`Raw` vs `Processed`, marker `Δp' ≤ 0`, Attention Heatmap), thước đo độ dốc ảo khi kéo chuột, biểu đồ cột xác suất 4 mạng. | **Ưu tiên 2** |
| `src/ui/gemma_chat_dock.py` | `GemmaChatDock`, `ChatMessageBubble`, `ChatInputTextEdit` | Khung Dock bên phải cho Trợ lý Hội thoại Offline Gemma 4 26B A4B (có thẻ Fallback gọn khi chưa cài gói `llm_engine/` ~18 GB, bong bóng tin nhắn, 4 chip câu hỏi nhanh, nút đính kèm ảnh đồ thị). | **Ưu tiên 2** |
| `src/ui/math_markdown_renderer.py` | `render_markdown_with_math()`, `format_streaming_preview()` | Bộ chuyển Markdown + công thức toán LaTeX sang HTML/ảnh cho `ChatMessageBubble` (hỗ trợ cả theme `dark` và `light`). | Giữ nguyên logic, chỉ chỉnh màu CSS theo `theme` |
| `src/ui/production_studio.py` | `ProductionStudioDialog` | Cửa sổ Kỹ thuật Khai thác & Mô phỏng Vỉa gồm **8 tab**: (1) Điểm nút Nodal IPR/VLP, (2) Gas Lift & GLPC, (3) Bề mặt & Bình tách API 12J, (4) KAPPA Saphir Type-Curve, (5) Petex PROSPER PVT & Nhạy đa biến, (6) KAPPA Topaze RTA/FMB, (7) CMG & Petrel & PROSPER, (8) Deconvolution, EoS & Deck 3D. | **Ưu tiên 3** |
| `src/ui/export_dialog.py` | `UniversalExportDialog` | Hộp thoại xuất 12 định dạng tệp (`.xlsx`, `.pdf`, `.html`, `.md`, `.DATA`, `.DAT`, `.csv`, `.tsv`, `.json`, `.svg`, `.png`, `.jpg`) kèm 4 chế độ chi tiết (`auto`, `full`, `compact`, `custom`). | **Ưu tiên 3** |
| `src/ui/universal_viewer.py` | `UniversalFileViewerWidget` | Trình xem tệp phổ quát (4 tab: Bảng dữ liệu, Văn bản/Code, Hình ảnh, Soi Hex nhị phân) nằm ở Tab 2 cột trái. | **Ưu tiên 3** |
| `src/ui/preferences_dialog.py` | `PreferencesDialog` | Hộp thoại cài đặt thiết bị phần cứng, hệ số `L`, DPI, thư mục báo cáo và tham số Gemma 4 (`config.json`). | **Ưu tiên 3** |
| `src/ui/about_dialog.py` | `AboutDialog` | Cửa sổ Giới thiệu phần mềm & Bảng tra cứu 14 phím tắt. | **Ưu tiên 4** |
| `src/installer/setup_wizard.py` & `app_launcher.py` *(tham khảo)* | `SetupWizard`, Launcher | Giao diện cài đặt 5 bước & bộ nạp khởi chạy `.exe` (dùng chung `apply_theme` từ `src/ui/theme.py`). | Đồng bộ tự động qua `theme.py` |

> **Ghi chú về giao diện Web (`app/app.py`):** Dự án có thêm bản web Flask tối giản tại `app/app.py` dùng để thử nghiệm nhanh qua trình duyệt; giao diện chính thức của sản phẩm bàn giao là ứng dụng Desktop PyQt6 tại `src/ui/`.

---

## 3. Quy chuẩn Hệ thống Thiết kế (Design System & QSS Tokens)

### 3.1. Điểm yếu hiện tại cần khắc phục khi thiết kế lại
1. Nhiều nhãn và nút trong `desktop_app.py`, `universal_viewer.py`, `about_dialog.py`, `gemma_chat_dock.py` đang gọi `setStyleSheet("color: #38bdf8; ...")` trực tiếp theo màu nền tối, gây lệch thẩm mỹ khi chuyển sang **Light Theme** và khiến việc đổi bảng màu rất vất vả.
2. `LIGHT_THEME` trong `src/ui/theme.py` hiện thiếu luật QSS cho các nút biến thể (`#btn_secondary`, `#btn_success`, `#btn_warning`), `QTabWidget`, `QTabBar`, `QListWidget`, `QProgressBar`, `QSlider`, `QScrollBar`.

### 3.2. Quy tắc chuẩn hóa cho bạn thiết kế UI
- **Tất cả màu sắc đi qua `src/ui/theme.py`:** Định nghĩa bộ từ điển token `DARK_TOKENS` và `LIGHT_TOKENS` (ví dụ: `bg_canvas`, `bg_surface`, `bg_elevated`, `border_subtle`, `text_primary`, `text_muted`, `accent_primary`, `status_success`, `status_warning`, `status_danger`, `plot_bg`, `plot_grid`, `plot_dp`, `plot_derv_proc`, `plot_derv_raw`, `plot_neg_marker`) rồi sinh chuỗi `DARK_THEME` / `LIGHT_THEME` từ chính các token này.
- **Dùng `objectName` hoặc Qt Dynamic Property thay vì inline CSS:**
  - Các `objectName` đang dùng chung toàn app (bắt buộc giữ đủ trong cả Dark & Light QSS):
    - Nút bấm: `btn_secondary`, `btn_success`, `btn_warning` (có thể bổ sung thêm `btn_danger`, `btn_ghost`, `btn_primary`).
    - Khung Gemma Dock: `GemmaChatDock`, `gemmaStatusBar`, `gemmaFallbackCard`.
  - Đối với thẻ thông số, nhãn tiêu đề, nhãn phụ, banner cảnh báo: nên đặt property chuẩn (ví dụ `widget.setProperty("variant", "card_title")` hoặc `setObjectName("assumptionBanner")`) và viết luật trong `src/ui/theme.py` thay vì viết cứng màu hex trong code Python.
- **Đồng bộ bảng màu đồ thị Matplotlib:** Tạo hàm `get_plot_palette(theme_name: str) -> dict` trong `src/ui/theme.py` để cả `InteractivePTACanvas`, `PTAFlowRegimeStudio.plot_diagnostic_figure()` và `ProductionStudioDialog` cùng lấy màu nền/lưới/đường cong từ một nguồn duy nhất mỗi khi người dùng bấm `toggle_theme()`.
- **Hỗ trợ đa độ phân giải & HiDPI:** Không dùng `setFixedSize()` quá chặt cho cửa sổ chính; giữ `setMinimumSize()` hợp lý (tối thiểu `1100x700` cho cửa sổ chính) để hiển thị tốt trên cả laptop `1366x768`, `1920x1080` (scale 125%–150%) và màn hình 2K/4K.

---

## 4. Hợp đồng Dữ liệu & Tín hiệu Bất biến (Luồng 2 — KHÔNG ĐƯỢC PHÁ VỠ)

Khi thiết kế lại giao diện, người thiết kế được **tự do hoàn toàn về hình thức hiển thị**, nhưng phải đọc/ghi đúng cấu trúc hợp đồng dưới đây để Backend không bao giờ phải sửa theo UI và ngược lại.

### 4.1. Hợp đồng Kết quả Chẩn đoán (`AnalysisWorker.finished_signal(dict)`)
Mỗi lần phân tích xong 1 giếng, `AnalysisWorker` phát ra một từ điển `data` (`current_diagnostic_data`) có các trường chuẩn sau:

```python
{
    "request_id": int,                  # Mã thứ tự chống chồng luồng khi kéo slider L liên tục
    "file_name": str,                   # Tên tệp đang phân tích
    "file_path": str,                   # Đường dẫn tuyệt đối của tệp
    "test_type": str,                   # "PBU" | "DD" | "Falloff"
    "unit_system": str,                 # "Field" | "SI" | "Petrobras_Metric"
    "rate_history_provided": bool,      # False -> UI phải hiển thị banner cảnh báo giả định
    "phase_redistribution_detected": bool,
    "warnings": list[str],              # Danh sách cảnh báo kỹ thuật hiển thị trên lbl_assumption_banner
    "curve_info": {
        "dt_clean": np.ndarray,         # Thời gian sạch (hr)
        "dp_clean": np.ndarray,         # Chênh áp sạch (psi hoặc đơn vị gốc)
        "t_grid": np.ndarray,           # Lưới log 128 điểm
        "dp_res": np.ndarray,           # Chênh áp nội suy 128 điểm
        "derv_res": np.ndarray,         # Đạo hàm Bourdet processed 128 điểm (> 0)
        "t_raw": np.ndarray,            # Thời gian gốc trước sửa đạo hàm
        "dp_raw": np.ndarray,           # Chênh áp gốc
        "bourdet_raw": np.ndarray,      # Đạo hàm Bourdet gốc (GIỮ NGUYÊN điểm <= 0)
        "bourdet_raw_res": np.ndarray,  # Đạo hàm gốc trên lưới 128 điểm
        "is_nonpositive_deriv": np.ndarray,  # Mask boolean vị trí Δp' <= 0
        "nonpositive_count": int,       # Số điểm Δp' <= 0 để vẽ marker cảnh báo
    },
    "dominant_regime": str,             # 1 trong 8 chế độ dòng chảy
    "detected_regimes": list[str],      # Danh sách chế độ vượt ngưỡng hiệu chuẩn
    "consensus_probs": dict[str, float],# Xác suất đồng thuận cuối cùng cho 8 chế độ
    "pre_gate_consensus_predictions": dict[str, float],
    "gate_adjustments": dict[str, float],
    "temperatures_used": dict[str, float],
    "class_thresholds_used": dict[str, float],
    "resnet_probs": dict[str, float],   # Xác suất đã hiệu chuẩn nhiệt độ của SE-ResNet-1D
    "trans_probs": dict[str, float],    # Xác suất đã hiệu chuẩn nhiệt độ của Transformer-1D
    "mamba_probs": dict[str, float],    # Xác suất đã hiệu chuẩn nhiệt độ của Bi-Mamba-1D
    "kan_probs": dict[str, float],      # Xác suất đã hiệu chuẩn nhiệt độ của Wavelet-KAN-1D
    "weight_info": {                    # Trọng số động Shannon Entropy + giá trị H_k từng mạng
        "resnet": float, "transformer": float, "mamba": float, "kan": float,
        "entropy_resnet": float, "entropy_transformer": float,
        "entropy_mamba": float, "entropy_kan": float,
    },
    "agreement_score": float,           # 0.0 -> 100.0 (%)
    "conf_level": str,                  # "HIGH CONFIDENCE" | "MODERATE CONFIDENCE" | "LOW CONFIDENCE ..."
    "ood_warning": bool,                # True -> làm nổi bật cảnh báo OOD / bất định cao
    "ood_flag_label": str,              # "LOW_CONFIDENCE / POSSIBLE_OOD" | "IN_DISTRIBUTION_CONFIDENT"
    "attention_weights": list[float] | None, # Vector 128 điểm từ Transformer-1D (kèm chú thích trung thực)
    "eng_regimes": list[str],           # Nhãn tham chiếu (từ manifest hoặc độ dốc giải tích, KHÔNG parse tên file)
    "eng_model": str,
    "eng_notes": str,
    "comp_info": dict,                  # {"jaccard_similarity_pct": float, "status_code": str, ...}
    "physics_parameters": dict,         # kh, k, skin, C, C_D, r_inv, kh_ci95/k_ci95/skin_ci95/cd_ci95/r_inv_ci95 (có thể None!)
    "continual_learning_info": dict,    # physics_score, routing_branch, regime_physics_scores
    "timeline": dict,                   # Phân đoạn Early / Middle / Late theo giờ
    "executive_summary": str,
    "review_commentary": dict,          # full_commentary_text (nhận xét chuyên gia 5 phần)
    "latency_ms": float,
    "device_used": str,                 # "cuda:0" | "cpu"
}
```

> **Lưu ý an toàn hiển thị (`None`-Safe Rendering):** Các trường khoảng tin cậy (`kh_ci95`, `k_ci95`, `skin_ci95`, `cd_ci95`, `r_inv_ci95`) có thể mang giá trị `None` khi vùng bình nguyên IARF không đủ điểm tính Student-t; giao diện **bắt buộc** kiểm tra `isinstance(ci, (list, tuple))` trước khi đánh chỉ số `[0]`, `[1]`.

### 4.2. Hợp đồng Signal & Slot giữa các Thành phần UI

| Thành phần phát (Sender) | Tín hiệu (`pyqtSignal`) | Thành phần nhận (Receiver) | Mục đích |
|---|---|---|---|
| `AnalysisWorker` | `finished_signal(dict)` | `PTAFlowRegimeStudio.on_analysis_finished` | Cập nhật toàn bộ bảng, thẻ, đồ thị và đồng bộ ngữ cảnh sang Gemma Dock |
| `AnalysisWorker` | `error_signal(str)` | `PTAFlowRegimeStudio.on_analysis_error` | Thông báo lỗi phân tích tệp an toàn |
| `InteractivePTACanvas` | `cursor_position_signal(float, float)` | `PTAFlowRegimeStudio.on_cursor_position` | Cập nhật tọa độ `(t, Δp)` thời gian thực trên Status Bar |
| `InteractivePTACanvas` | `slope_measured_signal(float, str)` | `PTAFlowRegimeStudio.on_slope_measured` | Hiển thị độ dốc `m` & tên chế độ tương ứng khi kéo chuột đo độ dốc |
| `UniversalFileViewerWidget` | `data_ready_for_analysis(str, object)` | `PTAFlowRegimeStudio.on_universal_viewer_analysis_requested` | Chuyển tệp đang xem sang phân tích thử vỉa ngay |
| `BatchSummaryDialog` | `well_selected_signal(str)` | `PTAFlowRegimeStudio.load_and_analyze_file` | Nháy đúp 1 giếng trong kết quả hàng loạt để mở chi tiết |
| `GemmaChatDock` | `visibilityChanged(bool)` | `PTAFlowRegimeStudio._sync_gemma_button_state` | Đồng bộ trạng thái bật/tắt nút Gemma trên Toolbar |
| `GemmaStreamWorker` | `token_received(str)`, `finished_reply(str)`, `error_occurred(str)` | `GemmaChatDock` | Hiển thị phản hồi streaming từng token không làm đơ UI |

---

## 5. Ràng buộc Kiểm thử Tự động (UI Contract được `pytest` & Smoke Test kiểm tra)

Để giữ **151/151 bài kiểm thử** và **Clean-Room Smoke Test** luôn đạt 100% sau khi thiết kế lại giao diện, người thiết kế **bắt buộc giữ nguyên tên các lớp, thuộc tính và hành vi sau**:

1. **`PTAFlowRegimeStudio` (`src/ui/desktop_app.py`):**
   - `windowTitle()` có chứa chuỗi `"PTA FlowRegime Studio"`.
   - Thuộc tính bắt buộc: `canvas`, `file_list_widget`, `prob_bars` (dict đủ 8 khóa trong `FLOW_REGIMES`), `recent_files`, `current_theme`, `show_attention_heatmap`, `chk_attention`, `chk_show_raw_neg`, `slider_L`, `lbl_L_val`, `lbl_assumption_banner`, `table_physics`, `table_timeline`, `txt_ai_summary`, `gemma_chat_dock`, `gemma_server_manager`, `btn_tb_gemma`.
   - Phương thức bắt buộc: `toggle_theme()`, `add_recent_file(fpath)`, `on_analysis_finished(data)`, `capture_current_plot_base64()`, `toggle_gemma_dock()`, `closeEvent(event)` (bắt buộc gọi `gemma_server_manager.stop()` khi đóng ứng dụng).
2. **`GemmaChatDock` (`src/ui/gemma_chat_dock.py`):**
   - Khi thư mục `llm_engine/` không tồn tại (bản `Core Portable`), ứng dụng **không được crash**; `fallback_card` phải hiển thị và `lbl_status.text()` phải chính xác là:  
     `"Trợ lý Gemma 4 (Gói mở rộng tùy chọn ~18 GB) chưa được cài đặt"`.
   - Thuộc tính/phương thức bắt buộc: `quick_prompt_buttons` (văn bản khớp `QUICK_PROMPTS`), `current_system_prompt`, `sync_well_context(bundle)`, `shutdown()`.
3. **`PreferencesDialog` (`src/ui/preferences_dialog.py`):**
   - `windowTitle() == "Cài Đặt Ứng Dụng (Preferences)"`.
   - Thuộc tính bắt buộc: `spin_L`, `spin_dpi`, `txt_dir`, `combo_device`, `spin_gemma_port`, `spin_gemma_moe`, `spin_gemma_ctx`, `chk_gemma_autostart`.
4. **`ProductionStudioDialog` (`src/ui/production_studio.py`):**
   - `windowTitle()` chứa `"Studio"`.
   - Thuộc tính bắt buộc: `tab_widget` (8 tab), `tbl_nodal_kpi`, `tbl_valves`, `txt_res_sep`, `tbl_adv_kpi`, `tbl_v4_ultra_kpi`.
5. **Các hộp thoại phụ:**
   - `AboutDialog`: `windowTitle()` chứa `"PTA FlowRegime Studio"`.
   - `ManualOverrideDialog`: `windowTitle()` chứa `"Ghi Đè Nhãn"`, phương thức `get_selected_regimes()`.
   - `ReservoirInputDialog`: phương thức `get_inputs()` trả về đủ `q_bpd`, `B_rb_stb`, `mu_cp`, `h_ft`, `phi`, `ct_psi_inv`, `rw_ft`, `t_producing_hr`, `unit_system`, `test_type`.
   - `BatchSummaryDialog`: thuộc tính `table` (`QTableWidget`).
   - `UniversalExportDialog`: hỗ trợ xuất `.xlsx`, `.pdf`, `.csv`, `.tsv`, `.json`, `.md`, `.html`, `.DATA`, `.DAT` với `export_options`.

---

## 6. Yêu cầu Chức năng Bắt buộc Phải Hiển thị trên Giao diện Mới (Checklist Kỹ thuật PTA)

Dù thay đổi bố cục hay phong cách thẩm mỹ thế nào, màn hình chính **phải đảm bảo kỹ sư mỏ nhìn thấy và thao tác được** các mục chuyên ngành sau:

- [ ] **Nạp dữ liệu linh hoạt:** Mở tệp đơn (`.csv`, `.txt`, `.xlsx`, `.las`, `.json`...), mở thư mục, kéo-thả tệp trực tiếp vào cửa sổ, lọc tên tệp và chạy phân tích hàng loạt (Batch).
- [ ] **Thiết lập đầu vào vỉa minh bạch:** Hộp thoại chỉnh `Field` / `SI` / `Petrobras_Metric`, loại thử vỉa `PBU` / `DD` / `Falloff`, thông số `q, B, μ, h, φ, c_t, r_w, t_p` và **Banner cảnh báo** rõ ràng khi tệp đầu vào thiếu lịch sử lưu lượng.
- [ ] **Đồ thị Log-Log Bourdet đa lớp:**
  - Nút bật/tắt `Raw vs Processed & Đạo hàm âm (Δp' ≤ 0)` để soi xét điểm đạo hàm không dương (marker riêng phân biệt với `Constant_Pressure`).
  - Nút bật/tắt `Attention Heatmap` kèm chú thích trung thực (hỗ trợ soi xét vùng mô hình chú ý, không phải bằng chứng nhân quả vật lý duy nhất).
  - Thanh trượt hệ số làm mịn `L` có chống giật (debounce) và công cụ kéo chuột đo độ dốc `m` trực tiếp trên đồ thị.
- [ ] **Hiển thị đầy đủ Hội đồng 4 Tác tử:** Xác suất của cả 4 mạng (`SE-ResNet-1D`, `Transformer-1D`, `Bi-Mamba-1D`, `Wavelet-KAN-1D`), trọng số động Shannon Entropy, giá trị `H_k`, mức đồng thuận và **cờ cảnh báo `LOW_CONFIDENCE / POSSIBLE_OOD`**.
- [ ] **Thông số vật lý định lượng:** Bảng hiển thị `kh` (ghi rõ công thức `70.6` theo `ln t_e` và `162.6` theo `log10 t_e`), `k`, `S`, `C`, `C_D`, `r_inv`, `L_f`, `ω`, `λ`, khoảng tin cậy `95% CI` (xử lý gọn khi `None`) và phân đoạn thời gian Early/Middle/Late.
- [ ] **Tương tác chuyên gia & Xuất kết quả:** Nút ghi đè nhãn thủ công (Active Learning), nút mở `Production Studio (8 tab)`, nút xuất nhanh Excel 4 sheet / PDF / Universal Export, và nút bật/tắt `Gemma 4 Chat Dock` (hoạt động an toàn cả khi có hoặc không có `llm_engine/`).
- [ ] **Chuyển đổi chế độ Sáng / Tối (`Dark` / `Light`)** đồng bộ tức thì cho cả Qt Widget, đồ thị Matplotlib và bong bóng công thức toán Gemma.

---

## 7. Lộ trình Tách Mô-đun `src/ui/` (Để Nâng cấp Sau Không Bao Giờ Phải Làm Lại UI)

Hiện `src/ui/desktop_app.py` đang dài ~2.187 dòng vì gộp chung cả `QThread` worker, 3 dialog phụ, thanh công cụ, bố cục 3 cột và hàm vẽ Matplotlib. Khi bạn thiết kế triển khai giao diện mới, khuyến nghị tổ chức thư mục `src/ui/` theo cấu trúc mô-đun hóa sau (giữ nguyên import tương thích ngược tại `src/ui/desktop_app.py`):

```text
src/ui/
├── theme.py                    # [Luồng 3] DARK_TOKENS, LIGHT_TOKENS, QSS generator, get_plot_palette()
├── assets/                     # [Luồng 3] icon.ico, icon.png, icons/*.svg
├── workers/                    # [Luồng 2] Tách AnalysisWorker & BatchWorker ra khỏi desktop_app.py
│   └── analysis_worker.py      #           (re-export vào desktop_app.py để không vỡ test cũ)
├── components/                 # [Luồng 4] Thẻ tái sử dụng thuần giao diện (không gọi AI trực tiếp)
│   ├── ai_consensus_card.py    #           Thẻ 8 thanh xác suất, trọng số Entropy, badge OOD
│   ├── physics_table_card.py   #           Bảng thông số vỉa 95% CI & Timeline
│   ├── engineer_match_card.py  #           Thẻ đối chiếu nhãn tham chiếu & nút Manual Override
│   └── diagnostic_plotter.py   #           Hàm vẽ Log-Log & Bar Chart dùng get_plot_palette()
├── dialogs/                    # [Luồng 4] Các hộp thoại độc lập
│   ├── reservoir_input_dialog.py
│   ├── batch_summary_dialog.py
│   └── manual_override_dialog.py
├── desktop_app.py              # [Luồng 4] Shell lắp ghép layout, nối Signal/Slot & re-export lớp cũ
├── interactive_plot.py
├── gemma_chat_dock.py
├── math_markdown_renderer.py
├── production_studio.py
├── export_dialog.py
├── universal_viewer.py
├── preferences_dialog.py
└── about_dialog.py
```

---

## 8. Quy trình Phối hợp & Nâng cấp (Upgrade Playbook)

Mỗi lần nâng cấp dự án về sau, thực hiện đúng phân luồng tương ứng:

1. **Khi nâng cấp thuật toán AI / Vật lý / Production (Backend Upgrade):**
   - Chỉ sửa mã trong **Luồng 1** (`src/agents/`, `src/data/`, `src/models/`, `src/production/`, `src/utils/`).
   - Nếu có chỉ số mới cần hiện trên app, **chỉ thêm khóa mới** vào `DiagnosticResultBundle` ở **Luồng 2** (`AnalysisWorker`) với giá trị mặc định an toàn (`.get(...)`), rồi thêm 1 dòng hiển thị vào thẻ tương ứng ở **Luồng 4** — **tuyệt đối không sửa cấu trúc QSS/Layout của UI Designer**.
2. **Khi thiết kế lại hoặc tinh chỉnh Giao diện (UI/UX Redesign):**
   - Bước 1: Hoàn thiện bảng màu Dark/Light, font, bo góc và `get_plot_palette()` trong `src/ui/theme.py` + biểu tượng trong `src/ui/assets/`.
   - Bước 2: Thiết kế lại bố cục & các thẻ hiển thị trong `src/ui/` theo nguyên tắc **chỉ đọc dữ liệu từ `data` dict và phát Signal**, không nhúng phép tính PTA/PyTorch vào lớp giao diện.
   - Bước 3: Xóa các `setStyleSheet(...)` hardcode màu rải rác và thay bằng `objectName` / dynamic property định nghĩa trong `theme.py`.
3. **Checklist Kiểm thử Bắt buộc trước khi gộp code (Merge Gate):**
   - Chạy kiểm thử UI & tích hợp (không cần GPU):
     ```powershell
     python -m pytest tests/test_desktop_app_logic.py tests/test_gemma_copilot.py tests/test_universal_io.py tests/test_v4_ultra_upgrades.py tests/test_data_flexibility.py -v
     ```
   - Chạy kiểm tra chế độ Sáng/Tối (`toggle_theme()`), kiểm tra cửa sổ khi không có `llm_engine/`, và kiểm tra toàn bộ bộ kiểm thử trước khi đóng gói:
     ```powershell
     python -m pytest tests/ -v
     ```
   - Nếu có sửa tệp trong `src/ui/`, kiểm tra lại `Setup.spec` (đã tự đóng gói toàn bộ `src/` và `src/ui/assets/`) và chạy `scripts/smoke_test_core_portable.py` sau khi build gói di động.
