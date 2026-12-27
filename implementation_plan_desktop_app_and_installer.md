# Kế Hoạch Triển Khai & Thiết Kế Phần Mềm: Ứng Dụng Desktop Native 'PTA FlowRegime Studio' & Bộ Cài Đặt Ngoại Tuyến (Desktop App & Offline Setup Wizard)

> **Mã kế hoạch**: `PLAN-PTA-DESKTOP-APP-v2.6`  
> **Lĩnh vực**: Phần Mềm Desktop Chuyên Nghiệp Cho Kỹ Sư Dầu Khí & Nhà Nghiên Cứu Thử Vỉa  
> **Nền tảng công nghệ**: PyQt6 (Qt6 C++ Native Window) • Matplotlib Qt6 Canvas • OpenPyXL • Windows WScript Shell  
> **Hình thức đóng gói**: Bộ cài đặt ngoại tuyến độc lập (Offline Setup Wizard 5 bước & Portable ZIP 18.01 MB)  

---

## 1. Mục Tiêu Thiết Kế & Yêu Cầu Người Dùng

Theo định hướng nâng cấp toàn diện của dự án, phần mềm đáp ứng đầy đủ các tiêu chuẩn phần mềm công nghiệp:
1. **Cửa Sổ Riêng Native 100% (Không Dùng Web/Flask)**: Thay thế hoàn toàn giao diện webview nhẹ bằng ứng dụng Desktop native hoàn chỉnh, sử dụng `QSplitter` phân chia không gian làm việc khoa học, không giật lag.
2. **Kiến Trúc Đa Luồng Ngầm `QThread`**: Luồng giao diện chính (UI Thread) hoàn toàn tách biệt với luồng tính toán đạo hàm Bourdet và suy luận AI (`AnalysisWorker`). Đảm bảo ứng dụng **không bao giờ bị đơ hay treo (Not Responding)**.
3. **Tự Động Thích Nghi Linh Kiện Phần Cứng Mạnh Nhất**: Tự động nhận diện GPU/CPU của máy đích khi khởi chạy, bật TF32 Tensor Cores, cuDNN benchmark và tính toán TFLOPS benchmark thời gian thực.
4. **Trình Xem Mọi Định Dạng Tệp (Universal Multi-Format Viewer)**: Xem trực tiếp bảng dữ liệu (`.csv`, `.xlsx`, `.tsv`, `.txt`, `.dat`, `.json`, `.parquet`), mã nguồn/văn bản (`.md`, `.py`, `.las`), hình ảnh (`.png`, `.jpg`, `.svg`) và bộ phân tích nhị phân Hex Inspector. Tự động nhận diện chuỗi đo PTA.
5. **Hộp Thoại Xuất Kết Quả Đa Định Dạng Toàn Năng (Universal Export Hub)**: Cho phép người dùng tùy ý chọn xuất sang Excel 4-sheet (`.xlsx`), PDF, HTML, Markdown, CSV, TSV, JSON, Vector SVG, PNG 150/300/600 DPI, hoặc JPEG.
6. **Bộ Cài Đặt Ngoại Tuyến (Offline Setup Wizard)**: Đóng gói tệp nén `.zip` độc lập, thuật sĩ cài đặt 5 bước cho phép chọn nơi cài đặt, chọn gói tài nguyên kèm theo, tự tạo Shortcut icon trên Desktop và công cụ gỡ cài đặt.

---

## 2. Kiến Trúc Hệ Thống Giao Diện Desktop Native

```mermaid
flowchart TD
    subgraph MainWindow["Cửa Sổ Chính PTA FlowRegime Studio (QMainWindow)"]
        MenuBar["Hệ Thống Menu Chuẩn<br/>(Tệp • Hiển Thị • Công Cụ • Trợ Giúp)"]
        ToolBar["Thanh Công Cụ Nhanh<br/>(Mở Tệp • Mở Thư Mục • Chẩn Đoán Lại • Xuất • Cấu Hình)"]
        
        subgraph Splitter["Khung Làm Việc 3 Cột (QSplitter)"]
            Col1["Cột 1: Cây Duyệt File & Thư Mục<br/>• Live Search Filter lọc nhanh<br/>• Mở tệp đơn lẻ hoặc thư mục data lớn"]
            Col2["Cột 2: Không Gian Trực Quan Hóa (Tabs)<br/>• Tab 1: Bourdet Diagnostic Canvas (Pan/Zoom/Coords)<br/>• Tab 2: Universal File Viewer (Mọi Định Dạng)"]
            Col3["Cột 3: Bảng Điều Khiển AI Chẩn Đoán<br/>• Thanh trượt Bourdet L-factor & Ngưỡng<br/>• 8 Thanh Tiến Trình Chế Độ Dòng Chảy<br/>• Trọng số thích nghi w_R, w_T & Entropy<br/>• Thẻ Đối Chiếu Kỹ Sư Ground Truth"]
        end
        
        StatusBar["Thanh Trạng Thái Thông Minh (GPU TFLOPS, Device, Latency, Số Điểm Đo)"]
    end
    
    subgraph MultiThreading["Nền Tảng Đa Luồng QThread"]
        Worker["AnalysisWorker (QThread)<br/>• Đọc dữ liệu & Lọc nhiễu Bourdet<br/>• ResNet-1D & Transformer-1D Consensus<br/>• Đối chiếu Ground Truth"]
    end
    
    Col1 -->|Chọn Tệp| Worker
    Col3 -->|Bấm Chẩn Đoán| Worker
    Worker -->|finished_signal| Col2
    Worker -->|finished_signal| Col3
    Worker -->|finished_signal| StatusBar
```

---

## 3. Chi Tiết Các Phân Hệ Chức Năng

### 3.1. Phân Hệ Đọc Mọi Định Dạng Tệp (`src/ui/universal_viewer.py`)
- Lớp `UniversalFileViewerWidget(QWidget)`:
  * **Chế độ Bảng tính (Table View)**: Nạp các tệp cấu trúc bảng (`.csv`, `.tsv`, `.txt`, `.dat`, `.xlsx`, `.xls`, `.json`, `.parquet`), hiển thị số hàng, số cột, hỗ trợ sắp xếp và phân trang.
  * **Chế độ Văn bản & Mã nguồn (Text View)**: Hiển thị với font đơn cách `Consolas`, đánh số dòng rõ ràng cho các tệp `.md`, `.py`, `.log`, `.las`.
  * **Chế độ Hình ảnh (Image View)**: Hiển thị ảnh `.png`, `.jpg`, `.svg` với tính năng tự động co giãn theo khung nhìn.
  * **Chế độ Nhị phân An toàn (Hex Inspector)**: Cho phép kiểm tra cấu trúc byte nhị phân của bất kỳ tệp dữ liệu lạ nào (Offset, Hex Dump, ASCII Preview) mà không bao giờ bị crash phần mềm.
  * **Bộ Nhận Diện Chuỗi Đo Thông Minh**: Tự động phát hiện các cột thời gian (`time`, `t`, `dt`) và áp suất (`pressure`, `p`, `dp`, `p_wf`), kích hoạt nút *"⚡ Nạp Ngay Vào Bộ Chẩn Đoán PTA"* để phân tích tức thì.

### 3.2. Phân Hệ Xuất Kết Quả Đa Định Dạng (`src/ui/export_dialog.py`)
- Lớp `UniversalExportDialog(QDialog)` cung cấp giao diện trực quan cho phép xuất sang:
  1. **Excel Chuyên Nghiệp (`.xlsx`)**: Tích hợp `openpyxl` xuất 4 sheets riêng biệt:
     - `Diagnostic_Summary`: Tổng quan kết luận AI, độ tin cậy, thông số vỉa, độ trễ xử lý.
     - `Bourdet_Curve_Data`: Bảng số liệu chuỗi đo $\Delta t, \Delta p, \Delta p'$.
     - `Regime_Probabilities`: Xác suất chi tiết của 8 chế độ dòng chảy kèm Entropy và trọng số $w_R, w_T$.
     - `Engineer_Ground_Truth`: Bảng đối chiếu thực nghiệm với kỹ sư thử vỉa.
  2. **Báo Cáo PDF Học Thuật (`.pdf`)**: Định dạng chuẩn trang in kèm đồ thị và bảng số liệu.
  3. **Báo Cáo Web HTML (`.html`)**: Trình bày giao diện hiện đại Petroleum Dark Theme.
  4. **Báo Cáo Markdown (`.md`)**: Phục vụ lưu trữ git hoặc tài liệu kỹ thuật.
  5. **Bảng Số Liệu (`.csv` / `.tsv` / `.json`)**: Cho phép các phần mềm mỏ khác tích hợp.
  6. **Đồ Họa Vector SVG (`.svg`)**: Ảnh đồ thị không bao giờ vỡ nét, phục vụ in ấn poster/sách.
  7. **Ảnh Độ Phân Giải Cao (`.png` / `.jpg`)**: Tùy chọn 150 DPI (Màn hình), 300 DPI (In ấn) hoặc 600 DPI (Xuất bản tạp chí Q1).

### 3.3. Phân Hệ Tối Ưu Hóa Phần Cứng (`src/utils/hardware.py`)
- Tự động nhận diện thiết bị mạnh nhất khi khởi động:
  - GPU NVIDIA CUDA: Bật TF32 Tensor Cores (`allow_tf32 = True`), cuDNN benchmark.
  - Bộ Benchmark TFLOPS tích hợp: Đo lường tốc độ thực tế của máy đích. Trên GPU RTX 4060 đạt **21.114 TFLOPS**.
  - Hiển thị huy hiệu phần cứng (Hardware Badge) và TFLOPS trực tiếp trên thanh trạng thái (Status Bar).

### 3.4. Phân Hệ Cấu Hình & Tiện Ích Chuẩn
- **Quản lý Theme (`src/ui/theme.py`)**: Hỗ trợ 2 bộ giao diện chuẩn công nghiệp:
  * `DARK_THEME`: Phong cách Petroleum Slate/Navy chuyên nghiệp cho kỹ sư mỏ.
  * `LIGHT_THEME`: Phong cách Academic Light trang nhã cho học thuật và giảng dạy.
- **Hộp thoại Cấu hình (`src/ui/preferences_dialog.py`)**: Lưu trữ bền vững vào `config.json` (thiết bị mặc định, hệ số $L$, DPI xuất ảnh, thư mục mặc định).
- **Hộp thoại Giới thiệu & Phím tắt (`src/ui/about_dialog.py`)**: Bảng tra cứu phím tắt toàn diện (Ctrl+O, Ctrl+D, Ctrl+E, Ctrl+B, F1, F5, F11...).

---

## 4. Kiến Trúc Bộ Cài Đặt Ngoại Tuyến (Offline Setup Wizard)

```mermaid
flowchart LR
    ZipFile["Tệp Nén Ngoại Tuyến<br/>PTA_FlowRegime_Studio_Offline_Installer.zip<br/>(18.01 MB)"]
    
    Extract["Người Dùng Giải Nén"]
    ZipFile --> Extract
    
    Extract --> Choice1["Cách 1: Thuật Sĩ Cài Đặt<br/>Nhấp đúp Setup.bat"]
    Extract --> Choice2["Cách 2: Chạy Ngay Portable<br/>Nhấp đúp Run_Portable.bat"]
    
    subgraph WizardSteps["Thuật Sĩ Cài Đặt 5 Bước (QWizard)"]
        W1["1. Welcome & Dò Quét Phần Cứng"]
        W2["2. Tùy Chọn Thư Mục Cài Đặt<br/>(C:\Program Files, D:\, E:\, USB...)"]
        W3["3. Tùy Chọn Gói Tài Nguyên<br/>• Core AI Multi-Agent<br/>• 100 Datasets (~15 MB)<br/>• Tài Liệu PDF (~2 MB)<br/>• Desktop Shortcut Icon<br/>• Start Menu"]
        W4["4. Tiến Trình Sao Chép Ngoại Tuyến"]
        W5["5. Hoàn Tất & Khởi Chạy Ngay"]
    end
    
    Choice1 --> WizardSteps
    WizardSteps --> DesktopApp["Ứng Dụng Khởi Chạy Có Icon Trên Desktop"]
    Choice2 --> DesktopApp
```

### Các Gói Tài Nguyên Trong Mục Chọn Gói Cài Đặt:
1. **Gói Lõi Hệ Thống Đa Tác Tử AI (Core Multi-Agent System - Bắt buộc)**:
   - Toàn bộ 4 Tác tử AI (ResNet Expert, Transformer Expert, Adaptive Coordinator, Engineer Ground Truth).
   - Bộ trọng số mô hình đã huấn luyện tối ưu (`data/best_resnet1d.pth` & `data/best_transformer.pth`).
   - Mã nguồn ứng dụng Desktop PyQt6 và bộ tăng tốc phần cứng.
2. **Kho 100 Bộ Dữ Liệu Thử Vỉa Mẫu Chuẩn (~15 MB - Tùy chọn)**:
   - Dữ liệu chuẩn mực từ SPE, Petrobras, Equinor Volve, DST Geoharkat, Bạch Hổ Vietsovpetro để chạy thử và kiểm chứng ngay.
3. **Bộ Tài Liệu Kế Hoạch & Sơ Đồ Kiến Trúc Nơ-ron PDF Học Thuật (~2 MB - Tùy chọn)**:
   - Hai tệp PDF học thuật độ nét cao kèm sơ đồ 300 DPI và chữ ký xác nhận để gửi Giảng viên/Hội đồng nghiệm thu.
4. **Tạo Biểu Tượng Lối Tắt (Shortcut & Icon) Trên Desktop Windows**:
   - Tự động tạo file `.lnk` trên Desktop với bộ icon đa phân giải [`icon.ico`](file:///e:/project/src/ui/assets/icon.ico) (16x16 đến 256x256).
5. **Thêm Lối Tắt Vào Menu Start Của Windows**:
   - Đưa ứng dụng vào danh mục chương trình của hệ điều hành Windows.

---

## 5. Kết Quả Triển Khai & Kiểm Thử Phần Mềm

- **Tệp cài đặt độc lập hoàn thiện**: [`reports/PTA_FlowRegime_Studio_Offline_Installer.zip`](file:///e:/project/reports/PTA_FlowRegime_Studio_Offline_Installer.zip) *(Dung lượng 18.01 MB, 169 files)*.
- **Biểu tượng Desktop Shortcut**: Đã tạo và kiểm thử thành công tại `C:\Users\hieur\Desktop\PTA FlowRegime Studio.lnk`.
- **Kiểm thử logic giao diện & đa định dạng I/O**:
  - `tests/test_universal_io.py`: **4/4 PASSED** (Kiểm thử nạp CSV/Excel/Text, Hex inspector, xuất Excel 4-sheet, xuất CSV/TSV/JSON/MD/HTML).
  - `tests/test_desktop_app_logic.py`: **4/4 PASSED** (Kiểm thử khởi tạo cửa sổ chính, Preferences dialog, About dialog, AnalysisWorker đa luồng).
- **Tổng số kiểm thử hệ thống**: **34/34 tests PASSED 100%**.
