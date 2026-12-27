---
name: pta-flow-regime-recognition
description: Hướng dẫn và quy chuẩn kỹ thuật cho Hệ thống Đa Tác Tử AI (Multi-Agent System) nhận diện 8 chế độ dòng chảy thử vỉa giếng (PTA), cơ chế đồng thuận thích nghi theo Entropy, đối chiếu Kỹ sư Ground Truth, và đóng gói phần mềm Desktop Native.
version: 2.6.0
author: Well Testing & Multi-Agent AI Research Team
tags:
  - petroleum-engineering
  - well-testing
  - pressure-transient-analysis
  - multi-agent-system
  - adaptive-consensus
  - desktop-app-pyqt6
---

# Well Test Analysis (PTA) Flow Regime Recognition Skill (v2.6 Enterprise)

## 1. Mục Tiêu & Phạm Vi Tổng Quát
Hệ thống AI đa tác tử tổng quát hỗ trợ chẩn đoán thử vỉa giếng trên mọi tập dữ liệu đo áp suất chuyển tiếp:
- Xử lý chuỗi đo áp suất thô $\Delta p(t)$ và tính đạo hàm Bourdet vector hóa mượt hóa theo logarit:
  $$\Delta p' = \Delta t \cdot \frac{d\Delta p}{d\Delta t}$$
- Nhận diện đầy đủ 8 chế độ dòng chảy chuẩn mực trong công nghiệp dầu khí:
  1. **Wellbore Storage (WBS)**: Độ dốc đơn vị $m = +1$ trên cả $\Delta p$ và $\Delta p'$.
  2. **Fracture Linear Flow**: Độ dốc $m = +1/2$ ($\Delta p' \propto \Delta t^{0.5}$) đặc trưng dòng chảy từ vỉa vào nứt nẻ thủy lực.
  3. **Bilinear Flow**: Độ dốc $m = +1/4$ ($\Delta p' \propto \Delta t^{0.25}$) dòng song tuyến tính qua nứt nẻ có độ dẫn hữu hạn.
  4. **Infinite-Acting Radial Flow (IARF)**: Bình nguyên nằm ngang $\Delta p' = \text{const} = \frac{141.2 q B \mu}{2 k h}$.
  5. **Dual Porosity Interporosity**: Vùng võng (Dip/Valley) trên đạo hàm khi ma trận đá khối truyền chất sang mạng lưới khe nứt tự nhiên (Warren & Root: $\omega, \lambda$).
  6. **Pseudo-Steady State (PSS)**: Độ dốc $m = +1$ ở thời gian muộn do vỉa khép kín toàn phần cảm nhận biên.
  7. **Constant Pressure Boundary**: Đạo hàm cắm dốc thẳng đứng về 0 khi có nguồn cấp năng lượng duy trì áp suất (vỉa nước đáy hoặc mũ khí).
  8. **Sealing Fault Boundary**: Đạo hàm tăng vọt gấp đôi ($2\times$ plateau) khi sóng áp suất gặp đứt gãy chắn kín.
- Hoạt động độc lập và thích ứng với mọi nguồn dữ liệu (dữ liệu mô phỏng tổng hợp, dữ liệu giếng khai thác thực tế từ bất kỳ mỏ nào).

---

## 2. Kiến Trúc Đa Tác Tử AI (Multi-Agent Consensus Architecture)

1. **Tác tử ResNet-1D Expert (`ResNetAgent`)**:
   - Mạng nơ-ron tích chập sâu 1 chiều với 4 khối Residual Blocks và kết nối tắt (Skip Connections).
   - Chuyên gia trích xuất các đặc trưng độ dốc hình học cục bộ Bourdet ($m = 1, 1/2, 1/4, 0$).

2. **Tác tử Transformer-1D Expert (`TransformerAgent`)**:
   - Kiến trúc 1D-CNN Stem + 4 lớp Transformer Encoder với Multi-Head Self-Attention (4 heads, $d_{\text{model}} = 64$) và mã hóa vị trí Sinusoidal PE.
   - Nắm bắt mối tương quan toàn cục chuỗi thời gian giữa điểm uốn WBS pha sớm và phản xạ ranh giới đứt gãy pha muộn.

3. **Tác tử Điều phối Thích Nghi (`PTACoordinatorAgent` - v2.2 Adaptive)**:
   - Tính toán Shannon Entropy đo lường mức độ bất định của từng tác tử:
     $$H_m = -\frac{1}{K} \sum_{k=1}^K \left[ p_{m,k} \log_2(p_{m,k} + \epsilon) + (1 - p_{m,k}) \log_2(1 - p_{m,k} + \epsilon) \right]$$
   - Tự động phân bổ trọng số thích nghi:
     $$w_R = \frac{w_{R0} \cdot e^{-\beta H_R}}{w_{R0} \cdot e^{-\beta H_R} + w_{T0} \cdot e^{-\beta H_T}}, \quad w_T = 1 - w_R \quad (\beta = 1.5)$$
   - Tác tử nào tự tin hơn (Entropy thấp hơn) sẽ tự động được ưu tiên tăng tỷ trọng phân quyết.

4. **Tác tử Cơ sở Tri thức Kỹ sư Thử vỉa (`Petroleum Engineer Ground Truth`)**:
   - Định lượng mức độ trùng khớp giữa AI và chuyên gia thực địa qua 4 thước đo: Jaccard Similarity Index, Precision, Recall và F1-Score.

---

## 3. Quy Chuẩn Phần Mềm Desktop Native & Bộ Cài Đặt Ngoại Tuyến

- **Cửa Sổ Riêng Native 100% (PyQt6)**:
  - Ứng dụng Desktop chuyên nghiệp (`PTAFlowRegimeStudio`), tuyệt đối không dùng web hay Flask.
  - Nền tảng đa luồng ngầm `AnalysisWorker(QThread)` chống đơ/treo ứng dụng khi tính toán dữ liệu lớn.
  - Khung đồ họa Bourdet Matplotlib Qt6 tương tác cao: Zoom, Pan, rê chuột hiển thị tọa độ thời gian thực.
- **Tự Động Thích Nghi Phần Cứng**:
  - Dò quét linh kiện khi mở app, bật TF32 Tensor Cores và cuDNN benchmark trên GPU NVIDIA (đo TFLOPS thực tế).
- **Bộ Đọc Đa Định Dạng Tệp (Universal File Viewer)**:
  - Mở trực tiếp `.csv`, `.tsv`, `.txt`, `.dat`, `.xlsx`, `.xls`, `.json`, `.parquet`, `.las`, `.md`, `.py`, ảnh `.png`/`.jpg`, và bộ soi nhị phân Hex Inspector.
  - Tự động nhận diện chuỗi đo thời gian & áp suất để phân tích 1-click.
- **Hộp Thoại Xuất Đa Định Dạng (Universal Export Hub)**:
  - Xuất Excel 4-sheet chuyên nghiệp (`.xlsx`), Báo cáo PDF, Web HTML, Markdown, CSV, TSV, JSON, Vector SVG, PNG 150/300/600 DPI, JPEG.
- **Bộ Cài Đặt Ngoại Tuyến Độc Lập (Offline Setup Wizard)**:
  - Đóng gói trọn gói tệp `.zip` độc lập (18 MB), thuật sĩ cài đặt 5 bước chọn vị trí cài, chọn gói tài nguyên, tự tạo Shortcut icon trên Desktop Windows và hỗ trợ chạy Portable không cần cài đặt.
