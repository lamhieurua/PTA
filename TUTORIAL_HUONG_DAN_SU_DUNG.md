# CẨM NANG HƯỚNG DẪN SỬ DỤNG PHẦN MỀM PTA FLOWREGIME STUDIO (v2.6 ENTERPRISE)
## DÀNH CHO KỸ SƯ MỎ & NGƯỜI DÙNG MỚI BẮT ĐẦU

---

### I. GIỚI THIỆU TỔNG QUAN PHẦN MỀM

**PTA FlowRegime Studio** là hệ thống phần mềm chuyên dụng hỗ trợ phân tích thử vỉa giếng khoan (Pressure Transient Analysis - PTA), tự động nhận diện chế độ dòng chảy (Flow Regime Identification) bằng kiến trúc Trí tuệ Nhân tạo Đa Tác tử (Multi-Agent Deep Learning System).

Ứng dụng được thiết kế nhằm hỗ trợ kỹ sư địa chất mỏ và kỹ sư công nghệ khai thác giải quyết bài toán chẩn đoán động học vỉa chứa nhanh chóng, chính xác, khách quan, loại bỏ các sai số chủ quan thường gặp khi phân tích thủ công trên đồ thị Log-Log truyền thống.

#### 1. Hệ thống Đa Tác Tử AI (Multi-Agent Architecture)
Hệ thống tích hợp 6 tác tử chuyên sâu làm việc song song:
1. **ResNet-1D Expert Agent**: Tác tử trích xuất đặc trưng hình học cục bộ và độ dốc đường cong đạo hàm Bourdet ($m = 1, 1/2, 1/4, 0, -1/2$).
2. **Transformer-1D Expert Agent**: Tác tử ứng dụng cơ chế Tự chú ý (Self-Attention) đánh giá tương quan chuỗi thời gian toàn cục giữa pha sớm, pha giữa và pha muộn.
3. **Bi-Mamba-1D Expert Agent**: Tác tử mô hình không gian trạng thái chọn lọc (Selective SSM) ghi nhớ phản xạ áp suất phi tuyến và các hiệu ứng biên vỉa phức tạp.
4. **Wavelet-KAN Expert Agent**: Tác tử mạng nơ-ron Kolmogorov-Arnold tích hợp hàm sóng con Morlet giúp xấp xỉ hàm phi tuyến độ chính xác cao.
5. **Coordinator Agent**: Tác tử điều phối trung tâm tự động tính toán trọng số động dựa trên độ hỗn loạn Shannon Entropy ($H$) và xác định chỉ số đồng thuận đa tác tử (Inter-Agent Agreement Score).
6. **Engineer Expert Agent**: Tác tử cơ sở tri thức đối chiếu Ground Truth theo chuẩn công nghiệp dầu khí quốc tế (SPE, Petrobras, mỏ Volve và mỏ Bạch Hổ).

#### 2. Động cơ Tính toán Tăng tốc Phần cứng (C++20 HPC Core)
- Tự động phát hiện và kích hoạt phần cứng mạnh nhất trên máy tính của người dùng: Card đồ họa rời (NVIDIA CUDA Tensor Cores, AMD/Intel DirectML, Apple Silicon MPS) hoặc bộ vi xử lý đa nhân CPU (AVX2/OpenMP).
- Thuật toán Bourdet Fast MAD, biến đổi ngược Laplace Stehfest và giảm mẫu LTTB Downsampling được tối ưu hóa ở mức mã máy native C++20.

---

### II. HƯỚNG DẪN CÀI ĐẶT & KHỞI CHẠY PHẦN MỀM

Phần mềm hỗ trợ 3 phương thức khởi chạy linh hoạt tùy theo điều kiện máy tính của người dùng:

```
+-----------------------------------------------------------------------------+
|                     PHƯƠNG THỨC KHỞI CHẠY PHẦN MỀM                          |
+--------------------------+----------------------------+---------------------+
| 1. Bộ Cài Đặt Setup.exe  | 2. Bản Di Động Portable    | 3. Mã Nguồn Python  |
| (Khuyến nghị cho mọi máy)| (Không cần cài đặt)        | (Dành cho R&D)      |
| • Không cần cài Python   | • Yêu cầu có Python 3.10+  | • Dòng lệnh CMD/PS  |
| • Tạo Icon trên Desktop  | • Tự nạp thư viện bổ trợ   | • python run_app.py |
+--------------------------+----------------------------+---------------------+
```

#### Cách 1: Sử dụng Bộ Cài Đặt Chính Thức (`Setup.exe`) - Khuyến Nghị
1. Nhấp đúp trực tiếp vào tệp `Setup.exe` trong thư mục gốc hoặc bộ cài ngoại tuyến.
2. **Bước 1 (Chào mừng & Dò quét phần cứng):** Thuật sĩ cài đặt tự động kiểm tra cấu hình phần cứng (Hệ điều hành, nhân CPU, dung lượng RAM, tên GPU) và hiển thị hồ sơ hiệu năng tối ưu. Nhấn **Next**.
3. **Bước 2 (Chọn vị trí cài đặt):** Lựa chọn thư mục cài đặt trên ổ đĩa (mặc định tại thư mục cá nhân `AppData\Programs\PTA FlowRegime Studio` giúp cài đặt êm xuôi mà không cần quyền Administrator). Nhấn **Next**.
4. **Bước 3 (Lựa chọn gói tài nguyên):** Tùy chọn cài đặt bổ sung kho 100 bộ dữ liệu mẫu chuẩn SPE / Petrobras / Bạch Hổ, bộ tài liệu nghiên cứu PDF và tạo lối tắt Desktop Shortcut. Nhấn **Install**.
5. **Bước 4 & 5 (Hoàn tất):** Quá trình sao chép diễn ra tự động. Sau khi hoàn tất, tích chọn **Khởi chạy PTA FlowRegime Studio ngay bây giờ** và nhấn **Finish**. Biểu tượng ứng dụng sẽ xuất hiện trên màn hình Desktop Windows.

#### Cách 2: Chạy Trực Tiếp Không Cần Cài Đặt (`Run_Portable.bat`)
1. Giải nén tệp nén `PTA_FlowRegime_Studio_Offline_Installer.zip` vào bất kỳ thư mục nào (ổ C, D, E hoặc ổ cứng di động / USB).
2. Nhấp đúp vào tệp `Run_Portable.bat`.
3. Hệ thống sẽ tự động thực hiện các thao tác:
   - Tự dò tìm trình thông dịch Python trên hệ thống (`python`, `py`, `python3`).
   - Kiểm tra xem máy đã cài các thư viện tính toán cơ bản chưa. Nếu phát hiện máy mới hoàn toàn chưa có thư viện, kịch bản sẽ tự động tải và cài đặt các thư viện cần thiết từ `requirements.txt`.
   - Khởi chạy trực tiếp cửa sổ giao diện chính của ứng dụng.
4. *Lưu ý:* Nếu có bất kỳ sự cố ngoại lệ nào xảy ra, cửa sổ sẽ không bao giờ chớp tắt đột ngột mà dừng lại để hiển thị đầy đủ thông báo lỗi cho người dùng.

#### Cách 3: Khởi Chạy Bằng Dòng Lệnh Python
Mở terminal (PowerShell hoặc Command Prompt) tại thư mục phần mềm và thực thi:
```bash
python run_app.py
```

---

### III. HƯỚNG DẪN QUY TRÌNH THAO TÁC TỪNG BƯỚC (STEP-BY-STEP WORKFLOW)

Giao diện ứng dụng được bố trí trực quan theo mô hình 3 cột làm việc:
- **Cột Trái (Data Ingestion & Explorer):** Quản lý tệp dữ liệu thử vỉa và thanh trượt tham số làm mịn.
- **Cột Giữa (Interactive PTA Canvas):** Không gian đồ thị tương tác cao cấp Matplotlib kèm thước đo độ dốc ảo.
- **Cột Phải (Diagnostics & Engineering Report):** Kết quả phân tích đa tác tử AI, đối chiếu Ground Truth kỹ sư, bảng thông số vỉa vật lý và các nút xuất báo cáo.

```
+-----------------------------------------------------------------------------------------+
|                               PTA FLOWREGIME STUDIO                                     |
+-------------------+------------------------------------+--------------------------------+
| CỘT TRÁI          | CỘT GIỮA                           | CỘT PHẢI                       |
| [Nạp & Duyệt Data]| [Đồ Thị Log-Log Bourdet Tương Tác] | [Kết Quả AI & Đối Chiếu Kỹ Sư] |
| • Danh sách file  | • Đường biến thiên áp suất Delta p | • Chế độ dòng chảy chủ đạo     |
| • Tham số L mịn   | • Đường đạo hàm Bourdet Delta p'   | • Mức độ tin cậy AI Consensus  |
| • Bản đồ chú ý    | • Thước đo độ dốc ảo (Slope Tool)  | • Bảng thông số động học vỉa   |
| • Trình xem tệp   | • Bản đồ nhiệt Transformer-1D      | • Nút Xuất Excel Native & PDF  |
+-------------------+------------------------------------+--------------------------------+
```

---

#### Bước 1: Nạp Dữ Liệu Thử Vỉa Giếng Khoan
Người dùng có thể nạp dữ liệu theo 3 cách:
1. **Duyệt tệp đơn lẻ:** Chọn menu **File -> Mở Tệp Dữ Liệu...** (hoặc nhấn tổ hợp phím **Ctrl+O**), chọn tệp dữ liệu đo áp suất theo thời gian.
2. **Kéo và thả (Drag & Drop):** Kéo trực tiếp tệp dữ liệu từ File Explorer của Windows và thả vào bất kỳ vị trí nào trên cửa sổ phần mềm.
3. **Duyệt thư mục dữ liệu:** Chọn **File -> Chọn Thư Mục Chứa Data...** (hoặc phím tắt **Ctrl+Shift+O**) để hiển thị toàn bộ danh sách tệp có trong thư mục ở tab **Thư Mục Dữ Liệu** bên cột trái. Người dùng chỉ cần nhấp chuột vào từng tệp để xem và phân tích ngay lập tức.

*Quy chuẩn cấu trúc tệp dữ liệu:*
- Tệp định dạng bảng (`.csv`, `.tsv`, `.txt`, `.dat`) chứa 2 cột chính: Cột thời gian (giờ hoặc phút) và Cột áp suất đáy giếng (psi, bar hoặc atm).
- Hệ thống tích hợp **Bộ lọc An Toàn Vật Lý Tự Động (Physics Sanitation Engine)**: Tự động phát hiện và loại bỏ các điểm dị thường (sensor dropouts/spikes), lọc bỏ áp suất hoặc thời gian âm phi vật lý, và bảo toàn tính đơn điệu của quá trình hồi áp (buildup) để triệt tiêu hiện tượng đạo hàm âm phi thực tế.

---

#### Bước 2: Hiệu Chỉnh Tham Số Làm Mịn Đạo Hàm Bourdet ($L$)
- Ở cột trái, khu vực **Tham Số Làm Mịn Bourdet**, sử dụng thanh trượt để điều chỉnh hệ số $L$ trong khoảng $0.05 \le L \le 0.50$ (mặc định tối ưu là $L = 0.25$).
- Hệ thống áp dụng thuật toán làm mịn thích nghi cục bộ theo độ lệch tuyệt đối trung vị (Adaptive Local Smoothing Window Bourdet MAD). Khi thay đổi thanh trượt, đường cong đạo hàm sẽ được cập nhật lại tương ứng.

---

#### Bước 3: Đọc Đồ Thị Bourdet & Sử Dụng Thước Đo Độ Dốc Ảo (Interactive Slope Picker Tool)
Đồ thị Log-Log ở cột giữa thể hiện đồng thời:
- Các điểm tròn màu xanh ngọc: Biến thiên áp suất $\Delta p = |p(t) - p(t_0)|$.
- Các điểm tròn màu cam hổ phách: Đạo hàm áp suất Bourdet $\Delta p' = \frac{d(\Delta p)}{d(\ln \Delta t)}$.

**Cách dùng Thước đo độ dốc ảo thời gian thực:**
1. Rê chuột vào khu vực đường cong đạo hàm Bourdet cần kiểm tra.
2. Nhấp giữ chuột trái tại điểm bắt đầu của đoạn thẳng, kéo chuột đến điểm kết thúc của đoạn thẳng rồi nhả chuột.
3. Phần mềm sẽ vẽ ngay một đường hồi quy tuyến tính màu vàng ngắt quãng cùng nhãn hiển thị chính xác độ dốc $m$ (Slope) và ý nghĩa vật lý tương ứng trên thanh trạng thái.

**Bảng Quy Chuẩn Nhận Diện Độ Dốc Thực Nghiệm Kỹ Sư Thử Vỉa:**
| Độ Dốc ($m$) | Chế Độ Dòng Chảy Vật Lý (Flow Regime) | Hiện Tượng Thử Vỉa Tương Ứng |
| :---: | :--- | :--- |
| **$m = 1.0$** | Hiệu Ứng Trữ Giếng (Wellbore Storage - WBS) | Cả đường áp suất và đạo hàm đi song song với độ dốc bằng 1 ở thời gian rất sớm. |
| **$m = 0.5$ ($1/2$)** | Dòng Nứt Nẻ Tuyến Tính (Fracture Linear Flow) | Dòng chất lưu chảy vuông góc vào mặt nứt nẻ thủy lực trong vỉa thấm thấp. |
| **$m = 0.25$ ($1/4$)** | Dòng Song Tuyến Tính (Bilinear Flow) | Dòng chảy đồng thời trong khe nứt và từ thân vỉa vào khe nứt nẻ. |
| **$m = 0.0$ (Đường ngang)** | Dòng Hướng Tâm Vô Hạn (Infinite Acting Radial Flow - IARF) | Đạo hàm nằm ngang ổn định, thời điểm then chốt để xác định độ dẫn thủy lực $k\cdot h$ và skin $S$. |
| **$m = -0.5$ ($-1/2$)** | Dòng Cầu / Nửa Cầu (Spherical / Hemispherical Flow) | Dòng chảy hội tụ về giếng hoàn thiện một phần (partial penetration). |
| **Đạo hàm tăng dốc gấp 2 lần** | Biên Chắn Đứt Gãy (Sealing Fault) | Tồn tại một đứt gãy kín song song chặn dòng chảy ở thời gian muộn. |
| **Đạo hàm tăng dốc dứng ($m=1$)** | Suy Giảm Áp Suất Tựa Ổn Định (Pseudo-Steady State - PSS) | Sóng áp suất đã chạm toàn bộ các biên chắn kín của vỉa hữu hạn. |

---

#### Bước 4: Khai Thác Bản Đồ Nhiệt Chú Ý (Attention Heatmap Overlay)
- Tích chọn ô **Bản đồ chú ý Transformer-1D** ở cột trái.
- Các điểm trên đường đạo hàm Bourdet sẽ được phủ một dải màu từ tím than (ít chú ý) sang đỏ cam và vàng sáng (chú ý cao độ).
- Dải màu này phản ánh trực tiếp trọng số chú ý (Attention Weights) mà mạng nơ-ron Transformer-1D đang tập trung xử lý để đưa ra nhận định chế độ dòng chảy, mang lại tính minh bạch và giải thích được (Explainable AI) cho kỹ sư mỏ.

---

#### Bước 5: Đọc Bảng Kết Quả Đa Tác Tử AI & Đối Chiếu Kỹ Sư Ground Truth
Tại tab **Flow Regime** ở cột phải:
- **Chế Độ Chủ Đạo (Dominant Regime):** Chế độ dòng chảy chiếm ưu thế nhất trong thử nghiệm.
- **Mức Độ Tin Cậy (Confidence Level):**
  - **HIGH CONFIDENCE (Đồng thuận cao):** Điểm đồng thuận đa tác tử $\ge 80\%$.
  - **MEDIUM / LOW CONFIDENCE:** Các tác tử có nhận định phân tán, cần kỹ sư xem xét kỹ hơn.
- **Trọng Số Thích Nghi:** Hiển thị tỷ trọng đóng góp của ResNet-1D ($w_R$), Transformer-1D ($w_T$) và Bi-Mamba-1D ($w_M$) kèm giá trị Shannon Entropy.
- **Thanh Xác Suất 8 Chế Độ:** Định lượng xác suất từ 0% đến 100% của từng chế độ dòng chảy.
- **Bảng Đối Chiếu Kỹ Sư Thử Vỉa Ground Truth:** So sánh trực tiếp kết quả dự báo của AI với mô hình vỉa thực tế do kỹ sư mỏ xác định (Full Match, High Match, Partial Match).

Tại tab **Đặc Trưng Vỉa & AI**:
- **Bảng Thông Số Động Học Vỉa (Physics-Informed):** Cung cấp các thông số định lượng ước tính gồm:
  * Áp suất vỉa ban đầu ($p_i$).
  * Độ dẫn thủy lực vỉa ($k\cdot h$).
  * Độ thấm trung bình ($k$).
  * Hệ số suy giảm vùng cận đáy giếng ($Skin - S$).
  * Hệ số tích trữ giếng ($C$).
  * Bán kính khảo sát áp suất ($r_{inv}$).
  * Khoảng cách tới biên chắn đứt gãy ($L_{fault}$).
- **Bảng Phân Đoạn Timeline:** Phân kỳ chuỗi thời gian thử nghiệm thành Pha sớm (Early time), Pha giữa (Middle time) và Pha muộn (Late time).
- **Nhận Định Chuyên Gia AI Toàn Diện (Executive Summary):** Đoạn văn bản tóm tắt nhận định kỹ thuật mỏ được tạo tự động nhằm hỗ trợ viết báo cáo nghiệm thu giếng.

---

#### Bước 6: Cơ Chế Ghi Đè Nhãn Kỹ Sư (Manual Override) & Học Chủ Động (Active Learning)
Trong trường hợp dữ liệu địa chất hoặc kết quả đo mẫu lõi (core data) cho thấy vỉa có đặc tính chuyên biệt mà AI nhận định chưa đủ:
1. Nhấp nút **✏️ Kỹ Sư Ghi Đè Nhãn & Active Learning** ở cột phải.
2. Trong hộp thoại hiện ra, kỹ sư mỏ tích chọn các chế độ dòng chảy thực tế theo đánh giá chuyên môn.
3. Nhấn **Cập Nhật & Huấn Luyện (Active Learning)**.
4. Hệ thống sẽ:
   - Ghi nhận thông tin vào nhật ký phản hồi tri thức tại `data/active_learning_feedback.json`.
   - Thực thi chu trình fine-tune nhẹ cục bộ (5 Epochs, Learning Rate $10^{-5}$) để mô hình thích nghi ngay lập tức với đặc tính giếng đó mà không gây quên thảm họa (catastrophic forgetting).
   - Tự động chạy lại chẩn đoán và cập nhật giao diện ngay lập tức.

---

#### Bước 7: Xuất Báo Cáo Kiểm Thử Kỹ Sư Đa Định Dạng
Phần mềm cung cấp các chức năng xuất kết quả mạnh mẽ:
1. **Xuất File Excel Kiểm Thử Kỹ Sư (Phím tắt `Ctrl+Shift+E`):**
   - Tạo tệp Microsoft Excel chuẩn mực (`.xlsx`) gồm 4 sheet chuyên biệt:
     * Sheet 1: *Tổng Quan & Tham Số* (Thông số giếng, vỉa, chất lưu và bảng tóm tắt chẩn đoán).
     * Sheet 2: *Dữ Liệu Đo Đạc & Bourdet* (Thời gian, áp suất, biến thiên áp suất, đạo hàm Bourdet và độ dốc log-log).
     * Sheet 3: *Dự Báo Đa Tác Tử AI* (Xác suất độc lập của ResNet-1D, Transformer-1D, Bi-Mamba-1D và xác suất đồng thuận).
     * Sheet 4: *Ma Trận Đồng Thuận & Động Học Vỉa* (Chỉ số đồng thuận, độ phân tán và bảng thông số vỉa vật lý).
   - **Quy chuẩn bắt buộc:** 100% các ô tính toán đều chứa công thức Excel native (`=LOG10(...)`, `=B2/C2`, `=(F3-F2)/(D3-D2)`, `=0.35*B2+0.40*C2+0.25*D2`, `=IF(...)`...) cho phép kỹ sư mở bằng Excel, xem xét công thức và điều chỉnh tham số trực tiếp.
   - Nhúng sẵn biểu đồ phân tán native (OpenPyXL ScatterChart) để kiểm tra đồ thị ngay trên Excel.
2. **Xuất Báo Cáo PDF Học Thuật (Phím tắt `Ctrl+P`):**
   - Xuất tài liệu PDF trang trọng kèm đồ thị vector độ phân giải cao phục vụ lưu trữ hoặc báo cáo hội đồng.
3. **Lưu Ảnh Đồ Thị Độ Phân Giải Cao (Phím tắt `Ctrl+S`):**
   - Lưu ảnh đồ thị định dạng PNG (300 DPI), SVG vector hoặc JPG.
4. **Studio Phân Tích Điểm Nút & Khai Thác Gas Lift (Phím tắt `F9`):**
   - Mở module mô phỏng đường cong cung cấp vỉa IPR (Vogel, Fetkovich) và đường cong nâng ống khai thác VLP (Hagedorn & Brown, Beggs & Brill), xác định lưu lượng khai thác tối ưu tại điểm nút giao.
5. **Xuất Mô Hình ONNX & Lượng Tử Hóa INT8:**
   - Trong menu **Tools -> Xuất Mô Hình ONNX & Lượng Tử Hóa INT8...**, hệ thống chuyển đổi toàn bộ mô hình sang định dạng ONNX tiêu chuẩn và lượng tử hóa sang số nguyên INT8 giúp tăng tốc độ suy luận gấp 4-8 lần khi tích hợp trên máy trạm hiện trường.

---

### IV. BẢNG PHÍM TẮT THAO TÁC NHANH (KEYBOARD SHORTCUTS)

| Phím Tắt | Chức Năng | Mô Tả Chi Tiết |
| :---: | :--- | :--- |
| **Ctrl + O** | Mở tệp dữ liệu | Mở hộp thoại chọn tệp CSV, TSV, TXT, DAT, XLSX |
| **Ctrl + Shift + O** | Chọn thư mục dữ liệu | Nạp toàn bộ thư mục dữ liệu vào cây danh sách tệp |
| **Ctrl + Shift + E** | Xuất Excel kiểm thử kỹ sư | Xuất tệp Excel 4 sheet chứa 100% công thức native & plot |
| **Ctrl + P** | Xuất nhanh báo cáo PDF | Xuất báo cáo PDF học thuật trang trọng |
| **Ctrl + S** | Lưu ảnh đồ thị | Lưu hình ảnh đồ thị Bourdet độ phân giải cao (300 DPI) |
| **Ctrl + C** | Sao chép đồ thị | Copy hình ảnh đồ thị trực tiếp vào Clipboard Windows |
| **Ctrl + E** | Xuất đa định dạng | Mở trung tâm xuất kết quả Universal Export Hub |
| **F1** | Cẩm nang hướng dẫn sử dụng | Mở tài liệu hướng dẫn sử dụng chi tiết này |
| **F5** | Phân tích lại tệp hiện tại | Thực thi lại toàn bộ pipeline chẩn đoán cho tệp đang mở |
| **F6** | Phân tích hàng loạt | Chạy tự động toàn bộ các tệp dữ liệu trong thư mục hiện tại |
| **F8** | Benchmark phần cứng | Đo kiểm độ trễ tính toán (latency ms) và thông lượng phần cứng |
| **F9** | Nodal & Gas Lift Studio | Khởi chạy module phân tích điểm nút và tối ưu khai thác |
| **F11** | Chế độ toàn màn hình | Bật / tắt chế độ hiển thị toàn màn hình |
| **Ctrl + Q** | Thoát ứng dụng | Đóng an toàn phần mềm |

---

### V. HƯỚNG DẪN XỬ LÝ SỰ CỐ & CÂU HỎI THƯỜNG GẶP (FAQ)

#### 1. Sự cố khi khởi chạy trên máy mới hoàn toàn: "Python not found"
- **Nguyên nhân:** Máy tính chưa cài đặt Python hoặc khi cài đặt quên tích chọn tùy chọn đưa Python vào biến môi trường hệ thống.
- **Cách khắc phục:**
  * Cách 1 (Đơn giản nhất): Chạy trực tiếp tệp `Setup.exe`. Bộ cài đặt đã được đóng gói độc lập và tự động cấu hình môi trường.
  * Cách 2: Tải Python 3.10 hoặc 3.11 từ trang chủ `https://www.python.org/downloads/`. Trong màn hình cài đặt đầu tiên, **bắt buộc tích chọn ô [x] Add python.exe to PATH**. Sau đó chạy lại `Run_Portable.bat`.

#### 2. Dữ liệu thử vỉa có nhiều điểm nhiễu hạt hoặc áp suất biến thiên bất thường
- **Cách khắc phục:**
  * Kéo thanh trượt **Hệ số L** sang phía bên phải (giá trị $L = 0.30 - 0.40$) để tăng cường mức độ làm mịn đạo hàm Bourdet.
  * Hệ thống đã tích hợp thuật toán lọc nhiễu tự động Adaptive MAD, tự động loại bỏ các điểm dị thường cục bộ mà không làm biến dạng xu hướng vật lý.

#### 3. Tệp dữ liệu đo áp suất từ cảm biến điện tử PDG quá lớn (> 50.000 điểm đo)
- **Cách khắc phục:** Phần mềm tự động kích hoạt thuật toán giảm mẫu bảo toàn hình học lớn nhất **LTTB (Largest Triangle Three Buckets)** khi phát hiện tệp có trên 5.000 điểm đo. Thuật toán này bảo toàn 100% các đỉnh xung áp suất và đặc trưng độ dốc Bourdet mà vẫn giảm độ trễ hiển thị đồ họa xuống dưới 15 mili-giây.

#### 4. Kỹ sư muốn lưu lại cấu hình thiết bị mặc định và thư mục báo cáo
- Vào menu **Edit -> Cài Đặt Hệ Thống (Preferences...)** (hoặc nhấn **Ctrl+,**). Tại đây có thể chọn cố định thiết bị thực thi (Ép chạy GPU CUDA hoặc CPU), điều chỉnh DPI xuất ảnh và đặt thư mục lưu báo cáo mặc định. Cấu hình được tự động lưu vào tệp `config.json`.

---

### VI. DỰ KIẾN KẾT QUẢ & SẢN PHẨM BÀN GIAO CỦA PHẦN MỀM

1. **Bộ tệp thực thi ứng dụng:**
   - Bộ cài đặt ngoại tuyến: `Setup.exe` (kèm kịch bản cài đặt an toàn `Setup.bat`).
   - Phiên bản di động độc lập: `Run_Portable.bat`.
   - Gói phân phối ngoại tuyến hoàn chỉnh: `PTA_FlowRegime_Studio_Offline_Installer.zip`.
2. **Bộ trọng số mô hình AI đã huấn luyện tối ưu:**
   - `data/best_resnet1d.pth`
   - `data/best_transformer.pth`
   - `data/best_mamba1d.pth`
   - Thư mục mô hình lượng tử hóa: `data/onnx/` (FP32 và INT8).
3. **Kho dữ liệu thực nghiệm:**
   - 100 bộ dữ liệu thử vỉa chuẩn hóa (SPE Synthetic Benchmarks, Petrobras Field Data, Volve Field Data, Bạch Hổ Basement Data).
4. **Hệ thống báo cáo kỹ thuật & hồ sơ kiểm nghiệm:**
   - Bộ tệp Excel kiểm thử kỹ sư native 4 sheet kèm đồ thị native.
   - Tài liệu học thuật chuyên sâu và đề cương nghiên cứu (`Implementation_Plan.pdf`, `De_Cuong_Nghien_Cuu_De_Tai_VSP_Volve.pdf`).
   - Cẩm nang hướng dẫn sử dụng chi tiết (`TUTORIAL_HUONG_DAN_SU_DUNG.md`).
