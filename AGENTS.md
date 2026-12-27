# Academic Document & Proposal Writing Guidelines for Petroleum Engineering

Khi người dùng yêu cầu soạn thảo Đề cương nghiên cứu, Đề tài tốt nghiệp, Báo cáo đồ án hoặc Tài liệu gửi Giảng viên / Thầy xem và phê duyệt:

1. **Ngôn ngữ văn bản (Language Invariant):**
   - Sử dụng 100% tiếng Việt học thuật, văn phong kỹ thuật mỏ dầu khí trang trọng.
   - KHÔNG tự động chèn song ngữ tiếng Anh (tiêu đề tiếng Anh, nhãn bilingual) vào đề cương hoặc báo cáo trong nước. Chỉ dùng tiếng Anh khi người dùng yêu cầu soạn bài báo khoa học (paper/journal) quốc tế chính thức.
   - Các thuật ngữ chuyên ngành chuẩn quốc tế (như ResNet-1D, Transformer-1D, Bourdet, PBU, IARF, WBS, Dual Porosity...) được giữ nguyên theo quy ước ngành dầu khí.

2. **Khung Nhận Xét & Ký Tên (Signature Invariant):**
   - KHÔNG tự ý chèn phần "Ý kiến nhận xét & duyệt của cán bộ hướng dẫn" hoặc khung bảng chữ ký của giáo viên ở cuối đề cương trừ khi người dùng cung cấp mẫu biểu hành chính cụ thể.
   - Tài liệu đề cương kết thúc tự nhiên ở phần "Danh mục tài liệu tham khảo" hoặc "Dự kiến kết quả/sản phẩm bàn giao".

3. **Thông Tin Hành Chính (Metadata Invariant):**
   - Tránh tự điền các placeholder giả định như `[Kính gửi Thầy]` hoặc `[Họ và tên Học viên / Sinh viên]`. Chỉ hiển thị các thông tin kỹ thuật khách quan (Chuyên ngành, Đơn vị phối hợp, Nguồn số liệu thực nghiệm, Hạ tầng tính toán phần cứng) trừ khi người dùng đã cung cấp tên cụ thể.

4. **Quy Chuẩn Xuất Tệp Excel Kiểm Thử Kỹ Sư (Excel Verification Export Invariant):**
   - Tệp Excel kiểm thử kỹ sư (`.xlsx`) CHỈ chứa dữ liệu thực nghiệm, các cột tính toán kỹ thuật và biểu đồ phân tích native (OpenPyXL ScatterChart).
   - Tuyệt đối KHÔNG chèn ghi chú lan man, văn bản giải thích hành chính ngoài lề trong tệp Excel.
   - BẮT BUỘC ghi công thức tính toán Excel trực tiếp (native formula) vào từng ô tính toán trong TẤT CẢ các sheet (ví dụ: `=LOG10(...)`, `=B2/C2`, `=(F3-F2)/(D3-D2)`, `=0.35*B2+0.40*C2+0.25*D2`, `=IF(E2>=0.5, 1, 0)`, `=RANK(...)`...) để kỹ sư có thể xem xét, chỉnh sửa trực tiếp mà không cần phải nhập lại công thức vào Excel.
   - Thêm đầy đủ các cột dữ liệu kiểm chứng mở rộng (độ dốc log-log, đạo hàm thô rời rạc kiểm chứng, sai lệch phần trăm, xếp hạng xác suất, độ lệch phân tán giữa các mô hình).

5. **Quy Chuẩn Khử Nhiễu Thích Nghi & An Toàn Vật Lý (Adaptive Bourdet & Physics Sanitation Invariant):**
   - Tiền xử lý tự động làm sạch dữ liệu: lọc bỏ áp suất và thời gian âm/không hợp lệ, khử triệt để sensor dropouts/spikes, và bảo toàn tính đơn điệu vật lý (Monotonic Physical Regularization) để triệt tiêu hiện tượng đạo hàm âm phi vật lý.
   - Áp dụng giải thuật khử nhiễu thích nghi theo từng đoạn (Adaptive Local Smoothing Window Bourdet) với hệ số $L_i \in [0.15, 0.45]$ tự động điều chỉnh theo mức độ nhiễu cục bộ MAD.

6. **Quy Chuẩn Bản Đồ Chú Ý & Học Chủ Động (Attention Heatmap & Active Learning Invariant):**
   - Trích xuất và trực quan hóa bản đồ nhiệt chú ý (Attention Heatmaps) từ nhánh Transformer-1D trực tiếp lên đường cong đạo hàm Bourdet trên đồ thị Log-Log để chỉ rõ đoạn thời gian AI tập trung đưa ra quyết định.
   - Cung cấp cơ chế cho phép kỹ sư mỏ ghi đè nhãn (Manual Label Override) kèm vòng lặp học chủ động (Active Learning loop) fine-tune nhẹ cục bộ (Learning rate $10^{-5}$, 5 Epochs) và lưu vết tại `data/active_learning_feedback.json`.

7. **Quy Chuẩn Kiểm Chuẩn Thời Gian Chạy (Runtime Performance Benchmark Invariant):**
   - Định kỳ thực thi kiểm chuẩn thời gian chạy (`test_run_time`) để giám sát độ trễ (latency ms) và thông lượng tính toán của toàn bộ pipeline từ tiền xử lý, suy luận mạng nơ-ron đa tác tử, đến xuất báo cáo Excel/PDF.

8. **Quy Chuẩn Phân Luồng Thiết Kế & Nâng Cấp Giao Diện Đồ Họa (UI/UX Separation Invariant):**
   - Mọi đợt nâng cấp tính năng hoặc thiết kế lại giao diện PyQt6 BẮT BUỘC tuân thủ kiến trúc phân luồng 4 tầng (Luồng 1 Lõi AI/Vật lý, Luồng 2 Cầu nối/Worker/Hợp đồng Dữ liệu, Luồng 3 Design System/Theme `src/ui/theme.py`, Luồng 4 Views/Components `src/ui/`) được quy định chi tiết tại `docs/UI_DESIGN_FLOW_AND_SEPARATION.md`.
   - Không viết cứng mã màu hex rải rác bằng `setStyleSheet(...)` trong widget; mọi thay đổi backend chỉ mở rộng thêm khóa mới vào hợp đồng dữ liệu (additive-only) và không làm vỡ tên thuộc tính/Signal/Slot UI được kiểm thử trong `tests/`.


