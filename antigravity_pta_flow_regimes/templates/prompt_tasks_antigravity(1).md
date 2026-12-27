# Danh sách Prompt Tasks mẫu dành cho Google Antigravity

Dán lần lượt các prompt sau vào Google Antigravity để Agent thực thi từng module:

### Task 1: Thiết lập Generator Dữ liệu Mô phỏng
> "Agent hãy đọc tài liệu trong docs/02_mo_hinh_via_va_dao_ham_bourdet.md và hoàn thiện file scripts/simulate_bourdet.py để hỗ trợ cả 3 mô hình vỉa: Homogeneous, Dual Porosity (Warren-Root), và Closed Boundary. Viết hàm sinh batch 10.000 mẫu ngẫu nhiên và lưu thành file `synthetic_data.npz`."

### Task 2: Xây dựng Mô hình PyTorch 1D-CNN + Attention
> "Agent hãy tham khảo kiến trúc trong docs/03_kien_truc_deep_learning.md, tạo file `src/models.py` cài đặt mạng 1D-CNN kết hợp Self-Attention để nhận diện 6 chế độ dòng chảy (WBS, Linear, Bilinear, Radial, Dual-porosity dip, Boundary). Đảm bảo output có hỗ trợ Multi-label Classification."

### Task 3: Viết Pipeline Huấn luyện & Đánh giá
> "Agent hãy tạo file `src/train.py` thực hiện huấn luyện mô hình với Early Stopping, lưu checkpoint mô hình tốt nhất, và vẽ đồ thị Confusion Matrix cùng các đường cong ROC/AUC vào thư mục `reports/`."

### Task 4: Giải thích Mô hình bằng Grad-CAM
> "Agent hãy tạo module `src/explainability.py` tính toán độ quan trọng của từng mốc thời gian trên biểu đồ Bourdet đối với quyết định dự đoán chế độ dòng chảy của mạng nơ-ron."
