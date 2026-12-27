# 01. Tổng quan Đề tài & Mục tiêu Nghiên cứu

## Tên đề tài:
**Ứng dụng Deep Learning và Dữ liệu mô phỏng để tự động nhận diện chế độ dòng chảy trong phân tích áp suất chuyển tiếp**

## 1. Đặt vấn đề
Phân tích áp suất chuyển tiếp (Pressure Transient Analysis - PTA / Well Testing) là một trong những phương pháp quan trọng nhất trong kỹ nghệ mỏ dầu khí để:
- Xác định các thông số vỉa: độ thấm ($k$), áp suất ban đầu ($p_i$), trữ lượng thoát.
- Đánh giá mức độ tổn hại đáy giếng (Skin factor - $s$), bán kính hiệu dụng.
- Nhận diện cấu trúc hình học vỉa và các ranh giới địa chất (biên kín, đứt gãy, tầng chứa nước hoạt động).

Truyền thống, kỹ sư thử vỉa dựa vào biểu đồ chẩn đoán log-log Bourdet kết hợp kinh nghiệm chuyên gia để "nhận diện bằng mắt" các chế độ dòng chảy. Tuy nhiên:
- Dữ liệu thực tế thường bị nhiễu do dao động áp suất đáy giếng, hiện tượng phân tầng chất lưu trong cần khai thác.
- Quá trình đòi hỏi chuyên gia cấp cao và tốn thời gian khi xử lý hàng trăm giếng giám sát liên tục (Permanent Downhole Gauges - PDG).

## 2. Giải pháp Đề xuất
Tận dụng sức mạnh của Deep Learning kết hợp với dữ liệu mô phỏng giải tích (Analytical Forward Modeling):
1. **Dữ liệu tổng hợp (Synthetic Data):** Dùng các nghiệm giải tích phương trình khuếch tán áp suất (Laplace + Stehfest Algorithm) để sinh hàng chục ngàn mẫu đường cong chuẩn với đầy đủ kịch bản vỉa.
2. **Học sâu (Deep Learning):** Huấn luyện mô hình mạng nơ-ron nhận diện chính xác các khoảng thời gian tương ứng với từng chế độ dòng chảy.
3. **Thử nghiệm trên thực tế:** Kiểm thử trên dữ liệu mỏ thực tế để chứng minh tính khả thi.
