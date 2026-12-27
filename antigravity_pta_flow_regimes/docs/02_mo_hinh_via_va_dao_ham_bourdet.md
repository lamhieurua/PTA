# 02. Cơ sở Lý thuyết: Mô hình Vỉa và Đạo hàm Bourdet

## 1. Phương trình Khuếch tán Áp suất trong Môi trường Xốp
Phương trình vi phân mô tả dòng chảy đơn pha của chất lưu chịu nén yếu trong vỉa đồng nhất đẳng hướng:
$$\frac{\partial^2 p}{\partial r^2} + \frac{1}{r} \frac{\partial p}{\partial r} = \frac{\phi \mu c_t}{k} \frac{\partial p}{\partial t}$$

Trong hệ biến số không chiều:
$$r_D = \frac{r}{r_w}, \quad t_D = \frac{0.0002637 k t}{\phi \mu c_t r_w^2}, \quad p_D = \frac{k h \Delta p}{141.2 q B \mu}$$

## 2. Đạo hàm Bourdet (Bourdet Derivative)
Năm 1983, Dominique Bourdet giới thiệu phương pháp đạo hàm log-log:
$$p'_D = \frac{d p_D}{d \ln(t_D / C_D)} = t_D \frac{d p_D}{d t_D}$$

Ưu điểm vượt trội:
- Phóng đại các thay đổi nhỏ trong xu hướng áp suất.
- Biến các đường cong phức tạp thành các hình thái hình học đặc trưng (đường ngang, dốc 1:1, dốc 1:2, v.v.).

## 3. Bảng Phân loại Chế độ Dòng chảy (Flow Regime Signatures)

| Chế độ dòng chảy | Giai đoạn (Time Window) | Đặc trưng trên $\Delta p'$ | Ý nghĩa Vật lý |
| :--- | :--- | :--- | :--- |
| **Wellbore Storage (WBS)** | Early-time | Độ dốc $1:1$ | Dòng chất lưu dâng/hạ trong ống giếng |
| **Skin Effect** | Early-time | Đỉnh nhô lên sau đoạn WBS | Tổn hại hoặc nứt nẻ nhân tạo vùng cận đáy |
| **Linear Flow** | Early-mid | Độ dốc $1:2$ | Dòng chảy vào vết nứt thủy lực |
| **Bilinear Flow** | Early-mid | Độ dốc $1:4$ | Dòng đồng thời trong nứt nẻ và ma trận |
| **Radial Flow (IARF)** | Middle-time | Đường nằm ngang ($p'_D = 0.5$) | Dòng tỏa tròn vỉa vô hạn (tính được $k, s$) |
| **Dual Porosity dip** | Mid-time | Đoạn trũng chữ U hoặc V | Trao đổi chất lưu giữa ma trận và nứt nẻ |
| **Closed Boundary** | Late-time | Độ dốc $1:1$ vút lên | Sóng áp suất chạm toàn bộ biên kín |
| **Constant Pressure** | Late-time | Đạo hàm dốc thẳng xuống 0 | Tầng nạp nước hoặc mũ khí duy trì áp |
