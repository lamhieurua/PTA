<div align="center">

[← Trang chủ README](../README.md) · [Review chính](project_review.md) · **Mô phỏng 3D động** · [Kiến trúc](architecture.md) · [Kiểm định AI](ai_benchmarks.md) · [Bảo mật & dữ liệu](../SECURITY.md) · [Cấu hình máy](hardware_guide.md) · [Tải xuống](downloads.md) · [Các bản cập nhật](releases_index.md)

# Mô Phỏng Vật Lý Đồng Bộ 2D Log-Log × 3D Reservoir

<sub>Engine mô hình hóa vỉa 3D cấp workstation <strong>Petrel × AutoCAD</strong> kết hợp mô hình trường áp suất DeepONet (<code>Reservoir3DSurrogateNet</code>)</sub>

</div>

---

## 1. Hình động giải tích thực — Sóng áp suất phản xạ tại đứt gãy chắn kín

<div align="center">
<img src="../assets/pta_3d_pressure_wave.gif" alt="Mô phỏng đồng bộ sóng lan truyền áp suất 3D và đạo hàm Bourdet 2D" width="100%" />
</div>

### Giải thích hiện tượng vật lý hiển thị trong hình động

Mô phỏng trên sử dụng **nghiệm giếng ảnh chính xác (`method of images`)** cho bài toán giếng đứng gần **1 đứt gãy chắn kín (`Sealing Fault`)** cách giếng $L_1 = 350\text{ ft}$ ($q = 1000\text{ STB/D}$, $B = 1.2$, $\mu = 1.0\text{ cp}$, $kh = 1200\text{ mD}\cdot\text{ft}$, $S = 2.5$, $C = 0.015\text{ bbl/psi}$):

| Giai đoạn thời gian | Dấu hiệu trên đồ thị Log-Log Bourdet | Hiện tượng trong trường áp suất 3D |
|---|---|---|
| **Pha sớm** ($t < 0.25\text{ h}$) | **WBS** — $\Delta p$ và $\Delta p'$ trùng nhau, độ dốc **$m \approx +1.0$** | Áp suất sụt giảm cục bộ ngay xung quanh thành giếng; phần lớn lưu lượng đến từ chất lưu tích trữ trong lòng giếng. |
| **Pha giữa** ($0.25 \le t < 12\text{ h}$) | **IARF** — $\Delta p'$ đi ngang ổn định quanh $\Delta p'_{\text{IARF}} = \frac{70.6\,qB\mu}{kh} \approx 70.6\text{ psi}$ ($m \approx 0$) | Sóng áp suất lan truyền hướng tâm gần như đối xứng trước khi chạm mặt chắn địa chất. |
| **Pha muộn** ($t \ge 12\text{ h}$) | **Single Sealing Fault** — $\Delta p'$ tăng gấp **2 lần** ($\approx 141.2\text{ psi}$) | Sóng áp suất chạm mặt đứt gãy tại $x = L_1 = 350\text{ ft}$, **bị phản xạ ngược lại** làm vùng gần mặt đứt gãy sụt áp mạnh hơn phía đối diện. |

---

## 2. Kiến trúc Engine 3D Petrel × AutoCAD (`core/modeling3d/`)

| Thành phần | Mô-đun mã nguồn | Chức năng chi tiết |
|---|---|---|
| **Bộ sinh lưới địa chất mịn** | `core/modeling3d/mesh_builder.py` | Lưới **Corner-Point** có cấu trúc (`120×120×24` **High** / `200×200×40` **Ultra Workstation**), làm mịn cục bộ logarit **`sinh` LGR** quanh giếng & cánh khe nứt, tùy chọn lưới **PEBI / Voronoi 2.5D**, mô phỏng địa tầng uốn nếp & độ dịch chuyển đứng qua đứt gãy (`fault throw`). |
| **Shader GLSL không răng cưa** | `core/modeling3d/glsl_shaders.py` | Đích kép **`OpenGL 4.1 Core` (`#version 410 core`)** và **`WebGL2` (`#version 300 es`)** dùng `fwidth()` vẽ đường lưới quad/PEBI sắc nét mọi mức zoom; 4 chế độ hiển thị (`Shaded + Fine Mesh`, `Smooth Contoured`, `AutoCAD Blueprint Wireframe`, `X-Ray Matrix`) và 6 bảng màu Petrel. |
| **Trường áp suất, Iso-Surface & Streamlines** | `core/modeling3d/transient_3d_physics.py` | Tính trường áp suất 4D $P(x, y, z, t)$ trên $t \in [10^{-3}, 10^4]\text{ h}$, chiết xuất mặt đẳng áp **Marching-Tetrahedra** (`10/30/60/85%` $\Delta P_{\max}$) và dò **đường dòng chảy 3D RK2** tự uốn cong tránh đứt gãy kín. |
| **Mạng toán tử DeepONet 3D** | `core/models/reservoir_3d_surrogate_net.py` | Dự đoán trực tiếp 14 tham số hình học + trường chênh áp `p_D` + thông lượng Darcy `|v_D|`; **3 chế độ giải** trên giao diện (`Hybrid`, `AI Neural 3D Field`, `Analytical Image-Well Exact`). |
| **Studio WebGL2 & Giao diện CAD** | `core/modeling3d/webgl2_studio_template.py`, `src/ui/reservoir_3d_viewer.py` | **3D ViewCube**, chuyển Perspective/Ortho, **UCS Triad**, **cây lớp Petrel 10 tầng** kèm trượt độ mờ, cắt mặt `I / J / K` & mặt cắt xoay tùy ý, **4-Pane CAD Quad View** và thước đo 3D **bất biến theo hệ số phóng đại `Z-Scale`**. |

---

## 3. Thư viện biên địa chất 3D hỗ trợ

- **Hình học miền vỉa tự động khớp kết quả PTA:**
  - Hình trụ / tròn (`Infinite`, `Closed Circular`, `Circular Constant Pressure`).
  - Khối chữ nhật (`Closed Rectangular`).
  - Dải kênh song song (`2 Parallel Sealing Faults / Channel`, `U-Shaped 3 Faults`).
  - Góc nêm (`2 Intersecting Sealing Faults` với góc $\theta$ bất kỳ: `90°`, `60°`, `45°`, `30°`...).
  - Mặt phẳng cắt bất đối xứng (`1 Sealing Fault`, `Linear Constant Pressure`).
- **Đối tượng dưới lòng đất chi tiết:** Giếng đứng / nghiêng / ngang / khoan mở một phần kèm vầng `skin`, khe nứt thủy lực hai cánh (`ICVF / FCVF / UFVF`), mạng khe nứt tự nhiên **`DFN`** (khi phát hiện `Dual_Porosity`), mặt đứt gãy chắn kín (có sọc địa chất & kích thước $L_1, L_2, \theta$), biên đẳng áp có gợn sóng động lực học, và vỏ cầu `composite` tại $r_c$.

---

## 4. Định dạng xuất 3D & Kết quả kiểm chứng phần cứng

- **Định dạng xuất hỗ trợ:** **`4K PNG` (`3840×2160`)**, **`.GLB`** (nhị phân glTF 2.0), **`.OBJ`** (quad mesh), **`.gltf`** và **HTML5 WebGL2** độc lập.
- **Kết quả kiểm chứng `RTX 4060` (`120×120×24`, `241.920` đỉnh mặt ngoài):**
  - Ảnh `4K PNG`: `1.217.921` bytes | `.GLB`: `10.645.680` bytes | `.OBJ`: `7.575.866` bytes | HTML5 WebGL2: `1.081.883` bytes.
  - Độ bất biến thước đo CAD (`Z-Scale 1x` vs `10x`): `502.494 ft`, góc nghiêng `5.71°` (sai lệch `< 10⁻⁶`).
- **Kết quả kiểm chứng phòng sạch CPU (`Core Portable v4.3`, `offscreen`):** Chuyển đổi thành công cả 3 chế độ `Hybrid / AI Neural 3D Field / Analytical`, xuất `.png` (`238.939` bytes), `.glb` (`1.825.964` bytes), `.obj` (`1.275.741` bytes).

---

<div align="center">

[← Review chính](project_review.md) · **Tiếp theo:** [Kiến trúc hệ thống →](architecture.md)

</div>
