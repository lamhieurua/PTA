<div align="center">

[← Trang chủ README](../README.md) · [Review chính](project_review.md) · [Mô phỏng 3D động](simulation_3d.md) · [Kiến trúc](architecture.md) · [Kiểm định AI](ai_benchmarks.md) · [Bảo mật & dữ liệu](../SECURITY.md) · [Cấu hình máy](hardware_guide.md) · [Tải xuống](downloads.md) · **Các bản cập nhật**

# Trung Tâm Review Các Bản Cập Nhật

<sub>Danh mục toàn bộ phiên bản phát hành chính thức của <strong>PTA FlowRegime Studio</strong> kèm báo cáo đánh giá kỹ thuật riêng</sub>

</div>

---

## 1. Bảng chỉ mục các phiên bản

| Phiên bản | Ngày phát hành | Trạng thái | Hồ sơ review chi tiết | Điểm mới trọng tâm |
|---|---:|---|---|---|
| **`v4.3`** | `2026-12-28` | **Mới nhất** | **[`releases/v4.3_review.md`](../releases/v4.3_review.md)** | Huấn luyện lại 4 tác tử (`RTX 4060`), nâng cấp **`HierarchicalPTANet v5.1`**, bổ sung mạng trường 3D **`Reservoir3DSurrogateNet` (DeepONet)** (`field_3d_r2 = 0.8758`), `184/184` test, `129/129` Ed25519. |
| **`v4.2`** | `2026-12-27` | Ổn định trước | **[`releases/v4.2_review.md`](../releases/v4.2_review.md)** | Huấn luyện sạch tập `overlap = 0`, lõi vật lý biên địa chất đầy đủ, Engine 3D **Petrel × AutoCAD**, fallback CPU `v5`, chuẩn đặt tên gói `_v<X.Y>.zip`, `183/183` test, `127/127` Ed25519. |

---

## 2. So sánh nhanh giữa các phiên bản

| Chỉ tiêu | `v4.1` baseline | `v4.2` | `v4.3` *(Mới nhất)* |
|---|---:|---:|---:|
| **`4-Agent Entropy` trước cổng (`raw th=0.50`)** | — | `80.81%` | **`81.01%`** |
| **`Fixed 4-Agent Prior` (`raw th=0.50`)** | — | `80.81%` | **`81.55%`** |
| **Vận hành sau cổng (`FM` / `Macro-F1` / `Brier`)** | `42.37%` / `80.14%` / `0.07169` | **`71.29%`** / `90.58%` / `0.02899` | `70.02%` / **`90.62%`** / **`0.02792`** |
| **`real_field` Jaccard (`n = 19`)** | `64.04%` | `83.33%` | **`84.21%`** |
| **Mạng phân cấp** | `v5` | `v5` (`Boundary 89.26%`, `Res Macro-F1 36.06%`) | **`v5.1`** (`Boundary 84.10%`, **`Res Macro-F1 40.53%`**) |
| **Mô hình AI trường 3D (DeepONet)** | Chưa có | Chưa có | **`field_3d_r2 = 0.8758`**, **`flux_3d_r2 = 0.6513`** |
| **`pytest` / Chữ ký `Ed25519`** | — | `183/183` · `127/127` | **`184/184`** · **`129/129`** |

---

## 3. Lịch sử thay đổi đầy đủ

Xem nhật ký cô đọng theo mốc thời gian tại **[CHANGELOG.md](../CHANGELOG.md)**.

---

<div align="center">

[← Tải xuống](downloads.md) · [Quay lại Trang chủ README →](../README.md)

</div>
