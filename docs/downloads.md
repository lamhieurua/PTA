<div align="center">

[← Trang chủ README](../README.md) · [Review chính](project_review.md) · [Mô phỏng 3D động](simulation_3d.md) · [Kiến trúc](architecture.md) · [Kiểm định AI](ai_benchmarks.md) · [Bảo mật & dữ liệu](../SECURITY.md) · [Cấu hình máy](hardware_guide.md) · **Tải xuống** · [Các bản cập nhật](releases_index.md)

# Tải Xuống & Hướng Dẫn Cài Đặt (`v4.3`)

<sub>Tất cả các gói cài đặt đều được ký số mật mã <strong>Ed25519</strong> bởi <code>BabyLeeSiniuchi</code> (<code>BLS-209A-FE83-B5FB-F19E</code>)</sub>

</div>

---

## 1. Bảng tải xuống phiên bản mới nhất (`v4.3`)

| Gói cài đặt | Phiên bản | Tên tệp | Số tệp | Dung lượng | Liên kết Google Drive | SHA-256 |
|---|---:|---|---:|---:|---|---|
| **Core Portable** *(nhẹ, khuyên dùng máy thường, không kèm `llm_engine/`)* | `v4.3` | `PTA_FlowRegime_Studio_Core_Portable_v4.3.zip` | `371` | `296.2 MB` | [Mở Drive](https://drive.google.com/open?id=1kH34ahMiB7-SXF9y6SwyssxL2w9vy3A7) · [Tải trực tiếp](https://drive.google.com/uc?export=download&id=1kH34ahMiB7-SXF9y6SwyssxL2w9vy3A7) | `984dcd6fcf1b56f1a0bcc7f0c75f4c6c43e66184bcddea2b73ce3a53c4a892a1` |
| **Offline Installer** *(đầy đủ kèm `Gemma 4 26B A4B` + CUDA DLLs + `data/raw/`)* | `v4.3` | `PTA_FlowRegime_Studio_Offline_Installer_v4.3.zip` | `1.419` | `18.78 GB` | [Mở Drive](https://drive.google.com/open?id=1T9hn2aIPNPUwAgvJjGs-ywvDKKcD6HG-) · [Tải trực tiếp](https://drive.google.com/uc?export=download&id=1T9hn2aIPNPUwAgvJjGs-ywvDKKcD6HG-) | `da75054cc6f792422f414247918bf821cca4d30dfc8665ab5fb78f2fbabec5b8` |

> **Lưu ý khi tải bản `Offline Installer` (`18.78 GB`):** Do tệp vượt giới hạn quét tự động của Google Drive, trình duyệt sẽ hiện cảnh báo *"Google Drive không thể quét tệp này để tìm vi-rút"*. Hãy bấm **"Vẫn tải xuống" (`Download anyway`)** để tiếp tục tải tệp.

---

## 2. Hướng dẫn cài đặt từng bước

1. **Chọn đúng gói theo máy của bạn:** Xem [Hướng dẫn cấu hình máy](hardware_guide.md).
2. **Tải về và kiểm tra mã băm SHA-256 (khuyến nghị)** trên **PowerShell**:
   ```powershell
   # Cho Core Portable v4.3:
   Get-FileHash .\PTA_FlowRegime_Studio_Core_Portable_v4.3.zip -Algorithm SHA256
   # Khớp: 984DCD6FCF1B56F1A0BCC7F0C75F4C6C43E66184BCDDEA2B73CE3A53C4A892A1

   # Cho Offline Installer v4.3:
   Get-FileHash .\PTA_FlowRegime_Studio_Offline_Installer_v4.3.zip -Algorithm SHA256
   # Khớp: DA75054CC6F792422F414247918BF821CCA4D30DFC8665AB5FB78F2FBABEC5B8
   ```
3. **Giải nén vào thư mục ngắn không dấu trên SSD** (ví dụ `D:\PTA_Studio\`). Không chạy trực tiếp từ bên trong file `.zip`.
4. **Khởi chạy ứng dụng:**
   - Cách 1: Chạy **`Setup.exe`** để cài đặt đầy đủ vào máy.
   - Cách 2: Chạy trực tiếp **`PTA_FlowRegime_Studio.exe`** hoặc **`Run_Portable.bat`** (không cần cài đặt).
5. **Xác nhận huy hiệu bản quyền:** Góc trạng thái ứng dụng hiển thị **`🔐 © BabyLeeSiniuchi`** (`129 / 129` tệp nguyên vẹn).

---

## 3. Liên kết tải các phiên bản cũ hơn

| Phiên bản | Đánh giá & Liên kết tải lưu trữ |
|---|---|
| **`v4.2`** (`2026-12-27`) | Xem **[releases/v4.2_review.md](../releases/v4.2_review.md)** |

---

<div align="center">

[← Cấu hình máy](hardware_guide.md) · **Tiếp theo:** [Review các bản cập nhật →](releases_index.md)

</div>
