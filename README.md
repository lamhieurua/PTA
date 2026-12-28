# PTA FlowRegime Studio

Phần mềm phân tích thử vỉa áp suất (`Pressure Transient Analysis — PTA`) đa tác tử kết hợp lõi vật lý giải tích, 4 mạng học sâu (`SE-ResNet-1D`, `Transformer-1D`, `Bi-Mamba-1D`, `Wavelet-KAN-1D`), mạng phân cấp `HierarchicalPTANet v5.1`, mạng trường 3D `Reservoir3DSurrogateNet` (DeepONet), Engine mô hình hóa vỉa 3D **Petrel × AutoCAD**, xuất báo cáo Excel công thức gốc 4 sheet / PDF và tùy chọn trợ lý ngoại tuyến `Gemma 4 26B A4B`.

- **Phiên bản phát hành hiện tại:** **`v4.3`**
- **Bản quyền & chữ ký số:** `Copyright (c) 2026 BabyLeeSiniuchi. All Rights Reserved.` (`Ed25519`, `BLS-209A-FE83-B5FB-F19E`)

---

## Bảng liên kết tải xuống (`v4.3`)

| Gói cài đặt | Phiên bản | Tên tệp | Dung lượng | Liên kết Google Drive | SHA-256 |
|---|---:|---|---:|---|---|
| **Core Portable** *(khuyên dùng cho máy thường, không kèm `llm_engine/`)* | `v4.3` | `PTA_FlowRegime_Studio_Core_Portable_v4.3.zip` | `296.2 MB` | [Mở trên Drive](https://drive.google.com/open?id=1kH34ahMiB7-SXF9y6SwyssxL2w9vy3A7) · [Tải trực tiếp](https://drive.google.com/uc?export=download&id=1kH34ahMiB7-SXF9y6SwyssxL2w9vy3A7) | `984dcd6fcf1b56f1a0bcc7f0c75f4c6c43e66184bcddea2b73ce3a53c4a892a1` |
| **Offline Installer** *(đầy đủ kèm `Gemma 4 26B A4B` + CUDA DLLs + `data/raw/`)* | `v4.3` | `PTA_FlowRegime_Studio_Offline_Installer_v4.3.zip` | `18.78 GB` | [Mở trên Drive](https://drive.google.com/open?id=1T9hn2aIPNPUwAgvJjGs-ywvDKKcD6HG-) · [Tải trực tiếp](https://drive.google.com/uc?export=download&id=1T9hn2aIPNPUwAgvJjGs-ywvDKKcD6HG-) | `da75054cc6f792422f414247918bf821cca4d30dfc8665ab5fb78f2fbabec5b8` |

> **Lưu ý khi tải bản `Offline Installer` (`18.78 GB`):** Do tệp vượt giới hạn quét tự động của Google Drive, trình duyệt sẽ hiện cảnh báo *"Google Drive không thể quét tệp này để tìm vi-rút"*. Hãy bấm **"Vẫn tải xuống" (`Download anyway`)** để tiếp tục tải tệp.

---

## Điểm nổi bật của phiên bản `v4.3`

- **Hội đồng 4 tác tử học sâu huấn luyện cục bộ trên tập sạch (`RTX 4060`, `overlap = 0`, `Gemma 4` giữ nguyên):**
  - Trước cổng vật lý (`4-Agent Entropy`, `raw th=0.50`, `locked_blind_test`, `n = 1.501`): Full Match **`81.01%`**, Jaccard **`93.73%`**, Macro-F1 **`93.59%`**, Brier **`0.02131`**, ECE **`0.00408`**.
  - Cấu hình vận hành sau cổng vật lý (`4-Agent Entropy + v4_calibration.json + Physics Gate`): Full Match **`70.02%`**, Jaccard **`89.08%`**, Macro-F1 **`90.62%`**, Micro-F1 **`94.26%`**, Brier **`0.02792`**, ECE **`0.01627`**.
  - Nhóm thực địa `real_field` (`n = 19`): Full Match **`57.89%`**, Jaccard **`84.21%`**.
- **Mạng phân cấp `HierarchicalPTANet v5.1`:** Nâng cấp pyramid pooling đa tỷ lệ; `Boundary Acc = 84.10%` (`Macro-F1 = 84.15%`), `Reservoir Macro-F1 = 40.53%`, kèm fallback CPU an toàn.
- **Mô hình 3D `Reservoir3DSurrogateNet` (DeepONet) & Engine Petrel × AutoCAD:** Dự đoán trường áp suất 3D `field_3d_r2 = 0.8758`, thông lượng `flux_3d_r2 = 0.6513`; bổ sung 3 chế độ giải `Hybrid / AI Neural 3D Field / Analytical Image-Well Exact`, lưới mịn LGR/PEBI, đường dòng chảy RK2, mặt đẳng áp 3D, ViewCube, 4-Pane Quad View và xuất `4K PNG` / `.GLB` / `.OBJ` / HTML5 WebGL2.
- **Kiểm định chất lượng:** `184 passed, 0 failed`, `ONNX FP32` đồng thuận `100.0%` cả 4 mạng (`INT8` `100.0%` trên 3 mạng & `98.44%` trên `SE-ResNet-1D`), chữ ký số Ed25519 `129 / 129` tệp nguyên vẹn, sai lệch Excel gốc vs App `0.0`.

---

## Hướng dẫn chạy nhanh

1. Tải **Core Portable `v4.3`** (hoặc **Offline Installer `v4.3`** nếu cần trợ lý AI ngoại tuyến `Gemma 4`).
2. Giải nén vào thư mục ngắn không dấu (ví dụ `D:\PTA_Studio\`).
3. Chạy `Setup.exe` để cài đặt hoặc mở trực tiếp `PTA_FlowRegime_Studio.exe` / `Run_Portable.bat`.
4. (Tùy chọn) Kiểm tra mã băm bằng PowerShell:
   ```powershell
   Get-FileHash .\PTA_FlowRegime_Studio_Core_Portable_v4.3.zip -Algorithm SHA256
   ```

Xem lịch sử thay đổi chi tiết tại [CHANGELOG.md](CHANGELOG.md).
