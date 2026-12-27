# PTA FlowRegime Studio

Phần mềm phân tích thử vỉa áp suất (`Pressure Transient Analysis — PTA`) đa tác tử kết hợp lõi vật lý giải tích, 4 mạng học sâu (`SE-ResNet-1D`, `Transformer-1D`, `Bi-Mamba-1D`, `Wavelet-KAN-1D`), mạng phân cấp `HierarchicalPTANet v5`, Engine mô hình hóa vỉa 3D **Petrel × AutoCAD**, xuất báo cáo Excel công thức gốc 4 sheet / PDF và tùy chọn trợ lý ngoại tuyến `Gemma 4 26B A4B`.

- **Phiên bản phát hành hiện tại:** **`v4.2`**
- **Bản quyền & chữ ký số:** `Copyright (c) 2026 BabyLeeSiniuchi. All Rights Reserved.` (`Ed25519`, `BLS-209A-FE83-B5FB-F19E`)

---

## Bảng liên kết tải xuống (`v4.2`)

| Gói cài đặt | Phiên bản | Tên tệp | Dung lượng | Liên kết Google Drive | SHA-256 |
|---|---:|---|---:|---|---|
| **Core Portable** *(khuyên dùng cho máy thường, không kèm `llm_engine/`)* | `v4.2` | `PTA_FlowRegime_Studio_Core_Portable_v4.2.zip` | `281.8 MB` | [Mở trên Drive](https://drive.google.com/open?id=1UBn61LfeV0dNop6I6gtLfcHowzzyAmCC) · [Tải trực tiếp](https://drive.google.com/uc?export=download&id=1UBn61LfeV0dNop6I6gtLfcHowzzyAmCC) | `1300f023a4ba55b40ead2ff1518890f15168c8b0dc8e212e24a98674ea84240a` |
| **Offline Installer** *(đầy đủ kèm `Gemma 4 26B A4B` + CUDA DLLs + `data/raw/`)* | `v4.2` | `PTA_FlowRegime_Studio_Offline_Installer_v4.2.zip` | `18.77 GB` | [Mở trên Drive](https://drive.google.com/open?id=17tHlxMlK_dikl9rIJsDsSQzNebiaHlQ8) · [Tải trực tiếp](https://drive.google.com/uc?export=download&id=17tHlxMlK_dikl9rIJsDsSQzNebiaHlQ8) | `ceb57e2abdd7280a0b579fa5635748669f43cdc0a2e54256ff8131fdbcf7f589` |

> **Lưu ý khi tải bản `Offline Installer` (`18.77 GB`):** Do tệp vượt giới hạn quét tự động của Google Drive, trình duyệt sẽ hiện cảnh báo *"Google Drive không thể quét tệp này để tìm vi-rút"*. Hãy bấm **"Vẫn tải xuống" (`Download anyway`)** để tiếp tục tải tệp.

---

## Điểm nổi bật của phiên bản `v4.2`

- **Hội đồng 4 tác tử học sâu huấn luyện cục bộ trên tập sạch (`RTX 4060`, `overlap = 0`):**
  - Cấu hình vận hành (`4-Agent Entropy + v4_calibration.json + Physics Gate`, `locked_blind_test`, `n = 1.501`): Full Match **`71.29%`**, Jaccard **`89.23%`**, Macro-F1 **`90.58%`**, Micro-F1 **`94.30%`**, Brier **`0.02899`**, ECE **`0.01589`**.
  - Trước cổng vật lý (`raw th=0.50`): Full Match **`80.81%`**, Jaccard **`93.67%`**, Macro-F1 **`93.52%`**.
  - Nhóm thực địa `real_field` (`n = 19`): Full Match **`57.89%`**, Jaccard **`83.33%`**.
- **Mạng phân cấp `HierarchicalPTANet v5`:** Nhận diện biên địa chất đạt **`89.26%`**, đã tích hợp fallback CPU an toàn khi máy không có GPU CUDA.
- **Lõi vật lý giải tích & Engine 3D Petrel × AutoCAD:** Tự động phân tích đứt gãy, kênh dẫn, vỉa kín, biên đẳng áp, hai độ xốp, khe nứt thủy lực; hiển thị lưới mịn LGR/PEBI, đường dòng chảy RK2, mặt đẳng áp 3D, ViewCube, 4-Pane Quad View và xuất `4K PNG` / `.GLB` / `.OBJ` / HTML5 WebGL2.
- **Kiểm định chất lượng:** `183 passed, 0 failed`, `ONNX FP32/INT8` đồng thuận `100.0%` cả 4 mạng, chữ ký số Ed25519 `127 / 127` tệp nguyên vẹn, sai lệch Excel gốc vs App `1.11 × 10⁻¹⁶`.

---

## Hướng dẫn chạy nhanh

1. Tải **Core Portable `v4.2`** (hoặc **Offline Installer `v4.2`** nếu cần trợ lý AI ngoại tuyến `Gemma 4`).
2. Giải nén vào thư mục ngắn không dấu (ví dụ `D:\PTA_Studio\`).
3. Chạy `Setup.exe` để cài đặt hoặc mở trực tiếp `PTA_FlowRegime_Studio.exe` / `Run_Portable.bat`.
4. (Tùy chọn) Kiểm tra mã băm bằng PowerShell:
   ```powershell
   Get-FileHash .\PTA_FlowRegime_Studio_Core_Portable_v4.2.zip -Algorithm SHA256
   ```

Xem lịch sử thay đổi chi tiết tại [CHANGELOG.md](CHANGELOG.md).
