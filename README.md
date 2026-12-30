# PTA FlowRegime Studio

> **Nền tảng phân tích thử vỉa áp suất (`Pressure Transient Analysis — PTA`) đa tác tử** kết hợp lõi vật lý giải tích, hội đồng 4 mạng học sâu (`SE-ResNet-1D`, `Transformer-1D`, `Bi-Mamba-1D`, `Wavelet-KAN-1D`), mạng phân cấp **`HierarchicalPTANet v5.1`**, mô hình trường áp suất 3D **`Reservoir3DSurrogateNet` (DeepONet)**, Engine mô hình hóa vỉa 3D **Petrel × AutoCAD**, báo cáo Excel công thức gốc 4 sheet / PDF và tùy chọn trợ lý ngoại tuyến **`Gemma 4 26B A4B`**.

- **Phiên bản mới nhất:** **`v4.3`** (`2026-12-28`)
- **Đánh giá chi tiết bản mới nhất:** **[releases/v4.3_review.md](releases/v4.3_review.md)**
- **Bản quyền & chữ ký số:** `Copyright (c) 2026 BabyLeeSiniuchi. All Rights Reserved.` (`Ed25519`, `BLS-209A-FE83-B5FB-F19E`)
- **Ghi chú minh bạch dữ liệu:** Các số liệu dưới đây đo trên tập kiểm thử mù khóa cứng `locked_blind_test` (`n = 1.501`, `overlap = 0`); dữ liệu đối chứng phần mềm thương mại `KAPPA Saphir` hiện ở trạng thái `PENDING_USER_EXTERNAL_DATA`.

---

## Tải xuống nhanh (`v4.3`)

| Gói cài đặt | Phiên bản | Tên tệp | Dung lượng | Liên kết Google Drive | SHA-256 |
|---|---:|---|---:|---|---|
| **Core Portable** *(nhẹ, khuyên dùng máy thường, không kèm `llm_engine/`)* | `v4.3` | `PTA_FlowRegime_Studio_Core_Portable_v4.3.zip` | `296.2 MB` | [Mở Drive](https://drive.google.com/open?id=1kH34ahMiB7-SXF9y6SwyssxL2w9vy3A7) · [Tải trực tiếp](https://drive.google.com/uc?export=download&id=1kH34ahMiB7-SXF9y6SwyssxL2w9vy3A7) | `984dcd6fcf1b56f1a0bcc7f0c75f4c6c43e66184bcddea2b73ce3a53c4a892a1` |
| **Offline Installer** *(đầy đủ kèm `Gemma 4 26B A4B` + CUDA DLLs + `data/raw/`)* | `v4.3` | `PTA_FlowRegime_Studio_Offline_Installer_v4.3.zip` | `18.78 GB` | [Mở Drive](https://drive.google.com/open?id=1T9hn2aIPNPUwAgvJjGs-ywvDKKcD6HG-) · [Tải trực tiếp](https://drive.google.com/uc?export=download&id=1T9hn2aIPNPUwAgvJjGs-ywvDKKcD6HG-) | `da75054cc6f792422f414247918bf821cca4d30dfc8665ab5fb78f2fbabec5b8` |

> **Lưu ý khi tải bản `Offline Installer` (`18.78 GB`):** Do tệp vượt giới hạn quét tự động của Google Drive, trình duyệt sẽ hiện cảnh báo *"Google Drive không thể quét tệp này để tìm vi-rút"*. Hãy bấm **"Vẫn tải xuống" (`Download anyway`)** để tiếp tục tải tệp.

---

## Tổng quan kiến trúc hệ thống

```mermaid
flowchart LR
    A["Dữ liệu thử vỉa (CSV/TXT/XLSX/LAS)"] --> B["Tiền xử lý & Bourdet thích nghi (L ∈ [0.15, 0.45])"]
    B --> C["Hội đồng 4 tác tử AI + Shannon Entropy"]
    B --> D["HierarchicalPTANet v5.1 (Giếng / Vỉa / Biên)"]
    B --> E["Lõi giải tích PTA & Giải chập Von Schroeter"]
    C --> F["Cổng vật lý & Tác tử Thẩm định Kỹ thuật"]
    D --> G["Reservoir3DSurrogateNet (DeepONet 3D)"]
    E --> G
    G --> H["Engine 3D Petrel × AutoCAD (OpenGL 4.1 / WebGL2)"]
    F --> I["Excel công thức gốc 4 sheet / PDF / Gemma 4 Offline"]
```

### Các trụ cột công nghệ chính

| Phân hệ | Mô tả kỹ thuật nổi bật |
|---|---|
| **Hội đồng 4 mạng học sâu** | `SE-ResNet-1D`, `Cross-Attention Transformer-1D` (kèm `Attention Heatmap`), `Bi-Mamba-1D` (Kogge–Stone song song) và `Wavelet-KAN-1D` (Mexican Hat + Morlet), điều phối động bằng **Shannon Entropy** & `Temperature Scaling`. |
| **Lõi vật lý PTA giải tích** | Bảo toàn cả kênh `raw` ($\Delta p' \le 0$ / tách pha Fair 1981) và `processed`; hỗ trợ `Field (70.6 / 162.6)`, `SI`, `Petrobras_Metric (9.517)`; đầy đủ mô hình khe nứt (`ICVF/FCVF/UFVF`), hai độ xốp (`matrix → fracture`), đứt gãy đơn/giao nhau/kênh dẫn/chữ U, vỉa kín, biên đẳng áp và giải chập đa lưu lượng Von Schroeter. |
| **Nhận diện phân cấp & 3D AI** | `HierarchicalPTANet v5.1` (pyramid pooling 4 vùng thời gian) và **`Reservoir3DSurrogateNet` (DeepONet)** dự đoán trực tiếp trường áp suất `p_D` + thông lượng Darcy `|v_D|`; chạy mượt cả GPU CUDA lẫn **fallback CPU an toàn**. |
| **Engine 3D Petrel × AutoCAD** | Lưới Corner-Point mịn (`120×120×24` / Ultra `200×200×40`), LGR `sinh`, PEBI/Voronoi, shader `fwidth()` không răng cưa, đường dòng chảy RK2, mặt đẳng áp 3D, ViewCube, 4-Pane Quad View, thước đo CAD bất biến theo Z-Scale, xuất `4K PNG` / `.GLB` / `.OBJ` / HTML5 WebGL2. |
| **Báo cáo & Kiểm chứng kỹ sư** | Xuất tệp Excel 4 sheet **chứa công thức gốc (`native formula`)** + biểu đồ `ScatterChart` (sai lệch App vs Excel **`0.0`**), báo cáo PDF chuyên sâu và phân tích điểm nút `IPR–VLP`. |
| **Trợ lý ngoại tuyến tùy chọn** | Tích hợp `Gemma 4 26B A4B` (`llama-server.exe`) ở dạng plugin rời trong bản `Offline Installer`; bản `Core Portable` tự động ẩn khung LLM gọn gàng mà không phát sinh lỗi. |

---

## Tổng hợp kết quả kiểm định hiện hành (`v4.3`)

*(Chi tiết từng bảng lớp, phân rã lỗi và `ONNX` xem tại [releases/v4.3_review.md](releases/v4.3_review.md).)*

| Nhóm đánh giá | Chỉ tiêu nổi bật (`locked_blind_test`, `n = 1.501`, `overlap = 0`) | Kết quả `v4.3` |
|---|---|---|
| **4 mạng đơn lẻ** (`raw th=0.50`) | `Transformer-1D` / `SE-ResNet-1D` / `Bi-Mamba-1D` / `Wavelet-KAN-1D` | **`79.01%`** / **`78.95%`** / **`78.35%`** / `75.15%` |
| **Hội đồng 4 tác tử (trước cổng)** | `4-Agent Entropy` (`raw th=0.50`) | Full Match **`81.01%`**, Jaccard **`93.73%`**, Macro-F1 **`93.59%`** |
| **Cấu hình vận hành (sau cổng)** | `4-Agent Entropy + v4_calibration.json + Physics Gate` | Full Match **`70.02%`**, Jaccard **`89.08%`**, Macro-F1 **`90.62%`**, Brier **`0.02792`** |
| **Thực địa (`real_field`, `n = 19`)** | Tập con đo thực tế đã kiểm toán | Full Match **`57.89%`**, Jaccard **`84.21%`** |
| **Sai số năng suất dẫn `k·h`** | Nhóm `Petrobras Metric` (`n = 483`) | Trung vị **`3.914%`** (trung bình giảm `83.828% → 31.748%`) |
| **`HierarchicalPTANet v5.1`** | `n_test = 648` đường cong giải tích | `Boundary Acc = 84.10%` (`Macro-F1 84.15%`), `Reservoir Macro-F1 = 40.53%` |
| **`Reservoir3DSurrogateNet`** | `n_test = 648` cảnh / `41.472` điểm 3D | **`field_3d_r2 = 0.8758`**, **`flux_3d_r2 = 0.6513`** |
| **Kiểm thử & Chữ ký số** | `pytest tests/ -v` · `Ed25519 BabyLeeSiniuchi` | **`184 passed, 0 failed`** · **`VERIFIED 129 / 129` tệp** |
| **Phòng sạch & `ONNX`** | `Core Portable v4.3` CPU · `FP32` / `INT8` | `0` tệp cấm, Excel diff **`0.0`**, `FP32` **`100.0%`** cả 4 mạng |

---

## Đánh giá riêng theo từng phiên bản (Release Reviews)

| Phiên bản | Ngày phát hành | Đánh giá chi tiết | Tóm tắt trọng tâm |
|---|---:|---|---|
| **`v4.3`** *(Mới nhất)* | `2026-12-28` | **[Xem `v4.3_review.md`](releases/v4.3_review.md)** | Huấn luyện lại 4 tác tử (`RTX 4060`), nâng cấp `HierarchicalPTANet v5.1`, bổ sung mạng trường 3D `Reservoir3DSurrogateNet` (DeepONet), `184/184` test, chữ ký `129/129`. |
| **`v4.2`** | `2026-12-27` | **[Xem `v4.2_review.md`](releases/v4.2_review.md)** | Huấn luyện sạch tập `overlap = 0`, lõi vật lý biên địa chất đầy đủ, Engine 3D Petrel × AutoCAD, fallback CPU `v5`, quy chuẩn đặt tên `_v<X.Y>.zip`. |

Xem toàn bộ lịch sử thay đổi tại **[CHANGELOG.md](CHANGELOG.md)**.

---

## Hướng dẫn cài đặt & chạy nhanh

1. Tải **Core Portable `v4.3`** (máy văn phòng/laptop phổ thông) hoặc **Offline Installer `v4.3`** (khi cần trợ lý AI ngoại tuyến `Gemma 4`).
2. Giải nén vào thư mục ngắn không dấu (ví dụ `D:\PTA_Studio\`).
3. Chạy `Setup.exe` để cài đặt hoặc mở trực tiếp `PTA_FlowRegime_Studio.exe` / `Run_Portable.bat`.
4. (Khuyến nghị) Đối chiếu mã băm SHA-256 trên PowerShell:
   ```powershell
   Get-FileHash .\PTA_FlowRegime_Studio_Core_Portable_v4.3.zip -Algorithm SHA256
   ```
   Khớp chính xác với giá trị **`984dcd6fcf1b56f1a0bcc7f0c75f4c6c43e66184bcddea2b73ce3a53c4a892a1`** (hoặc **`da75054cc6f792422f414247918bf821cca4d30dfc8665ab5fb78f2fbabec5b8`** cho bản `Offline Installer v4.3`).
