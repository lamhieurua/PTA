<div align="center">

<img src="assets/hero_banner.gif" alt="PTA FlowRegime Studio v4.3 — Multi-Agent AI, Physics-Informed PTA & DeepONet 3D" width="100%" />

**Nền tảng phân tích thử vỉa áp suất (`Pressure Transient Analysis — PTA`) đa tác tử kết hợp lõi vật lý giải tích, 4 mạng học sâu, mạng phân cấp `HierarchicalPTANet v5.1`, mô hình trường 3D `Reservoir3DSurrogateNet` (DeepONet), Engine mô hình hóa 3D Petrel × AutoCAD và tùy chọn trợ lý ngoại tuyến `Gemma 4 26B A4B`.**

**Phiên bản mới nhất:** `v4.3` (`2026-12-28`) · **Bản quyền:** `Copyright (c) 2026 BabyLeeSiniuchi` (`Ed25519: BLS-209A-FE83-B5FB-F19E`)

[Review chính](docs/project_review.md) · [Mô phỏng 3D động](docs/simulation_3d.md) · [Kiến trúc](docs/architecture.md) · [Kiểm định AI](docs/ai_benchmarks.md) · [Bảo mật & dữ liệu](SECURITY.md) · [Cấu hình máy](docs/hardware_guide.md) · [Tải xuống](docs/downloads.md) · [Review các bản cập nhật](docs/releases_index.md)

</div>

---

# PHẦN I — REVIEW CHÍNH CỦA DỰ ÁN

## Tổng quan & Giá trị cốt lõi

> Xem bài đánh giá tổng quan đầy đủ tại **[docs/project_review.md](docs/project_review.md)**.

**PTA FlowRegime Studio** được thiết kế cho kỹ sư mỏ dầu khí và nhóm nghiên cứu để tự động hóa trọn vẹn chu trình minh giải số liệu thử vỉa áp suất từ tệp thô (`.csv`, `.txt`, `.xlsx`, `.las`) đến kết luận địa chất – vỉa chứa, mô hình 3D tương tác và hồ sơ kiểm chứng có thể truy xuất từng công thức:

- **Tự động & minh bạch toán học:** Kết hợp mô hình học sâu với đạo hàm **Bourdet** thích nghi theo thời gian chồng chập $t_e$ và công thức giải tích chuẩn ngành (`Field 70.6 / 162.6`, `SI`, `Petrobras Metric 9.517`).
- **Kiểm định trung thực (Zero Fabrication):** Mọi số liệu công bố đều đo trên tập kiểm thử mù khóa cứng `locked_blind_test` (`n = 1.501`, chia nhóm cấp giếng/mô hình `overlap = 0` trên cả 5 khóa rò rỉ). Dữ liệu đối chứng phần mềm thương mại `KAPPA Saphir` được ghi nhận minh bạch ở trạng thái `PENDING_USER_EXTERNAL_DATA`.
- **Sẵn sàng mang đi trình diễn & làm việc offline:** Đóng gói thành 2 phiên bản di động (**Core Portable** gọn nhẹ chạy tốt cả trên CPU laptop phổ thông và **Offline Installer** đầy đủ kèm `Gemma 4 26B A4B`).

---

## 1. Mô phỏng vật lý đồng bộ 2D Log-Log × 3D Reservoir

> Xem chi tiết Engine 3D Petrel × AutoCAD tại **[docs/simulation_3d.md](docs/simulation_3d.md)**.

<div align="center">

<img src="assets/pta_3d_pressure_wave.gif" alt="Mô phỏng đồng bộ sóng lan truyền áp suất 3D và đường cong đạo hàm Bourdet 2D cho bài toán 1 đứt gãy chắn kín" width="100%" />

<sub><em>Hình động giải tích thực (phương pháp giếng ảnh — 1 đứt gãy chắn kín tại $L_1 = 350$ ft): theo dõi trực tiếp sóng suy giảm áp suất $P(x, y, t)$ lan truyền, phản xạ tại mặt đứt gãy và đồng bộ từng thời điểm với ba pha <strong>WBS (+1) → IARF (1×) → Sealing Fault (2×)</strong> trên đồ thị Log-Log Bourdet.</em></sub>

</div>

---

## 2. Kiến trúc hệ thống & 6 trụ cột kỹ thuật

> Xem kiến trúc chi tiết & công thức Shannon Entropy tại **[docs/architecture.md](docs/architecture.md)**.

```mermaid
flowchart LR
    A["Dữ liệu thử vỉa (CSV/TXT/XLSX/LAS)"] --> B["Tiền xử lý & Bourdet 2 kênh (raw / processed)"]
    B --> C["Hội đồng 4 tác tử AI + Shannon Entropy"]
    B --> D["HierarchicalPTANet v5.1 (Giếng / Vỉa / Biên)"]
    B --> E["Lõi giải tích PTA & Giải chập Von Schroeter"]
    C --> F["Cổng vật lý & Tác tử Thẩm định Kỹ thuật"]
    D --> G["Reservoir3DSurrogateNet (DeepONet 3D)"]
    E --> G
    G --> H["Engine 3D Petrel × AutoCAD (OpenGL 4.1 / WebGL2)"]
    F --> I["Excel công thức gốc 4 sheet / PDF / Gemma 4 Offline"]
```

| STT | Trụ cột kỹ thuật | Điểm nổi bật & Vai trò trong thực tế |
|---:|---|---|
| **1** | **Hội đồng 4 tác tử học sâu** | `SE-ResNet-1D`, `Cross-Attention Transformer-1D` (kèm bản đồ nhiệt `Attention Heatmap`), `Bi-Mamba-1D` (Kogge–Stone song song) và `Wavelet-KAN-1D` (Mexican Hat + Morlet). Trọng số động tính theo **Shannon Entropy** và hiệu chuẩn `Temperature Scaling` trên tập `val`. |
| **2** | **Lõi vật lý PTA giải tích & Bourdet 2 kênh** | Bảo toàn song song kênh `raw` (giữ nguyên $\Delta p' \le 0$ phát hiện tách pha Fair 1981) và kênh `processed`. Hỗ trợ khe nứt (`ICVF/FCVF/UFVF`), hai độ xốp (`matrix → fracture`), đứt gãy đơn / giao nhau / kênh dẫn song song / chữ U, vỉa kín, biên đẳng áp và giải chập đa lưu lượng Von Schroeter. |
| **3** | **Nhận diện phân cấp `HierarchicalPTANet v5.1`** | Kiến trúc `v5.1_multiscale_pyramid` (3 kênh đầu vào kèm đạo hàm nội bộ + pyramid pooling 4 vùng thời gian) dự đoán đồng thời loại giếng, mô hình vỉa và biên địa chất; hỗ trợ **fallback CPU an toàn** khi máy không có GPU CUDA. |
| **4** | **Trường áp suất 3D AI `Reservoir3DSurrogateNet`** | Mạng toán tử **DeepONet Branch–Trunk** dự đoán 14 tham số hình học không thứ nguyên + trường chênh áp `p_D(x, y, z, t)` + thông lượng Darcy `|v_D|`. Tích hợp 3 chế độ giải: **`Hybrid`** *(mặc định)*, **`AI Neural 3D Field`** và **`Analytical Image-Well Exact`**. |
| **5** | **Engine 3D Petrel × AutoCAD** | Lưới Corner-Point mịn (`120×120×24` / Ultra `200×200×40`), LGR `sinh`, chế độ PEBI/Voronoi, shader GLSL `fwidth()` không răng cưa (`OpenGL 4.1 Core` + `WebGL2`), mặt đẳng áp 3D, đường dòng chảy RK2, ViewCube, 4-Pane Quad View, thước đo CAD bất biến theo Z-Scale và xuất **`4K PNG` / `.GLB` / `.OBJ` / HTML5 WebGL2**. |
| **6** | **Báo cáo kỹ sư & Trợ lý AI ngoại tuyến** | Xuất tệp **Excel 4 sheet chứa công thức gốc (`native formula`)** + biểu đồ `ScatterChart` (độ lệch App vs Excel **`0.0`**), báo cáo PDF chuyên sâu và phân tích điểm nút `IPR–VLP`. Tích hợp tùy chọn **`Gemma 4 26B A4B`** (`llama-server.exe`) ở bản `Offline Installer`. |

---

## 3. Đánh giá kiểm định tổng thể (`locked_blind_test`, `n = 1.501`)

> Xem bảng Ablation, 8 chế độ dòng chảy & ONNX đầy đủ tại **[docs/ai_benchmarks.md](docs/ai_benchmarks.md)**.

<div align="center">

<img src="assets/benchmark_progression.gif" alt="Biểu đồ động tổng hợp hiệu năng kiểm thử mù v4.1 đến v4.3, 3D DeepONet và kiểm định chất lượng" width="100%" />

<sub><em>Biểu đồ động đối chiếu trực tiếp từ <code>artifacts/blind_test_results.json</code>, <code>artifacts/local_training_summary.json</code> và hồ sơ phát hành <code>v4.2</code>.</em></sub>

</div>

### Bảng tổng hợp ưu điểm & giới hạn khách quan của dự án

| Góc độ đánh giá | Nhận định chi tiết |
|---|---|
| **Độ chính xác hội đồng 4 tác tử** | Trước cổng vật lý (`raw th=0.50`), `4-Agent Entropy` đạt Full Match **`81.01%`**, Jaccard **`93.73%`**, Macro-F1 **`93.59%`**, Brier **`0.02131`**, ECE **`0.00408`** (tốt hơn từng mạng đơn lẻ từ `+2.00` đến `+5.86` điểm %). `Fixed 4-Agent Prior` đạt **`81.55%`**. |
| **Độ chính xác vận hành sau cổng vật lý** | `4-Agent Entropy + v4_calibration.json + Physics Gate` đạt Full Match **`70.02%`**, Jaccard **`89.08%`**, Macro-F1 **`90.62%`**, Brier **`0.02792`**, ECE **`0.01627`**. *(Khoảng cách `~11` điểm % so với trước cổng là chủ đề ưu tiên tinh chỉnh ở bản tiếp theo, đặc biệt ở `Constant_Pressure` và `WBS` nhóm số hóa.)* |
| **Năng lực thực địa & tính `k·h`** | Tập `real_field` (`n = 19`) đạt Jaccard **`84.21%`**. Sau khi chuẩn hóa hệ đơn vị Metric cho nhóm `Petrobras CENPES` (`n = 483`), sai số trung vị `k·h` giảm còn **`3.914%`** (trung bình giảm `83.828% → 31.748%`). |
| **Mô hình hóa 3D AI mới** | `Reservoir3DSurrogateNet` (DeepONet) đạt **`field_3d_r2 = 0.8758`** và **`flux_3d_r2 = 0.6513`** trên `41.472` điểm kiểm thử 3D ngoài mẫu (`n_test = 648` vỉa). |
| **Kiểm định kỹ thuật & bảo mật** | **`184 passed, 0 failed`** (`pytest`), **`ONNX FP32`** đồng thuận **`100.0%`** cả 4 mạng, chữ ký số **`Ed25519 BabyLeeSiniuchi`** xác thực **`129 / 129`** tệp, phòng sạch CPU `Core Portable` **`0` tệp cấm** và sai lệch Excel **`0.0`**. |
| **Giới hạn hiện tại (cần hoàn thiện thêm)** | Chưa có tệp xuất tham chiếu thương mại **`KAPPA Saphir`** độc lập (`PENDING_USER_EXTERNAL_DATA`); `Gemma 4 26B A4B` chưa fine-tune lại ở đợt `v4.3` (giữ bản sẵn có trong `Offline Installer`). |

---

## 4. Bảo mật & An toàn dữ liệu cá nhân

> Xem chính sách đầy đủ tại **[SECURITY.md](SECURITY.md)**.

| Nguyên tắc bảo vệ | Cơ chế thực thi đã kiểm chứng trong mã nguồn |
|---|---|
| **Offline-First & Không telemetry** | Xử lý 100% cục bộ trên máy người dùng; **không** gửi dữ liệu giếng, hội thoại hay hành vi sử dụng ra Internet (không cần tài khoản hay khóa API đám mây). |
| **Cô lập cổng nội bộ (`localhost`)** | Trợ lý `Gemma 4` (`llama-server.exe`) chỉ gọi **`127.0.0.1:8080`**; chế độ web (`app/app.py`) chỉ lắng nghe **`127.0.0.1:5000` (`debug=False`)**. Bản `Core Portable` không mở cổng máy chủ LLM nào. |
| **Không thu thập dữ liệu cá nhân** | Không lưu họ tên, email, mật khẩu, IP hay định danh thiết bị. Tệp thử vỉa (`.csv/.xlsx/.las`) và báo cáo xuất ra nằm hoàn toàn trên ổ đĩa của bạn. |
| **Chặn rò rỉ tệp nhạy cảm khi đóng gói** | Tự động loại bỏ `.private_keys/`, `*.key`, `*.pem`, `.env*`, `backups/`, `.git/` và tệp override `active_learning_feedback.json` (`Core Portable v4.3`: **`0` tệp cấm**). |
| **Chống giả mạo (`Ed25519 + SHA-256`)** | Toàn bộ **`129 / 129`** tệp mã nguồn & cấu hình ký bởi `BabyLeeSiniuchi` (`BLS-209A-FE83-B5FB-F19E`); mọi gói `.zip`/`.exe` đều kèm `.sha256.txt` và chữ ký rời `.babyleesiniuchi.sig.json`. |

> **Khuyến nghị khi dùng dữ liệu mỏ mật:** Chỉ tải gói cài đặt từ liên kết chính thức bên dưới, đối chiếu `SHA-256` trước khi chạy, bật mã hóa ổ đĩa (như BitLocker) và không đính kèm `data/` hay `data/active_learning_feedback.json` khi chia sẻ ứng dụng.

---

## 5. Lưu ý cấu hình máy khi chạy mô hình

> Xem hướng dẫn phần cứng & dung lượng `llm_engine/` đầy đủ tại **[docs/hardware_guide.md](docs/hardware_guide.md)**.

### 5.1. So sánh yêu cầu giữa 2 gói phát hành (`v4.3`)

| Hạng mục | **Core Portable** *(4 mạng PTA + `v5.1` + DeepONet 3D)* | **Offline Installer** *(thêm `Gemma 4 26B A4B` offline)* |
|---|---|---|
| **Hệ điều hành** | Windows 10 / 11 64-bit | Windows 10 / 11 64-bit |
| **CPU** | Tối thiểu 4 luồng (khuyến nghị 6+ nhân) | Khuyến nghị 6–16 nhân vật lý (khi chia tầng MoE lên CPU) |
| **RAM** | Tối thiểu **`8 GB`** · Khuyến nghị **`16 GB`** | Khuyến nghị **`24–32 GB`** *(tối ưu **`32 GB`** trên GPU 8 GB VRAM)* |
| **GPU / VRAM** | **Không bắt buộc** *(tự chạy CPU fallback)*; GPU NVIDIA CUDA `≥ 4 GB` tăng tốc suy luận & 3D | Khuyến nghị **NVIDIA RTX `≥ 8 GB VRAM`** *(đã kiểm thử trên `RTX 4060 8 GB`)* |
| **Ổ cứng trống** | Tối thiểu **`2 GB`** *(tải `296.2 MB` + giải nén & báo cáo)* | Khuyến nghị **SSD trống `≥ 45–50 GB`** *(tải `18.78 GB` + giải nén `~20+ GB`)* |
| **Hiển thị 3D** | `OpenGL 4.1 Core` (hoặc tự chuyển chế độ nền `QPainter` khi máy headless) | `OpenGL 4.1 Core` khuyến nghị cho chế độ **High / Ultra** (`200×200×40`) |

### 5.2. Cơ chế tự động chia tải GPU / CPU cho `Gemma 4 26B A4B` (`Offline Installer`)

Tổng dung lượng mô hình ngôn ngữ trong `llm_engine/` gồm: `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (**`16.22 GB`**), `mmproj-BF16.gguf` (**`1.14 GB`**) và adapter LoRA (**`0.93 GB`**). Khi khởi chạy, `recommend_gemma26b_offload()` (`src/utils/hardware.py`) tự chọn cấu hình tối ưu theo VRAM và RAM:

| Cấu hình VRAM / RAM phát hiện | Chế độ `llama-server` tự động | Ngữ cảnh (`-c`) | Trải nghiệm dự kiến |
|---|---|---:|---|
| **`VRAM ≥ 20 GB`** | Toàn bộ GPU (`-ngl 99 --n-cpu-moe 0 -fa on`) | `16.384` | Rất nhanh, gần như không tốn RAM hệ thống |
| **`VRAM 11.5–19.9 GB`** *(vd. RTX 3060 12 GB / 4070)* | Lai GPU + CPU (`--n-cpu-moe 12 -fa on`) | `16.384` | Nhanh, ổn định |
| **`VRAM 7.0–11.4 GB` & `RAM ≥ 24 GB`** *(vd. **`RTX 4060 8 GB + 32 GB RAM`**)* | Lai GPU + CPU (`--n-cpu-moe 21 -fa on`, KV `q8_0`) | `16.384` | Cấu hình mục tiêu ổn định *(tự tăng vùng trống VRAM cho ~`930 MB` LoRA)* |
| **`VRAM 3.5–6.9 GB`** | Lai nặng CPU (`--n-cpu-moe 28 -fa on`) | `8.192` | Chạy được, tốc độ trung bình – chậm |
| **`VRAM < 3.5 GB` hoặc không có GPU NVIDIA** | Fallback CPU hoàn toàn (`-ngl 0 -fa off`, tắt GPU `mmproj`) | `8.192` | Chậm đáng kể; **nên dùng `Core Portable`** nếu máy yếu |

### 5.3. Mẹo vận hành ổn định

- **Đóng bớt ứng dụng nặng RAM** (trình duyệt nhiều tab, phần mềm CAD/mô phỏng lớn) trước khi bật trợ lý `Gemma 4` trên máy `8 GB VRAM` hoặc `16–24 GB RAM`.
- **Không bắt buộc có GPU cho phân tích PTA:** Gói **`Core Portable v4.3`** đã vượt kiểm thử phòng sạch **chạy hoàn toàn trên CPU** (đủ 4 mạng AI, `HierarchicalPTANet v5.1`, `Reservoir3DSurrogateNet` DeepONet 3D, xuất Excel công thức gốc & 3D `.png/.glb/.obj`).
- **Tự động dự phòng tràn VRAM:** Nếu GPU gặp lỗi `CUDA / OOM` khi nạp `llama-server.exe`, ứng dụng tự động chuyển sang cấu hình CPU/VRAM thấp để tránh treo.
- **Nếu tự huấn luyện lại mô hình:** 4 mạng PTA, `HierarchicalPTANet v5.1` và `Reservoir3DSurrogateNet` huấn luyện cục bộ trên **`RTX 4060 8 GB`**; riêng fine-tune **`Gemma 4 26B A4B`** khuyến nghị chạy trên GPU đám mây (`A100 40GB/80GB` hoặc `L4`).
- **Đường dẫn giải nén:** Đặt thư mục ứng dụng ở đường dẫn ngắn không dấu (như `D:\PTA_Studio\`) trên ổ **SSD** để giảm thời gian nạp trọng số và mô hình `.gguf`.

---

## 6. Tải xuống & Cài đặt nhanh (`v4.3`)

> Xem hướng dẫn tải xuống, kiểm tra SHA-256 & cài đặt đầy đủ tại **[docs/downloads.md](docs/downloads.md)**.

| Gói cài đặt | Phiên bản | Tên tệp | Dung lượng | Liên kết Google Drive | SHA-256 |
|---|---:|---|---:|---|---|
| **Core Portable** *(nhẹ, khuyên dùng máy thường, không kèm `llm_engine/`)* | `v4.3` | `PTA_FlowRegime_Studio_Core_Portable_v4.3.zip` | `296.2 MB` | [Mở Drive](https://drive.google.com/open?id=1kH34ahMiB7-SXF9y6SwyssxL2w9vy3A7) · [Tải trực tiếp](https://drive.google.com/uc?export=download&id=1kH34ahMiB7-SXF9y6SwyssxL2w9vy3A7) | `984dcd6fcf1b56f1a0bcc7f0c75f4c6c43e66184bcddea2b73ce3a53c4a892a1` |
| **Offline Installer** *(đầy đủ kèm `Gemma 4 26B A4B` + CUDA DLLs + `data/raw/`)* | `v4.3` | `PTA_FlowRegime_Studio_Offline_Installer_v4.3.zip` | `18.78 GB` | [Mở Drive](https://drive.google.com/open?id=1T9hn2aIPNPUwAgvJjGs-ywvDKKcD6HG-) · [Tải trực tiếp](https://drive.google.com/uc?export=download&id=1T9hn2aIPNPUwAgvJjGs-ywvDKKcD6HG-) | `da75054cc6f792422f414247918bf821cca4d30dfc8665ab5fb78f2fbabec5b8` |

> **Lưu ý khi tải bản `Offline Installer` (`18.78 GB`):** Do tệp vượt giới hạn quét tự động của Google Drive, trình duyệt sẽ hiện cảnh báo *"Google Drive không thể quét tệp này để tìm vi-rút"*. Hãy bấm **"Vẫn tải xuống" (`Download anyway`)** để tiếp tục tải tệp.

1. Giải nén vào thư mục ngắn không dấu (ví dụ `D:\PTA_Studio\`).
2. Chạy `Setup.exe` để cài đặt hoặc mở trực tiếp `PTA_FlowRegime_Studio.exe` / `Run_Portable.bat`.
3. (Khuyến nghị) Kiểm tra toàn vẹn tệp tải về bằng PowerShell:
   ```powershell
   Get-FileHash .\PTA_FlowRegime_Studio_Core_Portable_v4.3.zip -Algorithm SHA256
   ```

---

# PHẦN II — REVIEW CÁC BẢN CẬP NHẬT

> Xem bảng so sánh & danh mục đầy đủ các phiên bản tại **[docs/releases_index.md](docs/releases_index.md)**.

| Phiên bản | Ngày phát hành | Trạng thái | Hồ sơ review chi tiết | Điểm mới cốt lõi |
|---|---:|---|---|---|
| **`v4.3`** | `2026-12-28` | **Mới nhất** | **[`releases/v4.3_review.md`](releases/v4.3_review.md)** | Huấn luyện lại 4 tác tử (`RTX 4060`), `HierarchicalPTANet v5.1`, mạng trường 3D `Reservoir3DSurrogateNet` (DeepONet), `184/184` test, `129/129` Ed25519. |
| **`v4.2`** | `2026-12-27` | Ổn định trước | **[`releases/v4.2_review.md`](releases/v4.2_review.md)** | Huấn luyện sạch `overlap = 0`, lõi vật lý biên địa chất đầy đủ, Engine 3D Petrel × AutoCAD, fallback CPU `v5`, chuẩn tên gói `_v<X.Y>.zip`. |

---

<details open>
<summary><strong>📌 Review bản cập nhật <code>v4.3</code> (2026-12-28) — Mới nhất</strong></summary>

<br/>

- **Tóm tắt nhanh:** Huấn luyện lại toàn bộ 4 mạng PTA trên `RTX 4060` (`Gemma 4` giữ nguyên), nâng cấp mạng phân cấp lên **`HierarchicalPTANet v5.1`** (`v5.1_multiscale_pyramid`), bổ sung mô hình trường 3D **`Reservoir3DSurrogateNet` (DeepONet)** và đóng gói lại đồng bộ cả 2 bản di động kèm chữ ký số `BabyLeeSiniuchi`.
- **Chỉ số nổi bật (`locked_blind_test`, `n = 1.501`):**
  - 3/4 mạng đơn lẻ tăng so với `v4.2`: `Transformer-1D` **`79.01%`** (`+0.80`), `SE-ResNet-1D` **`78.95%`** (`+0.54`), `Bi-Mamba-1D` **`78.35%`** (`+1.00`); `Wavelet-KAN-1D` `75.15%`.
  - Trước cổng vật lý (`4-Agent Entropy`, `raw th=0.50`): **`81.01%`** FM / **`93.73%`** Jaccard / **`93.59%`** Macro-F1; `Fixed 4-Agent Prior`: **`81.55%`**.
  - Sau cổng vật lý (vận hành): **`70.02%`** FM / **`89.08%`** Jaccard / **`90.62%`** Macro-F1 / Brier **`0.02792`**; `real_field` (`n = 19`) Jaccard tăng **`83.33% → 84.21%`**.
  - `HierarchicalPTANet v5.1` (`n_test = 648`): `Boundary Acc = 84.10%`, `Reservoir Macro-F1 = 40.53%`.
  - `Reservoir3DSurrogateNet` (`41.472` điểm 3D): **`field_3d_r2 = 0.8758`**, **`flux_3d_r2 = 0.6513`**, 3 chế độ `Hybrid / AI Neural 3D Field / Analytical Image-Well Exact`.
- **Đảm bảo chất lượng:** `pytest 184/184`, `Ed25519 129/129`, `ONNX FP32 100.0%` cả 4 mạng, clean-room CPU `excel_parity_max_abs_diff = 0.0`, xuất `.png / .glb / .obj` thành công.
- **Đọc toàn bộ phân tích & bảng từng lớp:** **[releases/v4.3_review.md →](releases/v4.3_review.md)**

</details>

<details>
<summary><strong>🗂️ Review bản cập nhật <code>v4.2</code> (2026-12-27)</strong></summary>

<br/>

- **Tóm tắt nhanh:** Chuẩn hóa toàn diện tập dữ liệu kiểm thử mù `overlap = 0`, huấn luyện sạch cục bộ trên `RTX 4060`, ra mắt lõi giải tích biên địa chất đầy đủ và **Engine mô hình hóa vỉa 3D Petrel × AutoCAD**.
- **Chỉ số nổi bật (`v4.1 → v4.2`, cấu hình vận hành):**
  - Full Match: `42.37%` → **`71.29%`** (`+28.92` điểm %) | Jaccard: `79.24%` → **`89.23%`** | Macro-F1: `80.14%` → **`90.58%`** | Brier: `0.07169` → **`0.02899`**.
  - `real_field` (`n = 19`): Full Match `10.53%` → **`57.89%`**, Jaccard `64.04%` → **`83.33%`**.
  - `HierarchicalPTANet v5`: `Boundary Acc = 89.26%`, bổ sung fallback CPU an toàn.
  - `pytest 183/183`, `Ed25519 127/127`, `ONNX FP32/INT8 100.0%` cả 4 mạng.
- **Đọc toàn bộ phân tích & liên kết tải `v4.2`:** **[releases/v4.2_review.md →](releases/v4.2_review.md)**

</details>

---

<div align="center">

Xem toàn bộ lịch sử thay đổi tại **[CHANGELOG.md](CHANGELOG.md)** · `Copyright (c) 2026 BabyLeeSiniuchi. All Rights Reserved.`

</div>
