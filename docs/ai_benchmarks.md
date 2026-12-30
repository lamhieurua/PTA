<div align="center">

[← Trang chủ README](../README.md) · [Review chính](project_review.md) · [Mô phỏng 3D động](simulation_3d.md) · [Kiến trúc](architecture.md) · **Kiểm định AI** · [Bảo mật & dữ liệu](../SECURITY.md) · [Cấu hình máy](hardware_guide.md) · [Tải xuống](downloads.md) · [Các bản cập nhật](releases_index.md)

# Kiểm Định AI & Đối Chuẩn Định Lượng (`v4.3`)

<sub>Toàn bộ số liệu đo trực tiếp trên tập kiểm thử mù khóa cứng <code>locked_blind_test</code> (<code>n = 1.501</code>, <code>overlap = 0</code>) — Zero Fabrication</sub>

</div>

---

<div align="center">
<img src="../assets/benchmark_progression.gif" alt="Biểu đồ động kiểm định AI v4.1 đến v4.3" width="100%" />
</div>

## 1. Thiết lập chia tập chống rò rỉ dữ liệu (`10.000` giếng đã kiểm toán)

- **Nguồn dữ liệu kiểm toán (`artifacts/dataset_audit_summary.json`):** `real_field = 127`, `benchmark_digitized = 4.073`, `analytical = 40`, `physics_calibrated_synthetic = 5.760`, `saphir = 0` (**`PENDING_USER_EXTERNAL_DATA`**).
- **Loại thử vỉa:** `PBU = 7.982`, `Falloff = 1.866`, `DD = 152`.
- **Group Split cấp giếng/mô hình (`seed = 42`):**

| Tập dữ liệu | Số tệp | Số `well_id` duy nhất | `real_field` | `benchmark_digitized` | `analytical` | `physics_calibrated_synthetic` |
|---|---:|---:|---:|---:|---:|---:|
| **`train`** | `6.980` | `6.916` | `72` | `2.853` | `26` | `4.029` |
| **`val`** *(fit hiệu chuẩn & chọn ckpt)* | `1.519` | `1.485` | `36` | `610` | `7` | `866` |
| **`locked_blind_test`** *(khóa cứng)* | **`1.501`** | `1.484` | `19` | `610` | `7` | `865` |

- **Kiểm chứng chống rò rỉ (`overlap == 0`):** `sample_id` (`0/0/0`), `well_id` (`0/0/0`), `model_id` (`0/0/0`), `sha256` (`0/0/0`), `curve_hash` (`0/0/0`).
- **SHA-256 tập kiểm thử khóa cứng:** `d66ccd3fcacb5c77fde6303ece206243fefb983c7b204460754b826353110f8d`.

---

## 2. Nghiên cứu triệt tiêu (`Ablation Table`, `n = 1.501`, `v4.3`)

| STT | Cấu hình mô hình | Full Match (%) | Wilson 95% CI (%) | Jaccard (%) | Macro-F1 (%) | Micro-F1 (%) | Brier | ECE |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| 1 | `SE-ResNet-1D` đơn lẻ (`raw th=0.50`) | `78.95` | `[76.81, 80.93]` | `93.11` | `92.81` | `95.92` | `0.02727` | `0.02139` |
| 2 | `Transformer-1D` đơn lẻ (`raw th=0.50`) | `79.01` | `[76.88, 81.00]` | `92.93` | `92.44` | `95.69` | `0.02460` | `0.01094` |
| 3 | `Bi-Mamba-1D` đơn lẻ (`raw th=0.50`) | `78.35` | `[76.19, 80.36]` | `92.79` | `92.13` | `95.62` | `0.02525` | `0.00736` |
| 4 | `Wavelet-KAN-1D` đơn lẻ (`raw th=0.50`) | `75.15` | `[72.90, 77.27]` | `91.92` | `90.99` | `95.05` | `0.02934` | `0.01000` |
| 5 | `Fixed 3-Agent` (`0.35/0.40/0.25`) | `81.15` | `[79.09, 83.04]` | `93.75` | `93.64` | `96.27` | `0.02145` | `0.00492` |
| 6 | `Fixed 4-Agent Uniform` (`0.25` đều) | `81.35` | `[79.30, 83.24]` | `93.87` | `93.78` | `96.35` | `0.02142` | `0.00407` |
| 7 | `Fixed 4-Agent Prior` (`0.30/0.35/0.20/0.15`) | **`81.55`** | `[79.50, 83.43]` | `93.87` | `93.75` | `96.34` | `0.02130` | `0.00361` |
| 8 | `4-Agent Entropy Coordinator` (`raw th=0.50`) | **`81.01`** | `[78.95, 82.92]` | `93.73` | `93.59` | `96.26` | `0.02131` | `0.00408` |
| 9 | `4-Agent Entropy + v4_calibration.json` *(trước cổng)* | `79.48` | `[77.36, 81.45]` | `93.48` | `93.54` | `96.12` | `0.02133` | `0.00691` |
| 10 | **`4-Agent Entropy + Calib + Physics Gate`** *(vận hành)* | **`70.02`** | `[67.65, 72.28]` | `89.08` | **`90.62`** | `94.26` | **`0.02792`** | `0.01627` |
| 11 | `4-Agent Entropy (BCE-Only, KHÔNG Physics Loss)` | `81.15` | `[79.09, 83.04]` | `93.74` | `93.66` | `96.27` | `0.02143` | `0.00448` |

- **Phân rã lỗi đa nhãn (cấu hình #10):** `exact = 1.051`, `over-predicted = 125`, `under-predicted = 270`, `mixed = 55` (`Hamming Loss = 0.04472`).
- **Bootstrap 95% CI (cấu hình #10):** Jaccard `[88.29, 89.92]%` · Macro-F1 `[89.54, 91.61]%` · Micro-F1 `[93.74, 94.77]%`.

---

## 3. Hiệu năng theo 8 chế độ dòng chảy & theo nguồn dữ liệu

### 3.1. Chi tiết từng lớp (`n = 1.501`, sau cổng vật lý)

| Chế độ dòng chảy | Support `(+)` | `TP` | `FP` | `TN` | `FN` | Precision (%) | Recall (%) | F1 (%) | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `WBS` | `1.501` | `1.393` | `0` | `0` | `108` | `100.00` | `92.80` | **`96.27`** | `0.03803` |
| `Fracture_Linear` | `181` | `172` | `6` | `1.314` | `9` | `96.63` | `95.03` | **`95.82`** | `0.00889` |
| `Bilinear` | `104` | `99` | `1` | `1.396` | `5` | `99.00` | `95.19` | **`97.06`** | `0.00417` |
| `IARF` | `1.501` | `1.501` | `0` | `0` | `0` | `100.00` | `100.00` | **`100.00`** | `0.00000` |
| `Dual_Porosity` | `377` | `303` | `84` | `1.040` | `74` | `78.29` | `80.37` | `79.32` | `0.06730` |
| `PSS` | `279` | `257` | `12` | `1.210` | `22` | `95.54` | `92.11` | **`93.80`** | `0.01650` |
| `Constant_Pressure` | `189` | `115` | `11` | `1.301` | `74` | `91.27` | `60.85` | `73.02` | `0.03212` |
| `Sealing_Fault` | `626` | `568` | `73` | `802` | `58` | `88.61` | `90.73` | **`89.66`** | `0.05632` |

### 3.2. Phân tách theo nguồn dữ liệu (`source_type`)

| Nguồn dữ liệu | Số tệp | Full Match (%) | Jaccard (%) | Macro-F1 (%) | Micro-F1 (%) | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `real_field` | `19` | `57.89` (`11/19`) | **`84.21`** | `25.00` | `88.37` | `0.04623` | `0.08985` |
| `benchmark_digitized` | `610` | `80.98` (`494/610`) | `91.27` | `59.90` | `96.34` | `0.01606` | `0.02353` |
| `physics_calibrated_synthetic` | `865` | `62.54` (`541/865`) | `87.64` | `89.65` | `93.05` | `0.03583` | `0.01528` |
| `analytical` | `7` | `71.43` (`5/7`) | — | — | — | — | — |

- **Sai số tương đối `k·h` (`n = 1.348`):** toàn tập `68.767%` → **`52.13%`** (trung vị `52.233%`); riêng **Petrobras Metric (`n = 483`)** giảm `83.828%` → **`31.748%`** (**trung vị `3.914%`**).

---

## 4. `HierarchicalPTANet v5.1`, `Reservoir3DSurrogateNet` & `ONNX`

| Mô hình / Kiểm định | Kết quả thực nghiệm (`v4.3`) |
|---|---|
| **`HierarchicalPTANet v5.1`** (`6.480` đường cong, `n_test = 648`) | `Boundary Acc = 84.10%` (`Macro-F1 84.15%`) · `Well Acc = 44.44%` · `Reservoir Acc = 41.51%` (**`Macro-F1 40.53%`**) · `8-Regime FM = 46.45%` |
| **`Reservoir3DSurrogateNet`** (`6.480` cảnh × `64` điểm, `41.472` điểm 3D) | **`field_3d_r2 = 0.8758`** (`RMSE p_D = 2.46`, `NRMSE 35.24%`) · **`flux_3d_r2 = 0.6513`** · `geom_active_mae = 0.1535` |
| **`ONNX FP32`** (`4` mạng) | `max |Δlogit|`: `3.8e-6`–`1.34e-5` · đồng thuận nhãn **`100.0%`** cả 4 mạng |
| **`ONNX INT8`** (`4` mạng) | `max |Δlogit|`: `0.1590`–`0.2789` · đồng thuận **`100.0%`** (`Transformer`, `Bi-Mamba`, `Wavelet-KAN`) & **`98.44%`** (`SE-ResNet-1D`) |
| **Kiểm thử & Chữ ký số** | **`184 passed, 0 failed`** (`96.27 s`) · **`Ed25519 VERIFIED 129 / 129`** |

---

<div align="center">

[← Kiến trúc](architecture.md) · **Tiếp theo:** [Bảo mật & dữ liệu →](../SECURITY.md)

</div>
