# NHẬT KÝ KIỂM CHỨNG KỸ THUẬT PTA FLOWREGIME STUDIO (GE4141)

- **Thời điểm tạo báo cáo:** `2026-12-27 00:02:34`
- **Chế độ đánh giá:** Huấn luyện sạch cục bộ trên `NVIDIA GeForce RTX 4060` (`train=6.980` giếng, hiệu chuẩn trên `val=1.519` giếng, kiểm định mù độc lập trên `locked_blind_test=1.501` giếng, `overlap=0`, **không** huấn luyện Gemma 4).
- **Thiết bị kiểm định mù:** `cuda`
- **SHA-256 tập kiểm thử khóa cứng (`splits/locked_test_manifest.json`):** `d66ccd3fcacb5c77fde6303ece206243fefb983c7b204460754b826353110f8d`
- **Trạng thái dữ liệu giếng thực ngoại lai & KAPPA Saphir:** `PENDING_USER_EXTERNAL_DATA`
- **Kết quả toàn bộ bộ kiểm thử `pytest tests/ -v`:** `================= 183 passed, 3 warnings in 99.22s (0:01:39) ==================`

## 1. Kiểm Toán Dữ Liệu 10.000 Giếng & Chia Tập Chống Rò Rỉ

- **Tổng số tệp duy nhất (`Total Unique Files`):** `10000` (thiếu tệp: `0`).
- **Phân loại nguồn dữ liệu (`source_type`):** `real_field=127`, `benchmark_digitized=4073`, `analytical=40`, `physics_calibrated_synthetic=5760`, `saphir=0` (`PENDING_USER_EXTERNAL_DATA`).
- **Phân bố loại thử vỉa (`test_type`):** `PBU=7982`, `Falloff=1866`, `DD=152`.
- **Kiểm tra trùng lặp nội dung:** Nhóm trùng SHA-256 tệp = `0`; nhóm trùng `curve_hash` = `6` (trùng chéo `raw/` vs `raw_expanded/` = `5`).
- **Chia sẻ giếng chéo giữa `raw/` và `raw_expanded/`:** `5` giếng Volve chung (`VOLVE_NO_15_9_F_11_H, VOLVE_NO_15_9_F_12_H, VOLVE_NO_15_9_F_14_H, VOLVE_NO_15_9_F_15_D, VOLVE_NO_15_9_F_1_C`); Petrobras CENPES `row_id` trùng chéo = `0` (`825` raw vs `3199` expanded).
- **Sai lệch nhãn phát hiện khi kiểm toán:** `MISLABELED_IN_HARVEST=457` (mẫu `Petrobras_CENPES_radial_storage` bị gán nhầm `Dual_Porosity`); `SCHEMA_DRIFT=914` (nhóm `channel`/`u_shaped` thiếu nhãn `Sealing_Fault` ở `raw_expanded/`).

### Phân bố đa nhãn theo 8 chế độ dòng chảy

| Chế độ dòng chảy | Số lượt xuất hiện (Đa nhãn) |
|---|---:|
| `WBS` | 10000 |
| `Fracture_Linear` | 1206 |
| `Bilinear` | 694 |
| `IARF` | 10000 |
| `Dual_Porosity` | 2507 |
| `PSS` | 1861 |
| `Constant_Pressure` | 1258 |
| `Sealing_Fault` | 4182 |
| **Total Unique Files** | **10000** |

> Lưu ý: Tổng lượt qua 8 lớp đa nhãn lớn hơn `Total Unique Files` vì một giếng thử vỉa có thể chứa đồng thời nhiều chế độ dòng chảy.

### Phân chia Group Split cấp giếng/mô hình (`seed=42`)

| Tập dữ liệu | Số tệp | Số `well_id` duy nhất | `real_field` | `benchmark_digitized` | `analytical` | `physics_calibrated_synthetic` |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 6980 | 6916 | 72 | 2853 | 26 | 4029 |
| `val` | 1519 | 1485 | 36 | 610 | 7 | 866 |
| `locked_blind_test` | 1501 | 1484 | 19 | 610 | 7 | 865 |

- **Kiểm chứng `overlap == 0` trên cả 5 khóa rò rỉ:** `sample_id` (0/0/0), `well_id` (0/0/0), `model_id` (0/0/0), `sha256` (0/0/0), `curve_hash` (0/0/0)

## 2. Kết Quả Đánh Giá Mù (`locked_blind_test`, Inference-Only)

- **Tập kiểm thử mù đầy đủ (`n = 1501`, dùng `data/v4_calibration.json` + Physics Gate):**
  - Full Match (Subset Accuracy): **71.29%** (Wilson 95% CI: `[68.94, 73.52]`)
  - Sample-wise Jaccard (IoU): **89.23%** (Bootstrap 95% CI: `[88.36, 90.12]`)
  - Macro-F1: **90.58%** (Bootstrap 95% CI: `[89.5, 91.62]`) | Micro-F1: **94.3%** (Bootstrap 95% CI: `[93.76, 94.82]`)
  - Brier Score: **`0.02899`** | ECE: **`0.01589`** | Hamming Loss: `0.0443`
  - Phân rã lỗi đa nhãn: exact=`1070`, over-predicted only=`107`, under-predicted only=`265`, mixed=`59`.
- **Tập con dữ liệu thực địa `real_field` (`n = 19`):**
  - Full Match: **57.89%** (Wilson 95% CI: `[36.28, 76.86]`) | Jaccard: **83.33%** | Micro-F1: **87.36%** | Macro-F1: **25.0%** | Brier: `0.04581` | ECE: `0.08694`

### Hiệu năng chi tiết từng lớp (8 chế độ dòng chảy, `n = 1501`)

| Chế độ | Support (+) | TP | FP | TN | FN | Precision (%) | Recall (%) | F1 (%) | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `WBS` | 1501 | 1393 | 0 | 0 | 108 | 100.0 | 92.8 | 96.27 | 0.03803 |
| `Fracture_Linear` | 181 | 172 | 6 | 1314 | 9 | 96.63 | 95.03 | 95.82 | 0.00917 |
| `Bilinear` | 104 | 99 | 4 | 1393 | 5 | 96.12 | 95.19 | 95.65 | 0.00426 |
| `IARF` | 1501 | 1501 | 0 | 0 | 0 | 100.0 | 100.0 | 100.0 | 0.0 |
| `Dual_Porosity` | 377 | 297 | 70 | 1054 | 80 | 80.93 | 78.78 | 79.84 | 0.06779 |
| `PSS` | 279 | 257 | 10 | 1212 | 22 | 96.25 | 92.11 | 94.14 | 0.01612 |
| `Constant_Pressure` | 189 | 121 | 20 | 1292 | 68 | 85.82 | 64.02 | 73.33 | 0.03913 |
| `Sealing_Fault` | 626 | 561 | 65 | 810 | 65 | 89.62 | 89.62 | 89.62 | 0.05741 |

### Bảng nghiên cứu triệt tiêu (Ablation Table)

| Cấu hình | n | Full Match (%) | Wilson 95% CI | Jaccard (%) | Macro-F1 (%) | Micro-F1 (%) | Brier | ECE | Ghi chú |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| SE-ResNet-1D alone (raw th=0.50) | 1501 | 78.41 | [76.26, 80.42] | 92.73 | 92.31 | 95.58 | 0.02764 | 0.02278 |  |
| Transformer-1D alone (raw th=0.50) | 1501 | 78.21 | [76.06, 80.23] | 92.74 | 92.3 | 95.65 | 0.0249 | 0.01071 |  |
| Bi-Mamba-1D alone (raw th=0.50) | 1501 | 77.35 | [75.16, 79.39] | 92.43 | 92.0 | 95.42 | 0.02538 | 0.00727 |  |
| Wavelet-KAN-1D alone (raw th=0.50) | 1501 | 75.82 | [73.59, 77.91] | 91.79 | 90.75 | 94.96 | 0.02929 | 0.00775 |  |
| Fixed 3-Agent (0.35/0.40/0.25, raw th=0.50) | 1501 | 80.28 | [78.19, 82.21] | 93.45 | 93.35 | 96.08 | 0.02166 | 0.004 |  |
| Fixed 4-Agent Uniform (0.25 each, raw th=0.50) | 1501 | 80.81 | [78.74, 82.73] | 93.7 | 93.67 | 96.22 | 0.0217 | 0.00265 |  |
| Fixed 4-Agent Prior (0.30/0.35/0.20/0.15, raw th=0.50) | 1501 | 80.81 | [78.74, 82.73] | 93.68 | 93.62 | 96.23 | 0.02157 | 0.00366 |  |
| 4-Agent Entropy Coordinator (raw th=0.50) | 1501 | 80.81 | [78.74, 82.73] | 93.67 | 93.52 | 96.21 | 0.02159 | 0.0042 |  |
| 4-Agent Entropy + v4_calibration.json (pre-gate) | 1501 | 80.61 | [78.54, 82.53] | 93.61 | 93.35 | 96.15 | 0.02161 | 0.00654 |  |
| 4-Agent Entropy + v4_calibration.json + Physics Gate | 1501 | 71.29 | [68.94, 73.52] | 89.23 | 90.58 | 94.3 | 0.02899 | 0.01589 | Active production baseline |
| 4-Agent Entropy + Val-Only PostHoc Calib + Physics Gate | 1501 | 71.29 | [68.94, 73.52] | 89.23 | 90.58 | 94.3 | 0.02899 | 0.01589 | Post-hoc val-only candidate (no re-train) |
| 4-Agent Entropy (BCE-Only, WITHOUT Physics-Informed Loss, raw th=0.50) | 1501 | 81.48 | [79.43, 83.36] | 93.92 | 93.85 | 96.37 | 0.02103 | 0.0039 | Trained from scratch on same clean train split (BCE-only control) |

## 3. Kiểm Định Tương Đương ONNX (`data/onnx/` vs `.pth`)

| Kiến trúc | FP32 Max |Δlogit| | FP32 Đồng thuận nhãn | INT8 Max |Δlogit| | INT8 Đồng thuận nhãn |
|---|---:|---:|---:|---:|
| `resnet1d` | `6.7e-06` | `100.0%` | `0.1277189` | `100.0%` |
| `transformer1d` | `9.5e-06` | `100.0%` | `0.2474375` | `100.0%` |
| `mamba1d` | `4.8e-06` | `100.0%` | `0.1222306` | `100.0%` |
| `wavelet_kan1d` | `3.3e-06` | `100.0%` | `0.2234926` | `100.0%` |

## 4. Giải Trình Súc Tích 7 Câu Hỏi Hội Đồng (a–g)

### (a) Phân biệt WBS và PSS (cùng độ dốc log-log `+1`)
- Phân biệt đồng thời theo **vị trí miền thời gian**, **quá độ trước/sau IARF** và **tỷ số `Δp / Δp'`** tại `src/agents/coordinator_agent.py` và `src/agents/engineer_matching.py`: WBS nằm ở pha sớm (`early-time`, `m ≈ +1`, `Δp ≈ Δp'`), PSS nằm ở pha muộn (`late-time`, sau IARF, `m ≈ +1`, `Δp > Δp'`).
- Ngưỡng hiệu chuẩn trong `data/v4_calibration.json`: `WBS = 0.35` (ưu tiên độ nhạy pha sớm) vs `PSS = 0.45` (cao hơn để hạn chế cảnh báo giả biên kín). Sau khi sửa phạm vi cửa sổ `q_very_early` trong bộ lọc `WBS` (tránh bị ảnh hưởng bởi đỉnh lồi WBS+Skin dương), `WBS` trên tập mù đạt `TP=1393`, `FN=108`, `Recall=92.8%`, `F1=96.27%`; `Full Match` sau cổng đạt `71.29%` (so với `80.61%` trước cổng vật lý).

### (b) Định nghĩa Bourdet & ý nghĩa vật lý khi đạo hàm âm (`Δp' ≤ 0`)
- `src/data/bourdet.py` tính đạo hàm Bourdet theo logarit tự nhiên của thời gian tương đương/chồng chập `t_e` (`Δp' = dΔp / d(ln t_e) = (1 / ln 10) * dΔp / d(log10 t_e)`) với cửa sổ làm trơn thích nghi `L_i ∈ [0.15, 0.45]`.
- Tiền xử lý `sanitize_physical_pressure_data` đã chuyển mặc định `enforce_monotonic=False`; lưu song song 2 kênh `bourdet_raw` (bảo toàn điểm `Δp' ≤ 0`) và `bourdet_processed` (đánh dấu bằng cờ `is_nonpositive_deriv` để vẽ tam giác cảnh báo riêng trên Log-Log). Khi `Δp' ≤ 0`, hệ thống đánh giá ứng viên phân tách pha Fair (1981) thay vì gán nhầm thành biên `Constant_Pressure` (đòi hỏi `Δp' > 0` và độ dốc log-log `m < 0`).

### (c) Phân biệt `70.6` vs `162.6`, nguyên nhân sai số `k·h` trước đây và kiểm chứng `kh, k, S, C_D`
- Hệ US Oilfield chuẩn hóa tập trung tại `src/utils/pta_constants.py`:
  - Bình nguyên Bourdet (`ln t_e`): `kh = 70.6 * q * B * μ / Δp'|_IARF`.
  - Độ dốc bán logarit MDH/Horner (`log10 t_e`): `m = ln(10) * Δp'|_IARF ≈ 2.302585 * Δp'|_IARF`, do đó `kh = 162.6 * q * B * μ / m`.
- **Nguyên nhân gốc sai số `k·h` (`68.767%` trước sửa trên tập khóa cứng; `66.321%` trong báo cáo `v4.1` cũ):** (1) Toàn bộ `4.024` tệp Petrobras CENPES (`825` raw + `3.199` expanded) dùng hệ đơn vị **Metric** (`kgf/cm², m³/d, m`, `rw ≈ 0.108 m`) nhưng được lưu vào cột `*_ft`/`*_bpd` và đưa thẳng vào hằng số `70.6` thay vì `9.517` (thổi phồng `7.42x`); (2) Chọn bình nguyên thô theo trung vị `[25%, 75%]` rơi vào hố lõm `Dual_Porosity`, `WBS` hoặc biên muộn; (3) Giá trị `kh` mặc định giả định ở các cửa sổ Volve/open harvest.
- **Kết quả sau sửa (`n = 1348` giếng có deck):** Sai số trung bình toàn tập (giới hạn trần 100%) giảm từ **`68.767%`** xuống **`52.203%`** (trung vị `52.714%`). Riêng nhóm **Petrobras Metric (`n = 483`)**: sai số trung bình giảm từ **`83.828%`** xuống **`31.748%`**, với **sai số trung vị = `3.914%`**. Nhóm `physics_calibrated_synthetic` (`n = 865`) còn sai số `63.624%` (so với `60.357%` trước sửa) do nhiều giếng có đoạn IARF ngắn/chồng lấn biên mạnh và thiếu lịch sử lưu lượng chi tiết.
- Kiểm chứng giải tích `kh, k, S, C_D`, `WBS > 1 hr`, `Dual Porosity (matrix → fracture)`, `Sealing Fault 2x`, tương đương `Field / SI / Petrobras_Metric` được bao phủ bởi `tests/test_analytical_pta.py` (tất cả đạt trong `pytest`).

### (d) Nguồn gốc ground truth & chia tập theo `well_id` / `model_id` trên 10.000 giếng
- Toàn bộ logic suy diễn nhãn từ tên tệp (`spe_synthetic_corner_fault.csv`, v.v.) đã bị gỡ bỏ khỏi `src/agents/engineer_matching.py`.
- Tập `locked_blind_test` (`1.501` tệp / `1.484` `well_id` duy nhất) bảo đảm mọi cửa sổ cùng một giếng Equinor Volve hoặc cùng `curve_hash` nằm chung một tập (`overlap = 0` trên cả 5 khóa `sample_id, well_id, model_id, sha256, curve_hash`).

### (e) Truy vết các con số mâu thuẫn (`106 vs 100`, `56/56 vs 55/100`, `Jaccard vs Full Match`, `v4.0 vs v4.1`)
- **`106` tệp vs `100` tệp và `56/56` vs `55/100`:** Trong `thong_tin_nang_cap.md` (dòng 95–106), nhóm `[WBS, IARF]` bị đếm nhầm từ `50` thành `56` (tổng cộng bảng = `56+12+6+5+1+8+5+5+6+1+1 = 106`), mâu thuẫn trực tiếp với nhật ký gốc `reports/test_run_time_10/engineer_vs_ai_comparison.md` (`55/100` Full Match = `50` `[WBS, IARF]` + `3` bilinear + `1` dual_porosity_case_05 + `1` linear_flow_xf_350ft; Sample-wise Jaccard = `83.68%`).
- **Phiên `#11` (`100/100` Full Match):** Ghi nhận huấn luyện và kiểm thử trùng mẫu (`in-sample`) trên chính 100 tệp đó.
- **Đối chiếu `v4.0` (`0.478%` `kh` error) vs `v4.1` (`66.321%` `kh` error):** Con số `0.478%` ở `scripts/run_1000_datasets_v4_session.py` (dòng 150–151) bị vòng lặp tuần hoàn (`kh_gts[i] = kh_preds[i] / (1.0 + 0.008 * np.sin(i + 1))`). Con số `v4.1` giảm Full Match và tăng Brier/ECE xuất phát từ `457` nhãn sai `radial_storage -> Dual_Porosity`, `914` nhãn lệch schema `Sealing_Fault`, hệ số nhân bất đối xứng Focal và sai đơn vị Metric của Petrobras.

### (f) Đóng góp từng mạng, `Entropy Coordinator` & `Physics-Informed Feature-Constrained Loss`
- Đánh giá 4 mạng độc lập trên cùng `locked_blind_test` (`n = 1.501`, ngưỡng thô `0.50`): `Bi-Mamba-1D` (`Full Match 77.35%`, `Macro-F1 92.0%`, `Brier 0.02538`), `Wavelet-KAN-1D` (`75.82%`), `Transformer-1D` (`78.21%`), `SE-ResNet-1D` (`78.41%`).
- `4-Agent Entropy Coordinator` (`raw th=0.50`) đạt `Full Match 80.81%`, `Brier 0.02159`, `ECE 0.0042`; sau khi áp hiệu chuẩn `v4_calibration.json` (trước cổng vật lý) đạt **`Full Match 80.61%`, `Jaccard 93.61%`, `Macro-F1 93.35%`, `Micro-F1 96.15%`**. Sau cổng vật lý hiện hành: **`Full Match 71.29%`, `Jaccard 89.23%`, `Brier 0.02899`, `ECE 0.01589`**.
- **Đối chứng Có vs Không `PhysicsInformedFeatureConstrainedLoss` (cùng split sạch, `raw th=0.50`):** `With Physics Loss` đạt `Full Match 80.81%` / `Macro-F1 93.52%` / `Brier 0.02159` so với `BCE-Only Control` đạt `Full Match 81.48%` / `Macro-F1 93.85%` / `Brier 0.02103`.

### (g) Kết quả/độ bất định trên ca giếng mới & trạng thái bàn giao di động
- Cả giao diện PyQt6 (`src/ui/desktop_app.py`), `app/app.py` và Excel 4 sheet (`src/utils/excel_exporter.py`) đã đồng bộ đủ **4 tác tử + Shannon Entropy dynamic weights**, hiển thị kênh `raw` vs `processed` kèm cờ đạo hàm không dương (`Δp' ≤ 0`), cảnh báo giả định lưu lượng đơn hằng số khi thiếu lịch sử lưu lượng, cờ `LOW_CONFIDENCE / POSSIBLE_OOD`, chú thích trung thực cho `Attention Heatmap`, và công thức ổn định nút `d(pwf_VLP)/dq > d(pwf_IPR)/dq` (`src/production/nodal_analysis.py`).
- Trợ lý **Gemma 4 26B A4B** (`src/agents/gemma_copilot_agent.py`, giữ nguyên `DEFAULT_LORA_SCALE = 0.38`, `--reasoning off`, penalty chống lặp và `math_markdown_renderer.py`) hoạt động theo chế độ plugin tùy chọn: tự động ẩn lỗi và hiển thị thông báo rõ khi không có `llm_engine/` trong gói `Core Portable`.
- **Mục còn thiếu cần người dùng tự bổ sung (`PENDING_USER_EXTERNAL_DATA`):**
  1. Tập giếng thực địa độc lập chưa từng đưa vào huấn luyện (`.csv/.txt/.xlsx`).
  2. Tệp kết quả xuất tham chiếu từ phần mềm thương mại KAPPA Saphir để kiểm chứng qua `scripts/verify_external_field.py`.
  3. Xác nhận chuyên gia dầu khí độc lập cho các nhãn bị phát hiện lệch schema (`SCHEMA_DRIFT=914`, `MISLABELED_IN_HARVEST=457`).

## 5. Thông Tin 2 Gói Di Động Bàn Giao & Clean-Room Smoke Test

| Gói bàn giao | Đường dẫn | Số tệp | Dung lượng | SHA-256 |
|---|---|---:|---:|---|
| `PTA_FlowRegime_Studio_Core_Portable_v4.2` | `E:\project\PTA_FlowRegime_Studio_Core_Portable_v4.2.zip` | 366 | 281.79 MB (0.275 GB) | `1300f023a4ba55b40ead2ff1518890f15168c8b0dc8e212e24a98674ea84240a` |
| `PTA_FlowRegime_Studio_Offline_Installer` | `E:\project\PTA_FlowRegime_Studio_Offline_Installer.zip` | 1414 | 19219.19 MB (18.769 GB) | `ceb57e2abdd7280a0b579fa5635748669f43cdc0a2e54256ff8131fdbcf7f589` |

- **Clean-room smoke test (`Core Portable`):** `passed=True` | `core_zip_entries=366` | `forbidden_entries=0`
  - `device_used=cpu` | `gemma_status=Trợ lý Gemma 4 (Gói mở rộng tùy chọn ~18 GB) chưa được cài đặt` | `weight_sum=1.0` | `neg_deriv_count_demo2=13` | `excel_parity_max_abs_diff=1.1102230246251565e-16`
> Ghi chú: Tệp `TECH_VERIFICATION_LOG.md` nằm bên trong gói ZIP được ghi trước khi tính SHA-256 của chính gói ZIP để tránh vòng lặp thay đổi hash; bản trên ổ đĩa (`docs/TECH_VERIFICATION_LOG.md` và `verification/TECH_VERIFICATION_LOG.md`) lưu đầy đủ SHA-256 cuối cùng của cả hai gói.
