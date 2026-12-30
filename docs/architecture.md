<div align="center">

[← Trang chủ README](../README.md) · [Review chính](project_review.md) · [Mô phỏng 3D động](simulation_3d.md) · **Kiến trúc** · [Kiểm định AI](ai_benchmarks.md) · [Bảo mật & dữ liệu](../SECURITY.md) · [Cấu hình máy](hardware_guide.md) · [Tải xuống](downloads.md) · [Các bản cập nhật](releases_index.md)

# Kiến Trúc Hệ Thống & 6 Trụ Cột Kỹ Thuật

<sub>Thiết kế phân tầng tách biệt lõi AI/Vật lý với giao diện PyQt6 / Web, đảm bảo mở rộng bền vững và kiểm chứng từng công thức</sub>

</div>

---

## 1. Sơ đồ luồng xử lý tổng thể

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

---

## 2. Phân tầng mô-đun (`4-Layer Separation`)

| Tầng | Phạm vi thư mục | Trách nhiệm chính |
|---|---|---|
| **Tầng 1 — Lõi AI & Vật lý** | `core/physics/`, `core/models/`, `core/pipeline/`, `core/modeling3d/`, `src/data/`, `src/models/`, `src/agents/` | Hoàn toàn **không phụ thuộc `PyQt6`**; tính toán đạo hàm Bourdet, giải thuận Laplace–Stehfest, suy luận 4 mạng + `v5.1` + DeepONet 3D, điều phối Entropy, cổng vật lý và xuất cấu trúc dữ liệu chuẩn. |
| **Tầng 2 — Cầu nối & Worker** | `AnalysisWorker`, `src/utils/excel_exporter.py`, `src/utils/digital_signature.py`, `src/utils/hardware.py` | Chạy tác vụ nền bất đồng bộ, quản lý hợp đồng dữ liệu mở rộng (`additive-only`), kiểm tra phần cứng/offload `Gemma 4`, ký & xác thực `Ed25519`. |
| **Tầng 3 — Design System & Theme** | `src/ui/theme.py` | Quản lý bảng màu & QSS tập trung cho chế độ **Dark / Light** (không hardcode hex rải rác trong widget). |
| **Tầng 4 — Giao diện người dùng** | `src/ui/desktop_app.py`, `src/ui/reservoir_3d_viewer.py`, `src/ui/gemma_chat_dock.py`, `app/` | Hiển thị đồ thị Log-Log 2 kênh, bản đồ nhiệt chú ý (`Attention Heatmap`), mở **3D Studio theo yêu cầu (`lazy-load`)**, khung chat `Gemma 4` tùy chọn và xuất báo cáo. |

---

## 3. Chi tiết hội đồng 4 tác tử & cơ chế toán học đồng thuận

### Bảng vai trò & tham số hiệu chuẩn (`v4.3`)

| Tác tử | Kiến trúc mạng | Trọng số cơ sở $w_{\text{base}}$ | Nhiệt độ $T_k$ (`v4.3`) | Ngưỡng đầu ra đặc trưng |
|---|---|---:|---:|---|
| `ResNetAgent` | `SE-ResNet-1D` tích chập giãn nở + nhánh vi phân vật lý (`Δ`, `∇²`, `Δp − Δp'`) | `0.30` | `2.00` | Mạnh về hình dạng cục bộ & độ dốc biến thiên |
| `TransformerAgent` | `Cross-Attention Transformer-1D` (8 truy vấn học được theo 8 lớp) | `0.35` | `1.325` | Sinh **`Attention Heatmap`** giải thích vùng thời gian AI tập trung |
| `MambaAgent` | `Bi-Mamba-1D` không gian trạng thái song song **Kogge–Stone** | `0.20` | `1.275` | Tốt trên chuỗi dài với độ phức tạp tuyến tính |
| `WaveletKANAgent` | `Wavelet-KAN-1D` sóng con kép **Mexican Hat + Morlet** | `0.15` | `1.075` | Nhạy với hố lõm chữ V (`Dual_Porosity`) |

### Công thức điều phối Shannon Entropy (`src/agents/coordinator_agent.py`)

1. **Hiệu chuẩn nhiệt độ xác suất (`Temperature Scaling`):**
   $$p_{k,c}^{\text{cal}} = \sigma\!\left(\frac{1}{T_k}\ln\frac{p_{k,c}}{1 - p_{k,c}}\right)$$
2. **Độ bất định Shannon Entropy cơ số 2 của tác tử $k$ trên 8 chế độ:**
   $$H_k = -\frac{1}{8}\sum_{c=1}^{8}\left[p_{k,c}^{\text{cal}}\log_2\!\left(p_{k,c}^{\text{cal}}\right) + \left(1 - p_{k,c}^{\text{cal}}\right)\log_2\!\left(1 - p_{k,c}^{\text{cal}}\right)\right]$$
3. **Trọng số động thích nghi ($\beta = 1.5$):**
   $$w_k = \frac{w_{\text{base},k}\,e^{-\beta H_k}}{\sum_{j} w_{\text{base},j}\,e^{-\beta H_j}}, \qquad \sum_k w_k = 1$$
4. **Cổng vật lý & Ngưỡng hiệu chuẩn từng lớp (`data/v4_calibration.json`):**
   `WBS=0.35` · `Fracture_Linear=0.48` · `Bilinear=0.52` · `IARF=0.35` · `Dual_Porosity=0.46` · `PSS=0.32` · `Constant_Pressure=0.58` · `Sealing_Fault=0.40`.

---

## 4. Các trụ cột vật lý, AI 3D & xuất báo cáo

| Trụ cột | Chi tiết kỹ thuật |
|---|---|
| **Bourdet 2 kênh & Hằng số chuẩn** | `src/data/bourdet.py` tính $\Delta p' = d\Delta p/d(\ln t_e) = \frac{1}{\ln 10}\,d\Delta p/d(\log_{10} t_e)$ với $L_i \in [0.15, 0.45]$; giữ nguyên kênh `bourdet_raw` ($\Delta p' \le 0$) tránh nhầm tách pha Fair (1981) với biên `Constant_Pressure`. Hằng số quy đổi tập trung tại `src/utils/pta_constants.py`: **`70.6`** ($\ln t_e$), **`162.6`** ($\log_{10} t_e$), **`9.517`** (`Petrobras Metric`). |
| **`HierarchicalPTANet v5.1`** | Kiến trúc `v5.1_multiscale_pyramid` (`3` kênh nội bộ + `AdaptiveAvgPool1d(4)` + `AdaptiveMaxPool1d(2)`), dự đoán đồng thời 6 lớp giếng, 7 lớp vỉa và 9 lớp biên địa chất kèm fallback CPU an toàn. |
| **`Reservoir3DSurrogateNet`** | Mạng **DeepONet Branch–Trunk** dự đoán 14 tham số hình học không thứ nguyên + trường `p_D` không âm + thông lượng Darcy `|v_D|` (suy luận chia khối `≤ 32.768` ô/lô, fallback CPU an toàn). |
| **Báo cáo Excel công thức gốc 4 sheet** | `Du_Lieu_Va_Tinh_Toan` (`15` cột + Log-Log `ScatterChart`), `Ket_Qua_Thong_So_Via` (`70.6` & `162.6` + `95% CI`), `Xac_Suat_Dong_Chay` (ma trận 4 tác tử + Entropy + cổng vật lý + OOD), `Khai_Thac_Nodal` (`IPR–VLP` kèm kiểm định ổn định $\frac{dP_{wf,\text{VLP}}}{dq} > \frac{dP_{wf,\text{IPR}}}{dq}$). |
| **Tác tử thẩm định & `Gemma 4` tùy chọn** | `ReservoirEngineeringReviewAgent` sinh nhận xét 5 phần học thuật. `GemmaPTACopilot` (`Gemma 4 26B A4B`, `DEFAULT_LORA_SCALE = 0.38`, `--reasoning off`) chạy dạng plugin rời — khi thiếu `llm_engine/` trong `Core Portable`, giao diện tự ẩn lỗi gọn gàng. |

---

<div align="center">

[← Mô phỏng 3D động](simulation_3d.md) · **Tiếp theo:** [Kiểm định AI chi tiết →](ai_benchmarks.md)

</div>
