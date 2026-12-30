<div align="center">

[← Trang chủ README](../README.md) · [Review chính](project_review.md) · [Mô phỏng 3D động](simulation_3d.md) · [Kiến trúc](architecture.md) · [Kiểm định AI](ai_benchmarks.md) · [Bảo mật & dữ liệu](../SECURITY.md) · **Cấu hình máy** · [Tải xuống](downloads.md) · [Các bản cập nhật](releases_index.md)

# Hướng Dẫn Cấu Hình Máy & Tối Ưu GPU / CPU

<sub>Trích xuất trực tiếp từ cơ chế <code>recommend_gemma26b_offload()</code> trong <code>src/utils/hardware.py</code> và dung lượng thực tế của <code>llm_engine/</code></sub>

</div>

---

## 1. So sánh yêu cầu phần cứng giữa 2 gói phát hành (`v4.3`)

| Hạng mục | **Core Portable** *(4 mạng PTA + `v5.1` + DeepONet 3D)* | **Offline Installer** *(kèm `Gemma 4 26B A4B` offline)* |
|---|---|---|
| **Hệ điều hành** | Windows 10 / 11 64-bit | Windows 10 / 11 64-bit |
| **CPU** | Tối thiểu `4` luồng (khuyến nghị `6+` nhân) | Khuyến nghị `6–16` nhân vật lý (khi offload các tầng MoE lên CPU) |
| **RAM** | Tối thiểu **`8 GB`** · Khuyến nghị **`16 GB`** | Khuyến nghị **`24–32 GB`** *(tối ưu **`32 GB`** trên GPU 8 GB VRAM)* |
| **GPU / VRAM** | **Không bắt buộc** *(tự chạy CPU fallback)*; NVIDIA CUDA `≥ 4 GB` giúp tăng tốc suy luận & 3D | Khuyến nghị **NVIDIA RTX `≥ 8 GB VRAM`** *(đã kiểm thử thực tế trên `RTX 4060 8 GB`)* |
| **Dung lượng SSD trống** | Tối thiểu **`2 GB`** *(tải `296.2 MB` + giải nén & xuất báo cáo)* | Khuyến nghị **SSD trống `≥ 45–50 GB`** *(tải `18.78 GB` + giải nén `~20+ GB`)* |
| **Hiển thị 3D** | `OpenGL 4.1 Core` (hoặc tự chuyển chế độ nền `QPainter` trên máy headless) | `OpenGL 4.1 Core` khuyến nghị cho chế độ **High / Ultra** (`200×200×40`) |

---

## 2. Cấu trúc dung lượng gói `Gemma 4 26B A4B` (`llm_engine/`)

| Thành phần | Dung lượng xấp xỉ | Vai trò |
|---|---:|---|
| `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` | **`16.22 GB`** (`16.222,9 MB`) | Mô hình ngôn ngữ nền tảng Gemma 4 MoE lượng tử hóa 4-bit |
| `mmproj-BF16.gguf` | **`1.14 GB`** (`1.139,5 MB`) | Bộ chiếu thị giác đọc ảnh biểu đồ Log-Log |
| `gemma-4-26b-a4b-petroleum-lora.gguf` | **`0.93 GB`** (`929,4 MB`) | Adapter chuyên ngành Kỹ thuật Dầu khí (`DEFAULT_LORA_SCALE = 0.38`) |
| `cublasLt64_13.dll` + `ggml-cuda.dll` | **`~0.69 GB`** | Thư viện tăng tốc NVIDIA CUDA cho `llama-server.exe` |

---

## 3. Cơ chế tự động chia tải GPU / CPU (`recommend_gemma26b_offload()`)

| Cấu hình VRAM / RAM phát hiện | Tham số `llama-server` tự động | Ngữ cảnh (`-c`) | Trải nghiệm dự kiến |
|---|---|---:|---|
| **`VRAM ≥ 20 GB`** | Toàn bộ GPU (`-ngl 99 --n-cpu-moe 0 -fa on`) | `16.384` | Rất nhanh, gần như không chiếm RAM hệ thống |
| **`VRAM 11.5–19.9 GB`** *(vd. RTX 3060 12 GB / 4070)* | Lai GPU + CPU (`--n-cpu-moe 12 -fa on`) | `16.384` | Nhanh, ổn định |
| **`VRAM 7.0–11.4 GB` & `RAM ≥ 24 GB`** *(vd. **`RTX 4060 8 GB + 32 GB RAM`**)* | Lai GPU + CPU (`--n-cpu-moe 21 -fa on`, KV `q8_0`) | `16.384` | Cấu hình mục tiêu ổn định *(tự tăng vùng trống VRAM khi nạp LoRA ~`930 MB`)* |
| **`VRAM 3.5–6.9 GB`** | Lai nặng CPU (`--n-cpu-moe 28 -fa on`) | `8.192` | Chạy được, tốc độ trung bình – chậm |
| **`VRAM < 3.5 GB` hoặc không có GPU NVIDIA** | Fallback CPU hoàn toàn (`-ngl 0 -fa off`, tắt GPU `mmproj`) | `8.192` | Chậm đáng kể; **nên chọn `Core Portable`** nếu máy yếu |

---

## 4. Phần cứng khuyến nghị khi tự huấn luyện lại (nếu có nhu cầu)

| Tác vụ huấn luyện | Phần cứng tối thiểu / Khuyến nghị | Thời gian tham chiếu thực tế |
|---|---|---|
| **4 mạng PTA + `HierarchicalPTANet v5.1` + `Reservoir3DSurrogateNet`** | `NVIDIA RTX 4060 8 GB VRAM` (hoặc GPU CUDA `≥ 8 GB`) | `~49 phút 22 giây` trọn bộ 5 giai đoạn (`v4.3`) |
| **Fine-tune `Gemma 4 26B A4B` (QLoRA MoE)** | GPU đám mây **`A100 40 GB / 80 GB`** hoặc **`L4`** (qua Google Colab) | Chạy riêng theo `Colab_02` khi người dùng yêu cầu |

---

## 5. Mẹo tối ưu & phòng tránh lỗi khi vận hành

1. **Giải nén vào ổ SSD, đường dẫn ngắn không dấu:** Ví dụ `D:\PTA_Studio\` để tăng tốc nạp trọng số `.pth`, `.onnx` và `.gguf`.
2. **Đóng bớt ứng dụng ngốn RAM:** Đặc biệt khi bật trợ lý `Gemma 4` trên máy `8 GB VRAM` hoặc `16–24 GB RAM` (nên tắt các tab trình duyệt/CAD nặng).
3. **Tự động dự phòng tràn VRAM (`CUDA OOM`):** `GemmaServerManager` có cơ chế tự động thử lại ở chế độ CPU/VRAM thấp nếu driver CUDA báo lỗi hoặc tràn bộ nhớ.
4. **Không có GPU vẫn làm việc đầy đủ với PTA & 3D:** `Core Portable v4.3` đã vượt kiểm thử phòng sạch **chạy hoàn toàn trên CPU** (4 mạng AI, `HierarchicalPTANet v5.1`, `Reservoir3DSurrogateNet`, Excel công thức gốc 4 sheet và xuất 3D `.png/.glb/.obj`).

---

<div align="center">

[← Bảo mật & dữ liệu](../SECURITY.md) · **Tiếp theo:** [Tải xuống & Cài đặt →](downloads.md)

</div>
