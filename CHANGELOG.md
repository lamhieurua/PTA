# CHANGELOG — PTA FlowRegime Studio

## v4.2 — 2026-12-27

### Phát hành & Tải xuống
- **Core Portable (`v4.2`):** `PTA_FlowRegime_Studio_Core_Portable_v4.2.zip` (`281.8 MB`) — bản gọn nhẹ đầy đủ giao diện, 4 mạng AI, `HierarchicalPTANet v5`, `ONNX` và bộ 3D Petrel × AutoCAD (không gồm `llm_engine/`).
- **Offline Installer (`v4.2`):** `PTA_FlowRegime_Studio_Offline_Installer_v4.2.zip` (`18.77 GB`) — bản đầy đủ ngoại tuyến kèm `llm_engine/` (`Gemma 4 26B A4B` + CUDA DLLs) và dữ liệu `data/raw/`.

### Huấn luyện cục bộ trên tập sạch (`NVIDIA GeForce RTX 4060`, `overlap = 0`)
- Huấn luyện lại 4 tác tử chính trên `train = 6.980`, chọn checkpoint & hiệu chuẩn chỉ trên `val = 1.519`, đánh giá độc lập trên `locked_blind_test = 1.501` (`Gemma 4` giữ nguyên không huấn luyện lại).
- `4-Agent Entropy + v4_calibration.json + Physics Gate` (cấu hình vận hành): Full Match **`42.37%` → `71.29%`**, Jaccard **`79.24%` → `89.23%`**, Macro-F1 **`80.14%` → `90.58%`**, Micro-F1 **`87.95%` → `94.30%`**, Brier **`0.07169` → `0.02899`**, ECE **`0.04605` → `0.01589`**.
- Trước cổng vật lý (`4-Agent Entropy`, `raw th=0.50`): Full Match **`80.81%`**, Jaccard **`93.67%`**, Macro-F1 **`93.52%`**.
- Đối chứng thực nghiệm `With vs Without Physics-Informed Feature-Constrained Loss`: Có ràng buộc vật lý `80.81%` vs `BCE-Only` `81.48%` (`Brier 0.02103`).
- Nhóm thực địa `real_field` (`n = 19`): Full Match **`10.53%` → `57.89%`**, Jaccard **`64.04%` → `83.33%`**.
- Hiệu chuẩn mới `data/v4_calibration.json`: `T = {resnet: 2.00, transformer: 1.30, mamba: 1.175, kan: 1.025}`.
- Mạng phân cấp `HierarchicalPTANet v5` (`5.400` đường cong giải tích, test `n = 540`): `Boundary Acc = 89.26%` (`Macro-F1 = 88.72%`), `Well Acc = 60.00%`, `Reservoir Acc = 59.81%`, kèm bản sửa **fallback CPU an toàn** khi `torch.cuda.device_count() == 0`.
- Đồng bộ `8` mô hình `ONNX` (`FP32` & `INT8`): **`100.0%` đồng thuận nhãn** trên cả 4 kiến trúc.

### Nâng cấp lõi vật lý PTA & Engine 3D Petrel × AutoCAD
- **Lõi vật lý giải tích & tự động nhận diện (`core/physics/pta_analytical_models.py`, `core/pipeline/auto_pta_identifier.py`):** Hỗ trợ đầy đủ mô hình giếng (ICVF, FCVF, UFVF, partial penetration, horizontal), vỉa (homogeneous, dual-porosity PSS/transient, dual-perm, multilayer, radial/linear composite), biên địa chất (1 chắn, 2 chắn giao nhau góc bất kỳ, kênh 2 chắn song song, chữ U, vỉa kín tròn/chữ nhật, biên đẳng áp tuyến tính/tròn) và giải chập đa lưu lượng Von Schroeter.
- **Engine 3D Petrel × AutoCAD (`core/modeling3d/`, `src/ui/reservoir_3d_viewer.py`):** Lưới Corner-Point mịn (`120×120×24` / Ultra `200×200×40`), LGR `sinh`, chế độ PEBI/Voronoi, shader GLSL `fwidth()` không răng cưa (`OpenGL 4.1 Core` + `WebGL2`), mặt đẳng áp 3D, đường dòng chảy RK2, ViewCube, 4-Pane CAD Quad View, thước đo CAD bất biến theo Z-Scale và xuất ảnh `4K PNG` / `.GLB` / `.OBJ` / `.gltf` / HTML5 WebGL2.
- **Quy chuẩn đánh phiên bản gói cài đặt:** Bổ sung hậu tố `_v<X.Y>.zip` thống nhất cho cả `Core_Portable` và `Offline_Installer` với cơ chế tự động tăng `+0.1`.

### Kiểm thử, Chữ ký số & Phòng sạch
- `pytest tests/ -v`: **`183 passed, 0 failed, 3 warnings`**.
- Chữ ký số bản quyền `BabyLeeSiniuchi` (`Ed25519`, `BLS-209A-FE83-B5FB-F19E`): **`VERIFIED 127 / 127` tệp**.
- Clean-room smoke test (`Core Portable v4.2`, không có `llm_engine/`): `0` tệp cấm, chạy ổn định trên CPU, sai lệch công thức Excel gốc vs App = `1.11 × 10⁻¹⁶`, xuất 3D `PNG / .GLB / .OBJ` thành công.
