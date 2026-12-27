# CẬP NHẬT NỘI DUNG VÀ BẢNG BIỂU THEO HỆ ĐA TÁC TỬ MỚI NHẤT (`PTA FlowRegime Studio v4.2`)

Tài liệu này cung cấp nội dung cập nhật và các bảng biểu thay thế trực tiếp cho **Mục 3.3**, **Mục 4.3 (Bảng 4.1, 4.2, 4.3, 4.4)**, **Bảng 5.1** và **Bảng 5.2** trong báo cáo đồ án chuyên ngành GE4141 theo kiến trúc hệ đa tác tử hiện hành (**4 tác tử học sâu huấn luyện cục bộ trên tập sạch `NVIDIA GeForce RTX 4060` + mạng phân cấp `HierarchicalPTANet v5` + Tác tử Thẩm định Kỹ thuật + Trợ lý Ngoại tuyến Gemma 4 tùy chọn giữ nguyên chưa huấn luyện lại**). Toàn bộ công thức, tên cột, tham chiếu ô Excel và số liệu kiểm chứng được trích xuất trực tiếp từ mã nguồn và hồ sơ kiểm định thực tế của dự án (không hiệu chỉnh giả tạo số liệu).

---

## 3.3. Bộ điều phối đồng thuận thích nghi theo Shannon Entropy (`PTACoordinatorAgent`)

Trong kiến trúc hiện hành (`src/agents/coordinator_agent.py`), `PTACoordinatorAgent` hợp nhất đầu ra xác suất từ **4 tác tử chuyên gia học sâu** gồm `ResNetAgent` (`SE-ResNet-1D`), `TransformerAgent` (`Cross-Attention Transformer-1D`), `MambaAgent` (`Parallel Kogge–Stone Bi-Mamba-1D`) và `WaveletKANAgent` (`Multi-Resolution Wavelet-KAN-1D`), đồng thời kết nối với tác tử nhận xét chuyên môn `ReservoirEngineeringReviewAgent` và tùy chọn plugin trợ lý ngoại tuyến `GemmaPTACopilot` (`Gemma 4 26B A4B`).

> Lưu ý đồng bộ với bản báo cáo cũ: ở trang 26–27 của báo cáo trước đây, phần văn bản đã liệt kê 4 tác tử nhưng công thức `(3.3.2)` và `(3.3.3)` vẫn giữ bộ trọng số 3 tác tử cũ `[0.35; 0.40; 0.25]`. Bộ công thức và các bảng dưới đây thay thế hoàn toàn công thức cũ để khớp chính xác với mã nguồn đang vận hành.

### Bảng 3.1: Cấu trúc vai trò và tham số điều phối của hệ đa tác tử hiện hành

| STT | Tác tử / Mô-đun | Kiến trúc / Vai trò chính | Tệp mã nguồn | Trọng số cơ sở (`w_base`) | Nhiệt độ hiệu chuẩn (`T_k`) | Đầu ra chính |
|---:|---|---|---|---:|---:|---|
| 1 | `ResNetAgent` | Mạng tích chập giãn nở `SE-ResNet-1D` kèm nhánh vi phân vật lý (`Δ`, `∇²`, `Δp − Δp'`) | `src/agents/resnet_agent.py` | `0.30` | `2.00` | Vector xác suất 8 chế độ dòng chảy sau hiệu chuẩn nhiệt độ |
| 2 | `TransformerAgent` | Mạng `Cross-Attention Transformer-1D` với 8 truy vấn học được theo từng lớp | `src/agents/transformer_agent.py` | `0.35` | `1.30` | Vector xác suất 8 chế độ và bản đồ nhiệt chú ý (`Attention Heatmap`) |
| 3 | `MambaAgent` | Mạng không gian trạng thái hai chiều quét song song `Bi-Mamba-1D` (Kogge–Stone) | `src/agents/mamba_agent.py` | `0.20` | `1.175` | Vector xác suất 8 chế độ trên chuỗi dài với độ phức tạp tuyến tính |
| 4 | `WaveletKANAgent` | Mạng `Wavelet-KAN-1D` dùng cơ sở sóng con kép Mexican Hat + Morlet | `src/agents/wavelet_kan_agent.py` | `0.15` | `1.025` | Vector xác suất 8 chế độ nhạy với hố lõm chữ V (`Dual_Porosity`) |
| 5 | `PTACoordinatorAgent` | Điều phối tiền xử lý 1 lần, trọng số động Shannon Entropy, cổng vật lý và kiểm định bất định | `src/agents/coordinator_agent.py` | Tổng = `1.00` | Nạp từ `v4_calibration.json` | Xác suất đồng thuận cuối, điểm đồng thuận, cờ `LOW_CONFIDENCE / POSSIBLE_OOD` |
| 6 | `ReservoirEngineeringReviewAgent` | Tác tử nhận xét và thẩm định kỹ thuật thử vỉa theo 5 phần học thuật | `src/agents/review_commentary_agent.py` | — | — | Báo cáo nhận xét chất lượng số liệu, 3 miền thời gian, thông số vỉa và khuyến nghị |
| 7 | `GemmaPTACopilot` (tùy chọn) | Trợ lý ngôn ngữ lớn ngoại tuyến `Gemma 4 26B A4B` (`llama-server.exe`, `LoRA scale = 0.38`) | `src/agents/gemma_copilot_agent.py` | — | — | Minh giải hội thoại tương tác, đọc đồ thị Log-Log và gọi mô hình 3D theo yêu cầu |

### Cơ chế toán học điều phối thích nghi 4 tác tử

1. **Hiệu chuẩn nhiệt độ xác suất (`Temperature Scaling`) trên từng tác tử $k \in \{r, t, m, k_a\}$:**

$$
p_{k,c}^{\text{cal}} = \sigma\!\left(\frac{1}{T_k}\ln\frac{p_{k,c}}{1 - p_{k,c}}\right), \qquad p_{k,c} \in [10^{-6},\, 1 - 10^{-6}] \tag{3.3.1}
$$

2. **Độ bất định Shannon Entropy trung bình theo cơ số 2 của tác tử $k$ trên 8 chế độ dòng chảy:**

$$
H_k = -\frac{1}{8}\sum_{c=1}^{8}\left[p_{k,c}^{\text{cal}}\log_2\!\left(p_{k,c}^{\text{cal}}\right) + \left(1 - p_{k,c}^{\text{cal}}\right)\log_2\!\left(1 - p_{k,c}^{\text{cal}}\right)\right] \tag{3.3.2}
$$

3. **Trọng số động thích nghi theo Entropy (với $\beta = 1.5$ và $w_{\text{base}} = [0.30;\, 0.35;\, 0.20;\, 0.15]$):**

$$
w_k = \frac{w_{\text{base},k}\cdot e^{-\beta H_k}}{\sum_{j \in \{r,t,m,k_a\}} w_{\text{base},j}\cdot e^{-\beta H_j}}, \qquad \sum_{k} w_k = 1 \tag{3.3.3}
$$

   *(Trường hợp chạy suy giảm khi thiếu tệp trọng số: 3 tác tử dùng `[0.35; 0.40; 0.25]`; 2 tác tử `ResNet + Transformer` dùng `[0.45; 0.55]`; tổ hợp `ResNet + Transformer + Wavelet-KAN` dùng `[0.40; 0.45; 0.15]`.)*

4. **Tổng hợp xác suất trước cổng vật lý và sau cổng vật lý đạo hàm Bourdet (`apply_v4_physics_regime_gate`):**

$$
P_{\text{pre},c} = w_r\,p_{r,c}^{\text{cal}} + w_t\,p_{t,c}^{\text{cal}} + w_m\,p_{m,c}^{\text{cal}} + w_{k_a}\,p_{k_a,c}^{\text{cal}} \tag{3.3.4}
$$

$$
P_{\text{final},c} = P_{\text{pre},c} + \Delta_{\text{gate},c}, \qquad \hat{y}_c = \mathbb{I}\!\left(P_{\text{final},c} \ge \theta_c^{\text{eff}}\right), \quad \theta_c^{\text{eff}} = \text{clip}\!\left(\theta_c\cdot\frac{\theta_{\text{base}}}{0.50},\, 0.15,\, 0.90\right) \tag{3.3.5}
$$

5. **Chỉ số đồng thuận đa tác tử (`Inter-Agent Agreement Score`) trên $\binom{4}{2} = 6$ cặp tác tử:**

$$
S_{\text{agree}} = 1 - \frac{1}{\binom{M}{2}}\sum_{i<j}\left(\frac{1}{8}\sum_{c=1}^{8}\left|p_{i,c}^{\text{cal}} - p_{j,c}^{\text{cal}}\right|\right), \qquad M = 4 \tag{3.3.6}
$$

### Bảng 3.2: Tham số hiệu chuẩn ngưỡng phân loại theo từng lớp (`data/v4_calibration.json`)

*(Hiệu chuẩn chỉ trên tập `val` `1519_validation_wells_seed42_zero_blind_leakage`; phiên bản cấu hình `v4.2_Local_RTX4060_Clean_Audited`.)*

| STT | Ký hiệu chế độ dòng chảy | Ngưỡng hiệu chuẩn ($\theta_c$) | Độ dốc lý thuyết log-log ($m$) | Lý do kỹ thuật và quy tắc cổng vật lý tương ứng |
|---:|---|---:|---:|---|
| 1 | `WBS` | `0.35` | `+1.00` | Ưu tiên độ nhạy pha sớm (`early-time`, $\Delta p \approx \Delta p'$); chặn kích hoạt giả khi pha rất sớm phẳng và $\Delta p/\Delta p' > 4$ |
| 2 | `Fracture_Linear` | `0.47` | `+0.50` | Phân biệt với biên chữ U khi đi kèm `Sealing_Fault`: kênh dẫn song song thỏa $m_{\max, d30} \le 0.505$ |
| 3 | `Bilinear` | `0.51` | `+0.25` | Ưu tiên giữ tín hiệu dòng song tuyến tính pha sớm của khe nứt hữu hạn ($F_{CD}$) |
| 4 | `IARF` | `0.35` | `0.00` | Vùng bình nguyên xuyên tâm vô hạn dùng xác định năng suất dẫn vỉa $kh$ |
| 5 | `Dual_Porosity` | `0.48` | `-0.25` (vùng lõm) | Giảm dương tính giả vùng hố lõm chữ V Warren–Root (trao đổi `matrix → fracture` trong drawdown) |
| 6 | `PSS` | `0.45` | `+1.00` (pha muộn) | Phân biệt với `WBS` theo vị trí thời gian sau IARF và $\Delta p > \Delta p'$; loại trừ xung đột nhân quả với `Constant_Pressure` và trường hợp kênh dẫn |
| 7 | `Constant_Pressure` | `0.34` | `< -0.35` (sụt giảm) | Chỉ kích hoạt khi $\Delta p' > 0$ và độ dốc âm log-log; không kích hoạt giả từ $\Delta p' \le 0$ do tách pha Fair (1981) |
| 8 | `Sealing_Fault` | `0.50` | `0.00` ($2\times$ bình nguyên) | Hỗ trợ nâng ngưỡng khi có bằng chứng nhân đôi đạo hàm pha muộn ($1.65 \le r_{\text{late/mid}} \le 2.55$) |

### Bảng 3.3: Quy tắc phân loại độ tin cậy, phân luồng tự học thực địa và cảnh báo bất định (`PTACoordinatorAgent`)

| Tiêu chí / Nhánh quyết định | Điều kiện logic trong mã nguồn | Nhãn / Trạng thái đầu ra |
|---|---|---|
| Mức tin cậy cao | $S_{\text{agree}} \ge 0.80$ | `HIGH CONFIDENCE` |
| Mức tin cậy trung bình | $0.60 \le S_{\text{agree}} < 0.80$ | `MODERATE CONFIDENCE` |
| Mức tin cậy thấp | $S_{\text{agree}} < 0.60$ | `LOW CONFIDENCE (REQUIRES HUMAN REVIEW)` |
| Nhánh A — Tự học thực địa tự động | $S_{\text{agree}} \ge 0.80 \;\wedge\; \bar{H} \le 0.38 \;\wedge\; D \le 0.20 \;\wedge\; \text{Score}_{\text{phys}} \ge 0.70$ | `Branch_A_Autonomous_Self_Training` |
| Nhánh B — Kỹ sư duyệt và học chủ động | Không thỏa đồng thời 4 điều kiện Nhánh A | `Branch_B_Human_In_The_Loop_Review` |
| Cảnh báo ngoài miền / độ tin cậy thấp | $S_{\text{agree}} < 0.75 \;\vee\; \bar{H} > 0.38 \;\vee\; \text{Score}_{\text{phys}} < 0.65$ | `LOW_CONFIDENCE / POSSIBLE_OOD` |
| Trong miền phân bố đáng tin cậy | Không vi phạm điều kiện cảnh báo trên | `IN_DISTRIBUTION_CONFIDENT` |

Trong đó $\bar{H} = \sum_{k} w_k H_k$ là Entropy trung bình có trọng số của 4 tác tử, $D = \max(0.02,\, 1 - S_{\text{agree}})$ là độ phân kỳ liên tác tử, và $\text{Score}_{\text{phys}}$ là điểm nhất quán độ dốc vật lý từ `PhysicsConsistencyValidator`. Hàm mất mát huấn luyện tại `src/models/pinn_loss.py` đã được định danh minh bạch là **Hàm mất mát ràng buộc đặc trưng vật lý** (`PhysicsInformedFeatureConstrainedLoss`, giữ alias `PetroleumPINNLoss` để tương thích ngược) do hàm này phạt sai lệch độ dốc/nhân quả đặc trưng thay vì giải phần dư phương trình vi phân đạo hàm riêng (PDE residual).

---

## 4.3. Quy chuẩn xuất tệp Excel kiểm thử kỹ sư Native

Tệp Excel kiểm thử (`verification_[well_name].xlsx`, sinh bởi `src/utils/excel_exporter.py`) chỉ chứa dữ liệu thực nghiệm, các cột tính toán kỹ thuật bằng **công thức Excel gốc (`native formula`)** và biểu đồ `openpyxl.chart.ScatterChart` nhúng sẵn. Mô-đun hỗ trợ 4 chế độ tùy biến `export_options`: `auto` (mặc định bật đầy đủ), `full`, `compact` (chỉ giữ cốt lõi) và `custom` (bật/tắt từng khối).

| Sheet | Tên trang tính trong tệp `.xlsx` | Nội dung chính | Biểu đồ native |
|---|---|---|---|
| Sheet 1 | `Du_Lieu_Va_Tinh_Toan` | Dữ liệu $\Delta t, \Delta p, \Delta p'$, đạo hàm thô kiểm chứng, thời gian tương đương Agarwal/Horner, kênh `bourdet_raw` và cờ đạo hàm không dương (`15` cột `A`–`O`) | `ScatterChart` Log-Log cơ số 10 đặt tại ô `O2` |
| Sheet 2 | `Ket_Qua_Thong_So_Via` | Bảng 12 thông số vỉa (`70.6` theo $\ln t_e$, dòng `2`–`13`) và Bảng Master Spec 15 chỉ tiêu đầu vào/đầu ra (`162.6` theo $\log_{10} t_e$, dòng `16`–`31`), kèm cận `95% CI` | — |
| Sheet 3 | `Xac_Suat_Dong_Chay` | Ma trận xác suất **4 tác tử**, trọng số động Shannon Entropy (dòng `12`–`16`), cổng vật lý, ngưỡng hiệu chuẩn, khối tham chiếu `Fixed-Weight Reference` (dòng `18`–`26`) và khối kiểm định tự học/OOD (dòng `28`–`32`) | — |
| Sheet 4 | `Khai_Thac_Nodal` | Đường cong `IPR`–`VLP`, chênh áp nút, chỉ số năng suất `PI`, đạo hàm rời rạc `dIPR/dq`, `dVLP/dq` và kiểm tra điều kiện ổn định giao điểm (`9` cột `A`–`I`) | `ScatterChart` `IPR`–`VLP` đặt tại ô `K2` |

### 4.3.1. Sheet 1 — `Du_Lieu_Va_Tinh_Toan`

#### Bảng 4.1: Cấu trúc cột dữ liệu và công thức Excel native trong Sheet 1 (`15` cột `A`–`O`)

*(Minh họa công thức ở hàng dữ liệu `2` và `3`; với hàng `2`, các công thức sai phân lùi khởi tạo lần lượt là `H2 = =0.0`, `I2 = =1.0`, `J2 = =C2`, `K2 = =0.0`.)*

| Cột | Tiêu đề cột thực tế trong Excel | Công thức Excel native (dòng `i = 3`, tương tự cho các dòng sau) | Mô tả kỹ thuật / biểu thức toán học |
|---|---|---|---|
| `A` | `Thoi_Gian_dt_hr` | Dữ liệu thực nghiệm đầu vào | Chuỗi thời gian thử giếng $\Delta t$ (giờ) |
| `B` | `Chenh_Ap_dp_psi` | Dữ liệu thực nghiệm đầu vào | Biến thiên áp suất đáy giếng $\Delta p$ (psi) |
| `C` | `Dao_Ham_Bourdet_psi` | Dữ liệu thực nghiệm đầu vào (`processed`) | Đạo hàm Bourdet thích nghi $\Delta p' = \frac{d\Delta p}{d\ln t_e}$ (psi) |
| `D` | `Log10_dt` | `=LOG10(MAX(0.000000000001, A3))` | $\log_{10}(\Delta t)$ có chặn dưới $10^{-12}$ tránh lỗi `#NUM!` |
| `E` | `Log10_dp` | `=LOG10(MAX(0.000000000001, B3))` | $\log_{10}(\Delta p)$ |
| `F` | `Log10_Dao_Ham` | `=LOG10(MAX(0.000000000001, C3))` | $\log_{10}(\Delta p')$ |
| `G` | `Ty_So_dp_chia_derv` | `=B3/MAX(0.000000000001, C3)` | Tỷ số $\Delta p / \Delta p'$ (phân biệt `WBS`, `Fracture_Linear`, `Bilinear`, `PSS`) |
| `H` | `Do_Doc_Dao_Ham_LogLog` | `=(F3-F2)/MAX(0.000001, (D3-D2))` | Độ dốc đạo hàm $m = \Delta\log_{10}\Delta p' / \Delta\log_{10}\Delta t$ |
| `I` | `Do_Doc_Chenh_Ap_LogLog` | `=(E3-E2)/MAX(0.000001, (D3-D2))` | Độ dốc chênh áp $\Delta\log_{10}\Delta p / \Delta\log_{10}\Delta t$ |
| `J` | `Dao_Ham_Tho_Kiem_Chung_psi` | `=A3*(B3-B2)/MAX(0.000001, (A3-A2))` | Đạo hàm sai phân thô rời rạc để kiểm chứng |
| `K` | `Do_Lech_Bourdet_vs_Tho_Phan_Tram` | `=ABS(J3-C3)/MAX(0.000001, C3)*100` | Sai lệch phần trăm $\delta = \frac{|\Delta p'_{\text{thô}} - \Delta p'|}{\Delta p'}\times 100\%$ |
| `L` | `Thoi_Gian_Tuong_Duong_Agarwal_hr` | `=(tp*A3)/(tp+A3)` *(ghi giá trị số `t_producing_hr`, mặc định `120.0`)* | Thời gian tương đương Agarwal $\Delta t_e = \frac{t_p\Delta t}{t_p + \Delta t}$ |
| `M` | `Ty_So_Thoi_Gian_Horner` | `=(tp+A3)/MAX(0.000001, A3)` | Tỷ số thời gian Horner $(t_p + \Delta t)/\Delta t$ |
| `N` | `Dao_Ham_Bourdet_Tho_Raw_psi` | Dữ liệu kênh gốc `bourdet_raw` | Bảo toàn nguyên trạng các điểm $\Delta p' \le 0$ (phát hiện tách pha Fair, 1981) |
| `O` | `Co_Dao_Ham_Khong_Duong` | `=IF(N3<=0, 1, 0)` | Cờ nhị phân đánh dấu vị trí đạo hàm không dương (`1`: $\Delta p' \le 0$) |

### 4.3.2. Sheet 2 — `Ket_Qua_Thong_So_Via`

Sheet 2 chuẩn hóa tập trung hằng số vật lý tại `src/utils/pta_constants.py` cho 3 hệ đơn vị (`Field` US Oilfield với `70.6` cho bình nguyên Bourdet theo $\ln t_e$ và `162.6` cho độ dốc bán logarit theo $\log_{10} t_e$; `SI`; `Petrobras_Metric` với `9.517`). Cột `G` (`Can_Duoi_95CI_Min`) và cột `H` (`Can_Tren_95CI_Max`) sử dụng công thức `=C{r}*(1-rel_unc)` và `=C{r}*(1+rel_unc)` (riêng `S` tại dòng `4` cộng/trừ thêm biên `0.25*rel_unc`).

#### Bảng 4.2a: Bảng thông số vỉa chính và công thức Excel native (Sheet 2, dòng `2`–`13`)

| Dòng | Thông số | Ký hiệu (`B`) | Đơn vị (`D`) | Biểu thức khái niệm (`E`) | Công thức Excel trực tiếp (`F`) |
|---:|---|---|---|---|---|
| `2` | Độ dẫn vỉa (Bourdet $\ln t_e$) | `kh` | `mD.ft` | `kh = 70.6 * q * B * mu / dp'_IARF (ln t_e)` | `=70.6*q*B*mu/MAX(0.0001, MEDIAN(Du_Lieu_Va_Tinh_Toan!C2:C{n}))` |
| `3` | Độ thấm hiệu dụng | `k` | `mD` | `k = kh / h` | `=C2/h` |
| `4` | Hệ số tổn thất đáy giếng | `S` | `vo thu nguyen` | `S = 1.151 * [(dp_1hr/m) - log10(k/(phi*mu*ct*rw^2)) + 3.23]` | `=C4` *(công thức giải tích đầy đủ tại `F19`)* |
| `5` | Hệ số tích trữ giếng | `C` | `bbl/psi` | `C = (q * B / 24) * (dt / dp)_WBS` | `=C5` |
| `6` | Hệ số tích trữ không thứ nguyên | `C_D` | `vo thu nguyen` | `C_D = 0.8936 * C / (phi * ct * h * rw^2)` | `=0.8936*C5/(phi*ct*h*rw^2)` |
| `7` | Thông số nhóm không thứ nguyên | `C_D * e^(2S)` | `vo thu nguyen` | `C_D * e^(2S) = C_D * exp(2*S)` | `=C6*EXP(2*C4)` |
| `8` | Bán kính khảo sát cực đại | `r_inv` | `ft` | `r_inv = 0.029 * sqrt(k * t_max / (phi * mu * ct))` | `=0.029*SQRT(C3*MAX(Du_Lieu_Va_Tinh_Toan!A2:A{n})/(phi*mu*ct))` |
| `9` | Bán kính giếng biểu kiến | `r_wa` | `ft` | `r_wa = rw * exp(-S)` | `=rw*EXP(-C4)` |
| `10` | Chiều dài nửa nứt nẻ thủy lực | `x_f` | `ft` | `x_f = (4.064 * q * B / (h*sqrt(k))) * sqrt(mu/(phi*ct)) / m_linear` | `=C10` |
| `11` | Tỷ số trữ năng nứt nẻ | `omega` | `vo thu nguyen` | `omega = (phi * ct)_f / [(phi * ct)_f + (phi * ct)_m]` | `=C11` |
| `12` | Hệ số trao đổi `matrix -> fracture` | `lambda` | `vo thu nguyen` | `lambda = alpha * rw^2 * (k_m / k_f)` | `=C12` |
| `13` | Khoảng cách tới biên đứt gãy | `L_f` | `ft` | `L_f = 0.01217 * sqrt(k * dt_fault / (phi * mu * ct))` | `=C13` |

*(Ghi chú: `{n} = num_rows + 1`; các đại lượng `q, B, mu, h, phi, ct, rw` được điền trực tiếp giá trị số từ bộ thông số đầu vào `input_deck` vào biểu thức Excel khi xuất tệp.)*

#### Bảng 4.2b: Bảng thông số đầu vào và công thức giải tích Master Spec (Sheet 2, dòng `16`–`31`)

| Dòng | Thông số đầu vào (`A`, `C`) | Ký hiệu (`B`) | Đơn vị (`D`) | Chỉ tiêu giải tích Master (`E`) | Công thức Excel Master Spec (`F`) |
|---:|---|---|---|---|---|
| `17` | Lưu lượng khai thác `q` | `q` | `STB/D` | Năng suất dẫn vỉa `kh` (`mD.ft`) | `=162.6*C17*C18*C19/MAX(0.001, C25)` |
| `18` | Hệ số thể tích thành hệ `Bo` | `B_o` | `RB/STB` | Độ thấm hiệu dụng `k` (`mD`) | `=F17/MAX(0.1, C20)` |
| `19` | Độ nhớt chất lưu vỉa `mu` | `mu` | `cp` | Hệ số Skin `S` | `=1.1513*((C26/MAX(0.001, C25))-LOG10(F18/(C21*C19*C22*(C23^2)))+3.2275)` |
| `20` | Chiều dày hiệu dụng vỉa `h` | `h` | `ft` | Hệ số trữ giếng `C_D` | `=0.8935*C24/(C21*C22*C20*(C23^2))` |
| `21` | Độ xốp hiệu dụng `phi` | `phi` | `phan_thap_phan` | Bán kính ảnh hưởng `r_inv` (`ft`) | `=0.029*SQRT(F18*MAX(Du_Lieu_Va_Tinh_Toan!A2:A{n})/(C21*C19*C22))` |
| `22` | Độ nén tổng cộng `ct` | `c_t` | `1/psi` | Độ dốc bán logarit `m` (`psi/cycle`) | `=2.302585*C27` |
| `23` | Bán kính giếng khoan `rw` | `r_w` | `ft` | Biên độ bất định tương đối `UQ` | `=MIN(0.35, MAX(0.04, 1.96*C28))` |
| `24` | Hệ số tích trữ lòng giếng `C` | `C` | `bbl/psi` | Bán kính giếng biểu kiến `r_wa` (`ft`) | `=C23*EXP(-F19)` |
| `25` | Độ dốc bán logarit `m_IARF` | `m_IARF` | `psi/cycle` | Tỷ số `kh` trên `mu` (`mD.ft/cp`) | `=F17/MAX(0.001, C19)` |
| `26` | Chênh áp tại 1 giờ `dp_1hr` | `dp_1hr` | `psi` | Chỉ số năng suất lý thuyết `J` | `=0.00708*F17/(C18*C19*MAX(1.5, 7.5+F19))` |
| `27` | Mức đạo hàm phẳng `dp'_IARF` | `dp'_IARF` | `psi` | Áp suất tiêu hao do Skin `dp_skin` | `=0.8686*C25*F19` |
| `28` | Độ phân kỳ giữa các tác tử AI | `Discrepancy` | `vo_thu_nguyen` | Mức độ đồng thuận AI (`%`) | `=(1-C28)*100` |
| `29` | Kích thước lưới mô phỏng Petrel `dx` | `dx_grid` | `ft` | Bán kính đẳng giá lưới Peaceman `r_o` (`ft`) | `=0.28*SQRT((0.85^0.5)*(C29^2)+(1/0.85^0.5)*(C29^2))/((0.85^0.25)+(1/0.85^0.25))` |
| `30` | Kích thước khối ma trận CMG `Lx` | `Lx_cmg` | `ft` | Hệ số dẫn truyền giếng ECLIPSE `Tw` | `=0.00708*SQRT(F18*F18*0.85)*C20/MAX(0.15, LN(MAX(1.05, F29/C23))+F19)` |
| `31` | Hệ số hình dạng Kazemi CMG | `sigma_base` | `1/ft2` | Hệ số hình dạng Kazemi `sigma` (`1/ft2`) | `=4*(2/(C30^2)+1/(20^2))` |

*(Ghi chú kỹ thuật: hằng số `FIELD_CD_CONST = 5.614583333 / (2π) = 0.893588...` được làm tròn thành `0.8936` ở `F6` và `0.8935` ở `F20`; cận dưới/trên `95% CI` tại `G17:H31` tính bằng `=F{r}*(1-$F$23)` và `=F{r}*(1+$F$23)`. Độ sai lệch giữa kết quả tính trong ứng dụng và Excel trên tập kiểm tra phòng sạch đạt `1.11e-16`.)*

### 4.3.3. Sheet 3 — `Xac_Suat_Dong_Chay`

Sheet 3 đã gỡ bỏ hoàn toàn trọng số cố định cũ `0.35 / 0.40 / 0.25` khỏi vai trò kết quả chính, thay bằng ma trận đầy đủ **4 tác tử**, trọng số động Shannon Entropy tính trực tiếp bằng công thức Excel tại dòng `12`–`16`, điều chỉnh cổng vật lý và ngưỡng hiệu chuẩn theo từng lớp.

#### Bảng 4.3a: Ma trận xác suất 4 tác tử và công thức Excel native trong Sheet 3 (dòng `2`–`10`, `15` cột `A`–`O`)

| Cột | Tiêu đề cột thực tế trong Excel | Công thức Excel native (dòng `2`, tương tự đến dòng `9`) | Mô tả / ý nghĩa kỹ thuật |
|---|---|---|---|
| `A` | `Che_Do_Dong_Chay` | Giá trị tên lớp (`8` chế độ) | `WBS`, `Fracture_Linear`, `Bilinear`, `IARF`, `Dual_Porosity`, `PSS`, `Constant_Pressure`, `Sealing_Fault` |
| `B` | `ResNet1D_Calib_Prob` | Dữ liệu xác suất đầu vào | Xác suất sau Temperature Scaling của `SE-ResNet-1D` |
| `C` | `Transformer1D_Calib_Prob` | Dữ liệu xác suất đầu vào | Xác suất sau Temperature Scaling của `Transformer-1D` |
| `D` | `Mamba1D_Calib_Prob` | Dữ liệu xác suất đầu vào | Xác suất sau Temperature Scaling của `Bi-Mamba-1D` |
| `E` | `WaveletKAN1D_Calib_Prob` | Dữ liệu xác suất đầu vào | Xác suất sau Temperature Scaling của `Wavelet-KAN-1D` |
| `F` | `Pre_Gate_Entropy_Ensemble` | `=$B$16*B2+$C$16*C2+$D$16*D2+$E$16*E2` | Xác suất đồng thuận 4 tác tử theo trọng số động Shannon Entropy |
| `G` | `Physics_Gate_Delta` | Dữ liệu hiệu chỉnh cổng vật lý | Chênh lệch $\Delta_{\text{gate},c} = P_{\text{final},c} - P_{\text{pre},c}$ |
| `H` | `Final_Consensus_Prob` | `=F2+G2` | Xác suất kết luận cuối cùng khớp `PTACoordinatorAgent` |
| `I` | `Calibrated_Threshold` | Giá trị ngưỡng từ `v4_calibration.json` | Ngưỡng tối ưu riêng theo từng lớp $\theta_c^{\text{eff}}$ |
| `J` | `Nhan_Ket_Luan_0_hoac_1` | `=IF(H2>=I2, 1, 0)` | Nhãn nhị phân kết luận (`1`: xác định có mặt, `0`: không) |
| `K` | `Xep_Hang_Xac_Suat` | `=RANK(H2, $H$2:$H$9)` | Xếp hạng giảm dần độ tin cậy trong 8 chế độ |
| `L` | `Trang_Thai_Danh_Gia` | `=IF(J2=1, "XAC_DINH", "KHONG")` | Trạng thái kết luận dạng văn bản ngắn |
| `M` | `Do_Lech_Max_Min_4_Model` | `=MAX(B2:E2)-MIN(B2:E2)` | Biên độ phân tán cực đại giữa 4 tác tử |
| `N` | `Do_Doc_Ly_Thuyet_m` | Giá trị lý thuyết từ `THEORETICAL_REGIME_SLOPES` | Độ dốc lý thuyết đặc trưng từng lớp trên đồ thị Log-Log |
| `O` | `Diem_Nhat_Quan_Vat_Ly_Slope` | Giá trị từ `PhysicsConsistencyValidator` | Điểm nhất quán vật lý theo độ dốc thực đo $\in [0, 1]$ |
| **Dòng `10`** | `TONG_HOP_THONG_KE` | `=AVERAGE(B2:B9)`..`=AVERAGE(I2:I9)`, `=SUM(J2:J9)`, `=AVERAGE(M2:M9)`, `=AVERAGE(O2:O9)` | Hàng tổng hợp trung bình xác suất/độ lệch và tổng số chế độ đạt ngưỡng |

#### Bảng 4.3b: Khối tham số điều phối 4 tác tử và công thức trọng số động Shannon Entropy (Sheet 3, dòng `12`–`16`)

| Dòng | Tham số (`A`) | `ResNet1D` (`B`) | `Transformer1D` (`C`) | `Mamba1D` (`D`) | `WaveletKAN1D` (`E`) | `Tong_Kiem_Tra` (`F`) |
|---:|---|---|---|---|---|---|
| `13` | `Temperature_Scaling_T` | $T_r$ (`2.00`) | $T_t$ (`1.30`) | $T_m$ (`1.175`) | $T_{k_a}$ (`1.025`) | `=AVERAGE(B13:E13)` |
| `14` | `Shannon_Entropy_H_k` | $H_r$ | $H_t$ | $H_m$ | $H_{k_a}$ | `=B16*B14+C16*C14+D16*D14+E16*E14` |
| `15` | `Base_Prior_x_Exp(-1.5*H_k)` | `=0.30*EXP(-1.5*B14)` | `=0.35*EXP(-1.5*C14)` | `=0.20*EXP(-1.5*D14)` | `=0.15*EXP(-1.5*E14)` | `=SUM(B15:E15)` |
| `16` | `Dynamic_Entropy_Weight_w_k` | `=B15/$F$15` | `=C15/$F$15` | `=D15/$F$15` | `=E15/$F$15` | `=SUM(B16:E16)` |

#### Bảng 4.3c: Khối đối chiếu tham chiếu tách biệt (`Fixed-Weight Reference`, Sheet 3, dòng `18`–`26`)

| Cột | Tiêu đề cột | Công thức Excel native (ứng với dòng nguồn `src_r = 2..9`) | Ghi chú |
|---|---|---|---|
| `A` | `Fixed-Weight Reference (Che Do)` | Tên 8 chế độ dòng chảy | Khối tách biệt chỉ để đối chiếu, không dùng làm kết quả chính |
| `B` | `Fixed_4Agent_0.30_0.35_0.20_0.15` | `=0.30*B{src_r}+0.35*C{src_r}+0.20*D{src_r}+0.15*E{src_r}` | Tổ hợp trọng số cơ sở cố định 4 tác tử |
| `C` | `Fixed_3Agent_Legacy_0.35_0.40_0.25` | `=0.35*B{src_r}+0.40*C{src_r}+0.25*D{src_r}` | Tổ hợp trọng số 3 tác tử cũ để so sánh lịch sử |

#### Bảng 4.3d: Khối kiểm định phân luồng tự học và cảnh báo OOD (Sheet 3, dòng `28`–`32`)

| Dòng | Chỉ số (`A`) | Ngưỡng chuẩn (`C`) | Công thức kiểm định (`D`) | Công thức trạng thái (`E`) |
|---:|---|---:|---|---|
| `29` | `Shannon_Entropy_Trung_Binh_H` | `0.38` | `=F14` | `=IF(D29<=C29, "DAT_CHUAN_TIN_CAY", "LOW_CONFIDENCE_OOD")` |
| `30` | `Do_Phan_Ky_Toi_Da_Discrepancy` | `0.20` | `=MAX(M2:M9)` | `=IF(D30<=C30, "DAT_CHUAN_NHANH_A", "CAN_KY_SU_DUYET")` |
| `31` | `Diem_Nhat_Quan_Vat_Ly_Score_Phys` | `0.70` | `=AVERAGE(O2:O9)` | `=IF(D31>=C31, "DAT_CHUAN_VAT_LY", "CANH_BAO_DO_DOC")` |
| `32` | `Do_Chinh_Xac_Replay_Pool_Guardrail` | `0.88` | `=B32` | `=IF(D32>=C32, "AN_TOAN_KHONG_ROLLBACK", "KICH_HOAT_AUTO_ROLLBACK")` |

### 4.3.4. Sheet 4 — `Khai_Thac_Nodal`

Thay vì chỉ kiểm tra thô `IPR >= VLP` như báo cáo cũ, Sheet 4 và mô-đun `src/production/nodal_analysis.py` bổ sung đạo hàm rời rạc và kiểm định ổn định động lực học tại mọi giao điểm theo điều kiện $\frac{dP_{wf,\text{VLP}}}{dq} > \frac{dP_{wf,\text{IPR}}}{dq}$. Trong lõi phần mềm, `NodalAnalysisSolver.solve()` quét liên tục bằng lưới lai log–linear kết hợp tìm nghiệm `brentq` và trả về đúng 1 trong 4 trạng thái: `NO_INTERSECTION`, `UNSTABLE_ONLY`, `MULTIPLE_INTERSECTIONS` (chọn điểm ổn định lưu lượng cao nhất), hoặc `STABLE_OPERATING_POINT`.

#### Bảng 4.4: Cấu trúc cột và công thức Excel native trong Sheet 4 (`9` cột `A`–`I`)

| Cột | Tiêu đề cột thực tế trong Excel | Công thức Excel native (dòng `3`; tại dòng `2`: `G2=0`, `H2=0`, `I2="MOC_DAU"`) | Biểu thức toán học / mô tả |
|---|---|---|---|
| `A` | `Luu_Luong_q_STBD` | Dữ liệu dải lưu lượng | Dải lưu lượng khảo sát $q$ (STB/d) |
| `B` | `Ap_Suat_Day_Gieng_IPR_psi` | Dữ liệu / mô hình IPR | $P_{wf,\text{IPR}}(q)$ (psi) |
| `C` | `Ap_Suat_Day_Gieng_VLP_psi` | Dữ liệu / mô hình VLP | $P_{wf,\text{VLP}}(q)$ (psi) |
| `D` | `Chenh_Lech_Ap_Suat_IPR_VLP_psi` | `=B3 - C3` | $\Delta P_{\text{node}} = P_{wf,\text{IPR}} - P_{wf,\text{VLP}}$ |
| `E` | `Trang_Thai_Khai_Thac` | `=IF(D3>=0, "IPR>=VLP", "IPR<VLP")` | So sánh quan hệ cung–cầu tại từng mức lưu lượng |
| `F` | `Chi_So_PI_STBD_psi` | `=IF(A3>0, A3/MAX(1, ($B$2 - B3)), 0)` | Chỉ số năng suất biểu kiến $J = q / (P_R - P_{wf,\text{IPR}})$ |
| `G` | `Dao_Ham_dIPR_dq` | `=(B3-B2)/MAX(0.0001, A3-A2)` | Độ dốc rời rạc $\frac{dP_{wf,\text{IPR}}}{dq}$ |
| `H` | `Dao_Ham_dVLP_dq` | `=(C3-C2)/MAX(0.0001, A3-A2)` | Độ dốc rời rạc $\frac{dP_{wf,\text{VLP}}}{dq}$ |
| `I` | `Kiem_Tra_On_Dinh_Nut` | `=IF((D2*D3<=0), IF(H3>G3, "GIAO_DIEM_ON_DINH", "GIAO_DIEM_KHONG_ON_DINH"), "KHONG_GIAO")` | Phát hiện đổi dấu qua giao điểm và kiểm tra ổn định $\frac{dP_{wf,\text{VLP}}}{dq} > \frac{dP_{wf,\text{IPR}}}{dq}$ |

---

## CHƯƠNG 5 — BẢNG KẾT QUẢ KIỂM ĐỊNH ĐỊNH LƯỢNG VÀ ĐỘ CHÍNH XÁC MỚI NHẤT

> Ghi chú truy vết thay thế số liệu cũ: các bảng `Bảng 5.1` (`100/100 Full Match` Phiên `#11` của hệ 3 tác tử) và `Bảng 5.2` (cộng nhầm `106/100` tệp) trong bản báo cáo cũ đã được thay thế hoàn toàn bằng số liệu kiểm định độc lập mới nhất trên **tập kiểm thử mù khóa cứng `locked_blind_test` (`n = 1.501` tệp duy nhất)**, được chia nhóm theo cấp giếng/mô hình từ kho `10.000` giếng đã kiểm toán (`6.980 train / 1.519 val / 1.501 locked_blind_test`, `overlap = 0` trên cả 5 khóa rò rỉ `sample_id`, `well_id`, `model_id`, `sha256`, `curve_hash`; mã băm manifest `d66ccd3fcacb5c77fde6303ece206243fefb983c7b204460754b826353110f8d`).
> - Các mô hình PTA (trừ `Gemma 4` để dành huấn luyện riêng trên Colab khi có yêu cầu) được **huấn luyện sạch cục bộ từ đầu trên `NVIDIA GeForce RTX 4060`** (`train=6.980`, chọn checkpoint và hiệu chuẩn `Temperature Scaling` + ngưỡng lớp chỉ trên `val=1.519`, không đọc `locked_blind_test=1.501` trong suốt quá trình huấn luyện/hiệu chuẩn). Đánh giá mù thực hiện trên thiết bị `cuda` với các trọng số `best_resnet1d.pth`, `best_transformer.pth`, `best_mamba1d.pth`, `best_wavelet_kan1d.pth` và `data/v4_calibration.json` (`v4.2_Local_RTX4060_Clean_Audited`). Cổng vật lý `apply_v4_physics_regime_gate` được giữ nguyên không tinh chỉnh trên tập mù; cả kết quả trước cổng lẫn sau cổng đều được báo cáo minh bạch.
> - Phiên `#11` (`100/100`) trước đây là kết quả trùng mẫu (`in-sample`), còn sai số `kh = 0.478%` trong kịch bản `run_1000_datasets_v4_session.py` phát sinh từ vòng lặp tuần hoàn giữa giá trị dự đoán và giá trị chuẩn.

### Bảng 5.1: Kết quả thực nghiệm định lượng và nghiên cứu triệt tiêu hệ đa tác tử 4 mạng trên tập kiểm thử mù (`n = 1.501`, huấn luyện cục bộ `RTX 4060`)

| STT | Cấu hình mô hình / Hệ tác tử | `n` | Full Match (%) | Wilson 95% CI (%) | Sample-wise Jaccard (%) | Macro-F1 (%) | Micro-F1 (%) | Micro Precision (%) | Micro Recall (%) | Brier Score | ECE | Ghi chú |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `SE-ResNet-1D` đơn lẻ (`raw th=0.50`) | `1.501` | `78.41` | `[76.26, 80.42]` | `92.73` | `92.31` | `95.58` | `95.62` | `95.54` | `0.02764` | `0.02278` | Tác tử đơn lẻ tốt nhất |
| 2 | `Transformer-1D` đơn lẻ (`raw th=0.50`) | `1.501` | `78.21` | `[76.06, 80.23]` | `92.74` | `92.30` | `95.65` | `96.16` | `95.15` | `0.02490` | `0.01071` | Tác tử đơn lẻ |
| 3 | `Bi-Mamba-1D` đơn lẻ (`raw th=0.50`) | `1.501` | `77.35` | `[75.16, 79.39]` | `92.43` | `92.00` | `95.42` | `95.44` | `95.40` | `0.02538` | `0.00727` | Tác tử đơn lẻ |
| 4 | `Wavelet-KAN-1D` đơn lẻ (`raw th=0.50`) | `1.501` | `75.82` | `[73.59, 77.91]` | `91.79` | `90.75` | `94.96` | `94.60` | `95.33` | `0.02929` | `0.00775` | Tác tử đơn lẻ |
| 5 | `Fixed 3-Agent` (`0.35/0.40/0.25`, `raw th=0.50`) | `1.501` | `80.28` | `[78.19, 82.21]` | `93.45` | `93.35` | `96.08` | `96.36` | `95.80` | `0.02166` | `0.00400` | Tham chiếu 3 tác tử cũ |
| 6 | `Fixed 4-Agent Uniform` (`0.25` đều, `raw th=0.50`) | `1.501` | `80.81` | `[78.74, 82.73]` | `93.70` | `93.67` | `96.22` | `96.33` | `96.11` | `0.02170` | `0.00265` | Tham chiếu trung bình đều |
| 7 | `Fixed 4-Agent Prior` (`0.30/0.35/0.20/0.15`, `raw th=0.50`) | `1.501` | `80.81` | `[78.74, 82.73]` | `93.68` | `93.62` | `96.23` | `96.47` | `95.99` | `0.02157` | `0.00366` | Trọng số cơ sở cố định |
| 8 | `4-Agent Entropy Coordinator` (`raw th=0.50`) | `1.501` | `80.81` | `[78.74, 82.73]` | `93.67` | `93.52` | `96.21` | `96.37` | `96.05` | `0.02159` | `0.00420` | Trước cổng vật lý (thô) |
| 9 | `4-Agent Entropy + v4_calibration.json` (trước cổng) | `1.501` | `80.61` | `[78.54, 82.53]` | `93.61` | `93.35` | `96.15` | `96.02` | `96.28` | `0.02161` | `0.00654` | Trước cổng vật lý (đã hiệu chuẩn) |
| 10 | **`4-Agent Entropy + v4_calibration.json + Physics Gate`** | **`1.501`** | **`71.29`** | **`[68.94, 73.52]`** | **`89.23`** | **`90.58`** | **`94.30`** | **`96.18`** | **`92.50`** | **`0.02899`** | **`0.01589`** | **Cấu hình vận hành hiện hành** |
| 11 | `4-Agent Entropy + Val-Only PostHoc Calib + Physics Gate` | `1.501` | `71.29` | `[68.94, 73.52]` | `89.23` | `90.58` | `94.30` | `96.18` | `92.50` | `0.02899` | `0.01589` | Trùng `v4_calibration.json` (đều fit chỉ trên `val`) |
| 12 | `4-Agent Entropy` (**`BCE-Only`, KHÔNG Physics Loss**, `raw th=0.50`) | `1.501` | `81.48` | `[79.43, 83.36]` | `93.92` | `93.85` | `96.37` | `96.52` | `96.22` | `0.02103` | `0.00390` | Đối chứng huấn luyện sạch trên cùng `train` split |

#### Bảng 5.1b: Chỉ số kiểm chứng bổ trợ của hệ thống hiện hành (`v4.2`)

| Nhóm kiểm định | Chỉ tiêu đo lường | Kết quả thực tế |
|---|---|---|
| Phân rã lỗi đa nhãn (`n = 1.501`, cấu hình vận hành #10) | `exact / over-predicted / under-predicted / mixed` | `1.070 / 107 / 265 / 59` (`Hamming Loss = 0.0443`) |
| Khoảng tin cậy Bootstrap `95% CI` (cấu hình #10) | `Jaccard` / `Macro-F1` / `Micro-F1` | `[88.36, 90.12]%` / `[89.50, 91.62]%` / `[93.76, 94.82]%` |
| Sai số tương đối `k·h` toàn tập có deck (`n = 1.348`) | Trước sửa → Sau sửa (trần `100%`) | `68.767%` → `52.203%` (trung vị `52.714%`) |
| Sai số tương đối `k·h` nhóm Petrobras Metric (`n = 483`) | Trước sửa (`70.6`) → Sau sửa (`9.517`) | `83.828%` → `31.748%` (**trung vị `3.914%`**) |
| Sai số tương đối `k·h` nhóm tổng hợp hiệu chuẩn (`n = 865`) | Trước sửa → Sau sửa | `60.357%` → `63.624%` (trung vị `71.961%`) |
| Mạng phân cấp `HierarchicalPTANet v5` (`5.400` đường cong, test `n = 540`) | `Boundary / Well / Reservoir Acc / 8-Regime FM` | **`89.26%`** (Macro-F1 `88.72%`) / `60.00%` / `59.81%` / `54.81%` |
| Tương đương `ONNX FP32` (`4` mạng) | `max |Δlogit|` / đồng thuận nhãn | `3.3e-6` đến `9.5e-6` / **`100.0%`** cả 4 mạng |
| Tương đương `ONNX INT8` (`4` mạng) | `max |Δlogit|` / đồng thuận nhãn | `0.1222`–`0.2474` / **`100.0%`** cả 4 mạng (kể cả `Bi-Mamba-1D`) |
| Đồng bộ công thức Excel gốc vs Ứng dụng | Sai lệch tuyệt đối cực đại (`clean-room`) | `1.11 × 10⁻¹⁶` |
| Kiểm thử hồi quy toàn hệ thống (`pytest tests/ -v`) | Lượt chạy mới nhất (`2026-12-26`, gồm fallback CPU `v5`) | **`183 passed, 0 failed, 3 warnings`** (`99.22 s`) |
| Xác thực chữ ký số bản quyền (`BabyLeeSiniuchi`) | `Ed25519 RFC 8032 + SHA-256` (`BLS-209A-FE83-B5FB-F19E`) | **`VERIFIED 127 / 127` tệp** |
| Thời gian đánh giá mù `1.501` giếng (`cuda`) | `scripts/run_ablation_and_blind_test.py` | `48.44 s` |

---

### Bảng 5.2: Đánh giá hiệu năng và độ chính xác chi tiết theo 8 chế độ dòng chảy, nguồn dữ liệu và tổ hợp kịch bản (`locked_blind_test`, `n = 1.501`)

#### Bảng 5.2a: Độ chính xác theo từng lớp trong 8 chế độ dòng chảy (cấu hình #10: `4-Agent Entropy + v4_calibration.json + Physics Gate`)

| STT | Chế độ dòng chảy | Support `(+)` | Support `(-)` | `TP` | `FP` | `TN` | `FN` | Precision (%) | Recall (%) | F1 (%) | Brier Score |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `WBS` | `1.501` | `0` | `1.393` | `0` | `0` | `108` | `100.00` | `92.80` | `96.27` | `0.03803` |
| 2 | `Fracture_Linear` | `181` | `1.320` | `172` | `6` | `1.314` | `9` | `96.63` | `95.03` | `95.82` | `0.00917` |
| 3 | `Bilinear` | `104` | `1.397` | `99` | `4` | `1.393` | `5` | `96.12` | `95.19` | `95.65` | `0.00426` |
| 4 | `IARF` | `1.501` | `0` | `1.501` | `0` | `0` | `0` | `100.00` | `100.00` | `100.00` | `0.00000` |
| 5 | `Dual_Porosity` | `377` | `1.124` | `297` | `70` | `1.054` | `80` | `80.93` | `78.78` | `79.84` | `0.06779` |
| 6 | `PSS` | `279` | `1.222` | `257` | `10` | `1.212` | `22` | `96.25` | `92.11` | `94.14` | `0.01612` |
| 7 | `Constant_Pressure` | `189` | `1.312` | `121` | `20` | `1.292` | `68` | `85.82` | `64.02` | `73.33` | `0.03913` |
| 8 | `Sealing_Fault` | `626` | `875` | `561` | `65` | `810` | `65` | `89.62` | `89.62` | `89.62` | `0.05741` |
| — | **Total Unique Files** | **`1.501`** | — | — | — | — | — | — | — | — | **`0.02899`** |

> Lưu ý đa nhãn: Tổng lượt `Support (+)` qua 8 chế độ là `4.758` lượt, lớn hơn `Total Unique Files = 1.501` vì mỗi giếng thử vỉa có thể chứa đồng thời nhiều chế độ dòng chảy. Trong cấu hình sau cổng vật lý, `WBS` có `108` âm tính giả (`FN`, chủ yếu ở nhóm `benchmark_digitized`) và `Constant_Pressure` có `68` `FN`; trước cổng vật lý (`raw th=0.50`), hội đồng 4 mạng đạt `Full Match = 80.81%`, `Jaccard = 93.67%`, `Macro-F1 = 93.52%`. So với `BCE-Only` (`81.48%`), hàm mất mát có ràng buộc độ dốc/nhân quả (`80.81%`) đạt `val` đơn lẻ tốt hơn cho `ResNet` (`81.70%` vs `80.78%`) và `Wavelet-KAN` (`75.91%` vs `74.72%`), trong khi `BCE-Only` nhỉnh hơn `+0.67` điểm phần trăm trên tổ hợp 4 mạng ở tập mù.

#### Bảng 5.2b: Đánh giá hiệu năng tách theo nhóm nguồn dữ liệu (`source_type`) trên `locked_blind_test` (`n = 1.501`)

| Nhóm nguồn dữ liệu (`source_type`) | Số tệp duy nhất | Full Match (tệp / %) | Wilson 95% CI (%) | Jaccard (%) | Macro-F1 (%) | Micro-F1 (%) | Brier Score | ECE | Phân rã lỗi (`exact / over / under / mixed`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| `real_field` | `19` | `11 / 19` (`57.89%`) | `[36.28, 76.86]` | `83.33` | `25.00` | `87.36` | `0.04581` | `0.08694` | `11 / 8 / 0 / 0` |
| `benchmark_digitized` | `610` | `494 / 610` (`80.98%`) | `[77.68, 83.90]` | `91.05` | `59.83` | `96.22` | `0.01653` | `0.02443` | `494 / 0 / 103 / 13` |
| `physics_calibrated_synthetic` | `865` | `560 / 865` (`64.74%`) | `[61.50, 67.85]` | `88.09` | `89.82` | `93.24` | `0.03731` | `0.01195` | `560 / 98 / 162 / 45` |
| `analytical` | `7` | `5 / 7` (`71.43%`) | `—` | `—` | `—` | `—` | `—` | `—` | `5 / 1 / 0 / 1` |
| `saphir` (đối chiếu thương mại ngoài) | `0` | — | — | — | — | — | — | — | `PENDING_USER_EXTERNAL_DATA` |
| **Total Unique Files** | **`1.501`** | **`1.070 / 1.501` (`71.29%`)** | **`[68.94, 73.52]`** | **`89.23`** | **`90.58`** | **`94.30`** | **`0.02899`** | **`0.01589`** | **`1070 / 107 / 265 / 59`** |

*(Ghi chú: các chỉ số Jaccard/F1/Brier/ECE của nhóm con nhỏ `analytical (n = 7)` không xuất riêng thành khóa độc lập trong `artifacts/blind_test_results.json` nên được để `—`; số `exact / over / under / mixed` của nhóm này suy ra chính xác từ hiệu số bảo toàn tổng của `overall` trừ ba nhóm còn lại.)*

#### Bảng 5.2c: Phân bố các tổ hợp kịch bản vỉa – biên địa chất không giao nhau trong `locked_blind_test` (`n = 1.501`)

| STT | Tổ hợp chế độ dòng chảy (`regimes_multilabel`) | Số tệp duy nhất (`locked_blind_test`) | Tỷ trọng (%) |
|---:|---|---:|---:|
| 1 | `WBS \| IARF` | `292` | `19.45` |
| 2 | `WBS \| IARF \| Sealing_Fault` | `267` | `17.79` |
| 3 | `WBS \| IARF \| PSS` | `98` | `6.53` |
| 4 | `WBS \| IARF \| Constant_Pressure` | `95` | `6.33` |
| 5 | `WBS \| Dual_Porosity \| IARF` | `95` | `6.33` |
| 6 | `WBS \| Fracture_Linear \| IARF` | `95` | `6.33` |
| 7 | `WBS \| Dual_Porosity \| IARF \| Sealing_Fault` | `94` | `6.26` |
| 8 | `WBS \| Dual_Porosity \| IARF \| Constant_Pressure` | `94` | `6.26` |
| 9 | `WBS \| Dual_Porosity \| IARF \| PSS` | `94` | `6.26` |
| 10 | `WBS \| Bilinear \| IARF \| Sealing_Fault` | `92` | `6.13` |
| 11 | `WBS \| IARF \| PSS \| Sealing_Fault` | `87` | `5.80` |
| 12 | `WBS \| Fracture_Linear \| IARF \| Sealing_Fault` | `86` | `5.73` |
| 13 | `WBS \| Bilinear \| IARF` | `12` | `0.80` |
| — | **Total Unique Files** | **`1.501`** | **`100.00`** |

- **Phân bố theo loại thử vỉa trong `locked_blind_test` (`1.501` tệp):** `PBU = 1.199` (`79.88%`), `Falloff = 280` (`18.65%`), `DD = 22` (`1.47%`).
- **Phân bố toàn kho đã kiểm toán (`10.000` tệp duy nhất):** `PBU = 7.982`, `Falloff = 1.866`, `DD = 152`; theo `source_type`: `real_field = 127`, `benchmark_digitized = 4.073`, `analytical = 40`, `physics_calibrated_synthetic = 5.760`; tổng lượt nhãn đa nhãn trên `10.000` giếng là `31.708` (`WBS = 10.000`, `Fracture_Linear = 1.206`, `Bilinear = 694`, `IARF = 10.000`, `Dual_Porosity = 2.507`, `PSS = 1.861`, `Constant_Pressure = 1.258`, `Sealing_Fault = 4.182`).
- **Sai lệch nhãn phát hiện khi kiểm toán kho `10.000` giếng:** `MISLABELED_IN_HARVEST = 457` (mẫu `Petrobras_CENPES_radial_storage` bị gán nhầm `Dual_Porosity`) và `SCHEMA_DRIFT = 914` (nhóm kênh dẫn/chữ U ở `raw_expanded/` thiếu nhãn `Sealing_Fault`).
- **Truy vết lỗi cộng nhầm `106/100` ở Bảng 5.2 cũ:** Trong tài liệu cũ (`thong_tin_nang_cap.md`, dòng 95–106), nhóm `[WBS, IARF]` bị ghi nhầm từ `50` thành `56`, làm tổng các dòng bằng `56+12+6+5+1+8+5+5+6+1+1 = 106` tệp và mâu thuẫn với nhật ký Phiên `#10` gốc (`55/100` Full Match, Sample-wise Jaccard `83.68%`).

---

## Nguồn tệp đối chứng sử dụng để trích xuất tài liệu này

- `src/agents/coordinator_agent.py` — Điều phối 4 tác tử, Shannon Entropy, cổng vật lý và phân luồng tự học/OOD.
- `src/utils/excel_exporter.py` — Cấu trúc chính xác 4 trang tính Excel và toàn bộ công thức native.
- `src/utils/pta_constants.py` — Hằng số quy đổi `Field` (`70.6` / `162.6`), `SI` và `Petrobras_Metric` (`9.517`).
- `src/production/nodal_analysis.py` — Bộ giải giao điểm `IPR`–`VLP` liên tục và 4 trạng thái ổn định động lực học.
- `data/v4_calibration.json` — Tham số Temperature Scaling và ngưỡng phân loại từng lớp.
- `artifacts/blind_test_results.json`, `artifacts/ablation_table.csv`, `artifacts/confusion_per_class.csv`, `artifacts/dataset_audit_summary.json`, `verification/data_manifest_audited.csv`, `docs/TECH_VERIFICATION_LOG.md` — Toàn bộ số liệu kiểm định thực tế.
- `artifacts/package_manifest.json` — Thông tin gói phát hành `Core Portable v4.2` (`366` tệp, `281.79 MB`, `SHA-256: 1300f023a4ba55b40ead2ff1518890f15168c8b0dc8e212e24a98674ea84240a`) và `Full Offline Installer` (`1.414` tệp, `18.769 GB`, `SHA-256: ceb57e2abdd7280a0b579fa5635748669f43cdc0a2e54256ff8131fdbcf7f589`).
