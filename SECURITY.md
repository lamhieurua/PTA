<div align="center">

[← Trang chủ README](README.md) · [Review chính](docs/project_review.md) · [Mô phỏng 3D động](docs/simulation_3d.md) · [Kiến trúc](docs/architecture.md) · [Kiểm định AI](docs/ai_benchmarks.md) · **Bảo mật & dữ liệu** · [Cấu hình máy](docs/hardware_guide.md) · [Tải xuống](docs/downloads.md) · [Các bản cập nhật](docs/releases_index.md)

# Chính Sách Bảo Mật & An Toàn Dữ Liệu Cá Nhân

</div>

**Dự án:** `PTA FlowRegime Studio` (`v4.3`)  
**Chủ sở hữu bản quyền:** `BabyLeeSiniuchi` (`Ed25519: BLS-209A-FE83-B5FB-F19E`)

Tài liệu này mô tả minh bạch các cơ chế bảo mật kỹ thuật, nguyên tắc xử lý **dữ liệu cá nhân & dữ liệu thử vỉa mật** được kiểm chứng trực tiếp trong mã nguồn của **PTA FlowRegime Studio**, cùng các khuyến nghị thực hành an toàn cho người dùng cuối.

---

## 1. Xử lý 100% Cục bộ (Offline-First) & Không gửi dữ liệu ra ngoài

- **Không yêu cầu tài khoản, đăng nhập hay khóa API đám mây:** Toàn bộ quá trình nạp dữ liệu, khử nhiễu Bourdet, suy luận hội đồng 4 mạng học sâu (`SE-ResNet-1D`, `Transformer-1D`, `Bi-Mamba-1D`, `Wavelet-KAN-1D`), `HierarchicalPTANet v5.1`, `Reservoir3DSurrogateNet`, dựng 3D và xuất báo cáo Excel/PDF diễn ra hoàn toàn trên máy tính của người dùng.
- **Không tích hợp telemetry / theo dõi hành vi:** Quét mã nguồn `src/` và `core/` xác nhận không có lời gọi gửi dữ liệu phân tích người dùng, dữ liệu giếng khoan hay nhật ký lỗi lên bất kỳ máy chủ bên ngoài nào. *(Nhãn `Telemetry` trên thanh công cụ ứng dụng chỉ hiển thị trạng thái phần cứng cục bộ CPU/GPU, không truyền mạng.)*
- **Ràng buộc cổng nội bộ (`localhost` only):**
  - Trợ lý ngoại tuyến `Gemma 4 26B A4B` (`llama-server.exe` trong bản `Offline Installer`) chỉ kết nối mặc định qua địa chỉ vòng lặp nội bộ **`http://127.0.0.1:8080`**.
  - Giao diện web cục bộ (`app/app.py`) mặc định chỉ lắng nghe tại **`127.0.0.1:5000`** (`debug=False`), không mở ra `0.0.0.0` hay Internet.
  - Ở bản `Core Portable`, thư mục `llm_engine/` không được cài đặt nên không khởi chạy bất kỳ tiến trình máy chủ nội bộ nào.

---

## 2. An toàn Dữ liệu Cá nhân & Dữ liệu Thử vỉa Mật

| Hạng mục dữ liệu | Nơi lưu trữ | Chính sách bảo vệ |
|---|---|---|
| **Tệp thử vỉa đầu vào** (`.csv`, `.txt`, `.xlsx`, `.las`) | Trên ổ đĩa cục bộ của người dùng | Chỉ đọc cục bộ để phân tích; không sao chép hay tải lên máy chủ ngoài. |
| **Báo cáo xuất ra** (`.xlsx`, `.pdf`, `.png`, `.glb`, `.obj`) | Thư mục do người dùng chọn | Lưu trực tiếp trên máy người dùng; có thể xóa bất cứ lúc nào. |
| **Nhật ký học chủ động (`Active Learning`)** | `data/active_learning_feedback.json` | Chỉ lưu cục bộ khi kỹ sư chủ động ghi đè nhãn; **tự động loại trừ** khi đóng gói bộ cài phát hành để không rò rỉ dữ liệu giếng của người phát triển. |
| **Thông tin cá nhân / đăng nhập** | Không thu thập | Phần mềm không thu thập họ tên, email, mật khẩu, IP hay định danh thiết bị. |
| **Khóa riêng tư & tệp cấu hình nhạy cảm** | Không nằm trong gói cài đặt | `.private_keys/`, `*.key`, `*.pem`, `.env*`, `rclone.conf`, `credentials.json`, `token.json` bị chặn hoàn toàn khỏi bộ cài và kho Git công khai. |

> **Xác minh phòng sạch (`Clean-Room`):** Gói `PTA_FlowRegime_Studio_Core_Portable_v4.3.zip` (`371` tệp) đã được kiểm tra tự động và ghi nhận **`0` tệp cấm** (không chứa `.git`, `.venv`, `.env`, khóa riêng tư, tệp feedback cục bộ hay `backups/`).

---

## 3. Toàn vẹn Mã nguồn & Chống giả mạo (Cryptographic Integrity)

- **Chữ ký số dự án (`Ed25519 RFC 8032 + SHA-256`):**
  - Toàn bộ **`129 / 129`** tệp mã nguồn và cấu hình bảo vệ được ký bằng khóa **Ed25519** (`BabyLeeSiniuchi`, dấu vân tay `BLS-209A-FE83-B5FB-F19E`).
  - Mỗi lần khởi chạy, phần mềm đối chiếu `SIGNATURE.json` + `SIGNATURE.pub` và hiển thị huy hiệu trạng thái **`🔐 © BabyLeeSiniuchi`**.
- **Chữ ký rời & mã băm gói phát hành:**
  - Mọi gói phát hành `.zip` và tệp thực thi `.exe` đều đi kèm tệp mã băm **`.sha256.txt`** và chữ ký số rời **`.babyleesiniuchi.sig.json`**.
  - Kiểm tra nhanh tệp tải về bằng PowerShell:
    ```powershell
    Get-FileHash .\PTA_FlowRegime_Studio_Core_Portable_v4.3.zip -Algorithm SHA256
    ```
  - Đối chiếu kết quả với mã `SHA-256` công bố trong [README.md](README.md) (tránh dùng tệp cài đặt từ nguồn không chính thức).

---

## 4. Khuyến nghị Thực hành An toàn cho Người dùng & Doanh nghiệp

1. **Chỉ tải từ liên kết chính thức** trong [README.md](README.md) và luôn đối chiếu `SHA-256` trước khi giải nén/chạy `Setup.exe`.
2. **Giữ cổng nội bộ trong máy:** Không chuyển tiếp (`port-forward`) cổng `127.0.0.1:8080` hoặc `127.0.0.1:5000` ra mạng LAN công cộng hoặc Internet.
3. **Bảo vệ tệp số liệu mỏ nhạy cảm:** Khi dùng phần mềm với dữ liệu giếng thực địa thuộc diện bảo mật công ty (NDA), hãy bật mã hóa ổ đĩa (ví dụ Windows BitLocker), phân quyền thư mục và **không gửi kèm** thư mục `data/` hay tệp `data/active_learning_feedback.json` khi chia sẻ ứng dụng.
4. **Hội thoại với `Gemma 4` (`Offline Installer`):** Dù mô hình chạy hoàn toàn offline, vẫn nên rà soát nội dung xuất PDF/Excel trước khi chia sẻ ra ngoài tổ chức để tránh đưa thông tin nhận diện giếng mật.
5. **Báo cáo lỗ hổng bảo mật:** Không đăng công khai dữ liệu mật, khóa bí mật hay tệp giếng thật lên mục Issues công khai. Hãy mở báo cáo mô tả kỹ thuật tối thiểu (phiên bản, bước tái hiện đã ẩn danh) để nhóm phát triển xác minh và khắc phục.

---

[← Quay lại trang chủ README](README.md) · [Xem lịch sử CHANGELOG](CHANGELOG.md) · [Đánh giá bản mới nhất v4.3](releases/v4.3_review.md)
