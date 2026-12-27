===============================================================================
  HƯỚNG DẪN CÀI ĐẶT & SỬ DỤNG PTA FLOWREGIME STUDIO (v4.0 SOTA ULTRA + GEMMA 4)
===============================================================================

1. CÁCH CHẠY TRỰC TIẾP KHÔNG CẦN CÀI ĐẶT (PORTABLE MODE — KHUYẾN NGHỊ KHI GIẢI NÉN):
   - Giải nén toàn bộ tệp ZIP sang một thư mục trên ổ đĩa (khuyên dùng ổ còn
     tối thiểu 20 GB trống nếu sử dụng kèm trợ lý offline Gemma 4 26B).
   - Nhấp đúp trực tiếp vào tệp 'PTA_FlowRegime_Studio.exe' (hoặc 'Run_Portable.bat').
   - Ứng dụng sẽ tự động nhận diện thư mục trọng số AI 'data/' và gói trợ lý hội
     thoại offline 'llm_engine/' (Gemma 4 26B A4B GGUF) nằm ngay cạnh tệp .exe.

2. CÁCH CÀI ĐẶT CHÍNH THỨC BẰNG TRÌNH WIZARD (Setup.exe):
   - Nhấp đúp trực tiếp vào tệp 'Setup.exe' (để nguyên thư mục 'llm_engine/'
     nằm ngang hàng cạnh 'Setup.exe' trước khi chạy cài đặt).
   - Trình thuật sĩ Setup Wizard sẽ tự động dò quét CPU/GPU/RAM và gói 'llm_engine/'.
   - Chọn thư mục cài đặt, giữ nguyên tùy chọn sao chép dữ liệu & 'llm_engine/'.
   - Sau khi hoàn tất, biểu tượng 'PTA FlowRegime Studio' xuất hiện trên Desktop.

3. CÁC TÍNH NĂNG ĐỘT PHÁ CỦA PHIÊN BẢN v4.0 SOTA ULTRA:
   - Hội đồng Ngũ Tác Tử AI (42.09 ms/giếng, tăng tốc 5.86x vs v3.5):
     * SE-ResNet-1D, Cross-Attention Transformer-1D, Bi-Mamba-1D (Parallel Prefix
       Scan tăng tốc 16.55x), Wavelet-KAN-1D & ReservoirEngineeringReviewAgent.
   - Trợ lý Hội thoại Offline Gemma 4 26B A4B (Post-Analysis Copilot):
     * Tách biệt VRAM hoàn toàn khỏi pha suy luận DL (hỗ trợ hybrid offloading
       GPU CUDA + CPU MoE trên RTX 4060 8GB VRAM + 32GB RAM).
     * Sau khi phân tích xong một giếng, bấm nút '✨ Trợ lý Gemma 4 26B' trên
       thanh công cụ để hỏi đáp tự nhiên, hỗ trợ đính kèm ảnh đồ thị Log-Log.
   - 4 Động cơ Kỹ thuật Mỏ Mới tại Tab 8 ('v4.0 Deconv, EoS & Deck 3D'):
     * Giải chập Von Schroeter (chuẩn KAPPA Saphir), EoS Peng-Robinson (CMG GEM),
       Tối ưu mạng đa giếng (Petex GAP), Xuất Deck 3D .DATA/.DAT (ECLIPSE/CMG).
   - Xuất báo cáo Excel 100% công thức native, xuất PDF chuyên sâu 5 trang kèm
     nhận xét chuyên gia, và tham khảo tài liệu đầy đủ tại 'PTAv4.md',
     'BAO_CAO_DANH_GIA_THU_NGHIEM_VA_NANG_CAP_V4_0.pdf', 'sosanh.md'.
===============================================================================
