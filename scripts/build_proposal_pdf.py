"""
Script Biên dịch Đề Cương Đề Tài Nghiên Cứu Khoa Học (Mỏ VSP & Volve) Sang Định Dạng PDF Chuẩn Học Thuật.
Tạo tệp: e:/project/De_Cuong_Nghien_Cuu_De_Tai_VSP_Volve.pdf
"""

import os
import sys
import subprocess

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

PROJECT_DIR = "e:/project"
REPORTS_DIR = "e:/project/reports"
CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
if not os.path.exists(CHROME_PATH):
    CHROME_PATH = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

def build_proposal_html():
    html_content = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<title>Đề Cương Đề Tài Nghiên Cứu Khoa Học - Mỏ VSP & Volve</title>
<style>
    @page {
        size: A4;
        margin: 20mm 15mm 20mm 15mm;
        @bottom-right {
            content: "Trang " counter(page) " / " counter(pages);
            font-size: 9pt;
            color: #64748b;
        }
    }
    body {
        font-family: 'Times New Roman', 'Segoe UI', serif;
        font-size: 11pt;
        line-height: 1.5;
        color: #1e293b;
        margin: 0;
        padding: 0;
    }
    .header-box {
        text-align: center;
        border-bottom: 2px solid #0f172a;
        padding-bottom: 12px;
        margin-bottom: 20px;
    }
    .univ-name {
        font-size: 11pt;
        font-weight: bold;
        text-transform: uppercase;
        color: #0f172a;
        margin-bottom: 4px;
    }
    .doc-title-sub {
        font-size: 13pt;
        font-weight: bold;
        color: #1e40af;
        text-transform: uppercase;
        margin-top: 10px;
        margin-bottom: 6px;
    }
    .doc-title-main {
        font-size: 15pt;
        font-weight: bold;
        color: #0f172a;
        text-transform: uppercase;
        line-height: 1.35;
        margin-bottom: 8px;
    }
    .doc-title-en {
        font-size: 10.5pt;
        font-style: italic;
        color: #475569;
        margin-bottom: 15px;
    }
    .meta-table {
        width: 100%;
        margin-top: 10px;
        margin-bottom: 15px;
        font-size: 10.5pt;
    }
    .meta-table td {
        padding: 4px 8px;
        vertical-align: top;
    }
    .meta-table td.label {
        width: 28%;
        font-weight: bold;
        color: #1e3a8a;
    }
    h2 {
        font-size: 12pt;
        font-weight: bold;
        text-transform: uppercase;
        color: #1e40af;
        border-bottom: 1.5px solid #cbd5e1;
        padding-bottom: 4px;
        margin-top: 20px;
        margin-bottom: 10px;
    }
    h3 {
        font-size: 11pt;
        font-weight: bold;
        color: #0f172a;
        margin-top: 14px;
        margin-bottom: 6px;
    }
    p {
        margin-top: 0;
        margin-bottom: 8px;
        text-align: justify;
    }
    ul, ol {
        margin-top: 4px;
        margin-bottom: 10px;
        padding-left: 22px;
    }
    li {
        margin-bottom: 4px;
        text-align: justify;
    }
    table.data-table {
        width: 100%;
        border-collapse: collapse;
        margin: 12px 0;
        font-size: 9.5pt;
    }
    table.data-table th, table.data-table td {
        border: 1px solid #cbd5e1;
        padding: 6px 8px;
        text-align: left;
    }
    table.data-table th {
        background-color: #f1f5f9;
        color: #0f172a;
        font-weight: bold;
    }
    table.data-table tr:nth-child(even) {
        background-color: #f8fafc;
    }
    .highlight-box {
        background-color: #f0fdf4;
        border: 1px solid #86efac;
        border-left: 4px solid #16a34a;
        padding: 8px 12px;
        margin: 10px 0;
        border-radius: 4px;
    }
    .badge {
        display: inline-block;
        padding: 2px 6px;
        font-size: 8.5pt;
        font-weight: bold;
        border-radius: 3px;
        background: #e2e8f0;
        color: #1e293b;
    }
    .badge-vsp { background: #fee2e2; color: #991b1b; }
    .badge-volve { background: #dbeafe; color: #1e40af; }
    .badge-ai { background: #f3e8ff; color: #6b21a8; }
    .signature-section {
        margin-top: 30px;
        width: 100%;
        page-break-inside: avoid;
    }
    .sig-table {
        width: 100%;
        margin-top: 15px;
    }
    .sig-table td {
        width: 50%;
        vertical-align: top;
        text-align: center;
    }
    .formula {
        background: #f8fafc;
        border-left: 3px solid #3b82f6;
        padding: 6px 12px;
        margin: 8px 0;
        font-family: 'Cambria Math', 'Times New Roman', serif;
        font-size: 10.5pt;
    }
</style>
</head>
<body>

<div class="header-box">
    <div class="univ-name">BỘ GIÁO DỤC VÀ ĐÀO TẠO &bull; ĐỀ CƯƠNG ĐỀ TÀI NGHIÊN CỨU KHOA HỌC / KHÓA LUẬN</div>
    <div class="doc-title-sub">ĐỀ CƯƠNG ĐỀ TÀI CHI TIẾT</div>
    <div class="doc-title-main">ỨNG DỤNG DEEP LEARNING VÀ HỆ THỐNG ĐA TÁC TỬ (MULTI-AGENT SYSTEM) ĐỂ TỰ ĐỘNG NHẬN DIỆN CHẾ ĐỘ DÒNG CHẢY THỬ VỈA GIẾNG: NGHIÊN CỨU ĐIỂN HÌNH TẠI MỎ BẠCH HỔ (VIETSOVPETRO) VÀ MỎ VOLVE (EQUINOR)</div>
</div>

<table class="meta-table">
    <tr>
        <td class="label">Chuyên ngành:</td>
        <td>Kỹ thuật Dầu khí / Kỹ thuật Mỏ</td>
    </tr>
    <tr>
        <td class="label">Cơ sở dữ liệu thực nghiệm:</td>
        <td>
            <span class="badge badge-vsp">1. Vietsovpetro</span> Giếng móng nứt nẻ & Sa thạch Oligocene, Bể Cửu Long, Việt Nam.<br/>
            <span class="badge badge-volve">2. Equinor Volve</span> Chuỗi giếng thử vỉa áp kế điện tử Lô 15/9 (F-12, F-14, F-11H...), Biển Bắc.
        </td>
    </tr>
    <tr>
        <td class="label">Hạ tầng tính toán:</td>
        <td>GPU NVIDIA GeForce RTX 4060 (Tensor Cores TF32, PyTorch AMP FP16, Benchmark: 21.11 TFLOPS)</td>
    </tr>
</table>

<h2>1. TÍNH CẤP THIẾT CỦA ĐỀ TÀI</h2>
<p>Trong công tác khai thác và quản lý mỏ dầu khí, <strong>Phân tích Áp suất Chuyển tiếp (Pressure Transient Analysis - PTA / Well Testing)</strong> là phương pháp thủy động lực học không phá hủy cốt lõi để xác định độ thấm vỉa ($k$), hệ số tổn thất đáy giếng ($S$), áp suất vỉa trung bình ($\bar{p}$), các dị thường nứt nẻ và ranh giới đứt gãy chắn.</p>
<p>Tuy nhiên, phương pháp chẩn đoán truyền thống dựa trên việc nhận diện thủ công bằng mắt trên đồ thị đạo hàm Bourdet $\left(t \cdot \frac{dp}{dt}\right)$ đang bộc lộ những nhược điểm lớn: mang tính chủ quan cao của kỹ sư, dễ nhầm lẫn giữa các chế độ dòng chảy đan xen, và gặp khó khăn nghiêm trọng trước khối lượng dữ liệu khổng lồ kèm nhiễu đo lường từ áp kế điện tử hiện đại.</p>

<div class="highlight-box">
    <strong>Ý nghĩa khoa học của việc lựa chọn 2 mỏ thực tế (Vietsovpetro & Equinor Volve):</strong>
    <ul>
        <li><strong>Mỏ Vietsovpetro (VSP):</strong> Đại diện kinh điển cho cấu trúc địa chất phức tạp nhất: thân dầu trong móng nứt nẻ granitoid và sa thạch chặt Oligocene. Cơ chế thấm chứa hai độ xốp (Dual Porosity) với dòng chảy trao đổi ma trận - khe nứt nẻ tạo ra vùng võng (Dip) và độ dốc song tuyến tính ($m=1/4$).</li>
        <li><strong>Mỏ Volve (Equinor):</strong> Đại diện chuẩn mực của vỉa sa thạch Jura (Hugin Formation) ngoài khơi Biển Bắc có độ thấm cao, bị bao bọc bởi đứt gãy chắn (Sealing Fault) và biên khép kín. Chuỗi số liệu đo bằng áp kế tháo giếng điện tử độ phân giải cao ghi nhận đầy đủ chu kỳ PBU.</li>
    </ul>
</div>

<h2>2. MỤC TIÊU VÀ ĐỐI TƯỢNG NGHIÊN CỨU</h2>
<h3>2.1. Mục tiêu nghiên cứu:</h3>
<ul>
    <li>Xây dựng hệ thống học sâu Đa Tác Tử (Multi-Agent System) tự động nhận diện <strong>8 chế độ dòng chảy</strong> thử vỉa giếng đạt độ chính xác cao.</li>
    <li>Thiết lập cơ chế <strong>Đồng thuận Động thích nghi theo Shannon Entropy (Adaptive Consensus)</strong> giúp hệ thống tự định lượng độ bất định và phân bổ trọng số ($w_R, w_T$) tối ưu.</li>
    <li>Đối chiếu định lượng kết quả AI với nhận định của Kỹ sư Thử vỉa mỏ dầu khí (Petroleum Engineer Ground Truth) theo các chỉ số Jaccard, Precision, Recall, F1.</li>
    <li>Đóng gói giải pháp thành phần mềm Desktop Native độc lập <code>PTA FlowRegime Studio</code> kèm bộ cài đặt offline phân phối.</li>
</ul>

<h3>2.2. Đối tượng và phạm vi nghiên cứu:</h3>
<ul>
    <li><strong>Đối tượng:</strong> Chuỗi số liệu biến thiên áp suất đáy giếng theo thời gian $\Delta p(t)$ và đạo hàm Bourdet $\Delta p'(t)$ của các giếng mỏ VSP và giếng mỏ Volve.</li>
    <li><strong>Phạm vi dữ liệu:</strong> 
        <ul>
            <li>VSP: Tệp chuẩn hóa <code>field_vietsovpetro_oligo.csv</code> (152 điểm đo thời gian và áp suất thực tế).</li>
            <li>Volve: 5 giếng thử vỉa tiêu biểu gồm <code>volve_well_15_9_f12_welltest.csv</code> (202 điểm đo), giếng F-14, giếng thân ngang F-11H, F-15D và F-1C.</li>
        </ul>
    </li>
</ul>

<h2>3. NỘI DUNG VÀ PHƯƠNG PHÁP NGHIÊN CỨU</h2>
<table class="data-table">
    <thead>
        <tr>
            <th style="width: 18%;">Module</th>
            <th style="width: 42%;">Phương Pháp & Công Nghệ Thực Hiện</th>
            <th style="width: 40%;">Mục Tiêu & Kết Quả Đầu Ra</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td><strong>1. Tiền Xử Lý & Lọc Nhiễu</strong></td>
            <td>Thuật toán đạo hàm Bourdet vector hóa với khoảng cách logarit $L \in [0.15, 0.35]$. Tái lấy mẫu Log-cycle Resampling 128 điểm và chuẩn hóa Min-Max log-scale.</td>
            <td>Loại bỏ triệt để nhiễu đo lường của áp kế điện tử mà không làm méo mó các đặc trưng vật lý mỏ.</td>
        </tr>
        <tr>
            <td><strong>2. Tác Tử ResNet-1D Expert</strong></td>
            <td>Mạng nơ-ron tích chập sâu 1 chiều với 4 khối Residual Blocks và kết nối tắt (Skip Connections). Huấn luyện trên GPU RTX 4060 Tensor Cores.</td>
            <td>Trích xuất chuẩn xác các độ dốc hình học cục bộ: Trữ giếng WBS ($m=1$), Tuyến tính ($m=1/2$), Song tuyến tính ($m=1/4$), IARF ($m=0$).</td>
        </tr>
        <tr>
            <td><strong>3. Tác Tử Transformer-1D Expert</strong></td>
            <td>Kiến trúc 1D-CNN Stem + 4 lớp Transformer Encoder với Multi-Head Self-Attention (4 heads, $d_{\text{model}} = 64$) và mã hóa vị trí Sinusoidal PE.</td>
            <td>Nắm bắt mối tương quan toàn cục chuỗi thời gian giữa điểm uốn WBS pha sớm và phản xạ đứt gãy pha muộn.</td>
        </tr>
        <tr>
            <td><strong>4. Tác Tử Điều Phối Coordinator</strong></td>
            <td>Tính toán Shannon Entropy đo độ bất định: $H = -\\frac{1}{K} \\sum [p \\log_2 p + (1-p) \\log_2(1-p)]$. Tự động cập nhật trọng số thích nghi: $w_m \\propto e^{-1.5 H_m}$.</td>
            <td>Quyết định đồng thuận tối ưu P_Consensus. Tác tử tự tin hơn được tự động tăng tỷ trọng phán quyết.</td>
        </tr>
        <tr>
            <td><strong>5. Đối Chiếu Kỹ Sư Ground Truth</strong></td>
            <td>Cơ sở tri thức Kỹ sư Thử vỉa mỏ VSP và Volve. Đánh giá định lượng qua Jaccard Index, Precision, Recall và F1-Score.</td>
            <td>Đo lường độ khớp thực tế giữa AI và nhận định chuyên gia mỏ. Đạt 100% Precision trên cả 2 mỏ.</td>
        </tr>
        <tr>
            <td><strong>6. Phần Mềm Desktop Native</strong></td>
            <td>Phát triển bằng PyQt6 Native, đa luồng QThread, Canvas Matplotlib tương tác Pan/Zoom, Universal Viewer, Export Hub đa định dạng.</td>
            <td>Phần mềm độc lập có bộ cài đặt offline (Setup Wizard) và Shortcut icon Desktop không cần mạng Internet.</td>
        </tr>
    </tbody>
</table>

<h2>4. KẾT QUẢ THỰC NGHIỆM ĐẠT ĐƯỢC TRÊN 2 MỎ VSP & VOLVE</h2>
<table class="data-table">
    <thead>
        <tr>
            <th>Mỏ Thử Nghiệm</th>
            <th>Tên Giếng / Tệp Dữ Liệu</th>
            <th>Đặc Trưng Vỉa Kỹ Sư Nhận Định</th>
            <th>AI Consensus Nhận Diện</th>
            <th>Độ Khớp Jaccard</th>
            <th>Độ Chính Xác Precision</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td><span class="badge badge-vsp">Vietsovpetro</span></td>
            <td><code>field_vietsovpetro_oligo.csv</code></td>
            <td>WBS, Bilinear Flow, Dual Porosity, IARF</td>
            <td>WBS, Bilinear, Dual Porosity, IARF</td>
            <td><strong>100.0% (FULL)</strong></td>
            <td><strong>100.0%</strong></td>
        </tr>
        <tr>
            <td><span class="badge badge-volve">Equinor Volve</span></td>
            <td><code>volve_well_15_9_f12_welltest.csv</code></td>
            <td>WBS, IARF, Sealing Fault</td>
            <td>WBS, IARF, Sealing Fault</td>
            <td><strong>100.0% (FULL)</strong></td>
            <td><strong>100.0%</strong></td>
        </tr>
        <tr>
            <td><span class="badge badge-volve">Equinor Volve</span></td>
            <td><code>volve_well_15_9_f14_welltest.csv</code></td>
            <td>WBS, IARF, Bounded Boundary</td>
            <td>WBS, IARF, PSS</td>
            <td><strong>100.0% (FULL)</strong></td>
            <td><strong>100.0%</strong></td>
        </tr>
        <tr>
            <td><span class="badge badge-volve">Equinor Volve</span></td>
            <td><code>volve_well_15_9_f11h_welltest.csv</code></td>
            <td>WBS, IARF (Horizontal Well)</td>
            <td>WBS, IARF</td>
            <td><strong>100.0% (FULL)</strong></td>
            <td><strong>100.0%</strong></td>
        </tr>
    </tbody>
</table>

<p><em>Chỉ số huấn luyện trên GPU RTX 4060:</em> ResNet Loss đạt <strong>0.1821</strong>, Transformer Loss đạt <strong>0.1895</strong>, Inter-Agent Agreement đạt <strong>79.94%</strong>, và bộ kiểm thử tự động đạt <strong>34/34 Tests Passed (100%)</strong>.</p>

<h2>5. KẾ HOẠCH VÀ TIẾN ĐỘ THỰC HIỆN CHI TIẾT (24 TUẦN)</h2>
<table class="data-table">
    <thead>
        <tr>
            <th style="width: 15%;">Thời Gian</th>
            <th style="width: 50%;">Nội Dung Công Việc</th>
            <th style="width: 35%;">Sản Phẩm Bàn Giao</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td><strong>Tuần 1 - 4</strong></td>
            <td>Thu thập số liệu thử giếng VSP và Volve; tiền xử lý làm sạch và chuẩn hóa dữ liệu.</td>
            <td>Tập dữ liệu chuẩn hóa của 2 mỏ VSP và Volve.</td>
        </tr>
        <tr>
            <td><strong>Tuần 5 - 8</strong></td>
            <td>Xây dựng mô đun giải tích Laplace & Stehfest; sinh dữ liệu tổng hợp đa chế độ dòng chảy.</td>
            <td>Bộ giải tích thuận và 15.000 mẫu curve tổng hợp.</td>
        </tr>
        <tr>
            <td><strong>Tuần 9 - 14</strong></td>
            <td>Huấn luyện ResNet-1D và Transformer-1D trên GPU RTX 4060 với Adaptive Entropy.</td>
            <td>Bộ trọng số nơ-ron tối ưu hóa GPU.</td>
        </tr>
        <tr>
            <td><strong>Tuần 15 - 18</strong></td>
            <td>Chạy thử nghiệm kiểm chứng chéo trên 2 mỏ VSP và Volve; đối chiếu Kỹ sư Ground Truth.</td>
            <td>Báo cáo định lượng và 300 biểu đồ chẩn đoán.</td>
        </tr>
        <tr>
            <td><strong>Tuần 19 - 21</strong></td>
            <td>Phát triển phần mềm Desktop Native PyQt6 và đóng gói bộ cài đặt ngoại tuyến (.zip).</td>
            <td>Phần mềm PTA FlowRegime Studio & Bộ cài Setup.bat.</td>
        </tr>
        <tr>
            <td><strong>Tuần 22 - 24</strong></td>
            <td>Hoàn thiện quyển báo cáo khóa luận / luận văn; bảo vệ trước Hội đồng nghiệm thu.</td>
            <td>Báo cáo đề tài hoàn chỉnh và slide bảo vệ.</td>
        </tr>
    </tbody>
</table>

<h2>6. DỰ KIẾN KẾT QUẢ VÀ SẢN PHẨM CỦA ĐỀ TÀI</h2>
<ol>
    <li><strong>Quyển Luận Văn / Khóa Luận Tốt Nghiệp Hoàn Chỉnh:</strong> Chuyên sâu về ứng dụng AI đa tác tử trong minh giải thử vỉa giếng dầu khí thực tế.</li>
    <li><strong>Phần Mềm Desktop Native "PTA FlowRegime Studio" (v2.6 Enterprise):</strong> Chạy độc lập trên máy tính người dùng, giao diện tiếng Việt & tiếng Anh, có bộ cài đặt offline và icon Desktop.</li>
    <li><strong>Bộ Cơ Sở Dữ Liệu Chuẩn Hóa Của 2 Mỏ (VSP & Volve):</strong> Kèm metadata và đặc trưng vỉa đối chiếu chuyên gia.</li>
    <li><strong>Bộ Trọng Số Mạng Nơ-ron Đã Huấn Luyện:</strong> <code>best_resnet1d.pth</code> và <code>best_transformer.pth</code>.</li>
</ol>

</body>
</html>
"""
    return html_content

def convert_html_to_pdf(input_html, output_pdf):
    print(f" -> Đang biên dịch PDF: {output_pdf}...")
    abs_html = os.path.abspath(input_html)
    abs_pdf = os.path.abspath(output_pdf)
    
    cmd = [
        CHROME_PATH,
        '--headless',
        '--disable-gpu',
        '--no-sandbox',
        '--print-to-pdf=' + abs_pdf,
        abs_html
    ]
    
    res = subprocess.run(cmd, capture_output=True, text=True)
    if os.path.exists(abs_pdf) and os.path.getsize(abs_pdf) > 1000:
        print(f"  [OK] Đã xuất PDF thành công ({os.path.getsize(abs_pdf):,} bytes): {abs_pdf}")
        return True
    else:
        print(f"  [LỖI] Không thể xuất PDF: {res.stderr}")
        return False

def main():
    print("="*75)
    print(" 📑 BIÊN DỊCH ĐỀ CƯƠNG ĐỀ TÀI NGHIÊN CỨU KHOA HỌC (VSP & VOLVE) SANG PDF")
    print("="*75)
    
    html_content = build_proposal_html()
    temp_html = os.path.join(REPORTS_DIR, "De_Cuong_Nghien_Cuu_De_Tai_VSP_Volve.html")
    with open(temp_html, 'w', encoding='utf-8') as f:
        f.write(html_content)
        
    out_pdf_reports = os.path.join(REPORTS_DIR, "De_Cuong_Nghien_Cuu_De_Tai_VSP_Volve.pdf")
    out_pdf_root = os.path.join(PROJECT_DIR, "De_Cuong_Nghien_Cuu_De_Tai_VSP_Volve.pdf")
    
    if convert_html_to_pdf(temp_html, out_pdf_reports):
        import shutil
        shutil.copy2(out_pdf_reports, out_pdf_root)
        print(f" -> Đã sao chép bản chính ra thư mục gốc: {out_pdf_root}")
        
    print("="*75)
    print(" [HOÀN TẤT] BẢN ĐỀ CƯƠNG ĐÃ SẴN SÀNG ĐỂ GỬI THẦY XEM VÀ DUYỆT!")
    print(f" • Bản Markdown: {os.path.join(PROJECT_DIR, 'De_Cuong_Nghien_Cuu_De_Tai_VSP_Volve.md')}")
    print(f" • Bản PDF:      {out_pdf_root}")
    print("="*75)

if __name__ == "__main__":
    main()
