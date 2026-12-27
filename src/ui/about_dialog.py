"""
About Dialog for PTA FlowRegime Studio.
Hiển thị logo, thông tin phiên bản, bản quyền đề tài và bảng tra cứu phím tắt.
"""

import os
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, 
    QTabWidget, QWidget, QTableWidget, QTableWidgetItem, QHeaderView
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap, QFont

from src.utils.paths import get_assets_path, get_project_root
from src.utils.digital_signature import (
    COPYRIGHT_NOTICE,
    COPYRIGHT_SIGNATURE,
    SIGNATURE_ALGORITHM,
    TRUSTED_PUBLIC_KEY_HEX,
    compute_key_fingerprint,
    verify_project_signature,
)

class AboutDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Giới Thiệu PTA FlowRegime Studio")
        self.setFixedSize(640, 540)
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        
        # 1. Header Banner
        header = QHBoxLayout()
        lbl_icon = QLabel()
        icon_path = get_assets_path("icon.png")
        if os.path.exists(icon_path):
            pix = QPixmap(icon_path).scaled(64, 64, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            lbl_icon.setPixmap(pix)
        header.addWidget(lbl_icon)
        
        v_title = QVBoxLayout()
        title = QLabel("PTA FlowRegime Studio")
        title.setStyleSheet("font-size: 20px; font-weight: 800; color: #38bdf8;")
        subtitle = QLabel(f"4-Agent PTA Diagnostic Suite • Version 4.2 • © 2026 {COPYRIGHT_SIGNATURE}")
        subtitle.setStyleSheet("font-size: 12.5px; color: #94a3b8; font-style: italic;")
        v_title.addWidget(title)
        v_title.addWidget(subtitle)
        header.addLayout(v_title)
        header.addStretch()
        
        layout.addLayout(header)
        
        # 2. Tabs
        tabs = QTabWidget()
        
        # Tab 1: Tổng quan đề tài
        tab_info = QWidget()
        t_layout = QVBoxLayout(tab_info)
        info_text = (
            "<b>Ứng Dụng Học Sâu Đa Tác Tử & Vật Lý Thử Vỉa Nhận Diện Tự Động Chế Độ Dòng Chảy Áp Suất Chuyển Tiếp (PTA)</b><br><br>"
            "<b>Khoa Dầu Khí & Năng Lượng • Chuyên Ngành Công Nghệ Khai Thác & Khoa Học Dữ Liệu Mỏ</b><br><br>"
            "<b>Kiến Trúc Hội Đồng 4 Tác Tử AI & Nhận Xét Kỹ Thuật:</b><br>"
            "• <b>Deep SE-ResNet-1D Expert:</b> Trích xuất đặc trưng hình học đa tỷ lệ & độ dốc cục bộ Bourdet.<br>"
            "• <b>Cross-Attention Transformer-1D Expert:</b> Liên kết chuỗi thời gian toàn cục & Bản đồ chú ý Attention Heatmap (hỗ trợ soi xét vùng chú ý, không thay thế chứng minh vật lý).<br>"
            "• <b>Bi-Mamba-1D State Space Expert (Parallel Scan O(log L)):</b> Mô hình không gian trạng thái quét song song.<br>"
            "• <b>Deep Wavelet-KAN-1D Expert:</b> Mạng Kolmogorov-Arnold sóng con đa phân giải.<br>"
            "• <b>ReservoirEngineeringReviewAgent:</b> Tác tử tự động tổng hợp nhận xét 5 phần & lưu ý giới hạn kỹ thuật.<br>"
            "• <b>Công cụ Kỹ thuật Mỏ tích hợp:</b> Khử tích chập Von Schroeter, PVT Peng-Robinson EoS, Phân tích điểm nút IPR/VLP (4 trạng thái cân bằng ổn định) & Xuất Deck 3D (.DATA / .DAT)."
        )
        lbl_desc = QLabel(info_text)
        lbl_desc.setWordWrap(True)
        lbl_desc.setStyleSheet("line-height: 1.5; color: #e2e8f0;")
        t_layout.addWidget(lbl_desc)
        t_layout.addStretch()
        tabs.addTab(tab_info, "ℹ️ Tổng Quan")
        
        # Tab 2: Phím tắt
        tab_keys = QWidget()
        k_layout = QVBoxLayout(tab_keys)
        tbl_keys = QTableWidget()
        tbl_keys.setColumnCount(2)
        tbl_keys.setHorizontalHeaderLabels(["Phím Tắt", "Hành Động"])
        
        shortcuts = [
            ("Ctrl + O", "Mở tệp dữ liệu thử vỉa đơn lẻ (CSV, TSV, TXT, DAT, LAS, XLSX, JSON...)"),
            ("Ctrl + Shift + O", "Mở thư mục chứa nhiều tệp dữ liệu thử vỉa"),
            ("Ctrl + E", "Mở hộp thoại xuất kết quả đa định dạng (Universal Export)"),
            ("Ctrl + Shift + E", "Xuất nhanh tệp Excel Kiểm Thử Kỹ Sư (100% công thức native & biểu đồ)"),
            ("Ctrl + P", "Xuất nhanh Báo cáo PDF Phân tích Chuyên sâu (5 Trang A4 Landscape)"),
            ("Ctrl + S", "Lưu ảnh biểu đồ chẩn đoán độ nét cao"),
            ("Ctrl + C", "Sao chép ảnh biểu đồ vào Clipboard"),
            ("Ctrl + ,", "Mở hộp thoại Cài đặt hệ thống (Preferences)"),
            ("F5", "Chạy lại phân tích tệp hiện tại"),
            ("F6", "Phân tích hàng loạt toàn bộ thư mục & Xuất bảng tổng hợp Batch"),
            ("F8", "Chạy Benchmark kiểm tra tốc độ linh kiện phần cứng (GPU/CPU)"),
            ("F9", "Mở Studio Phân tích Điểm nút Nodal, Gas Lift, Saphir, CMG, Petrel, PROSPER"),
            ("F10", "Mở Mô hình Vỉa Địa chất 3D Tương tác (On-Demand)"),
            ("F11", "Bật / Tắt chế độ toàn màn hình"),
            ("F1", "Mở Cẩm nang hướng dẫn sử dụng chi tiết")
        ]
        tbl_keys.setRowCount(len(shortcuts))
        for row, (k, desc) in enumerate(shortcuts):
            i1 = QTableWidgetItem(k)
            i1.setFont(QFont("Consolas", 11, QFont.Weight.Bold))
            i1.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            i2 = QTableWidgetItem(desc)
            tbl_keys.setItem(row, 0, i1)
            tbl_keys.setItem(row, 1, i2)
            
        tbl_keys.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        tbl_keys.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        k_layout.addWidget(tbl_keys)
        tabs.addTab(tab_keys, "⌨️ Bảng Phím Tắt")

        # Tab 3: Bản quyền & Chữ ký số mật mã (BabyLeeSiniuchi)
        tab_sig = QWidget()
        s_layout = QVBoxLayout(tab_sig)
        fp_str = compute_key_fingerprint(TRUSTED_PUBLIC_KEY_HEX) if TRUSTED_PUBLIC_KEY_HEX else "Chưa khởi tạo"
        lbl_sig_header = QLabel(
            f"<b>{COPYRIGHT_NOTICE}</b><br>"
            f"• <b>Chữ ký bản quyền chính thức:</b> <code>{COPYRIGHT_SIGNATURE}</code><br>"
            f"• <b>Thuật toán mật mã:</b> {SIGNATURE_ALGORITHM}<br>"
            f"• <b>Key Fingerprint:</b> <code>{fp_str}</code><br>"
            f"• <b>Khóa công khai (Ed25519):</b> <code>{TRUSTED_PUBLIC_KEY_HEX[:24]}...{TRUSTED_PUBLIC_KEY_HEX[-16:] if TRUSTED_PUBLIC_KEY_HEX else ''}</code>"
        )
        lbl_sig_header.setWordWrap(True)
        lbl_sig_header.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        s_layout.addWidget(lbl_sig_header)

        self.lbl_sig_status = QLabel("Nhấn nút bên dưới để kiểm tra chữ ký số và toàn vẹn mã nguồn.")
        self.lbl_sig_status.setWordWrap(True)
        self.lbl_sig_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        s_layout.addWidget(self.lbl_sig_status)

        self.btn_verify_sig = QPushButton("🔍 Kiểm Tra Toàn Vẹn Chữ Ký Số")
        self.btn_verify_sig.setObjectName("btn_success")
        self.btn_verify_sig.clicked.connect(self.run_signature_verification)
        s_layout.addWidget(self.btn_verify_sig)
        s_layout.addStretch()
        tabs.addTab(tab_sig, "🔐 Bản Quyền & Chữ Ký Số")
        self.tabs = tabs

        layout.addWidget(tabs)
        
        # 3. Nút Đóng
        btn_box = QHBoxLayout()
        btn_box.addStretch()
        btn_close = QPushButton("Đóng")
        btn_close.clicked.connect(self.accept)
        btn_box.addWidget(btn_close)
        layout.addLayout(btn_box)

    def run_signature_verification(self):
        """Chạy xác thực chữ ký số Ed25519 & SHA-256 trực tiếp trên thư mục dự án."""
        res = verify_project_signature(get_project_root())
        icon = "✅" if res.get("valid") else "❌"
        self.lbl_sig_status.setText(
            f"{icon} [{res.get('status')}] {res.get('message')}\n"
            f"Chủ sở hữu: {res.get('signer')} | Tệp nguyên vẹn: {res.get('verified_files', 0)}/{res.get('file_count', 0)}\n"
            f"Manifest SHA-256: {res.get('manifest_sha256', 'N/A')}"
        )
        return res
