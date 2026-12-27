"""
Universal Multi-Format File Viewer & Data Inspector for PTA FlowRegime Studio.
Hỗ trợ mở và hiển thị trực quan BẤT KỲ định dạng tệp nào:
- Bảng tính & Thử vỉa: CSV, TSV, TXT, DAT, PRN, XLSX, XLS, JSON, PARQUET
- Dữ liệu giếng khoan: LAS, VOL, PRD
- Tài liệu & Code: MD, HTML, LOG, PY, XML
- Hình ảnh: PNG, JPG, JPEG, BMP, SVG
- Tệp bất kỳ / Nhị phân: Hex Dump & Binary Inspector
Tự động trích xuất chuỗi thời gian & áp suất để đưa vào phân tích đa tác tử ngay lập tức.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, 
    QTableWidget, QTableWidgetItem, QHeaderView, QTabWidget, 
    QPlainTextEdit, QScrollArea, QFileDialog, QMessageBox, QFrame
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QPixmap, QFont, QColor

class UniversalFileViewerWidget(QWidget):
    """
    Widget xem tệp phổ quát, hỗ trợ mọi định dạng tệp trên máy tính.
    Phát tín hiệu 'data_ready_for_analysis(file_path, df)' khi người dùng muốn phân tích.
    """
    data_ready_for_analysis = pyqtSignal(str, object)  # (filepath, pandas DataFrame or None)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_filepath = None
        self.current_dataframe = None
        
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)
        
        # 1. Header Toolbar của Viewer
        header_frame = QFrame()
        header_frame.setStyleSheet("background-color: #1e293b; border-radius: 6px; padding: 4px;")
        header_layout = QHBoxLayout(header_frame)
        header_layout.setContentsMargins(6, 4, 6, 4)
        
        self.lbl_file_info = QLabel("Chưa mở tệp nào (Kéo thả hoặc chọn tệp bất kỳ)")
        self.lbl_file_info.setStyleSheet("font-weight: bold; color: #38bdf8;")
        header_layout.addWidget(self.lbl_file_info, stretch=1)
        
        self.btn_open_file = QPushButton("📂 Mở Tệp Bất Kỳ...")
        self.btn_open_file.setObjectName("btn_secondary")
        self.btn_open_file.clicked.connect(self.browse_and_open_file)
        header_layout.addWidget(self.btn_open_file)
        
        self.btn_analyze = QPushButton("⚡ Phân Tích Thử Vỉa Ngay")
        self.btn_analyze.setObjectName("btn_success")
        self.btn_analyze.setEnabled(False)
        self.btn_analyze.clicked.connect(self.trigger_analysis)
        header_layout.addWidget(self.btn_analyze)
        
        layout.addWidget(header_frame)
        
        # 2. Tab Widget hiển thị nội dung theo phân loại
        self.tab_widget = QTabWidget()
        
        # Tab 1: Dữ liệu Bảng (Table Grid View)
        self.table_widget = QTableWidget()
        self.table_widget.setAlternatingRowColors(True)
        self.tab_widget.addTab(self.table_widget, "📊 Bảng Dữ Liệu")
        
        # Tab 2: Văn Bản / Mã Nguồn (Raw Text View)
        self.text_editor = QPlainTextEdit()
        self.text_editor.setReadOnly(True)
        self.text_editor.setFont(QFont("Consolas", 11))
        self.tab_widget.addTab(self.text_editor, "📝 Văn Bản / Code")
        
        # Tab 3: Xem Hình Ảnh (Image Preview)
        self.scroll_image = QScrollArea()
        self.lbl_image = QLabel("Không có ảnh")
        self.lbl_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll_image.setWidget(self.lbl_image)
        self.scroll_image.setWidgetResizable(True)
        self.tab_widget.addTab(self.scroll_image, "🖼️ Hình Ảnh")
        
        # Tab 4: Soi Nhị Phân (Hex Dump Inspector)
        self.hex_editor = QPlainTextEdit()
        self.hex_editor.setReadOnly(True)
        self.hex_editor.setFont(QFont("Consolas", 10))
        self.tab_widget.addTab(self.hex_editor, "🔍 Soi Hex Nhị Phân")
        
        layout.addWidget(self.tab_widget)
        
    def browse_and_open_file(self):
        """Mở hộp thoại cho phép chọn BẤT KỲ định dạng tệp nào."""
        from src.utils.paths import get_project_root
        file_filter = (
            "Mọi Định Dạng Tệp (*.*);;"
            "Dữ Liệu Thử Vỉa & Bảng Tính (*.csv *.tsv *.txt *.dat *.prn *.las *.xlsx *.xls *.json *.parquet);;"
            "Dữ Liệu Giếng Khoan LAS (*.las *.vol *.prd);;"
            "Tài Liệu Văn Bản (*.md *.html *.log *.py *.xml);;"
            "Hình Ảnh (*.png *.jpg *.jpeg *.bmp *.svg)"
        )
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Chọn Tệp Bất Kỳ Để Xem & Phân Tích", get_project_root(), file_filter
        )
        if filepath:
            self.load_file(filepath)
            
    def load_file(self, filepath):
        """
        Nạp và hiển thị nội dung tệp dựa trên định dạng.
        """
        if not os.path.exists(filepath):
            QMessageBox.warning(self, "Lỗi", f"Không tìm thấy tệp:\n{filepath}")
            return False
            
        self.current_filepath = filepath
        fname = os.path.basename(filepath)
        fsize = os.path.getsize(filepath)
        fext = os.path.splitext(fname)[1].lower()
        
        # Định dạng kích thước tệp
        size_str = f"{fsize} B" if fsize < 1024 else (f"{fsize/1024:.1f} KB" if fsize < 1024**2 else f"{fsize/(1024**2):.1f} MB")
        self.lbl_file_info.setText(f"📄 {fname} ({size_str}) - Định dạng [{fext or 'N/A'}]")
        
        self.current_dataframe = None
        self.btn_analyze.setEnabled(False)
        
        # 1. Thử nạp dưới dạng Bảng Dữ Liệu thông minh (hỗ trợ mọi định dạng bảng, dấu phẩy thập phân, .xlsx stdlib fallback, .las...)
        loaded_table = False
        try:
            if fext in ['.csv', '.tsv', '.txt', '.dat', '.prn', '.las', '.xlsx', '.xls', '.parquet', '.json']:
                from src.data.preprocessor import read_any_welltest_file
                df = read_any_welltest_file(filepath)
                if df is not None and len(df) > 0:
                    self.populate_table(df.head(1000))
                    self.current_dataframe = df
                    loaded_table = True
        except Exception:
            pass
            
        # 2. Nạp văn bản thuần (Text)
        loaded_text = False
        try:
            with open(filepath, 'r', encoding='utf-8', errors='replace') as tf:
                content = tf.read(200000)  # Đọc tối đa 200KB đầu để xem trước
                self.text_editor.setPlainText(content)
                loaded_text = True
        except Exception:
            self.text_editor.setPlainText("(Không thể đọc dạng văn bản thuần)")
            
        # 3. Nạp hình ảnh (Image)
        loaded_image = False
        if fext in ['.png', '.jpg', '.jpeg', '.bmp', '.svg', '.gif']:
            pixmap = QPixmap(filepath)
            if not pixmap.isNull():
                self.lbl_image.setPixmap(pixmap.scaled(800, 600, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
                loaded_image = True
        if not loaded_image:
            self.lbl_image.setText("(Tệp này không phải là hình ảnh)")
            
        # 4. Nạp Hex Dump
        try:
            with open(filepath, 'rb') as bf:
                raw_bytes = bf.read(2048)  # 2KB đầu
            hex_lines = []
            for i in range(0, len(raw_bytes), 16):
                chunk = raw_bytes[i:i+16]
                hex_part = " ".join(f"{b:02X}" for b in chunk)
                ascii_part = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
                hex_lines.append(f"{i:08X}  {hex_part:<48}  |{ascii_part}|")
            self.hex_editor.setPlainText("\n".join(hex_lines))
        except Exception as e:
            self.hex_editor.setPlainText(f"Lỗi khi đọc nhị phân: {e}")
            
        # Tự động chọn Tab phù hợp nhất
        if loaded_table and self.current_dataframe is not None:
            self.tab_widget.setCurrentIndex(0)
            self.btn_analyze.setEnabled(True)
        elif loaded_image:
            self.tab_widget.setCurrentIndex(2)
        elif loaded_text:
            self.tab_widget.setCurrentIndex(1)
        else:
            self.tab_widget.setCurrentIndex(3)
            
        return True
        
    def populate_table(self, df):
        """Điền dữ liệu DataFrame vào QTableWidget."""
        self.table_widget.clear()
        self.table_widget.setRowCount(min(500, len(df)))
        self.table_widget.setColumnCount(len(df.columns))
        self.table_widget.setHorizontalHeaderLabels([str(c) for c in df.columns])
        
        # Highlight cột thời gian và áp suất nếu phát hiện
        cols_lower = [str(c).lower().strip() for c in df.columns]
        time_idx = -1
        pres_idx = -1
        for kw in ['time_hours', 'time', 't_hr', 't', 'dt']:
            if kw in cols_lower:
                time_idx = cols_lower.index(kw)
                break
        for kw in ['pressure_psia', 'pressure', 'p_wf', 'p', 'dp']:
            if kw in cols_lower:
                pres_idx = cols_lower.index(kw)
                break
                
        for row_idx in range(min(500, len(df))):
            row_vals = df.iloc[row_idx]
            for col_idx in range(len(df.columns)):
                val = row_vals.iloc[col_idx]
                item = QTableWidgetItem(f"{val:.4f}" if isinstance(val, (float, np.floating)) else str(val))
                if col_idx == time_idx:
                    item.setBackground(QColor(37, 99, 235, 60))  # Xanh dương nhẹ
                elif col_idx == pres_idx:
                    item.setBackground(QColor(16, 185, 129, 60)) # Xanh lục nhẹ
                self.table_widget.setItem(row_idx, col_idx, item)
                
        self.table_widget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        
    def trigger_analysis(self):
        """Phát tín hiệu yêu cầu phân tích dữ liệu thử vỉa từ tệp đang xem."""
        if self.current_filepath:
            self.data_ready_for_analysis.emit(self.current_filepath, self.current_dataframe)
