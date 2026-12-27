"""
Preferences & Settings Dialog for PTA FlowRegime Studio.
Quản lý cấu hình mặc định (Thiết bị phần cứng, Tham số Bourdet, Độ phân giải DPI, Thư mục lưu).
"""

import os
import json
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, 
    QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit, QFileDialog, 
    QGroupBox, QMessageBox, QCheckBox, QFormLayout
)

from src.utils.paths import get_reports_dir, get_project_root

CONFIG_PATH = os.path.join(get_project_root(), "config.json")

DEFAULT_CONFIG = {
    'hardware_device': 'auto',
    'bourdet_smoothing_L': 0.25,
    'export_dpi': 300,
    'default_reports_dir': get_reports_dir(),
    'theme': 'dark',
    'gemma_server_port': 8080,
    'gemma_n_cpu_moe': 21,
    'gemma_ctx_size': 16384,
    'gemma_auto_start_after_analysis': False,
}

def load_config():
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
                cfg = json.load(f)
                return {**DEFAULT_CONFIG, **cfg}
        except Exception:
            pass
    return DEFAULT_CONFIG.copy()

def save_config(cfg):
    try:
        with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
        return True
    except Exception:
        return False

class PreferencesDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Cài Đặt Ứng Dụng (Preferences)")
        self.resize(540, 560)
        self.setMinimumSize(500, 520)
        self.config = load_config()
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        
        # 1. Nhóm Phần Cứng
        grp_hw = QGroupBox("Cấu Hình Phần Cứng & Thiết Bị Tính Toán")
        hw_layout = QHBoxLayout(grp_hw)
        hw_layout.addWidget(QLabel("Thiết bị thực thi mặc định:"))
        self.combo_device = QComboBox()
        self.combo_device.addItem("Tự Động Chọn Linh Kiện Tốt Nhất (Auto Detect)", "auto")
        self.combo_device.addItem("Ép Chạy NVIDIA CUDA GPU", "cuda")
        self.combo_device.addItem("Ép Chạy AMD / Intel DirectML", "directml")
        self.combo_device.addItem("Ép Chạy CPU Đa Nhân (Multi-Core CPU)", "cpu")
        
        # Set current value
        idx = self.combo_device.findData(self.config.get('hardware_device', 'auto'))
        if idx >= 0:
            self.combo_device.setCurrentIndex(idx)
        hw_layout.addWidget(self.combo_device)
        layout.addWidget(grp_hw)
        
        # 2. Nhóm Tham Số Thuật Toán
        grp_algo = QGroupBox("Tham Số Giải Tích & Đạo Hàm Bourdet")
        algo_layout = QHBoxLayout(grp_algo)
        algo_layout.addWidget(QLabel("Hệ số làm mịn Bourdet (L-factor):"))
        self.spin_L = QDoubleSpinBox()
        self.spin_L.setRange(0.05, 0.60)
        self.spin_L.setSingleStep(0.05)
        self.spin_L.setValue(self.config.get('bourdet_smoothing_L', 0.25))
        algo_layout.addWidget(self.spin_L)
        algo_layout.addStretch()
        layout.addWidget(grp_algo)
        
        # 3. Nhóm Xuất Báo Cáo & Giao Diện
        grp_export = QGroupBox("Cấu Hình Xuất Báo Cáo & Thư Mục")
        exp_layout = QVBoxLayout(grp_export)
        
        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Độ phân giải ảnh mặc định (DPI):"))
        self.spin_dpi = QSpinBox()
        self.spin_dpi.setRange(100, 1200)
        self.spin_dpi.setValue(self.config.get('export_dpi', 300))
        r1.addWidget(self.spin_dpi)
        r1.addStretch()
        exp_layout.addLayout(r1)
        
        r2 = QHBoxLayout()
        r2.addWidget(QLabel("Thư mục lưu báo cáo:"))
        self.txt_dir = QLineEdit(self.config.get('default_reports_dir', get_reports_dir()))
        r2.addWidget(self.txt_dir)
        self.btn_browse = QPushButton("Browse...")
        self.btn_browse.setObjectName("btn_secondary")
        self.btn_browse.clicked.connect(self.browse_dir)
        r2.addWidget(self.btn_browse)
        exp_layout.addLayout(r2)
        
        layout.addWidget(grp_export)

        # 3b. Nhóm Trợ lý Hội thoại Offline Gemma 4 26B A4B
        grp_gemma = QGroupBox("Gemma 4 26B Offline Copilot")
        gemma_form = QFormLayout(grp_gemma)

        self.spin_gemma_port = QSpinBox()
        self.spin_gemma_port.setRange(1024, 65535)
        self.spin_gemma_port.setValue(int(self.config.get('gemma_server_port', 8080)))
        gemma_form.addRow("Cổng nội bộ llama-server (Port):", self.spin_gemma_port)

        self.spin_gemma_moe = QSpinBox()
        self.spin_gemma_moe.setRange(0, 64)
        self.spin_gemma_moe.setValue(int(self.config.get('gemma_n_cpu_moe', 21)))
        gemma_form.addRow("Số lớp MoE đẩy lên RAM CPU (--n-cpu-moe):", self.spin_gemma_moe)

        self.spin_gemma_ctx = QSpinBox()
        self.spin_gemma_ctx.setRange(2048, 65536)
        self.spin_gemma_ctx.setSingleStep(1024)
        self.spin_gemma_ctx.setValue(int(self.config.get('gemma_ctx_size', 16384)))
        gemma_form.addRow("Kích thước ngữ cảnh (-c tokens):", self.spin_gemma_ctx)

        self.chk_gemma_autostart = QCheckBox("Tự động nạp Gemma 4 26B sau khi phân tích DL hoàn tất")
        self.chk_gemma_autostart.setChecked(bool(self.config.get('gemma_auto_start_after_analysis', False)))
        gemma_form.addRow("", self.chk_gemma_autostart)

        layout.addWidget(grp_gemma)
        
        # 4. Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        
        self.btn_cancel = QPushButton("Hủy")
        self.btn_cancel.setObjectName("btn_secondary")
        self.btn_cancel.clicked.connect(self.reject)
        btn_layout.addWidget(self.btn_cancel)
        
        self.btn_save = QPushButton("Lưu Cài Đặt")
        self.btn_save.setObjectName("btn_success")
        self.btn_save.clicked.connect(self.save_and_close)
        btn_layout.addWidget(self.btn_save)
        
        layout.addLayout(btn_layout)
        
    def browse_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Chọn Thư Mục Báo Cáo Mặc Định", self.txt_dir.text())
        if d:
            self.txt_dir.setText(d)
            
    def save_and_close(self):
        self.config['hardware_device'] = self.combo_device.currentData()
        self.config['bourdet_smoothing_L'] = self.spin_L.value()
        self.config['export_dpi'] = self.spin_dpi.value()
        self.config['default_reports_dir'] = self.txt_dir.text().strip()
        self.config['gemma_server_port'] = int(self.spin_gemma_port.value())
        self.config['gemma_n_cpu_moe'] = int(self.spin_gemma_moe.value())
        self.config['gemma_ctx_size'] = int(self.spin_gemma_ctx.value())
        self.config['gemma_auto_start_after_analysis'] = bool(self.chk_gemma_autostart.isChecked())
        save_config(self.config)
        QMessageBox.information(self, "Đã Lưu", "Cài đặt đã được lưu thành công vào config.json!")
        self.accept()
