"""
Offline Setup Wizard GUI for PTA FlowRegime Studio (PyQt6).
Thuật sĩ cài đặt ngoại tuyến 5 bước:
1. Chào mừng & Chẩn đoán phần cứng máy đích (CPU, GPU, RAM, VRAM)
2. Chọn thư mục cài đặt tùy ý (ổ C, D, E, USB...)
3. Lựa chọn các gói tài nguyên kèm theo (Kho 100 datasets, Tài liệu PDF, Shortcut Icon)
4. Tiến trình sao chép tệp & tạo kịch bản khởi chạy / gỡ cài đặt
5. Hoàn tất & Khởi chạy ứng dụng ngay
"""

import os
import sys
import stat
import shutil
import platform
import subprocess
try:
    import psutil
except ImportError:
    psutil = None

from PyQt6.QtWidgets import (
    QApplication, QWizard, QWizardPage, QVBoxLayout, QHBoxLayout, 
    QLabel, QLineEdit, QPushButton, QFileDialog, QCheckBox, 
    QProgressBar, QMessageBox, QGroupBox
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QPixmap, QIcon, QFont

# Đường dẫn project
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.create_desktop_shortcut import create_desktop_shortcut, create_start_menu_shortcut
from src.ui.theme import apply_theme


def find_resource_path(rel_path):
    """
    Tìm kiếm nguồn tệp tài nguyên an toàn tuyệt đối:
    1. Ưu tiên thư mục đóng gói nội tại PyInstaller (_MEIPASS) nếu chạy từ Setup.exe.
    2. Thư mục chứa tệp thực thi (exe_dir).
    3. Thư mục gốc dự án (dev_root).
    """
    candidates = []
    if hasattr(sys, '_MEIPASS'):
        candidates.append(os.path.join(sys._MEIPASS, rel_path))
    if getattr(sys, 'frozen', False):
        exe_dir = os.path.dirname(os.path.abspath(sys.executable))
        candidates.append(os.path.join(exe_dir, rel_path))
    else:
        dev_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
        candidates.append(os.path.join(dev_root, rel_path))
        if len(sys.argv) > 0 and sys.argv[0]:
            exe_dir = os.path.dirname(os.path.abspath(sys.argv[0]))
            candidates.append(os.path.join(exe_dir, rel_path))
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return None


def _remove_readonly(func, path, excinfo):
    """Gỡ thuộc tính Read-Only nếu tệp đích bị khóa khi xóa ghi đè."""
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        pass


def safe_copy_file(src, dst):
    """Sao chép tệp an toàn: bỏ qua nếu nguồn và đích là cùng 1 tệp vật lý."""
    if not src or not os.path.exists(src):
        return False
    src_abs = os.path.normcase(os.path.abspath(src))
    dst_abs = os.path.normcase(os.path.abspath(dst))
    if src_abs == dst_abs:
        return True
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    if os.path.exists(dst):
        try:
            os.chmod(dst, stat.S_IWRITE)
        except Exception:
            pass
    shutil.copy2(src, dst)
    return True


def safe_copy_tree(src, dst):
    """Sao chép thư mục an toàn: bảo vệ trường hợp cài đè vào chính thư mục nguồn."""
    if not src or not os.path.exists(src):
        return False
    src_abs = os.path.normcase(os.path.abspath(src))
    dst_abs = os.path.normcase(os.path.abspath(dst))
    if src_abs == dst_abs:
        return True
    if os.path.exists(dst):
        shutil.rmtree(dst, onerror=_remove_readonly)
    shutil.copytree(
        src,
        dst,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo', '.pytest_cache', '.private_keys', '*.key'),
    )
    return True

def detect_installer_hardware():
    """Dò quét cấu hình phần cứng máy đích độc lập, siêu nhẹ, không phụ thuộc NumPy/PyTorch."""
    os_name = f"{platform.system()} {platform.release()} ({platform.machine()})"
    total_ram = 8.0
    avail_ram = 4.0
    if psutil is not None:
        try:
            mem = psutil.virtual_memory()
            total_ram = round(mem.total / (1024**3), 2)
            avail_ram = round(mem.available / (1024**3), 2)
        except Exception:
            pass

    cpu_phys = os.cpu_count() or 4
    cpu_log = os.cpu_count() or 4
    if psutil is not None:
        try:
            cpu_phys = psutil.cpu_count(logical=False) or cpu_phys
            cpu_log = psutil.cpu_count(logical=True) or cpu_log
        except Exception:
            pass

    gpu_name = "N/A"
    if platform.system() == 'Windows':
        try:
            import subprocess
            cmd = ["powershell", "-NoProfile", "-Command", 
                   "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
            if res.returncode == 0 and res.stdout.strip():
                lines = [l.strip() for l in res.stdout.strip().splitlines() if l.strip()]
                for l in lines:
                    if any(k in l.upper() for k in ['NVIDIA', 'GEFORCE', 'RTX', 'GTX', 'RADEON', 'QUADRO']):
                        gpu_name = l
                        break
                if gpu_name == "N/A" and lines:
                    gpu_name = lines[0]
        except Exception:
            pass

    if any(k in gpu_name.upper() for k in ['NVIDIA', 'RTX', 'GTX']):
        profile = f"Ultra GPU Acceleration (NVIDIA {gpu_name} - Tensor Cores)"
    elif any(k in gpu_name.upper() for k in ['RADEON', 'AMD', 'INTEL']):
        profile = f"DirectML Hardware Acceleration ({gpu_name})"
    else:
        profile = f"High-Performance Multi-Core CPU ({cpu_phys} Cores - OpenMP)"

    return {
        'os': os_name,
        'cpu_physical': cpu_phys,
        'cpu_logical': cpu_log,
        'ram_total_gb': total_ram,
        'ram_available_gb': avail_ram,
        'gpu_name': gpu_name,
        'profile_name': profile
    }


def detect_optional_llm_engine() -> dict:
    """
    Kiểm tra sự tồn tại của gói AI hội thoại tùy chọn `llm_engine/` (llama-server.exe + *.gguf)
    nằm ngang hàng với Setup.exe / thư mục gốc dự án mà không nhúng ~15GB vào trình cài đặt.
    """
    candidates = []
    if getattr(sys, 'frozen', False):
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "llm_engine"))
    dev_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
    candidates.append(os.path.join(dev_root, "llm_engine"))
    candidates.append(os.path.join(os.getcwd(), "llm_engine"))

    seen = set()
    unique_dirs = []
    for d in candidates:
        norm = os.path.normcase(os.path.abspath(d))
        if norm not in seen:
            seen.add(norm)
            unique_dirs.append(d)

    for eng_dir in unique_dirs:
        if not os.path.isdir(eng_dir):
            continue
        bin_path = None
        for bname in ("llama-server.exe", "llama-server"):
            for sub in (eng_dir, os.path.join(eng_dir, "bin")):
                cand = os.path.join(sub, bname)
                if os.path.isfile(cand):
                    bin_path = cand
                    break
            if bin_path:
                break

        gguf_path = None
        lora_path = None
        has_mmproj = False
        for sub in (eng_dir, os.path.join(eng_dir, "models")):
            if not os.path.isdir(sub):
                continue
            for fname in sorted(os.listdir(sub)):
                low = fname.lower()
                full = os.path.join(sub, fname)
                if not low.endswith(".gguf") or not os.path.isfile(full):
                    continue
                if low.startswith("mmproj"):
                    has_mmproj = True
                elif "lora" in low:
                    lora_path = full
                elif gguf_path is None or "gemma-4-26b" in low:
                    gguf_path = full

        if bin_path and gguf_path:
            mname = os.path.basename(gguf_path)
            lname = os.path.basename(lora_path) if lora_path else None
            return {
                'available': True,
                'engine_dir': eng_dir,
                'binary_path': bin_path,
                'model_path': gguf_path,
                'model_name': mname,
                'has_mmproj': has_mmproj,
                'has_lora': lora_path is not None,
                'lora_name': lname,
                'status_label': f"Sẵn sàng ({mname} + {lname})" if lname else f"Sẵn sàng ({mname})",
            }

    default_dir = unique_dirs[0] if unique_dirs else os.path.join(dev_root, "llm_engine")
    return {
        'available': False,
        'engine_dir': default_dir,
        'binary_path': None,
        'model_path': None,
        'model_name': None,
        'has_mmproj': False,
        'has_lora': False,
        'lora_name': None,
        'status_label': "Chưa cài đặt (Tùy chọn bổ sung vào thư mục llm_engine/)",
    }

class WelcomePage(QWizardPage):
    """Trang 1: Chào mừng & Dò quét phần cứng ban đầu."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTitle("Chào Mừng Đến Với Bộ Cài Đặt PTA FlowRegime Studio")
        self.setSubTitle("Hệ thống tự động phát hiện linh kiện máy tính và chuẩn bị cấu hình tối ưu.")
        
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        
        # Banner
        banner = QHBoxLayout()
        lbl_icon = QLabel()
        icon_path = find_resource_path(os.path.join("src", "ui", "assets", "icon.png"))
        if icon_path and os.path.exists(icon_path):
            pix = QPixmap(icon_path).scaled(64, 64, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            lbl_icon.setPixmap(pix)
        banner.addWidget(lbl_icon)
        
        v_txt = QVBoxLayout()
        t1 = QLabel("PTA FlowRegime Studio v4.2 (4-Agent PTA Diagnostic Suite)")
        t1.setStyleSheet("font-size: 17px; font-weight: bold; color: #38bdf8;")
        t2 = QLabel("Phần mềm nhận diện chế độ dòng chảy & thẩm định kỹ thuật mỏ bằng AI Ngũ Tác Tử")
        t2.setStyleSheet("color: #94a3b8;")
        v_txt.addWidget(t1)
        v_txt.addWidget(t2)
        banner.addLayout(v_txt)
        banner.addStretch()
        layout.addLayout(banner)
        
        # Kết quả quét phần cứng
        grp_hw = QGroupBox("Kết Quả Dò Quét Phần Cứng Máy Tính Hiện Tại")
        hw_layout = QVBoxLayout(grp_hw)
        
        info = detect_installer_hardware()
        llm_info = detect_optional_llm_engine()
        llm_col = "#10b981" if llm_info['available'] else "#f59e0b"
        hw_text = (
            f"• <b>Hệ Điều Hành:</b> {info['os']}<br>"
            f"• <b>Bộ Vi Xử Lý (CPU):</b> {info['cpu_physical']} nhân vật lý / {info['cpu_logical']} luồng xử lý<br>"
            f"• <b>Bộ Nhớ RAM:</b> {info['ram_available_gb']} GB khả dụng / {info['ram_total_gb']} GB tổng<br>"
            f"• <b>Card Đồ Họa (GPU):</b> {info['gpu_name']}<br>"
            f"• <b>Cấu Hình Tối Ưu Tự Động:</b> <span style='color: #10b981; font-weight: bold;'>{info['profile_name']}</span><br>"
            f"• <b>Gemma 4 26B Offline Copilot (llm_engine/):</b> <span style='color: {llm_col}; font-weight: bold;'>{llm_info['status_label']}</span>"
        )
        lbl_hw = QLabel(hw_text)
        lbl_hw.setStyleSheet("line-height: 1.5;")
        hw_layout.addWidget(lbl_hw)
        layout.addWidget(grp_hw)
        
        lbl_note = QLabel("Nhấn 'Next' để tiếp tục chọn nơi cài đặt phần mềm.")
        lbl_note.setStyleSheet("color: #64748b; font-style: italic;")
        layout.addWidget(lbl_note)

class DestinationPage(QWizardPage):
    """Trang 2: Chọn thư mục cài đặt."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTitle("Chọn Vị Trí Cài Đặt Ứng Dụng")
        self.setSubTitle("Chọn thư mục trên máy tính mà bạn muốn cài đặt PTA FlowRegime Studio.")
        
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        
        lbl_info = QLabel("Bộ cài đặt sẽ sao chép các tệp chương trình và tài nguyên vào thư mục sau:")
        layout.addWidget(lbl_info)
        
        h_box = QHBoxLayout()
        # Mặc định ưu tiên AppData hoặc thư mục người dùng để không cần quyền Admin
        default_install = os.path.join(os.environ.get('LOCALAPPDATA', 'C:'), 'Programs', 'PTA FlowRegime Studio')
        self.txt_dest = QLineEdit(default_install)
        self.registerField("dest_dir*", self.txt_dest)
        h_box.addWidget(self.txt_dest)
        
        btn_browse = QPushButton("Browse...")
        btn_browse.clicked.connect(self.browse_dir)
        h_box.addWidget(btn_browse)
        layout.addLayout(h_box)
        
        self.lbl_space = QLabel()
        self.update_space_info()
        layout.addWidget(self.lbl_space)
        layout.addStretch()
        
    def browse_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Chọn Thư Mục Cài Đặt", self.txt_dest.text())
        if d:
            self.txt_dest.setText(os.path.join(d, "PTA FlowRegime Studio"))
            self.update_space_info()
            
    def update_space_info(self):
        llm_info = detect_optional_llm_engine()
        need_str = "~200 MB (Bản lõi) / ~19.2 GB (Kèm Gemma 4 26B Offline)" if llm_info['available'] else "~200 MB"
        try:
            drive = os.path.splitdrive(self.txt_dest.text())[0] or "C:"
            usage = shutil.disk_usage(drive + "\\")
            free_gb = usage.free / (1024**3)
            self.lbl_space.setText(f"Dung lượng cần thiết: {need_str} | Dung lượng khả dụng trên ổ {drive}: {free_gb:.1f} GB")
        except Exception:
            self.lbl_space.setText(f"Dung lượng cần thiết: {need_str}")

class ComponentsPage(QWizardPage):
    """Trang 3: Tùy chọn các gói tài nguyên kèm theo."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTitle("Lựa Chọn Các Gói Tài Nguyên Cài Đặt")
        self.setSubTitle("Chọn các thành phần bạn muốn cài đặt cùng với phần mềm:")
        
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        
        self.chk_core = QCheckBox("Gói Lõi Hệ Thống Đa Tác Tử AI (Multi-Agent System) & Bộ Trọng Số Mô Hình (Bắt buộc)")
        self.chk_core.setChecked(True)
        self.chk_core.setEnabled(False) # Bắt buộc
        self.chk_core.setStyleSheet("font-weight: bold; color: #38bdf8;")
        layout.addWidget(self.chk_core)
        
        # Hộp thông tin chi tiết các Agent làm việc
        agent_box = QGroupBox("Danh Sách Các Tác Tử AI (Agents) & Trọng Số Đi Kèm Trong Gói Lõi:")
        agent_box.setStyleSheet("QGroupBox { background: #0f172a; border: 1px solid #334155; border-radius: 6px; padding: 10px; margin-top: 5px; color: #94a3b8; }")
        agent_layout = QVBoxLayout(agent_box)
        agent_layout.setSpacing(4)
        
        agents_info = [
            "🤖 <b>ResNet-1D Expert Agent</b>: Tác tử phân tích độ dốc cục bộ Bourdet (m = 1, 1/2, 1/4, 0).",
            "🧠 <b>Transformer-1D Expert Agent</b>: Tác tử Cross-Attention liên kết chuỗi thời gian pha sớm - giữa - muộn.",
            "⚡ <b>Bi-Mamba-1D Expert Agent (v4.0 Parallel Scan)</b>: Tác tử State Space Model (SSM) quét song song O(log L) khử nhiễu cảm biến PDG.",
            "🌊 <b>Wavelet-KAN-1D Expert Agent</b>: Tác tử Kolmogorov-Arnold Network với hàm kích hoạt sóng con xấp xỉ phi tuyến chính xác cao.",
            "📝 <b>ReservoirEngineeringReviewAgent</b>: Tác tử Chuyên gia Nhận xét & Thẩm định Kỹ thuật Mỏ 5 phần trên Báo cáo PDF 5 trang.",
            "⚖️ <b>Coordinator Agent (v4.0 Adaptive Consensus & Physics Gate)</b>: Điều phối Shannon Entropy, Cổng vật lý Bourdet, Khử tích chập Von Schroeter, Peng-Robinson EoS & Deck ECLIPSE/CMG.",
            "👨‍🔬 <b>Engineer Expert Agent</b>: Tác tử tri thức Kỹ sư Thử vỉa đối chiếu Ground Truth & Giải tích độ dốc Bourdet tự động.",
            "📦 <b>Model Weights Pre-trained</b>: best_resnet1d.pth, best_transformer.pth, best_mamba1d.pth, best_wavelet_kan1d.pth."
        ]
        for info in agents_info:
            lbl = QLabel(info)
            lbl.setStyleSheet("color: #cbd5e1; font-size: 11px;")
            agent_layout.addWidget(lbl)
        layout.addWidget(agent_box)
        
        self.chk_datasets = QCheckBox("Kho 1.000 Bộ Dữ Liệu Thử Vỉa Chuẩn Quốc Tế Chính Thống (SPE, Petrobras 20,000, Volve, Bạch Hổ) (~35 MB)")
        self.chk_datasets.setChecked(True)
        self.registerField("install_datasets", self.chk_datasets)
        layout.addWidget(self.chk_datasets)
        
        self.chk_docs = QCheckBox("Bộ Tài Liệu Kế Hoạch & Sơ Đồ Kiến Trúc Nơ-ron PDF (Gửi Giảng viên) (~2 MB)")
        self.chk_docs.setChecked(True)
        self.registerField("install_docs", self.chk_docs)
        layout.addWidget(self.chk_docs)

        llm_info = detect_optional_llm_engine()
        llm_caption = (
            f"Gói Trợ Lý Hội Thoại Offline Gemma 4 26B (llm_engine/ - {llm_info['status_label']})"
        )
        self.chk_llm_engine = QCheckBox(llm_caption)
        self.chk_llm_engine.setChecked(bool(llm_info['available']))
        if not llm_info['available']:
            self.chk_llm_engine.setToolTip(
                f"Chưa tìm thấy llama-server.exe + .gguf tại {llm_info['engine_dir']}. Có thể chép bổ sung sau khi cài."
            )
        self.registerField("install_llm_engine", self.chk_llm_engine)
        layout.addWidget(self.chk_llm_engine)
        
        self.chk_desktop_icon = QCheckBox("Tạo Biểu Tượng Lối Tắt (Shortcut & Icon) Trên Màn Hình Desktop Windows")
        self.chk_desktop_icon.setChecked(True)
        self.registerField("create_desktop_icon", self.chk_desktop_icon)
        layout.addWidget(self.chk_desktop_icon)
        
        self.chk_start_menu = QCheckBox("Thêm Lối Tắt Vào Menu Start Của Windows")
        self.chk_start_menu.setChecked(True)
        self.registerField("create_start_menu", self.chk_start_menu)
        layout.addWidget(self.chk_start_menu)
        
        layout.addStretch()

class InstallWorker(QThread):
    progress_signal = pyqtSignal(int, str)
    finished_signal = pyqtSignal(bool, str)

    def __init__(self, dest_dir, install_datasets, install_docs, create_desktop, create_start, copy_llm_engine=False):
        super().__init__()
        self.dest_dir = dest_dir
        self.install_datasets = install_datasets
        self.install_docs = install_docs
        self.create_desktop = create_desktop
        self.create_start = create_start
        self.copy_llm_engine = copy_llm_engine

    def find_source(self, rel_path):
        """Tìm kiếm nguồn tệp dữ liệu thông qua find_resource_path ưu tiên _MEIPASS."""
        return find_resource_path(rel_path)

    def write_fallback_run_app(self, target_path):
        """Tự động sinh tệp run_app.py chuẩn mực nếu tệp nguồn không có sẵn."""
        content = '''"""
PTA FlowRegime Studio Launcher.
Khởi chạy ứng dụng máy tính native với High-DPI scaling và icon chuyên dụng.
"""
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
try:
    os.chdir(PROJECT_ROOT)
except Exception:
    pass

for _k in ['QT_PLUGIN_PATH', 'QML2_IMPORT_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH', '_MEIPASS2', 'PYTHONPATH', 'PYTHONHOME']:
    _v = os.environ.get(_k, '')
    if '_MEI' in _v or (_v and _k.startswith('QT_') and not os.path.exists(_v)):
        os.environ.pop(_k, None)

def main():
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtGui import QIcon
    from PyQt6.QtCore import Qt
    
    if hasattr(Qt.ApplicationAttribute, 'AA_EnableHighDpiScaling'):
        try:
            QApplication.setAttribute(Qt.ApplicationAttribute.AA_EnableHighDpiScaling, True)
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setApplicationName("PTA FlowRegime Studio")
    icon_p = os.path.join(PROJECT_ROOT, "src", "ui", "assets", "icon.png")
    if os.path.exists(icon_p):
        app.setWindowIcon(QIcon(icon_p))
    from src.ui.theme import apply_theme
    apply_theme(app, "dark")
    from src.ui.desktop_app import PTAFlowRegimeStudio
    window = PTAFlowRegimeStudio()
    window.show()
    return app.exec()

if __name__ == "__main__":
    sys.exit(main())
'''
        try:
            with open(target_path, 'w', encoding='utf-8') as f:
                f.write(content)
        except Exception:
            pass

    def write_fallback_requirements(self, target_path):
        """Sinh requirements.txt phòng trường hợp tệp nguồn bị thất lạc."""
        content = "numpy>=1.24.0\nscipy>=1.10.0\nmatplotlib>=3.7.0\npandas>=2.0.0\nscikit-learn>=1.2.0\ntorch>=2.0.0\nPyQt6>=6.5.0\nonnx>=1.14.0\nonnxruntime>=1.15.0\nopenpyxl>=3.1.0\n"
        try:
            with open(target_path, 'w', encoding='utf-8') as f:
                f.write(content)
        except Exception:
            pass

    def _copy_llm_engine_with_progress(self, llm_src: str, llm_dst: str):
        """Sao chép llm_engine/ theo luồng buffer 16 MB kèm tiến độ chi tiết, bỏ qua tệp .zip thừa."""
        if not llm_src or not os.path.isdir(llm_src):
            return
        if os.path.normcase(os.path.abspath(llm_src)) == os.path.normcase(os.path.abspath(llm_dst)):
            return
        os.makedirs(llm_dst, exist_ok=True)
        files_to_copy = []
        total_bytes = 0
        for root, _, files in os.walk(llm_src):
            for fname in sorted(files):
                if fname.lower().endswith('.zip'):
                    continue
                sp = os.path.join(root, fname)
                rel = os.path.relpath(sp, llm_src)
                dp = os.path.join(llm_dst, rel)
                fsize = os.path.getsize(sp)
                files_to_copy.append((sp, dp, fname, fsize))
                total_bytes += fsize

        copied_bytes = 0
        chunk_size = 16 * 1024 * 1024
        last_pct = -1
        for sp, dp, fname, _ in files_to_copy:
            os.makedirs(os.path.dirname(os.path.abspath(dp)), exist_ok=True)
            if os.path.exists(dp):
                try:
                    os.chmod(dp, stat.S_IWRITE)
                except Exception:
                    pass
            with open(sp, 'rb') as fsrc, open(dp, 'wb') as fdst:
                while True:
                    buf = fsrc.read(chunk_size)
                    if not buf:
                        break
                    fdst.write(buf)
                    copied_bytes += len(buf)
                    if total_bytes > 0:
                        pct = 52 + int(12 * (copied_bytes / total_bytes))
                        if pct != last_pct:
                            last_pct = pct
                            done_gb = copied_bytes / (1024**3)
                            tot_gb = total_bytes / (1024**3)
                            self.progress_signal.emit(
                                min(64, pct),
                                f"Đang chép Gemma 4 26B ({fname}): {done_gb:.2f} / {tot_gb:.2f} GB..."
                            )
            try:
                shutil.copystat(sp, dp)
            except Exception:
                pass

    def run(self):
        try:
            os.makedirs(self.dest_dir, exist_ok=True)
            self.progress_signal.emit(10, "Đang khởi tạo thư mục cài đặt...")
            
            # 1. Sao chép src/
            self.progress_signal.emit(25, "Đang sao chép mã nguồn ứng dụng & PyQt6 engine...")
            dest_src = os.path.join(self.dest_dir, "src")
            src_source = self.find_source("src")
            if src_source and os.path.exists(src_source):
                safe_copy_tree(src_source, dest_src)
            else:
                os.makedirs(dest_src, exist_ok=True)

            # 1a. Sao chép các cây mã nguồn đã ký số: core/, app/, scripts/
            for sub_tree in ("core", "app", "scripts"):
                sub_src = self.find_source(sub_tree)
                if sub_src and os.path.exists(sub_src):
                    safe_copy_tree(sub_src, os.path.join(self.dest_dir, sub_tree))

            # 1b. Sao chép gói phụ trợ nội bộ nhẹ (vendor_pkgs: openpyxl, et_xmlfile) để xuất/đọc Excel offline 100%
            for pkg_name in ("openpyxl", "et_xmlfile"):
                pkg_src = self.find_source(os.path.join("vendor_pkgs", pkg_name))
                if not pkg_src:
                    pkg_src = self.find_source(os.path.join("site-packages", pkg_name))
                if pkg_src and os.path.exists(pkg_src):
                    safe_copy_tree(pkg_src, os.path.join(self.dest_dir, "vendor_pkgs", pkg_name))

            # 2. Sao chép weights data/ & onnx/
            self.progress_signal.emit(50, "Đang sao chép trọng số mô hình ResNet-1D, Transformer-1D, Mamba-1D, Wavelet-KAN-1D & ONNX...")
            dest_data = os.path.join(self.dest_dir, "data")
            os.makedirs(dest_data, exist_ok=True)
            for w in ['best_resnet1d.pth', 'best_transformer.pth', 'best_mamba1d.pth', 'best_wavelet_kan1d.pth', 'best_hierarchical_pta_v5.pth', 'hierarchical_meta_v5.json', 'v4_calibration.json']:
                w_source = self.find_source(os.path.join("data", w))
                if w_source and os.path.exists(w_source):
                    safe_copy_file(w_source, os.path.join(dest_data, w))

            # 2b. Sao chép gói llm_engine/ tùy chọn nếu người dùng đã chuẩn bị cạnh bộ cài đặt
            if self.copy_llm_engine:
                llm_info = detect_optional_llm_engine()
                llm_src = llm_info['engine_dir'] if llm_info['available'] else self.find_source("llm_engine")
                if llm_src and os.path.isdir(llm_src):
                    self.progress_signal.emit(52, "Đang sao chép mô-đun trợ lý offline Gemma 4 26B (llm_engine/)...")
                    self._copy_llm_engine_with_progress(llm_src, os.path.join(self.dest_dir, "llm_engine"))

            onnx_source = self.find_source(os.path.join("data", "onnx"))
            if onnx_source and os.path.exists(onnx_source):
                dest_onnx = os.path.join(dest_data, "onnx")
                safe_copy_tree(onnx_source, dest_onnx)
                    
            # 3. Sao chép 1.000 datasets nếu chọn
            if self.install_datasets:
                self.progress_signal.emit(65, "Đang sao chép kho 1.000 bộ dữ liệu thử vỉa mẫu chuẩn...")
                raw_source = self.find_source(os.path.join("data", "raw"))
                if raw_source and os.path.exists(raw_source):
                    dest_raw = os.path.join(dest_data, "raw")
                    safe_copy_tree(raw_source, dest_raw)
                    
            # 4. Sao chép PDF và tài liệu báo cáo đối sánh nếu chọn
            if self.install_docs:
                self.progress_signal.emit(75, "Đang sao chép tài liệu PDF học thuật, đề cương & báo cáo đối sánh...")
                for doc_file in [
                    'Implementation_Plan.pdf',
                    'So_Do_Quy_Trinh_Kiem_Thu_Mang_Neuron_Agent.pdf',
                    'De_Cuong_Nghien_Cuu_De_Tai_VSP_Volve.pdf',
                    'De_Cuong_Nghien_Cuu_De_Tai_VSP_Volve.md',
                    'BAO_CAO_DANH_GIA_THU_NGHIEM_VA_NANG_CAP_V4_0.md',
                    'BAO_CAO_DANH_GIA_THU_NGHIEM_VA_NANG_CAP_V4_0.pdf',
                    'PTAv4.md',
                    'sosanh.md',
                    'tomtat.md',
                    'TUTORIAL_HUONG_DAN_SU_DUNG.md',
                    'thong_tin_nang_cap.md',
                    'TAI_LIEU_TONG_HOP_TOAN_DIEN_DU_AN_PTA_STUDIO.md',
                    'README_HUONG_DAN_CAI_DAT.txt'
                ]:
                    doc_source = self.find_source(doc_file)
                    if doc_source and os.path.exists(doc_source):
                        try:
                            safe_copy_file(doc_source, os.path.join(self.dest_dir, doc_file))
                        except Exception:
                            pass
                        
            # 5. Sao chép launcher scripts & tệp thực thi độc lập
            self.progress_signal.emit(85, "Đang tạo kịch bản khởi chạy an toàn & gỡ cài đặt...")
            dest_run_app = os.path.join(self.dest_dir, "run_app.py")
            run_app_source = self.find_source("run_app.py")
            if run_app_source and os.path.exists(run_app_source):
                safe_copy_file(run_app_source, dest_run_app)
            elif not os.path.exists(dest_run_app):
                self.write_fallback_run_app(dest_run_app)
            
            # Sao chép Run_Portable.bat nếu có
            port_source = self.find_source("Run_Portable.bat")
            if port_source and os.path.exists(port_source):
                safe_copy_file(port_source, os.path.join(self.dest_dir, "Run_Portable.bat"))

            # Sao chép requirements.txt nếu có
            dest_req = os.path.join(self.dest_dir, "requirements.txt")
            req_source = self.find_source("requirements.txt")
            if req_source and os.path.exists(req_source):
                safe_copy_file(req_source, dest_req)
            elif not os.path.exists(dest_req):
                self.write_fallback_requirements(dest_req)

            # Sao chép đầy đủ tệp bản quyền, chữ ký số & cấu hình build đã được ký
            for signed_root_file in (
                "LICENSE",
                "NOTICE",
                "SIGNATURE.json",
                "SIGNATURE.pub",
                "setup.py",
                "Setup.spec",
                "PTA_FlowRegime_Studio.spec",
            ):
                s_src = self.find_source(signed_root_file)
                if s_src and os.path.exists(s_src):
                    safe_copy_file(s_src, os.path.join(self.dest_dir, signed_root_file))

            # Kiểm tra tệp thực thi chính PTA_FlowRegime_Studio.exe
            app_exe_source = self.find_source("PTA_FlowRegime_Studio.exe")
            target_launcher = None
            if app_exe_source and os.path.exists(app_exe_source):
                dest_app_exe = os.path.join(self.dest_dir, "PTA_FlowRegime_Studio.exe")
                safe_copy_file(app_exe_source, dest_app_exe)
                target_launcher = dest_app_exe
            
            # Tạo Install_Dependencies.bat (ASCII thuần + goto label tuyệt đối không lỗi ngoặc cmd.exe)
            deps_bat_path = os.path.join(self.dest_dir, "Install_Dependencies.bat")
            deps_lines = [
                "@echo off",
                "title Cai Dat Thu Vien Cho PTA FlowRegime Studio",
                "cd /d \"%~dp0\"",
                "echo ===========================================================================",
                "echo  DANG KIEM TRA VA CAI DAT THU VIEN BO TRO CHO PTA FLOWREGIME STUDIO",
                "echo ===========================================================================",
                "set \"PY_CMD=\"",
                "python -c \"import sys\" >nul 2>&1",
                "if not errorlevel 1 set \"PY_CMD=python\"",
                "if defined PY_CMD goto :FOUND_PY",
                "py -c \"import sys\" >nul 2>&1",
                "if not errorlevel 1 set \"PY_CMD=py\"",
                "if defined PY_CMD goto :FOUND_PY",
                "python3 -c \"import sys\" >nul 2>&1",
                "if not errorlevel 1 set \"PY_CMD=python3\"",
                "if defined PY_CMD goto :FOUND_PY",
                "if exist \"%LOCALAPPDATA%\\Programs\\Python\\Python311\\python.exe\" set \"PY_CMD=%LOCALAPPDATA%\\Programs\\Python\\Python311\\python.exe\"",
                "if defined PY_CMD goto :FOUND_PY",
                "if exist \"%LOCALAPPDATA%\\Programs\\Python\\Python310\\python.exe\" set \"PY_CMD=%LOCALAPPDATA%\\Programs\\Python\\Python310\\python.exe\"",
                "if defined PY_CMD goto :FOUND_PY",
                "echo [LOI] May tinh chua cai dat Python hoac chua them vao bien moi truong PATH!",
                "echo Vui long truy cap https://www.python.org/downloads/ va cai dat Python 3.10 hoac 3.11",
                "echo LUU Y: Khi cai Python, hay tich chon [x] Add python.exe to PATH",
                "echo ===========================================================================",
                "pause",
                "exit /b 1",
                ":FOUND_PY",
                "echo Dang cap nhat pip va cai dat cac thu vien tu requirements.txt...",
                "\"%PY_CMD%\" -m pip install --upgrade pip",
                "\"%PY_CMD%\" -m pip install -r requirements.txt",
                "echo ===========================================================================",
                "echo [HOAN TAT] Da cai dat xong cac thu vien can thiet!",
                "echo Ban co the khoi chay phan mem bang PTA_FlowRegime_Studio.exe hoac run_app.bat.",
                "echo ===========================================================================",
                "pause",
                "exit /b 0"
            ]
            with open(deps_bat_path, 'w', encoding='utf-8', newline='\r\n') as df:
                df.write("\n".join(deps_lines) + "\n")

            # Tạo run_app.bat an toàn (ASCII thuần + goto label, khử biến môi trường _MEI)
            bat_path = os.path.join(self.dest_dir, "run_app.bat")
            bat_lines = [
                "@echo off",
                "title PTA FlowRegime Studio Launcher",
                "cd /d \"%~dp0\"",
                "set \"QT_PLUGIN_PATH=\"",
                "set \"QML2_IMPORT_PATH=\"",
                "set \"QT_QPA_PLATFORM_PLUGIN_PATH=\"",
                "set \"_MEIPASS2=\"",
                "set \"PYTHONPATH=%~dp0;%~dp0vendor_pkgs\"",
                "set \"PYTHONHOME=\"",
                "set \"PY_CMD=\"",
                "python -c \"import sys\" >nul 2>&1",
                "if not errorlevel 1 set \"PY_CMD=python\"",
                "if defined PY_CMD goto :FOUND_PY",
                "py -c \"import sys\" >nul 2>&1",
                "if not errorlevel 1 set \"PY_CMD=py\"",
                "if defined PY_CMD goto :FOUND_PY",
                "python3 -c \"import sys\" >nul 2>&1",
                "if not errorlevel 1 set \"PY_CMD=python3\"",
                "if defined PY_CMD goto :FOUND_PY",
                "if exist \"%LOCALAPPDATA%\\Programs\\Python\\Python311\\python.exe\" set \"PY_CMD=%LOCALAPPDATA%\\Programs\\Python\\Python311\\python.exe\"",
                "if defined PY_CMD goto :FOUND_PY",
                "if exist \"%LOCALAPPDATA%\\Programs\\Python\\Python310\\python.exe\" set \"PY_CMD=%LOCALAPPDATA%\\Programs\\Python\\Python310\\python.exe\"",
                "if defined PY_CMD goto :FOUND_PY",
                "if exist \"%LOCALAPPDATA%\\Programs\\Python\\Python312\\python.exe\" set \"PY_CMD=%LOCALAPPDATA%\\Programs\\Python\\Python312\\python.exe\"",
                "if defined PY_CMD goto :FOUND_PY",
                "echo ===========================================================================",
                "echo  [CANH BAO] He thong chua cai dat Python hoac chua them vao bien moi truong PATH!",
                "echo  Vui long cai dat Python 3.10+ va tich chon Add python.exe to PATH",
                "echo  hoac chay file Install_Dependencies.bat de duoc huong dan.",
                "echo ===========================================================================",
                "pause",
                "exit /b 1",
                ":FOUND_PY",
                "\"%PY_CMD%\" -c \"import PyQt6, torch, openpyxl, numpy, pandas, matplotlib, scipy, sklearn\" >nul 2>&1",
                "if not errorlevel 1 goto :LAUNCH_APP",
                "echo ===========================================================================",
                "echo  Phat hien may tinh moi chua cai dat du cac thu vien can thiet!",
                "echo  Dang tu dong chay tien trinh cai dat thu vien tu requirements.txt...",
                "echo  Vui long cho trong giay lat, thao tac chi can thuc hien 1 lan duy nhat...",
                "echo ===========================================================================",
                "\"%PY_CMD%\" -m pip install -r requirements.txt",
                "if errorlevel 1 goto :PIP_FAIL",
                ":LAUNCH_APP",
                "\"%PY_CMD%\" run_app.py",
                "if errorlevel 1 goto :APP_FAIL",
                "exit /b 0",
                ":PIP_FAIL",
                "echo [LOI] Khong the tu dong cai dat thu vien! Vui long kiem tra ket noi mang.",
                "pause",
                "exit /b 1",
                ":APP_FAIL",
                "echo [LOI] Ung dung dung lai bat thuong! Ma loi: %errorlevel%",
                "echo Vui long kiem tra thong bao loi o tren hoac startup_error.log.",
                "pause",
                "exit /b 1"
            ]
            with open(bat_path, 'w', encoding='utf-8', newline='\r\n') as bf:
                bf.write("\n".join(bat_lines) + "\n")
                
            # Tạo uninstall.bat
            uninst_path = os.path.join(self.dest_dir, "uninstall.bat")
            uninst_lines = [
                "@echo off",
                "title Go Cai Dat PTA FlowRegime Studio",
                "echo Dang go cai dat PTA FlowRegime Studio...",
                "del \"%USERPROFILE%\\Desktop\\PTA FlowRegime Studio.lnk\" >nul 2>&1",
                "echo Da xoa Desktop Shortcut.",
                "echo Ban co the xoa toan bo thu muc nay de hoan tat go cai dat.",
                "pause"
            ]
            with open(uninst_path, 'w', encoding='utf-8', newline='\r\n') as uf:
                uf.write("\n".join(uninst_lines) + "\n")
                
            # 6. Tạo Shortcut Desktop & Start Menu
            icon_ico = os.path.join(self.dest_dir, "src", "ui", "assets", "icon.ico")
            if not os.path.exists(icon_ico):
                icon_src = self.find_source(os.path.join("src", "ui", "assets", "icon.ico"))
                if icon_src and os.path.exists(icon_src):
                    safe_copy_file(icon_src, icon_ico)
            launcher_for_shortcut = target_launcher if target_launcher else bat_path
            
            if self.create_desktop:
                self.progress_signal.emit(92, "Đang tạo biểu tượng Shortcut trên Desktop...")
                create_desktop_shortcut(launcher_for_shortcut, icon_ico, "PTA FlowRegime Studio")
                
            if self.create_start:
                self.progress_signal.emit(96, "Đang tạo lối tắt trong Start Menu...")
                create_start_menu_shortcut(launcher_for_shortcut, icon_ico, "PTA FlowRegime Studio")
                
            self.progress_signal.emit(100, "Cài đặt hoàn tất thành công!")
            self.finished_signal.emit(True, "Cài đặt thành công!")
        except Exception as e:
            self.finished_signal.emit(False, str(e))

class InstallingPage(QWizardPage):
    """Trang 4: Tiến trình sao chép & cài đặt."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTitle("Đang Cài Đặt PTA FlowRegime Studio")
        self.setSubTitle("Vui lòng đợi trong giây lát khi hệ thống thiết lập phần mềm...")
        
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        
        self.lbl_status = QLabel("Chuẩn bị cài đặt...")
        layout.addWidget(self.lbl_status)
        
        self.pbar = QProgressBar()
        self.pbar.setRange(0, 100)
        self.pbar.setValue(0)
        layout.addWidget(self.pbar)
        layout.addStretch()
        self.is_done = False
        
    def initializePage(self):
        dest_dir = self.field("dest_dir")
        install_datasets = self.field("install_datasets")
        install_docs = self.field("install_docs")
        create_desktop = self.field("create_desktop_icon")
        create_start = self.field("create_start_menu")
        copy_llm_engine = bool(self.field("install_llm_engine"))

        self.worker = InstallWorker(
            dest_dir, install_datasets, install_docs, create_desktop, create_start,
            copy_llm_engine=copy_llm_engine
        )
        self.worker.progress_signal.connect(self.on_progress)
        self.worker.finished_signal.connect(self.on_finished)
        self.worker.start()
        
    def on_progress(self, val, msg):
        self.pbar.setValue(val)
        self.lbl_status.setText(msg)
        
    def on_finished(self, ok, msg):
        if ok:
            self.is_done = True
            self.completeChanged.emit()
            self.wizard().next()
        else:
            QMessageBox.critical(self, "Lỗi Cài Đặt", f"Đã xảy ra lỗi:\n{msg}")
            
    def isComplete(self):
        return self.is_done

class FinishedPage(QWizardPage):
    """Trang 5: Hoàn tất cài đặt."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTitle("Cài Đặt Hoàn Tất Thành Công!")
        self.setSubTitle("PTA FlowRegime Studio đã được cài đặt thành công trên máy tính của bạn.")
        
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        
        msg = QLabel(
            "<b>Cảm ơn bạn đã cài đặt PTA FlowRegime Studio!</b><br><br>"
            "Ứng dụng đã sẵn sàng nhận diện chế độ dòng chảy và hỗ trợ phân tích thử vỉa giếng khoan.<br>"
            "Biểu tượng lối tắt đã được tạo trên màn hình Desktop Windows."
        )
        msg.setStyleSheet("line-height: 1.6;")
        layout.addWidget(msg)
        
        self.chk_launch = QCheckBox("Khởi chạy PTA FlowRegime Studio ngay bây giờ")
        self.chk_launch.setChecked(True)
        layout.addWidget(self.chk_launch)
        layout.addStretch()

class PTASetupWizard(QWizard):
    """Trình Thuật Sĩ Cài Đặt Ngoại Tuyến Hoàn Chỉnh."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Bộ Cài Đặt PTA FlowRegime Studio (Offline Setup Wizard)")
        self.resize(650, 480)
        
        icon_path = find_resource_path(os.path.join("src", "ui", "assets", "icon.png"))
        if icon_path and os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))
            
        self.addPage(WelcomePage(self))
        self.addPage(DestinationPage(self))
        self.addPage(ComponentsPage(self))
        self.addPage(InstallingPage(self))
        self.finished_page = FinishedPage(self)
        self.addPage(self.finished_page)
        
        self.setWizardStyle(QWizard.WizardStyle.ModernStyle)
        
    def accept(self):
        # Nếu người dùng chọn khởi chạy ngay: làm sạch biến môi trường _MEI trước khi gọi tiến trình con
        if self.finished_page.chk_launch.isChecked():
            dest = self.field("dest_dir")
            clean_env = os.environ.copy()
            for k in ['QT_PLUGIN_PATH', 'QML2_IMPORT_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH', '_MEIPASS2', 'PYTHONPATH', 'PYTHONHOME']:
                clean_env.pop(k, None)
            if 'PATH' in clean_env:
                clean_env['PATH'] = os.pathsep.join([p for p in clean_env['PATH'].split(os.pathsep) if '_MEI' not in p])
                
            app_exe = os.path.join(dest, "PTA_FlowRegime_Studio.exe")
            bat = os.path.join(dest, "run_app.bat")
            try:
                if os.path.exists(app_exe):
                    subprocess.Popen([app_exe], cwd=dest, env=clean_env)
                elif os.path.exists(bat):
                    create_new_console = 0x00000010 if sys.platform == 'win32' else 0
                    subprocess.Popen(["cmd.exe", "/c", bat], cwd=dest, env=clean_env, creationflags=create_new_console)
            except Exception:
                pass
        super().accept()

def main():
    app = QApplication(sys.argv)
    apply_theme(app, "dark")
    wizard = PTASetupWizard()
    wizard.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
