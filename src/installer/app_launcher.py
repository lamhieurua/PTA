"""
Native Standalone Application Launcher for PTA FlowRegime Studio (PyQt6).
Biên dịch thành PTA_FlowRegime_Studio.exe:
1. Tự động làm sạch biến môi trường PyInstaller (_MEI, QT_PLUGIN_PATH) tránh xung đột DLL/Qt6.
2. Tự động dò tìm trình thông dịch Python 3 hợp lệ trên máy đích (bỏ qua Microsoft Store stub rỗng).
3. Tự động kiểm tra và cài đặt thư viện từ requirements.txt với giao diện đồ họa PyQt6 nếu chạy lần đầu trên máy mới.
4. Khởi chạy run_app.py mượt mà không hiện cửa sổ dòng lệnh đen (CREATE_NO_WINDOW) và bẫy lỗi trực quan.
"""

import os
import sys
import glob
import time
import subprocess

from PyQt6.QtWidgets import (
    QApplication, QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QProgressBar, QTextEdit, QPushButton, QMessageBox
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QIcon

CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


def get_app_dir():
    """Xác định thư mục gốc chứa ứng dụng."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


def build_clean_env():
    """Loại bỏ triệt để các biến môi trường tạm _MEI của PyInstaller để tránh xung đột Qt6 plugin."""
    env = os.environ.copy()
    for k in [
        "QT_PLUGIN_PATH",
        "QML2_IMPORT_PATH",
        "QT_QPA_PLATFORM_PLUGIN_PATH",
        "_MEIPASS2",
        "PYTHONPATH",
        "PYTHONHOME",
    ]:
        env.pop(k, None)

    if "PATH" in env:
        clean_paths = [
            p for p in env["PATH"].split(os.pathsep)
            if "_MEI" not in p
        ]
        env["PATH"] = os.pathsep.join(clean_paths)
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def find_working_python(clean_env=None):
    """
    Tìm kiếm trình thông dịch Python 3 thực sự hoạt động trên hệ thống.
    Loại trừ stub Microsoft Store 0-KB (vốn trả về mã lỗi 9009).
    """
    if clean_env is None:
        clean_env = build_clean_env()

    candidates = ["python", "py", "python3"]

    local_app = os.environ.get("LOCALAPPDATA", "")
    user_prof = os.environ.get("USERPROFILE", "")
    prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")

    search_patterns = [
        os.path.join(local_app, "Programs", "Python", "Python3*", "python.exe"),
        os.path.join(prog_files, "Python3*", "python.exe"),
        r"C:\Python3*\python.exe",
        os.path.join(user_prof, "anaconda3", "python.exe"),
        os.path.join(user_prof, "miniconda3", "python.exe"),
        os.path.join(local_app, "Microsoft", "WindowsApps", "python.exe"),
        os.path.join(prog_files, "WindowsApps", "PythonSoftwareFoundation.Python.3*", "python.exe"),
    ]
    for pat in search_patterns:
        for found in sorted(glob.glob(pat), reverse=True):
            if found not in candidates:
                candidates.append(found)

    for cand in candidates:
        try:
            res = subprocess.run(
                [cand, "-c", "import sys; print(sys.version_info.major)"],
                capture_output=True,
                text=True,
                env=clean_env,
                timeout=5,
                creationflags=CREATE_NO_WINDOW,
            )
            if res.returncode == 0 and res.stdout.strip().startswith("3"):
                return cand
        except Exception:
            continue
    return None


def _with_local_pkg_env(clean_env, app_dir=None):
    """Bổ sung đường dẫn gốc và gói thuần Python dự phòng (vendor_pkgs) vào môi trường con."""
    env = dict(clean_env)
    base_dir = app_dir or get_app_dir()
    extra_paths = [base_dir]
    vp = os.path.join(base_dir, "vendor_pkgs")
    if os.path.isdir(vp):
        extra_paths.append(vp)
    env["PYTHONPATH"] = os.pathsep.join(extra_paths)
    return env


def check_dependencies_installed(py_cmd, clean_env, app_dir=None):
    """Kiểm tra nhanh các thư viện cốt lõi đã sẵn sàng trong Python chưa."""
    try:
        run_env = _with_local_pkg_env(clean_env, app_dir=app_dir)
        res = subprocess.run(
            [
                py_cmd,
                "-c",
                "import PyQt6, torch, numpy, scipy, matplotlib, pandas, openpyxl, sklearn; print('OK')",
            ],
            capture_output=True,
            text=True,
            env=run_env,
            timeout=15,
            creationflags=CREATE_NO_WINDOW,
        )
        return res.returncode == 0 and "OK" in res.stdout
    except Exception:
        return False


class PipInstallWorker(QThread):
    log_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(bool, str)

    def __init__(self, py_cmd, req_path, app_dir, clean_env):
        super().__init__()
        self.py_cmd = py_cmd
        self.req_path = req_path
        self.app_dir = app_dir
        self.clean_env = clean_env

    def run(self):
        try:
            self.log_signal.emit(f"Đang sử dụng Python: {self.py_cmd}\n")
            self.log_signal.emit("Đang cài đặt các thư viện từ requirements.txt...\n")
            pip_cmd = [self.py_cmd, "-m", "pip", "install"]
            wheels_dir = os.path.join(self.app_dir, "wheels_cache")
            if os.path.isdir(wheels_dir):
                pip_cmd.extend(["--find-links", wheels_dir])
            pip_cmd.extend(["-r", self.req_path])
            proc = subprocess.Popen(
                pip_cmd,
                cwd=self.app_dir,
                env=self.clean_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=CREATE_NO_WINDOW,
            )
            for line in proc.stdout:
                self.log_signal.emit(line)
            proc.wait()
            if proc.returncode == 0:
                self.finished_signal.emit(True, "Cài đặt hoàn tất!")
            else:
                self.finished_signal.emit(False, f"pip trả về mã lỗi {proc.returncode}")
        except Exception as e:
            self.finished_signal.emit(False, str(e))


class DependencySetupDialog(QDialog):
    """Hộp thoại đồ họa tự động cài đặt thư viện khi chạy lần đầu trên máy mới."""

    def __init__(self, py_cmd, req_path, app_dir, clean_env, parent=None):
        super().__init__(parent)
        self.setWindowTitle("PTA FlowRegime Studio - Thiết Lập Thư Viện Lần Đầu")
        self.resize(620, 380)
        self.setStyleSheet(
            "QDialog { background-color: #0f172a; color: #f1f5f9; }"
            "QLabel { color: #e2e8f0; font-size: 13px; }"
            "QTextEdit { background-color: #1e293b; color: #38bdf8; font-family: Consolas; font-size: 11px; border: 1px solid #334155; }"
            "QProgressBar { border: 1px solid #334155; border-radius: 4px; text-align: center; background: #1e293b; color: white; }"
            "QProgressBar::chunk { background-color: #0284c7; }"
        )

        layout = QVBoxLayout(self)
        lbl = QLabel(
            "<b>Phát hiện máy tính mới chưa cài đặt đủ thư viện AI (PyTorch, PyQt6, SciPy, OpenPyXL...).</b><br>"
            "Hệ thống đang tự động tải và cài đặt các gói phụ thuộc. Thao tác này chỉ diễn ra 1 lần duy nhất:"
        )
        lbl.setWordWrap(True)
        layout.addWidget(lbl)

        self.pbar = QProgressBar(self)
        self.pbar.setRange(0, 0)  # Indeterminate busy indicator
        layout.addWidget(self.pbar)

        self.txt_log = QTextEdit(self)
        self.txt_log.setReadOnly(True)
        layout.addWidget(self.txt_log, stretch=1)

        self.success = False
        self.worker = PipInstallWorker(py_cmd, req_path, app_dir, clean_env)
        self.worker.log_signal.connect(self.append_log)
        self.worker.finished_signal.connect(self.on_finished)
        self.worker.start()

    def append_log(self, text):
        self.txt_log.insertPlainText(text)
        sb = self.txt_log.verticalScrollBar()
        sb.setValue(sb.maximum())

    def on_finished(self, ok, msg):
        self.pbar.setRange(0, 100)
        self.pbar.setValue(100 if ok else 0)
        self.success = ok
        if ok:
            self.accept()
        else:
            QMessageBox.critical(
                self,
                "Lỗi Cài Đặt Thư Viện",
                f"Không thể tự động cài đặt thư viện:\n{msg}\n\nVui lòng kiểm tra kết nối mạng Internet.",
            )
            self.reject()


def launch_application():
    app_dir = get_app_dir()
    clean_env = build_clean_env()
    run_app_py = os.path.join(app_dir, "run_app.py")

    app = QApplication(sys.argv)
    icon_p = os.path.join(app_dir, "src", "ui", "assets", "icon.png")
    if os.path.exists(icon_p):
        app.setWindowIcon(QIcon(icon_p))

    if not os.path.exists(run_app_py):
        QMessageBox.critical(
            None,
            "Lỗi Khởi Chạy - PTA FlowRegime Studio",
            f"Không tìm thấy tệp khởi chạy chính tại:\n{run_app_py}\n\nVui lòng chạy lại Setup.exe để khôi phục tệp.",
        )
        return 1

    py_cmd = find_working_python(clean_env)
    if not py_cmd:
        QMessageBox.critical(
            None,
            "Yêu Cầu Môi Trường Python 3.10+",
            "Máy tính của bạn chưa cài đặt Python 3.10/3.11 hoặc chưa bật tùy chọn PATH.\n\n"
            "Hướng dẫn khắc phục:\n"
            "1. Truy cập https://www.python.org/downloads/ và tải Python 3.11.\n"
            "2. Tích chọn ô [x] 'Add python.exe to PATH' ở màn hình cài đặt đầu tiên.\n"
            "3. Khởi chạy lại PTA FlowRegime Studio.",
        )
        return 1

    if not check_dependencies_installed(py_cmd, clean_env, app_dir=app_dir):
        req_path = os.path.join(app_dir, "requirements.txt")
        dlg = DependencySetupDialog(py_cmd, req_path, app_dir, clean_env)
        if dlg.exec() != QDialog.DialogCode.Accepted or not dlg.success:
            return 1

    try:
        run_env = _with_local_pkg_env(clean_env, app_dir=app_dir)
        proc = subprocess.Popen(
            [py_cmd, run_app_py],
            cwd=app_dir,
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
        )
        # Chờ 2.0 giây để kiểm tra xem ứng dụng có gặp lỗi khởi tạo tức thời không
        time.sleep(2.0)
        if proc.poll() is not None and proc.returncode != 0:
            out, err = proc.communicate(timeout=2)
            err_detail = err or out or "Không rõ nguyên nhân."
            QMessageBox.critical(
                None,
                "Lỗi Khởi Động Ứng Dụng",
                f"Ứng dụng dừng đột ngột khi khởi tạo (Mã lỗi {proc.returncode}):\n\n{err_detail[:1500]}",
            )
            return proc.returncode
        return 0
    except Exception as e:
        QMessageBox.critical(
            None,
            "Lỗi Khởi Động Ứng Dụng",
            f"Không thể khởi chạy PTA FlowRegime Studio:\n{e}",
        )
        return 1


if __name__ == "__main__":
    sys.exit(launch_application())
