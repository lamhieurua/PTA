"""
Desktop Application Entry Point: PTA FlowRegime Studio (PyQt6).
Khởi chạy ứng dụng máy tính native với High-DPI scaling, bẫy lỗi toàn diện và icon chuyên dụng trên Taskbar.
"""

import os
import sys
import ctypes
import traceback

# Thiết lập đường dẫn dự án và thư mục làm việc chuẩn
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
_vendor_path = os.path.join(PROJECT_ROOT, "vendor_pkgs")
if os.path.isdir(_vendor_path) and _vendor_path not in sys.path:
    sys.path.append(_vendor_path)
try:
    os.chdir(PROJECT_ROOT)
except Exception:
    pass

# Khử xung đột biến môi trường Qt/PyInstaller (_MEI) khi khởi chạy từ Setup.exe hoặc Launcher.exe
for _env_key in ['QT_PLUGIN_PATH', 'QML2_IMPORT_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH', '_MEIPASS2', 'PYTHONPATH', 'PYTHONHOME']:
    _val = os.environ.get(_env_key, '')
    if '_MEI' in _val or (_val and _env_key.startswith('QT_') and not os.path.exists(_val)):
        os.environ.pop(_env_key, None)

if not getattr(sys, 'frozen', False) and 'PATH' in os.environ:
    _clean_paths = [p for p in os.environ['PATH'].split(os.pathsep) if '_MEI' not in p]
    os.environ['PATH'] = os.pathsep.join(_clean_paths)

def global_exception_handler(exc_type, exc_value, exc_traceback):
    """Bẫy lỗi toàn cục: ghi log chi tiết và hiển thị hộp thoại thông báo lỗi cho người dùng."""
    err_str = "".join(traceback.format_exception(exc_type, exc_value, exc_traceback))
    print("\n" + "="*70)
    print(" [LỖI NGOẠI LỆ HỆ THỐNG - PTA FLOWREGIME STUDIO]")
    print("="*70)
    print(err_str)
    print("="*70 + "\n")
    
    # Ghi log ra tệp startup_error.log
    try:
        log_path = os.path.join(PROJECT_ROOT, "startup_error.log")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n--- [LỖI NGOẠI LỆ] ---\n{err_str}\n")
    except Exception:
        pass

    # Hiển thị GUI MessageBox nếu có thể
    try:
        from PyQt6.QtWidgets import QApplication, QMessageBox
        app = QApplication.instance() or QApplication(sys.argv)
        msg_box = QMessageBox()
        msg_box.setIcon(QMessageBox.Icon.Critical)
        msg_box.setWindowTitle("Lỗi Hệ Thống - PTA FlowRegime Studio")
        msg_box.setText("Đã xảy ra lỗi trong quá trình thực thi ứng dụng:")
        msg_box.setInformativeText(str(exc_value))
        msg_box.setDetailedText(err_str)
        msg_box.exec()
    except Exception:
        pass

sys.excepthook = global_exception_handler

def main():
    # 1. Thiết lập Windows AppUserModelID để hiển thị đúng Icon trên Taskbar
    if sys.platform == 'win32':
        try:
            myappid = "BabyLeeSiniuchi.ptastudio.flowregime.4.2"
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(myappid)
        except Exception:
            pass

    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtGui import QIcon
    from PyQt6.QtCore import Qt

    # Bật High-DPI Scaling cho màn hình 2K/4K
    if hasattr(Qt.ApplicationAttribute, 'AA_EnableHighDpiScaling'):
        try:
            QApplication.setAttribute(Qt.ApplicationAttribute.AA_EnableHighDpiScaling, True)
        except Exception:
            pass
    if hasattr(Qt.ApplicationAttribute, 'AA_UseHighDpiPixmaps'):
        try:
            QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseHighDpiPixmaps, True)
        except Exception:
            pass

    # 2. Khởi tạo ứng dụng Qt
    app = QApplication(sys.argv)
    app.setApplicationName("PTA FlowRegime Studio")
    app.setOrganizationName("BabyLeeSiniuchi")

    # Thiết lập Icon ứng dụng
    icon_path = os.path.join(PROJECT_ROOT, "src", "ui", "assets", "icon.png")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))

    # 3. Áp dụng giao diện Dark Petroleum Slate cao cấp
    from src.ui.theme import apply_theme
    apply_theme(app, "dark")

    # 4. Hiển thị cửa sổ chính
    from src.ui.desktop_app import PTAFlowRegimeStudio
    window = PTAFlowRegimeStudio()
    window.show()

    return app.exec()

if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except Exception as e:
        global_exception_handler(type(e), e, e.__traceback__)
        if sys.stdin and sys.stdin.isatty():
            input("\nNhấn phím Enter để đóng cửa sổ...")
        sys.exit(1)
