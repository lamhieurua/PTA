"""
Centralized Path Resolution Engine for PTA FlowRegime Studio.
Tự động xác định chính xác và linh hoạt mọi đường dẫn tệp tài nguyên, mô hình AI,
dữ liệu kiểm nghiệm và báo cáo dù ứng dụng được chạy từ mã nguồn, chế độ Portable,
hay thư mục cài đặt bất kỳ trên mọi máy tính Windows (C:, D:, USB...).
"""

import os
import sys
from pathlib import Path

def get_project_root() -> str:
    """
    Trả về đường dẫn tuyệt đối đến thư mục gốc của ứng dụng.
    Hỗ trợ cả môi trường đã đóng gói (frozen .exe) và môi trường Python thuần.
    """
    if getattr(sys, 'frozen', False):
        # Chạy trong môi trường PyInstaller frozen executable
        if hasattr(sys, '_MEIPASS'):
            # Thư mục tạm nếu có tài nguyên nội tại, nhưng ưu tiên thư mục chứa tệp exe
            exe_dir = os.path.dirname(os.path.abspath(sys.executable))
            if os.path.exists(os.path.join(exe_dir, "data")):
                root = exe_dir
            else:
                root = sys._MEIPASS
        else:
            root = os.path.dirname(os.path.abspath(sys.executable))
    else:
        # Chạy từ mã nguồn Python: file này tại src/utils/paths.py
        current_file = os.path.abspath(__file__)
        utils_dir = os.path.dirname(current_file)
        src_dir = os.path.dirname(utils_dir)
        root = os.path.abspath(os.path.dirname(src_dir))

    # Tự động đăng ký thư mục gói thuần Python dự phòng (vendor_pkgs: openpyxl, et_xmlfile) ở cuối sys.path
    pkg_dir = os.path.join(root, "vendor_pkgs")
    if os.path.isdir(pkg_dir) and pkg_dir not in sys.path:
        sys.path.append(pkg_dir)

    return root


def ensure_local_packages_in_path() -> str:
    """Đảm bảo các gói phụ trợ đóng gói kèm theo dự án luôn nằm trong sys.path."""
    return get_project_root()


def get_assets_path(asset_filename: str = "icon.png") -> str:
    """Trả về đường dẫn tuyệt đối tới tệp tài nguyên giao diện (icon.png, icon.ico...)."""
    candidates = [
        os.path.join(get_project_root(), "src", "ui", "assets", asset_filename),
    ]
    if hasattr(sys, '_MEIPASS'):
        candidates.insert(0, os.path.join(sys._MEIPASS, "src", "ui", "assets", asset_filename))
    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[-1]

def get_data_dir() -> str:
    """Trả về đường dẫn đến thư mục chứa dữ liệu và trọng số mô hình."""
    d = os.path.join(get_project_root(), "data")
    os.makedirs(d, exist_ok=True)
    return d

def get_reports_dir() -> str:
    """Trả về đường dẫn thư mục xuất báo cáo kiểm nghiệm."""
    r = os.path.join(get_project_root(), "reports")
    os.makedirs(r, exist_ok=True)
    return r

def get_benchmarks_dir() -> str:
    """
    Trả về đường dẫn thư mục dữ liệu thử vỉa mẫu (Benchmarks: SPE, Volve, Bạch Hổ...).
    Tự động tìm kiếm vị trí tối ưu nếu cấu trúc thư mục được tùy biến.
    """
    candidates = [
        os.path.join(get_data_dir(), "raw", "benchmarks"),
        os.path.join(get_data_dir(), "raw"),
        get_data_dir(),
        get_project_root()
    ]
    for c in candidates:
        if os.path.exists(c) and os.path.isdir(c):
            return c
    return os.path.join(get_data_dir(), "raw")

def get_weights_path(filename: str = "best_resnet1d.pth") -> str:
    """Trả về đường dẫn tuyệt đối tới tệp trọng số mô hình đã huấn luyện."""
    return os.path.join(get_data_dir(), filename)

def get_feedback_path() -> str:
    """Trả về đường dẫn tệp nhật ký ghi đè nhãn học chủ động (Active Learning)."""
    return os.path.join(get_data_dir(), "active_learning_feedback.json")

def get_doc_path(doc_filename: str) -> str:
    """Trả về đường dẫn tới tệp tài liệu học thuật (PDF/MD/TXT)."""
    return os.path.join(get_project_root(), doc_filename)


def get_llm_engine_dir() -> Path:
    """
    Trả về đường dẫn tới thư mục sidecar `llm_engine/` chứa llama-server và các tệp .gguf.
    Khi chạy ở chế độ đóng gói (.exe), luôn trỏ tới thư mục `llm_engine/` nằm ngang hàng
    với sys.executable (tuyệt đối không nhúng file ~15GB vào sys._MEIPASS).
    """
    if getattr(sys, 'frozen', False):
        return Path(sys.executable).resolve().parent / "llm_engine"
    return Path(get_project_root()).resolve() / "llm_engine"
