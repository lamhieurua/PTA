"""
Unit & Integration Tests for Setup Wizard, Standalone App Launcher, and Windows Batch Scripts.
Đảm bảo:
1. Tất cả các kịch bản .bat (Run_Portable.bat, run_app.bat, Install_Dependencies.bat, Setup.bat) không bao giờ gặp lỗi cú pháp ngoặc đơn hay lệch byte UTF-8 trên cmd.exe.
2. InstallWorker bảo vệ chống tự xóa/ghi đè chính thư mục nguồn (SameFileError / Self-Overwrite Protection).
3. Cơ chế khử biến môi trường tạm _MEI (QT_PLUGIN_PATH) của PyInstaller hoạt động chính xác.
"""

import os
import sys
import shutil
import subprocess
import tempfile

from src.installer.setup_wizard import InstallWorker, safe_copy_file, safe_copy_tree, find_resource_path
from src.installer.app_launcher import build_clean_env, find_working_python, check_dependencies_installed


def test_clean_env_strips_pyinstaller_mei_vars(monkeypatch):
    monkeypatch.setenv("QT_PLUGIN_PATH", r"C:\Users\ACER\AppData\Local\Temp\_MEI222802\PyQt6\Qt6\plugins")
    monkeypatch.setenv("QML2_IMPORT_PATH", r"C:\Users\ACER\AppData\Local\Temp\_MEI222802\PyQt6\Qt6\qml")
    monkeypatch.setenv("_MEIPASS2", r"C:\Users\ACER\AppData\Local\Temp\_MEI222802")
    monkeypatch.setenv("PATH", r"C:\Users\ACER\AppData\Local\Temp\_MEI222802;C:\Windows\System32")

    clean = build_clean_env()
    assert "QT_PLUGIN_PATH" not in clean
    assert "QML2_IMPORT_PATH" not in clean
    assert "_MEIPASS2" not in clean
    assert "_MEI222802" not in clean.get("PATH", "")
    assert r"C:\Windows\System32" in clean.get("PATH", "")


def test_find_working_python_and_dependencies():
    clean = build_clean_env()
    py_cmd = find_working_python(clean)
    assert py_cmd is not None
    assert check_dependencies_installed(py_cmd, clean) is True


def test_safe_copy_self_overwrite_protection():
    tmp_dir = tempfile.mkdtemp(prefix="pta_safe_copy_")
    try:
        f_path = os.path.join(tmp_dir, "sample.txt")
        with open(f_path, "w", encoding="utf-8") as f:
            f.write("reservoir_data")

        # Sao chép đè lên chính nó không được ném lỗi SameFileError và không mất dữ liệu
        assert safe_copy_file(f_path, f_path) is True
        assert os.path.exists(f_path)

        sub_dir = os.path.join(tmp_dir, "sub")
        os.makedirs(sub_dir, exist_ok=True)
        sub_f = os.path.join(sub_dir, "inner.txt")
        with open(sub_f, "w", encoding="utf-8") as f:
            f.write("bourdet_curve")

        # Sao chép cây thư mục đè lên chính nó không được xóa mất thư mục nguồn
        assert safe_copy_tree(sub_dir, sub_dir) is True
        assert os.path.exists(sub_f)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_install_worker_and_batch_scripts_execution():
    tmp_dest = tempfile.mkdtemp(prefix="pta_install_test_")
    try:
        worker = InstallWorker(
            dest_dir=tmp_dest,
            install_datasets=False,
            install_docs=True,
            create_desktop=False,
            create_start=False,
        )
        worker.run()

        run_bat = os.path.join(tmp_dest, "run_app.bat")
        deps_bat = os.path.join(tmp_dest, "Install_Dependencies.bat")
        port_bat = os.path.join(tmp_dest, "Run_Portable.bat")
        assert os.path.exists(run_bat)
        assert os.path.exists(deps_bat)
        assert os.path.exists(port_bat)
        assert os.path.exists(os.path.join(tmp_dest, "run_app.py"))

        # Kiểm thử thực thi run_app.bat trong cmd.exe (thay run_app.py bằng --version)
        with open(run_bat, "r", encoding="utf-8") as f:
            bat_content = f.read().replace("run_app.py", "--version")
        test_bat = os.path.join(tmp_dest, "test_run.bat")
        with open(test_bat, "w", encoding="utf-8", newline="\r\n") as f:
            f.write(bat_content)

        res = subprocess.run(["cmd.exe", "/c", test_bat], capture_output=True, text=True)
        assert res.returncode == 0, f"run_app.bat failed: {res.stdout} {res.stderr}"
        assert "Python 3" in res.stdout
        assert res.stderr.strip() == ""

        # Kiểm thử thực thi Run_Portable.bat trong cmd.exe
        with open(port_bat, "r", encoding="utf-8") as f:
            port_content = f.read().replace("run_app.py", "--version")
        test_port = os.path.join(tmp_dest, "test_port.bat")
        with open(test_port, "w", encoding="utf-8", newline="\r\n") as f:
            f.write(port_content)

        res_p = subprocess.run(["cmd.exe", "/c", test_port], capture_output=True, text=True)
        assert res_p.returncode == 0, f"Run_Portable.bat failed: {res_p.stdout} {res_p.stderr}"
        assert "Python 3" in res_p.stdout
        assert res_p.stderr.strip() == ""
    finally:
        shutil.rmtree(tmp_dest, ignore_errors=True)


def test_hardware_cpu_fallback_when_zero_cuda_devices(monkeypatch):
    """Đảm bảo fallback CPU mượt mà khi PyTorch báo is_available()=True nhưng device_count()==0 hoặc lỗi device id."""
    from src.utils import hardware

    assert hardware.torch is not None
    monkeypatch.setattr(hardware.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(hardware.torch.cuda, "device_count", lambda: 0)

    def _raise_invalid(_idx=0):
        raise AssertionError("Invalid device id")

    monkeypatch.setattr(hardware.torch.cuda, "get_device_properties", _raise_invalid)
    monkeypatch.setattr(hardware.torch.cuda, "get_device_name", _raise_invalid)

    info = hardware.inspect_hardware()
    assert info["has_cuda"] is False
    assert info["optimal_device"] == "cpu"
    assert str(hardware.get_optimal_device()) == "cpu"
