"""
Windows Desktop Shortcut & Start Menu Creator.
Tự động tạo lối tắt (.lnk) trên màn hình Desktop và Start Menu với Icon chuyên biệt (.ico).
"""

import os
import sys
import subprocess

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
if hasattr(sys.stderr, 'reconfigure'):
    try:
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

def create_desktop_shortcut(target_path, icon_ico_path=None, shortcut_name="PTA FlowRegime Studio"):
    """
    Tạo Shortcut trên Desktop của người dùng với icon riêng biệt.
    
    Args:
        target_path (str): Đường dẫn đến tệp thực thi (.exe hoặc .bat).
        icon_ico_path (str): Đường dẫn đến tệp icon (.ico).
        shortcut_name (str): Tên hiển thị của lối tắt.
        
    Returns:
        tuple[bool, str]: (Thành công hay không, Đường dẫn shortcut hoặc thông báo lỗi).
    """
    try:
        desktop_dir = os.path.join(os.environ.get('USERPROFILE', os.path.expanduser('~')), 'Desktop')
        if not os.path.exists(desktop_dir):
            os.makedirs(desktop_dir, exist_ok=True)
            
        shortcut_file = os.path.join(desktop_dir, f"{shortcut_name}.lnk")
        target_abs = os.path.abspath(target_path)
        working_dir = os.path.dirname(target_abs)
        
        icon_abs = os.path.abspath(icon_ico_path) if (icon_ico_path and os.path.exists(icon_ico_path)) else target_abs
        
        # Tạo bằng PowerShell WScript.Shell tích hợp sẵn trên 100% máy Windows
        ps_script = f"""
$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut('{shortcut_file}')
$Shortcut.TargetPath = '{target_abs}'
$Shortcut.WorkingDirectory = '{working_dir}'
$Shortcut.IconLocation = '{icon_abs},0'
$Shortcut.Description = 'PTA FlowRegime Studio - AI Reservoir Diagnostic Suite'
$Shortcut.Save()
"""
        res = subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], capture_output=True, text=True)
        if os.path.exists(shortcut_file):
            return True, shortcut_file
        else:
            return False, res.stderr
    except Exception as e:
        return False, str(e)

def create_start_menu_shortcut(target_path, icon_ico_path=None, shortcut_name="PTA FlowRegime Studio"):
    """
    Tạo Shortcut trong Start Menu của Windows.
    """
    try:
        appdata = os.environ.get('APPDATA', '')
        start_menu_dir = os.path.join(appdata, r"Microsoft\Windows\Start Menu\Programs\PTA FlowRegime Studio")
        os.makedirs(start_menu_dir, exist_ok=True)
        
        shortcut_file = os.path.join(start_menu_dir, f"{shortcut_name}.lnk")
        target_abs = os.path.abspath(target_path)
        working_dir = os.path.dirname(target_abs)
        icon_abs = os.path.abspath(icon_ico_path) if (icon_ico_path and os.path.exists(icon_ico_path)) else target_abs
        
        ps_script = f"""
$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut('{shortcut_file}')
$Shortcut.TargetPath = '{target_abs}'
$Shortcut.WorkingDirectory = '{working_dir}'
$Shortcut.IconLocation = '{icon_abs},0'
$Shortcut.Description = 'PTA FlowRegime Studio'
$Shortcut.Save()
"""
        subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], capture_output=True, text=True)
        return os.path.exists(shortcut_file), shortcut_file
    except Exception as e:
        return False, str(e)

if __name__ == "__main__":
    if os.path.exists("PTA_FlowRegime_Studio.exe"):
        target = os.path.abspath("PTA_FlowRegime_Studio.exe")
    else:
        target = os.path.abspath("Run_Portable.bat")
    icon = os.path.abspath("src/ui/assets/icon.ico")
    ok, path = create_desktop_shortcut(target, icon)
    if ok:
        print(f"Đã tạo Desktop Shortcut thành công tại: {path} -> {target}")
    else:
        print(f"Lỗi: {path}")
