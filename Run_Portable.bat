@echo off
title PTA FlowRegime Studio - Portable Edition
cd /d "%~dp0"

echo ===============================================================================
echo   PTA FLOWREGIME STUDIO - PORTABLE EDITION
echo   He Thong Nhan Dien Che Do Dong Chay Thu Via Bang AI Da Tac Tu
echo ===============================================================================
echo.

set "QT_PLUGIN_PATH="
set "QML2_IMPORT_PATH="
set "QT_QPA_PLATFORM_PLUGIN_PATH="
set "_MEIPASS2="
set "PYTHONPATH=%~dp0;%~dp0vendor_pkgs"
set "PYTHONHOME="
set "PY_CMD="

python -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY_CMD=python"
if defined PY_CMD goto :FOUND_PYTHON

py -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY_CMD=py"
if defined PY_CMD goto :FOUND_PYTHON

python3 -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY_CMD=python3"
if defined PY_CMD goto :FOUND_PYTHON

if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if defined PY_CMD goto :FOUND_PYTHON

if exist "%LOCALAPPDATA%\Programs\Python\Python310\python.exe" set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
if defined PY_CMD goto :FOUND_PYTHON

if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if defined PY_CMD goto :FOUND_PYTHON

echo [CANH BAO LOI] May tinh chua cai dat Python 3.10+ hoac chua bat PATH!
echo.
echo Huong dan xu ly:
echo 1. Tai va cai dat Python 3.11 tu: https://www.python.org/downloads/
echo 2. QUAN TRONG: Tich chon o [x] "Add python.exe to PATH" khi cai dat Python.
echo 3. Sau do chay lai file nay hoac file Setup.exe.
echo ===============================================================================
pause
exit /b 1

:FOUND_PYTHON
echo [1/3] Da phat hien Python: %PY_CMD%
"%PY_CMD%" --version
echo.

echo [2/3] Kiem tra cac thu vien bat buoc: PyQt6, PyTorch, NumPy, Matplotlib, OpenPyXL...
"%PY_CMD%" -c "import PyQt6, torch, numpy, pandas, matplotlib, scipy, openpyxl, sklearn" >nul 2>&1
if not errorlevel 1 goto :LIBS_READY

echo.
echo -------------------------------------------------------------------------------
echo [THONG BAO] Phat hien thieu mot so thu vien Python can thiet!
echo Dang tu dong cai dat cac thu vien tu requirements.txt...
echo Thao tac nay chi dien ra 1 lan duy nhat tren may moi. Vui long giu ket noi mang.
echo -------------------------------------------------------------------------------
echo.
"%PY_CMD%" -m pip install -r requirements.txt
if errorlevel 1 goto :PIP_ERROR
echo.
echo [HOAN TAT] Cai dat thu vien thanh cong!
goto :RUN_MAIN

:LIBS_READY
echo [OK] Day du thu vien hop le!

:RUN_MAIN
echo.
echo [3/3] Dang khoi chay PTA FlowRegime Studio...
echo.
"%PY_CMD%" run_app.py
if errorlevel 1 goto :APP_ERROR
exit /b 0

:PIP_ERROR
echo.
echo [LOI] Khong the tu dong cai dat thu vien!
echo Vui long kiem tra ket noi mang Internet hoac chay file Install_Dependencies.bat.
echo ===============================================================================
pause
exit /b 1

:APP_ERROR
echo.
echo ===============================================================================
echo [LOI] Ung dung ket thuc voi ma loi: %errorlevel%
echo Vui long kiem tra thong bao loi o tren hoac tep startup_error.log trong thu muc.
echo ===============================================================================
pause
exit /b %errorlevel%
