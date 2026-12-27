@echo off
title Cai Dat Thu Vien Cho PTA FlowRegime Studio
cd /d "%~dp0"
echo ===============================================================================
echo   HUONG DAN VA CAI DAT THU VIEN BO TRO CHO PTA FLOWREGIME STUDIO
echo ===============================================================================
echo.

set "PY_CMD="
python -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY_CMD=python"
if defined PY_CMD goto :FOUND_PY

py -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY_CMD=py"
if defined PY_CMD goto :FOUND_PY

python3 -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY_CMD=python3"
if defined PY_CMD goto :FOUND_PY

if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if defined PY_CMD goto :FOUND_PY

if exist "%LOCALAPPDATA%\Programs\Python\Python310\python.exe" set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
if defined PY_CMD goto :FOUND_PY

echo [LOI] May tinh chua cai dat Python hoac chua them vao bien moi truong PATH!
echo Vui long truy cap https://www.python.org/downloads/ va cai dat Python 3.10 hoac 3.11
echo LUU Y QUAN TRONG: Khi cai dat Python, hay tich chon [x] Add python.exe to PATH
echo ===============================================================================
pause
exit /b 1

:FOUND_PY
echo Da tim thay Python: %PY_CMD%
"%PY_CMD%" --version
echo.
echo Dang cap nhat cong cu pip va cai dat cac thu vien tu requirements.txt...
"%PY_CMD%" -m pip install --upgrade pip
"%PY_CMD%" -m pip install -r requirements.txt

echo.
echo ===============================================================================
echo [HOAN TAT] Da cai dat xong cac thu vien can thiet!
echo Bay gio ban co the khoi chay phan mem bang PTA_FlowRegime_Studio.exe hoac Run_Portable.bat.
echo ===============================================================================
pause
exit /b 0
