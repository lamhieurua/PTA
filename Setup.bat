@echo off
title Bo Cai Dat PTA FlowRegime Studio
cd /d "%~dp0"

if not exist "Setup.exe" goto :TRY_PYTHON
echo Dang khoi dong Bo Cai Dat Setup.exe...
start "" "Setup.exe"
exit /b 0

:TRY_PYTHON
set "PY_CMD="
python -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY_CMD=python"
if defined PY_CMD goto :RUN_WIZARD

py -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY_CMD=py"
if defined PY_CMD goto :RUN_WIZARD

python3 -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY_CMD=python3"
if defined PY_CMD goto :RUN_WIZARD

echo ===========================================================================
echo  [CANH BAO] May tinh chua cai dat Python hoac chua them vao bien moi truong PATH!
echo  Vui long chay truc tiep file Setup.exe de cai dat khong can Python.
echo ===========================================================================
pause
exit /b 1

:RUN_WIZARD
echo Dang khoi chay Thuat Si Cai Dat PTA FlowRegime Studio qua Python...
"%PY_CMD%" -m src.installer.setup_wizard
if errorlevel 1 goto :WIZ_ERR
exit /b 0

:WIZ_ERR
echo [LOI] Khong the khoi chay Thuat Si Cai Dat! Ma loi: %errorlevel%
pause
exit /b 1
