@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Hay chay setup.bat truoc khi mo cong cu audio.
  pause
  exit /b 2
)
set "PATH=%CD%\.venv\Scripts;%CD%\runtime\python;%PATH%"
set "PYTHONUTF8=1"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
".venv\Scripts\python.exe" -m src.eval.export_audio --menu
set "ERR=%ERRORLEVEL%"
if not defined MEDIVOICE_NO_PAUSE pause
exit /b %ERR%
