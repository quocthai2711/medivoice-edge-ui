@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "SCRIPT=%~dp0scripts\field_testing\receive_translation_network.py"
if exist "%~dp0receive_translation_network.py" set "SCRIPT=%~dp0receive_translation_network.py"
set "OPEN="
if "%~1"=="" set "OPEN=--open --choose-layout"
set "PY="
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not defined PY if exist "%~dp0runtime\python\python.exe" set "PY=%~dp0runtime\python\python.exe"
if not defined PY if exist "D:\QBao projects\medivoice-edge-submission\runtime\python\python.exe" set "PY=D:\QBao projects\medivoice-edge-submission\runtime\python\python.exe"
if defined PY (
    "%PY%" "%SCRIPT%" %OPEN% %*
) else (
    py -3 "%SCRIPT%" %OPEN% %*
)
set "RC=%ERRORLEVEL%"
if defined OPEN if not defined MEDIVOICE_NO_PAUSE pause
exit /b %RC%
