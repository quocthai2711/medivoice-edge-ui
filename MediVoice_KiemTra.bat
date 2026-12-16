@echo off
chcp 65001 >nul
rem MediVoice Edge - offline self-check (libraries, models + SHA-256, microphone/speaker,
rem RAM, port, Edge, one VI->EN test translation). Run after CAI_DAT.bat, or whenever the app
rem misbehaves on a new PC. Options: --quick (no SHA-256), --beep (1 s test tone), --no-smoke.
cd /d "%~dp0"
title MediVoice Edge - Tu kiem tra
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
  echo [CHUA CAI DAT] Hay bam dup CAI_DAT.bat truoc.
  if "%MEDIVOICE_NO_PAUSE%"=="" pause
  exit /b 1
)
if exist "runtime\python\python.exe" set "PATH=%~dp0.venv\Scripts;%~dp0runtime\python;%PATH%"
".venv\Scripts\python.exe" -X utf8 scripts\self_check.py --beep %*
set "ERR=%ERRORLEVEL%"
if "%MEDIVOICE_NO_PAUSE%"=="" pause
exit /b %ERR%
