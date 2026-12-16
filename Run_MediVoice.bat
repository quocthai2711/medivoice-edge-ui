@echo off
chcp 65001 >nul
rem MediVoice Edge - start the offline app (local web UI in a Microsoft Edge app window).
rem Everything runs on this machine: the server listens on 127.0.0.1 only and nothing is
rem downloaded. The console window shows per-stage timings; per-turn evidence is written to
rem logs\benchmark\turns_YYYYMMDD.jsonl. Set MEDIVOICE_LOG_TEXT=0 to omit clinical text.
rem Options: set MEDIVOICE_WEB_PORT=8765 (default), or run with --fake for the UI demo without models.
cd /d "%~dp0"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
if "%MEDIVOICE_LOG_TEXT%"=="" set "MEDIVOICE_LOG_TEXT=1"

if not exist ".venv\Scripts\python.exe" (
  echo [CHUA CAI DAT] Chua tim thay moi truong Python ^(.venv^).
  echo Hay bam dup CAI_DAT.bat ^(chay 1 lan duy nhat^) truoc khi mo ung dung.
  if "%MEDIVOICE_NO_PAUSE%"=="" pause
  exit /b 1
)
if not exist "web\dist\index.html" (
  echo [THIEU GIAO DIEN] Khong tim thay web\dist\index.html.
  echo Hay giai nen day du goi MediVoiceEdge_win64_offline.zip.
  if "%MEDIVOICE_NO_PAUSE%"=="" pause
  exit /b 1
)

rem Keep bundled Python/MSVC runtime DLLs ahead of any host PATH entries, and repair
rem pyvenv.cfg automatically if the extracted folder was moved/renamed after CAI_DAT.bat.
if exist "runtime\python\python.exe" (
  "runtime\python\python.exe" -c "import pathlib; r=pathlib.Path('.').resolve(); h=f'home = {r / \"runtime\" / \"python\"}'; [p.write_text('\n'.join(h if l.startswith('home =') else l for l in p.read_text('utf-8').splitlines())+'\n','utf-8') for p in (r/'.venv'/'pyvenv.cfg', r/'.venv-tts'/'pyvenv.cfg') if p.is_file()]" 2>nul
  set "PATH=%~dp0.venv\Scripts;%~dp0runtime\python;%PATH%"
) else (
  set "PATH=%~dp0.venv\Scripts;%PATH%"
)

title MediVoice Edge (dong cua so nay de tat app)
".venv\Scripts\python.exe" -m src.web --open %*
set "ERR=%ERRORLEVEL%"
if not "%ERR%"=="0" (
  echo.
  echo [LOI] Ung dung dung voi ma loi %ERR%. Xem chi tiet trong HUONG_DAN_CAI_DAT_VA_SU_DUNG.md.
  if "%MEDIVOICE_NO_PAUSE%"=="" pause
)
exit /b %ERR%
