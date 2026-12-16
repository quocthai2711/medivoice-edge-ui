@echo off
rem MediVoice Edge v2.0.0 - OneVoice Phase 3 eval mode (CLI package, Windows x64).
rem   run_eval.bat "<input dir>" "<output dir>"
rem   run_eval.bat --mic "<log folder>" [vi2en or en2vi]
rem   run_eval.bat --export "<completed session>" ["output.zip"]
rem input  = folder with manifest.csv (id,audio,direction) and audio\*.wav
rem output = folder that receives STARTED, result.csv, log.txt, audio\<id>.wav, DONE
rem Runs fully offline with the same models and pipeline as the app (Run_MediVoice.bat).
rem Exit code 0 = manifest finished; non-zero = the manifest could not be run.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
if /i not "%~1"=="--mic" set "MEDIVOICE_MUTE_AUDIO=1"
if "%MEDIVOICE_LOG_TEXT%"=="" set "MEDIVOICE_LOG_TEXT=1"

if "%~1"=="" goto usage
if "%~2"=="" goto usage
if /i "%~1"=="--export" goto exportaudio

if not exist ".venv\Scripts\python.exe" (
  echo [CHUA CAI DAT] Chay setup.bat ^(hoac CAI_DAT.bat^) mot lan truoc.
  exit /b 4
)
if exist "runtime\python\python.exe" (
  "runtime\python\python.exe" -c "import pathlib; r=pathlib.Path('.').resolve(); h=f'home = {r / \"runtime\" / \"python\"}'; [p.write_text('\n'.join(h if l.startswith('home =') else l for l in p.read_text('utf-8').splitlines())+'\n','utf-8') for p in (r/'.venv'/'pyvenv.cfg', r/'.venv-tts'/'pyvenv.cfg') if p.is_file()]" 2>nul
  set "PATH=%~dp0.venv\Scripts;%~dp0runtime\python;%PATH%"
) else (
  set "PATH=%~dp0.venv\Scripts;%PATH%"
)
if /i "%~1"=="--mic" goto microphone
".venv\Scripts\python.exe" -u -m src.eval.ovac_eval "%~1" "%~2"
exit /b %ERRORLEVEL%

:microphone
".venv\Scripts\python.exe" -u -m src.eval.ovac_eval --mic "%~2" "%~3"
exit /b %ERRORLEVEL%

:exportaudio
set "EXPORT_PY=%~dp0runtime\python\python.exe"
if not exist "%EXPORT_PY%" set "EXPORT_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%EXPORT_PY%" (
  echo [LOI] Khong tim thay Python cua goi.
  exit /b 4
)
if "%~3"=="" goto exportdefault
"%EXPORT_PY%" -m src.eval.export_audio "%~2" "%~3"
exit /b %ERRORLEVEL%
:exportdefault
"%EXPORT_PY%" -m src.eval.export_audio "%~2"
exit /b %ERRORLEVEL%

:usage
echo Cach dung: run_eval.bat "duong_dan\input" "duong_dan\output"
echo Thu micro: run_eval.bat --mic "duong_dan\FieldLogs" [vi2en hoac en2vi]
echo Xuat log: run_eval.bat --export "thu_muc_phien" ["output.zip"]
exit /b 2
