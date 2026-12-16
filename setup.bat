@echo off
rem MediVoice Edge v2.0.0 - one-time offline setup for the eval CLI package.
rem Same installer as CAI_DAT.bat, without pauses: builds .venv and .venv-tts from
rem wheelhouse\ (pip --no-index), verifies model SHA-256 values. No network, no admin rights.
setlocal
cd /d "%~dp0"
set "MEDIVOICE_NO_PAUSE=1"
call "%~dp0CAI_DAT.bat" %*
exit /b %ERRORLEVEL%
