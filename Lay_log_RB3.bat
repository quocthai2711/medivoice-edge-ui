@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "TOOL=%~dp0receive_translation_logs.py"
if not exist "%TOOL%" set "TOOL=%~dp0scripts\field_testing\receive_translation_logs.py"
set "PYTHON_EXE="
set "PYTHON_ARG="
for %%P in ("%~dp0.venv\Scripts\python.exe" "%~dp0runtime\python\python.exe" "%~dp0..\..\..\.venv\Scripts\python.exe" "%~dp0..\..\.venv\Scripts\python.exe" "D:\QBao projects\Onevoice\.venv\Scripts\python.exe") do if not defined PYTHON_EXE if exist "%%~fP" set "PYTHON_EXE=%%~fP"
if not defined PYTHON_EXE (
    set "PYTHON_EXE=py.exe"
    set "PYTHON_ARG=-3.12"
)
if "%~1"=="" (
    "%PYTHON_EXE%" %PYTHON_ARG% "%TOOL%" --all --open --choose-layout
) else (
    "%PYTHON_EXE%" %PYTHON_ARG% "%TOOL%" %*
)
set "RC=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %RC%
