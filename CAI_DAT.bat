@echo off
chcp 65001 >nul
cd /d "%~dp0"
title MediVoice Edge - Cai dat Offline (chay 1 lan)

echo ======================================================================
echo   MEDIVOICE EDGE - CAI DAT OFFLINE CHO WINDOWS 10/11 (KHONG CAN MANG)
echo ======================================================================
echo Thu muc hien tai: "%CD%"
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_windows.ps1" -Offline %*
set "ERR=%ERRORLEVEL%"

echo.
if not "%ERR%"=="0" (
    echo [LOI] Cai dat chua thanh cong ^(ma loi %ERR%^).
    echo Hay xem thong bao phia tren hoac doc file HUONG_DAN_CAI_DAT_VA_SU_DUNG.md.
    if "%MEDIVOICE_NO_PAUSE%"=="" pause
    exit /b %ERR%
)

echo ======================================================================
echo   CAI DAT HOAN TAT!
echo   Tu bay gio, chi can bam dup Run_MediVoice.bat de mo ung dung.
echo ======================================================================
if "%MEDIVOICE_NO_PAUSE%"=="" pause
exit /b 0
