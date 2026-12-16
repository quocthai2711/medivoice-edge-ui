@echo off
setlocal
rem Thu am giong nguoi dung theo kich ban noi tru 150 cau moi (data/user_recordings/script_inpatient_150.tsv)
rem Du lieu cu (U001..U090) duoc giu nguyen, file moi luu S001..S150 trong data/user_recordings/bao/
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
title MediVoice - Thu am kich ban noi tru moi (Fine-tune & Demo)

if not "%~1"=="" (
    ".venv\Scripts\python.exe" -u scripts\record_dataset.py --speaker bao %*
    echo.
    pause
    exit /b %ERRORLEVEL%
)

echo ========================================================================
echo   MEDIVOICE EDGE - THU AM KICH BAN NOI TRU MOI (KHONG TEN RIENG)
echo ========================================================================
echo   270 file thu am hom qua (U001..U090) van duoc giu nguyen de gop chung!
echo.
echo   Chon che do thu am:
echo     [1] Thu 89 cau TIENG VIET (1 lan/cau, ~10 phut) - Nhanh nhat de fine-tune ASR Viet
echo     [2] Thu tron bo 150 cau VIET + ANH (1 lan/cau, ~18 phut) - Vua fine-tune vua test ca 2 chieu
echo     [3] Thu ky 89 cau TIENG VIET x 2 lan/cau (~20 phut) - Tang gap doi du lieu fine-tune
echo.
set "CHOICE="
set /p "CHOICE=Nhap lua chon [1/2/3, mac dinh Enter = 2]: "
if "%CHOICE%"=="" set "CHOICE=2"

if "%CHOICE%"=="1" (
    ".venv\Scripts\python.exe" -u scripts\record_dataset.py --speaker bao --lang vi --takes 1
) else if "%CHOICE%"=="3" (
    ".venv\Scripts\python.exe" -u scripts\record_dataset.py --speaker bao --lang vi --takes 2
) else (
    ".venv\Scripts\python.exe" -u scripts\record_dataset.py --speaker bao --lang all --takes 1
)

echo.
pause
