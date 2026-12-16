@echo off
rem MediVoice Edge tren bo RB3 Gen 2: app web, mo hinh, mic va loa chay tren bo;
rem laptop chi mo giao dien qua duong ham SSH (cap USB-C, khong ra Internet).
rem
rem Can: "ssh rb3" vao duoc bo khong hoi mat khau (Host rb3 trong %%USERPROFILE%%\.ssh\config),
rem      mang USB-C da bat tren bo (sudo bash ~/usb_net.sh), goi da cai o ~/medivoice tren bo.
rem Tuy chon (dat truoc khi chay):
rem   set MEDIVOICE_MIC=<so node PipeWire hoac plughw:1,0>    mic khac mac dinh
rem   set MEDIVOICE_SPEAKER=<so node>                          loa khac mac dinh
rem   set MEDIVOICE_BOARD=<ten ssh khac>                       bo khac
rem   Run_MediVoice_Board.bat --fake                           chi giao dien, khong nap mo hinh
cd /d "%~dp0"
if "%MEDIVOICE_BOARD%"=="" set MEDIVOICE_BOARD=rb3
if "%MEDIVOICE_BOARD_DIR%"=="" set MEDIVOICE_BOARD_DIR=~/medivoice
rem Cong tren laptop khac 8765 de khong dung voi app MediVoice chay tren laptop.
if "%MEDIVOICE_LOCAL_PORT%"=="" set MEDIVOICE_LOCAL_PORT=8770

ssh -o BatchMode=yes -o ConnectTimeout=6 %MEDIVOICE_BOARD% true
if errorlevel 1 (
  echo.
  echo Khong SSH duoc toi bo "%MEDIVOICE_BOARD%".
  echo  - Cap USB-C da cam chua? Bo vua khoi dong lai thi vao bo qua cong micro-USB ^(UART^) va chay:
  echo      sudo bash ~/usb_net.sh
  echo  - "ssh rb3" hoi mat khau: chep lai khoa, xem muc 7 so tay.
  pause
  exit /b 1
)

echo Dang khoi dong app tren bo. Giao dien se tu mo trong Edge; lan dau bo nap mo hinh mat 1-3 phut.
echo Dong cua so nay = tat app tren bo.
start "" /min powershell -NoProfile -WindowStyle Hidden -Command ^
  "for ($i = 0; $i -lt 90; $i++) { try { $c = New-Object Net.Sockets.TcpClient('127.0.0.1', %MEDIVOICE_LOCAL_PORT%); $c.Close(); break } catch { Start-Sleep -Seconds 1 } }; Start-Sleep -Seconds 3; Start-Process msedge -ArgumentList '--app=http://127.0.0.1:%MEDIVOICE_LOCAL_PORT%'"

ssh -t -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L %MEDIVOICE_LOCAL_PORT%:127.0.0.1:8765 %MEDIVOICE_BOARD% "cd %MEDIVOICE_BOARD_DIR% && MEDIVOICE_MIC='%MEDIVOICE_MIC%' MEDIVOICE_SPEAKER='%MEDIVOICE_SPEAKER%' bash board/run_web.sh %*"
echo.
echo App tren bo da dung.
pause
