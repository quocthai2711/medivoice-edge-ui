# Install MediVoice on the tablet over USB, then copy the models (≈2.4 GB, a few minutes).
#   powershell -ExecutionPolicy Bypass -File android\install_tablet.ps1
# Before: on the tablet, Settings > About tablet > Software information > tap "Build number" 7 times,
# then Developer options > USB debugging ON; plug the USB-C cable and accept "Allow USB debugging".
$ErrorActionPreference = "Stop"
$adb = if ($env:ADB) { $env:ADB } else { "D:\QBao projects\_tools\android\sdk\platform-tools\adb.exe" }
$apk = Join-Path $PSScriptRoot "app\build\outputs\apk\debug\app-debug.apk"

$devices = (& $adb devices) | Select-String "\tdevice$"
if (-not $devices) { throw "Không thấy máy tính bảng. Bật Gỡ lỗi USB, cắm cáp và bấm Cho phép trên màn hình tablet." }

Write-Host "Cài app…"
& $adb install -r $apk
if ($LASTEXITCODE -ne 0) { throw "Cài APK không được." }

Write-Host "Cấp quyền micro và mở app một lần (để tạo thư mục model)…"
& $adb shell pm grant vn.medivoice.edge android.permission.RECORD_AUDIO | Out-Null
& $adb shell pm grant vn.medivoice.edge android.permission.CAMERA | Out-Null
& $adb shell am start -n vn.medivoice.edge/.MainActivity | Out-Null
Start-Sleep -Seconds 3

& (Join-Path $PSScriptRoot "push_models.ps1")

Write-Host "Mở lại app…"
& $adb shell am force-stop vn.medivoice.edge | Out-Null
& $adb shell am start -n vn.medivoice.edge/.MainActivity | Out-Null
Write-Host "Xong."
