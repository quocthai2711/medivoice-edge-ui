# Copy the models the tablet app needs (≈2.6 GB) from this repo's models/ folder to the tablet,
# over USB (adb). Run once after installing the APK and opening the app one time.
#   powershell -ExecutionPolicy Bypass -File android\push_models.ps1
# Files already on the tablet with the right size are skipped; a failed transfer is retried
# (large files over USB sometimes stop with "write failed"). Nothing goes online.
$ErrorActionPreference = "Continue"
$repo = Split-Path $PSScriptRoot -Parent
$adb = if ($env:ADB) { $env:ADB } else { "D:\QBao projects\_tools\android\sdk\platform-tools\adb.exe" }
$dl = "D:\QBao projects\_tools\android\models-dl"   # whisper-tiny (language ID), downloaded once
$dest = "/sdcard/Android/data/vn.medivoice.edge/files/models"
$m = Join-Path $repo "models"

function Push-One([string]$src, [string]$rel) {
  $dst = "$dest/$rel"
  $size = (Get-Item $src).Length
  $dir = $dst.Substring(0, $dst.LastIndexOf('/'))
  & $adb shell mkdir -p "$dir" 2>$null | Out-Null
  for ($try = 1; $try -le 4; $try++) {
    $have = (& $adb shell stat -c %s "$dst" 2>$null | Out-String).Trim()
    if ($have -eq "$size") { Write-Host "= $rel"; return }
    Write-Host "→ $rel ($([math]::Round($size / 1MB)) MB, lần $try)"
    & $adb push "$src" "$dst" 2>&1 | Out-Null
    Start-Sleep -Milliseconds 300
  }
  $have = (& $adb shell stat -c %s "$dst" 2>$null | Out-String).Trim()
  if ($have -ne "$size") { throw "Không chép được $rel (USB). Thử cổng USB / cáp khác rồi chạy lại." }
}

& $adb get-state 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Không thấy máy tính bảng qua USB (adb). Bật Gỡ lỗi USB và cắm cáp." }

$files = @(
  @("asr\vad\silero_vad.onnx", "vad/silero_vad.onnx"),
  @("asr\onnx\gipformer-65m-rnnt-int8\encoder.int8.onnx", "asr/gipformer-65m-rnnt-int8/encoder.int8.onnx"),
  @("asr\onnx\gipformer-65m-rnnt-int8\decoder.onnx", "asr/gipformer-65m-rnnt-int8/decoder.onnx"),
  @("asr\onnx\gipformer-65m-rnnt-int8\joiner.int8.onnx", "asr/gipformer-65m-rnnt-int8/joiner.int8.onnx"),
  @("asr\onnx\gipformer-65m-rnnt-int8\tokens.txt", "asr/gipformer-65m-rnnt-int8/tokens.txt"),
  @("asr\onnx\parakeet-tdt-0.6b-v2-int8\encoder.int8.onnx", "asr/parakeet-tdt-0.6b-v2-int8/encoder.int8.onnx"),
  @("asr\onnx\parakeet-tdt-0.6b-v2-int8\decoder.int8.onnx", "asr/parakeet-tdt-0.6b-v2-int8/decoder.int8.onnx"),
  @("asr\onnx\parakeet-tdt-0.6b-v2-int8\joiner.int8.onnx", "asr/parakeet-tdt-0.6b-v2-int8/joiner.int8.onnx"),
  @("asr\onnx\parakeet-tdt-0.6b-v2-int8\tokens.txt", "asr/parakeet-tdt-0.6b-v2-int8/tokens.txt"),
  @("asr\sherpa\sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17\model.int8.onnx", "asr/sense-voice-int8/model.int8.onnx"),
  @("asr\sherpa\sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17\tokens.txt", "asr/sense-voice-int8/tokens.txt"),
  @("mt\gguf\hy-mt1.5-1.8b\HY-MT1.5-1.8B-Q4_K_M.gguf", "mt/HY-MT1.5-1.8B-Q4_K_M.gguf"),
  # Người Điếc (sign language): MediaPipe hand + pose landmarks and ONNX Runtime Web; the trained
  # VSL / ASL recognisers (simple sets only since 16/12/2026) are pushed below.
  @("mediapipe\hand_landmarker.task", "mediapipe/hand_landmarker.task"),
  @("mediapipe\pose_landmarker_lite.task", "mediapipe/pose_landmarker_lite.task"),
  @("mediapipe\wasm\vision_wasm_internal.js", "mediapipe/wasm/vision_wasm_internal.js"),
  @("mediapipe\wasm\vision_wasm_internal.wasm", "mediapipe/wasm/vision_wasm_internal.wasm"),
  @("ort\ort-wasm-simd-threaded.wasm", "ort/ort-wasm-simd-threaded.wasm"),
  @("ort\ort-wasm-simd-threaded.mjs", "ort/ort-wasm-simd-threaded.mjs")
)
foreach ($f in $files) { Push-One (Join-Path $m $f[0]) $f[1] }

# The sign models: the simple sets (Đơn giản), the only ones the app uses since 16/12/2026.
foreach ($p in @("vsl_basic", "asl_basic")) {
  foreach ($ext in @("onnx", "json")) {
    $src = Join-Path $m "sign\$p.$ext"
    if (Test-Path $src) { Push-One $src "sign/$p.$ext" } else { Write-Host "(chưa có $p.$ext trên laptop, bỏ qua)" }
  }
}

$dirs = @(
  @("tts\sherpa\sherpa-onnx-supertonic-3-tts-int8-2026-05-11", "tts/supertonic-3"),
  @("tts\sherpa\vits-melo-tts-zh_en", "tts/vits-melo-tts-zh_en"),
  # Short Chinese words (Học): MeloTTS says a lone syllable almost silently, Piper says it clearly.
  @("tts\sherpa\vits-piper-zh_CN-xiao_ya-medium-int8", "tts/vits-piper-zh_CN-xiao_ya")
)
foreach ($d in $dirs) {
  $src = Join-Path $m $d[0]
  Get-ChildItem $src -Recurse -File | Where-Object { -not ($d[1] -eq "tts/vits-melo-tts-zh_en" -and $_.Name -eq "model.int8.onnx") } | ForEach-Object {
    Push-One $_.FullName ("$($d[1])/" + $_.FullName.Substring($src.Length + 1).Replace('\', '/'))
  }
}
foreach ($n in @("tiny-encoder.int8.onnx", "tiny-decoder.int8.onnx", "tiny-tokens.txt")) {
  Push-One (Join-Path $dl "sherpa-onnx-whisper-tiny\$n") "lid/whisper-tiny/$n"
}
# adb creates folders as user "shell" with mode 770; the app is not in that group and could not open them.
& $adb shell "find $dest -type d -exec chmod 777 {} + ; find $dest -type f -exec chmod 666 {} +" | Out-Null
Write-Host "Xong. Mở lại app MediVoice trên máy tính bảng."
