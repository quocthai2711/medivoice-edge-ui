# MediVoice Edge - one-time setup on Windows 10/11 x64 (CPU only, no GPU, no Node.js, no admin).
#
#   From the offline package (double-click CAI_DAT.bat, or run):
#       powershell -NoProfile -ExecutionPolicy Bypass -File setup_windows.ps1 -Offline
#   From the git repository (network once, to download wheels and models):
#       powershell -NoProfile -ExecutionPolicy Bypass -File setup_windows.ps1
#   Options:
#       -Python "C:\Python312\python.exe"   use this interpreter instead of bundled runtime\python
#       -SkipModels                          do not download models (online mode)
#       -NoFallbackModels                    skip the fallback ASR models (PhoWhisper, distil-small.en)
#       -NoVieNeu                            skip .venv-tts (Vietnamese speech then uses Piper / Supertonic)
#       -Dev                                 also install pytest/httpx (requirements-dev.txt)
#
# -Offline uses the bundled portable Python 3.12 in .\runtime\python (when present), installs
# every Python package from .\wheelhouse, and checks .\models without touching the network or
# requiring administrator rights.

param(
    [switch]$Offline,
    [string]$Python = "",
    [switch]$SkipModels,
    [switch]$NoFallbackModels,
    [switch]$NoVieNeu,
    [switch]$Dev
)
$ErrorActionPreference = "Stop"
$setupStart = Get-Date
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Set-Location -LiteralPath $PSScriptRoot
$root = (Get-Location).Path

# Strip Windows Explorer "Mark of the Web" (Zone.Identifier) from extracted binaries/scripts
# so SmartScreen / ExecutionPolicy does not block .pyd / .dll loading on another PC.
try {
    Get-ChildItem -LiteralPath $root -Recurse -Force -ErrorAction SilentlyContinue |
        Unblock-File -ErrorAction SilentlyContinue
} catch {}

# Isolate from any broken user/system Python settings on the target machine.
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONUTF8 = "1"
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
$env:PIP_CONFIG_FILE = "NUL"
if ($Offline) {
    $env:HF_HUB_OFFLINE = "1"
    $env:TRANSFORMERS_OFFLINE = "1"
    $env:PIP_NO_INDEX = "1"
}

function Resolve-Python312 {
    if ($Python) {
        if (-not (Test-Path -LiteralPath $Python)) {
            throw "Khong tim thay Python tai: $Python"
        }
        return @{ Exe = $Python; PrefixArgs = @() }
    }

    # 1. Bundled portable Python 3.12 (preferred: works on clean Windows without Python installed)
    $bundled = Join-Path $root "runtime\python\python.exe"
    $bundledTar = Get-ChildItem -LiteralPath (Join-Path $root "runtime\cache") -Filter "cpython-3.12*-windows-*.tar.gz" -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not (Test-Path -LiteralPath $bundled) -and $bundledTar) {
        Write-Host "[0/5] Giai nen Python 3.12 rieng (runtime\python)..."
        $tarExe = Join-Path $env:SystemRoot "System32\tar.exe"
        New-Item -ItemType Directory -Force -Path (Join-Path $root "runtime") | Out-Null
        & $tarExe -xf $bundledTar.FullName -C (Join-Path $root "runtime")
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $bundled)) {
            throw "Giai nen Python rieng that bai."
        }
    }
    if (Test-Path -LiteralPath $bundled) {
        $ver = (& $bundled -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null | Out-String).Trim()
        if ($ver -eq "3.12") {
            Write-Host "      Dung Python 3.12 di kem trong goi: $bundled"
            return @{ Exe = $bundled; PrefixArgs = @() }
        }
    }

    # 2. Fallback to host Python 3.12 (git repo workflow when runtime\python is absent)
    foreach ($cand in @(
        @{ Exe = "py"; PrefixArgs = @("-3.12") },
        @{ Exe = "python"; PrefixArgs = @() }
    )) {
        try {
            $cmdObj = Get-Command $cand.Exe -ErrorAction SilentlyContinue
            if (-not $cmdObj) { continue }
            # Skip the WindowsApps Microsoft Store stub
            if ($cmdObj.Source -like "*\WindowsApps\*") { continue }
            $pArgs = $cand.PrefixArgs
            $ver = (& $cmdObj.Source @pArgs -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null | Out-String).Trim()
            if ($ver -eq "3.12") {
                Write-Host "      Dung Python 3.12 cua may: $($cmdObj.Source)"
                return @{ Exe = $cmdObj.Source; PrefixArgs = $pArgs }
            }
        } catch {}
    }
    throw "Khong tim thay Python 3.12 (64-bit). Neu chay tu goi offline, hay giai nen day du thu muc runtime\python."
}

function Invoke-Checked([string]$what, [scriptblock]$block) {
    & $block
    if ($LASTEXITCODE -ne 0) { throw "$what that bai (exit code $LASTEXITCODE)." }
}

# Long paths (>240 chars) break nested site-packages on Windows when LongPathsEnabled=0 (no admin).
if ($root.Length -gt 135) {
    Write-Warning "Duong dan thu muc giai nen hoi dai ($($root.Length) ky tu): '$root'. Neu pip bao loi duong dan dai, hay doi ten thu muc ngan hon (vi du D:\MediVoiceEdge)."
}

$pySpec = Resolve-Python312
$pyExe = $pySpec.Exe
$pyPrefix = $pySpec.PrefixArgs

$wheelDir = Join-Path $root "wheelhouse"
$pipArgs = @("--disable-pip-version-check", "--no-warn-script-location")
if ($Offline) {
    if (-not (Test-Path -LiteralPath $wheelDir)) {
        throw " Cai dat offline can thu muc .\wheelhouse (co san trong goi offline)."
    }
    # Wheels only: the target PC has no compiler, so never fall back to building an sdist.
    $pipArgs += @("--no-index", "--find-links", $wheelDir, "--only-binary=:all:")
}

$venvDir = Join-Path $root ".venv"
$venvPy = Join-Path $venvDir "Scripts\python.exe"
$ttsDir = Join-Path $root ".venv-tts"
$ttsPy = Join-Path $ttsDir "Scripts\python.exe"

Write-Host "[1/5] Tao moi truong chinh (.venv): ASR, MT, Tram Xa, Web Server..."
if (-not (Test-Path -LiteralPath $venvPy)) {
    Invoke-Checked "venv (.venv)" { & $pyExe @pyPrefix -m venv $venvDir }
} else {
    # Ensure pyvenv.cfg points to this folder's runtime\python if extracted over an existing dir
    $bundledDir = Join-Path $root "runtime\python"
    $cfg = Join-Path $venvDir "pyvenv.cfg"
    if ((Test-Path -LiteralPath $bundledDir) -and (Test-Path -LiteralPath $cfg)) {
        & $pyExe @pyPrefix -c "import pathlib,sys; p=pathlib.Path(sys.argv[1]); b=sys.argv[2]; p.write_text('\n'.join(f'home = {b}' if l.startswith('home =') else l for l in p.read_text('utf-8').splitlines())+'\n','utf-8')" $cfg $bundledDir
    }
}
Invoke-Checked "pip install (app)" { & $venvPy -m pip install @pipArgs -r (Join-Path $root "requirements-runtime.lock.txt") }
if ($Dev) {
    Invoke-Checked "pip install (dev)" { & $venvPy -m pip install @pipArgs -r (Join-Path $root "requirements-dev.txt") }
}

# The VC++ 2015-2022 runtime (msvcp140*.dll, vcomp140.dll, concrt140.dll, vcruntime140*.dll) ships
# app-local in runtime\python (build_offline_package.ps1 copies one consistent set), so PCs without
# the VC++ Redistributable still load onnxruntime / torch / ctranslate2. A venv's python.exe starts
# runtime\python\python.exe, whose folder is searched first for DLLs.

Write-Host "[2/5] Tao moi truong giong doc tieng Viet (.venv-tts, VieNeu-TTS)..."
if ($NoVieNeu) {
    Write-Host "      bo qua (-NoVieNeu): tieng Viet dung Piper vais1000 / Supertonic 3."
} else {
    if (-not (Test-Path -LiteralPath $ttsPy)) {
        Invoke-Checked "venv (.venv-tts)" { & $pyExe @pyPrefix -m venv $ttsDir }
    }
    Invoke-Checked "pip install (tts)" { & $ttsPy -m pip install @pipArgs -r (Join-Path $root "requirements-tts.lock.txt") }
}

Write-Host "[3/5] Kiem tra giao dien Web dung san (web\dist)..."
if (-not (Test-Path -LiteralPath (Join-Path $root "web\dist\index.html"))) {
    throw "Thieu web\dist\index.html. Hay giai nen day du goi offline (hoac chay: cd web; pnpm install; pnpm build)."
}
Write-Host "      ok"

Write-Host "[4/5] Kiem tra day du mo hinh offline (models\)..."
$fetchArgs = @()
if ($NoFallbackModels) { $fetchArgs += "--no-fallback" }
& $venvPy (Join-Path $root "scripts\fetch_models.py") --list @fetchArgs
$modelsOk = ($LASTEXITCODE -eq 0)
if ($modelsOk) {
    Write-Host "      day du mo hinh runtime."
} elseif ($Offline) {
    throw "Thu muc models\ bi thieu file (xem danh sach MISSING o tren). Hay giai nen day du goi offline."
} elseif ($SkipModels) {
    Write-Host "      -SkipModels: bo qua tai mo hinh."
} else {
    Invoke-Checked "fetch_models" { & $venvPy (Join-Path $root "scripts\fetch_models.py") @fetchArgs }
}

Write-Host "[5/5] Tu kiem tra (thu vien C++/ONNX/Audio, SHA-256 mo hinh, micro/loa, dich thu VI->EN offline)..."
$env:PATH = "$(Join-Path $venvDir 'Scripts');$(Join-Path $root 'runtime\python');$env:PATH"
Invoke-Checked "tu kiem tra (scripts\self_check.py)" {
    & $venvPy -X utf8 (Join-Path $root "scripts\self_check.py")
}

$elapsed = (Get-Date) - $setupStart
Write-Host ""
Write-Host ("Hoan tat sau {0:N0} phut {1:N0} giay. May khong can mang, khong can Python he thong." -f [math]::Floor($elapsed.TotalMinutes), $elapsed.Seconds)
Write-Host "Bam dup Run_MediVoice.bat de mo app. (Kiem tra lai bat cu luc nao: MediVoice_KiemTra.bat)"
