# Build the self-contained offline installation package for another Windows 10/11 PC
# (assumes target PC has NO Python, NO network, NO admin rights).
#
#   List what would be packaged, with sizes (copies nothing, downloads nothing):
#       powershell -NoProfile -ExecutionPolicy Bypass -File build_offline_package.ps1 -DryRun
#   Build:
#       powershell -NoProfile -ExecutionPolicy Bypass -File build_offline_package.ps1 -Version v2.0.0 -SkipWheels
#   Options:
#       -OutDir "D:\QBao projects\medivoice-edge-submission\dist"   output directory (avoid C: if low space)
#       -SkipWheels            reuse .\wheelhouse as it is (no pip download)
#       -IncludeSampleAudio    also ship the VI<->ZH / VI<->KO sample WAVs (~114 MB) and the
#                              synthesized drug-term clips (~23 MB); VI<->EN + longform passage always ship
#       -NoFallbackModels      leave out PhoWhisper-small / distil-small.en (fallback ASR)
#       -NoZip                 keep the staged folder and skip the zip (e.g. straight onto a USB stick:
#                              copy the folder to the other PC, then CAI_DAT.bat as below)
#
# Output: <OutDir>\MediVoiceEdge_<Version>_win64_offline.zip (+ .sha256 and _manifest.txt).
# Target PC usage: extract anywhere -> double-click CAI_DAT.bat once -> double-click Run_MediVoice.bat.

param(
    [string]$Version = "v2.0.0",
    [string]$OutDir = "dist",
    [switch]$DryRun,
    [switch]$SkipWheels,
    [switch]$IncludeSampleAudio,
    [switch]$NoFallbackModels,
    [switch]$NoZip
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Set-Location -LiteralPath $PSScriptRoot
$root = (Get-Location).Path
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $py)) { throw "Run setup_windows.ps1 first (.venv is needed to read the model manifest)." }

# Ensure portable Python 3.12 is unpacked in runtime\python so target PC needs no Python installed.
$portablePy = Join-Path $root "runtime\python\python.exe"
$portableTar = Get-ChildItem -LiteralPath (Join-Path $root "runtime\cache") -Filter "cpython-3.12*-windows-*.tar.gz" -ErrorAction SilentlyContinue | Select-Object -First 1
# python-build-standalone 3.12.16 (20261026), SHA-256 from the release's SHA256SUMS.
$portableUrl = "https://github.com/astral-sh/python-build-standalone/releases/download/20261026/cpython-3.12.16%2B20261026-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
$portableSha = "1f2ab53880fc67ea323398c6388e05af28addc99a8e389209f08a51fdff4b149"
if (-not (Test-Path -LiteralPath $portablePy) -and -not $DryRun) {
    if (-not $portableTar) {
        New-Item -ItemType Directory -Force -Path (Join-Path $root "runtime\cache") | Out-Null
        $dl = Join-Path $root "runtime\cache\cpython-3.12.16+20261026-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
        Invoke-WebRequest -Uri $portableUrl -OutFile $dl -UseBasicParsing
        $portableTar = Get-Item -LiteralPath $dl
    }
    if ((Get-FileHash -LiteralPath $portableTar.FullName -Algorithm SHA256).Hash.ToLower() -ne $portableSha -and $portableTar.Name -like "*3.12.16+20261026*") {
        throw "SHA-256 mismatch: $($portableTar.FullName)"
    }
    $tarExe = Join-Path $env:SystemRoot "System32\tar.exe"
    & $tarExe -xf $portableTar.FullName -C (Join-Path $root "runtime")
}
# App-local VC++ 2015-2022 runtime (one consistent set from this machine's System32): onnxruntime
# needs msvcp140_1.dll, torch msvcp140_atomic_wait.dll, which a clean Windows does not have.
# Microsoft permits redistributing these files next to the application.
$vcDlls = @("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
            "msvcp140_atomic_wait.dll", "msvcp140_codecvt_ids.dll", "vcomp140.dll", "concrt140.dll",
            "vcruntime140_threads.dll")
if ((Test-Path -LiteralPath $portablePy) -and -not $DryRun) {
    foreach ($dll in $vcDlls) {
        $src = Join-Path $env:SystemRoot "System32\$dll"
        if (-not (Test-Path -LiteralPath $src)) { throw "$src is missing: install the VC++ 2015-2022 x64 redistributable on the build PC." }
        Copy-Item -LiteralPath $src -Destination (Join-Path $root "runtime\python\$dll") -Force
    }
}

# ------------------------------------------------------------------ what goes in
$code = @(
    "src", "scripts", "configs", "tests", "demo",
    "web\dist", "web\src", "web\public", "web\tools", "web\index.html", "web\package.json",
    "web\pnpm-lock.yaml", "web\tsconfig.json", "web\vite.config.ts",
    "medivoice_desktop_app.py", "CAI_DAT.bat", "Run_MediVoice.bat", "MediVoice_KiemTra.bat",
    "setup_windows.ps1", "build_offline_package.ps1",
    "requirements-runtime.txt", "requirements-runtime.lock.txt", "requirements-tts.txt",
    "requirements-tts.lock.txt", "requirements-dev.txt",
    "HUONG_DAN_CAI_DAT_VA_SU_DUNG.md", "README.md", "LICENSE", "THIRD_PARTY_NOTICES.md",
    "PRODUCT.md", "DESIGN.md"
)
$docs = @(
    "docs\submission\ARCHITECTURE_2026-11.md",
    "docs\submission\ASR_RESULTS_2026-11.md",
    "docs\submission\PAIRS_RESULTS_2026-11.md",
    "docs\submission\LONGFORM_RESULTS_2026-11.md",
    "docs\submission\MEDICAL_TERMS_RESULTS_2026-11.md",
    "docs\submission\HEALTH_STATION_2026-11.md",
    "docs\submission\MODEL_SELECTION_AND_LICENSES.md",
    "docs\submission\VIDEO_DEMO_PLAN.md",
    "docs\submission\DEMO_SCENARIO_SCRIPT.md",
    "docs\submission\KICH_BAN_NOI_TRU_30_PHUT_BAN_DOC.md",
    "docs\submission\KICH_BAN_NOI_TRU_30_PHUT_BAN_DOC.html",
    "docs\submission\ui"
)
$data = @(
    "data\phrasebook",
    "data\scenarios",
    "data\phase3_sample\vi_to_en_samples_100.jsonl", "data\phase3_sample\en_to_vi_samples_100_official.jsonl",
    "data\phase3_sample\OneVoice_V_to_E_samples_100.xlsx", "data\phase3_sample\btc_update_20261029",
    "data\phase3_sample\audio",
    "data\phase3_sample\vi_ko\samples.jsonl", "data\phase3_sample\vi_ko\OneVoice_V_to_K_samples_180.xlsx",
    "data\phase3_sample\vi_ko\Vie_text", "data\phase3_sample\vi_ko\Kor_text",
    "data\phase3_sample\vi_zh\samples.jsonl", "data\phase3_sample\vi_zh\OneVoice_V_to_M_samples_180.xlsx",
    "data\phase3_sample\vi_zh\Vie_text", "data\phase3_sample\vi_zh\Man_text",
    "data\challenge\drugs\vi_to_en_drugs.jsonl", "data\challenge\drugs\en_to_vi_drugs.jsonl",
    "data\health\samples", "data\health\SOURCES.md", "data\health\real_photos.jsonl", "data\health\.gitignore"
)
# Optional demo material: shipped when present.
foreach ($opt in @("data\demo_script", "docs\demo")) { if (Test-Path -LiteralPath (Join-Path $root $opt)) { $data += $opt } }
if ($IncludeSampleAudio) {
    $data += @("data\phase3_sample\vi_ko\Vie_voice", "data\phase3_sample\vi_ko\Kor_voice",
               "data\phase3_sample\vi_zh\Vie_voice", "data\phase3_sample\vi_zh\Man_voice",
               "data\challenge\drugs\audio")
}

$fetchArgs = @()
if ($NoFallbackModels) { $fetchArgs += "--no-fallback" }
$models = @(& $py scripts\fetch_models.py --package-paths @fetchArgs | ForEach-Object { $_ -replace "/", "\" })
$modelExcludes = @(& $py scripts\fetch_models.py --excludes @fetchArgs | ForEach-Object { (Join-Path $root ($_ -replace "/", "\")).ToLower() })
$models += "models\README.md"
# Not listed by fetch_models.py: the sign-language classifiers (full + simple sets, served by
# src/web/sign_routes.py) and the default English voice set in configs\pipeline_config.yaml.
foreach ($extra in @("models\sign", "models\tts\en_GB-cori-medium.onnx", "models\tts\en_GB-cori-medium.onnx.json")) {
    if (Test-Path -LiteralPath (Join-Path $root $extra)) { $models += $extra }
}

# Never shipped, wherever they appear: caches, personal health readings, logs.
$excludeNames = @("__pycache__", ".pytest_cache", ".cache", "node_modules")
$excludeExt = @(".sqlite3", ".sqlite3-journal", ".sqlite3-wal", ".sqlite3-shm", ".pyc")

function Get-PackFiles([string[]]$paths, [string]$group, [string[]]$extraExcludes = @()) {
    $out = New-Object System.Collections.Generic.List[object]
    $missing = New-Object System.Collections.Generic.List[string]
    foreach ($rel in $paths) {
        $full = Join-Path $root $rel
        if (-not (Test-Path -LiteralPath $full)) { $missing.Add($rel); continue }
        $item = Get-Item -LiteralPath $full -Force
        $files = if ($item.PSIsContainer) { Get-ChildItem -LiteralPath $full -Force -Recurse -File } else { @($item) }
        foreach ($f in $files) {
            $relf = $f.FullName.Substring($root.Length + 1)
            $parts = $relf -split "\\"
            if ($parts | Where-Object { $excludeNames -contains $_ }) { continue }
            if ($excludeExt -contains $f.Extension.ToLower()) { continue }
            $lower = $f.FullName.ToLower()
            $skip = $false
            foreach ($x in $extraExcludes) { if ($lower -eq $x -or $lower.StartsWith($x + "\")) { $skip = $true; break } }
            if ($skip) { continue }
            $out.Add([pscustomobject]@{ Group = $group; Rel = $relf; Bytes = $f.Length })
        }
    }
    return [pscustomobject]@{ Files = $out; Missing = $missing }
}

function Get-WheelCoverage {
    # Lock entries without a matching wheel in .\wheelhouse (PEP 427 normalized name + epoch-stripped version).
    $have = @{}
    if (Test-Path -LiteralPath ".\wheelhouse") {
        Get-ChildItem -LiteralPath ".\wheelhouse" -Filter *.whl | ForEach-Object {
            $p = $_.Name -split "-"
            $wName = ($p[0] -replace "[-_.]+", "_").ToLower()
            $wVer = ($p[1] -replace "^\d+!", "").ToLower()
            $have["$wName==$wVer"] = $true
        }
    }
    $missing = @()
    foreach ($lock in @("requirements-runtime.lock.txt", "requirements-tts.lock.txt")) {
        foreach ($line in Get-Content $lock) {
            if ($line -match "^\s*([A-Za-z0-9_.\-]+)==([^\s;#]+)") {
                $name = ($Matches[1] -replace "[-_.]+", "_").ToLower()
                $ver = ($Matches[2] -replace "^\d+!", "").ToLower()
                if (-not $have.ContainsKey("$name==$ver")) { $missing += "$($Matches[1])==$($Matches[2]) ($lock)" }
            }
        }
    }
    return $missing
}

function Get-WheelFiles {
    # Only the wheels the two lock files pin (+ pip/wheel tooling): .\wheelhouse also collects
    # older versions and dev-only wheels over time, which the target PC never installs.
    $pins = @{}
    foreach ($lock in @("requirements-runtime.lock.txt", "requirements-tts.lock.txt")) {
        foreach ($line in Get-Content $lock) {
            if ($line -match "^\s*([A-Za-z0-9_.\-]+)==([^\s;#]+)") {
                $pins[(($Matches[1] -replace "[-_.]+", "_").ToLower() + "==" + ($Matches[2] -replace "^\d+!", "").ToLower())] = $true
            }
        }
    }
    $pins["pip==26.2.2"] = $true
    $pins["wheel==0.48.0"] = $true
    $set = Get-PackFiles @("wheelhouse") "wheelhouse"
    $keep = New-Object System.Collections.Generic.List[object]
    foreach ($f in $set.Files) {
        $p = (Split-Path $f.Rel -Leaf) -split "-"
        $key = ($p[0] -replace "[-_.]+", "_").ToLower() + "==" + ($p[1] -replace "^\d+!", "").ToLower()
        if ($f.Rel.EndsWith(".whl") -and $pins.ContainsKey($key)) { $keep.Add($f) }
    }
    return [pscustomobject]@{ Files = $keep; Missing = $set.Missing }
}

$sets = @(
    (Get-PackFiles $code "code+ui"),
    (Get-PackFiles @("runtime\python") "python"),
    (Get-PackFiles $docs "docs"),
    (Get-PackFiles $data "data"),
    (Get-PackFiles $models "models" $modelExcludes),
    (Get-WheelFiles)
)
$all = @($sets | ForEach-Object { $_.Files } | ForEach-Object { $_ })
$missingPaths = @($sets | ForEach-Object { $_.Missing } | ForEach-Object { $_ })

# Personal data must never ship (recordings, learning progress, logs, health readings, settings).
$personal = @($all | Where-Object {
    $_.Rel -match "^(data\\user_recordings|data\\learn_progress|data\\voice_samples|data\\reports|logs)\\" -or
    $_.Rel -match "\.sqlite3" -or $_.Rel -match "(^|\\)settings[^\\]*\.json$" -or $_.Rel -match "(^|\\)\.venv"
})
if ($personal.Count) { throw "Personal/dev files selected for packaging: $(($personal | Select-Object -First 5 | ForEach-Object Rel) -join ', ')" }
$name = "MediVoiceEdge_${Version}_win64_offline"

Write-Host ""
Write-Host "Package $name"
"{0,-12} {1,8} {2,12}" -f "group", "files", "MB" | Write-Host
foreach ($g in ($all | Group-Object Group)) {
    $mb = ($g.Group | Measure-Object Bytes -Sum).Sum / 1MB
    "{0,-12} {1,8} {2,12:N1}" -f $g.Name, $g.Count, $mb | Write-Host
}
$totalMb = ($all | Measure-Object Bytes -Sum).Sum / 1MB
"{0,-12} {1,8} {2,12:N1}" -f "TOTAL", $all.Count, $totalMb | Write-Host
Write-Host ""
Write-Host "Models (scripts\fetch_models.py --package-paths):"
foreach ($m in $models) {
    $mb = ($all | Where-Object { $_.Group -eq "models" -and ($_.Rel -eq $m -or $_.Rel.StartsWith($m + "\")) } | Measure-Object Bytes -Sum).Sum / 1MB
    "  {0,9:N1} MB  {1}" -f $mb, $m | Write-Host
}
if ($missingPaths.Count) { Write-Host ""; Write-Host "MISSING (not packaged):"; $missingPaths | ForEach-Object { Write-Host "  $_" } }
$wheelGaps = Get-WheelCoverage
if ($wheelGaps.Count) {
    Write-Host ""
    Write-Host "Wheels not yet in .\wheelhouse ($($wheelGaps.Count); downloaded by the build unless -SkipWheels):"
    $wheelGaps | ForEach-Object { Write-Host "  $_" }
}

$outFull = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $root $OutDir }
New-Item -ItemType Directory -Force -Path $outFull | Out-Null
$manifest = Join-Path $outFull "${name}_manifest.txt"
$all | Sort-Object Rel | ForEach-Object { "{0,14}  {1}" -f $_.Bytes, $_.Rel } | Set-Content -Encoding utf8 $manifest
Write-Host ""
Write-Host "File list: $manifest"

if ($DryRun) {
    Write-Host "Dry run: nothing copied. Zip size is close to the total (models and wheels barely compress)."
    exit 0
}

# ------------------------------------------------------------------ build
if (-not (Test-Path -LiteralPath $portablePy)) { throw "runtime\python\python.exe is missing (portable Python 3.12 required for standalone package)." }
if ($missingPaths | Where-Object { $_ -like "models\*" }) { throw "Models are missing. Run: .venv\Scripts\python.exe scripts\fetch_models.py" }
if (-not (Test-Path -LiteralPath ".\web\dist\index.html")) { throw "web\dist is missing (cd web; pnpm install; pnpm build)." }
Write-Host "[0/3] Verifying model checksums (scripts\fetch_models.py --verify)"
& $py -X utf8 scripts\fetch_models.py --verify @fetchArgs | Select-String -Pattern "^(TOTAL|\S+\s+(MISSING|SHA256-MISMATCH))" | ForEach-Object { Write-Host "      $($_.Line)" }
if ($LASTEXITCODE -ne 0) { throw "fetch_models.py --verify failed (exit $LASTEXITCODE)." }

if (-not $SkipWheels) {
    Write-Host "[1/3] Downloading wheels into .\wheelhouse (win_amd64 / cp312, binary only)"
    & .\.venv\Scripts\python.exe -m pip download --disable-pip-version-check --only-binary=:all: -d wheelhouse -r requirements-runtime.lock.txt
    if ($LASTEXITCODE -ne 0) { throw "pip download (runtime) failed." }
    & .\.venv-tts\Scripts\python.exe -m pip download --disable-pip-version-check --only-binary=:all: -d wheelhouse -r requirements-tts.lock.txt
    if ($LASTEXITCODE -ne 0) { throw "pip download (tts) failed." }
    & .\.venv\Scripts\python.exe -m pip download --disable-pip-version-check --only-binary=:all: -d wheelhouse pip==26.2.2 wheel==0.48.0
    $all = @($all | Where-Object { $_.Group -ne "wheelhouse" }) + @((Get-WheelFiles).Files)
}

$wheelGapsAfter = Get-WheelCoverage
if ($wheelGapsAfter.Count) {
    throw "Missing $($wheelGapsAfter.Count) required wheels in .\wheelhouse: $($wheelGapsAfter -join ', ')"
}

Write-Host "[2/3] Staging $($all.Count) files into $outFull"
$stage = Join-Path $outFull $name
if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
# Hard links when the stage is on the same NTFS volume (no 9 GB copy), copies otherwise.
$sameVolume = ([System.IO.Path]::GetPathRoot($outFull).ToLower() -eq [System.IO.Path]::GetPathRoot($root).ToLower())
$crlfExt = @(".bat", ".cmd", ".ps1")
foreach ($f in $all) {
    $dst = Join-Path $stage $f.Rel
    $src = Join-Path $root $f.Rel
    $dir = Split-Path $dst -Parent
    if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    $ext = [System.IO.Path]::GetExtension($f.Rel).ToLower()
    if ($crlfExt -contains $ext) {
        # cmd.exe misparses LF-only batch files (git checks them out with LF on this repo's working tree).
        $text = [System.IO.File]::ReadAllText($src)
        [System.IO.File]::WriteAllText($dst, ($text -replace "`r?`n", "`r`n"), (New-Object System.Text.UTF8Encoding($ext -eq ".ps1")))
    } elseif ($sameVolume) {
        New-Item -ItemType HardLink -Path $dst -Target $src | Out-Null
    } else {
        Copy-Item -LiteralPath $src -Destination $dst
    }
}
Copy-Item -LiteralPath $manifest -Destination (Join-Path $stage "PACKAGE_MANIFEST.txt")
# The guide also as plain .txt: opens in Notepad on any PC (no Markdown viewer needed).
$guide = Join-Path $root "HUONG_DAN_CAI_DAT_VA_SU_DUNG.md"
if (Test-Path -LiteralPath $guide) {
    [System.IO.File]::WriteAllText((Join-Path $stage "HUONG_DAN_CAI_DAT.txt"),
        ([System.IO.File]::ReadAllText($guide) -replace "`r?`n", "`r`n"), (New-Object System.Text.UTF8Encoding($true)))
}

if ($NoZip) {
    $mb = ((Get-ChildItem -LiteralPath $stage -Recurse -File -Force | Measure-Object Length -Sum).Sum / 1MB)
    "Wrote folder {0} ({1:N0} MB, no zip). On the other PC: copy the folder, CAI_DAT.bat once, then Run_MediVoice.bat." -f $stage, $mb | Write-Host
    exit 0
}
Write-Host "[3/3] Zipping (zip64)"
$zip = Join-Path $outFull "$name.zip"
if (Test-Path -LiteralPath $zip) { Remove-Item -LiteralPath $zip -Force }
$tar = Join-Path $env:SystemRoot "System32\tar.exe"
if (Test-Path -LiteralPath $tar) {
    # bsdtar writes zip64 and handles multi-GB archives reliably.
    & $tar -a -c -f $zip -C $outFull $name
    if ($LASTEXITCODE -ne 0) { throw "tar.exe failed." }
} else {
    Compress-Archive -LiteralPath $stage -DestinationPath $zip
}
# Integrity: the zip's central directory must list every staged file.
Add-Type -AssemblyName System.IO.Compression.FileSystem
$za = [System.IO.Compression.ZipFile]::OpenRead($zip)
try { $zipFiles = @($za.Entries | Where-Object { $_.Name -ne "" }).Count } finally { $za.Dispose() }
$stagedFiles = @(Get-ChildItem -LiteralPath $stage -Recurse -File -Force).Count
if ($zipFiles -ne $stagedFiles) { throw "Zip lists $zipFiles files, stage has $stagedFiles." }
Write-Host "      zip check: $zipFiles files (System.IO.Compression reads the zip64 directory)"
# Clean up the uncompressed staging directory once the zip is written so we do not waste ~8.5 GB disk.
Remove-Item -LiteralPath $stage -Recurse -Force
$hash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
Set-Content -Encoding ascii -LiteralPath "$zip.sha256" "$hash  $name.zip"
"Wrote {0} ({1:N0} MB)  SHA256 {2}" -f $zip, ((Get-Item -LiteralPath $zip).Length / 1MB), $hash | Write-Host
