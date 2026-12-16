# Offline evidence for an eval-mode run: every 2 s, list the TCP connections and UDP endpoints
# owned by the eval process tree (python -m src.eval.ovac_eval and all its children: model
# worker, VieNeu TTS server). Writes one line per socket per sample and a summary at the end.
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\net_monitor.ps1 -Out <log> [-MaxMinutes 240]
# Stops by itself when the eval process exits.
param([Parameter(Mandatory = $true)][string]$Out, [int]$MaxMinutes = 240)
$ErrorActionPreference = "SilentlyContinue"
$enc = New-Object System.Text.UTF8Encoding($false)
function W([string]$s) { [System.IO.File]::AppendAllText($Out, $s + "`n", $enc) }
W ("# net_monitor start " + (Get-Date -Format o) + " host=" + $env:COMPUTERNAME)
$deadline = (Get-Date).AddMinutes($MaxMinutes)
$seenRoot = $false; $samples = 0; $external = 0; $sockets = 0; $pidsSeen = @{}; $peaks = @{}; $maxWs = 0
while ((Get-Date) -lt $deadline) {
    $all = Get-CimInstance Win32_Process
    $roots = @($all | Where-Object { $_.CommandLine -like "*src.eval.ovac_eval*" })
    if ($roots.Count -eq 0) { if ($seenRoot) { break } else { Start-Sleep -Seconds 1; continue } }
    $seenRoot = $true
    $tree = @{}; foreach ($r in $roots) { $tree[[int]$r.ProcessId] = $true }
    do { $added = $false
        foreach ($p in $all) { if (-not $tree.ContainsKey([int]$p.ProcessId) -and $tree.ContainsKey([int]$p.ParentProcessId)) { $tree[[int]$p.ProcessId] = $true; $added = $true } }
    } while ($added)
    $samples++
    $ts = Get-Date -Format "HH:mm:ss"
    foreach ($id in $tree.Keys) { $pidsSeen[$id] = $true }
    # Memory of the same process tree: current working-set sum and each process's peak.
    $ws = 0
    foreach ($p in $all) { if ($tree.ContainsKey([int]$p.ProcessId)) {
        $ws += [double]$p.WorkingSetSize
        $pk = [double]$p.PeakWorkingSetSize * 1024
        $name = ($p.CommandLine -replace '^.*?(src\.eval\.ovac_eval|medivoice_desktop_app\.py|vieneu_tts_server\.py).*$', '$1')
        if ($name.Length -gt 40) { $name = $p.Name }
        $key = "$($p.ProcessId) $name"
        if (-not $peaks.ContainsKey($key) -or $peaks[$key] -lt $pk) { $peaks[$key] = $pk } } }
    if ($ws -gt $maxWs) { $maxWs = $ws }
    if ($samples % 15 -eq 1) { W ("$ts MEM tree_working_set_MB=" + [math]::Round($ws / 1MB)) }
    $tcp = Get-NetTCPConnection | Where-Object { $tree.ContainsKey([int]$_.OwningProcess) }
    $udp = Get-NetUDPEndpoint | Where-Object { $tree.ContainsKey([int]$_.OwningProcess) }
    foreach ($c in $tcp) {
        $sockets++
        $loop = ($c.RemoteAddress -in @("127.0.0.1", "::1", "0.0.0.0", "::")) -and ($c.LocalAddress -in @("127.0.0.1", "::1"))
        if (-not $loop) { $external++ }
        W ("$ts TCP pid=$($c.OwningProcess) $($c.LocalAddress):$($c.LocalPort) -> $($c.RemoteAddress):$($c.RemotePort) $($c.State)" + $(if ($loop) { " loopback" } else { " NON-LOOPBACK" }))
    }
    foreach ($u in $udp) {
        $sockets++
        $loop = $u.LocalAddress -in @("127.0.0.1", "::1")
        if (-not $loop) { $external++ }
        W ("$ts UDP pid=$($u.OwningProcess) $($u.LocalAddress):$($u.LocalPort)" + $(if ($loop) { " loopback" } else { " NON-LOOPBACK" }))
    }
    Start-Sleep -Seconds 2
}
foreach ($k in $peaks.Keys) { W ("# peak_working_set_MB " + [math]::Round($peaks[$k] / 1MB) + " pid=" + $k) }
$sumPeaks = 0; foreach ($v in $peaks.Values) { $sumPeaks += $v }
W ("# max_tree_working_set_MB=" + [math]::Round($maxWs / 1MB) + " sum_of_process_peaks_MB=" + [math]::Round($sumPeaks / 1MB))
W ("# net_monitor end " + (Get-Date -Format o) + " samples=$samples processes=$($pidsSeen.Count) socket_observations=$sockets non_loopback=$external")
