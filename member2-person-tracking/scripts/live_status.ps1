# Live status for the yolotunev1 / combinefinev1 pipeline. Run:  powershell -ExecutionPolicy Bypass -File scripts\live_status.ps1
# Refreshes every 3 s. Ctrl+C closes the view only; nothing it watches is stopped.
$root = Split-Path -Parent $PSScriptRoot
function Tail-Clean($file, $n) {
  if (-not (Test-Path $file)) { return @("(no log yet)") }
  $s = [IO.File]::Open($file, 'Open', 'Read', 'ReadWrite'); $b = [Math]::Min(9000, $s.Length); [void]$s.Seek(-$b, 'End')
  $t = (New-Object IO.StreamReader($s)).ReadToEnd(); $s.Close()
  $t = $t -replace '\x1b\[[0-9;]*[A-Za-z]', ''
  return ($t -split "[`r`n]+" | Where-Object { $_ -match '\S' -and $_ -notmatch 'Scanning' } | Select-Object -Last $n)
}
while ($true) {
  Clear-Host
  "=== PIPELINE LIVE STATUS   $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
  ""
  "--- WHAT CLAUDE IS DOING (outputs\PIPELINE_ACTIVITY.log, last 8) ---"
  Tail-Clean "$root\outputs\PIPELINE_ACTIVITY.log" 8
  ""
  "--- RUNNING PROCESSES (python / curl / robocopy) ---"
  Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(python|curl|robocopy)\.exe$' -and $_.CommandLine -notmatch 'multiprocessing|spawn_main' } |
    ForEach-Object { $c = $_.CommandLine; if ($c.Length -gt 120) { $c = $c.Substring(0, 120) + '...' }; "PID {0,-6} {1}" -f $_.ProcessId, $c }
  ""
  foreach ($stage in 'yolotunev1', 'combinefinev1') {
    $log = "$root\outputs\$stage\logs\train.log"
    if (Test-Path $log) {
      "--- $stage TRAINING (live batch line) ---"
      Tail-Clean $log 3
      $csv = "$root\outputs\$stage\results.csv"
      if (Test-Path $csv) { "last epochs (epoch, precision, recall, mAP50, mAP50-95):"; Get-Content $csv -Tail 4 | ForEach-Object { ($_ -split ',')[0, 5, 6, 7, 8] -join '   ' } }
      ""
    }
  }
  "--- GPU / SYSTEM ---"
  nvidia-smi --query-gpu=utilization.gpu, memory.used, memory.total, temperature.gpu --format=csv, noheader
  $o = Get-CimInstance Win32_OperatingSystem
  "RAM free {0:N1}/{1:N1} GB   virtual-memory free {2:N1} GB" -f ($o.FreePhysicalMemory / 1MB), ($o.TotalVisibleMemorySize / 1MB), ($o.FreeVirtualMemory / 1MB)
  Start-Sleep 3
}
