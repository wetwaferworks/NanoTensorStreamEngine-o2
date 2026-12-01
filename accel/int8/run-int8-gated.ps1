# run-int8-gated.ps1 - build, test and measure the NTSE int8 lanes.
# Run from accel\int8 (detached is fine):
#   powershell -NoProfile -ExecutionPolicy Bypass -File run-int8-gated.ps1
# Rules it enforces:
#  * starts a step only after 15 minutes with no keyboard/mouse input
#    (GetLastInputInfo), with Available memory >= 1.5 GB, and with no
#    GPU-BUSY marker present;
#  * holds logs\GPU-BUSY while it runs and always clears it;
#  * every child runs BelowNormal; new input, a named game starting, or
#    memory under the floor stops the child at once and the step waits
#    for the next window;
#  * never stops other processes (including any memory or game gate
#    already running on the machine).
# Set NTSE_GPU_BUSY to a marker file, or a directory that contains one,
# to wait for another GPU job. Extra marker directories can be listed
# in NTSE_GPU_BUSY_DIRS (semicolon-separated).
param(
  [string]$Tag = ('run-' + (Get-Date -Format 'yyyy-MM-dd')),
  [double]$IdleMin = 15,
  [int]$FloorMB = 1536,
  [double]$MaxWaitH = 12,
  [string]$Only = '',
  [switch]$NoInputStop
)
$ErrorActionPreference = 'Continue'
$root = (Get-Location).Path
$out = Join-Path $root "logs\$Tag"
New-Item -ItemType Directory -Force $out | Out-Null
$mine = Join-Path $root 'logs\GPU-BUSY'
$markers = New-Object System.Collections.Generic.List[string]
$markers.Add($mine)
if ($env:NTSE_GPU_BUSY) {
  $p = $env:NTSE_GPU_BUSY
  if (Test-Path $p -PathType Container) { $markers.Add((Join-Path $p 'GPU-BUSY')) } else { $markers.Add($p) }
}
if ($env:NTSE_GPU_BUSY_DIRS) {
  foreach ($d in $env:NTSE_GPU_BUSY_DIRS.Split(';')) {
    if ($d) { $markers.Add((Join-Path $d.Trim() 'GPU-BUSY')) }
  }
}
$rcpt = Join-Path $out 'RECEIPTS.txt'
function Log($m) { $l = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ET  $m"; Add-Content -Path $rcpt -Value $l -Encoding ascii }
Add-Type @"
using System; using System.Runtime.InteropServices;
public class I8Idle { [StructLayout(LayoutKind.Sequential)] public struct LII { public uint cbSize; public uint dwTime; }
[DllImport("user32.dll")] static extern bool GetLastInputInfo(ref LII p);
public static double Minutes(){ LII l=new LII(); l.cbSize=(uint)Marshal.SizeOf(l); GetLastInputInfo(ref l); return ((uint)Environment.TickCount - l.dwTime)/60000.0; } }
"@
function AvailMB { [int](Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory).AvailableMBytes }
function GameUp { $g = Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^(LithoKraft|LithoLattice|Play-)' } | Select-Object -First 1; if ($g) { return $g.ProcessName }; return $null }
function MarkerBusy { foreach ($m in $markers) { if ($m -and $m -ne $mine -and (Test-Path $m)) { return $m } }; return $null }
function WaitWindow($why) {
  # markers must stay absent for 3 checks in a row (90 s) so this never
  # slips in between two steps of another GPU sequence
  $deadline = (Get-Date).AddHours($MaxWaitH); $last = ''; $clear = 0
  while ($true) {
    $i = [I8Idle]::Minutes(); $a = AvailMB; $b = MarkerBusy
    if ($b) { $clear = 0 } else { $clear++ }
    $gm = GameUp; if ($gm) { $clear = 0 }
    if ($i -ge $IdleMin -and $a -ge $FloorMB -and -not $b -and -not $gm -and $clear -ge 3) { Log ("window open for {0}: idle {1:N1} min, Available {2} MB, markers absent, no game" -f $why, $i, $a); return $true }
    $s = "waiting ($why): idle {0:N1} min, Available {1} MB, marker {2}" -f $i, $a, $(if ($b) { $b } else { 'none' })
    if ($s.Substring(0, [Math]::Min(20, $s.Length)) -ne $last) { $last = $s.Substring(0, [Math]::Min(20, $s.Length)) }
    if ((Get-Date) -gt $deadline) { Log "gave up waiting after $MaxWaitH h ($s)"; return $false }
    Start-Sleep 30
  }
}
$env:CUDA_PATH = [Environment]::GetEnvironmentVariable('CUDA_PATH', 'Machine')
$steps = @(
  @('build',        '',                               'cmd /c build-int8.bat'),
  @('nvrtc',        '',                               'bin\test_i8_cudasrc.exe'),
  @('test-t4',      '',                               'bin\test_i8.exe --threads 4'),
  @('test-t1',      '',                               'bin\test_i8.exe --threads 1 --quick'),
  @('test-t1-full', '',                               'bin\test_i8.exe --threads 1'),
  @('test-vk-dgpu', 'NTSE_I8_VK_PREFER=discrete',     'bin\test_i8.exe --lanes vulkan --threads 4 --quick'),
  @('bench',        '',                               'bin\i8-bench.exe --threads 4 --reps 20'),
  @('bench-off',    'NTSE_I8_FAST=0',                 'bin\i8-bench.exe --threads 4 --reps 20'),
  @('bench-cpu-t1', '',                               'bin\i8-bench.exe --lanes none --cpu-modes --threads 1'),
  @('bench-cpu-t4', '',                               'bin\i8-bench.exe --lanes none --cpu-modes --threads 4'),
  @('bench-vk-dgpu','NTSE_I8_VK_PREFER=discrete',     'bin\i8-bench.exe --lanes vulkan --threads 4 --reps 20')
)
Log "start: tag $Tag root $root; gcc $((& gcc --version | Select-Object -First 1)); cpu $((Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim())"
Log "gpus: $((Get-CimInstance Win32_VideoController | ForEach-Object { "$($_.Name) [$($_.DriverVersion)]" }) -join '; ')"
$want = @(); if ($Only) { $want = $Only.Split(',') }
foreach ($st in $steps) {
  $name = $st[0]; $envs = $st[1]; $cmd = $st[2]
  if ($want.Count -gt 0 -and -not ($want -contains $name)) { continue }
  $log = Join-Path $out "$name.log"
  $tries = 0; $done = $false
  while (-not $done -and $tries -lt 4) {
    $tries++
    if (-not (WaitWindow $name)) { Log "$name NOT RUN (no window)"; break }
    try {
      Set-Content -Path $mine -Value "ntse-int8 gated run $Tag step $name pid $PID $(Get-Date -Format s)" -Encoding ascii
      $pre = ''; if ($envs) { $pre = ($envs.Split(';') | ForEach-Object { "set $_&&" }) -join ' ' }
      $smi0 = (& nvidia-smi --query-gpu=memory.used,temperature.gpu,pstate --format=csv,noheader 2>$null) -join ' '
      $t0 = Get-Date
      $p = Start-Process cmd.exe -ArgumentList '/c', "$pre $cmd > `"$log`" 2>&1" -WorkingDirectory $root -PassThru -WindowStyle Hidden
      try { $p.PriorityClass = 'BelowNormal' } catch {}
      $stopped = ''
      while (-not $p.HasExited) {
        Get-CimInstance Win32_Process -Filter "ParentProcessId=$($p.Id)" -ErrorAction SilentlyContinue | ForEach-Object {
          $c = Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue
          if ($c) { try { if ($c.PriorityClass -ne 'BelowNormal') { $c.PriorityClass = 'BelowNormal' } } catch {} } }
        $i = [I8Idle]::Minutes(); $a = AvailMB
        $gm = GameUp
        if ($gm) { $stopped = "game started ($gm)" } elseif (-not $NoInputStop -and $i -lt 0.25) { $stopped = 'new input' } elseif ($a -lt $FloorMB) { $stopped = "Available $a MB < floor" } elseif (((Get-Date) - $t0).TotalMinutes -gt 20) { $stopped = 'over 20 min' }
        if ($stopped) {
          Get-CimInstance Win32_Process -Filter "ParentProcessId=$($p.Id)" -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
          Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
          break
        }
        Start-Sleep -Milliseconds 500
      }
      $p.WaitForExit()
      $smi1 = (& nvidia-smi --query-gpu=memory.used,temperature.gpu,pstate --format=csv,noheader 2>$null) -join ' '
      if ($stopped) { Log "$name STOPPED ($stopped) after $([int]((Get-Date)-$t0).TotalSeconds) s; will retry in the next window"; Move-Item $log "$log.stopped$tries" -Force -ErrorAction SilentlyContinue }
      else { Log ("{0}: [{1} {2}] exit {3} wall {4:N1}s nvidia-smi before [{5}] after [{6}]" -f $name, $envs, $cmd, $p.ExitCode, ((Get-Date)-$t0).TotalSeconds, $smi0, $smi1); $done = $true }
    } finally {
      Remove-Item $mine -Force -ErrorAction SilentlyContinue
    }
    if ($name -eq 'build' -and $done -and $p.ExitCode -ne 0) { Log 'build failed; stopping'; exit 1 }
  }
}
foreach ($f in (Get-ChildItem bin\*.exe) + (Get-ChildItem $out\*.log)) { $h = Get-FileHash -Algorithm SHA256 $f.FullName; Log "sha256 $($h.Hash.ToLower()) $($f.Length) $($f.Name)" }
Log "done; marker $(if (Test-Path $mine) { 'STILL PRESENT' } else { 'cleared' }); Available $(AvailMB) MB"
