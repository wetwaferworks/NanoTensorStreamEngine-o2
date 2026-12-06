# run-grade.ps1 (Mr Data, 2026-12-01 18:05 ET): leftover 1.1, then U4 sln, U6 sln, then o2b_f1 and o2b_f2.
# Does not run alongside run-baseline.ps1. Waits for -AfterPid and any run-baseline.ps1 process, then
# finishes any leftover 1.1 jobs (same stamps and start lines), then grades. One CPU job at a time.
# Gates (unchanged): Available >= 5,036 MB to start U4/U6/sln (need 3,500 + floor 1,536); U8 1.1 leftover
# still needs 6,010. Floor 1.5 GB. Pages Output > 500/s for 5 s aborts. Pause on a game. BelowNormal,
# cores 0-3 (term/A3/ppl at 4 threads) or CPU 0 (term at 1). No GPU. Don't lower the start lines.
param([int]$AfterPid = 0, [switch]$IgnoreIdle, [switch]$Once)
$ErrorActionPreference = 'Stop'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$W = Split-Path -Parent $MyInvocation.MyCommand.Path; . "$W\ozaki2-gate.ps1"
$S = 'D:\scratch\ntse-o2-2026-11-27'; $R = "$S\build\retention"
$Exe = "$S\build\plusone-mid\ln_retain_p.exe"
$PplExe = "$R\proto\lnu\ln_retain_u2.exe"
$A = 'D:\models\nemotron-nano-9b-v2\original'; $Ckpt = "$S\data\cuda-probe-gui\nemo9b-pq4-ckpt"
$probe = "$R\wt\littlenemo\tests\retention\probe.tsv"
$pplProbe = "$R\proto\lnu\cap\probe-ppl.tsv"
$O = "$W\out"; $log = "$W\chain.log"; $PauseFile = "$W\PAUSE"
$Sln = "$S\build\ozaki2\packs\sln"
$need = @{ 4 = 3500; 6 = 3500; 8 = 4474; sln = 3500 }
if ($IgnoreIdle) {
  function Oz-Floor { 1536 }
  function Oz-Preflight([int]$needMB) {
    $why = @(); $i = Oz-IdleS; $g = Oz-Game; if ($g) { $why += "game: $g" }
    $b = Oz-GpuBusy
    $c = Oz-Chief; if ($c.Count) { $why += "other lab work running: $($c -join ', ')" }
    $a = Oz-AvailMB; $f = 1536
    if ($a -lt $f + $needMB) { $why += "Available $a MB < floor $f + need $needMB" }
    $p = Oz-PagesOut; if ($p -gt 500) { $why += "Pages Output $p/s" }
    [pscustomobject]@{ Ok = ($why.Count -eq 0); Why = ($why -join '; '); Idle = $i; Avail = $a; Floor = $f; PagesOut = $p; GpuBusy = ($b -join ',') }
  }
}
function L($m) { "[$(Get-Date -f 'yyyy-MM-dd HH:mm:ss')] $m" | Add-Content $log }
function Get-BaselineProcs {
  @(Get-CimInstance Win32_Process | ? { $_.CommandLine -match 'run-baseline\.ps1' -and $_.ProcessId -ne $PID })
}
function Run-Eval($name, $exe, $al, $needMB, $aff) {
  if (Test-Path "$O\$name.done") { return $true }
  $pre = Oz-Preflight $needMB
  if (-not $pre.Ok) { L "skip-for-now $name : $($pre.Why)"; return $false }
  L "start $name aff=0x$('{0:X}' -f $aff) idle=$($pre.Idle)s avail=$($pre.Avail)MB floor=$($pre.Floor) cmdline=$($al -join ' ')"
  $p = Start-Process $exe -ArgumentList $al -NoNewWindow -PassThru -RedirectStandardOutput "$O\$name.out" -RedirectStandardError "$O\$name.err"
  $null = $p.Handle; $p.PriorityClass = 'BelowNormal'; $p.ProcessorAffinity = [IntPtr]$aff
  $t0 = Get-Date; $peak = 0; $maxThr = 0; $pausedS = 0; $trip = $null; $tripS = 0; $hiPO = 0
  "time`twall_s`tos_threads`tcpu_s`tws_mb`tavail_mb`tpages_out`tidle_s`tpaused" | Set-Content "$O\$name-mon.tsv"
  while (-not $p.HasExited) {
    Start-Sleep 4; $po = Oz-PagesOut; if ($po -gt 500) { $hiPO++ } else { $hiPO = 0 }
    $idle = Oz-IdleS; $av = Oz-AvailMB; $fl = Oz-Floor; $g = Oz-Game; $gb = Oz-GpuBusy
    $soft = @(); if (-not $IgnoreIdle -and $idle -lt 60) { $soft += "JD input" }; if ($g) { $soft += "game: $g" }; if (-not $IgnoreIdle -and $gb) { $soft += "GPU-BUSY" }
    $hard = @(); if ($av -lt $fl) { $hard += "Available $av < $fl MB" }; if ($hiPO -ge 5) { $hard += "Pages Output > 500/s for 5 s" }
    $paused = Test-Path $PauseFile; $canResume = if ($IgnoreIdle) { (-not $g -and -not $hard.Count) } else { ($idle -ge 900 -and -not $g -and -not $gb -and -not $hard.Count) }
    if (-not $paused -and ($soft.Count -or $hard.Count)) { Set-Content $PauseFile 'ozaki2 paused'; L "pause $name : $(($soft + $hard) -join '; ')" }
    elseif ($paused -and $canResume) { Remove-Item $PauseFile; L "resume $name (idle $idle s, avail $av MB)" }
    if (Test-Path $PauseFile) { $pausedS += 5 }
    if ($hard.Count) { $tripS += 5; if ($tripS -ge 30) { $trip = $hard -join '; '; break } } else { $tripS = 0 }
    try { $p.Refresh(); $ws = [int]($p.WorkingSet64/1MB); if ($p.PeakWorkingSet64 -gt $peak) { $peak = $p.PeakWorkingSet64 }; $maxThr = [Math]::Max($maxThr, $p.Threads.Count)
      "{0}`t{1:N0}`t{2}`t{3:N1}`t{4}`t{5}`t{6}`t{7}`t{8}" -f (Get-Date -f T), ((Get-Date)-$t0).TotalSeconds, $p.Threads.Count, $p.TotalProcessorTime.TotalSeconds, $ws, $av, $po, $idle, [int](Test-Path $PauseFile) | Add-Content "$O\$name-mon.tsv" } catch {}
  }
  if ($trip) { Stop-Process -Id $p.Id -Force; $p.WaitForExit(); foreach ($x in "$O\$name.tsv","$O\$name-detail.tsv") { if (Test-Path $x) { Move-Item -Force $x "$x.partial" } }
    L "STOPPED $name after $([int]((Get-Date)-$t0).TotalSeconds) s: $trip"; if (Test-Path $PauseFile) { Remove-Item $PauseFile }; throw "trip: $trip" }
  $p.WaitForExit(); $rc = $p.ExitCode; if (Test-Path $PauseFile) { Remove-Item $PauseFile }
  L ("done {0} rc={1} wall={2:N0}s paused={3}s peakWS={4:N0}MB maxOSthreads={5} (TheWorkstation i5-12450H)" -f $name, $rc, ((Get-Date)-$t0).TotalSeconds, $pausedS, ($peak/1MB), $maxThr)
  if ($rc -eq 0) { New-Item -ItemType File -Force "$O\$name.done" | Out-Null; return $true }
  L "  FAILED $name rc=$rc : $((Get-Content "$O\$name.err" -Tail 3) -join ' | ')"; return $false
}
function Run-Retain($name, $plan, $set, $thr, $aff, $upack, $needMB) {
  $al = @('--ref',$A,'--pack-ckpt',$Ckpt,'--tokenizer',"$A\tokenizer.json",'--probe',$probe,'--plan',$plan,'--out',"$O\$name.tsv",'--detail',"$O\$name-detail.tsv",'--set',$set,'--pause-file',$PauseFile,'--threads',"$thr",'--hash','--upack',$upack)
  Run-Eval $name $Exe $al $needMB $aff
}

function Run-RetainLane($name, $plan, $set, $thr, $aff, $upack, $p0, $p1, $needMB) {
  # Overnight plan overlay: --upack (U4 sln = U4:), --ppack P0 (U4M), --ppack P1 (S5 in_proj).
  $al = @('--ref',$A,'--pack-ckpt',$Ckpt,'--tokenizer',"$A\tokenizer.json",'--probe',$probe,'--plan',$plan,'--out',"$O\$name.tsv",'--detail',"$O\$name-detail.tsv",'--set',$set,'--pause-file',$PauseFile,'--threads',"$thr",'--hash','--upack',$upack,'--ppack',$p0,'--ppack',$p1)
  Run-Eval $name $Exe $al $needMB $aff
}
function Run-Ppl($name, $plan, $upack, $needMB) {
  $al = @('--ref',$A,'--pack-ckpt',$Ckpt,'--tokenizer',"$A\tokenizer.json",'--probe',$pplProbe,'--plan',$plan,'--out',"$O\$name.tsv",'--detail',"$O\$name-detail.tsv",'--set','ppl','--raw','--pause-file',$PauseFile,'--threads','4','--hash','--upack',$upack)
  Run-Eval $name $PplExe $al $needMB 0xF
}

L "run-grade start; AfterPid=$AfterPid; IgnoreIdle=$IgnoreIdle; reader sha $((Get-FileHash $Exe).Hash.Substring(0,16)); ppl exe sha $((Get-FileHash $PplExe).Hash.Substring(0,16)); HEAD $(git -C $S -c credential.helper= rev-parse --short HEAD)"
if ($AfterPid -gt 0) {
  L "waiting for run-baseline PID $AfterPid (and any other run-baseline.ps1) before grading"
  while (Get-Process -Id $AfterPid -EA SilentlyContinue) { Start-Sleep 15 }
}
while (Get-BaselineProcs) { L "run-baseline still running; waiting"; Start-Sleep 15 }
L "baseline driver is gone; leftover 1.1 first, then U4 sln, then U6 sln, then o2b_f1/o2b_f2"

do {
  $left = 0
  # leftover 1.1, same stamps as run-baseline.ps1; must finish before any sln grading
  foreach ($rung in @(4,6,8)) {
    $plan = "$W\plan-u$rung.txt"; $pack = "$R\upacks\nemo9b-u$rung.nq2"; $n = $need[$rung]
    foreach ($j in @(@("u$rung-term4",'term',4,0xF), @("u$rung-a3t4",'quiz,cand,para,multi,pass,calib',4,0xF), @("u$rung-term1",'term',1,0x1))) {
      if (-not (Run-Retain $j[0] $plan $j[1] $j[2] $j[3] $pack $n)) { $left++ }
    }
  }
  if ($left -gt 0) { L "1.1 still has $left job(s); not starting sln grading yet"; if (-not $Once) { L "waiting: $left 1.1 job(s); recheck in 5 min"; Start-Sleep 300 }; continue }

  $u4p = "$Sln\nemo9b-u4-search-lattice-neg.nq2"; $u6p = "$Sln\nemo9b-u6-search-lattice-neg.nq2"
  foreach ($j in @(@('o2a-u4-term4','term',4,0xF), @('o2a-u4-a3t4','quiz,cand,para,multi,pass,calib',4,0xF), @('o2a-u4-term1','term',1,0x1))) {
    if (-not (Run-Retain $j[0] "$W\plan-o2a-u4.txt" $j[1] $j[2] $j[3] $u4p 3500)) { $left++ }
  }
  if ($left -eq 0) { if (-not (Run-Ppl 'o2a-u4-ppl' "$W\plan-o2a-u4.txt" $u4p 3500)) { $left++ } }
  if ($left -eq 0 -and -not (Test-Path "$O\o2a-u4-flips.md")) {
    python "$W\flips.py" $O --baseline $O 2>&1 | Set-Content "$O\o2a-u4-flips.md"
    L "wrote $O\o2a-u4-flips.md"
  }
  if ($left -gt 0) { L "U4 sln still has unfinished jobs; holding U6 sln"; if (-not $Once) { L "waiting: $left grade job(s); recheck in 5 min"; Start-Sleep 300 }; continue }

  foreach ($j in @(@('u6sln-term4','term',4,0xF), @('u6sln-a3t4','quiz,cand,para,multi,pass,calib',4,0xF), @('u6sln-term1','term',1,0x1))) {
    if (-not (Run-Retain $j[0] "$W\plan-u6sln.txt" $j[1] $j[2] $j[3] $u6p 3500)) { $left++ }
  }
  if ($left -eq 0 -and -not (Test-Path "$O\u6sln-flips.md")) {
    python "$W\flips.py" $O --baseline $O 2>&1 | Set-Content "$O\u6sln-flips.md"
    L "wrote $O\u6sln-flips.md"
  }
  if ($left -gt 0) { L "U6 sln still has unfinished jobs; holding o2b_f1/o2b_f2"; if (-not $Once) { L "waiting: $left grade job(s); recheck in 5 min"; Start-Sleep 300 }; continue }

  $p0 = "$S\build\ozaki2\packs\lanef\nemo9b-u4m-search.nq2"
  $p1 = "$S\build\ozaki2\packs\lanef\nemo9b-s5-r14-search-only-in_proj.nq2"
  foreach ($j in @(@('o2b-term4','term',4,0xF), @('o2b-a3t4','quiz,cand,para,multi,pass,calib',4,0xF), @('o2b-term1','term',1,0x1))) {
    if (-not (Run-RetainLane $j[0] "$W\plan-o2b.txt" $j[1] $j[2] $j[3] $u4p $p0 $p1 3500)) { $left++ }
  }
  if ($left -eq 0 -and -not (Test-Path "$O\o2b-flips.md")) {
    python "$W\flips.py" $O --baseline $O --g2 2>&1 | Set-Content "$O\o2b-flips.md"
    L "wrote $O\o2b-flips.md"
  }
  if ($left -and -not $Once) { L "waiting: $left grade job(s); recheck in 5 min"; Start-Sleep 300 }
} while ($left -and -not $Once)
L "run-grade end; $left job(s) not done"

