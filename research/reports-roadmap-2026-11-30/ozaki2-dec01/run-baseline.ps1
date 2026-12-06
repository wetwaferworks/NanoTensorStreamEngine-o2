# run-baseline.ps1 (Mr Data, 2026-12-01): Ozaki II task 1.1, baseline battery on the CURRENT U4/U6/U8 packs (read-only).
# Reader: build\plusone-mid\ln_retain_p.exe (same exe as the MDTE-9/10 eval, sha 7d32dce3...), --upack, --hash.
# Per rung: term set at 4 threads (CPUs 0-3), A3 at 4 threads (CPUs 0-3), term set at 1 thread (CPU 0).
# Gating (JD's rules): before every run: 15 min no input, no game, no GPU-BUSY, no other lab work, Available >= floor + need (U8: 3.45 GB WS + 1 GB headroom).
# During a run, every 5 s: JD input / game / GPU-BUSY -> reader paused via our own pause file (never gate.ps1's);
# resumes after 15 min idle again. Available < floor or Pages Output > 500/s for 5 s -> pause; still tripped after 30 s
# -> stop the reader (it only reads; partial output is renamed .partial) and end the chain. BelowNormal, hidden, waited on.
param([int[]]$Rungs = @(4,6,8), [switch]$WithClassRows, [switch]$Once, [switch]$IgnoreIdle)
$ErrorActionPreference = 'Stop'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$W = Split-Path -Parent $MyInvocation.MyCommand.Path; . "$W\ozaki2-gate.ps1"
$S = 'D:\scratch\ntse-o2-2026-11-27'; $R = "$S\build\retention"; $Exe = "$S\build\plusone-mid\ln_retain_p.exe"
$A = 'D:\models\nemotron-nano-9b-v2\original'; $Ckpt = "$S\data\cuda-probe-gui\nemo9b-pq4-ckpt"; $probe = "$R\wt\littlenemo\tests\retention\probe.tsv"
$O = "$W\out"; $log = "$W\chain.log"; $PauseFile = "$W\PAUSE"

# -IgnoreIdle (JD cleared TheWorkstation 1:37 PM ET via Cortana): skip the 15-minute input window
# at start and do not pause on input. Floor stays 1.5 GB (treat JD as around). U8 still needs
# Available >= 6,010 MB (3,450 + 1,024 + 1,536). Pause only on a game; abort at the floor or
# Pages Output > 500/s for 5 s. GPU-BUSY is logged, not a pause: Cortana's GPU quantizer may
# run on the card; this job stays CPU only.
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

# MB required above the floor. U8 (Cortana 12:27 PM ET): measured 3.45 GB working set + 1 GB headroom = 4,474 MB,
# so preflight needs Available >= 4,474 + floor (1,536 active/game, 768 away). U4/U6 unchanged (G1 peak WS 3,453 MB).
$need = @{ 4 = 3500; 6 = 3500; 8 = 4474 }
function L($m) { "[$(Get-Date -f 'yyyy-MM-dd HH:mm:ss')] $m" | Add-Content $log }
function Run1($rung, $tag, $plan, $set, $thr, $aff) {
  $name = "u$rung-$tag"; if (Test-Path "$O\$name.done") { return $true }
  $pre = Oz-Preflight $need[$rung]
  if (-not $pre.Ok) { L "skip-for-now $name : $($pre.Why)"; return $false }
  $al = @('--ref',$A,"--pack-ckpt",$Ckpt,'--tokenizer',"$A\tokenizer.json",'--probe',$probe,'--plan',$plan,'--out',"$O\$name.tsv",'--detail',"$O\$name-detail.tsv",'--set',$set,"--pause-file",$PauseFile,'--threads',"$thr",'--hash','--upack',"$R\upacks\nemo9b-u$rung.nq2")
  L "start $name threads=$thr aff=0x$('{0:X}' -f $aff) idle=$($pre.Idle)s avail=$($pre.Avail)MB floor=$($pre.Floor) cmdline=$($al -join ' ')"
  $p = Start-Process $Exe -ArgumentList $al -NoNewWindow -PassThru -RedirectStandardOutput "$O\$name.out" -RedirectStandardError "$O\$name.err"
  $null = $p.Handle; $p.PriorityClass = 'BelowNormal'; $p.ProcessorAffinity = [IntPtr]$aff
  $t0 = Get-Date; $peak = 0; $maxThr = 0; $pausedS = 0; $trip = $null; $tripS = 0; $hiPO = 0
  "time`twall_s`tos_threads`tcpu_s`tws_mb`tavail_mb`tpages_out`tidle_s`tpaused" | Set-Content "$O\$name-mon.tsv"
  while (-not $p.HasExited) {
    Start-Sleep 4; $po = Oz-PagesOut; if ($po -gt 500) { $hiPO++ } else { $hiPO = 0 }
    $idle = Oz-IdleS; $av = Oz-AvailMB; $fl = Oz-Floor; $g = Oz-Game; $gb = Oz-GpuBusy
    $soft = @(); if (-not $IgnoreIdle -and $idle -lt 60) { $soft += "JD input" }; if ($g) { $soft += "game: $g" }; if (-not $IgnoreIdle -and $gb) { $soft += "GPU-BUSY" }
    $hard = @(); if ($av -lt $fl) { $hard += "Available $av < $fl MB" }; if ($hiPO -ge 5) { $hard += "Pages Output > 500/s for 5 s" }
    $paused = Test-Path $PauseFile; $canResume = if ($IgnoreIdle) { (-not $g -and -not $hard.Count) } else { ($idle -ge 900 -and -not $g -and -not $gb -and -not $hard.Count) }
    if (-not $paused -and ($soft.Count -or $hard.Count)) { Set-Content $PauseFile 'ozaki2 baseline paused'; L "pause $name : $(($soft + $hard) -join '; ')" }
    elseif ($paused -and $canResume) { Remove-Item $PauseFile; L "resume $name (idle $idle s, avail $av MB)" }
    if (Test-Path $PauseFile) { $pausedS += 5 }
    if ($hard.Count) { $tripS += 5; if ($tripS -ge 30) { $trip = $hard -join '; '; break } } else { $tripS = 0 }
    try { $p.Refresh(); $ws = [int]($p.WorkingSet64/1MB); if ($p.PeakWorkingSet64 -gt $peak) { $peak = $p.PeakWorkingSet64 }; $maxThr = [Math]::Max($maxThr, $p.Threads.Count)
      "{0}`t{1:N0}`t{2}`t{3:N1}`t{4}`t{5}`t{6}`t{7}`t{8}" -f (Get-Date -f T), ((Get-Date)-$t0).TotalSeconds, $p.Threads.Count, $p.TotalProcessorTime.TotalSeconds, $ws, $av, $po, $idle, [int](Test-Path $PauseFile) | Add-Content "$O\$name-mon.tsv" } catch {}
  }
  if ($trip) { Stop-Process -Id $p.Id -Force; $p.WaitForExit(); foreach ($x in "$O\$name.tsv","$O\$name-detail.tsv") { if (Test-Path $x) { Move-Item -Force $x "$x.partial" } }
    L "STOPPED $name after $([int]((Get-Date)-$t0).TotalSeconds) s: $trip (reader only reads packs; partial output kept as .partial)"; if (Test-Path $PauseFile) { Remove-Item $PauseFile }; throw "trip: $trip" }
  $p.WaitForExit(); $rc = $p.ExitCode; if (Test-Path $PauseFile) { Remove-Item $PauseFile }
  L ("done {0} rc={1} wall={2:N0}s paused={3}s peakWS={4:N0}MB maxOSthreads={5} (TheWorkstation i5-12450H)" -f $name, $rc, ((Get-Date)-$t0).TotalSeconds, $pausedS, ($peak/1MB), $maxThr)
  if ($rc -eq 0) { New-Item -ItemType File -Force "$O\$name.done" | Out-Null; return $true }
  L "  FAILED $name rc=$rc : $((Get-Content "$O\$name.err" -Tail 3) -join ' | ')"; return $false
}
L "run-baseline start; IgnoreIdle=$IgnoreIdle; reader sha $((Get-FileHash $Exe).Hash.Substring(0,16)); HEAD $(git -C $S -c credential.helper= rev-parse --short HEAD)"
do {
  $left = 0
  foreach ($b in $Rungs) {
    $plan = "$W\plan-u$b.txt"
    foreach ($j in @(@('term4','term',4,0xF), @('a3t4','quiz,cand,para,multi,pass,calib',4,0xF), @('term1','term',1,0x1))) {
      if (-not (Run1 $b $j[0] $plan $j[1] $j[2] $j[3])) { $left++ } }
    if ($WithClassRows) { if (-not (Run1 $b 'class-a3t4' "$W\plan-u$b-class.txt" 'quiz,cand,para,multi,pass,calib' 4 0xF)) { $left++ } }
  }
  if ($left -and -not $Once) { L "waiting: $left run(s) not done; recheck in 5 min"; Start-Sleep 300 }
} while ($left -and -not $Once)
L "run-baseline end; $left run(s) not done"




