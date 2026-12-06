# eval-pack.ps1 (scratch, Mr Data, 2026-11-30): Gate 3/4 runner for plus-one candidates.
# Runs ln_retain_p teacher-forced batteries (A3 139 items, term 50 items) for every row of a plan,
# with --hash, at the requested thread counts, then writes a report (eval-report.ps1).
# CPU only. BelowNormal. Fixed affinity masks. No windows (NoNewWindow), every child waited on. Never writes packs.
# Usage:
#   .\eval-pack.ps1 -Tag G1 -Plan .\plan-G1.txt -PackArgs '--ppack X.nq2 --upack Y.nq2' [-Exe reader.exe]
#                   [-TermThreads 8,4,1] [-A3Threads 8] [-Term12] [-SkipA3] [-ParallelT1]
param([Parameter(Mandatory)][string]$Tag, [Parameter(Mandatory)][string]$Plan, [string]$PackArgs = '',
      [string]$Exe = 'D:\scratch\ntse-o2-2026-11-27\build\plusone-mid\ln_retain_p.exe',
      [int[]]$TermThreads = @(8,4,1), [int]$A3Threads = 8, [switch]$Term12, [switch]$SkipA3, [switch]$ParallelT1)
$ErrorActionPreference = 'Stop'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$R = 'D:\scratch\ntse-o2-2026-11-27\build\retention'; $E = Split-Path -Parent $MyInvocation.MyCommand.Path
$O = Join-Path $E "out\$Tag"; New-Item -ItemType Directory -Force $O | Out-Null
$A = 'D:\models\nemotron-nano-9b-v2\original'; $B = 'D:\scratch\ntse-o2-2026-11-27\data\cuda-probe-gui\nemo9b-pq4-ckpt'
$probe = "$R\wt\littlenemo\tests\retention\probe.tsv"; $log = "$O\chain.log"
$mask = @{ 1 = 0x1; 4 = 0xF; 8 = 0xFF; 12 = 0xFFF }
function L($m) { "[$(Get-Date -f 'yyyy-MM-dd HH:mm:ss')] $m" | Add-Content $log }
function Start-Job1($name, $set, $thr, $aff) {
  $args1 = "--ref $A --pack-ckpt $B --tokenizer $A\tokenizer.json --probe $probe --plan $Plan --out $O\$name.tsv --detail $O\$name-detail.tsv --set $set --pause-file $R\PAUSE --threads $thr --hash $PackArgs"
  L "start $name set=$set threads=$thr aff=0x$('{0:X}' -f $aff)"
  $p = Start-Process $Exe -ArgumentList $args1 -NoNewWindow -PassThru -RedirectStandardOutput "$O\$name.out" -RedirectStandardError "$O\$name.err"
  $p.PriorityClass = 'BelowNormal'; $p.ProcessorAffinity = $aff
  [pscustomobject]@{ P = $p; Name = $name; T0 = Get-Date; Mon = "$O\$name-mon.tsv" }
}
function Watch-Jobs($jobs) {
  foreach ($j in $jobs) { "time`twall_s`tos_threads`tcpu_s`tws_mb`tfree_mb" | Set-Content $j.Mon }
  while ($jobs | ? { -not $_.P.HasExited }) {
    $free = [int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
    foreach ($j in $jobs | ? { -not $_.P.HasExited }) {
      try { $j.P.Refresh(); "{0}`t{1:N0}`t{2}`t{3:N1}`t{4}`t{5}" -f (Get-Date -f T), ((Get-Date) - $j.T0).TotalSeconds, $j.P.Threads.Count, $j.P.TotalProcessorTime.TotalSeconds, [int]($j.P.WorkingSet64/1MB), $free | Add-Content $j.Mon } catch {}
    }
    Start-Sleep 30
  }
  foreach ($j in $jobs) { $j.P.WaitForExit(); L ("done {0} rc={1} wall={2:N0}s" -f $j.Name, $j.P.ExitCode, ((Get-Date) - $j.T0).TotalSeconds) }
}
L "eval-pack $Tag start; exe $Exe; plan $Plan; packs $PackArgs"
if ($TermThreads -contains 8) { Watch-Jobs @(Start-Job1 'term8' 'term' 8 $mask[8]) }
if (-not $SkipA3) {
  $jobs = @(Start-Job1 "a3t$A3Threads" 'quiz,cand,para,multi,pass,calib' $A3Threads $mask[$A3Threads])
  $free = [int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
  if ($ParallelT1 -and ($TermThreads -contains 1) -and $free -gt 3000) { Start-Sleep 120; $jobs += Start-Job1 'term1' 'term' 1 0x100; $did1 = $true }
  elseif ($ParallelT1) { L "parallel term1 skipped: free ${free} MB" }
  Watch-Jobs $jobs
}
foreach ($t in $TermThreads | ? { $_ -ne 8 }) { if ($t -eq 1 -and $did1) { continue }; Watch-Jobs @(Start-Job1 "term$t" 'term' $t $mask[$t]) }
if ($Term12) { Watch-Jobs @(Start-Job1 'term12' 'term' 12 $mask[12]) }
& (Join-Path $E 'eval-report.ps1') -Dir $O -Exe $Exe -PackArgs $PackArgs | Set-Content "$O\report.md"
L "eval-pack $Tag done"
