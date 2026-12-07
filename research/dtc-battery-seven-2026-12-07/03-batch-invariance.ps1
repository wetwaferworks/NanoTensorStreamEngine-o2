# 03-batch-invariance.ps1 - battery item 3: batched prefill outputs bit-identical to single-vector outputs.
#   A. Kernel level (reused): test_u8_dtc --synthetic (B=3 and B=2 vs B=1, AVX2 vs portable C, random rows of the engine
#      shapes, no pack) and the B-invariance flags that item 1 already collects from test_u8_dtc and u_dtc_sgn on the real packs.
#   B. Engine level, under --dtc: the same G01 run with different batch shapes must give the same prefill and step hashes.
#        3a  --no-spec vs --spec            (speculative verify passes are batches of 2..8 vectors instead of 1)
#        3b  one 39-token prefill vs a 30-token prefill saved with --kv, then the 9-token tail (a different batch shape)
#      PASS = prefill.bin and steps.bin hashes equal across the pair. (3b compares the full-prompt run's step dump from the
#      tail run; the --kv run reports "kv: ..." lines, which are recorded.)
param([int]$Gen = 4, [string]$Exe = '', [switch]$Go, [switch]$DataConfirmedFree)
. "$PSScriptRoot\common.ps1"
Initialize-Battery -Go:$Go -DataConfirmedFree:$DataConfirmedFree
$item = '3'
Write-Host (Show-SequencePin)
$exe = Get-EngineExe $Exe
$t8 = Join-Path $script:Work 'bin\test_u8_dtc.exe'; if (-not (Test-Path $t8)) { $t8 = Join-Path $script:Repo 'build\glimmer-live\test_u8_dtc.exe' }   # item 1 rebuilds it from HEAD
$r = Invoke-Proc -Name 'test_u8_dtc-synthetic' -Exe $t8 -ArgString '--synthetic' -Dir (Join-Path $script:Work 'runs\item3\synthetic') -TimeoutMin 30
if ($r.Status -eq 'DRYRUN') { Add-Result $item '3A kernel batch invariance (synthetic)' 'DRYRUN' 'test_u8_dtc --synthetic' }
else { $o = Get-Content $r.Out -Raw; Add-Result $item '3A kernel batch invariance (synthetic)' $(if ($r.Status -eq 'ran' -and $o -notmatch 'FAIL') { 'PASS' } else { 'FAIL' }) "status $($r.Status); $((($o -split "`n") | Select-Object -Last 3) -join ' | ')" }
# 3a
$a = Invoke-Engine -Name 'dtc-nospec' -Extra @('--dtc', '--no-spec') -Exe $exe -Dir (Join-Path $script:Work 'runs\item3\dtc-nospec') -Gen $Gen
$b = Invoke-Engine -Name 'dtc-spec'   -Extra @('--dtc', '--spec', '4')    -Exe $exe -Dir (Join-Path $script:Work 'runs\item3\dtc-spec')   -Gen $Gen
if ($a.Status -eq 'DRYRUN') { Add-Result $item '3a --no-spec vs --spec (verify batches)' 'DRYRUN' 'two engine runs' }
elseif ($a.Status -ne 'ran' -or $b.Status -ne 'ran') { Add-Result $item '3a --no-spec vs --spec (verify batches)' 'SKIPPED' "status $($a.Status) / $($b.Status) $($a.Why) $($b.Why)" }
else { Add-Result $item '3a --no-spec vs --spec (verify batches)' $(if ($a.PrefillHash -eq $b.PrefillHash -and $a.StepsHash -eq $b.StepsHash) { 'PASS' } else { 'FAIL' }) "prefill $($a.PrefillHash) vs $($b.PrefillHash); steps $($a.StepsHash) vs $($b.StepsHash)" }
# 3b
$idArr = $script:Ids.Split(','); $head = ($idArr[0..29]) -join ','   # not $ids: PowerShell names are case-insensitive and would overwrite $script:Ids
$kv = Join-Path $script:Work 'runs\item3\kv-split.kv'
if (-not $script:DryRun) { Remove-Item $kv -ErrorAction SilentlyContinue }
$f = Invoke-Engine -Name 'dtc-full' -Extra @('--dtc', '--no-spec') -Exe $exe -Dir (Join-Path $script:Work 'runs\item3\dtc-full') -Gen $Gen
$h = Invoke-Engine -Name 'dtc-head30' -Extra @('--dtc', '--no-spec', '--kv', $kv) -Exe $exe -Dir (Join-Path $script:Work 'runs\item3\dtc-head30') -Gen 0 -IdList $head -NoDumps
$t = Invoke-Engine -Name 'dtc-tail9' -Extra @('--dtc', '--no-spec', '--kv', $kv) -Exe $exe -Dir (Join-Path $script:Work 'runs\item3\dtc-tail9') -Gen $Gen
if ($f.Status -eq 'DRYRUN') { Add-Result $item '3b one prefill vs 30+9 prefill (--kv)' 'DRYRUN' 'three engine runs' }
elseif (@($f.Status, $h.Status, $t.Status) -ne 'ran') { Add-Result $item '3b one prefill vs 30+9 prefill (--kv)' 'SKIPPED' "status $($f.Status)/$($h.Status)/$($t.Status)" }
else {
    $reused = (Select-String -Path $t.Out -Pattern '^kv:' | ForEach-Object Line) -join ' | '
    Add-Result $item '3b one prefill vs 30+9 prefill (--kv)' $(if ($f.StepsHash -eq $t.StepsHash -and $f.PrefillHash -eq $t.PrefillHash) { 'PASS' } else { 'FAIL' }) "full steps $($f.StepsHash) vs split $($t.StepsHash); prefill $($f.PrefillHash) vs $($t.PrefillHash); $reused"
}
