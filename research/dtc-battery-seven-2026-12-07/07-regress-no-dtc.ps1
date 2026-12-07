# 07-regress-no-dtc.ps1 - regression: --no-dtc must still reproduce the old hashes (Cortana's rule: Lane 1 moves the hash,
# the old path stays reachable and unchanged). Anchors: runs-2026-12-06\bitid\summary.txt, the CPU run before any DTC lane
# (G01 prompt, U8, 8 threads, fused AVX2, --gen 16): prefill 0D8200663606D3F8, steps E496442B417193DD.
#   7a  --no-dtc (CPU, same arguments as the anchor run) must equal the anchors.
#   7b  with -BaselineExe (an older build, e.g. from commit 46a2cae, which has the anchor behaviour) the anchors are
#       re-derived on this machine first, in case the anchor run's exact arguments are not what 7a used.
#   7c  informational: --dtc differs from --no-dtc (expected: Lane 1 moves the hash) and --no-fused is recorded as a second reference.
# If 7a FAILS but 7b with a baseline exe PASSES, the arguments differ from the anchor run; if both fail, the old path moved.
param([string]$Exe = '', [string]$BaselineExe = '', [switch]$IncludeFusedOff, [int]$Gen = 16, [switch]$Go, [switch]$DataConfirmedFree)
. "$PSScriptRoot\common.ps1"
Initialize-Battery -Go:$Go -DataConfirmedFree:$DataConfirmedFree
$item = '7'
Write-Host (Show-SequencePin)
$exe = Get-EngineExe $Exe
$anchorP = $script:AnchorPrefill; $anchorS = $script:AnchorSteps
if ($BaselineExe) {
    $b = Invoke-Engine -Name 'baseline-build' -Extra @('--no-gpu', '--no-spec') -Exe $BaselineExe -Dir (Join-Path $script:Work 'runs\item7\baseline') -Gen $Gen
    if ($b.Status -eq 'ran') { $anchorP = $b.PrefillHash; $anchorS = $b.StepsHash; Add-Result $item '7b anchors re-derived with the baseline build' 'MEASURED' "prefill $anchorP steps $anchorS (recorded anchors: $($script:AnchorPrefill) $($script:AnchorSteps))" }
    elseif ($b.Status -eq 'DRYRUN') { Add-Result $item '7b anchors from the baseline build' 'DRYRUN' 'one engine run' }
}
$n = Invoke-Engine -Name 'no-dtc' -Extra @('--no-gpu', '--no-dtc', '--no-spec') -Exe $exe -Dir (Join-Path $script:Work 'runs\item7\no-dtc') -Gen $Gen
if ($n.Status -eq 'DRYRUN') { Add-Result $item '7a --no-dtc equals the old hashes' 'DRYRUN' "anchors $anchorP / $anchorS" }
elseif ($n.Status -ne 'ran') { Add-Result $item '7a --no-dtc equals the old hashes' 'SKIPPED' "status $($n.Status) $($n.Why)" }
else { Add-Result $item '7a --no-dtc equals the old hashes' $(if ($n.PrefillHash -eq $anchorP -and $n.StepsHash -eq $anchorS) { 'PASS' } else { 'FAIL' }) "prefill $($n.PrefillHash) (anchor $anchorP), steps $($n.StepsHash) (anchor $anchorS)" }
$d = Invoke-Engine -Name 'dtc' -Extra @('--no-gpu', '--dtc', '--no-spec') -Exe $exe -Dir (Join-Path $script:Work 'runs\item7\dtc') -Gen $Gen
if ($d.Status -eq 'ran' -and $n.Status -eq 'ran') { Add-Result $item '7c --dtc vs --no-dtc (expected to differ)' 'INFO' "dtc steps $($d.StepsHash) vs no-dtc $($n.StepsHash); same generated ids: $($d.GenIds -eq $n.GenIds)" }
if ($IncludeFusedOff) {
    $o = Invoke-Engine -Name 'no-fused' -Extra @('--no-gpu', '--no-fused', '--no-dtc', '--no-spec') -Exe $exe -Dir (Join-Path $script:Work 'runs\item7\no-fused') -Gen $Gen
    if ($o.Status -eq 'ran') { Add-Result $item '7c --no-fused (per-weight decode, dot4) reference hash' 'INFO' "prefill $($o.PrefillHash) steps $($o.StepsHash)" }
}
