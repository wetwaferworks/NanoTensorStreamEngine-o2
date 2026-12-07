# 07-regress-no-dtc.ps1 - regression: --no-dtc must still reproduce the CPU anchors in expected-hashes.ps1
# (Cortana's rule: Lane 1 moves the hash, the old path stays reachable and unchanged).
# Pre-change anchors (bitid/cpu, 2026-12-06 8:06 PM ET, before -ffp-contract=off): 0D8200663606D3F8 / E496442B417193DD.
# Post-change anchors (the ones 7a scores against) are TBD until captured from the new build. Do not guess.
#   7a  --no-dtc (CPU, same arguments as the anchor run) must equal AnchorPrefill / AnchorSteps.
#       If those are still TBD, the run is recorded as MEASURED/PENDING and is not scored PASS/FAIL.
#   7b  with -BaselineExe the anchors are re-derived on this machine first (use this to capture the post-change hashes).
#   7c  informational: --dtc differs from --no-dtc (expected: Lane 1 moves the hash) and --no-fused is recorded as a second reference.
# If 7a FAILS but 7b with a baseline exe PASSES, the arguments differ from the anchor run; if both fail, the old path moved.
param([string]$Exe = '', [string]$BaselineExe = '', [switch]$IncludeFusedOff, [int]$Gen = 16, [switch]$Go, [switch]$DataConfirmedFree)
. "$PSScriptRoot\common.ps1"
Initialize-Battery -Go:$Go -DataConfirmedFree:$DataConfirmedFree
$item = '7'
Write-Host (Show-SequencePin)
$exe = Get-EngineExe $Exe
$anchorP = $script:AnchorPrefill; $anchorS = $script:AnchorSteps
$anchorsReady = Test-PostChangeAnchorsReady
if ($BaselineExe) {
    $b = Invoke-Engine -Name 'baseline-build' -Extra @('--no-gpu', '--no-spec') -Exe $BaselineExe -Dir (Join-Path $script:Work 'runs\item7\baseline') -Gen $Gen
    if ($b.Status -eq 'ran') {
        $anchorP = $b.PrefillHash; $anchorS = $b.StepsHash; $anchorsReady = $true
        Add-Result $item '7b anchors re-derived with the baseline build' 'MEASURED' "prefill $anchorP steps $anchorS (file anchors: $($script:AnchorPrefill) $($script:AnchorSteps); pre-change $($script:AnchorPrefillPreFpcOff) $($script:AnchorStepsPreFpcOff))"
    }
    elseif ($b.Status -eq 'DRYRUN') { Add-Result $item '7b anchors from the baseline build' 'DRYRUN' 'one engine run (use this to capture post-change hashes)' }
}
$n = Invoke-Engine -Name 'no-dtc' -Extra @('--no-gpu', '--no-dtc', '--no-spec') -Exe $exe -Dir (Join-Path $script:Work 'runs\item7\no-dtc') -Gen $Gen
$pre = "pre-change $($script:AnchorPrefillPreFpcOff) / $($script:AnchorStepsPreFpcOff)"
if ($n.Status -eq 'DRYRUN') {
    $detail = if ($anchorsReady) { "anchors $anchorP / $anchorS ($pre)" } else { "post-change anchors TBD ($pre); fill expected-hashes.ps1 after the new build is captured" }
    Add-Result $item '7a --no-dtc equals the CPU anchors' 'DRYRUN' $detail
}
elseif ($n.Status -ne 'ran') { Add-Result $item '7a --no-dtc equals the CPU anchors' 'SKIPPED' "status $($n.Status) $($n.Why)" }
elseif (-not $anchorsReady) { Add-Result $item '7a --no-dtc equals the CPU anchors' 'PENDING' "measured prefill $($n.PrefillHash) steps $($n.StepsHash); post-change anchors TBD ($pre). Put the measured values in expected-hashes.ps1; do not guess." }
else { Add-Result $item '7a --no-dtc equals the CPU anchors' $(if ($n.PrefillHash -eq $anchorP -and $n.StepsHash -eq $anchorS) { 'PASS' } else { 'FAIL' }) "prefill $($n.PrefillHash) (anchor $anchorP), steps $($n.StepsHash) (anchor $anchorS); $pre" }
$d = Invoke-Engine -Name 'dtc' -Extra @('--no-gpu', '--dtc', '--no-spec') -Exe $exe -Dir (Join-Path $script:Work 'runs\item7\dtc') -Gen $Gen
if ($d.Status -eq 'ran') { Add-Result $item '7d CPU --dtc equals the Lane 1 expected hashes' $(if ($d.PrefillHash -eq $script:Lane1Prefill -and $d.StepsHash -eq $script:Lane1Steps) { 'PASS' } else { 'FAIL' }) "prefill $($d.PrefillHash) (expect $($script:Lane1Prefill)), steps $($d.StepsHash) (expect $($script:Lane1Steps)), ids $($d.GenIds)" }
if ($d.Status -eq 'ran' -and $n.Status -eq 'ran') { Add-Result $item '7c --dtc vs --no-dtc (expected to differ)' 'INFO' "dtc steps $($d.StepsHash) vs no-dtc $($n.StepsHash); same generated ids: $($d.GenIds -eq $n.GenIds)" }
if ($IncludeFusedOff) {
    $o = Invoke-Engine -Name 'no-fused' -Extra @('--no-gpu', '--no-fused', '--no-dtc', '--no-spec') -Exe $exe -Dir (Join-Path $script:Work 'runs\item7\no-fused') -Gen $Gen
    if ($o.Status -eq 'ran') { Add-Result $item '7c --no-fused (per-weight decode, dot4) reference hash' 'INFO' "prefill $($o.PrefillHash) steps $($o.StepsHash)" }
}
