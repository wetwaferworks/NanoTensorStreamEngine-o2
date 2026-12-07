# 04-thread-invariance.ps1 - battery item 4: CPU output identical at 1, 4, 8 and 12 threads (--no-gpu, --no-spec, G01, --gen 16).
#   Both modes: --dtc (Lane 1, the U8 default since bfb0ed7) and --no-dtc (fused). PASS = one prefill and one steps hash across
#   all thread counts AND equal to the expected hashes in expected-hashes.ps1 (Lane1* for dtc, Anchor* for no-dtc).
#   Kernel-level thread checks live in item 1 (test_u8_dtc). Item 6 reuses these CPU runs as its reference.
param([int[]]$ThreadCounts = @(1, 4, 8, 12), [int]$Gen = 16, [string[]]$Modes = @('dtc', 'no-dtc'), [string]$Exe = '', [switch]$Go, [switch]$DataConfirmedFree)
. "$PSScriptRoot\common.ps1"
Initialize-Battery -Go:$Go -DataConfirmedFree:$DataConfirmedFree
$item = '4'
$exe = Get-EngineExe $Exe
foreach ($m in $Modes) {
    $ep = if ($m -eq 'dtc') { $script:Lane1Prefill } else { $script:AnchorPrefill }
    $es = if ($m -eq 'dtc') { $script:Lane1Steps } else { $script:AnchorSteps }
    $res = @()
    foreach ($n in $ThreadCounts) { $res += Invoke-Engine -Name "cpu-$m-t$n" -Extra @('--no-gpu', "--$m", '--no-spec') -Exe $exe -Dir (Join-Path $script:Work "runs\item4\$m-t$n") -Threads $n -Gen $Gen -TimeoutMin 150 }
    if ($res[0].Status -eq 'DRYRUN') { Add-Result $item "CPU threads $($ThreadCounts -join '/') --$m" 'DRYRUN' "$($ThreadCounts.Count) runs, expect $ep / $es"; continue }
    foreach ($r in $res) {
        $ok = ($r.Status -eq 'ran' -and $r.PrefillHash -eq $ep -and $r.StepsHash -eq $es)
        Add-Result $item "CPU --$m $($r.Name)" $(if ($r.Status -ne 'ran') { 'SKIPPED' } elseif ($ok) { 'PASS' } else { 'FAIL' }) "prefill $($r.PrefillHash) (expect $ep) steps $($r.StepsHash) (expect $es) ids [$($r.GenIds)] wall $($r.Wall)s (not a measurement) $($r.Why)"
    }
    $ran = @($res | Where-Object { $_.Status -eq 'ran' })
    $ph = @($ran | ForEach-Object PrefillHash | Select-Object -Unique); $sh = @($ran | ForEach-Object StepsHash | Select-Object -Unique)
    $st = if ($ran.Count -ne $res.Count) { 'SKIPPED' } elseif ($ph.Count -eq 1 -and $sh.Count -eq 1) { 'PASS' } else { 'FAIL' }
    Add-Result $item "CPU threads $($ThreadCounts -join '/') --$m one hash" $st (($res | ForEach-Object { "$($_.Name)=$($_.PrefillHash)/$($_.StepsHash)" }) -join ' ')
}