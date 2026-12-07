# 04-thread-invariance.ps1 - battery item 4: output hash identical at 1, 4, 8 and 12 threads.
#   Kernel level is already in item 1 (test_u8_dtc gate 4 hashes at 1/4/8/12 threads, u_dtc_sgn rows split with no shared writes).
#   Engine level here: the G01 run under --dtc (and, with -AlsoNoDtc, under --no-dtc as the regression twin) at each thread
#   count, same --gen; PASS = one prefill hash and one steps hash across all four.
#   Note: 1 thread is slow (estimate ~6x the 8-thread time), so the default is --gen 4 for this item only.
param([int[]]$ThreadCounts = @(1, 4, 8, 12), [int]$Gen = 4, [switch]$AlsoNoDtc, [string]$Exe = '', [switch]$Go, [switch]$DataConfirmedFree)
. "$PSScriptRoot\common.ps1"
Initialize-Battery -Go:$Go -DataConfirmedFree:$DataConfirmedFree
$item = '4'
Write-Host (Show-SequencePin)
$exe = Get-EngineExe $Exe
$modes = @('dtc'); if ($AlsoNoDtc) { $modes += 'no-dtc' }
foreach ($m in $modes) {
    $res = @()
    foreach ($n in $ThreadCounts) { $res += Invoke-Engine -Name "$m-t$n" -Extra @("--$m", '--no-spec') -Exe $exe -Dir (Join-Path $script:Work "runs\item4\$m-t$n") -Threads $n -Gen $Gen -TimeoutMin 120 }
    if ($res[0].Status -eq 'DRYRUN') { Add-Result $item "threads $($ThreadCounts -join '/') under --$m" 'DRYRUN' "$($ThreadCounts.Count) engine runs"; continue }
    if (@($res | Where-Object { $_.Status -ne 'ran' }).Count) { Add-Result $item "threads under --$m" 'SKIPPED' (($res | ForEach-Object { "$($_.Name):$($_.Status)" }) -join ' '); continue }
    $ph = @($res | ForEach-Object PrefillHash | Select-Object -Unique); $sh = @($res | ForEach-Object StepsHash | Select-Object -Unique)
    Add-Result $item "threads $($ThreadCounts -join '/') under --$m" $(if ($ph.Count -eq 1 -and $sh.Count -eq 1) { 'PASS' } else { 'FAIL' }) (($res | ForEach-Object { "t$($_.Name -replace '.*-t','')=$($_.StepsHash)" }) -join ' ')
}
