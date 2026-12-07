# run-all.ps1 - the whole DTC validation battery, one summary table at the end.
#   .\run-all.ps1                                   dry run: prints the plan with estimated runtimes, starts nothing
#   .\run-all.ps1 -Go -DataConfirmedFree            runs the items (BelowNormal, GPU-BUSY marker, waits for others, yields to a game)
#   .\run-all.ps1 -Go -DataConfirmedFree -Items 7,1 only those items, in the order given
# Order (cheapest and most decisive first, timing last): 7 regression, 1 lanes, 3 batch, 4 threads, 2 first-token, 6 GPU, 5 speed.
# Do NOT pass -DataConfirmedFree until Mr Data says the machine is free (correctness to 11:45 PM ET, timing block from midnight ET).
param([int[]]$Items = @(7, 1, 3, 4, 2, 6, 5), [switch]$Go, [switch]$DataConfirmedFree, [string]$Exe = '', [string]$BaselineExe = '', [switch]$Fresh)
. "$PSScriptRoot\common.ps1"
Initialize-Battery -Go:$Go -DataConfirmedFree:$DataConfirmedFree
$csv = Get-ResultsPath
if ($Go -and $Fresh -and (Test-Path $csv)) { Move-Item $csv ($csv -replace '\.csv$', ("-{0}.csv" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))); Initialize-Battery -Go:$Go -DataConfirmedFree:$DataConfirmedFree }
$plan = @(
    [pscustomobject]@{ Item = 1; What = 'per-tensor lanes vs fp64 and u_dtc_sgn (sample of 39 tensors per width)'; EstMin = '30-80 (ESTIMATE; -Full: 2-4 h per width)' }
    [pscustomobject]@{ Item = 2; What = 'first-token 5/5 U4/U6/U8, --no-dtc and --dtc, child-pack suites'; EstMin = '35-70 (ESTIMATE; bf16 reference pass once, 10-25)' }
    [pscustomobject]@{ Item = 3; What = 'batch invariance: kernel synthetic, spec vs no-spec, 30+9 prefill'; EstMin = '10-15 (ESTIMATE)' }
    [pscustomobject]@{ Item = 4; What = 'CPU thread invariance 1/4/8/12, --dtc and --no-dtc, --gen 16, vs expected'; EstMin = '30-50 (ESTIMATE)' }
    [pscustomobject]@{ Item = 5; What = 'speed: U8 no-dtc vs dtc, cold + warm (U6/U4 with -Widths)'; EstMin = '10 (ESTIMATE; U8/U6/U4: ~30)' }
    [pscustomobject]@{ Item = 6; What = 'resident/CUDA/Vulkan x dtc/no-dtc x 1/4/8 vs CPU, SEGA-4 --spec 4, canaries, self-tests'; EstMin = '50-90 (ESTIMATE)' }
    [pscustomobject]@{ Item = 7; What = '--no-dtc reproduces the old hashes'; EstMin = '4-6 (ESTIMATE; measured anchor run was 115 s wall)' }
)
'--- plan ({0}) ---' -f $(if ($Go) { 'RUN' } else { 'DRY RUN' }) | Write-Host
($Items | ForEach-Object { $i = $_; $plan | Where-Object { $_.Item -eq $i } } | Format-Table -AutoSize | Out-String -Width 200) | Write-Host
Write-Host (Show-SequencePin)
$files = @{ 1 = '01-lanes-per-tensor.ps1'; 2 = '02-first-token-5of5.ps1'; 3 = '03-batch-invariance.ps1'; 4 = '04-thread-invariance.ps1'; 5 = '05-speed.ps1'; 6 = '06-gpu-vs-cpu.ps1'; 7 = '07-regress-no-dtc.ps1' }
foreach ($i in $Items) {
    $a = @{}; if ($Go) { $a.Go = $true; $a.DataConfirmedFree = $true }
    if ($Exe -and $i -ne 1) { $a.Exe = $Exe }
    if ($BaselineExe -and $i -eq 7) { $a.BaselineExe = $BaselineExe }
    "=== item $i : $($files[$i]) ===" | Write-Host
    try { & (Join-Path $PSScriptRoot $files[$i]) @a } catch { Add-Result "$i" 'script error' 'FAIL' $_.Exception.Message }
}
Write-Host ''
Write-Host '=== SUMMARY (results.csv) ==='
$rows = Import-Csv $csv
$rows | Sort-Object { [int]$_.item }, time | Format-Table item, case, status, detail -AutoSize -Wrap | Out-String -Width 220 | Write-Host
$g = $rows | Group-Object status | ForEach-Object { '{0}={1}' -f $_.Name, $_.Count }
Write-Host ('totals: ' + ($g -join '  '))
if (-not $Go) { Write-Host 'Dry run only: nothing was started. Add -Go -DataConfirmedFree when Mr Data has freed the machine.' }
if (@($rows | Where-Object { $_.status -eq 'FAIL' }).Count) { exit 1 }

