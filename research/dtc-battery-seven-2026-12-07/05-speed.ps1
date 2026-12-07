# 05-speed.ps1 - battery item 5: prefill s/position and decode s/token, before and after, warm and cold, U8 first then U6, U4.
#   before = --no-dtc (the fused path; its hash is the old one), after = --dtc (Lane 1). -IncludeOriginal adds --no-fused
#   (the original decode-then-dot path) as an older reference. Same machine, same G01 prompt, 8 threads, --gen 16 (stops at eot).
#   Cold = the pack is pushed out of the file cache first (an unrelated 33 GB file is read once, read-only), then the run.
#   Warm = the immediately following run of the same case. The engine reads the pack with unbuffered direct reads, so the
#   cold/warm gap here comes mostly from the RAM tier and mirror, not the file cache; both are reported anyway.
#   The numbers JD's bar is measured against: decode seconds per generated token (cadence target: a word about every 10 s).
#   Timing runs: do not -Go before Mr Data's timing block is over (starts at midnight ET) and he has said the machine is free.
#   Engine Lane 1 is U8 only, so at U6/U4 "after" runs the unchanged path; the table says so.
param([int[]]$Widths = @(8), [string[]]$Variants = @('no-dtc', 'dtc'), [switch]$IncludeOriginal, [int]$Gen = 16, [int]$Threads = 8,
      [switch]$IncludeGpuStream, [string]$Exe = '', [switch]$Go, [switch]$DataConfirmedFree)
. "$PSScriptRoot\common.ps1"
Initialize-Battery -Go:$Go -DataConfirmedFree:$DataConfirmedFree
$item = '5'
Write-Host (Show-SequencePin)
$exe = Get-EngineExe $Exe
$vars = [ordered]@{}
foreach ($v in $Variants) { $vars[$v] = @("--$v", '--no-spec') }
if ($IncludeOriginal) { $vars['no-fused'] = @('--no-fused', '--no-dtc', '--no-spec') }
if ($IncludeGpuStream) { $vars['gpu-stream-no-dtc'] = @('--gpu-stream', '--no-dtc', '--no-spec') }
$rows = @()
foreach ($w in $Widths) {
    foreach ($k in $vars.Keys) {
        foreach ($temp in 'cold', 'warm') {
            if ($temp -eq 'cold') { Clear-FileCache }
            $r = Invoke-Engine -Name "U$w-$k-$temp" -Extra $vars[$k] -Exe $exe -Dir (Join-Path $script:Work "runs\item5\U$w-$k-$temp") -Width $w -Gen $Gen -Threads $Threads -TimeoutMin 120
            if ($r.Status -eq 'DRYRUN') { continue }
            $ppos = if ($r.PSObject.Properties['PrefillS'] -and $r.PrefillPos) { [math]::Round($r.PrefillS / $r.PrefillPos, 3) } else { $null }
            $rows += [pscustomobject]@{ Width = "U$w"; Variant = $k; Temp = $temp; Status = $r.Status; PrefillSPerPos = $ppos; DecodeSPerTok = $(if ($r.PSObject.Properties['SPerTok']) { $r.SPerTok } else { $null }); Tokens = $(if ($r.PSObject.Properties['DecodeTok']) { $r.DecodeTok } else { $null }); Wall = $r.Wall; Steps = $r.StepsHash }
        }
    }
}
if ($script:DryRun) { Add-Result $item 'speed table' 'DRYRUN' "$($Widths.Count * $vars.Count * 2) engine runs (cold+warm per variant per width)"; return }
$rows | Format-Table -AutoSize | Out-String -Width 200 | Tee-Object (Join-Path $script:Work 'item5-speed-table.txt') | Write-Host
foreach ($w in $Widths) {
    foreach ($temp in 'cold', 'warm') {
        $b = $rows | Where-Object { $_.Width -eq "U$w" -and $_.Variant -eq 'no-dtc' -and $_.Temp -eq $temp } | Select-Object -First 1
        $a = $rows | Where-Object { $_.Width -eq "U$w" -and $_.Variant -eq 'dtc' -and $_.Temp -eq $temp } | Select-Object -First 1
        if ($b -and $a -and $b.DecodeSPerTok -and $a.DecodeSPerTok) {
            Add-Result $item "U$w $temp decode s/token before -> after" 'MEASURED' ("{0} -> {1} ({2:N2}x); prefill s/pos {3} -> {4}; steps hash before {5} after {6}{7}" -f $b.DecodeSPerTok, $a.DecodeSPerTok, ($b.DecodeSPerTok / $a.DecodeSPerTok), $b.PrefillSPerPos, $a.PrefillSPerPos, $b.Steps, $a.Steps, $(if ($w -ne 8) { ' (U8-only lane: unchanged path)' } else { '' }))
        } else { Add-Result $item "U$w $temp" 'SKIPPED' 'a run did not finish; see the table' }
    }
}
