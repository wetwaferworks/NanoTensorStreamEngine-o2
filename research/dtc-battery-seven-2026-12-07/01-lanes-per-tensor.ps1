# 01-lanes-per-tensor.ps1 - battery item 1: per tensor, each lane within 1e-6 relative L2 of an fp64 reference
# on the real Glimmer packs, and agreeing with u_dtc_sgn.
#   A. u_dtc_sgn (Elfie's production lanes + parity harness; reused as is): lanes "full" and "sgn", vs fp64 and vs
#      the dense fp32 control, B=3/B=2 vs B=1 bit-identical. Per tensor PASS means all of that.
#   B. test_u8_dtc (Cortana's engine-lane gate on u8_dtc.h, U8 only; reused as is): Lane 1 as the engine runs it
#      vs fp64 and vs u_dtc_sgn's full lane (1e-6, not bit-equal: the engine lane is 8-lane, u_dtc_sgn's is one chain),
#      plus its own gates 3 and 4 (batch, 1/4/8/12 threads).
# Default is a stride sample of the 418 tensors (shapes repeat per layer); -Full sweeps every tensor (hours).
param([int[]]$Widths = @(8, 6, 4), [int]$Stride = 11, [switch]$Full, [int[]]$Tensors, [int]$Threads = 4,
      [bool]$Rebuild = $true, [switch]$Go, [switch]$DataConfirmedFree)
. "$PSScriptRoot\common.ps1"
Initialize-Battery -Go:$Go -DataConfirmedFree:$DataConfirmedFree
$item = '1'
Write-Host (Show-SequencePin)
$idx = if ($Tensors) { $Tensors } else { @(0..417 | Where-Object { $_ % $Stride -eq 0 }) + 417 | Select-Object -Unique }
$sgn = Join-Path $script:Repo 'build\plusone\u_dtc_sgn.exe'
$t8  = Join-Path $script:Repo 'build\glimmer-live\test_u8_dtc.exe'
if ($Rebuild) {   # out-of-tree rebuilds with the repo's own flags (plusone Makefile FLAGS; test_u8_dtc header)
    $sgn = Build-Tool -Source 'plusone\u_dtc_sgn.c' -OutName 'u_dtc_sgn.exe' -Flags @('-O2','-std=gnu11','-ffp-contract=off','-D_FILE_OFFSET_BITS=64','-I','plusone')
    $t8  = Build-Tool -Source 'test_u8_dtc.c' -OutName 'test_u8_dtc.exe' -Flags @('-O3','-march=native','-ffp-contract=off','-std=gnu11','-I','.','-I','plusone')
}
function Parse-Sgn([string]$text) {
    $res = [regex]::Match($text, 'RESULT U(\d+): (\d+)/(\d+) PASS')
    $lanes = [regex]::Matches($text, 'lane (full|sgn)\s+\(\d+ entries\): worst rel L2 vs fp64 ([\d.e+-]+), vs dense ([\d.e+-]+), output hash ([0-9a-f]{16})')
    [pscustomobject]@{ Ok = $res.Success; Pass = if ($res.Success) { [int]$res.Groups[2].Value } else { 0 }; Run = if ($res.Success) { [int]$res.Groups[3].Value } else { 0 }
                       Lanes = ($lanes | ForEach-Object { '{0}: fp64 {1} dense {2}' -f $_.Groups[1].Value, $_.Groups[2].Value, $_.Groups[3].Value }) -join '; '
                       Worst = ($lanes | ForEach-Object { [math]::Max([double]$_.Groups[2].Value, [double]$_.Groups[3].Value) } | Measure-Object -Maximum).Maximum }
}
foreach ($w in $Widths) {
    # A. u_dtc_sgn
    $pass = 0; $run = 0; $worst = 0; $bad = @(); $skipped = $false
    $list = if ($Full) { @(-1) } else { $idx }
    foreach ($i in $list) {
        $a = "--pack $($script:Pack[$w]) --threads $Threads" + $(if ($i -ge 0) { " --tensor $i" } else { '' })
        $r = Invoke-Proc -Name "u_dtc_sgn-U$w-t$i" -Exe $sgn -ArgString $a -Dir (Join-Path $script:Work "runs\item1\sgn-U$w-t$i") -TimeoutMin 600
        if ($r.Status -eq 'DRYRUN') { $skipped = $true; continue }
        if ($r.Status -eq 'SKIPPED') { Add-Result $item "u_dtc_sgn U$w" 'SKIPPED' $r.Why; $skipped = $true; break }
        $p = Parse-Sgn (Get-Content $r.Out -Raw)
        $pass += $p.Pass; $run += $p.Run; if ($p.Worst -gt $worst) { $worst = $p.Worst }
        if (-not $p.Ok -or $p.Pass -ne $p.Run -or $r.Status -ne 'ran') { $bad += $i }
    }
    if (-not $skipped) {
        $st = if ($run -gt 0 -and $bad.Count -eq 0 -and $worst -le 1e-6) { 'PASS' } else { 'FAIL' }
        Add-Result $item "u_dtc_sgn U$w lanes full+sgn vs fp64/dense" $st "$pass/$run tensors PASS, worst rel L2 $worst, bad idx: $($bad -join ',')"
    } elseif ($script:DryRun) { Add-Result $item "u_dtc_sgn U$w lanes full+sgn vs fp64/dense" 'DRYRUN' "$($list.Count) invocation(s)" }
}
# B. the engine lane (U8 only: u8t_ok needs bits == 8)
if ($Widths -contains 8) {
    $pass = 0; $run = 0; $bad = @(); $hashes = @{}; $skipped = $false
    $list = if ($Full) { @(-1) } else { $idx }
    foreach ($i in $list) {
        $a = "--pack $($script:Pack[8])" + $(if ($i -ge 0) { " --tensor $i" } else { '' })
        $r = Invoke-Proc -Name "test_u8_dtc-t$i" -Exe $t8 -ArgString $a -Dir (Join-Path $script:Work "runs\item1\u8dtc-t$i") -TimeoutMin 600
        if ($r.Status -eq 'DRYRUN') { $skipped = $true; continue }
        if ($r.Status -eq 'SKIPPED') { Add-Result $item 'test_u8_dtc U8' 'SKIPPED' $r.Why; $skipped = $true; break }
        $m = [regex]::Match((Get-Content $r.Out -Raw), 'RESULT Lane 1: (\d+)/(\d+) PASS; worst rel L2 vs fp64 ([\d.e+-]+), vs u_dtc_sgn full ([\d.e+-]+); hash at 1/4/8/12 threads (\w+) (\w+) (\w+) (\w+)')
        if (-not $m.Success) { $bad += $i; continue }
        $pass += [int]$m.Groups[1].Value; $run += [int]$m.Groups[2].Value
        $same = ($m.Groups[5].Value -eq $m.Groups[6].Value) -and ($m.Groups[6].Value -eq $m.Groups[7].Value) -and ($m.Groups[7].Value -eq $m.Groups[8].Value)
        if ($m.Groups[1].Value -ne $m.Groups[2].Value -or -not $same -or [double]$m.Groups[3].Value -gt 1e-6 -or [double]$m.Groups[4].Value -gt 1e-6) { $bad += $i }
    }
    if (-not $skipped) { Add-Result $item 'engine Lane 1 (test_u8_dtc) vs fp64 and vs u_dtc_sgn full' $(if ($run -gt 0 -and $bad.Count -eq 0) { 'PASS' } else { 'FAIL' }) "$pass/$run tensors PASS (also gate 4 at 1/4/8/12 threads), bad idx: $($bad -join ',')" }
    elseif ($script:DryRun) { Add-Result $item 'engine Lane 1 (test_u8_dtc) vs fp64 and vs u_dtc_sgn full' 'DRYRUN' "$($list.Count) invocation(s)" }
}
Add-Result $item 'engine Lane 1 U6/U4' 'PENDING' 'Cortana Lane 1 (u8_dtc.h) is U8 only (u8t_ok: bits == 8); the Lane 1 packs for U6/U4 exist only in u_dtc_sgn, covered by part A'
