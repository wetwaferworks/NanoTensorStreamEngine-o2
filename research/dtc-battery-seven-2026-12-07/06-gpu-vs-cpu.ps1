# 06-gpu-vs-cpu.ps1 - battery item 6 (Seven's): the GPU path (--gpu-stream, commit b50649d, accel/src/glimmer_stream.c)
# against the CPU path, bit for bit, with --dump-steps (and --dump-logits) compared by compare-dumps.ps1 (reused).
# SUMMATION ORDER FINDING (details in SUMMATION-ORDER.md): k_u8dot_h / k_u8dot_hv, the current CPU reference (uf_dot, u8d_dot,
# i.e. --no-dtc) all do per-group-then-scale: 8 lanes, part[j] = fma(level, x, part[j]) over a 128 group, then
# acc[j] = fma(sd, part[j], acc[j]), then the tree ((0+4)+(2+6))+((1+5)+(3+7)). Lane 1 (u8_dtc.h) keeps that structure and
# replaces the fma with a rounded product and a plain add, so it differs in the last bits. The GPU kernels match --no-dtc, NOT Lane 1.
#   6a  GPU --gpu-stream --no-dtc  vs  CPU --no-gpu --no-dtc          expected MATCH (regression of b50649d vs the old path)
#   6b  GPU --gpu-stream --dtc     vs  CPU --no-gpu --dtc             PENDING until a GPU Lane 1 kernel lands (-GpuLane1Flag).
#       Today --gpu-stream takes the U8 matvecs before the DTC table path in gemm_multi_next, so --dtc --gpu-stream mixes GPU
#       old-path sums with CPU Lane 1 sums elsewhere; -IncludeExpectedDiffer runs it to record that, as an EXPECTED-DIFFER.
#   6c  -Canary: --gpu-stream-canary (swapped final tree) must DIFFER from the CPU run: proves the comparison can fail.
#   6s  -SelfTest: test_glimmer_stream.exe on the U8 pack (self-test, fuzz, canary; GPU, a few minutes, estimate).
param([string]$GpuLane1Flag = '', [switch]$IncludeExpectedDiffer, [switch]$Canary, [switch]$SelfTest, [int]$Gen = 16, [string]$Exe = '',
      [switch]$Go, [switch]$DataConfirmedFree)
. "$PSScriptRoot\common.ps1"
Initialize-Battery -Go:$Go -DataConfirmedFree:$DataConfirmedFree
$item = '6'
Write-Host (Show-SequencePin)
$exe = Get-EngineExe $Exe
function Cmp($x, $y, $case, $expect) {
    if ($x.Status -eq 'DRYRUN') { Add-Result $item $case 'DRYRUN' 'two engine runs, then compare-dumps.ps1'; return }
    if ($x.Status -ne 'ran' -or $y.Status -ne 'ran') { Add-Result $item $case 'SKIPPED' "status $($x.Status)/$($y.Status) $($x.Why) $($y.Why)"; return }
    $s = & $script:CompareDumps -A (Join-Path $x.Dir 'steps.bin') -B (Join-Path $y.Dir 'steps.bin')
    $p = & $script:CompareDumps -A (Join-Path $x.Dir 'prefill.bin') -B (Join-Path $y.Dir 'prefill.bin') -StepBytes 808192
    $got = if ($s -like 'MATCH*' -and $p -like 'MATCH*') { 'MATCH' } else { 'DIFFER' }
    $gp = ((Get-Content (Join-Path $y.Dir 'out.txt') | Select-String -Pattern 'gpu-stream:|gpu:' | ForEach-Object Line) -join ' | ')
    Add-Result $item $case $(if ($got -eq $expect) { 'PASS' } else { 'FAIL' }) "expected $expect, got $got; steps: $s; prefill: $p; $gp"
}
if ($SelfTest) {
    $r = Invoke-Proc -Name 'test_glimmer_stream' -Exe (Join-Path $script:Repo 'build\gpustream\test_glimmer_stream.exe') -ArgString "$($script:Pack[8]) 2600 1000" -Dir (Join-Path $script:Work 'runs\item6\selftest') -TimeoutMin 60
    if ($r.Status -eq 'DRYRUN') { Add-Result $item '6s test_glimmer_stream self-test/fuzz/canary' 'DRYRUN' 'GPU' }
    else { Add-Result $item '6s test_glimmer_stream self-test/fuzz/canary' $(if ($r.Status -eq 'ran') { 'PASS' } else { 'FAIL' }) "status $($r.Status); $((Get-Content $r.Out | Select-Object -Last 2) -join ' | ')" }
}
$cpu = Invoke-Engine -Name 'cpu-no-dtc' -Extra @('--no-gpu', '--no-dtc', '--no-spec') -Exe $exe -Dir (Join-Path $script:Work 'runs\item6\cpu-no-dtc') -Gen $Gen
$gpu = Invoke-Engine -Name 'gpu-no-dtc' -Extra @('--gpu-stream', '--no-dtc', '--no-spec') -Exe $exe -Dir (Join-Path $script:Work 'runs\item6\gpu-no-dtc') -Gen $Gen
Cmp $cpu $gpu '6a GPU --gpu-stream vs CPU, both --no-dtc' 'MATCH'
if ($Canary) {
    $can = Invoke-Engine -Name 'gpu-canary' -Extra @('--gpu-stream', '--gpu-stream-canary', '--no-dtc', '--no-spec') -Exe $exe -Dir (Join-Path $script:Work 'runs\item6\gpu-canary') -Gen $Gen
    Cmp $cpu $can '6c canary tree must DIFFER from CPU' 'DIFFER'
}
if ($GpuLane1Flag -or $IncludeExpectedDiffer) {
    $cl = Invoke-Engine -Name 'cpu-dtc' -Extra @('--no-gpu', '--dtc', '--no-spec') -Exe $exe -Dir (Join-Path $script:Work 'runs\item6\cpu-dtc') -Gen $Gen
    $gx = @('--gpu-stream', '--dtc', '--no-spec'); if ($GpuLane1Flag) { $gx += $GpuLane1Flag }
    $gl = Invoke-Engine -Name 'gpu-dtc' -Extra $gx -Exe $exe -Dir (Join-Path $script:Work 'runs\item6\gpu-dtc') -Gen $Gen
    Cmp $cl $gl '6b GPU vs CPU Lane 1 (--dtc)' $(if ($GpuLane1Flag) { 'MATCH' } else { 'DIFFER' })
}
else { Add-Result $item '6b GPU vs CPU Lane 1 (--dtc)' 'PENDING' 'needs a GPU Lane 1 kernel (see GPU-LANE1-DESIGN.md) and a way to select it (-GpuLane1Flag); b50649d implements the fma path only' }
