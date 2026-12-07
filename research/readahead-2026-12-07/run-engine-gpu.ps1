# run-engine-gpu.ps1 - end-to-end read-ahead check and the Vulkan 6c canary check on a scratch
# engine build (Cortana's engine + read-ahead + a one-line --gpu-stream-canary fix, built outside
# the tree). Runs after run-ra-gpu.ps1 releases the marker. No timing. Seven, 2026-12-07.
param([string]$Only = '', [string]$Exe = 'D:\scratch\ntse-o2-2026-12-05\build\glimmer-live\eng-seven-ra-945fc3a.exe')
$root = "D:\scratch\ntse-o2-2026-12-05"; $res = "$root\research\readahead-2026-12-07"
. "$root\research\dtc-battery-seven-2026-12-07\common.ps1"
Initialize-Battery -Go -DataConfirmedFree   # GPU cleared for this run by JD/Cortana/Keyes (2026-12-07 08:54 ET)
$st = "$res\run-status.txt"
while (-not (Select-String -Path $st -Pattern 'marker released|GAVE UP' -Quiet)) { Start-Sleep 10 }
if (Select-String -Path $st -Pattern 'GAVE UP' -Quiet) { exit 3 }
$w = "$res\engine-runs"; New-Item -ItemType Directory -Force $w | Out-Null
$out = "$res\engine-results$(if ($Only) { "-rerun-$Only" }).txt"
"engine runs start $(Get-Date -Format 'HH:mm:ss') ET, exe sha256 $((Get-FileHash $Exe).Hash.Substring(0,16))" | Set-Content $out
$L1P = '6153BDB1CD7510C5'; $L1S = '6144C71A7582F2AE'
$runs = @(
    @{ N = 'default';        X = @('--no-spec'); P = $L1P; S = $L1S; Need = @('gpu-stream: trying CUDA', 'DTC Lane 1 on the GPU (self-test passed)') },
    @{ N = 'default-no-ra';  X = @('--no-readahead', '--no-spec'); P = $L1P; S = $L1S; Need = @('gpu-stream: trying CUDA') },
    @{ N = 'cuda-dtc-ra';    X = @('--gpu-stream', '--gpu-stream-backend', 'cuda', '--dtc', '--no-spec'); P = $L1P; S = $L1S; Need = @() },
    @{ N = 'vk-dtc-ra';      X = @('--gpu-stream', '--gpu-stream-backend', 'vk', '--dtc', '--no-spec'); P = $L1P; S = $L1S; Need = @() },
    @{ N = 'vk-dtc-no-ra';   X = @('--gpu-stream', '--gpu-stream-backend', 'vk', '--dtc', '--no-readahead', '--no-spec'); P = $L1P; S = $L1S; Need = @() },
    @{ N = 'vk-canary';      X = @('--gpu-stream', '--gpu-stream-backend', 'vk', '--gpu-stream-canary', '--no-dtc', '--no-spec'); P = '931F98C74A1F299D'; S = '56FA30D79DFF3C08'; Need = @('Vulkan not used') }
)
foreach ($r in $runs) {
    if ($Only -and $r.N -ne $Only) { continue }
    $x = Invoke-Engine -Name $r.N -Extra $r.X -Exe $Exe -Dir "$w\$($r.N)" -Threads 8 -Gen 8 -TimeoutMin 60
    $o = ((Get-Content $x.Out -Raw -ErrorAction SilentlyContinue) + (Get-Content $x.Err -Raw -ErrorAction SilentlyContinue)); if ($null -eq $o) { $o = '' }
    $gs = ([regex]::Matches($o, 'gpu-stream[^\r\n]*') | ForEach-Object { $_.Value } | Select-Object -First 4) -join ' | '
    $miss = @($r.Need | Where-Object { $o -notmatch [regex]::Escape($_) }); $ok = ($x.PrefillHash -eq $r.P) -and ($x.StepsHash -eq $r.S) -and ($miss.Count -eq 0)
    "{0}: status {1} exit {2}, prefill {3} steps {4} (expected {5} / {6}) -> {7}; missing log lines: {8}; {9}" -f $r.N, $x.Status, $x.Exit, $x.PrefillHash, $x.StepsHash, $r.P, $r.S, $(if ($ok) { 'PASS' } else { 'FAIL' }), ($miss -join ' | '), $gs | Add-Content $out
    if ($x.Status -eq 'ABORTED_GAME') { break }
}
"engine runs done $(Get-Date -Format 'HH:mm:ss') ET" | Add-Content $out
