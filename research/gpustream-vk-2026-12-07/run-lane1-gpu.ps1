# run-lane1-gpu.ps1 - Vulkan Lane 1 correctness runs (no timing). Waits for any
# other D:\scratch\GPU-BUSY* file, holds GPU-BUSY-seven.txt while running,
# BelowNormal. Usage: run-lane1-gpu.ps1 vk|vk2|cuda|cross  Seven.
param([string]$Which = 'vk')
$root = "D:\scratch\ntse-o2-2026-12-05"; $out = "$root\build\gpustream-vk"; $res = "$root\research\gpustream-vk-2026-12-07"
$pack = "C:\models-fast\glimmer30b-u8.nq2"
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
while (@(Get-ChildItem D:\scratch\GPU-BUSY* -ErrorAction SilentlyContinue | Where-Object { $_.Name -ne 'GPU-BUSY-seven.txt' }).Count -gt 0) { Start-Sleep 20 }
$busy = "D:\scratch\GPU-BUSY-seven.txt"
"Seven: Vulkan Lane 1 correctness run ($Which), started $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ET, pid $PID" | Set-Content $busy
try {
    if ($Which -eq 'vk') { $exe = "$out\test_glimmer_stream_vk.exe"; $args2 = "$pack 2600 1000"; $log = "$res\test-run-lane1.txt" }
    elseif ($Which -eq 'vk2') { $exe = "$out\test_glimmer_stream_vk.exe"; $args2 = "$pack 2600 1000"; $log = "$res\test-run-lane1-after-review.txt" }
    elseif ($Which -eq 'cuda') { $env:GS_SLOT_CASES = '0'; $exe = "$root\build\gpustream\test_glimmer_stream.exe"; $args2 = "$pack 2600 40"; $log = "$res\test-run-cuda-after-review.txt" }
    else { $exe = "$out\test_gs_cross_vk.exe"; $args2 = "$pack 900 200"; $log = "$res\test-run-cross.txt" }
    $t0 = Get-Date
    $p = Start-Process -FilePath $exe -ArgumentList $args2 -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru -WindowStyle Hidden
    $null = $p.Handle   # keeps the exit code readable
    $p.PriorityClass = 'BelowNormal'
    $p.WaitForExit()
    "# exit $($p.ExitCode), $([int]((Get-Date) - $t0).TotalSeconds) s, BelowNormal, $(Get-Date -Format 'yyyy-MM-dd HH:mm') ET" | Add-Content $log
} finally { Remove-Item $busy -ErrorAction SilentlyContinue }