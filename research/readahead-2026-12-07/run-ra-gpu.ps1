# run-ra-gpu.ps1 - read-ahead correctness runs (no timing). Waits until no other
# D:\scratch\GPU-BUSY* marker exists (gives up at -Deadline), holds GPU-BUSY-seven.txt
# for the whole set, BelowNormal, RAM floor and game check. Seven, 2026-12-07.
param([string]$Deadline = '', [string]$Which = 'all')
$root = "D:\scratch\ntse-o2-2026-12-05"; $res = "$root\research\readahead-2026-12-07"
$packPath = "C:\models-fast\glimmer30b-u8.nq2"
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
. "$root\research\dtc-battery-seven-2026-12-07\common.ps1"
$busy = "D:\scratch\GPU-BUSY-seven.txt"
$st = "$res\run-status.txt"
"waiting for other GPU-BUSY markers since $(Get-Date -Format 'HH:mm:ss') ET" | Set-Content $st
while (@(Get-ChildItem D:\scratch\GPU-BUSY* -ErrorAction SilentlyContinue | Where-Object { $_.Name -ne 'GPU-BUSY-seven.txt' }).Count -gt 0) {
    if ($Deadline -and (Get-Date) -gt [datetime]$Deadline) { "GAVE UP at $(Get-Date -Format 'HH:mm:ss') ET: GPU still held by $((Get-ChildItem D:\scratch\GPU-BUSY*).Name -join ', ')" | Add-Content $st; exit 3 }
    Start-Sleep 15
}
"Seven: read-ahead correctness runs ($Which), started $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ET, pid $PID; deleted when done" | Set-Content $busy
try {
    $jobs = @(
        @{ N = 'cuda-ra';         E = "$root\build\gpustream\test_glimmer_stream.exe";         A = "$packPath 2600"; Env = @{ GS_RA_ONLY = '1' } },
        @{ N = 'cuda-interim-ra'; E = "$root\build\gpustream\test_glimmer_stream_interim.exe"; A = "$packPath 2600"; Env = @{ GS_RA_ONLY = '1' } },
        @{ N = 'vk-ra';           E = "$root\build\gpustream-vk\test_glimmer_stream_vk.exe";   A = "$packPath 2600"; Env = @{ GS_RA_ONLY = '1' } },
        @{ N = 'cuda-full';       E = "$root\build\gpustream\test_glimmer_stream.exe";         A = "$packPath 2600 40"; Env = @{ GS_RA_ONLY = '0'; GS_SLOT_CASES = '0' } },
        @{ N = 'vk-full';         E = "$root\build\gpustream-vk\test_glimmer_stream_vk.exe";   A = "$packPath 2600 1000"; Env = @{ GS_RA_ONLY = '0' } },
        @{ N = 'cross';           E = "$root\build\gpustream-vk\test_gs_cross_vk.exe";         A = "$packPath 900 200"; Env = @{ GS_RA_ONLY = '0' } }
    )
    foreach ($j in $jobs) {
        if ($Which -ne 'all' -and $Which -ne $j.N -and -not ($Which -eq 'ra' -and $j.N -like '*-ra')) { continue }
        foreach ($k in $j.Env.Keys) { Set-Item "env:$k" $j.Env[$k] }
        $log = "$res\test-$($j.N).txt"
        "start $($j.N) $(Get-Date -Format 'HH:mm:ss')" | Add-Content $st
        $t0 = Get-Date; $status = 'ok'
        $p = Start-Process -FilePath $j.E -ArgumentList $j.A -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru -WindowStyle Hidden
        $null = $p.Handle
        try { $p.PriorityClass = 'BelowNormal' } catch {}
        while (-not $p.HasExited) {
            Start-Sleep 3
            try { $av = [int](Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue } catch { $av = 99999 }
            if ($av -lt 1536) { $status = "ABORTED_RAM_$av"; Stop-Process -Id $p.Id -Force; break }
            if (Test-GameRunning) { $status = 'ABORTED_GAME'; Stop-Process -Id $p.Id -Force; break }
            if (((Get-Date) - $t0).TotalMinutes -gt 40) { $status = 'TIMEOUT'; Stop-Process -Id $p.Id -Force; break }
        }
        $p.WaitForExit()
        $line = "# $($j.N): exit $($p.ExitCode), $status, $([int]((Get-Date) - $t0).TotalSeconds) s, BelowNormal, $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ET"
        $line | Add-Content $log; $line | Add-Content $st
        if ($status -eq 'ABORTED_GAME') { break }
    }
} finally { Remove-Item $busy -ErrorAction SilentlyContinue; "marker released $(Get-Date -Format 'HH:mm:ss') ET" | Add-Content $st }
