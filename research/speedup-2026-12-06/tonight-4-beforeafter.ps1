# tonight-4-beforeafter.ps1 - one fresh before-and-after reply on G01: the old config (engine f583c6c, 97.1 s reply) against the new defaults.
. D:\scratch\ntse-o2-2026-12-05\research\speedup-2026-12-06\tonight-common.ps1
[System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'BelowNormal'
$old = "$env:TEMP\old-f583c6c"; Remove-Item $old -Recurse -Force -ea 0; New-Item -ItemType Directory -Force $old | Out-Null
Set-Location $root
& git archive f583c6c main/tools main/accel/src | & tar -x -C $old
Set-Location "$old\main\tools"
$srcs = @('nq2_glimmer_live.c'); if (Test-Path ..\accel\src\glimmer_resident.c) { $srcs += '..\accel\src\glimmer_resident.c' }
& gcc -O3 -march=native -std=gnu11 -Wall -Wno-misleading-indentation -I . -I ..\accel\src -o "$bld\nq2_glimmer_live_f583c6c.exe" @srcs -lm -lpthread *> "$run\old-build.txt"; "old build exit $LASTEXITCODE" | Add-Content "$run\old-build.txt"
$o = "$run\beforeafter"; $b = @('--threads','8','--gen','16','--io-prof')
RunEngine 'old-f583c6c' $o ($b) "$bld\nq2_glimmer_live_f583c6c.exe"
RunEngine 'new-defaults' $o ($b)
RunEngine 'old-f583c6c-b' $o ($b) "$bld\nq2_glimmer_live_f583c6c.exe"
RunEngine 'new-defaults-b' $o ($b)
RunEngine 'new-gpu-stream' $o ($b + @('--gpu-stream'))
"beforeafter done $(Get-Date)" | Add-Content "$o\summary.txt"
