# build-gs.ps1 - builds test_glimmer_stream.exe with the same gcc and flags as
# research/speedup-2026-12-06/build-live.ps1 (the k_u8dot build). The CUDA side
# is compiled at run time by NVRTC with --fmad=false --ftz=false --prec-div=true
# --prec-sqrt=true (no fast-math), as in glimmer_resident.c. Also compiles
# glimmer_stream.c alone from main/tools, the way the engine build will.
# Two flavors, as the engine build makes them (build-live.ps1 adds glimmer_reader.c
# and -DNQ2_GREADER when the file exists):
#   test_glimmer_stream.exe          with Keyes's reader (-DNQ2_GREADER, glimmer_reader.c)
#   test_glimmer_stream_interim.exe  the fallback: interim one-read-at-a-time reader
$ErrorActionPreference = 'Continue'
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
$root = "D:\scratch\ntse-o2-2026-12-05"
$out = "$root\build\gpustream"
New-Item -ItemType Directory -Force $out | Out-Null
Set-Location "$root\main\tools"
$flags = @('-O3', '-march=native', '-std=gnu11', '-Wall', '-Wno-misleading-indentation', '-I', '.', '-I', '..\accel\src')
$t0 = Get-Date
& gcc @flags -c -o "$out\glimmer_stream_interim.o" ..\accel\src\glimmer_stream.c *> "$out\build-obj-interim.txt"
$rc0 = $LASTEXITCODE
& gcc @flags -o "$out\test_glimmer_stream_interim.exe" ..\accel\tests\test_glimmer_stream.c ..\accel\src\glimmer_stream.c -lm -lpthread *> "$out\build-test-interim.txt"
$rc3 = $LASTEXITCODE
& gcc @flags -DNQ2_GREADER -c -o "$out\glimmer_stream.o" ..\accel\src\glimmer_stream.c *> "$out\build-obj.txt"
$rc1 = $LASTEXITCODE
& gcc @flags -DNQ2_GREADER -o "$out\test_glimmer_stream.exe" ..\accel\tests\test_glimmer_stream.c ..\accel\src\glimmer_stream.c glimmer_reader.c -lm -lpthread *> "$out\build-test.txt"
$rc2 = $LASTEXITCODE
$t1 = Get-Date
Get-Content "$out\build-obj-interim.txt", "$out\build-test-interim.txt", "$out\build-obj.txt", "$out\build-test.txt"
"interim object exit $rc0, interim test exit $rc3, reader object exit $rc1, reader test exit $rc2, {0:N1} s" -f ($t1 - $t0).TotalSeconds
if ($rc2 -eq 0) { (Get-FileHash "$out\test_glimmer_stream.exe").Hash }
if ($rc3 -eq 0) { (Get-FileHash "$out\test_glimmer_stream_interim.exe").Hash }
