# build-gs.ps1 - builds test_glimmer_stream.exe with the same gcc and flags as
# research/speedup-2026-12-06/build-live.ps1 (the k_u8dot build). The CUDA side
# is compiled at run time by NVRTC with --fmad=false --ftz=false --prec-div=true
# --prec-sqrt=true (no fast-math), as in glimmer_resident.c. Also compiles
# glimmer_stream.c alone from main/tools, the way the engine build will.
$ErrorActionPreference = 'Continue'
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
$root = "D:\scratch\ntse-o2-2026-12-05"
$out = "$root\build\gpustream"
New-Item -ItemType Directory -Force $out | Out-Null
Set-Location "$root\main\tools"
$flags = @('-O3', '-march=native', '-std=gnu11', '-Wall', '-Wno-misleading-indentation', '-I', '.', '-I', '..\accel\src')
$t0 = Get-Date
& gcc @flags -c -o "$out\glimmer_stream.o" ..\accel\src\glimmer_stream.c *> "$out\build-obj.txt"
$rc1 = $LASTEXITCODE
& gcc @flags -o "$out\test_glimmer_stream.exe" ..\accel\tests\test_glimmer_stream.c ..\accel\src\glimmer_stream.c -lm -lpthread *> "$out\build-test.txt"
$rc2 = $LASTEXITCODE
$t1 = Get-Date
Get-Content "$out\build-obj.txt", "$out\build-test.txt"
"object exit $rc1, test exit $rc2, {0:N1} s" -f ($t1 - $t0).TotalSeconds
if ($rc2 -eq 0) { (Get-FileHash "$out\test_glimmer_stream.exe").Hash }
