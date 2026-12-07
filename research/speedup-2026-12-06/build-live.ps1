param([string]$Out = "nq2_glimmer_live.exe")
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
Set-Location D:\scratch\ntse-o2-2026-12-05\main\tools
$o = "D:\scratch\ntse-o2-2026-12-05\build\glimmer-live\$Out"
$srcs = @("nq2_glimmer_live.c")
if (Test-Path ..\accel\src\glimmer_resident.c) { $srcs += "..\accel\src\glimmer_resident.c" }
& gcc -O3 -march=native -std=gnu11 -Wall -Wno-misleading-indentation -I . -I ..\accel\src -o $o @srcs -lm -lpthread *> "$env:TEMP\glive-build.txt"
$rc = $LASTEXITCODE
Get-Content "$env:TEMP\glive-build.txt"
"exit $rc"
if ($rc -eq 0) { (Get-FileHash $o).Hash }
