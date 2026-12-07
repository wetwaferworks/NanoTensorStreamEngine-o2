param([string]$Out = "nq2_glimmer_live.exe")
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
Set-Location D:\scratch\ntse-o2-2026-12-05\main\tools
$o = "D:\scratch\ntse-o2-2026-12-05\build\glimmer-live\$Out"
$srcs = @("nq2_glimmer_live.c")
if (Test-Path ..\accel\src\glimmer_resident.c) { $srcs += "..\accel\src\glimmer_resident.c" }
$defs = @(); $inc = @()
# Seven's streaming GPU driver (--gpu-stream): compiled in only when his files exist
if ((Test-Path ..\accel\src\glimmer_stream.c) -and (Test-Path ..\accel\src\glimmer_stream.h)) { $srcs += "..\accel\src\glimmer_stream.c"; $defs += "-DNQ2_GSTREAM" }
# Seven's Vulkan streaming driver (--gpu-stream-vk, --gpu-stream-backend): compiled in when its files exist; volk and the Vulkan headers are vendored in accel\third_party (MIT, Apache-2.0)
if ((Test-Path ..\accel\src\glimmer_stream_vk.c) -and (Test-Path ..\accel\src\glimmer_stream_vk.h) -and (Test-Path ..\accel\shaders\glimmer_stream_vk_spv.h) -and (Test-Path ..\accel\third_party\volk\volk.c) -and (Test-Path ..\accel\src\glimmer_stream.h)) {
    $srcs += "..\accel\src\glimmer_stream_vk.c"; $srcs += "..\accel\third_party\volk\volk.c"; $defs += "-DNQ2_GSTREAM_VK"
    $inc += @("-I", "..\accel\shaders", "-I", "..\accel\third_party\volk", "-I", "..\accel\third_party\Vulkan-Headers\include")
}
# Keyes's pack reader for the stream driver: compiled in when the file exists
if (Test-Path glimmer_reader.c) { $srcs += "glimmer_reader.c"; $defs += "-DNQ2_GREADER" }
& gcc -O3 -march=native -ffp-contract=off -std=gnu11 -Wall -Wno-misleading-indentation -I . -I ..\accel\src @inc @defs -o $o @srcs -lm -lpthread *> "$env:TEMP\glive-build.txt"
$rc = $LASTEXITCODE
Get-Content "$env:TEMP\glive-build.txt"
"exit $rc"
if ($rc -eq 0) { (Get-FileHash $o).Hash }
