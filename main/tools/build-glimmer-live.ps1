# Builds the live Glimmer engine (the one Tensor Pets and Bolt PCHIE drive): nq2_glimmer_live.exe.
#   powershell -NoProfile -File main\tools\build-glimmer-live.ps1 [-Out <dir>]
# Output: build\glimmer-live\nq2_glimmer_live.exe under the repository root, and its SHA-256.
# MinGW gcc must be on PATH (C:\msys64\ucrt64\bin is added when gcc is not found).
# The GPU tiers are compiled in only when their files exist: the CUDA resident tail, the CUDA stream
# driver, the Vulkan stream driver (volk and the Vulkan headers are vendored under main\accel\third_party)
# and Keyes's pack reader. Every switch and default is in ntse_speed.h.
# -ffp-contract=off keeps every product and sum rounded on its own, so results are the same on any
# CPU. -march=native is the default for speed; set NTSE_MARCH to another value (for example x86-64-v3)
# to build for a different machine.
param([string]$Out = "")
$ErrorActionPreference = "Stop"
if (-not (Get-Command gcc -ErrorAction SilentlyContinue)) { $env:Path = "C:\msys64\ucrt64\bin;" + $env:Path }
$tools = $PSScriptRoot
$root = (Resolve-Path (Join-Path $tools "..\..")).Path
if (-not $Out) { $Out = Join-Path $root "build\glimmer-live" }
New-Item -ItemType Directory -Force $Out | Out-Null
$exe = Join-Path $Out "nq2_glimmer_live.exe"
$march = if ($env:NTSE_MARCH) { $env:NTSE_MARCH } else { "native" }
Push-Location $tools
try {
    $srcs = @("nq2_glimmer_live.c"); $defs = @(); $inc = @(); $tiers = @("CPU engine")
    if (Test-Path ..\accel\src\glimmer_resident.c) { $srcs += "..\accel\src\glimmer_resident.c"; $tiers += "CUDA resident tail" }
    if ((Test-Path ..\accel\src\glimmer_stream.c) -and (Test-Path ..\accel\src\glimmer_stream.h)) { $srcs += "..\accel\src\glimmer_stream.c"; $defs += "-DNQ2_GSTREAM"; $tiers += "CUDA stream driver" }
    if ((Test-Path ..\accel\src\glimmer_stream_vk.c) -and (Test-Path ..\accel\src\glimmer_stream_vk.h) -and (Test-Path ..\accel\shaders\glimmer_stream_vk_spv.h) -and (Test-Path ..\accel\third_party\volk\volk.c) -and (Test-Path ..\accel\src\glimmer_stream.h)) {
        $srcs += "..\accel\src\glimmer_stream_vk.c"; $srcs += "..\accel\third_party\volk\volk.c"; $defs += "-DNQ2_GSTREAM_VK"; $tiers += "Vulkan stream driver"
        $inc += @("-I", "..\accel\shaders", "-I", "..\accel\third_party\volk", "-I", "..\accel\third_party\Vulkan-Headers\include")
    }
    if (Test-Path glimmer_reader.c) { $srcs += "glimmer_reader.c"; $defs += "-DNQ2_GREADER"; $tiers += "pack reader" }
    $log = Join-Path $env:TEMP "glimmer-live-build.txt"
    $ErrorActionPreference = "Continue"   # gcc warnings arrive on stderr; the exit code decides
    & gcc -O3 "-march=$march" -ffp-contract=off -std=gnu11 -Wall -Wno-misleading-indentation -Wno-format-truncation -I . -I ..\accel\src @inc @defs -o $exe @srcs -lm -lpthread *> $log
    $rc = $LASTEXITCODE
    Get-Content $log
    if ($rc -ne 0) { Write-Host "build failed: nq2_glimmer_live (gcc exit $rc)"; exit 1 }
    Write-Host ("tiers built in: " + ($tiers -join ", "))
    Write-Host ("built {0}  sha256 {1}" -f $exe, (Get-FileHash $exe -Algorithm SHA256).Hash)
} finally { Pop-Location }