#!/bin/sh
# Builds the CPU engine of the live Glimmer engine (the one Tensor Pets and Bolt PCHIE drive).
# Run from anywhere: sh main/tools/build-glimmer-live.sh [outdir]
# Output: build/glimmer-live/nq2_glimmer_live under the repository root.
# The GPU tiers (resident tail, CUDA and Vulkan stream drivers) are built by build-glimmer-live.ps1 on
# Windows; this script builds the CPU engine plus the resident-tail loader (glimmer_resident.c opens the
# CUDA driver with dlopen at run time and the engine runs on the CPU when there is none). Checked on Linux
# (WSL) on 2026-12-07.
# -ffp-contract=off keeps every product and sum rounded on its own, so results are the same on any CPU
# with the same C library. A Linux build does not hash like the Windows build: on 2026-12-07 its logits
# differed in the last bits (largest difference 3.3e-05 on logits near 17, every chosen token the same),
# most likely from the C library's tanh, exp, sin and cos.
# -march=native is the default for speed; set NTSE_MARCH to build for a different machine.
set -e
tools=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$tools/../.." && pwd)
out=${1:-$root/build/glimmer-live}
mkdir -p "$out"
CC=${CC:-cc}
cd "$tools"
$CC -O3 -march="${NTSE_MARCH:-native}" -ffp-contract=off -std=gnu11 -Wall -Wno-misleading-indentation -Wno-format-truncation -I . -I ../accel/src \
    -o "$out/nq2_glimmer_live" nq2_glimmer_live.c ../accel/src/glimmer_resident.c -lm -lpthread -ldl
echo "built $out/nq2_glimmer_live"