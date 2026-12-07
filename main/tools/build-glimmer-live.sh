#!/bin/sh
# Builds the CPU engine of the live Glimmer engine (the one Tensor Pets and Bolt PCHIE drive).
# Run from anywhere: sh main/tools/build-glimmer-live.sh [outdir]
# Output: build/glimmer-live/nq2_glimmer_live under the repository root.
# The GPU tiers (resident tail, CUDA and Vulkan stream drivers) are built by build-glimmer-live.ps1 on
# Windows; this script builds the CPU engine only, and has not yet been run on Linux.
# -ffp-contract=off keeps every product and sum rounded on its own, so results are the same on any CPU.
# -march=native is the default for speed; set NTSE_MARCH to build for a different machine.
set -e
tools=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$tools/../.." && pwd)
out=${1:-$root/build/glimmer-live}
mkdir -p "$out"
CC=${CC:-cc}
cd "$tools"
$CC -O3 -march="${NTSE_MARCH:-native}" -ffp-contract=off -std=gnu11 -Wall -Wno-misleading-indentation -I . \
    -o "$out/nq2_glimmer_live" nq2_glimmer_live.c -lm -lpthread
echo "built $out/nq2_glimmer_live"