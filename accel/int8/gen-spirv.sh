#!/bin/sh
# Rebuild src/i8_spirv.h from shaders/i8_dot.comp. Needs glslangValidator
# (and optionally spirv-val). Run from accel/int8. Not needed to build
# the C code: the generated header is committed beside its source.
set -e
CC=${CC:-gcc}
T=${TMPDIR:-/tmp}/ntse-i8-spv.$$
mkdir -p "$T"
glslangValidator --version | head -1
for v in "gemv_plain:" "gemv_ext:-DDOTEXT" "gemv4_plain:-DVEC4" "gemv4_ext:-DVEC4 -DDOTEXT" "tile_plain:-DTILE" "tile_ext:-DTILE -DDOTEXT"; do
    n=${v%%:*}; f=${v#*:}
    glslangValidator -V --target-env vulkan1.1 $f shaders/i8_dot.comp -o "$T/i8_$n.spv" >/dev/null
    if command -v spirv-val >/dev/null; then spirv-val --target-env vulkan1.1 "$T/i8_$n.spv"; fi
done
$CC -O2 -std=c99 -o "$T/spv2h" tools/spv2h.c src/i8_sha256.c
(cd "$T" && ./spv2h i8_spirv.h i8_spv_gemv_plain i8_gemv_plain.spv i8_spv_gemv_ext i8_gemv_ext.spv \
    i8_spv_gemv4_plain i8_gemv4_plain.spv i8_spv_gemv4_ext i8_gemv4_ext.spv \
    i8_spv_tile_plain i8_tile_plain.spv i8_spv_tile_ext i8_tile_ext.spv)
cp "$T/i8_spirv.h" src/i8_spirv.h
rm -rf "$T"
echo "wrote src/i8_spirv.h"
