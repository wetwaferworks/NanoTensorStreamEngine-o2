#!/bin/sh
# NTSE int8 lanes - POSIX, gcc or clang.
# Run from accel/int8. Builds only into accel/int8/bin. No GPU SDK needed.
set -e
cd "$(dirname "$0")"
CC=${CC:-gcc}
FLAGS="-O2 -std=c99 -ffp-contract=off -Wall -Wextra -D_FILE_OFFSET_BITS=64"
SRC="src/i8_core.c src/i8_sha256.c src/i8_cuda.c src/i8_vulkan.c"
LIBS="-lpthread -ldl"
mkdir -p bin
$CC $FLAGS -DNTSE_I8_TESTING -o bin/test_i8 tests/test_i8.c $SRC $LIBS
$CC $FLAGS -o bin/i8-bench tools/i8-bench.c $SRC $LIBS
$CC $FLAGS -o bin/test_i8_cudasrc tests/test_i8_cudasrc.c $SRC $LIBS
if [ -f /usr/include/vulkan/vulkan.h ]; then
    $CC $FLAGS -o bin/test_i8_vkdecl tests/test_i8_vkdecl.c
fi
echo "built bin/: test_i8 i8-bench test_i8_cudasrc$( [ -f bin/test_i8_vkdecl ] && echo ' test_i8_vkdecl')"
