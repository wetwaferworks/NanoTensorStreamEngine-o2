#!/bin/sh
# NTSE-o2 accel lanes (research, scratch) - POSIX, gcc or clang.
# Run from the REPO ROOT: sh main/accel/build-accel.sh
# Builds only under main/accel/ (main/accel/bin, main/accel/obj); no GPU SDK needed.
set -e
CC=${CC:-gcc}
FLAGS="-O2 -std=c99 -ffp-contract=off -Wall -Wextra -D_FILE_OFFSET_BITS=64"
SRC="main/accel/src/accel_core.c main/accel/src/accel_cuda.c main/accel/src/accel_opencl.c"
LIBS="-lm -lpthread -ldl"
mkdir -p main/accel/bin main/accel/obj
for t in guard kernels stream real linear plan; do
    $CC $FLAGS -o main/accel/bin/test_accel_$t main/accel/tests/test_accel_$t.c $SRC $LIBS
done
$CC $FLAGS -o main/accel/bin/ntse-accel-bench main/accel/tools/ntse-accel-bench.c $SRC $LIBS
NFLAGS="$FLAGS -D_POSIX_C_SOURCE=200809L"
SIMD=
case "$(uname -m)" in x86_64|amd64) SIMD="-mavx2" ;; esac
$CC $NFLAGS $SIMD -c -o main/accel/obj/nn_simd.o main/littlenemo/src/nn_simd.c
for f in forward attn mamba loader json pool tokenizer nn_u8; do
    $CC $NFLAGS -c -o main/accel/obj/$f.o main/littlenemo/src/$f.c
done
$CC $NFLAGS -Dnemo_linear_bf16=nemo_cpu_linear_bf16 \
    -Dnemo_linear_bf16_rows_auto=nemo_cpu_linear_bf16_rows_auto \
    -c -o main/accel/obj/nn_cpu.o main/littlenemo/src/nn.c
$CC $NFLAGS -o main/accel/bin/test_nemo_forward_accel \
    main/accel/main/littlenemo/test_nemo_forward_accel.c main/accel/main/littlenemo/nn_accel.c \
    main/accel/obj/forward.o main/accel/obj/attn.o main/accel/obj/mamba.o main/accel/obj/nn_cpu.o \
    main/accel/obj/nn_simd.o main/accel/obj/loader.o main/accel/obj/json.o main/accel/obj/pool.o \
    main/accel/obj/tokenizer.o main/accel/obj/nn_u8.o $SRC $LIBS
echo "built main/accel/bin: 6 accel suites, ntse-accel-bench, test_nemo_forward_accel"
