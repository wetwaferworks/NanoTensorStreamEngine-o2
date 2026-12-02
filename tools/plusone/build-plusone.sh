#!/bin/sh
# Build the plus-one pack tools (pure C), Linux. Run from any folder; the root build.sh calls it.
# Output goes to build/plusone/ (ignored by git).
#
# Builds nq2_plusone, pk_dtc, pk_check, pk_mk, pk_diag, the U-series sign-sum lane u_dtc_sgn and its test pack
# writer mk_u, and the test pk_test with the U4/U6/U8 cross-check against u_pack.h (the U-series header, in this folder).
# Also the Ozaki II conversion tools (docs/OZAKI-II-CONVERSION.md): nq2_uconv (U-pack converter with the candidate
# pool), pk_mconv (U4M / U6M and S5 / S7 / S9c), u_conv_test (its unit tests), u_crt_audit (exact residue reference, audit only) and u_kmax (accumulator certificates).
set -e
SRC=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$SRC/../.." && pwd)
OUT="$ROOT/build/plusone"
LN="$ROOT/littlenemo/src"
if [ ! -f "$SRC/u_pack.h" ]; then echo "build-plusone: u_pack.h missing from $SRC"; exit 1; fi
CC=${CC:-cc}
mkdir -p "$OUT/obj"
FLAGS="-O2 -std=gnu11 -ffp-contract=off -Wall -Wextra -Wno-misleading-indentation -Wno-format-truncation -D_FILE_OFFSET_BITS=64"
SIMD=""
case "$(uname -m)" in x86_64|amd64) SIMD="-mavx2" ;; esac
for f in forward attn mamba loader json pool tokenizer nn; do
    $CC -O2 -std=c99 -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -c -o "$OUT/obj/$f.o" "$LN/$f.c"
done
$CC -O2 -std=c99 $SIMD -D_POSIX_C_SOURCE=200809L -c -o "$OUT/obj/nn_simd.o" "$LN/nn_simd.c"
LIB="$OUT/obj/forward.o $OUT/obj/attn.o $OUT/obj/mamba.o $OUT/obj/nn.o $OUT/obj/nn_simd.o $OUT/obj/loader.o $OUT/obj/json.o $OUT/obj/pool.o $OUT/obj/tokenizer.o"
$CC $FLAGS -I"$LN" -o "$OUT/nq2_plusone" "$SRC/nq2_plusone.c" $LIB -lm -pthread
$CC $FLAGS -I"$LN" -o "$OUT/pk_diag" "$SRC/pk_diag.c" $LIB -lm -pthread
$CC $FLAGS -I"$LN" -o "$OUT/nq2_uconv" "$SRC/nq2_uconv.c" $LIB -lm -pthread
$CC $FLAGS -I"$SRC" -I"$LN" -o "$OUT/pk_mconv" "$SRC/o2mid/pk_mconv.c" $LIB -lm -pthread
for t in pk_dtc pk_mk pk_check u_dtc_sgn mk_u u_conv_test u_crt_audit u_kmax; do
    $CC $FLAGS -o "$OUT/$t" "$SRC/$t.c" -lm -pthread
done
$CC $FLAGS -DPK_WITH_UPACK -o "$OUT/pk_test" "$SRC/pk_test.c" -lm -pthread
echo "built the plus-one tools, u_dtc_sgn, mk_u, pk_test and the Ozaki II conversion tools in $OUT"
