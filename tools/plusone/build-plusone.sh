#!/bin/sh
# Build the plus-one pack tools (pure C), Linux. Run from any folder; the root build.sh calls it.
# Output goes to build/plusone/ (ignored by git).
#
# Always built: nq2_plusone, pk_dtc, pk_check, pk_mk, pk_diag and the test pk_test.
#
# Optional: the U-series pack header u_pack.h is not in this repository yet. Give the folder that holds it
# as the first argument, or set NTSE_UPACK_DIR, and this also builds u_dtc_sgn and mk_u and adds the
# U4/U6/U8 cross-check to pk_test. Without it those are skipped with a note.
set -e
SRC=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$SRC/../.." && pwd)
OUT="$ROOT/build/plusone"
LN="$ROOT/littlenemo/src"
UP=${1:-${NTSE_UPACK_DIR:-}}
if [ -n "$UP" ] && [ ! -f "$UP/u_pack.h" ]; then echo "build-plusone: no u_pack.h in $UP"; exit 1; fi
CC=${CC:-cc}
mkdir -p "$OUT/obj"
FLAGS="-O2 -std=gnu11 -Wall -Wextra -Wno-misleading-indentation -Wno-format-truncation -D_FILE_OFFSET_BITS=64"
SIMD=""
case "$(uname -m)" in x86_64|amd64) SIMD="-mavx2" ;; esac
for f in forward attn mamba loader json pool tokenizer nn; do
    $CC -O2 -std=c99 -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -c -o "$OUT/obj/$f.o" "$LN/$f.c"
done
$CC -O2 -std=c99 $SIMD -D_POSIX_C_SOURCE=200809L -c -o "$OUT/obj/nn_simd.o" "$LN/nn_simd.c"
LIB="$OUT/obj/forward.o $OUT/obj/attn.o $OUT/obj/mamba.o $OUT/obj/nn.o $OUT/obj/nn_simd.o $OUT/obj/loader.o $OUT/obj/json.o $OUT/obj/pool.o $OUT/obj/tokenizer.o"
$CC $FLAGS -I"$LN" -o "$OUT/nq2_plusone" "$SRC/nq2_plusone.c" $LIB -lm -pthread
$CC $FLAGS -I"$LN" -o "$OUT/pk_diag" "$SRC/pk_diag.c" $LIB -lm -pthread
for t in pk_dtc pk_mk pk_check; do
    $CC $FLAGS -o "$OUT/$t" "$SRC/$t.c" -lm -pthread
done
if [ -z "$UP" ]; then
    $CC $FLAGS -o "$OUT/pk_test" "$SRC/pk_test.c" -lm -pthread
    echo "build-plusone: u_pack.h not given, skipped u_dtc_sgn, mk_u and the U cross-check in pk_test"
else
    $CC $FLAGS -DPK_WITH_UPACK -I"$UP" -o "$OUT/pk_test" "$SRC/pk_test.c" -lm -pthread
    $CC $FLAGS -I"$UP" -o "$OUT/u_dtc_sgn" "$SRC/u_dtc_sgn.c" -lm -pthread
    $CC $FLAGS -I"$UP" -o "$OUT/mk_u" "$SRC/mk_u.c" -lm -pthread
fi
echo "built the plus-one tools and tests in $OUT"