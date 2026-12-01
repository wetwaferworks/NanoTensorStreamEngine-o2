#!/bin/sh
# test-quantize-warnings.sh - nq2-quantize.c builds clean under
# -Wall -Wextra with unused functions as errors. The leftover walk_blocks
# helper (block walks go through walk_one_tensor) tripped
# -Wunused-function. Found in Archie's round 7 review.
# Usage: sh tools/test-quantize-warnings.sh [nq2-quantize.c]
SRC=${1:-$(dirname "$0")/nq2-quantize.c}
O=$(mktemp); trap 'rm -f "$O" "$O.log"' EXIT
if ${CC:-gcc} -O2 -std=c99 -Wall -Wextra -Werror=unused-function -D_FILE_OFFSET_BITS=64 \
     -D_POSIX_C_SOURCE=200809L -c -o "$O" "$SRC" 2> "$O.log"; then
  echo "PASS nq2-quantize.c has no unused functions"; echo "RESULT: ALL PASS"
else
  grep -E 'error' "$O.log" | head -3; echo "FAIL nq2-quantize.c"; echo "RESULT: FAIL"; exit 1
fi
