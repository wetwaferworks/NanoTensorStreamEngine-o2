#!/bin/bash
# test_sn_engine_pending.sh - the real sn-engine loop under AddressSanitizer.
#
# A long PROMPT grows the getline buffer; RESET arrives while the turn is
# generating, so poll_command adopts it as pending_cmd; a second long PROMPT
# then goes through getline again. Before the fix the loop kept the old
# capacity for the smaller adopted buffer (heap-buffer-overflow in getline)
# and leaked the old line. test_sn_cmdloop.c checks a copy of the loop; this
# one drives the engine itself, so a regression in sn_engine.c is caught.
# Found in Archie's round 7 review.
#
# Usage (from the repository root, Linux, gcc with ASan):
#   bash supernemo/tests/test_sn_engine_pending.sh [TINY_PREFIX]
# TINY_PREFIX defaults to testdata/tiny/tiny (built with sn_mktiny and
# nq2-quantize, see supernemo/README.md). SKIP (exit 0) when it is absent.
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PFX=${1:-testdata/tiny/tiny}
D=$(dirname "$PFX")
for f in "$PFX.nq2" "$PFX.nq2manifest" "$D/shapes.tsv" "$D/config.json"; do
  [ -e "$f" ] || { echo "SKIP no tiny pack ($f missing)"; exit 0; }
done
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
S=$ROOT/supernemo/src; L=$ROOT/littlenemo/src
nice -n 19 gcc -O1 -g -std=c99 -D_FILE_OFFSET_BITS=64 -D_POSIX_C_SOURCE=200809L -D_GNU_SOURCE \
  -ffp-contract=off -fsanitize=address -fno-omit-frame-pointer -o "$T/sn-engine" \
  $S/sn_engine.c $S/sn_model.c $S/sn_pack.c $S/sn_pqk.c $S/sn_moe.c $S/sn_vision.c $S/sn_image.c \
  $S/sn_gemm.c $S/sn_cuda.c $L/mamba.c $L/attn.c $L/pool.c $L/tokenizer.c $L/json.c -lm -ldl -lpthread \
  || { echo "FAIL build"; exit 1; }
export ASAN_OPTIONS=detect_leaks=1:fast_unwind_on_malloc=0
coproc ENG { exec nice -n 19 "$T/sn-engine" --pack "$PFX" --shapes "$D/shapes.tsv" --config "$D/config.json" \
  --tokenizer "$ROOT/supernemo/tests/fixture_bytes_tokenizer.json" --max-new 64 --threads 1 \
  --cache-mb 0 --no-spec --no-vision 2> "$T/err"; }
wait_for() { local line; while IFS= read -r -t 300 line <&"${ENG[0]}"; do case "$line" in $1*) return 0;; esac; done; return 1; }
fail=0
wait_for READY || { echo "FAIL no READY"; fail=1; }
printf 'PROMPT %s\n' "$(printf 'A%.0s' $(seq 4000))" >&"${ENG[1]}"
wait_for TICK || { echo "FAIL no TICK during the first turn"; fail=1; }
printf 'RESET\n' >&"${ENG[1]}"
wait_for DONE || { echo "FAIL RESET was not answered"; fail=1; }
printf 'PROMPT %s\n' "$(printf 'B%.0s' $(seq 2000))" >&"${ENG[1]}"
wait_for DONE || { echo "FAIL second PROMPT did not finish"; fail=1; }
printf 'QUIT\n' >&"${ENG[1]}" 2>/dev/null
wait "$ENG_PID" 2>/dev/null
if grep -q "ERROR: AddressSanitizer" "$T/err"; then
  echo "FAIL AddressSanitizer:"; grep -A4 "ERROR: AddressSanitizer" "$T/err" | head -6; fail=1
fi
# Leaks at exit elsewhere (tokenizer, logits) are not this finding; fail only
# on a leak of a command-line buffer (getline / poll_command).
if awk '/^(Direct|Indirect) leak/{s=$0; next} /getdelim|getline|poll_command/{if(s){print s; s=""; f=1}} END{exit !f}' "$T/err"; then
  echo "FAIL leaked a command-line buffer"; fail=1
fi
if [ $fail -eq 0 ]; then echo "PASS long PROMPT, RESET adopted mid-turn, long PROMPT: no overflow, no line leak"; echo "RESULT: ALL PASS"; else echo "RESULT: FAIL"; exit 1; fi
