#!/bin/sh
# Error-path leak regression harness (see LEAK-REPRO.md).
#
# Provenance: Crew S's formal independent verification (2026-12-10),
# item 8, found error-path-only memory leaks in the command-line tools
# (glimmer_tok gtok_load, nq2_glimmer_infer, nq2_glimmer_live,
# nq2_uconv_glimmer, nq2_udec_conv), reproduced them with thirteen
# dedicated cases, and fixed them on verify-s-leak-fixes (commits
# 33e839d, 9e37d46, 731809b, 23e0fcb, c69c2b8), merged into main under
# Gizmo's Wave Acceptance Directive section 2. This harness keeps the
# thirteen reproducers as permanent regression instruments: it builds
# the four tools with AddressSanitizer + LeakSanitizer, regenerates
# the synthetic fixtures (leak_repro_fixtures.py), runs every case,
# and fails if any case reports a leak or exits with anything but the
# tool's true exit code.
#
# Usage:  ./test-leak-repro.sh        (from this directory)
# Needs:  gcc, make, python3. Runs in a few minutes. Set KEEP_WORK=1
#         to keep the scratch directory for debugging.
#
# This script is a standalone regression harness alongside "make
# check" (which builds without sanitizers and therefore cannot see
# leaks); it builds its own instrumented tools into a scratch dir
# and writes nothing into the tree.

set -u
cd "$(dirname "$0")"

CC_ASAN=${CC_ASAN:-"gcc -fsanitize=address,undefined -fno-sanitize-recover=all -g"}
WORK=$(mktemp -d "${TMPDIR:-/tmp}/ntse-leak-repro.XXXXXX")
if [ "${KEEP_WORK:-0}" = "1" ]; then
    echo "work dir: $WORK"
else
    trap 'rm -rf "$WORK"' EXIT
fi
OUT="$WORK/build"
FIX="$WORK/fixtures"
mkdir -p "$OUT" "$FIX"

echo "== building ASan+LSan tools into $OUT"
# Command-line OUT/CC override the Makefile's own values; every
# compile and link line starts with $(CC), so the sanitizer flags
# ride along into the engine objects too.
make -s OUT="$OUT" CC="$CC_ASAN" \
    "$OUT/nq2_glimmer_infer" "$OUT/nq2_glimmer_live" \
    "$OUT/nq2_uconv_glimmer" "$OUT/nq2_udec_conv" "$OUT/u_wide_test" \
    || { echo "BUILD FAILED"; exit 1; }

echo "== generating fixtures"
python3 leak_repro_fixtures.py "$FIX" || { echo "FIXTURES FAILED"; exit 1; }

# The corrupted uniform pack: u_wide_test writes PREFIX.u12.nq2 and
# the payload-flipped PREFIX.u12-corrupt.nq2 (generation-hash
# mismatch on deep check) as part of its own battery.
"$OUT/u_wide_test" "$WORK/uwide" >/dev/null 2>&1
cp "$WORK/uwide.u12-corrupt.nq2" "$WORK/uniform-corrupt.nq2" \
    || { echo "CORRUPT PACK FIXTURE FAILED"; exit 1; }

export ASAN_OPTIONS=detect_leaks=1
export UBSAN_OPTIONS=halt_on_error=1

PASS=0
FAIL=0
run_case() {
    want=$1; tool=$2; shift 2
    out=$("$OUT/$tool" "$@" 2>&1)
    rc=$?
    if [ "$rc" -ne "$want" ]; then
        echo "FAIL (exit $rc, want $want): $tool $*"
        echo "$out" | tail -5
        FAIL=$((FAIL + 1))
        return
    fi
    if printf '%s' "$out" | grep -q "LeakSanitizer\|AddressSanitizer"; then
        echo "FAIL (sanitizer report): $tool $*"
        printf '%s\n' "$out" | grep -A3 "Sanitizer" | head -10
        FAIL=$((FAIL + 1))
        return
    fi
    PASS=$((PASS + 1))
    echo "ok (exit $rc): $tool $*"
}

echo "== running the thirteen reproducers"
# nq2_glimmer_infer: in-mode error exits after a successful load,
# the model_load partial-load failure, the gtok_load failure.
run_case 1 nq2_glimmer_infer --ckpt "$FIX/leak-ckpt-synth" runids 999999999
run_case 2 nq2_glimmer_infer --ckpt "$FIX/leak-ckpt-synth" bogusmode
run_case 1 nq2_glimmer_infer --ckpt "$FIX/leak-ckpt-synth" runids 5
run_case 1 nq2_glimmer_infer --ckpt "$FIX/leak-ckpt-synth-nonorm" runids 5
run_case 1 nq2_glimmer_infer --ckpt "$FIX/leak-ckpt-synth" validate --ref /nonexistent-ref.bin
run_case 1 nq2_glimmer_infer --ckpt "$FIX/leak-ckpt-badtok" runids 5
# nq2_glimmer_live: the same error-exit class in the live tool.
run_case 2 nq2_glimmer_live --ckpt "$FIX/leak-ckpt-synth" runids 999999999
run_case 1 nq2_glimmer_live --ckpt "$FIX/leak-ckpt-synth" runids 5
run_case 2 nq2_glimmer_live --ckpt "$FIX/leak-ckpt-synth" bogusmode
# nq2_uconv_glimmer: checkpoint-index leaks on enumeration exits.
run_case 1 nq2_uconv_glimmer --ckpt "$FIX/leak-ckpt-missing" --stats-only
run_case 2 nq2_uconv_glimmer --ckpt "$FIX/leak-ckpt-tiny" --stats-only --max-tensors 0
# nq2_udec_conv: index/pack-table leaks on early exits, including the
# from-pack admission (deep check) refusal.
run_case 1 nq2_udec_conv --ckpt "$FIX/leak-ckpt-missing" --model glimmer --stats-only
run_case 1 nq2_udec_conv --from-pack "$WORK/uniform-corrupt.nq2" --stats-only

echo "== leak reproducers: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
