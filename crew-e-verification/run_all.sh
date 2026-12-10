#!/bin/sh
# Crew E verification battery - build and run everything against the CURRENT checkout.
# Usage: sh crew-e-verification/run_all.sh [outdir]   (default outdir: ./crew-e-out)
# The contract suite's exit code is the number of failed contract checks (the defect
# baseline at 3d95ad6 is 25); this script therefore does not stop on its failure.
set -u
HERE=$(dirname "$0")
PLUSONE="$HERE/../main/tools/plusone"
OUT=${1:-./crew-e-out}
SPEC=~/workspace/bench-tmp/udec-validation-2026-12-10/spec/tests/spec_exhaustive.c
mkdir -p "$OUT/corrupt"
CC=${CC:-gcc}
echo "== build =="
$CC -O2 -std=gnu11 -I"$PLUSONE" -o "$OUT/spec_exhaustive" "$SPEC" -lm || exit 1
$CC -O2 -std=gnu11 -I"$PLUSONE" -o "$OUT/contracts" "$HERE/contracts.c" -lm || exit 1
$CC -O2 -std=gnu11 -I"$PLUSONE" -o "$OUT/container" "$HERE/container.c" -lm || exit 1
$CC -O2 -std=gnu11 -I"$PLUSONE" -o "$OUT/determinism" "$HERE/determinism.c" -lm -pthread || exit 1
$CC -O2 -std=gnu11 -o "$OUT/interleave" "$HERE/interleave.c" -lm || exit 1
echo "== baseline spec battery =="
"$OUT/spec_exhaustive" > "$OUT/spec_exhaustive.txt" 2>&1; echo "spec_exhaustive exit=$? (log: spec_exhaustive.txt)"
echo "== contract suite (exit code = failed contract checks) =="
"$OUT/contracts" > "$OUT/contracts.txt" 2>&1; echo "contracts exit=$? (log: contracts.txt)"
echo "== valid pack for container probes (repo's own u_dec_test writer) =="
(cd "$HERE/../main/tools/plusone" && make >/dev/null 2>&1)
"$HERE/../../build/plusone/u_dec_test" nonexistent.bf16 "$OUT/validpack" >/dev/null 2>&1
echo "== malformed container battery =="
"$OUT/container" "$OUT/validpack.udec12.nq2" "$OUT/corrupt" > "$OUT/container.txt" 2>&1; echo "container exit=$? (log: container.txt)"
echo "== determinism battery =="
"$OUT/determinism" > "$OUT/determinism.txt" 2>&1; echo "determinism exit=$? (log: determinism.txt)"
echo "== interleaved A/B demonstration =="
"$OUT/interleave" > "$OUT/interleave.txt" 2>&1; echo "interleave exit=$? (log: interleave.txt)"
echo "done; logs in $OUT"
