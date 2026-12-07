#!/bin/sh
# NanoQuatTwo build, Linux. Run from the repo root.
# Builds everything: all 24 tools in main/tools/, the tool tests
# test-handshake and test-merge-refine, and the Little Nemo engine
# with its test suites (main/littlenemo/bin/), and the plus-one pack tools
# with their test (build/plusone/).
set -e
cd "$(dirname "$0")"
CC=${CC:-cc}
FLAGS="-O2 -std=c99 -ffp-contract=off -Wall -Wextra -D_FILE_OFFSET_BITS=64"
for t in quantize run audit frameprobe errprobe tensorstat entries \
         hadamard pq additive framed fused correct rpq \
         dc dc-adv logitcmp merge-refine; do
    $CC $FLAGS -o nq2-$t main/tools/nq2-$t.c -lm
done
# rsqrtbench is a benchmark: its AVX2/AVX-512 sections are guarded
# by __AVX2__/__AVX512F__ and silently vanish without the flags
# (Archie P2-3). Build it like build-experiments.sh does.
$CC -O3 -march=native -std=c99 -Wall -Wextra -o nq2-rsqrtbench main/tools/nq2-rsqrtbench.c -lm
for t in infer infer-lab infer-triforce infer-triforce-dbg streamtest; do
    $CC $FLAGS -pthread -o nq2-$t main/tools/nq2-$t.c -lm
done
# tool tests: the zero-mutex handshake pool, and merge-refine's
# no-overwrite publish (run ./test-merge-refine from the repo root)
$CC $FLAGS -pthread -I main/tools -o test-handshake main/tools/test-handshake.c
$CC $FLAGS -o test-merge-refine main/tools/test-merge-refine.c
(cd main/littlenemo && sh ./build.sh)
# the plus-one pack tools and their test (build/plusone/)
sh main/tools/plusone/build-plusone.sh
# the live Glimmer engine Tensor Pets and Bolt PCHIE drive (build/glimmer-live/); CPU engine only on Linux for now
sh main/tools/build-glimmer-live.sh
echo "built all 24 nq2 tools, test-handshake, test-merge-refine, Little Nemo (main/littlenemo/bin/), the plus-one tools (build/plusone/) and the live Glimmer engine (build/glimmer-live/)"
