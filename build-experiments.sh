#!/bin/sh
# NanoQuantTwo experimental tools, Linux. Run from the repo root.
# The experiment benches and experimental engines from the
# 2026-11-23/24 sessions. None of them touches the shipped
# baseline; build.sh builds the six production tools, and
# build-all.sh builds everything in one go.
set -e
cc -O2 -std=c99 -Wall -Wextra -D_FILE_OFFSET_BITS=64 -o nq2-tensorstat main/tools/nq2-tensorstat.c -lm
cc -O2 -std=c99 -Wall -Wextra -D_FILE_OFFSET_BITS=64 -pthread -o nq2-streamtest main/tools/nq2-streamtest.c -lm
cc -O3 -march=native -std=c99 -Wall -Wextra -D_FILE_OFFSET_BITS=64 -o nq2-rsqrtbench main/tools/nq2-rsqrtbench.c -lm
cc -O2 -std=c99 -Wall -Wextra -D_FILE_OFFSET_BITS=64 -o nq2-hadamard main/tools/nq2-hadamard.c -lm
cc -O2 -std=c99 -Wall -Wextra -D_FILE_OFFSET_BITS=64 -o nq2-pq main/tools/nq2-pq.c -lm
cc -O2 -std=c99 -Wall -Wextra -D_FILE_OFFSET_BITS=64 -o nq2-additive main/tools/nq2-additive.c -lm
cc -O2 -std=c99 -Wall -Wextra -D_FILE_OFFSET_BITS=64 -o nq2-framed main/tools/nq2-framed.c -lm
cc -O2 -std=c99 -Wall -Wextra -D_FILE_OFFSET_BITS=64 -o nq2-fused main/tools/nq2-fused.c -lm
cc -O2 -std=c99 -Wall -Wextra -D_FILE_OFFSET_BITS=64 -o nq2-entries main/tools/nq2-entries.c -lm
cc -O2 -std=c99 -Wall -Wextra -D_FILE_OFFSET_BITS=64 -o nq2-correct main/tools/nq2-correct.c -lm
cc -O2 -std=c99 -Wall -Wextra -D_FILE_OFFSET_BITS=64 -o nq2-rpq main/tools/nq2-rpq.c -lm
cc -O2 -std=c99 -Wall -Wextra -D_FILE_OFFSET_BITS=64 -o nq2-logitcmp main/tools/nq2-logitcmp.c -lm
cc -O2 -std=c99 -Wall -Wextra -D_FILE_OFFSET_BITS=64 -pthread -o nq2-infer-lab main/tools/nq2-infer-lab.c -lm
cc -O2 -std=c99 -Wall -Wextra -D_FILE_OFFSET_BITS=64 -pthread -o nq2-infer-triforce main/tools/nq2-infer-triforce.c -lm
cc -O2 -std=c99 -Wall -Wextra -D_FILE_OFFSET_BITS=64 -pthread -o nq2-infer-triforce-dbg main/tools/nq2-infer-triforce-dbg.c -lm
echo "built the fifteen experimental tools (see research/EXPERIMENTS-2026-11-24.md and research/PIPELINE-2026-11-24.md)"
