# Error-path leak regression harness

`test-leak-repro.sh` keeps the thirteen error-path leak reproducers
from Crew S's formal independent verification (2026-12-10, item 8) as
permanent regression instruments for the command-line tools.

## Background

Crew S exercised the review run's open items with dedicated cases and
found that several tools leaked memory on error exits after successful
(or partially successful) loads:

- `nq2_glimmer_infer` / `nq2_glimmer_live`: the loaded model was not
  released on in-mode error returns (runids validation, encode
  failure, forward_pass failure, validate reference open/read/write
  failures, per-pack failures) — up to 140,950,016 bytes in 586
  allocations on the validate reference-open failure.
- `model_load` itself (both glimmer tools): on pack-admission and
  norm-load failures the partial model (checkpoint index, pack table,
  norm arrays) stayed allocated.
- `gtok_load` (shared header `main/tools/glimmer_tok.h`): the
  tokenizer file buffer was freed only on success; a wrong-vocab-count
  tokenizer leaked 17,078,293 bytes in 1 allocation.
- `nq2_uconv_glimmer`: the checkpoint index was not released on the
  enumeration exits (missing / not-BF16 / not-a-matrix tensor,
  shape-count mismatch, nothing-to-convert, `--max-tensors 0`).
- `nq2_udec_conv`: the checkpoint index and pack table were not
  released on early exits in all three modes, including the from-pack
  admission (deep check) failure.

Every leaking path is a one-shot process exit in a command-line tool;
the resident engine's serve loop already handled forward failures
without exiting and was never affected. The leaks cost exit-time
memory in short-lived invocations and LeakSanitizer cleanliness; they
were not correctness or security issues.

Fixes (one commit per fix unit, on `verify-s-leak-fixes`, merged into
main under Gizmo's Wave Acceptance Directive section 2, JD
authorized 2026-12-10):

- `33e839d` glimmer_tok: free the tokenizer file buffer on gtok_load failure exits
- `9e37d46` nq2_glimmer_infer: release the model on every error exit
- `731809b` nq2_glimmer_live: release the model on every error exit
- `23e0fcb` nq2_uconv_glimmer: release the checkpoint index on enumeration exits
- `c69c2b8` nq2_udec_conv: release the checkpoint index and pack table on early exits

## The harness

`test-leak-repro.sh` (this directory) builds `nq2_glimmer_infer`,
`nq2_glimmer_live`, `nq2_uconv_glimmer`, `nq2_udec_conv` and
`u_wide_test` with GCC AddressSanitizer + UndefinedBehaviorSanitizer
(leak detection on) into a scratch directory, regenerates the
synthetic fixtures with `leak_repro_fixtures.py`, and runs the
thirteen reproducers. A case passes only if the tool exits with its
true exit code AND emits no sanitizer report. The harness exits
nonzero if any case fails.

It stands alongside `make check`, not inside it: `make check` builds
without sanitizers and cannot see leaks, so the leak gate is this
script, run after any change to the four tools or `glimmer_tok.h`.

Run it:

```
cd main/tools/plusone
./test-leak-repro.sh        # a few minutes; KEEP_WORK=1 keeps scratch
```

## The thirteen cases

| # | Invocation (fixtures under a scratch dir) | True exit | Path exercised |
|---|---|---|---|
| 1 | `nq2_glimmer_infer --ckpt leak-ckpt-synth runids 999999999` | 1 | runids argument validation after load |
| 2 | `nq2_glimmer_infer --ckpt leak-ckpt-synth bogusmode` | 2 | unknown-mode exit after load |
| 3 | `nq2_glimmer_infer --ckpt leak-ckpt-synth runids 5` | 1 | forward_pass failure (tensor not in checkpoint) |
| 4 | `nq2_glimmer_infer --ckpt leak-ckpt-synth-nonorm runids 5` | 1 | model_load partial-load failure (missing layer-51 norm) |
| 5 | `nq2_glimmer_infer --ckpt leak-ckpt-synth validate --ref /nonexistent-ref.bin` | 1 | validate reference-open failure |
| 6 | `nq2_glimmer_infer --ckpt leak-ckpt-badtok runids 5` | 1 | gtok_load vocab-count failure |
| 7 | `nq2_glimmer_live --ckpt leak-ckpt-synth runids 999999999` | 2 | runids argument validation after load |
| 8 | `nq2_glimmer_live --ckpt leak-ckpt-synth runids 5` | 1 | forward_pass failure |
| 9 | `nq2_glimmer_live --ckpt leak-ckpt-synth bogusmode` | 2 | unknown-mode exit after load |
| 10 | `nq2_uconv_glimmer --ckpt leak-ckpt-missing --stats-only` | 1 | enumeration failure (no lm_head) |
| 11 | `nq2_uconv_glimmer --ckpt leak-ckpt-tiny --stats-only --max-tensors 0` | 2 | n<=0 enumeration exit |
| 12 | `nq2_udec_conv --ckpt leak-ckpt-missing --model glimmer --stats-only` | 1 | enumeration failure |
| 13 | `nq2_udec_conv --from-pack uniform-corrupt.nq2 --stats-only` | 1 | from-pack admission (deep check) refusal |

Fixtures (`leak_repro_fixtures.py`, self-contained): minimal
safetensors checkpoints (tiny / missing / not-BF16), a sparse
Nemotron-shaped checkpoint (209 real norm tensors; embed/lm_head as
sparse regions, 5.38 GB logical, ~2.7 MB on disk), the same with one
norm dropped, and synthetic tokenizers of exactly 200,000 and 131,072
vocab entries. The corrupted pack in case 13 is the payload-flipped
U12 pack written by `u_wide_test`'s own battery (generation-hash
mismatch on deep check).
