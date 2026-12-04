# Testing

Every suite in the tree, what it needs, and how to run it. Suites exit nonzero on failure. Weights are never in the repository, so suites that need a real checkpoint or pack take its path on the command line.

## Build first

| Script | Builds |
|---|---|
| `build.bat` / `build.sh` (repo root) | all 24 tools in `tools/`, the tool tests `test-handshake` and `test-merge-refine`, Little Nemo with its suites, and the plus-one tools with `pk_test` (into `build/plusone/`); the threaded tools need a POSIX-thread MinGW on Windows |
| `tools/plusone/build-plusone.bat` / `build-plusone.sh` | the plus-one tools alone, with `u_dtc_sgn`, `mk_u` and `pk_test`'s U4 / U6 / U8 cross-check against the U-series header `tools/plusone/u_pack.h` |
| `build-all.bat` / `build-all.sh` | the one-click name for the same build |
| `build-experiments.bat` / `build-experiments.sh` | the research-tool subset |
| `littlenemo/build.bat` / `build.sh` | `nemo-engine`, `nemo-inspect`, 13 suites and the fixture builder `mk_fixtures` into `littlenemo/bin/` |
| `accel/build-accel.bat` / `build-accel.sh` | the accel suites, `ntse-accel-bench` and the Little Nemo accel smoke into `accel/bin/` (no GPU SDK needed; vendor runtimes load at run time, and with no GPU the suites run on the CPU reference) |
| `accel/build-gpuconv.bat` | the Ozaki II GPU converters and `test_gc_pick` into `build/gpuconv/` (no CUDA SDK needed to build; NVRTC loads at run time; without a GPU the converters run on the CPU) |
| `littlenemo/gui/native/build.bat` / `build.sh` | the C scaler library and `test_nemo_scale` |
| `parakeet/build.bat` | `parakeet-c.exe` and `parakeet-tests.exe` |

## Little Nemo C suites (`littlenemo/bin/`)

| Suite | Needs | Checks |
|---|---|---|
| `test_mamba` | nothing | Mamba-2 conv, SSM step and gated norm against hand-computed values |
| `test_attn` | nothing | GQA attention decode with closed-form softmax weights |
| `test_tokenizer <fixture.json>` | `tests/fixture_tokenizer.json` | JSON reader and BPE against a hand-built fixture, malformed-input refusals |
| `test_tokenizer_split <tokenizer.json>` | the real `tokenizer.json` | the pre-tokenizer split and `ignore_merges` path |
| `test_guards` | nothing | geometry guards at the mamba entry points, the gated norm's anti-hang floor, attention NaN propagation |
| `test_loader <checkpoint_dir>` | a checkpoint dir | synthetic loader checks, then fingerprints on real weights (the regression anchors) |
| `test_forward <checkpoint_dir>` | a checkpoint dir | truncated 15-layer forward: finite, reset-reproducible, token-sensitive |
| `test_hostile <refuse\|i32> <dir>` | crafted fixture dirs (`mk_fixtures` writes them) | hostile checkpoints are refused cleanly |
| `test_coherence <checkpoint_dir> <dtype_dir>` | a partial checkpoint and a wrong-dtype dir | whole-geometry validation and state-commit coherence |
| `test_par <checkpoint_dir> [lanes] [layers]` | a checkpoint dir | multi-lane forward is memcmp-identical to the single-lane reference |
| `test_simd <checkpoint_dir> [layers]` | a checkpoint dir | the opt-in AVX2 path: deterministic, faithful to scalar, dispatch proven by entry counters |
| `test_prefill <checkpoint_dir> [layers]` | a checkpoint dir | layer-major prefill is bit-identical to token-by-token stepping, across a chunk boundary |
| `test_tokeneval <fixture.json>` | `tests/fixture_tokenizer.json` | tokenizer-based eval scorer (top-1, top-5, first divergence, perplexity) and fixture encode/decode; no checkpoint |

```
cd littlenemo
build.bat
bin\test_mamba.exe && bin\test_attn.exe && bin\test_guards.exe
bin\test_tokenizer.exe tests\fixture_tokenizer.json
bin\test_loader.exe <checkpoint_dir>
```

### Fixture-driven suites

`test_hostile`, `test_coherence` and `test_prefill` used to be skipped on a machine without hand-made fixtures. `mk_fixtures <checkpoint_dir> <out_dir>` (pure C, built by `build.bat`) now writes everything they need from the checkpoint you already have; no weights are copied or downloaded, and the output belongs outside the repository.

| Fixture | What it is | Used by |
|---|---|---|
| `hostile/refuse-*` (ten files) | tiny crafted safetensors: short header, zero header, huge header, truncated name, negative shape, size wrap, reversed offsets, span mismatch, short payload, unknown dtype | `test_hostile refuse` (each must be refused with a named reason) |
| `hostile/i32` | an int32 tensor where a float tensor is required | `test_hostile i32` |
| `dtype/model.safetensors` | a **sparse** file (1.2 GB long, almost nothing written) that declares the embeddings as bf16 and layer 0's norm as int32, with no model data | `test_coherence` (whole-geometry validation) |
| `partial/` | hard links (symlinks off Windows) to the first two shards of the checkpoint: layers 0 to 32 only | `test_coherence` (state-commit coherence on an incomplete checkpoint) |

`littlenemo/tests/run-fixture-suites.bat <checkpoint_dir> [fixture_dir]` (`.sh` beside it) builds the fixtures, runs `test_hostile` eleven times, `test_coherence` and `test_prefill`, and ends `fixture suites: ALL PASS` or `FAILURES`. Fixtures made from a private checkpoint stay private: keep the fixture directory out of git.

## NTSE tool tests (repo root)

| Test | Run | Checks |
|---|---|---|
| `nq2-dc-adv` | `nq2-dc-adv` (no arguments; built by `build.bat`) | the dictionary-compute adversarial suite: 23 HOLD, 0 BREAK, with FNV anchors; ends `suite done.` |
| `tools/test-dc-hardening.sh` | `sh tools/test-dc-hardening.sh` | `nq2-dc` refuses a NaN book, a shard whose span contradicts its shape, and other malformed input with a nonzero exit and a named reason |
| `tools/test-streamtest-truncation.sh` | `sh tools/test-streamtest-truncation.sh` | `nq2-streamtest` treats an incomplete pack as a hard failure and never publishes an accumulator for it (sequential and one pipelined configuration) |
| `test-handshake` | `test-handshake [nworkers] [rounds]` (built by `build.bat`) | the zero-mutex compute pool and claim words; the reduced-output hash matches the serial reference at every worker count |
| `test-merge-refine` | `test-merge-refine [path-to-nq2-merge-refine]` (built by `build.bat`; run from the repo root) | `nq2-merge-refine` builds a reproducible expanded pack from two synthetic packs, and refuses without touching anything when any output or staging file already exists |
| `pk_test` | `build\plusone\pk_test.exe <temp-dir>` (`build/plusone/pk_test` on Linux) | the plus-one formats: the three ratio shapes value for value, r = 1/4 equal to the uniform midpoint grid, nearest rounding and its tie rules, block packing, refusal rules, output identical at any thread count, and damaged or truncated packs refused; with `u_pack.h` it also checks the generic U code against the U4 / U6 / U8 header. Ends `pk_test: N PASS, 0 FAIL` |
| `pk_dtc` and `pk_check` smoke | `pk_mk <out.nq2> S5:1/4`, then `pk_check <out.nq2>` and `pk_dtc --pack <out.nq2> --threads T` at several T | a synthetic pack validates, every DTC lane passes parity against fp64, and each lane's output hash is the same at every thread count |
| `u_dtc_sgn` smoke | `mk_u <out.nq2> 4|6|8`, then `u_dtc_sgn --pack <out.nq2> --threads T` | the sign-sum lane on a U pack with short groups and partial blocks: parity and thread-independent hashes |
| `littlenemo/tests/retention/test_retention_grade.py` | `python littlenemo/tests/retention/test_retention_grade.py` | every gold answer in the retention battery passes its own grader, abstentions and instruction rules behave, and turn-end items keep their escaped newline for the probe |
| pinned anchors | see [INFERENCE-TOOLS.md](INFERENCE-TOOLS.md#pinned-anchors) | the engines' reference outputs on the frozen baseline pack |

## Accel suites (`accel/bin/`)

| Suite | Run | Checks |
|---|---|---|
| `test_accel_guard` | `test_accel_guard` | hostile inputs, the budget, and `NTSE_ACCEL_DISABLE=1` forcing the CPU lane; any machine |
| `test_accel_kernels` | `test_accel_kernels [--lane cuda\|igpu\|gpu-cl\|all] [--big]` | per-kernel correctness of every present lane against the CPU reference, plus repeated-run determinism |
| `test_accel_stream` | `test_accel_stream [--lane L]` | the GPU side of the Tensor Handshake: 1, 2 and 3 pinned slots, inline and with the stager thread |
| `test_accel_real <v1.nq2> <v1.nq2book> <shard> [...] [--match S]` | needs the real pack and shards | the lanes on real packed tensors |
| `test_accel_linear` | `test_accel_linear [--lane L]` | the bf16 projection kernel Little Nemo routes to |
| `test_accel_plan` | `test_accel_plan [--lane L]` | the prepared stream plan: every (op, slots 1 to 4, batch 1 and 3, pinned and pageable) run bit-identical to the resident path and the CPU |
| `test_nemo_forward_accel <checkpoint-dir> [--lane L]` | a checkpoint dir | Little Nemo's truncated forward with projections on a lane, against the CPU run and the frozen anchor |

## Ozaki II GPU converters (`build/gpuconv/`)

Build with `accel/build-gpuconv.bat`. No CUDA SDK is needed to build; the CUDA driver and NVRTC load at run time. Without a GPU the converters run on the CPU. The pick test uses the GPU when one is present; `--cpu-only` checks the host path without it. Figures and the exactness argument: [GPU-QUANTIZER.md](GPU-QUANTIZER.md).

| Test | Command | What it checks |
|---|---|---|
| `test_gc_pick` | `build\gpuconv\test_gc_pick.exe` (`--heavy` for the larger set) | GPU scale picks against the CPU search, and pack bytes with GPU picks vs CPU picks; 24,480 checks on the light run, 114,000 with `--heavy`, both 0 failed when last measured |
| `u_conv_test` | `build\plusone\u_conv_test.exe` | the converter header itself (CPU): 72,108 checks, 0 failed |

## Exact int8 sums (`accel/int8/`)

Build with `accel/int8/build-int8.bat` or `build-int8.sh`. The CPU path is the reference; GPU lanes load at run time.

| Test | Command | What it checks |
|---|---|---|
| `test_i8` | `test_i8 [--threads N] [--quick]` | every result against a naive int64 oracle, hashed; C at 1 and 4 threads, and every present GPU lane with the fast kernels on and off. The full suite hash is `67f3cca710082c0eef6fd1dd17d058f7f81e7af56e70a0ceca13d29a1df0a745` (47 cases); `--quick` is `5cb980f559b0e29403c2fdc76333e3e80b94762a50b53513bce6daffa952e931` (46 cases) |
| `test_i8_cudasrc` | `test_i8_cudasrc` | NVRTC compiles the CUDA source for several SMs, and the PTX uses `dp4a` |
| `test_i8_vkdecl` | `test_i8_vkdecl` | the hand-written Vulkan declarations match `vulkan.h` (needs the Vulkan headers) |

| `test_nemo_gpu_layers <ckpt> <pack.nq2> [tokens] [layers] [dtc\|full\|all]` | CUDA, an unpacked checkpoint of the pack and the pack | per-layer residuals and logits of each CUDA lane against the CPU reference, with the argmax: DTC under 3e-2, FULL under 1e-3, logits under 5e-2 (reasoning in the source); `NEMO_GPU_GEMV_FULL=exact` runs the exact FULL path |
| `test_nemo_prefill <ckpt> <pack.nq2> [tokens]` | CUDA, checkpoint and pack | batched prefill equals stepped decode bit for bit, DTC and FULL |
| `test_nemo_hostsplit <ckpt> <pack.nq2> [steps]` | CUDA, checkpoint and pack | the host lanes (`--host-threads`) give bit-identical confidence at 1 to 8 lanes |
| `test_nemo_tokpipe <tokenizer.json>` | the real tokenizer | every safe cut gives the one-shot ids; the pipelined encoder matches over many lengths |
| `test_nemo_pack_ident` | nothing | pack identity checks of the manifest |

Bench tables and what the numbers mean: [ACCEL.md](ACCEL.md). The CUDA lane's per-layer verification (`test_nemo_gpu_layers`) is covered in [ACCEL-CUDA.md](ACCEL-CUDA.md#verification).

## GUI suites (Python, `littlenemo/tests/`)

Run each from `littlenemo/tests`, for example `python test_gui_protocol.py`. They use the fixture engines (`fake_engine.py`, `mock_engine.py`), need no weights, and exit nonzero on failure.

| Suite | Checks |
|---|---|
| `test_gui_protocol.py` | protocol v2 and v3 parsing, escapes, percent-encoding, size limits |
| `test_gui_client.py` | the engine client over pipes and TCP, send gating |
| `test_gui_media.py` | attachment inspection: limits, extension versus leading bytes, video frames |
| `test_gui_stats.py` | the stats model and the thinking-line headline |
| `test_gui_settings.py` | INI read and write, comment preservation, validation, the CUDA options (blank passes no flag, flags reach only a `cuda` engine) |
| `test_gui_about.py` | the About and credits text, and that it agrees with the README and `docs/CREDITS.md` (order and wording) |
| `test_gui_icons.py` | icon packs, manifests, mascots and theme packs; **needs the C scaler built** (otherwise it stops with `KeyError: 32` at the `theme-strip:pixel` check) |
| `test_gui_scale.py` | the ctypes scaler front end |
| `test_gui_ui_smoke.py` | the Tk window, driven through `--demo smoke`, `unavailable`, `resize` and `sizes`, plus `--demo live` against a fixture engine (needs a display) |

`python gui/nemo_chat.py --demo sizes --shots DIR` opens the window at several sizes (minimum, 1003x701, 1280x720, 1366x768, 1600x900, maximized, and 1000x700 and 900x600 forced below the minimum) with the stats panel open and a three-line message, and checks that the composer stays clear of the stats panel and the window edge and that the send button is whole; it writes `30-size-*.png`.

`python gui/nemo_chat.py --demo composer --shots DIR` (needs a display) checks the multi-line input bar (placeholder on the first line, growth to six lines, scrolling, word wrap), that the About and Settings dialogs fit on the screen, and writes the screenshots.

```
cd littlenemo/gui/native && build.bat && test_nemo_scale.exe && cd ../../tests
python test_gui_icons.py
```

`littlenemo/gui/native/test_nemo_scale` is the C test for the scaler (`ALL PASS`).

## Console tools (Python, `tools/`)

| Suite | Run | Checks |
|---|---|---|
| `tools/test_nq2_chat.py` | `python tools/test_nq2_chat.py` | the "Chat with SuperNemo..." logic: pack prefix and checkpoint lookup, the engine command line (CPU lane by default, GPU lane only when asked), refusals in plain language; no weights needed |
| `tools/test_nq2_gui.py` | `python tools/test_nq2_gui.py` | the option rules and command line, progress parsing, the job runner (a fake converter: success, failure, Stop, missing exe), settings kept outside the repo; **with a built `nq2-quantize`** (beside the script, in the repo root, on PATH or in `NQ2_QUANTIZE`) it also quantizes a small synthetic safetensors at 1, 6 and 12 threads in three recipes and requires the `.nq2`, `.nq2book` and `.nq2manifest` to be hash-identical, then drives the dialog through one run (needs a display) |

## Parakeet suites

| Suite | Run | Checks |
|---|---|---|
| `parakeet-tests.exe <model-dir>` | `bin\parakeet-tests.exe %PARAKEET_MODEL%` | 16 unit tests (FFT, GEMM at 1 and 8 threads, pool, resampler, WAV, mel, SPM, checkpoint dims) |
| `parakeet/tests/stdio_smoke.py` | `python parakeet\tests\stdio_smoke.py` | READY, PING, FILE, START and STOP, QUIT over `--stdio` (needs the model and its `samples\`) |
| `parakeet/tests/gui_dictation_test.py [wav] [ref.txt]` | `python parakeet\tests\gui_dictation_test.py <wav> <ref.txt>` | the mic button end to end, with a reference WAV replayed as the microphone (needs a display, the model, and a UTF-8 reference text without a byte-order mark) |

## SuperNemo suites (`supernemo/`, built by `supernemo\build.bat`)

The suites run on tiny random-weight packs written by `sn_mktiny DIR` (add `--mtp` for the MTP head) and `nq2-quantize` with the recipe in [supernemo/README.md](../../experiments/supernemo/README.md#build-and-test) (no checkpoint is needed or shipped);
`test_sn_pqk` and `test_sn_cuda` also take a few real-shaped tensors written by `nq2-quantize` from any checkpoint.

| Suite | Checks |
|---|---|
| `test_sn_moe`, `test_sn_image` | the MoE block math and the image preprocessing |
| `test_sn_pqk PREFIX SHAPES` | the packed matrix kernels: multi-vector direct equals single-vector bit for bit, DTC independent of vector count, row split and file or RAM source, DTC within float noise of direct |
| `test_sn_cuda PREFIX SHAPES` | the GPU DTC kernels are bit-identical to the CPU DTC; the VRAM cache tier uploads and drops cleanly |
| `test_sn_model PREFIX SHAPES CONFIG` | the forward pass: deterministic, reset-reproducible, identical at 1 to 12 lanes |
| `test_sn_spec PREFIX SHAPES CONFIG` | on the tiny MTP pack (`sn_mktiny DIR --mtp`): DTC bounds (3e-2 per layer, 5e-2 on logits, argmax equal), fused steps equal single steps, rollback, speculative output token-identical to greedy |
| `test_sn_cache PREFIX SHAPES CONFIG` | the logits hash is identical with the expert cache off, roomy, evicting, single-lane and with the VRAM tier |
| `test_sn_vision PREFIX SHAPES CONFIG` | the RADIO tower against a double-precision reference |
| `test_sn_r32 PREFIX SHAPES CONFIG` | the read options (pinning, whole-prompt prefill, unbuffered reads, fp32 router) alone and together at 1, 4 and 8 lanes: every logit hash equal to the default path; the byte counters show each option doing its job; the pinning memory check at its edges; the default cache's step from 1,024 to 512 MB; whole-prompt prefill on by default |
| `test_sn_dread [DIR]` | the unbuffered reader: alignment and splitting logic, reader against fread, every read site bit-identical to the default path |
| `test_sn_cmdloop` | the engine's real command loop: every line fits its allocation, a RESET queued mid-turn is adopted (Round 7 review regression) |
| `test_sn_cuda_close [budget_mb]` | GPU only: closing the CUDA lane releases the primary context and unloads NVRTC; SKIP and exit 0 without a GPU |
| `tests/test_sn_engine_pending.sh`, `tests/test_sn_build_bat.sh`, `tools/test-quantize-warnings.sh` | Linux: the real `sn-engine` loop under ASan for the pending-command overflow (SKIP without `testdata/tiny/tiny.nq2`); `build.bat` stops on a failed compile; `nq2-quantize.c` has no unused functions |
| `sn_packcheck`, `sn_preflight` | a finished real pack: every block readable and in range; geometry and tensor coverage against the real model (so `sn_preflight` reports `LANGUAGE PATH NOT WHOLE` on a tiny pack) |
| `test_sn_pack_manifest [PREFIX]` | hostile manifests (unknown kind, wrong block size, no trailing `end`) are refused; optional gate lines are accepted (tiny pack) |

## Known issues and test notes

Checked on 2026-12-01 at the head of the local tree, on an Intel Core i5-12450H (Windows, MSYS2 gcc) and under WSL (Linux).

| item | what happens | status |
|---|---|---|
| `test_sn_spec` on the plain tiny pack | 8 of 234 checks fail: the pack has no MTP head, so there is nothing to draft with | test setup, not an engine issue: on the tiny MTP pack (`sn_mktiny DIR --mtp`) it passes 234 of 234 |
| `sn_preflight` on a tiny pack | `LANGUAGE PATH NOT WHOLE` | by design: it checks the real model's geometry; use it on a real pack |
| `test_gui_icons.py` without the C scaler | stops with `KeyError: 32` at the `theme-strip:pixel` check | needs `littlenemo/gui/native` built first; with the scaler built it is ALL PASS |
| `tests/test_sn_engine_pending.sh` | prints SKIP | needs a tiny pack at `testdata/tiny/tiny.nq2` |
| `test_sn_xstream`, `test_sn_cuda`, `test_sn_cuda_close` | not run since the 2026-12-01 changes | **pending**: they need the GPU, which was busy with other work; `test_sn_cuda_close` has never been run on a GPU |
| `SN_XS_BIGREAD`, `SN_XS_READAHEAD`, `SN_XS_OVERLAP` | off by default | **no test of their own yet** |
| whole-prompt prefill above 295 prompt tokens | not measured | **pending** |
| the 1,024 MB expert cache default on the real pack | 06c81aed matched at 1,024 MB (1, 4 and 8 threads) and at 512 MB (4 and 8 threads); abbdad97 matched at both cache sizes (8 threads) and on the GPU lane at 1,024 MB. Pinning fell back (4.2 to 6.2 GB free). Decode 0.2406 tok/s unpinned at the default, 8 threads, 17-token reply, real-world on an Intel Core i5-12450H. The 32-token run was not repeated at 1 and 4 threads. | done 1 December |

Results at that head: SuperNemo build 0 warnings; `test_sn_r32` 251 checks, 0 failed; `test_sn_dread` 119,283,247 checks, 0 failures; `test_sn_spec` 234 / 0 on the MTP pack; `test_sn_model` 43 / 0; `test_sn_cache` 14 / 0; `test_sn_cmdloop` 4 / 0; `test_sn_pack_manifest` 19 / 0; `test_sn_moe` 15 / 0; the GUI suites and `tools/test_nq2_chat.py` all pass (with the scaler built); on Linux `pk_test` 1,354 / 0, `test_sn_build_bat.sh` and `test-quantize-warnings.sh` ALL PASS.

After the expert cache default change (1,024 MB, stepping down to 512 MB): SuperNemo build 0 warnings; `test_sn_r32` 341 checks, 0 failed (the 251 before plus the step-down cases at 1, 4 and 8 lanes); `test_sn_dread` 119,283,247 checks, 0 failures; `test_sn_spec` 234 / 0 on the MTP pack; `test_sn_model` 43 / 0; `test_sn_cache` 14 / 0; `test_sn_pqk` 2,016 / 0; `test_sn_cmdloop` 4 / 0; `test_sn_pack_manifest` 19 / 0; `test_sn_moe` 15 / 0; `test_sn_image` 8 / 0; `tools/test_nq2_chat.py` and `test_gui_about.py` pass.

## Little Nemo tokenizer-based eval

Quality on a fixed passage of text, not the top-1 of one diffusion denoiser step: [LITTLE-NEMO-TOKENEVAL.md](LITTLE-NEMO-TOKENEVAL.md). The unit suite needs no checkpoint:

    bin\test_tokeneval.exe tests\fixture_tokenizer.json

A tokenizer-only gold-id check and a teacher-forced live run need a local official tokenizer.json (and, for the live path only, a checkpoint). No model path is stored in the tree. Live runs default to one thread.

## Little Nemo quiz

The 10-question smoke quiz (raw 10 of 10 at about 0.07 tokens/s; compressed pack 7 of 10) is recorded in [LITTLE-NEMO-QUIZ.md](LITTLE-NEMO-QUIZ.md). The grader unit test needs no checkpoint:

    python littlenemo/tests/quiz/test_quiz_grade.py

A live rerun needs a local Nemotron Nano 9B v2 tree and, for the pack path, a local .nq2. See the guide for the command lines. No model path is stored in the tree.

## Sanitizers and thread checking

The C suites run silent under ASan and UBSan (a review pass in 2026-11-24). ThreadSanitizer receipts for the self-contained zero-mutex engines and Little Nemo unit suites are in [docs/tsan/](tsan/RECEIPT-2026-11-27.md); rerun with `./docs/tsan/run-tsan.sh` on Linux or WSL. See [ZERO-MUTEX.md](ZERO-MUTEX.md) for what that record covers and what it leaves out.
