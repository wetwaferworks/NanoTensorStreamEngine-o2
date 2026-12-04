# Roadmap

What is done, what is in progress, and what is next. Items here are plans, not results. Where something has been measured, the guide that holds the numbers is linked.

## Fidelity: keeping the model's intelligence at very low bits per weight

The open problem. Packing works and is fast; **fidelity at low bits per weight is not yet proven** (the Lane 4 results in [ACCEL.md](ACCEL.md), and the 7 of 10 versus 10 of 10 quiz in [ACCEL-CUDA.md](ACCEL-CUDA.md)). JD's target is full intelligence at roughly 0.2 bits per weight on average; that is a goal, not a measurement. The plan is to implement each method below in pure C, test it against the raw model, and keep the best.

| # | Method | Idea |
|---|---|---|
| 1 | Fit for outputs, not weights | calibrated, activation-aware codebooks (in the style of GPTQ, by Frantar, Ashkboos, Hoefler and Alistarh, and AQLM, by Egiazarian, Panferov, Kuznedelev, Frantar, Babenko and Alistarh; see [CREDITS.md](CREDITS.md#benchmarks-and-methods-the-documentation-cites)) that minimize layer-output error rather than weight error; the favorite |
| 2 | Critical tensors raw | keep sensitive tensors at high precision and squeeze the rest harder to hold the average; the evidence so far is that raw projections gave 25 to 30 of 32 top-1 agreement |
| 3 | Residual codebooks | a second tiny codebook that encodes the first's error |
| 4 | Shared codebooks | one cross-layer codebook plus a small per-layer delta |
| 5 | Short distillation | tune codebooks and scales only, against the raw model's logits |
| 6 | DTC plus predict | expand only low-confidence tokens to full precision; implemented for Little Nemo on CUDA ([ACCEL-CUDA.md](ACCEL-CUDA.md)), where it did not close the gap because the pack itself is lossy |
| 7 | More bits for the Mamba projections | the retention battery found the loss in the Mamba `in_proj` and `out_proj` (restoring them takes the quiz from 17 to 47 of 50). All of them at 8 bits is a 4,784.5 MiB pack that does not fit 4 GB; smaller slices and bit widths are being sized and tested ([INTELLIGENCE-RETENTION.md](INTELLIGENCE-RETENTION.md#next-give-the-mamba-projections-more-bits)); results pending. The uniform U4 / U6 / U8 packs answer part of this ([U-PACK-4-6-8-BIT.md](U-PACK-4-6-8-BIT.md)), and Lane F of the signed-format build-out tests a per-tensor mix |

### How each method will be judged

- top-1 agreement and KL divergence against the raw model over thousands of tokens;
- perplexity on a fixed text (WikiText) for Little Nemo;
- the quiz and essays side by side with raw, and small MMLU, GSM8K and ARC slices;
- a per-layer sensitivity sweep.

Every result will be published with its negatives, as Lane 4 was.

## Signed-format build-out

The plus-one experiment of 2026-11-30 ([PLUS-ONE-FORMATS.md](PLUS-ONE-FORMATS.md)) confirmed U4 / U6 / U8 as the sweet spot on fidelity per bit; no signed pack is promoted and the production ladder is unchanged. It also left three findings worth building on: the sign-sum DTC lane, the bf16 mantissa lattice at 9 bits, and the midpoint grid beating the integer grid at 5 bits. A build-out brief by Elfie (Muse Wonder), registrar, scopes the follow-on work below. All of it is planned; none of it has results yet. U4 / U6 / U8 stay the baseline in every lane.

### Tier 1: engine build-out

| Lane | Work | Passes when |
|---|---|---|
| A. Sign-sum U8 in the engine | Wire the sign-sum lane into the engine's CPU DTC path for U8 behind a lane switch, with the full-table lane unchanged; run the U8 batteries on it; measure engine tok/s, plain and speculative, against the full table on the same machine. | Zero flips on both batteries (the 29 November U8 bar: A3 117 / 110, term 47 / 45), hashes stable at 1, 4, 8 and 12 threads and across batch sizes, and engine tok/s faster than the full table. A harness-only gain does not count. The lane's hash differs from the full lane's by summation order, so that hash move goes to JD for a ruling with the evidence. |
| B. Sign-plane U layout | A U4 / U6 / U8 layout variant with the lowest code bit stored as a separate plane (one byte per 8 codes, as in the plus-one packs), new files and tags, existing packs untouched. | Reconstructed weights bit-identical to the current packs on 120 of 120 tensors, DTC parity in line, and the sign-sum lane faster than the full table on U4 and U6 with the mask now free. If U4 is still slower, the layout question is closed with evidence. |
| C. CUDA sign-sum for U8 | Starts only after A passes. Port the sign-sum lane to the CUDA DTC lane for U8, current kernels kept as baselines, with table residency against shared memory reported with occupancy. | The same gates as A on the GPU lane: parity, hash stability as the engine defines it, and engine tok/s against the CPU result and the 29 November U-series numbers. |

### Tier 2: format research

| Lane | Work | Passes when |
|---|---|---|
| D. Midpoint grids at 4 and 6 bits (U4M, U6M) | The U recipe on the midpoint grid (no exact zero) at group 128, against the existing U4 and U6; measure the cost of the missing zero level directly. | Beats its control on weight error (U4 0.12188, U6 0.02783) and has zero flips on both batteries. Either outcome settles the grid question at production widths. |
| E. Integer-grid 8+1 | Rebuild 8+1 on the integer grid with zero, the base the 9-bit lattice finding favours, with the same ratio sweep. | Beats U8 (0.00669) and, decisively, the U9 control (0.00330) on weight error, with DTC parity, zero flips and identical thread hashes. Otherwise 8+1 is closed. |
| F. Mixed packs for the 4-bit campaign | The extra bit, or the winning grid from D, only on outlier-heavy tensor classes (Mamba `in_proj` first), U4 elsewhere, with the blended bits per weight reported class by class. | Beats U4's 0.12188 and the same-size uniform control, DTC parity holds, zero flips on both batteries, identical thread hashes. |

### Tier 3: probes and forensics

| Lane | Work | Passes when |
|---|---|---|
| G. The r = 1/2 shape off the weight path | A small study of the exact-zero, exact-endpoint shape on KV cache values and activation quantization (synthetic plus one real layer), against the uniform control at the same width. | Beats the control on at least one target with parity in line; otherwise the shape is retired with evidence. |
| Forensics | Which tensors and layers drive the fragile battery items (r09, lost by three packs, and the two questions that flipped in every wrapper under S5). | A short note naming the mechanism, if one is found. |

**Parked:** stacking techniques (64-weight groups, row scales, a per-class ratio) until Lanes D to F report, since it multiplies whatever wins.

**Rules for every lane.** Output hashes identical at 1, 4 and 8 threads (12 where measured); an unstable hash is a failure. A hash move from a changed summation order is acceptable only when documented, stable across thread counts and ruled on by JD. Nothing is called lossless, retained or equivalent without its own battery. Speed is measured, never estimated, with the machine named, and harness time and engine tok/s are never blended. Nothing is promoted without JD's decision.
## Engines and lanes

- **Little Nemo CUDA lane:** done and measured; source is in `accel/` ([ACCEL-CUDA.md](ACCEL-CUDA.md)).
- **CUDA runtime for Sigma:** the lanes are verified, but there is no end-to-end GPU decode for the Sigma model yet ([ACCEL.md](ACCEL.md)).
- **SuperNemo engine:** Nemotron 3.5 Super VL 120B-A12B (512-expert MoE and a vision tower). Done and measured on a 4 GB card: GPU expert stream, expert cache, speculative decoding and early expert fetch, 0.16 to 0.19 tok/s median on the dense lane (`--gpu-mb 3000`) with the quiz subset 5 of 5 on that lane; the stream-only lane (0.025 to 0.035 tok/s) is the one with the same hash as the CPU path ([SUPERNEMO.md](SUPERNEMO.md)). **Disk reads, first step done (2026-12-01):** on the CPU lane, pinning the non-expert weights in RAM cut decode disk traffic per token by 58 to 61% and raised decode from 0.18 to 0.24 to 0.25 to 0.32 tok/s, and whole-prompt prefill cut prefill disk traffic per prompt token by 56%; both are on by default with off switches, with identical tokens ([SUPERNEMO.md](SUPERNEMO.md#runtime-options)). Unbuffered reads and the sequential-scan hint did not help and stay opt-in. Still open: a retention comparison against the raw checkpoint; the routed experts, which are still read from the pack on every lane; pinning that engages more often on a 16 GB machine (the default expert cache is now 1 GB, stepping down to 512 MB to keep pinning on, but pinning still needs about 8.2 GB free); measuring the new cache default on the real pack and on the GPU lanes; prompts longer than 295 tokens; measuring these options on the GPU lanes; and attributing a newer GPU-lane run against Round 7 before it is published.
- **GPU-accelerated quantizer:** landed on 2026-11-27 as `nq2-quantize --gpu` (GPU build only, off by default), and is in this tree. The nearest-code search for codebook fitting and packing runs on CUDA, and the output is byte-identical to the CPU path ([GPU-QUANTIZER.md](GPU-QUANTIZER.md)). The SuperVL run measured compute-bound: about 10.4 of 12 cores busy against about 28 MB/s of disk reads. Still open: the Sigma-3B timings, and moving the global-book packing pass and the residual stage onto the GPU.
- **Precision Gate:** the scratch implementation now lives in `tools/nq2-infer-triforce.c`. The `--threads 1` boundary fault was a double `pipe_pass_boundary()` call at ordinal 0 (Miss Archie's Round 6 note), fixed by counting consume ticks so the boundary runs once per pass; verified after the transplant on the POSIX path at `--threads 12` and `--threads 1`, both producing the packed Sigma anchor token 122388 ([PRECISION-GATE.md](PRECISION-GATE.md)). The Windows fused worker still always expands.
- **Per-pack calibration of the DTC predict thresholds:** `dtc_margin` (0.5) and `dtc_entropy` (4.0) are hand-picked heuristics from one pack and a ten-question quiz ([ACCEL-CUDA.md](ACCEL-CUDA.md#dtc-by-default-predict-decides-expand)). Derive them per pack instead: measure, over a fixed prompt set, how often a DTC step's top-1 differs from full expansion at each margin and entropy, choose the thresholds that meet a stated disagreement budget, and ship them with the pack the way the Precision Gate ships its calibration.
- **OpenCL Nemotron forward:** the OpenCL lanes have no Nemotron forward in the Little Nemo build; calibration rejects them.

## Verification

- **ThreadSanitizer:** done for the self-contained zero-mutex pool, the DTC adversarial suite, and the Little Nemo unit suites that need no private checkpoint. Receipt and runner are in [docs/tsan/](tsan/RECEIPT-2026-11-27.md) ([ZERO-MUTEX.md](ZERO-MUTEX.md)).
- **Tokenizer-based Little Nemo eval:** done as a harness. A committed original passage (140 official-tokenizer ids), a first-divergence / top-1 / top-5 / perplexity scorer, and `test_tokeneval` score quality on decoded text under teacher forcing, not on the top-1 of one step. Live 9B runs are opt-in ([LITTLE-NEMO-TOKENEVAL.md](LITTLE-NEMO-TOKENEVAL.md)).
- **Scaler cache:** the Python wrapper's scaled-image cache is a lock-free snapshot dictionary; the one `threading.Lock` in the tree is gone ([ZERO-MUTEX.md](ZERO-MUTEX.md)).

## Documentation

- Keep [CREDITS.md](CREDITS.md) current as people and assistants join.
- **Little Nemo quiz record:** done. Exact prompts, first-line grading and a path-free runner are in [LITTLE-NEMO-QUIZ.md](LITTLE-NEMO-QUIZ.md) and `littlenemo/tests/quiz/`.

## Research to review

- **Shifter Quantization (SQ and SHI).** Yufeng Huang, Columbia University. Paper: [arXiv:2611.33080](https://arxiv.org/abs/2611.33080); code: https://github.com/yufenghuang/shifter. It appends and shifts shared bits so groupwise low-bit packs can run on the GPU's native INT8 and INT4 units across the whole dot product. The paper reports higher prefill throughput and lower WikiText-2 KL than llama.cpp Q2_K at 2 bits, groupwise-integer baselines at 4 bits, and online FP8 at 8 bits. Our question: does it improve retention or speed for NanoTensor packs on a 4 GB RTX 3050 Ti, where decode is bound by memory bandwidth? It is also relevant to keeping Mamba `in_proj` rows at 8 bits. Added 2026-11-28 at JD's request, to read in full and discuss before any work starts.

See also [CONTRIBUTING in the README](../../README.md#contributing).