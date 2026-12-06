# CUDA extraction - Nov 29 2026

NTSE uniform U4 / U6 / U8 packs on the RTX 3050 Ti Laptop GPU (4 GB, sm_86, 192 GB/s theoretical VRAM bandwidth, PCIe measured at 12.9 GB/s). This covers lanes P1 through P5, all complete, including the P2 retention gate. The ukern2 kernels are untouched and served as the baseline in every comparison. Nothing was committed, pushed or changed in any default. gate.ps1, cpucap.ps1 and pchie_nanoquant.exe were not touched.

## The short version

- **Code extraction is not what limits the speed.** Every P1 extraction variant (aligned 32/64/128-bit loads, magic-float decode, U6 funnel shift, three-word blocks) is bit-identical to ukern2 and lands within ±5% of it, which is the noise floor. The U6 warp-cooperative, vector-load and generic bitstream variants are slower (0.90x, 0.93x and 0.66x).
- **The real limit was the activation (X) loads.** Each lane reads X as a float4 at a 64-byte stride, so one LDG.128 touches about 16 L1 lines. That capped every width at roughly 240 G weights/s. Having R rows per warp reuse the same X registers ("body R") removes the cap and stays bit-identical, because the per-row arithmetic does not change.
- **Full sweep, 120/120 tensors at B=1, all bit-identical to ukern2:**

  | Width | Kernel | Before | After | Speedup |
  |---|---|---|---|---|
  | U4 | r4_d2r4 | 117 GB/s | 168 GB/s | 1.43x |
  | U6 | r6_d0r4 | 162 GB/s | 172 GB/s | 1.06x |
  | U8 | r8_d2r2 | 179 GB/s | 180 GB/s | 1.005x |

  All three meet or beat the targets (U4 100-150, U6 120-150, U8 about 165 GB/s).
- **Batched passes (B = 2-8) gain the most:** 1.3-2.3x per kernel. In the engine:
  - Prefill is 1.66x faster on U4, 1.40x on U6 and 1.28x on U8.
  - Speculative decode is +23%, +11% and +6% faster.
  - Spec and plain tokens stay IDENTICAL.
- **P4 adaptive verify depth.** It chooses k to maximize expected committed tokens per millisecond, using the measured pass times T(B) and a running acceptance estimate. On top of the new kernels it adds +12% (U4), +10% (U6) and +6% (U8). Against the morning baseline, speculative decode is now:

  | Width | Morning baseline | Now | Gain |
  |---|---|---|---|
  | U4 | 5.90 tok/s | 8.11 tok/s | +37% |
  | U6 | 3.47 tok/s | 4.23 tok/s | +22% |
  | U8 | 2.70 tok/s | 3.03 tok/s | +12% |

- **Plain one-token decode is PCIe-bound and the new kernels cannot speed it up.** The streamed weight bytes per token, divided by the measured 12.9 GB/s, already account for 95% (U4) and 99% (U6, U8) of the pass time.
- **P5 then cut the bytes.** Keeping the largest layers resident (instead of the first ones) and keeping 2 staging slots streams 7.6% / 6.4% / 4.0% fewer bytes per token (U4 / U6 / U8). It also interleaves the streamed layers, so the copy engine stays busy while resident layers compute. Results:

  | Width | Plain decode | Speculative decode | B=8 verify pass |
  |---|---|---|---|
  | U4 | 6.17 → 7.02 tok/s (+14%) | 8.11 → 9.78 tok/s (+21%) | 212 → 145 ms (−32%) |
  | U6 | 3.19 → 3.40 tok/s (+7%) | 4.23 → 4.71 tok/s (+11%) | 348 → 295 ms (−15%) |
  | U8 | 2.14 → 2.22 tok/s (+4%) | 3.03 → 3.19 tok/s (+5%) | 488 → 451 ms (−8%) |

  Tokens are IDENTICAL throughout. Against this morning's baseline, speculative decode is now **+66% (U4), +36% (U6), +18% (U8)**.
- **Deeper buffering is not worth the VRAM here.** Triple buffering, 4 or 8 slots, and byte caps all cost resident layers, and every extra slot puts one more layer on PCIe per token.
- **P2 (relaxed offset factoring): discard.** It passes A3 retention, with 141/141 generated token sequences identical to the strict run at U4, U6 and U8. But it fails the strict numeric gate and the Inf case, and gives no speed gain over the bit-identical body R. It stays documented as its own labelled arithmetic lane and is not merged.

## Method

- **Bench harness (ukx_bench).** For each tensor it decodes on the host and builds an fp64 reference from 8 seeded activation vectors. It checks:
  - bit-identity against ukern2 (NaN-aware);
  - relative L2 error against fp64;
  - B-invariance (B=8 vs 5+3 vs 3+3+2).
  
  Timing uses the median of CUDA events after a 100 ms warm-up. The pass rule is "B-invariant and rel ≤ 1e-6".
- **Synthetic edge-case tensor (64×576).** It holds normal groups, f16-underflow groups, all-zero groups, subnormal scales and a short trailing group of 64. The X input contains Inf, NaN and subnormals, and the NaN/Inf class of each output must match ukern2.
- **Per-shape first, then the full sweep.** Seven representative shapes come first; then all 120 tensors of each pack.
- **Static analysis: cuobjdump SASS.** It gives registers, occupancy, local memory and the instruction mix of the main loop. Nsight Compute is installed, but `ncu` returns ERR_NVGPUCTRPERM. Lifting that restriction needs an admin driver setting, which I did not change.
- **Clock warning, a correction to an overnight number.** The overnight DTC parity timings (U6 81.8, U4 65.8 GB/s) were measured cold: the GPU had dropped its clocks while the host computed the fp64 reference, and there was no warm-up. Cold U4 in_proj took 0.848 ms against 0.37 ms warm. Every number in this report uses a warm-up. On this laptop GPU, run-to-run noise is about ±5%.
- **End to end: ln_spec, a scratch speculative driver.**
  - Settings: conv1 conversation, 5 turns, max_new 128, greedy, int8 head, prefill chunk 64, NVRTC kernels.
  - Residency: default, i.e. the first layers resident until VRAM is full and the rest streamed through 2 pinned slots.
  - Width, kernel and adapt mode are the only variables between runs. Everything else is matched (head precision, draft, context, residency, pack).
- **Spec vs plain identity.** Every run checks that the speculative tokens equal one-token decode.
- **Process.** Every GPU run was marked GPU-BUSY, ran at below-normal CPU priority, and ran one at a time.

## P1: extraction variants (per shape, B=1, geomean over 7 shapes vs ukern2)

| Variant | Hypothesis | U4 | U6 | U8 | Bit-identical | Loop instr / weight / lane | Regs / occ | Verdict |
|---|---|---|---|---|---|---|---|---|
| ukern2 (baseline) | - | 1.00 | 1.00 | 1.00 | - | 8.9 / 9.1 / 8.6 | 38 / 100% | baseline, kept untouched |
| A d0 (ukern2 extraction, new body) | control | 0.985 | 0.995 | 1.004 | yes | ≈ base | 38 / 100% | noise |
| A d1 (32-bit word shifts + I2F) | aligned loads cut LDG count | 0.957 | 0.993 | 1.004 | yes | 9.1 (U4) | 38 / 100% | discard |
| A d2 (magic-float decode, no I2F) | I2F throughput is the limiter | 0.971 | 0.993 | 1.005 | yes | 9.0 (U4), 7.8 (U8) | 36-38 / 100% | discard (keep as R-body option) |
| A d2 l1 (U4, 2× LDG.32) | narrower aligned loads | 0.937 | - | - | yes | - | - | discard |
| A d3 (U6 funnel shift for every weight) | fewer ops per 6-bit code | - | 0.993 | - | yes | 9.1 | 38 / 100% | discard |
| U6 warp-cooperative (9 shuffles) | coalesced code loads | - | 0.900 | - | yes | 10.6 (12 SHFL) | 40 / 100% | discard |
| U6 vector two LDG.128 + select | full-width loads | - | 0.926 | - | yes | 10.5 | 38 / 100% | discard |
| generic bitstream (from bytes) | one path for all widths | 0.693 | 0.663 | - | yes | 9.8 / 12.4 (21-29 LDG) | 48-56 / 67-83% | discard |
| prefetch depth 2 / 4 | hide load latency | 0.95 / 0.88 | 0.92 / 0.81 | 0.97 / 0.86 | yes | - | more regs | discard |
| scale early (s4_*) | move scale FFMA out of the chain | ≈1.00 | - | - | yes | - | - | discard (no effect) |
| body W (32 weights per lane) | halve the lane count per group | 0.55 | 0.61-0.62 | - | **no** (different summation order) | 6.8 / 7.0 | 39-40 / 100% | discard |
| **body R, R rows per warp share X** | X loads (16 L1 lines per LDG.128) are the cap | **1.38 (r4_d2r4)** | **1.01-1.05** | **1.02-1.04** | **yes** | 8.1 (r4_d2r4), 8.8 (r6_d0r4), 7.3 (r8_d2r2) | 64 / 67%; 63 / 67%; 48 / 83% | **keep** |

Root-cause numbers:
- The ukern2 main loop per 16 weights per lane has 143 / 146 / 137 instructions (U4/U6/U8). Of its 6 / 8 / 6 LDGs, 4 are X LDG.128s.
- At sustained clocks every width tops out near 240 G weights/s. U8 hits its memory limit first, U6 sits around 180 GB/s and U4 is capped near 120 GB/s.
- Body R removes the X cap, so U4 rises to its memory limit.

### Full 120-tensor sweep (all 120/120 PASS, all bit-identical to ukern2, worst rel vs fp64 1.39e-7 (U4) / 1.40e-7 (U6/U8))

Bytes read per pass: U4 3.98 GB, U6 5.91 GB, U8 7.84 GB (codes plus f16 scales, all 120 tensors).

| Width | Kernel (rows per block) | B=1 ms | B=1 GB/s | x B=1 | x B=2 | x B=4 | x B=8 |
|---|---|---|---|---|---|---|---|
| U4 | ukern2 | 33.910 | 117.4 | 1.00 | 1.00 | 1.00 | 1.00 |
| U4 | **r4_d2r4 (@32)** | **23.630** | **168.4** | **1.435** | **1.921** | **1.638** | **2.275** |
| U4 | r4_d2r2 | 24.485 | 162.5 | 1.385 | 1.554 | 1.640 | 1.730 |
| U4 | r4_d0r4 | 26.896 | 148.0 | 1.261 | 1.784 | 1.567 | 2.228 |
| U6 | ukern2 | 36.474 | 162.0 | 1.00 | 1.00 | 1.00 | 1.00 |
| U6 | **r6_d0r4 (@32)** | **34.337** | **172.1** | **1.062** | **1.619** | 1.174 | **1.925** |
| U6 | r6_d0r2 | 35.580 | 166.1 | 1.025 | 1.483 | 1.531 | 1.697 |
| U6 | a6_d3p1 | 36.257 | 163.0 | 1.006 | 0.999 | 0.996 | 0.986 |
| U8 | ukern2 | 43.858 | 178.7 | 1.00 | 1.00 | 1.00 | 1.00 |
| U8 | **r8_d2r2 (@16)** | **43.628** | **179.7** | **1.005** | 1.318 | 1.409 | **1.657** |
| U8 | r8_d0r2 | 43.707 | 179.4 | 1.003 | 1.409 | 1.457 | 1.625 |
| U8 | a8_d2p1 | 43.780 | 179.1 | 1.002 | 1.012 | 1.007 | 1.000 |

ukern2 itself reuses weights poorly across tokens: B=8 costs 6.5x the B=1 time, so 8 tokens give only 1.23x per-token reuse. Body R at R=4 has a dip at B=4: R=4 at B=4 runs slower than two B=2 passes, for example U6 r6_d0r4 at 1.17x where r6_d0r2 reaches 1.53x. That points to register pressure at 63-64 registers. **P3 resolved it:** 64- and 128-thread blocks remove the dip without changing R (see P3).

**Edge cases (synthetic tensor):** every body A, R and M variant passes and is bit-identical to ukern2, including the NaN/Inf class, at all three widths.

## End to end (ln_spec, same conversation and settings, 1 GPU run at a time)

Columns:
- **Plain** and **Spec**: decode speed in tok/s.
- **Prefill**: batched prefill of the 32-token prompt.
- **Committed tokens per GB PCIe**: tokens decoded per GB moved host-to-device.

| Width | Kernel | Adapt | B=1 pass ms | B=8 pass ms | Prefill tok/s | Plain tok/s | Spec tok/s | Committed tok/pass | Acceptance | Committed tok per GB PCIe (plain / spec) | Spec == plain |
|---|---|---|---|---|---|---|---|---|---|---|---|
| U4 | ukern2 | fixed K7 | 161.3 | 280.5 | 29.09 | 6.01 | 5.90 | 1.64 | 20.6% | 0.52 / 0.85 | IDENTICAL (548 tok) |
| U4 | r4_d2r4 | fixed K7 | 157.3 | 211.8 | 48.42 (1.66x) | 6.17 | 7.26 | 1.64 | 20.6% | 0.52 / 0.85 | IDENTICAL |
| U4 | r4_d2r4 | **time-based** | 157.1 | 212.0 | 48.30 | 6.17 | **8.11** | 1.58 | 35.3% | 0.52 / 0.82 | IDENTICAL |
| U6 | ukern2 | fixed K7 | 312.1 | 389.0 | 25.04 | 3.18 | 3.47 | 1.49 | 14.4% | 0.25 / 0.37 | IDENTICAL (538 tok) |
| U6 | r6_d0r4 | fixed K7 | 311.7 | 348.8 | 35.14 (1.40x) | 3.18 | 3.86 | 1.49 | 14.4% | 0.25 / 0.37 | IDENTICAL |
| U6 | r6_d0r4 | **time-based** | 311.5 | 347.7 | 35.42 | 3.19 | **4.23** | 1.45 | 24.4% | 0.25 / 0.36 | IDENTICAL |
| U8 | ukern2 | fixed K7 | 466.5 | 520.7 | 22.10 | 2.13 | 2.70 | 1.51 | 14.8% | 0.17 / 0.25 | IDENTICAL (532 tok) |
| U8 | r8_d2r2 | fixed K7 | 465.7 | 489.8 | 28.26 (1.28x) | 2.13 | 2.87 | 1.51 | 14.8% | 0.17 / 0.25 | IDENTICAL |
| U8 | r8_d2r2 | **time-based** | 464.7 | 488.1 | 28.51 | 2.14 | **3.03** | 1.49 | 23.0% | 0.17 / 0.25 | IDENTICAL |
| U4 | r4_d2r4 + P5 residency | time-based | **139.4** | **144.8** | 49.81 | **7.02** | **9.78** | 1.59 | 26.1% | 0.565 / 0.892 | IDENTICAL |
| U6 | r6_d0r4 + P5 residency | time-based | **290.7** | **294.7** | 36.62 | **3.40** | **4.71** | 1.47 | 20.0% | 0.268 / 0.389 | IDENTICAL |
| U8 | r8_d2r2 + P5 residency | time-based | **446.5** | **451.4** | 29.70 | **2.22** | **3.19** | 1.49 | 20.7% | 0.176 / 0.259 | IDENTICAL |

In every run the stepped and batched prefill logits were bit-identical (0 of 131072 differ). All 10 turn previews and the token counts (548 / 538 / 532) match the ukern2 run of the same width in all 12 runs, including the 3 runs with the new P5 residency ("+ P5 residency" = largest layers resident, 2 slots; see P5). The U4 run also matched the overnight run.

Streamed weights per token: U4 1827 MiB (29 layers resident), U6 3805 MiB (18 resident), U8 5659 MiB (13 resident).

At the measured 12.9 GB/s, copying those bytes alone takes 148.5 / 309 / 460 ms, against B=1 passes of 157 / 311 / 465 ms. That is why plain decode does not move. The B=8 pass shrinks, because there the kernel work stops hiding under the copy.

NVRTC open time:
- The full candidate file took 54.5 s to open.
- A per-width file with one kernel family compiles in 0.6-1.3 s (box NVRTC), and the engine then opens in 14.2 s (U6) and 19.8 s (U8).
- The ukern2-only engine opens in 11.0 / 12.8 / 20.4 s. The remaining spread is mostly pack loading (U8 is slow even without UKX), not compilation.

## P3: warp geometry (64 / 128 / 256-thread blocks)

Setup:
- Per-shape bench, 7 shapes, B = 1/2/4/8.
- The winners and the ukern2-mapping body A ran at 64, 128 and 256 threads per block. Rows per block = warps × R.
- Speedups are geomeans against ukern2, which runs at its own 256-thread geometry in the same run.
- All runs PASS and all are bit-identical.

| Width | Kernel | Block | B=1 | B=2 | B=4 | B=8 |
|---|---|---|---|---|---|---|
| U4 | r4_d2r4 | 64 | 1.389 | 1.953 | 1.737 | 2.252 |
| U4 | r4_d2r4 | 128 | 1.394 | 1.898 | 1.722 | 2.274 |
| U4 | r4_d2r4 | 256 | 1.374 | 1.846 | 1.644 | 2.213 |
| U6 | r6_d0r4 | 64 | 1.061 | 1.565 | 1.491 | 1.929 |
| U6 | r6_d0r4 | 128 | 1.049 | 1.554 | 1.479 | 1.926 |
| U6 | r6_d0r4 | 256 | 1.061 | 1.564 | **1.191** | 1.913 |
| U8 | r8_d2r2 | 64 | 1.044 | 1.365 | 1.543 | 1.632 |
| U8 | r8_d2r2 | 128 | 1.026 | 1.341 | 1.517 | 1.631 |
| U8 | r8_d2r2 | 256 | 1.037 | 1.269 | 1.417 | 1.622 |
| U4 / U6 / U8 | body A (ukern2 mapping) | 64 / 128 / 256 | 0.94-1.03 | 0.97-1.02 | 0.98-1.01 | 0.98-1.00 |

- **Hypothesis:** smaller blocks schedule the 63-64-register R=4 warps better.
- **Result:**
  - B=1 does not change beyond noise.
  - 64- and 128-thread blocks remove the B=4 dip. U6 B=4 goes from 1.19x at 256 to 1.48-1.49x, U4 from 1.64x to 1.72-1.74x, and U8 from 1.42x to 1.52-1.54x.
  - Body A shows no geometry effect.
- **Verdict:** keep 128-thread blocks for body R. In the engine that is NEMO_GPU_UKX_BLK=128 with rows per block = 4 × R. This replaces the planned "R by B" revision.
- **Caveats:**
  - The e2e runs above used 256-thread blocks.
  - After P5, verify passes are copy-bound, so a 128-thread e2e run is expected to change prefill rather than decode. It has not been run.

## P4: multi-token reuse, adaptive verify depth, state on rejects

- **Reuse at B = 1-8** comes from body R and is covered above. Kernel speedups at B=8 are 2.28x (U4), 1.93x (U6) and 1.66x (U8). The B=8/B=1 pass-time ratio drops from 1.74 to 1.35 (U4), 1.25 to 1.12 (U6) and 1.12 to 1.05 (U8).
- **Body M (decode hoisted out of the B loop): no gain.**
  - Per-shape geomean: m4_r4 1.402x vs r4_d2r4 1.403x; m6_r4 1.014x vs 1.046x; m8_r2 1.011x vs 1.043x.
  - m4_r8 gains only at B ≥ 4 (2.46x at B=8) and loses at B=1 (min 0.84x).
  - The compiler was already hoisting the decode.
  - Verdict: discard. R=8 for large B was not pursued; P3 fixed the B=4 dip instead.
- **Adaptive verify depth by committed tokens per time (SPEC_ADAPT=2, scratch driver ln_spec3.c).**
  - The rule: choose draft depth k in 0..min(draft, 8−pending) to maximize (1−p^(k+1))/(1−p) ÷ T(pending+k).
  - T(B) is the pass time measured in section A at startup, and p is an exponentially decayed per-draft-token acceptance rate.
  - Greedy verification is unchanged, so tokens stay IDENTICAL.
  - Result: +11.7% (U4), +9.6% (U6) and +5.6% (U8) over fixed K=7 on the same kernel. It drafts about 45% fewer tokens (570 vs 1037 on U4) and acceptance rises from 20.6% to 35.3%.
  - Verdict: **keep**, as a scratch driver option. The old doubling rule (SPEC_ADAPT=1) is kept as-is.
- **Rejected compute (time-based runs):**

  | Width | Draft positions verified and rejected | Accepted tokens re-fed after a rollback | Committed tokens per pass |
  |---|---|---|---|
  | U4 | 369 | 51 | 1.58 |
  | U6 | 517 | 55 | 1.45 |
  | U8 | 584 | 65 | 1.49 |

  The fixed-K7 runs rejected 823 / 1054 / 1030 positions. Their re-fed counts were not logged, because the counter was added in the time-based driver.
- **Mamba state on rejects.**
  - Today a reject restores the pre-pass snapshot (SSM and conv state), then re-feeds the accepted tokens at the front of the next pass. That costs no extra pass, only 51-65 extra token positions per conversation in a pass that is already PCIe-bound.
  - Per-position state saves inside the verify pass would remove the re-feed, but they need an engine change to the SSM kernel (checkpointing the state at each position).
  - The ceiling is small: 51-65 re-fed positions out of about 970-1,180 fed positions per conversation (5-5.5%), in passes whose time is set by the copy.
  - Verdict: **not implemented**; the measured upside does not justify it while decode is PCIe-bound.
- **P4 status: complete.**

## P2: per-group scale and offset factoring (relaxed arithmetic lane, labelled separately)

- **Design.** Mantissa placement gives f = 1 + c/2^B, so Σ(c−off)·x = 2^B·Σf·x − (2^B+off)·Σx. Σx is computed per chunk in the kernel.
- **Strict gate: FAIL.**
  - Real tensors: rel 1.03-1.13e-6 is above the 1e-6 limit on 2 of 7 shapes (U4, U6) and 1 of 7 (U8).
  - Synthetic tensor: rel 7.4e-6 (U4), 3.0e-5 (U6), 1.2e-4 (U8).
  - Inf input: X = Inf gives NaN (Inf−Inf) where ukern2 gives Inf.
  - Not bit-identical to ukern2 (expected for this lane).
- **Speed.** Per-shape geomean p4_r4 1.413x vs r4_d2r4 1.403x, p6_r2 1.071x vs r6_d0r4 1.046x, p8_r2 1.030x vs r8_d2r2 1.043x. That is within noise of the strict body R.
- **A3 retention gate (run 13:42-14:08 ET).** Free generation of the 141-item set (127 A3 items) used the relaxed kernels p4_r4, p6_r4 and p8_r2 inside the chat engine (bf16 head, greedy, same runner as the capability tests). It was compared with the strict capability-test runs:

  | Width | Kernel | Generated token ids identical | A3 grade | Gold first / whole | Exact | Clean stop |
  |---|---|---|---|---|---|---|
  | U4 | p4_r4 | 141 / 141 | 124 / 127 (same) | 119 / 115 (same) | 115 (same) | 127 / 127 |
  | U6 | p6_r4 | 141 / 141 | 123 / 127 (same) | 114 / 109 (same) | 109 (same) | 127 / 127 |
  | U8 | p8_r2 | 141 / 141 | 123 / 127 (same) | 114 / 109 (same) | 109 (same) | 127 / 127 |

- **Verdict: discard.** Retention holds, because the relative error of about 1e-6 is far below anything that changes a greedy token here. But the lane fails the strict gate and turns Inf inputs into NaN, and it is no faster than body R. There is no reason to accept the risk. It stays a separate, labelled lane and is not merged into the bit-identical kernels.

## Gates status for the three winners (r4_d2r4, r6_d0r4, r8_d2r2)

| Gate | Status |
|---|---|
| 120/120 tensors | PASS (all three) |
| FP32/FP64 decoded references | PASS (rel ≤ 1.40e-7) |
| Zero-scale / short-group / NaN / Inf / subnormal (synthetic) | PASS, bit-identical |
| B-invariance (8 vs 5+3 vs 3+3+2) | PASS |
| Spec vs plain token agreement | IDENTICAL in all 6 new-kernel runs |
| Bit-identity with ukern2 | yes, so the existing thread-hash and A3 retention receipts carry over unchanged. A separate thread-hash run with UKX enabled is still pending. |
| A3 retention | not required (strict path, bit-identical) |

## Failures and things not done, recorded

- Extraction variants that lost: U6 coop, U6 vec, generic bitstream, body W (not bit-identical either), deeper prefetch, U4 2× LDG.32.
- Body M: no gain.
- P2: fails the strict gate and the Inf case.
- R=4 at B=4: anomaly, revision pending.
- `ncu`: blocked by GPU counter permission (ERR_NVGPUCTRPERM). The driver setting was left alone.
- Overnight cold-clock timings: corrected (see Method).
- A hidden background launch of the GPU chain was blocked by the safety review. It was not retried; runs went foreground or through a plain visible process launch.
- Session interruptions killed two foreground U8 runs. Both were rerun in full.
- The first launch of the P2 retention gate exited at once without generating anything. The cause was a script bug: PowerShell variable names are case-insensitive, so `$t` overwrote `$T`, the path variable. It was fixed and relaunched; no results were affected.

## P5: transfer overlap and residency

### P5a: standalone PCIe characterization (pcie_bench, outside inference)

| Test | Result |
|---|---|
| H2D pinned by transfer size | 5.2 GB/s at 64 KiB, 9.5 at 256 KiB, 9.8 at 1 MiB, 12.0 at 4 MiB, 12.9 from 16 MiB up |
| H2D pageable | peaks at 11.6 GB/s, 10.4 at 256 MiB |
| D2H pinned | 13.1 GB/s |
| Copy engines / streams | 1 async copy engine. 1, 2 and 4 streams all give 12.9 GB/s, so extra streams add nothing. |
| Pageable source via rotating pinned staging (4 MiB chunks) | 6.5 GB/s with 1 buffer, 9.9 with 2, 11.2 with 3. Pinning the source, as the engine does, beats all of them. |
| Copy + kernel at the same time | 99% overlap. A 512 MiB VRAM-read kernel slows from 2.90 to 3.21 ms (+11%); the copy holds 13.0 GB/s. |
| Submission overhead | empty launch 6.3 µs, 4 KiB async copy 5.4 µs, event record+sync 7.7 µs, launch+sync round trip 9.7 µs |

The ceiling is **12.9-13.0 GB/s**. Streamed layers are 69-143 MiB each, well inside the plateau. Sync overhead at 2-4 events per streamed layer is under 1 ms per pass.

### What the engine already had

- pinned host copies of the streamed layers;
- a separate non-blocking copy stream;
- 2 persistent VRAM staging slots (double buffering);
- event-based phase boundaries (copy-done and slot-free events).

### P5b: staging depth, byte caps and residency (scratch copy nemo_gpu_u5)

New environment switches:
- **slots N = 1..8:** the lookahead depth, in tensors per layer.
- **in-flight byte cap.**
- **residency policy:**
  - p0, the original: an in-order prefix of layers stays resident.
  - p1: the same resident set, with streamed layers spread evenly.
  - p2: the largest layers stay resident, smaller ones are packed in, and the slot size is the largest streamed layer.
- **timed events,** to measure copy-engine busy time and compute-stream stalls at slot waits.

Method: section A pass timing (median of 7) with the winner kernels, plus the profile of the last repetition. The "Committed tok/GB" column is committed tokens per GB over PCIe for plain decode.

| Width | Config | Staging VRAM | Resident layers | Streamed MiB | B=1 ms | B=4 ms | B=8 ms | Copy busy (B=1) | Copy idle (B=1) | Compute stall (B=1) | Committed tok/GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| U4 | compute only (no copy) | - | 29 | (1827) | 29.9 | 72.9 | 127.8 | - | - | - | - |
| U4 | 1 slot (no overlap) | 72.5 MiB | 30 | 1754.5 | 173.2 | 216.4 | 272.1 | 142.1 | 31.2 | 144.4 | 0.544 |
| U4 | **2 slots, p0 (as shipped)** | 145 | 29 | 1827.0 | 157.4 | 180.7 | 212.7 | 147.3 | 10.1 | 125.4 | 0.522 |
| U4 | 3 slots, p0 | 217.5 | 28 | 1896.2 | 157.5 | 179.7 | 208.8 | 152.9 | 4.6 | 124.7 | 0.503 |
| U4 | 4 slots, p0 | 290 | 27 | 1968.7 | 161.0 | 178.5 | 206.9 | 158.8 | 2.2 | 127.9 | 0.484 |
| U4 | 8 slots, p0 | 580 | 23 | 2252.1 | 183.9 | 185.5 | 200.1 | 181.6 | 2.4 | 150.7 | 0.423 |
| U4 | 8 slots, cap 128 / 256 MiB | 580 | 23 | 2252.1 | 183.7 / 184.0 | 184.4 / 184.5 | 198.9 / 199.1 | 181 / 182 | 2.3 / 1.8 | 151 | 0.423 |
| U4 | 2 slots, p1 (spread) | 145 | 29 | 1814.0 | 148.5 | 149.3 | 150.1 | 146.3 | 2.2 | 115.4 | 0.526 |
| U4 | 3 slots, p1 | 217.5 | 28 | 1886.5 | 154.4 | 155.1 | 155.8 | 152.1 | 2.3 | 121.2 | 0.506 |
| U4 | **2 slots, p2 (largest resident)** | 138.4 | 31 | **1688.5** | **139.4** | **141.6** | **144.7** | 136.2 | 3.2 | 106.9 | **0.565** |
| U4 | 3 slots, p2 | 217.5 | 31 | 1733.9 | 142.8 | 144.7 | 146.6 | 140.2 | 2.6 | 110.1 | 0.550 |
| U4 | pageable host source | 145 | 29 | 1827.0 | 214.6 | 253.5 | 322.7 | 184.8 (10.4 GB/s) | 29.8 | 0.2 | 0.522 |
| U6 | compute only | - | 18 | (3805) | 40.8 | 89.5 | 148.5 | - | - | - | - |
| U6 | **2 slots, p0 (as shipped)** | 215 | 18 | 3804.9 | 310.8 | 326.0 | 347.6 | 308.3 | 2.5 | 265.8 | 0.251 |
| U6 | 2 slots, p1 | 215 | 18 | 3809.8 | 310.4 | 311.1 | 312.4 | 307.9 | 2.4 | 265.2 | 0.250 |
| U6 | **2 slots, p2** | 215 | 20 | **3560.8** | **290.6** | **292.6** | **294.7** | 287.5 | 3.1 | 245.5 | **0.268** |
| U6 | 3 slots, p2 | 323 | 21 | 3583.2 | 293.4 | 296.0 | 299.0 | 289.7 | 3.8 | 248.5 | 0.266 |
| U8 | compute only | - | 13 | (5659) | 48.9 | 83.0 | 151.3 | - | - | - | - |
| U8 | **2 slots, p0 (as shipped)** | 285 | 13 | 5658.9 | 464.6 | 471.0 | 487.3 | 462.3 | 2.3 | 410.1 | 0.169 |
| U8 | 2 slots, p1 | 285 | 13 | 5831.4 | 478.1 | 478.5 | 479.2 | 475.4 | 2.8 | 423.6 | 0.164 |
| U8 | **2 slots, p2** | 285 | 15 | **5430.9** | **446.1** | **447.6** | **450.7** | 441.4 | 4.6 | 391.6 | **0.176** |
| U8 | 3 slots, p2 | 428 | 16 | 5467.0 | 449.5 | 451.4 | 454.5 | 445.1 | 4.4 | 395.4 | 0.174 |

How to read the table:
- **Real overlap is already near-complete with 2 slots.** Copy-engine busy time is 94% (U4) and 99% (U6, U8) of the pass, and the copy runs at 13.0 GB/s, the measured ceiling.
- **GPU idle time = compute stall.** The compute stream sits at slot waits for 125 / 266 / 410 ms per pass. Compute alone is only 30 / 41 / 49 ms.
- **1 slot (no overlap) costs 10% on U4** (173 vs 157 ms), even with one more layer resident.
- **The 10 ms of copy-idle time on U4 is a phase effect.** With in-order residency, the 29 resident layers compute first, and only 2 copies can be queued during that ~30 ms. Spreading the streamed layers (p1) or interleaving them through size ranking (p2) removes it (2-3 ms idle). Deeper slots also remove it (3 slots: 4.6 ms; 4: 2.2 ms), but each slot costs one resident layer.
- **Is deeper buffering worth the VRAM? No, on this 4 GB card.**
  - Each extra slot (72-143 MiB) evicts about one resident layer, which then crosses PCIe every token.
  - 3 slots break even on U4 at p0 (157.4 vs 157.5 ms) and lose under p2 (142.8 vs 139.4).
  - 4 and 8 slots lose 2-17%.
  - Byte caps (adaptive bounded lookahead) change nothing at 8 slots, because all layers are similar in size (69-143 MiB) and the copy engine is already saturated. They would only matter on a card with spare VRAM, which goes with the VRAM-budget items on Master Chief's list.
- **Residency is the lever.**
  - Static in-order (p0) stops at the first layer that does not fit.
  - Size-ranked (p2) keeps the largest layers and packs smaller ones into the remainder. That holds 2 more layers on U4, U6 and U8, streams 4-8% fewer bytes, shrinks the U4 slot from 72.5 to 69.2 MiB, and interleaves the streamed layers for free.
  - Ranking by transfer cost equals ranking by bytes here: every streamed byte costs the same 1/12.9 GB/s, and every layer is read once per pass.
  - Reuse is identical for all layers (once per pass, at any B), so no layer deserves residency for reuse.
  - Latency impact: B=1 −11.4% (U4), −6.5% (U6), −4.0% (U8). B=8 −32% (U4), −15% (U6), −7.5% (U8), because compute now hides under the copy.
- **Spread without size ranking (p1)** helps U4 (148.5 ms) and is neutral on U6. It loses on U8 (478 ms), because spreading had to give up resident bytes to fit the VRAM.
- **Pageable host memory costs 36%** (214.6 vs 157.4 ms; the copy runs at 10.4 GB/s and serializes with the host). Pinned stays.

### P5 end to end (residency p2, 2 slots, time-based verify depth; same conversation; tokens IDENTICAL)

| Width | Plain tok/s (before → after) | Spec tok/s (before → after) | Committed tok per GB PCIe, plain / spec | Accepted | Rejected compute |
|---|---|---|---|---|---|
| U4 | 6.17 → **7.02** | 8.11 → **9.78** | 0.565 / 0.892 | 26.1% | 577 rejected draft positions + 48 re-fed = 44.5% of 1404 fed positions |
| U6 | 3.19 → **3.40** | 4.23 → **4.71** | 0.268 / 0.389 | 20.0% | 683 + 75 = 45.7% of 1657 |
| U8 | 2.14 → **2.22** | 3.03 → **3.19** | 0.176 / 0.259 | 20.7% | 668 + 76 = 45.6% of 1630 |

The rejected compute is close to free. A B=8 pass now costs only 1-4% more than a B=1 pass, because both are bounded by the copy. That is also why the time-based depth rule drafts deeper here than it did before P5.

**Verdict:**
- **Keep** size-ranked residency with 2 slots (p2) as the scratch engine option. It needs no new kernel and no arithmetic change.
- **Discard** 3+ slots, byte caps and the pageable path on this card.
- p1 (spread) is subsumed by p2.

Nothing was changed in the default engine. p2 sits behind NEMO_GPU_U_POLICY=2 in the scratch copy nemo_gpu_u5.c.

## Receipts

All receipts are scrubbed and stored in /workspace/shared/ntse-u468/. Each one includes the pack SHA-256, the commit, the build type, threads and times.

| Receipt | Contents |
|---|---|
| receipts-cuda-kernels.json | P1 / P2 / P4 bench: full sweep, per-shape, synthetic edge cases, SASS |
| receipts-cuda-p3.json | warp geometry |
| receipts-cuda-e2e.json | 12 end-to-end runs |
| receipts-cuda-pcie.json | standalone PCIe characterization |
| receipts-cuda-p5.json | staging and residency sweep |
| receipts-cuda-p2-a3.json | relaxed lane retention gate |

Scratch sources and binaries (workstation): ukx*.cu, ukx_bench, nemo_gpu_u4.c / nemo_gpu_u5.c, ln_spec3.c, pcie_bench. Their SHA-256 hashes are in the receipts.

## Still to run

- **An e2e run at 128-thread blocks** (P3 verdict). It is expected to help prefill only.
- **Thread-hash run with UKX enabled.** The kernels are bit-identical, so the existing hashes are expected to hold.
- **P7-P9.** Wait for JD to see P1-P4.
