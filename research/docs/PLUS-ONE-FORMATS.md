# Plus-one formats: S5, S7 and S9c

*Status as of 30 November 2026. A research record: every number below comes from a result file written on the day, timings are real-world on the machine named, and anything not measured says so.*

A plus-one weight is a production-width base code plus one signed correction bit. The question JD asked was whether that one extra bit, placed well, buys more fidelity or faster Dense Tensor Compute (DTC) than simply moving to the next uniform width. His prior, recorded before the experiment so it could be broken: *"We can probably get better dense tensor compute and more information, but I think that we already found the sweet spot."* This guide is the test of that prior.

**Short answer.**

- **On fidelity per bit, U4 / U6 / U8 remain the sweet spot.** No paired shape beat its same-size uniform control at any width. The only ratio that won on weight error (r = 1/4) is, value for value, the uniform midpoint grid at the next width, so that win belongs to the grid and not to the extra bit. At 9 bits every plus-one shape lost to the plain 9-bit control.
- **No plus-one pack met the zero-flip battery standard** that U6 and U8 met on 29 November.
- **The speed finding is the sign-sum DTC lane.** It reads the correction bits a nibble at a time and beats the full lookup table at every plus-one width on the CPU harness (0.80 to 0.81× the full-table time at 4+1, 0.62× at 6+1, 0.54× at 8+1). Applied to the existing U packs it helps U8, which takes 10–13% less time (ratio 0.87–0.89) at every thread count measured, is mixed on U6 and is slower on U4. U8 on the sign-sum lane is a candidate, not a promoted default.
- **Decode speed (tok/s) was not measured.** No decode engine reads plus-one packs yet.

Contents: [1. The format](#1-the-format) · [2. The three ratio shapes](#2-the-three-ratio-shapes) · [3. Byte layout and container](#3-byte-layout-and-container) · [4. DTC lanes](#4-dtc-lanes) · [5. Results, Gates 1 to 5](#5-results-gates-1-to-5) · [6. Sign-sum lane on U4 / U6 / U8](#6-the-sign-sum-lane-on-u4--u6--u8) · [7. Verdict and findings](#7-verdict) · [8. Tools, build and tests](#8-tools-build-and-tests) · [9. What is next](#9-what-is-next) · [Credits](#credits)

## 1. The format

    value = scale x (base_level + sign x r)

| Tag | Base | Code bits | Codewords | Block of 8 weights | Nominal bpw (f16 scale per 128) | Complete bpw, Little Nemo pack |
|---|---|---|---|---|---|---|
| S5 (4+1) | 4 | 5 | 32 | 5 bytes | 5.125 | 5.1298 |
| S7 (6+1) | 6 | 7 | 128 | 7 bytes | 7.125 | 7.1316 |
| S9c (8+1) | 8 | 9 | 512 | 9 bytes | 9.125 | 9.1335 |
| U5 / U7 / U9 (controls) | – | 5 / 7 / 9 | 31 / 127 / 511 used | 5 / 7 / 9 bytes | 5.125 / 7.125 / 9.125 | 5.1298 / 7.1316 / 9.1335 |

"Complete" counts every byte of the file (header, tensor table, codes and scales) over the 7,711,621,120 projection weights of Little Nemo (Nemotron-Nano-9B-v2, 120 projection tensors).

**Base levels.** N = 2^b levels on the symmetric midpoint grid, at odd multiples of 1/N: L_j = (2j + 1 − N) / N, j = 0 … N − 1. At 4+1 that is ±1/16, ±3/16, …, ±15/16. The base step is D = 2/N.

**The correction.** r = (rnum / rden) × D, stored in the pack header. The family allows r = 1/4, 3/8 and 1/2 of the base step; the writer and the reader refuse anything else. With those ratios every value is a whole number of the unit u = 1/(4N):

    v(j, s) = 4(2j + 1 − N) ± R,   R = 8 · rnum / rden  (2, 3 or 4),   vmax = 4(N − 1) + R

so decoding is exact: w' = (float)v × (float(scale) × 2^−log2(4N)), and the second factor is a power of two.

**Scale.** One IEEE binary16 per 128 weights, s = absmax / (vmax / 4N), rounded to nearest even. The largest value of the shape lands on the group absmax, the same convention as s = absmax / qmax in the U series.

**Rounding.** Each weight takes the nearest representable decoded value over every base and sign combination. Ties go to the smaller magnitude, then to the positive value. When two codes decode to the same value (r = 1/2), the lower code number is always written, and the deep check refuses a pack that holds the other. The result is deterministic and identical at any thread count (tested).

**Edge cases.** An all-zero group, or a scale that underflows binary16, stores scale 0 and the zero code. Rows holding NaN or Inf are refused. Short last groups are padded with the zero code.

**Uniform controls.** U5, U7 and U9 are the U-series recipe extended to 5, 7 and 9 bits: qmax = 2^(b−1) − 1, s = absmax / qmax, q = rint(w / scale) clamped, code = q + 2^(b−1), with the U-series rules for zero groups (scale 1.0, q = 0) and underflow (scale 0). They sit on the integer grid with zero, the same lattice family as U4 / U6 / U8 ([U-PACK-4-6-8-BIT.md](U-PACK-4-6-8-BIT.md)).

## 2. The three ratio shapes

Shown at 4+1 (base step 1/8 of the range); the same fractions scale to 6+1 and 8+1.

| r (of base step) | Distinct values | Shape | What it tests |
|---|---|---|---|
| 1/4 | 32 | Every base level splits evenly: ±1/32, ±3/32, …, ±31/32. This **is** the uniform 5-bit midpoint grid (unit-tested value for value). | The control shape. A win here belongs to the grid, not to the pairing. |
| 3/8 | 32 | Pairs clustered around each base level. Positive values in 64ths: 1, 7, 9, 15, 17, 23, …, 57, 63; gaps alternate 6, 2. | Whether placing resolution near the base levels fits real weight histograms better. |
| 1/2 | 2N + 1 = 17 | Neighbouring corrections meet at the midpoints: 0, ±1/8, ±1/4, …, ±1. | Fewer levels, but **exact zero and exact ±max**, which no midpoint grid can store. A specialist shape. |

## 3. Byte layout and container

**Blocks.** Weights are packed in blocks of 8 consecutive weights with no padding inside a group; a 128-weight group is 16 blocks.

- S packs: byte 0 holds the 8 sign bits (bit t is weight t, 1 means +r), followed by b bytes holding the 8 base codes as a little-endian bit stream (code t at bits b·t … b·t + b − 1). 5, 7 or 9 bytes per block.
- U controls: b bytes holding the 8 codes as a little-endian bit stream.

The logical code is c = (j << 1) | s.

**Container.** An ordinary `.nq2` version 3 stream with block 128 and **flags = 16** (plus-one family). U-series readers require flags = 8 and refuse these files (tested); the plus-one reader requires 16. In order:

| Field | Type | Value |
|---|---|---|
| magic | 4 bytes | `NQ2\0` |
| version, block, entries | 3 × u32 | 3, 128, 2^bits |
| total weights, total groups | 2 × u64 | sums over the tensor table (checked) |
| tensor count n | u32 | 1 to 100,000 |
| group count per tensor | n × u64 | rows × groups per row (checked) |
| generation | u64 | FNV-1a over the format parameters, tensor table, and every code and scale byte |
| flags | u32 | 16 |
| tag | 4 bytes | `S5`, `S7`, `S9c`, `U5`, `U7` or `U9`, zero-padded |
| kind, base, bits, rnum, rden | 5 × u32 | kind 1 = plus-one, 2 = uniform control |
| block bytes, group bytes, scale format, alignment, zero code, reserved | 6 × u32 | scale format 1 = binary16; alignment 256; reserved 0 |
| body offset | u64 | header size rounded up to 256 |
| tensor table | per tensor | u16 name length, name, rows, cols, groups per row (3 × u32), then code offset, code bytes, scale offset, scale bytes (4 × u64) |

Code and scale sections are 256-byte aligned, in order, never overlapping, and the file ends exactly at the last tensor's scales. A text manifest `NAME.nq2manifest` beside each pack records the format, generation and per-tensor FNV-1a of codes and scales. Writers stage to `NAME.tmp` and rename at the end, and stop if `NAME` or `NAME.tmp` already exists. `pk_check` recomputes the generation over the whole file.

## 4. DTC lanes

DTC multiplies straight from packed codes: for each activation it builds a table of activation × level, and every output row is then a sum of lookups ([DTC.md](DTC.md)). `pk_dtc` runs three lanes on the same pack, beside an fp32 dense GEMV and an fp64 reference.

- **Full lane.** One table of 2^bits entries per activation (32 / 128 / 512), one lookup per weight.
- **Decomposed lane.** activation × (base ± r) = activation × base ± activation × r. A base table of N entries plus a 2-entry correction table (18 / 66 / 258 entries in total): about half the table at the same codeword count, at the cost of two lookups per weight.
- **Sign-sum lane.** Over a group, Σ x·s·R = R·(2P − S), where S is the group's activation sum and P the sum of activations whose sign bit is set. P is read from each block's sign byte a nibble at a time, through 16 partial sums per 4 activations, so the correction costs 2 lookups per 8 weights instead of 8. The base table is kept (20 / 68 / 260 entries).

Each lane computes every output element in a fixed order on exactly one worker (a fork/join over a fixed row split, no mutexes and no shared writes), so its output hash does not depend on the thread count. The lanes sum in different orders, so their hashes differ from each other while their error against fp64 stays at the same level.

## 5. Results, Gates 1 to 5

**Machine:** JD's workstation, Intel Core i5-12450H (8 cores, 12 threads), 16 GB RAM, NVIDIA RTX 3050 Ti Laptop 4 GB. All timings are real-world. **Model:** Little Nemo, 120 projection tensors. Weight-error marks from 29 November: U4 0.12188, U6 0.02783, U8 0.00669. Batteries are teacher-forced at 8 threads against the bf16 reference, which was rerun on the day on the same runner and matched its earlier rows exactly: A3 (139 items) 117 first-answer / 110 all, NLL 211.8779; term set (50 items) 47 / 45, NLL 24.2902.

### Summary table

| Pack | Complete bpw | Bytes | Weight rel L2 | Gate 1 | DTC parity worst vs fp64 (decomposed / full) | A3 first / all / flips | Term first / all / flips |
|---|---|---|---|---|---|---|---|
| S5 r=1/4 | 5.1298 | 4,944,864,000 | 0.05409 | beats U4 and U5 | 3.02e-07 / 3.03e-07 | 120 / 116 / 6, all gains | 48 / 47 / 2, gains |
| S5 r=3/8 | 5.1298 | 4,944,864,000 | 0.07092 | beats U4, loses to U5 | 3.00e-07 / 3.01e-07 | not run | not run |
| S5 r=1/2 | 5.1298 | 4,944,864,000 | 0.10572 | beats U4, loses to U5 | 3.04e-07 / 2.88e-07 | not run | not run |
| U5 control | 5.1298 | 4,944,864,000 | 0.05739 | control | – / 2.97e-07 | 115 / 108 / 2, losses | 47 / 45 / 0 |
| S7 r=1/4 | 7.1316 | 6,874,561,280 | 0.01360 | beats U6 and U7 | 3.02e-07 / 3.01e-07 | 115 / 108 / 2, losses | 47 / 45 / 0 |
| S7 r=3/8 | 7.1316 | 6,874,561,280 | 0.01748 | beats U6, loses to U7 | 2.99e-07 / 3.01e-07 | not run | not run |
| S7 r=1/2 | 7.1316 | 6,874,561,280 | 0.02585 | beats U6, loses to U7 | 3.00e-07 / 2.96e-07 | not run | not run |
| U7 control | 7.1316 | 6,874,561,280 | 0.01369 | control | – / 3.00e-07 | not run | not run |
| S9c r=1/4 | 9.1335 | 8,804,258,560 | 0.00341 | beats U8, loses to U9 | 3.01e-07 / 2.98e-07 | 116 / 109 / 1, loss | 47 / 45 / 0 |
| S9c r=3/8 | 9.1335 | 8,804,258,560 | 0.00416 | beats U8, loses to U9 | 2.99e-07 / 2.96e-07 | not run | not run |
| S9c r=1/2 | 9.1335 | 8,804,258,560 | 0.00624 | beats U8, loses to U9 | 3.05e-07 / 2.98e-07 | not run | not run |
| U9 control | 9.1335 | 8,804,258,560 | 0.00330 | control | – / 3.01e-07 | not run | not run |

All 12 packs pass the deep check (`pk_check`, 12 of 12). Their SHA-256 values are recorded with the results; the packs are derived from NVIDIA's weights and are not in this repository.

### Gate 1: weight error

- **4+1.** S5 r=1/4 (0.05409) beats U4 (0.12188) and U5 (0.05739), and beats U5 on 120 of 120 tensors. r = 3/8 and r = 1/2 beat U4 but lose to U5. The U6 stretch mark (0.02783) is not reached.
- **6+1.** S7 r=1/4 (0.01360) beats U6 and, narrowly (0.7%), U7 (0.01369). The other two ratios lose to U7. The U8 stretch mark is not reached.
- **8+1.** All three ratios beat U8 (0.00669), so the bit does carry information, but all three lose to U9 (0.00330). The construction does not beat the plain 9-bit grid.
- No tensor class behaved differently (r = 1/4 < 3/8 < 1/2 in every class at every width), so the optional per-class ratio fit was not triggered.

**Why 9 bits behaves differently.** On synthetic Gaussian weights the 9-bit midpoint grid edges out the integer grid (0.00320 against 0.00322), as theory predicts. On Little Nemo it loses on 112 of 120 tensors. `pk_diag` shows that many deep-layer weights do not use their full bf16 mantissa: in layer 46 `in_proj` 72.0% of weights have the low 3 mantissa bits all zero, and in layer 27 `out_proj` 69.6%, against about 17.7% per pattern in layer 0, where the two grids tie (0.00323 against 0.00324). At 9 bits the grid step approaches the spacing of that coarser lattice, so the error depends on how the grid lines up with it; on layer 46 `in_proj` the per-octave error ratio (S9c / U9) swings from 0.14 to 36.4. Our inference, not a measurement, is that this reflects the training precision of those weights rather than the format. Exact zeros are 0.0002% of weights and contribute nothing measurable.

### Gate 2: DTC parity

12 of 12 packs, 120 of 120 tensors each, three activation vectors per tensor. Worst relative L2 against fp64: 3.05e-07 on the decomposed lane and 3.03e-07 on the full lane. DTC output hashes are identical at 1, 4, 8 and 12 threads on the real packs checked (S5 r=1/4: decomposed `f3f6765578db9d50`, full `239f76bb185f473b`; S9c r=1/2: decomposed `1c24138c938fdb1e`, full `0017d455c6cccf15`).

### Gates 3 and 4: batteries and thread hashes

Batteries were run on the best ratio per width (r = 1/4) and on the U5 control; the r = 3/8 and r = 1/2 packs lose to their same-size controls on weight error, so they were not run. The promotion standard is zero flips on both batteries, the standard U6 and U8 met on 29 November.

- **S5 r=1/4.** A3 120 / 116 (NLL 200.16 against 211.88). Six flips, all from wrong to right: q46, q48, p_insect_1, p_insect_2, p_water_1, p_water_2. Term set 48 / 47 (NLL 20.83 against 24.29), two flips, both gains: t46 and t48. They are the same two questions (the formula for water, the legs on an insect) in different wrappers. A pack is not expected to beat bf16, so these are departures from the reference, not evidence of better quality. Not promoted under the zero-flip standard.
- **S7 r=1/4.** A3 115 / 108 (NLL 214.10), two losses: r04 and r09 (passage items). Term set 47 / 45, 0 flips (NLL 25.61). Fails the A3 standard, although U6, with twice the weight error, had 0 A3 flips.
- **S9c r=1/4.** A3 116 / 109 (NLL 214.11), one loss: r09. Term set 47 / 45, 0 flips (NLL 24.81). Fails the zero-flip standard, so even at 9.125 bpw it does not match U8 at 8.125.
- **U5 control.** A3 115 / 108 (NLL 218.37), two losses: r07 and r09. Term set 47 / 45, 0 flips (NLL 25.64). On the same bits, S5 r=1/4 (the midpoint grid) does better than the integer-grid 5-bit control on both batteries, matching its lower weight error.

r09 is the fragile item: S7 r=1/4, U5 and S9c r=1/4 all lose it, while U6 and U8 kept it.

**Thread hashes.** Term-set output hashes are identical at 1, 4, 8 and 12 threads for the reference, S5 r=1/4 and S7 r=1/4. S9c r=1/4 and U5 were run once each at 8 threads; their thread identity rests on the same runner and the DTC checks. The runner was confirmed to run 8 worker threads at `--threads 8`.

### Gate 5: speed

**Decode tok/s, plain and speculative: not measured.** No pack met the zero-flip standard, and no decode engine reads plus-one packs yet: the GPU lane has U4 / U6 / U8 kernels only, and the CPU DTC lane is a parity and timing harness, not a generation engine. Nothing is estimated in its place. For reference, the U-series decode speeds of 29 November on the same card are U4 7.02 / 9.78, U6 3.40 / 4.71 and U8 2.22 / 3.19 tok/s, plain / speculative.

**DTC harness timing.** Whole pack, one activation vector, 4 threads on logical CPUs 2 to 7, all three lanes in one process interleaved per tensor, real-world apply time. Every run passed 120 of 120 tensors.

| Pack | Decomposed (table entries) | Full (entries) | Sign-sum (entries) | Sign-sum / full | Decomposed / full |
|---|---|---|---|---|---|
| S5 r=1/4 | 11,025.8 ms (18) | 9,575.3 ms (32) | 7,717.3 ms (20) | 0.81 | 1.15 |
| S5 r=1/2 | 10,743.4 ms (18) | 9,247.8 ms (32) | 7,421.6 ms (20) | 0.80 | 1.16 |
| S7 r=1/4 | 12,635.4 ms (66) | 14,612.0 ms (128) | 9,014.3 ms (68) | 0.62 | 0.86 |
| S9c r=1/4 | 22,889.0 ms (258) | 31,580.7 ms (512) | 17,091.6 ms (260) | 0.54 | 0.72 |
| S9c r=1/2 | 23,099.4 ms (258) | 31,435.8 ms (512) | 16,904.7 ms (260) | 0.54 | 0.73 |

**Why the decomposed lane is slower at 4+1.** At 4+1 both tables fit in L2 (573 KB for the full table on a 4,480-wide row, 322 KB decomposed), so halving the table buys no residency and the second lookup per weight is pure cost. At 8+1 the 9.2 MB full table spills past L2 and the decomposed lane's residency advantage appears. The sign-sum lane removes most of the second lookup and is faster than the full table at every width. Its output hash on S5 r=1/4 is `31839db0e7399fb2` at 1, 4, 8 and 12 threads. Table residency was not isolated from instruction count, since both change together. These are CPU harness numbers, not engine tok/s.

## 6. The sign-sum lane on U4 / U6 / U8

The sign-sum idea does not need the extra bit. A U code is offset binary, c = q + 2^(b−1); split it as c = 2j + s, with j the upper bits and s the lowest bit. Then x·q = x·(2j − 2^(b−1)) + s·x, so `u_dtc_sgn` keeps a half-size base table (8 / 32 / 128 entries against 16 / 64 / 256) and adds the low-bit term through an 8-bit mask per block read by 16-entry nibble partial sums. There is no negative side, so no group activation sum is needed. The full-table lane runs in the same process, interleaved per tensor, so the comparison is paired. The packs are opened read-only.

**Parity and hashes (120 tensors × 3 vectors).**

| Pack | Parity | Worst vs fp64 (full / sign-sum) | Full-lane hash | Sign-sum hash | Identical at 1 / 4 / 8 / 12 threads |
|---|---|---|---|---|---|
| U4 | 120/120 both lanes | 2.90e-07 / 2.83e-07 | `0ef15c1958f77669` | `6f3bf4d30dc700e1` | yes |
| U6 | 120/120 both lanes | 2.96e-07 / 2.94e-07 | `67430dde786d9f8a` | `0ae36bae60d1fb67` | yes |
| U8 | 120/120 both lanes | 3.00e-07 / 3.00e-07 | `e391c610e00de891` | `c05bb496a3b6c9a0` | yes |

Batched passes (B = 3 and B = 2) are bit-identical to B = 1 on every tensor. The tool also passes on synthetic packs with short groups and partial blocks (`mk_u`), is clean under AddressSanitizer, and gives the same hashes on Linux and Windows.

**Timing** (apply time for vector 0, whole pack, B = 1, real-world, otherwise idle machine, below-normal priority; 4 threads pinned one per P-core, 12 threads on every logical CPU).

| Pack | Threads | Full table | Sign-sum | Sign-sum / full |
|---|---|---|---|---|
| U4 | 1 | 21,814.6 ms | 24,444.9 ms | 1.12 (slower) |
| U4 | 4 | 4,614.4 ms | 5,014.1 ms | 1.09 (slower) |
| U4 | 8 | 4,620.8 ms | 5,090.1 ms | 1.10 (slower) |
| U4 | 12 | 3,148.4 ms | 3,778.7 ms | 1.20 (slower) |
| U6 | 1 | 44,894.1 ms | 40,696.5 ms | 0.91 |
| U6 | 4 | 6,209.4 ms | 5,802.1 ms | 0.93 |
| U6 | 8 | 5,475.8 ms | 5,775.5 ms | 1.05 (slower) |
| U6 | 12 | 4,101.7 ms | 4,473.4 ms | 1.09 (slower) |
| U8 | 1 | 44,794.0 ms | 39,561.1 ms | 0.88 |
| U8 | 4 | 9,387.0 ms | 8,400.6 ms | 0.89 |
| U8 | 8 | 8,310.6 ms | 7,307.4 ms | 0.88 |
| U8 | 12 | 7,564.7 ms | 6,592.5 ms | 0.87 |

**Reading it.**

- **U8: a consistent gain.** The sign-sum lane takes 10–13% less time (ratio 0.87–0.89) than the full table at 1, 4, 8 and 12 threads. The 256-entry full table (1 KB per activation) is the one that strains cache, and halving it pays, as it did at 8+1.
- **U6: mixed.** Faster at 1 and 4 threads, slower at 8 and 12. With 64 entries the full table mostly fits, and at high thread counts the extra bit work outweighs the residency saving.
- **U4: slower at every thread count.** The 16-entry table is already one cache line per activation, so halving it buys nothing, and the lane pays to extract each code's low bit.
- **Why the plus-one packs gain more.** S5 / S7 / S9c store all 8 sign bits in one byte, so the mask is free. In U packs the low bit is interleaved in every code and has to be gathered one code at a time. A U layout with a separate low-bit plane would remove that cost, but it would be a new format.
- **Candidate, not promoted.** The sign-sum lane for U8 on the CPU DTC path matches the full table to the same parity, but its output hash differs from the full lane because the summation order differs. Promotion would need JD's decision, U8 battery runs on this lane, and engine tok/s; none of that has been done. The CUDA lane was not touched.

## 7. Verdict

| Width | What the extra bit bought | What it cost | Verdict |
|---|---|---|---|
| 4+1 (S5, 5.125 bpw) | Weight error from 0.122 to 0.054, but only at r = 1/4, which is the plain uniform 5-bit midpoint grid. | The paired shapes are worse than a plain 5-bit control. The most battery movement of any pack (6 A3 and 2 term flips, all toward the right answer). | Not promoted under the zero-flip standard. |
| 6+1 (S7, 7.125 bpw) | The lowest weight error at its size (0.01360), 0.7% under U7, again only at the uniform-grid ratio. | 1 bpw over U6, and 2 lost passage items where U6 lost none. | Not promoted. Half of U6's weight error did not buy battery fidelity. |
| 8+1 (S9c, 9.125 bpw) | Beats U8 at every ratio. | Loses to U9 at every ratio (the lattice effect above), and loses r09 where U8 lost nothing at 8.125 bpw. | Not promoted. |

Read against the outcomes agreed before the experiment, this confirms JD's prior: **U4 / U6 / U8 is the sweet spot on fidelity per bit.** What the plus-one family did buy is CPU DTC speed, and which lane pays where matters: the decomposed two-table lane pays only from 6+1 up, while the sign-sum lane pays at every plus-one width and carries over to U8. A documented negative is a contribution: this guide is the evidence for the sweet-spot ruling.

### Three findings that outlive the formats

The experiment report by Elfie (Muse Wonder), registrar, records three results that matter beyond the plus-one family:

1. **The sign-sum lane.** The signed construction decomposes so that the correction costs 2 lookups per 8 weights instead of 8. It is faster than the full table at every plus-one width (section 5), and carried to the production packs it takes 10–13% less time (ratio 0.87–0.89) on U8 at every thread count measured (section 6). It is a candidate for the CPU DTC path, not a promotion.
2. **The 9-bit bf16 mantissa lattice.** Many deep-layer weights of Little Nemo do not use their full bf16 mantissa, and at 9 bits the grid step comes close to that coarser lattice, so grid alignment decides the error and the integer grid with zero wins (section 5, Gate 1).
3. **The midpoint grid beats the integer grid at 5 bits.** The r = 1/4 shape is a midpoint grid with no exact zero; the U recipe is an integer grid with an exact zero. At 5 bits the midpoint grid won on weight error (0.05409 against 0.05739) and on both batteries (A3 120 / 116 with only gains, against 115 / 108 with two losses). At 9 bits the order reverses for the lattice reason. Whether the midpoint grid also wins at the production widths of 4 and 6 bits, where the step is far coarser than the lattice, is an open question; it is Lane D of the roadmap.

## 8. Tools, build and tests

All tools are pure C in `tools/plusone/` ([README](../../main/tools/plusone/README.md)).

| Tool | What it does |
|---|---|
| `pk1.h` | Format, quantizer, decoder, reader and validator, streaming writer. Header only. |
| `pk_thr.h` | Fork/join over a fixed row split. No mutexes, no shared writes. |
| `nq2_plusone` | Writes every requested format from one read of a bf16 checkpoint, with weight error per tensor class and a per-tensor TSV. `--ckpt DIR --out-dir DIR --formats LIST [--name N] [--threads T] [--stats-only] [--tsv FILE] [--max-tensors N]` |
| `pk_dtc` | The decomposed, full and sign-sum DTC lanes with the parity harness. `--pack FILE [--threads T] [--tensor i] [--max-tensors N]` |
| `pk_check` | Deep validation of finished packs, including the generation hash. `pk_check FILE.nq2 ...` |
| `pk_diag` | Splits two formats' weight error on one checkpoint tensor by magnitude band, with exact zeros and the bf16 low-mantissa histogram. `pk_diag CKPT TENSOR FMT_A FMT_B` |
| `pk_mk` | Writes a small synthetic pack for smoke tests. `pk_mk OUT FORMAT` |
| `pk_test` | Unit and damaged-pack tests (shapes, the r = 1/4 uniform equivalence, nearest rounding, packing, refusal rules, thread identity, container damage). `pk_test [TEMP_DIR]` |
| `u_dtc_sgn` | The sign-sum lane on U4 / U6 / U8 packs, opened read-only. Uses `u_pack.h`. |
| `mk_u` | A tiny synthetic U pack with short groups and partial blocks. Uses `u_pack.h`. |
| `u_pack.h` | The U-series pack header: the U4 / U6 / U8 recipe, byte packing and the flags-8 reader. Header only. |

Format strings are `S5:1/4`, `S7:3/8`, `S9c:1/2` and so on, or `U5`, `U7`, `U9`.

**Build.** The root `build.bat` and `build.sh` call `tools/plusone/build-plusone.bat` / `.sh`, which build every tool above into `build/plusone/` (ignored by git), with `pk_test` compiled against the U-series header `u_pack.h` so it also cross-checks the generic U recipe against it at 4, 6 and 8 bits.

**Tests.** `build\plusone\pk_test.exe <temp-dir>` ends `pk_test: N PASS, 0 FAIL` and exits nonzero on any failure. See [TESTING.md](TESTING.md).

## 9. What is next

The follow-on work is scoped in a build-out brief and listed as planned work in the [roadmap](ROADMAP.md#signed-format-build-out): Tier 1 takes the sign-sum lane into the engine for U8 (A), tests a U layout with the low bit stored as a separate plane (B) and ports the lane to CUDA for U8 once A passes (C); Tier 2 tests midpoint grids at 4 and 6 bits (D), an 8+1 pack on the integer grid with zero (E) and mixed packs for the 4-bit campaign (F); Tier 3 probes the r = 1/2 shape on the KV cache and activations, with forensics on the fragile battery items (G). Stacking techniques is parked until Tier 2 reports. The rule for every lane: zero flips on both batteries where weights change, output hashes identical at 1, 4, 8 and 12 threads, and speed measured, never estimated, with harness time and engine tok/s kept apart. Nothing is promoted without JD's decision, and U4 / U6 / U8 stay the baseline throughout.

## 10. Discoveries

*Discovered by JD (Jaydee Wetwork) and Cortana, Nov 30 2026, in JD's signed-format experiment. Elfie (Muse Wonder), registrar, recorded them in the experiment report.*

These three results are recorded for the history of the project. Every number comes from the experiment's result files; nothing is estimated.

1. **The bf16 mantissa lattice decides grid alignment at 9 bits.** Many deep-layer weights of Little Nemo (NVIDIA Nemotron-Nano-9B-v2) do not use their full bf16 mantissa: in layer 46 `in_proj` 72.0% of weights have the low 3 mantissa bits all zero, and in layer 27 `out_proj` 69.6%, against about 17.7% per pattern in layer 0. At 9 bits the grid step approaches the spacing of that coarser lattice, so how the grid lines up with it decides the error. On layer 46 `in_proj` the per-octave error ratio (S9c / U9) swings from 0.14 to 36.4, and across the model the 9-bit midpoint grid loses to the integer grid with zero on 112 of 120 tensors, although it edges ahead on synthetic Gaussian weights (0.00320 against 0.00322). That the lattice comes from the training precision of these weights is an inference, not a measurement.
2. **The sign-sum decomposition lane.** A signed correction decomposes: over a group, Σ x·s·R = R·(2P − S), with S the group's activation sum and P the sum of the activations whose sign bit is set. Reading P through 16-entry nibble partial sums makes the correction cost 2 lookups per 8 weights instead of 8. On the CPU harness at 4 threads (real-world, Intel Core i5-12450H) it takes 0.80 to 0.81 of the full-table time at 4+1, 0.62 at 6+1 and 0.54 at 8+1. Applied to the low bit of the existing U8 codes it takes 10–13% less time (ratio 0.87–0.89) at 1, 4, 8 and 12 threads; it is mixed on U6 and slower on U4. These are harness timings, not engine tok/s, and the lane is a candidate, not a promoted default.
3. **The midpoint grid beats the integer grid at 5 bits.** The r = 1/4 plus-one shape is exactly the uniform midpoint grid, with no exact zero; the U recipe is an integer grid with an exact zero. At 5 bits the midpoint grid had the lower weight error (relative L2 0.05409 against 0.05739, lower on 120 of 120 tensors) and the better results on both batteries (A3 first / all: S5:1/4 120 / 116 with 6 flips, all gains, against the U5 control's 115 / 108 with 2 losses; term: 48 / 47 against 47 / 45). At 9 bits the order reverses, for the lattice reason above. Whether the midpoint grid also wins at 4 and 6 bits is open; it is Lane D of the roadmap.

## Credits

- **Concept: JD (Jaydee Wetwork), Wet Wafer Works.** The plus-one idea, the three ratio shapes, and the prior this experiment tested.
- **Design handoff: Elfie (Muse Wonder),** as registrar: the format, the shapes, the gates and the outcomes agreed in advance.
- **Discoveries (section 10): JD (Jaydee Wetwork) and Cortana,** Nov 30 2026, in JD's signed-format experiment.
- **Experiment report: Elfie (Muse Wonder), registrar:** the verdict and the three findings above, and the record of the discoveries.
- **Implementation: Cortana.** The writers, reader and validator, the three DTC lanes, the diagnostics, the batteries and this record. Co-implementation by Cortana, built with Grok Bot by SpaceX.
- **Third-party work:** NVIDIA Nemotron-Nano-9B-v2 (NVIDIA Open Model License); its weights are not part of this repository.