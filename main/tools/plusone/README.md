# Plus-one packs: S5, S7, S9c, their uniform controls, and U4M / U6M

Tools for JD's plus-one experiment. The design is described in [docs/PLUS-ONE-FORMATS.md](../../../research/docs/PLUS-ONE-FORMATS.md), with the full results.
A plus-one weight is a production-width base code plus one signed correction bit:

    value = scale x (base_level + sign x r)

| Tag | Base | Bits/weight in code | Codewords | Block of 8 weights | bpw with f16 scale per 128 |
|---|---|---|---|---|---|
| S5 | 4 | 5 | 32 | 5 bytes | 5.125 |
| S7 | 6 | 7 | 128 | 7 bytes | 7.125 |
| S9c | 8 | 9 | 512 | 9 bytes | 9.125 |
| U5 / U7 / U9 (controls) | - | 5 / 7 / 9 | 31 / 127 / 511 used | 5 / 7 / 9 bytes | 5.125 / 7.125 / 9.125 |
| U4M / U6M | 4 / 6 | 4 / 6 | 16 / 64, all used | 4 / 6 bytes | 4.125 / 6.125 |

## The numbers, exactly

- **Base levels** are the design's symmetric midpoint grid: N = 2^b levels at odd multiples of 1/N,
  L_j = (2j + 1 - N) / N (4+1: +-1/16 ... +-15/16). Base step 2/N.
- **r** is stored in the pack header as a fraction of the base step. The family allows 1/4, 3/8 and 1/2;
  anything else is refused by the writer and the reader.
- All values are whole numbers of the unit 1/(4N), so decoding is exact:
  `w' = (float)v * (float(scale) * 2^-log2(4N))`.
- **Scale**: one IEEE binary16 per 128 weights, `s = absmax / (largest value of the shape)`, round to
  nearest even. The shape's largest value lands on the group absmax, as `s = absmax / qmax` does in U4/U6/U8.
- **Rounding**: each weight takes the nearest representable decoded value over all base + sign
  combinations. Ties go to the smaller |value|, then the positive one. Deterministic, and
  identical at any thread count (tested).
- **r = 1/2** gives 2N + 1 distinct values (17 at 4+1, with exact 0 and exact +-1 x scale). Each shared
  value is always written with the lower code number, which is the pair (j, +). The deep check
  refuses a pack that holds the other code.
- **Zero groups**: plus-one packs store scale 0 (and the zero code) for an all-zero group or a scale that
  underflows f16. The U controls follow the U-series rule exactly (scale 1.0 with q = 0 for an all-zero
  group, scale 0 on underflow), and the unit test checks the generic U code against `u_pack.h` at 4/6/8 bits.
- **U4M / U6M** are the plus-one base midpoint grid with no correction bit: 2^b levels at odd
  multiples of half a step, no zero level, every code used (code 0 is `-(N-1)`). Kind `PK_M = 8`
  in the pack header. Scale `s = absmax / vtop`, same container flags 16.
- Rows with NaN or Inf are refused. Writers never overwrite: each output is written as `NAME.tmp`
  and renamed at the end; the writer stops if `NAME` or `NAME.tmp` already exists.

Packing inside a block of 8 weights: S packs have one sign byte (bit t = weight t, 1 = +r) and then the
eight base codes as a little-endian bit stream. U controls have the eight codes as a little-endian
bit stream. There's no padding inside a group. The file ends exactly at the last tensor's scales.

## Container

`.nq2` version 3, block 128, **flags 16** (plus-one family). The U-series reader requires flags 8, so
it refuses these files (tested). After the flags come the tag (`S5`, `S7`, `S9c`, `U5`, `U7`, `U9`, `U4M`, `U6M`),
kind, base, bits, r numerator and denominator, block bytes, group bytes, scale format (1 = f16),
alignment (256), zero code, a reserved 0 and the body offset. Then the tensor table follows, laid out as in the U packs. The generation is
FNV-1a over the format parameters, the tensor table and every code and scale byte. `pk_check`
recomputes it.

## Tools

| File | What it is |
|---|---|
| `pk1.h` | Format, quantizer, decoder, reader/validator, streaming writer. Pure C, header only. |
| `pk_thr.h` | Fork/join over a fixed row split. No mutexes, no shared writes. |
| `nq2_plusone.c` | Writes Little Nemo packs from the bf16 checkpoint, all requested formats in one read. Reports Gate 1 weight rel L2 per class, with a per-tensor TSV. |
| `pk_dtc.c` | Dense Tensor Compute CPU lane and the Gate 2 parity harness. The decomposed lane uses a base table (N entries) plus a 2-entry correction table per activation; the full lane uses one 2^bits table; the sign-sum lane keeps the base table and reads the correction from the block's sign byte a nibble at a time (16 partial sums per 4 activations plus one activation sum per group), so the correction costs 2 lookups per 8 weights. Controls are an fp32 dense GEMV and an fp64 reference. |
| `u_dtc_sgn.c` | The sign-sum DTC lane applied to the existing U4/U6/U8 packs (opened read-only). Each offset-binary code splits into its upper bits (half-size base table) and its low bit (read 8 at a time through 16-entry nibble partial sums); a full 2^b-entry CPU lane runs beside it with the same fp64 / dense parity, batch-invariance and thread-hash checks. Uses the U-series header `u_pack.h`. |
| `mk_u.c` | Test helper: a tiny synthetic U4/U6/U8 pack with short groups and partial blocks, for smoke tests of `u_dtc_sgn`. |
| `pk_check.c` | Deep validation of finished packs. |
| `pk_test.c` | Unit and damaged-pack tests. |
| `pk_mk.c` | Small synthetic pack for smoke tests. |
| `u_pack.h` | The U-series pack header: the U4 / U6 / U8 / U12 recipe (`s = absmax / qmax`, f16 scale per 128 weights, offset-binary codes), byte packing, the `.nq2` flags-8 reader, and the uniform deep check (`up_deep_check`). Header only. |
| `u_dtc_r16.c` | The Radix-16 Split DTC lane for U12 packs (opened read-only): the code's three nibbles index three 16-entry tables per activation (48 entries, the high place centered), with a full 4096-entry CPU lane beside it and the same fp64 / dense parity, batch-invariance and thread-hash checks. The naive offset-corrected split is a documented dead end in its header. Uses `u_pack.h`. |
| `u12_test.c` | Unit tests for the U12 width: every code and every level round-trips, saturation stays inside codes 1..4095, the stream layout agrees with UDEC12's, and a synthetic U12 pack round-trips through `up_open` + `up_deep_check` (a tampered copy is refused). |
| `u_conv.h` | The Ozaki II conversion candidates for U4 / U6 / U8 ([docs/OZAKI-II-CONVERSION.md](../../../research/docs/OZAKI-II-CONVERSION.md)): an exhaustive f16 scale search per group (`search`, which clips only inside the clip bound, default 1 weight per group by at most 1/4 step for at least 10% less error; or `noclip`, which never clips), scales fitted to the group's occupied bf16 lattice (`lattice`), and the opt-in extra level -(qmax + 1) (`neg`, allowed at U4 and U6, refused at U8). Same pack format; all options off is `up_quant_row` byte for byte. Also the occupied-lattice measurement. Header only. |
| `nq2_uconv.c` | Writes Little Nemo U4 / U6 / U8 packs with a recipe (`--recipe`) or a best-in-pool choice per tensor (`--pool`, `--min-gain`); `--recipe absmax` (the default) is byte-identical to the U packs on record. `--clip-bound N:STEPS:GAIN` sets the bound, and every clip is logged per tensor in the `.recipe.tsv` sidecar. Reports per tensor (`--tsv`), the occupied lattice (`--lattice-tsv`) and a mixed-width costing (`--price-mixed`); `--verify-against` compares with existing packs; `--stats-only` writes nothing. The CUDA scale-search lane is in `accel/build-gpuconv.bat` ([GPU-QUANTIZER.md](../../../research/docs/GPU-QUANTIZER.md)); `--no-gpu` turns it off. |
| `o2mid/pk_mconv.c` | The same bounded scale search for U4M / U6M and the S5 / S7 / S9c packs. `--recipe absmax` is byte-identical to `nq2_plusone`. `--only-class` writes a subset of tensor classes. The CUDA lane is the same build as `nq2_uconv`. |
| `u_conv_test.c` | Unit tests for `u_conv.h` and `u_crt.h`: bytes equal to `up_quant_row` with options off, no member worse than the baseline in any group, lattice groups exact, `neg` refused at U8, identical hashes at 1 to 12 threads, CRT against 128-bit sums. |
| `u_crt.h` / `u_crt_audit.c` | An exact reference for a packed dot product by residues and the CRT, with the paper's window condition. Audit only, never in the inference path: it measures the fp32 lanes and the fp64 reference against the true value and checks the stated error bound row by row. |
| `u_kmax.c` | Accumulator certificates for the DTC lanes (largest term, terms per accumulator, exact range, K_max, what happens past it) and checks of the hardware behaviours the integer lanes rely on, on the machine it runs on. |
| `build-plusone.bat` / `build-plusone.sh` | Build everything, `u_dtc_sgn`, `mk_u`, `pk_mconv` and the `pk_test` U cross-check included, into `build/plusone/`. The root build calls them. The CUDA converter lane is `accel/build-gpuconv.bat`, into `build/gpuconv/`. |

Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX.
