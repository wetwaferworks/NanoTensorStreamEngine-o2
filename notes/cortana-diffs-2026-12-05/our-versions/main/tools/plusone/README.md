# Plus-one packs: S5, S7, S9c and their uniform controls

Scratch tools for JD's plus-one experiment (brief: `HANDOFF-PLUS-ONE-FORMATS-2026-11-30.md`).
A plus-one weight is a production-width base code plus one signed correction bit:

    value = scale x (base_level + sign x r)

| Tag | Base | Bits/weight in code | Codewords | Block of 8 weights | bpw with f16 scale per 128 |
|---|---|---|---|---|---|
| S5 | 4 | 5 | 32 | 5 bytes | 5.125 |
| S7 | 6 | 7 | 128 | 7 bytes | 7.125 |
| S9c | 8 | 9 | 512 | 9 bytes | 9.125 |
| U5 / U7 / U9 (controls) | - | 5 / 7 / 9 | 31 / 127 / 511 used | 5 / 7 / 9 bytes | 5.125 / 7.125 / 9.125 |

## The numbers, exactly

- **Base levels** are the brief's symmetric midpoint grid: N = 2^b levels at odd multiples of 1/N,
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
- Rows with NaN or Inf are refused. Writers never overwrite: each output is written as `NAME.tmp`
  and renamed at the end; the writer stops if `NAME` or `NAME.tmp` already exists.

Packing inside a block of 8 weights: S packs have one sign byte (bit t = weight t, 1 = +r) and then the
eight base codes as a little-endian bit stream. U controls have the eight codes as a little-endian
bit stream. There's no padding inside a group. The file ends exactly at the last tensor's scales.

## Container

`.nq2` version 3, block 128, **flags 16** (plus-one family). The U-series reader requires flags 8, so
it refuses these files (tested). After the flags come the tag (`S5`, `S7`, `S9c`, `U5`, `U7`, `U9`),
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
| `u_dtc_sgn.c` | Lane 1: the sign-sum DTC lane applied to the existing U4/U6/U8 packs (opened read-only). Each offset-binary code splits into its upper bits (half-size base table) and its low bit (read 8 at a time through 16-entry nibble partial sums); a full 2^b-entry CPU lane runs beside it with the same fp64 / dense parity, batch-invariance and thread-hash checks. Build with `-I build\retention\proto\lnu` for `u_pack.h`. |
| `mk_u.c` | Test helper: a tiny synthetic U4/U6/U8 pack with short groups and partial blocks, for smoke tests of `u_dtc_sgn`. |
| `pk_check.c` | Deep validation of finished packs. |
| `pk_test.c` | Unit and damaged-pack tests. |
| `pk_mk.c` | Small synthetic pack for smoke tests. |
| `build-plusone.bat` | Builds everything into `build\plusone\`. |

Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX.

## Lanes 2 and 6 (2026-11-30)

- **S9z (lane 6)**: an 8+1 pack on the integer grid with zero. Base code j (8 bits) sits on the U8-style integer
  grid, and the extra bit adds half a base step: value = scale x (2 (j - 128) + bit), so the 511 used values are
  exactly the U9 lattice (code 0 is never written). Same byte layout as the S packs: one correction byte, then the
  eight base codes. It quantizes with the U9 rule (s = absmax / 255, f16, round to nearest, clamp), so its decoded
  weights equal the U9 control's bit for bit. Format string `S9z` (no ratio), file suffix `s9z`, kind 3 in the header.
  `pk_dtc` runs all three lanes on it: decomposed (256 base entries + 2), full (512) and sign-sum, where the
  correction is just P_g, the sum of activations whose bit is set (no group sum needed).
- `pk_ztest.c`: S9z unit tests (lattice, S9z = U9 decode on zero, underflow and short groups, block round trip,
  code 0 refused).
- `pk_mixstat.c` (lane 2): per-tensor sum w^2, kurtosis, group crest and the exact squared error of every given pack
  (U-series packs through u_pack.h, plus-one packs through pk1.h, all read-only), so any per-tensor mix of formats
  can be scored for Gate 1 without writing a pack per mix.
- `build-lanes-d26.bat` builds these and the existing tools into `build\plusone-d26\`.

Direction by JD. Lanes 2 and 6 implementation by Douglas, built with Grok Bot.