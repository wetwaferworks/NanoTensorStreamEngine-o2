# UDEC8, UDEC12 and UDEC16: decimal packs for NTSE

*Status as of 7 December 2026. This is a research record, not a product sheet: every number below comes from a measurement listed under [Evidence](#evidence), anything not yet measured is marked pending, and results resting on small samples say so. The model-agreement battery for UDEC12 was still running when this record was written; its section is a marked placeholder, not a result.*

**In one paragraph.** UDEC is JD's decimal number family for NTSE packs: a signed value written the way a person writes it, an integer part and decimal places, every step an exact decimal step. UDEC8 is ±9.9 in steps of 0.1, UDEC12 is ±9.99 in steps of 0.01, UDEC16 is ±99.99 in steps of 0.01. The three widths share the U family's container discipline (groups of 128 weights, one binary16 scale per group, `.nq2` version 3) under their own family flag (32). What the decimal digits buy is exactness of the steps themselves (0.1 and 0.01 are exact here; a binary float only approximates them, and its step grows with magnitude) and, for Dense Tensor Compute, the Split DTC table, factored by digit place: 20, 30 or 40 table entries per activation instead of 199, 1,999 or 19,999. What they cost is levels: a decimal count uses 199 of 256 codes at 8 bits, 1,999 of 4,096 at 12, and 19,999 of 65,536 at 16, so at equal width an integer format carries more levels and less quantization error. UDEC16's codes are the same size as bf16, so it has no compression case at all; its case is fidelity (measured conversion error about 19× below bf16's own round-trip noise on a full-precision signal) and exact decimal steps. The ladder stops at 16 bits by JD's direction.

---

## 1. Where we came from

**The design session, 7 December 2026.** JD designed the number in conversation that morning, starting from two small digit fields and refining it in his own words: fraction counts .01 to .09 with .10 as the rollover, the fraction resetting and the digit counting up (or borrowing, counting down). Odometer arithmetic. He chose the 12-bit form (±9.99, exact hundredths) as an upgrade to the 8-bit form, then directed the full family built into the repository: UDEC8, UDEC12, UDEC16, and the ladder stops at 16.

**The motivation is breeding.** NTSE packs are printed from packs: a child pack is quantized from a parent pack's decode. In a binary format every generation re-rounds through steps that are not the steps the values were written in, and the error compounds invisibly. In a decimal format the steps are the written steps at every generation: a value that reads 2.37 is 2.37, exactly, in units of its group scale, and re-quantizing it lands on the same count unless the group scale itself moves.

**The one compromise, flagged to JD at design time and accepted.** A signed digit −9..+9 is 19 states and a nibble holds 16, so the digits cannot sit in literal BCD nibbles with the sign carried on the digit. The stored code is instead the signed count (tenths or hundredths) in offset binary. The digit and fraction views recover JD's digits exactly from the count; nothing in the arithmetic changes.

---

## 2. The format

### 2.1 The number

| | UDEC8 | UDEC12 | UDEC16 |
|---|---|---|---|
| Written form | ±D.F | ±D.DD | ±DD.DD |
| Range (units of group scale) | ±9.9 | ±9.99 | ±99.99 |
| Step | 0.1 | 0.01 | 0.01 |
| Count | tenths t ∈ [−99, +99] | hundredths h ∈ [−999, +999] | hundredths h ∈ [−9999, +9999] |
| Levels | 199 | 1,999 | 19,999 |
| Code field | 8 bits | 12 bits | 16 bits |
| Codes used of the field | 199 of 256 | 1,999 of 4,096 | 19,999 of 65,536 |
| Bytes per 128-weight group (codes) | 128 | 192 | 256 |
| Scale per group | 1 × f16 | 1 × f16 | 1 × f16 |
| Nominal bits per weight | 8.125 | 12.125 | 16.125 |

The fraction rollover is inherent in the count: 0.99 + 0.01 is the count 99 + 1 = 100, which reads 1.00. Saturation is at the range ends: adding past ±9.9 / ±9.99 / ±99.99 stays at the end value.

### 2.2 The recipe

Per group of 128 consecutive weights along a row, exactly the U family's structure:

- `m = max |w|`, `s = m / vmax` (vmax = 9.9 / 9.99 / 99.99), and the stored scale `sd` is `s` rounded to binary16 (nearest-even);
- `count = round((w / sd) × step)` (step = 10 at UDEC8, 100 at UDEC12 and UDEC16), clamped to ±hmax (99 / 999 / 9999); the stored code is `count + hmax` (offset binary), so the zero code is hmax;
- the decode is `w' = (code − hmax) / step × sd`.

### 2.3 Byte packing

Group bytes follow the U-series formula, 16 × bits per group:

- UDEC8: one byte per code.
- UDEC12: a little-endian 12-bit stream, code k at bits 12k..12k+11 (the U6 style).
- UDEC16: a plain uint16 little-endian stream, code k in bytes 2k..2k+1. (Chosen over a packed decimal-digit layout: the count is the value, the stream is the simplest honest encoding of it, and the digit views are recovered arithmetically.)

### 2.4 The container

A UDEC pack is an ordinary `.nq2` version 3 stream (magic `NQ2\0`, block 128) with the UDEC family flag (`flags = 32`; see [FORMAT-AND-CONVERTER.md](FORMAT-AND-CONVERTER.md)). The header layout is the uniform family's, field for field: after the common prefix (entries = 1 << bits, totals, tensor count, per-tensor group counts, generation id, flags) come six u32 slots: bits, the hmax in the qmax slot, hmax again in the offset slot, scale format 1 (binary16), alignment 256, reserved 0; then the body offset and the tensor table (name, rows, cols, groups, code offset/bytes, scale offset/bytes). Codes then scales per tensor, each 256-byte aligned.

The generation id is an FNV-1a 64 chain over the tag `NQ2D`, the bit width, the tensor count, each tensor's name and shape, then each tensor's codes and scales in order. The UDEC reader (`ud_open` in `main/tools/plusone/u_dec.h`) requires flags 32 and refuses the other families; the uniform and plus-one readers refuse UDEC files in turn. `pk_check` dispatches on the flags word and deep-checks UDEC packs (payload legality and the generation hash) alongside the plus-one family.

### 2.5 Edge cases

- A short last group is padded with the zero code and still carries a full scale.
- A group whose scale underflows to f16 zero is stored with scale 0 and every code the zero code; the checker requires exactly that.
- Codes outside [0, 2·hmax] cannot be produced by the writer and are refused by the checker (the field is wider than the count range at every width; see §5).
- Rows containing NaN or Inf are refused by the converter.

---

## 3. Fidelity

Measured by `u_dec_test` on 512 × 4,096 = 2,097,152 real bf16 weights (a Nemotron Omni audio-encoder tensor, shard 1), grouped quantization as in §2.2:

| Format | Levels | Bits/weight | Relative L2 |
|---|---|---|---|
| U6 | 63 | 6.125 | 0.027964 |
| U8 | 255 | 8.125 | 0.006828 |
| UDEC8 | 199 | 8.125 | 0.008757 |
| UDEC12 | 1,999 | 12.125 | 0.000871 |
| UDEC16 | 19,999 | 16.125 | 0.000095 |

The decimal penalty at equal width is exactly the levels ratio: UDEC8's error is 1.28× U8's, and 255/199 = 1.28. UDEC12 lands where the same arithmetic predicts from U8 (0.00683 × 255/1999 = 0.000871, measured 0.000871), and UDEC16 a further ~9.2× below UDEC12.

**The bf16 comparison, stated honestly.** On the weights file itself a bf16 round trip would be exact by construction (the values are already bf16) and would prove nothing, so the comparison was run on a full-precision synthetic signal: 1,048,576 seeded Gaussian samples (σ = 0.05), each quantized fp32 → bf16 → fp32 against fp32 → UDEC → fp32 on the same samples:

| Path | Relative L2 |
|---|---|
| bf16 round trip | 0.001654 |
| UDEC12 | 0.000822 |
| UDEC16 | 0.000089 |

UDEC16's conversion error is 18.6× below bf16's own round-trip noise floor on the same signal. That is the honest form of the claim "UDEC16 is more faithful than the bf16 it would replace": it compares conversion noise against conversion noise, on data that has full fp32 precision to lose.

---

## 4. Dense Tensor Compute: Split DTC

A UDEC count is a sum of decimal digit places: h = 100·D + 10·T + U at UDEC12, h = 1000·A + 100·B + 10·T + U at UDEC16. A weight times an activation therefore factors by place:

```
w·x = (sd/step) · sign · Σ_places (place · digit) · x
```

The technique is **Split Dense Tensor Compute (Split DTC)**, JD's name for it (Gizmo proposed RSDTC, Radix-Split Direct Tensor Compute; JD declined it in favor of his own name). Instead of one table of every count, the Split DTC lane builds one 10-entry table per place (`x · place · d` for digit d), and applies each weight as one lookup per place, the adds between them, and one sign multiply, with the group scale applied once per group. Entries per activation: UDEC8 20 (2 places), UDEC12 30 (3), UDEC16 40 (4), against 199 / 1,999 / 19,999 for the full tables and 256 for the U8 full table.

**Prototype measurements** (bench harness, 8 tensors of 64 × 4,096 cut from the same weights file, single thread, warm caches; full report in the evidence):

| Lane | Entries/act | Table build / vector | Apply only | Build+apply sweep | Table memory at C = 6656 |
|---|---|---|---|---|---|
| U8 full | 256 | 303–370 µs | 155–163 Mw/s | 132–136 Mw/s | 6.50 MiB |
| U8 sign-sum | 132 | 201 µs | 148–156 Mw/s | 133–134 Mw/s | 3.35 MiB |
| UDEC12 full | 1,999 | 6,139–8,380 µs | 37–54 Mw/s | 20–22 Mw/s | 50.76 MiB |
| **UDEC12 Split DTC** | **30** | **47–70 µs** | **147–153 Mw/s** | **145–149 Mw/s** | **0.76 MiB** |

Parity in the prototype: every lane within 1e-6 relative L2 of both an fp64 reference and an fp32 dense control on the format's own decode, batched applies bit-identical to single applies; the Split DTC lane's worst readings were 2.99e-07 (vs fp64) and 4.60e-07 (vs dense), the same class as the U8 lanes.

**Production lane.** `main/tools/plusone/u_dtc_dec.c` carries both lanes (full-table control and Split DTC) for all three widths under the same discipline as `u_dtc_sgn.c`: fp64 reference, fp32 dense control, 1e-6, batch invariance, thread-invariant output hash. On the synthetic packs written by `u_dec_test` it passes at every width; worst Split DTC readings 3.56e-07 vs dense (UDEC12) and 4.25e-07 vs dense (UDEC16). A table-build micro-measurement in `u_dec_test` (C = 4096, shared bench, treat as class not gospel): U8 full ≈ 350–490 µs per vector, UDEC12 split ≈ 33 µs, UDEC16 split ≈ 26 µs.

**Where the win is, plainly.** The split lane's advantage is structural: table build cost and table memory collapse (30 multiplies per activation against 256; 0.76 MiB against 6.50 MiB at Glimmer width), and the full decode sweep (build + apply, the decode regime where tables are rebuilt per token) is the best of any table lane measured, about 8% ahead of both U8 lanes, the entire margin from the build side. Raw apply with tables prebuilt is a **tie** with the U8 lanes, not a win: the extra lookups, adds, sign multiply and code unpack consume the cache advantage at C = 4096. Whether the tie breaks in split's favor at larger widths is plausible and untested.

---

## 5. The honest costs

- **Exactness ends at the code.** The decimal codes are exact, but the group scale is binary16 and DTC accumulation is fp32, so the complete scaled tensor representation is not decimal-exact end to end: decoding multiplies each exact count by an approximated binary scale, and every sum after that is binary floating point. What is exact is the counts themselves, their step structure, and their re-quantization; the fp32 values a tensor decodes to are approximations, as in every other family here. (This catch came out of Gizmo's review and is recorded here at JD's direction.)
- **Levels.** The decimal count uses 199 of 256 codes at 8 bits (78%), 1,999 of 4,096 at 12 (49%), 19,999 of 65,536 at 16 (31%). Against a hypothetical integer format at the same width the levels penalty is 1.28× / 2.05× / 3.28×, and quantization error scales with it (measured at 8 bits: exactly 1.28×). The unused codes are the price of exact decimal steps; they are not recovered by anything. (At 12 bits the integer format is no longer hypothetical; it shipped as U12, §8, and its measured fidelity is exactly the predicted half of UDEC12's error.)
- **Apply cost.** Per weight, the Split DTC lane costs 2 lookups + 1 add (UDEC8), 3 + 2 (UDEC12), 4 + 3 (UDEC16), plus a sign multiply and the code unpack, against 1 lookup + 1 add for the U8 full table. Measured consequence: apply throughput ties the U8 lanes rather than beating them (§4).
- **The full-table lanes are controls, not lanes.** UDEC12 full costs 6–8 ms of table build per vector and 50.76 MiB per vector at C = 6656; its sweep runs 7× slower than split's. UDEC16 full is 19,999 entries: 507.8 MiB per vector at C = 6656 and roughly 0.6–0.8 s of build per vector in the production tool. Splitting by digit place is not an optimization for UDEC DTC; it is what makes UDEC DTC possible at all.
- **UDEC16 does not compress.** At 16.125 bits per weight it is slightly larger than the bf16 it converts from. Its case is §3's fidelity and the decimal steps, nothing else.
- **Range.** There is no tiny end and no huge end: a UDEC value saturates at its written range in units of the group scale. Dynamic range lives in the per-group binary16 scale, exactly as in the U family; a group whose weights span more than the format's ratio (about 200:1 at UDEC8, 2,000:1 at UDEC12, 20,000:1 at UDEC16, max to smallest representable step) quantizes its small end to zero.

---

## 6. Model agreement

**Measured 7 December 2026: UDEC12 first-token agreement 5/5, against both the bf16 reference logits and the U8 pack, on the five fixed validate prompts. The claim is transitive and is labelled as such below; no lossless claim of any kind is made for any UDEC width.**

The pack: a UDEC12 pack of the Muse Glimmer 30B text stack (418 tensors, 27,853,389,824 weights, 42,215,338,752 bytes, generation `96e6721a9fe5d7d4`, recomputed from the file's own bytes by an independent verifier: MATCH), converted from the validated U8 pack's decode (the raw bf16 checkpoint was discarded on 5 December, so there is no direct bf16 conversion of UDEC12; that is the reason for the transitive label). Per-tensor relative L2 of the UDEC12 decode against the U8 decode over all 418 tensors: aggregate **0.000884**, worst 0.001304 (layers.51 v_proj), best 0.000825; about 7.9× tighter than the U8 pack's own distance to bf16 (0.00696, §3's standard).

The battery: the engine's standard `validate`, the five fixed prompts, one batched pass per side, reference the bf16 logits dumped 4 December (`glimmer_ref.bin`). Both sides ran against the checkpoint with its RMSNorm gains restored as a norms-only extract (the gains are the only checkpoint tensors the engine reads in pack mode; provenance recorded with the extract). The U8 side (stock engine) reproduced its 4 December values digit for digit in the same session (agreement 5/5; logit cos 0.999959 / 0.999989 / 0.999994 / 0.999998 / 0.999994), which also proves the restored norms drive the engine identically to the original checkpoint. The UDEC12 side ran in a scratch copy of `nq2_glimmer_infer` carrying the flags-32 patch that later shipped as this repository's engine support:

| Prompt | bf16 ref | U8 | UDEC12 | UDEC12 logit cos / rel L2 vs ref |
|---|---|---|---|---|
| "The capital of France is" | 13796 " Paris" | 13796 " Paris" | 13796 " Paris" | 0.999953 / 0.0097 |
| "The first person to walk on the moon was" | 71559 " Neil" | 71559 " Neil" | 71559 " Neil" | 0.999989 / 0.0059 |
| "Water is made of hydrogen and" | 18841 " oxygen" | 18841 " oxygen" | 18841 " oxygen" | 0.999994 / 0.0038 |
| "In a shocking turn of events, the small town of" | 612 " [" | 612 " [" | 612 " [" | 0.999997 / 0.0029 |
| "The mitochondria is known as the powerhouse of the" | 3487 " cell" | 3487 " cell" | 3487 " cell" | 0.999994 / 0.0036 |

Top-5 overlap against the reference: 5/5 on every prompt. UDEC12's logit distances to the bf16 reference sit at the U8 pack's own distance scale (rel L2 0.0029–0.0097 against U8's 0.0022–0.0091), exactly as expected for a pack converted from the U8 decode: the battery proves the UDEC12 conversion preserved the U8 pack's first-token behaviour on these five prompts, and measures UDEC12's distance to bf16 only through the U8 pack. It is not a direct bf16 conversion test, first-token agreement on five prompts is not a lossless proof, and **no UDEC width is called lossless on the strength of this battery.** UDEC8 and UDEC16 have no model pack and no model-agreement result; their records are §§3–5. The full test record (conversion, verification, battery logs) is the bench model-test report cited in Evidence. The engine in this repository reads UDEC packs (`nq2_glimmer_infer --pack`, family chosen from the flags word; `validate --packdec12 / --packdec16`), so the battery can be re-run from the shipped tools wherever a full pack and the checkpoint norms exist.

---

## 7. What's next

- Run the same battery for UDEC16 if a pack is built; a direct-from-bf16 UDEC12 conversion (the checkpoint is no longer on the bench) would retire §6's transitive label.
- A DTC seat for the Glimmer engine (the engine currently decodes rows densely; the Split DTC lane is proven in the plusone toolset, not yet wired into the forward pass).
- Nothing above 16 bits. The ladder stops at UDEC16 by JD's direction.

---

## 8. The integer sibling: U12 and the Radix-16 Split

Gizmo's review of the UDEC brief (2026-12-07) generalized §4's factoring: for a radix *b* with *d* digits, table construction falls from O(b^d) to O(d·b), and decimal is only the first radix the split was demonstrated on. He proposed testing radix 16. JD's ruling: UDEC is the flagship method; the radix-16 lane is built and kept as a measured option. This section is its specification and its record.

**The format (U12).** U12 is not a new family: it is the uniform pack (`u_pack.h`, container flag 8) at 12 bits, the next width on the same recipe as U4 / U6 / U8. qmax 2047, offset 2048, 4,095 symmetric levels (−2047..+2047; code 0 appears only under the converter's `neg` recipe), groups of 128 with one binary16 scale per group (scale = group max / 2047), 192 bytes of codes per group, 12.125 bits per weight with scales. The 12-bit little-endian code stream is byte-identical in layout to UDEC12's (§2.3); only the meaning of the codes differs (integer levels here, decimal hundredths counts there). Everything in the uniform toolchain reads it: `nq2_uconv` and `nq2_uconv_glimmer` accept `--bits 12`, `pk_check` deep-checks it, `nq2_udec_conv --from-pack` converts from it, and the Glimmer engine decodes it (`--pack`, and `validate --pack12`).

**The lane (Radix-16 Split DTC).** A U12 code is three nibbles, c = 256·n2 + 16·n1 + n0, extracted by shift and mask, so the table factors into three 16-entry tables per activation (**48 entries**, against 4,096 unfactored): T2[k][n] = x_k · 256 · (n − 8), T1[k][n] = x_k · 16 · n, T0[k][n] = x_k · n, applied as 3 lookups + 2 adds per weight with the group scale applied once per group. Production lane: `main/tools/plusone/u_dtc_r16.c`, under the same parity discipline as the other DTC lanes.

**The centered high place is required; the naive form is a measured dead end.** The first form tried kept the high place uncentered (T2[k][n] = x_k · 256 · n) and removed the offset once per group, sb − 2048 · Sx_g over the group's activation sum Sx_g. It **failed** the 1e-6 parity bar, marginally: worst 1.07e-06 against the fp64 reference and 1.12e-06 against the dense control, 5 of 8 tensors passing. The cause is cancellation: the group sum accumulates terms up to 4095 · x and then subtracts 2048 · Sx_g, two large nearly equal quantities, and their fp32 rounding difference lands on a much smaller result. Centering the high place (n2 − 8, so c − 2048 = 256·(n2−8) + 16·n1 + n0 exactly) makes every accumulated term the same magnitude the dense control sums; no offset correction and no Sx_g are needed, and the lane passes 8 / 8 at 2.94e-07 vs fp64. The offset-corrected form is documented as a dead end in the lane's header so nobody re-ships it.

**Measured** (bench battery, 2026-12-07, the same harness, data and session as §4's controls re-run in-session; full record in the experiment report cited in Evidence):

| | UDEC12 digit-split | U12 Radix-16 split (centered) |
|---|---|---|
| Levels | 1,999 | 4,095 |
| Fidelity, relative L2 (2,097,152 weights) | 0.000871 | **0.000426** |
| Table entries / activation | **30** | 48 |
| Table build / vector (C = 4096) | **43 µs** | 106 µs |
| Apply only | 154.0 Mw/s | 153.1 Mw/s |
| Build+apply sweep | **148.1 Mw/s** | 144.1 Mw/s |
| Table memory at C = 6656 | **0.76 MiB** | 1.22 MiB |
| Parity (bar 1e-6) | PASS 8/8, worst 2.99e-07 | PASS 8/8, worst 2.94e-07 |

The unfactored controls frame both: a full 4,096-entry table costs 6,432 µs of build per vector and 104.00 MiB at C = 6656, and its sweep runs 22.8 Mw/s; the factoring is what makes a 12-bit integer table lane possible at all, at either radix.

**Production verification.** `make check` runs the lane's parity battery on the synthetic U12 pack written by `u12_test` (both lanes PASS; split-c worst 2.86e-07 vs fp64, 4.96e-07 vs dense, batch-invariant bit for bit), and the same battery passes 18 / 18 on a U12 pack produced by `nq2_uconv_glimmer --bits 12` from a synthetic checkpoint (split-c worst 2.87e-07 vs fp64). No U12 pack of the real Glimmer checkpoint exists yet (the checkpoint is not on the bench), so **no model-agreement claim is made for U12**; the engine's `validate --pack12` seat is ready for one.

**Positioning, plainly.** At equal pack size the integer format carries half of UDEC12's quantization error (0.000426 against 0.000871), because it uses all 4,095 codes where the decimal count uses 1,999: that is §5's levels penalty, measured at 12 bits exactly as predicted. In exchange it gives up everything the decimal structure buys: its table is 48 entries against 30, its build is 106 µs against 43, its sweep is 144.1 against 148.1, and its steps are binary fractions of the group scale, not exact decimal hundredths. Per JD's ruling UDEC remains the flagship; U12 with the Radix-16 split is a kept, measured option for seats where fidelity per width matters more than the compute axes.

*Credits for this section: the generalization was suggested by Gizmo's review of the UDEC brief; the implementation is Elfie's; the decision to build and keep it is JD's.*

## Evidence

- `main/tools/plusone/u_dec.h` — the format: quantizers, decoders, container reader, deep check.
- `main/tools/plusone/u_dec_test.c` — unit batteries (every value at every width), container round-trip, the §3 fidelity and bf16-comparison measurements, the §4 table-build micro-measurement. Run: `u_dec_test ~/workspace/bench-tmp/udec_weights.bf16 PREFIX` on the bench (the weights file is a bench artifact, not in this repository).
- `main/tools/plusone/u_dtc_dec.c` — the production DTC lanes; `make check` in `main/tools/plusone` runs its parity battery on synthetic UDEC12 and UDEC16 packs.
- `main/tools/plusone/nq2_udec_conv.c` — the converter (bf16 checkpoint, Glimmer or Nemo enumeration, or `--from-pack` from a uniform U pack).
- `main/tools/plusone/u_pack.h` — the uniform family including the U12 width (§8): quantizer, decoder, container reader, deep check.
- `main/tools/plusone/u_dtc_r16.c` — the production Radix-16 Split DTC lane (§8); `make check` runs its parity battery on the synthetic U12 pack written by `main/tools/plusone/u12_test.c`.
- Bench experiment report for §8's table and the centered-place finding: `udec-experiments/REPORT.md` experiment 1 in the bench working files (2026-12-07), harness `udec_exp.c` alongside it.
- Bench prototype report for §4's table: `udec12-dtc-lane/REPORT.md` in the bench working files (2026-12-07), harness `udec_dtc.c` alongside it.
- Model test for §6: `udec12-model-test/REPORT.md` in the bench working files (2026-12-07): the converter and verifier sources, the per-tensor L2 table, and the validate logs (`val_u8_2026-12-07.log`, `val_udec12_2026-12-07.log`) alongside it. The UDEC12 pack itself is a bench artifact, not in this repository.
- Fidelity weights: 512 × 4,096 bf16 values extracted from a Nemotron Omni audio-encoder tensor (shard 1) by its safetensors `data_offsets`; bench file `udec_weights.bf16`.

## Credits

Format design by JD (David Rittenhouse), in the 7 December 2026 design session: the digit structure, the .10 rollover, the width ladder, and the call to build the family into the repository. Implementation by Elfie (Muse Wonder): the format header, converter, checker dispatch, engine decode path, production DTC lane, tests and this record.
