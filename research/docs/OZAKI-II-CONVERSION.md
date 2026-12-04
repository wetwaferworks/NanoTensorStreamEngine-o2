# Ozaki II ideas in the U4 / U6 / U8 converter (December 2026)

This note covers what we took from Mazumder, Calotoiu and Hoefler,
"FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have"
(ETH Zurich, arXiv:2609.37693), what we built from it, and what it measured
on Little Nemo (Nemotron Nano 9B v2, 120 projection tensors). Credit for the
method is theirs; credit for the scheme itself is due to Ozaki and coauthors.
The citations are below, and in full in [CREDITS.md](CREDITS.md). Any mistakes
in carrying the method over are ours.

The papers, with every author named:

- Katsuhisa Ozaki, Takeshi Ogita, Shin'ichi Oishi and Siegfried M. Rump,
  "Error-free transformations of matrix multiplication by using fast routines
  of matrix multiplication and its applications", *Numerical Algorithms*
  59(1), 95–118, 2012. DOI: 10.1007/s11075-011-9478-1.
- Katsuhisa Ozaki, Yuki Uchino and Toshiyuki Imamura, "Ozaki Scheme II: A
  GEMM-oriented emulation of floating-point matrix multiplication using an
  integer modular technique", arXiv:2504.08009, 2025, DOI:
  10.48550/arXiv.2504.08009; journal version in *The International Journal of
  High Performance Computing Applications*, 2026 (first published online
  28 July 2026), DOI: 10.1177/10943420261467787.
- Hiroyuki Ootomo, Katsuhisa Ozaki and Rio Yokota, "DGEMM on integer matrix
  multiplication unit", *The International Journal of High Performance
  Computing Applications* 38(4), 297–313, 2024. DOI: 10.1177/10943420241239588.
- Yuki Uchino, Katsuhisa Ozaki and Toshiyuki Imamura, "Performance
  enhancement of the Ozaki Scheme on integer matrix multiplication unit",
  *The International Journal of High Performance Computing Applications*
  39(3), 462–476, 2025. DOI: 10.1177/10943420241313064.
- Yuki Uchino, Katsuhisa Ozaki and Toshiyuki Imamura, "High-Performance and
  Power-Efficient Emulation of Matrix Multiplication using INT8 Matrix
  Engines", in *Proceedings of the SC '25 Workshops of the International
  Conference for High Performance Computing, Networking, Storage and
  Analysis*, pp. 1824–1831, 2025. DOI: 10.1145/3731599.3767539 (also
  arXiv:2508.03984).
- Pratyai Mazumder, Alexandru Calotoiu and Torsten Hoefler, "FP64 Is All You
  Want, INT8 Is All You Need, FP4/6/8 Is All You Have" (ETH Zurich,
  arXiv:2609.37693, 2026).

Our conversion implementations and studies reference these papers.

What we borrowed is the method, not the speedups. The paper picks a scheme by
an exact search over a stated pool of candidates, gives every candidate a
certified error bound, and writes down which hardware behaviours it trusted
and which it measured. All three fit our converter. Its Blackwell
throughput numbers do not, and they are not claimed here (section 9).

## 1. The one rule that keeps this safe: the pack format does not change

Every new conversion option changes only one thing, the f16 scale chosen for
each 128-weight group. The file is still `.nq2` v3, flags 8, offset-binary
codes, `w' = (code - off) * f16 scale` (see [U-PACK-4-6-8-BIT.md](U-PACK-4-6-8-BIT.md)).
So every reader, every DTC lane and every CUDA kernel reads the new packs
unchanged, at the same bits per weight and the same decode work.

With every option off, `nq2_uconv` is the old writer byte for byte. On the
real model, all 120 tensors at U4, U6 and U8 come out byte-identical to the
packs on record (`--verify-against`, 0 differ at each width). On the
synthetic fixture the packs hash the same on Linux (gcc 14.2) and on Windows
(MSYS2 UCRT64, gcc 16.2).

The one exception is `neg` (section 3), which uses code 0, the one code the
format so far never wrote. That is a change to the contract. JD allowed it at
U4 and U6 on 1 Dec 2026 (12:26 PM ET); it stays refused at U8.

## 2. Tools

| Tool | What it does |
|---|---|
| `tools/plusone/u_conv.h` | The candidate pool, the per-group choice and the occupied-lattice measurement. Header only, pure C, no locks. |
| `tools/plusone/nq2_uconv.c` | The converter. `--recipe` for one recipe on every tensor, `--pool` for the best member per tensor, `--stats-only` to measure without writing. |
| `tools/plusone/u_crt.h`, `u_crt_audit.c` | An exact dot-product reference by residues and the CRT. Audit only; never in the inference path. |
| `tools/plusone/u_kmax.c` | Accumulator certificates per DTC lane and checks of the hardware behaviours they rely on. |
| `tools/plusone/u_conv_test.c` | 72,108 checks, 0 failed, on Linux and on Windows, including the clip bound (test 7). |
| `tools/plusone/o2mid/pk_mconv.c` | The same bounded scale search for the plus-one family packs (U4M / U6M midpoint grids and the S5 / S7 / S9c signed-correction packs). `--recipe absmax` is byte-identical to `nq2_plusone`. It builds against `tools/plusone/pk1.h`, which defines the U4M / U6M kind. The CUDA lane is in [GPU-QUANTIZER.md](GPU-QUANTIZER.md). |

The CPU tools build with `build-plusone.sh` / `build-plusone.bat`. The CUDA lane of `nq2_uconv` and `pk_mconv` builds with `accel/build-gpuconv.bat` (see [GPU-QUANTIZER.md](GPU-QUANTIZER.md)).

## 3. The candidate pool (memo 2.1)

| Member | What it picks per group | Clips? | Cost at run time | Default |
|---|---|---|---|---|
| `absmax` | `absmax / qmax`, rounded to f16 (the recipe on record) | never | none | yes |
| `noclip` | the f16 scale with the lowest squared error among those that never clip the largest weight | never | none | opt-in |
| `search` | the f16 scale with the lowest squared error in a window below and above absmax (U4 0.70 to 1.02, U6 0.86 to 1.02, U8 0.93 to 1.02; `--window` changes it) | only inside the clip bound (section 3.1) | none | opt-in |
| `lattice` | power-of-two and `d * n` scales fitted to the bf16 values the group actually holds (section 4), so many weights land on the grid exactly | never | none | opt-in |
| `neg` | lets a group use level `-(qmax + 1)`, which is code 0 | n/a | none in the CPU lanes; refused at U8 | opt-in; allowed at U4 and U6 (JD, 1 Dec) |

Recipes combine members with `+` (`search+lattice`, `noclip+lattice`). In
every group a combined recipe takes the best candidate, ties going to
absmax, so no group is ever worse than the recipe on record. The tests check
that in every group.

`--pool A,B,C` adds the per-tensor selector: absmax is member 0, and a tensor
moves off it only if another member lowers its squared error by at least
`--min-gain` (default 1%). The chosen recipe per tensor goes to a
`<pack>.recipe.tsv` sidecar.

### 3.1 The clip bound

JD's rule (1 Dec 2026, 12:26 and 12:39 PM ET): clipping is avoided, allowed
only when it lowers the error, and then bounded, and every clip is logged.
Over-clipping costs accuracy, so the bound is tight. A weight counts as
clipped when it lands more than half a step from its level. A scale that
clips is used only if:

1. at most N weights of the 128 in the group clip;
2. none of them clips by more than STEPS steps beyond the end level;
3. it lowers the group's squared error by at least GAIN against the best
   scale that clips nothing.

Otherwise the best scale that clips nothing is kept. The default is
`--clip-bound 1:0.25:0.10`: one weight per group (0.78%), a quarter step (so
the clipped weight's error stays under 3/4 step), and at least 10% less
error. `noclip` sets N to 0. With `neg` the grid is asymmetric, so the
clipped weight is the largest on its own side of the grid. The search window
starts no lower than the bound allows.

Every clip is logged per tensor:
- the `.recipe.tsv` sidecar has `groups`, `clip_groups`, `clip_weights`,
  `clip_steps_max` and `clip_rel_max` (the largest clip as a fraction of the
  weight);
- `--tsv` repeats them per member;
- the run summary prints the totals.

How often it fires, on the test fixture (311,160 weights in the real tensor
shapes), squared error against absmax:

| Bound | U4 `search+lattice+neg` | U6 `search+lattice+neg` | U8 `search+lattice` |
|---|---|---|---|
| none (before 1 Dec) | 77% of groups clip, up to 2.45 steps | | |
| 1:0.5:0.05 | -23.3%, 35.5% of groups | -5.91%, 3.8% | -5.00%, 1.4% |
| **1:0.25:0.10 (default)** | **-20.25%, 2.7% (79 weights, at most 0.25 step, 9.7% of the weight)** | **-5.82%, 0.14%** | **-4.97%, 0.55%** |
| never clip (`noclip+lattice+neg`) | -20.16% | | |

The tight bound keeps almost all of the gain of never clipping, and clips
only in the few groups where it clearly pays. The weight-error figures in
the next section were measured before the bound; tonight's whole-model run
gives the bounded ones.

Why `neg` is refused at U8: the AVX2 sign trick computes `|w|` with
`vpsignb`, and `vpsignb(-128)` is -128, not +128 (checked on both machines,
section 8). At U4 and U6 the levels fit in a byte with room to spare, so
there the cost is only the contract change.

### Measured on Little Nemo, weight error only

The table gives squared weight error against absmax. Real-world, measured on an Intel Core i5-12450H. These are weight-space numbers: they do not say
whether the 139-item battery flips go away, and nothing ships on them alone.

Every fourth tensor (30 of 120), 256 evenly spaced rows each
(`--tensor-stride 4 --row-sample 256`):

| Member | U4 | U6 | U8 |
|---|---|---|---|
| `noclip` | -13.1% | -11.3% | -12.7% |
| `search` | -20.6% | -14.0% | -16.3% |
| `lattice` | -12.1% | -9.9% | -51.6% |
| `noclip+lattice` | -13.1% | -12.6% | -50.9% |
| `search+lattice` | -20.6% | -15.1% | -54.0% |
| `search+lattice+neg` | -27.6% | -18.0% | refused |
| weight rel L2, best member (absmax) | 0.1024 (0.1204) | 0.0249 (0.0275) | 0.0045 (0.0066) |

The first four tensors in full (layers 0 and 1, every row):

| Member | U4 | U6 | U8 |
|---|---|---|---|
| `noclip+lattice` | -11.2% | -5.2% | -8.0% |
| `search+lattice` | -18.8% | -6.3% | -8.3% |

Notes on those figures:

1. These are estimates. The sample and the first layers disagree at U8
   (-54% against -8%), so the U8 lattice gain sits in particular tensors,
   and the sample's stride happens to miss the Mamba out_proj and MLP
   down_proj classes. The whole-model figure is the first job tonight
   (stats only, about 80 minutes). It was started this afternoon and
   stopped itself after two minutes when keyboard or mouse input
   resumed, as the run rules require.
2. The pool runs every member per tensor, so here it ends up on
   `search+lattice+neg`, the lowest error; a pool without `neg` is
   `--pool noclip,search,lattice,noclip+lattice,search+lattice`.
3. Conversion time, real-world on an Intel Core i5-12450H, 6 threads,
   below-normal priority), measured on four real tensors: `search+lattice`
   takes about 14 min for the whole model at U4, about 6 min at U6 and
   about 4 min at U8; `noclip+lattice` about 5, 3 and 2 min. Absmax at all
   three widths takes 2.6 min. Writing the files adds disk time.

## 4. The occupied lattice (memo 2.6, Q5)

bf16 has 7 stored mantissa bits, so a group can only hold values on a coarse
grid. `--lattice-tsv` measures how much of that grid the weights really use.

Little Nemo, all 120 tensors (real-world, Intel Core i5-12450H):

| Measure | Little Nemo | Uniform random bits |
|---|---|---|
| mantissa values used | 128 of 128 | 128 |
| mantissa entropy | 5.077 bits | 7 |
| low 1 mantissa bit zero | 85.42% of weights | 50% |
| low 2 bits zero | 71.10% | 25% |
| low 3 bits zero | 67.03% | 12.5% |
| low 4 bits zero | 65.71% | 6.25% |
| groups whose whole lattice fits the grid exactly | 0.0126% at each width | |

So about two thirds of the weights have only 3 significant mantissa bits.
That is what the `lattice` member uses. Only a handful of groups fit exactly
as a whole, so it helps by getting more weights onto the grid, not whole
groups.

## 5. Per-channel bases and mixed widths (memo 2.7)

JD's ruling stands: one recipe at 4, 6 and 8 bits. A mixed pack is a format
change, so the converter only prices one (`--price-mixed`). It writes a
greedy ladder that upgrades the tensor with the best error drop per byte,
U4 to U6 to U8, one step at a time. Little Nemo:

| Bytes vs all-U4 | Weight rel L2 |
|---|---|
| 1.00 (all U4) | 0.1219 |
| 1.05 | 0.1150 |
| 1.10 | 0.1081 |
| 1.25 | 0.0853 |
| 1.49 (about all U6) | 0.0278 |
| 1.97 (all U8) | 0.0067 |

The ladder is fairly flat: no small set of tensors carries the U4 error. This
is a costing for a mixed-width layout, not a pack.

Per-channel bases: the f16 scale is already per 128-weight group, which is
finer than per channel. So the per-channel idea from the paper adds nothing
to U-packs beyond what `search` and `lattice` already do per group.

## 6. Accumulator certificates (memo 2.5, 2.8, Q3, Q4)

`u_kmax` prints these. The integer lanes reset their accumulator every
128-weight group, so their budget is per group, whatever the inner
dimension K:

| Lane | Accumulator | Largest term | Terms | Peak | Exact | K_max | Note |
|---|---|---|---|---|---|---|---|
| AVX2 int8 stage 1 (`vpmaddubsw`), U8 sign trick | int16, saturating | 16,129 | 2 | 32,258 | yes | 2 | needs \|x\| <= 127 and no level -128 |
| AVX2 int8 stage 1, U6 offset codes 0..63 | int16, saturating | 8,001 | 2 | 16,002 | yes | 4 | x in [-127, 127] |
| AVX2 int8 stage 1, U4 offset codes 0..15 | int16, saturating | 1,905 | 2 | 3,810 | yes | 17 | x in [-127, 127] |
| AVX2 int8 stages 2-3 (`vpmaddwd` + `vpaddd`), U8 | int32, wrapping | 16,129 | 128 | 2,064,512 | yes | 133,144 | reset every group |
| AVX2 int8 stages 2-3, U6 offset codes | int32, wrapping | 8,001 | 128 | 1,024,128 | yes | 268,401 | offset term subtracted after |
| AVX2 int8, U8 with level -128 (`neg`) | int32, wrapping | 16,256 | 128 | 2,080,768 | yes | 132,104 | stage 1 refuses it |
| CUDA `dp4a` int8 x int8 | int32 | 16,384 | 128 | 2,097,152 | yes | 131,071 | the paper's prior INT8 budget |
| Sign-sum order, int8 activations | int32 | 16,256 | 128 | 2,080,768 | yes | 132,104 | an integer reorder |

So every integer lane uses about 1/1000 of its int32 budget per group,
and a group would have to be about 1,000 times longer before any of them
could overflow. Little Nemo's inner dimensions (4480 and 15680) never get
close, because the budget does not grow with K.

The fp32 lanes (`u_dtc_sgn` full and sign-sum, `pk_dtc`, the Little Nemo
CUDA U kernel) are not exact at any K, because activations are fp32. Their
certificate is the standard bound γ(n) = nu / (1 - nu), with u = 2^-24 and
n = 128 + 2 + groups for the full order or 128 + 34 + groups for the
sign-sum order. That is 9.8e-6 / 1.2e-5 of sum |scale q x| at K = 4480, and
1.5e-5 / 1.7e-5 at K = 15680.

**The sign-sum question (Q3).** With int8 activations, the sign-sum order is
an exact integer reorder, so it cannot move the hash. With fp32 activations
it changes rounding, so the hash differs. The difference stays inside the
bound above, and the audit shows that row by row (section 7). So the
sign-sum lane's hash difference is rounding, not an error in the lane.

## 7. The exact reference (memo 2.2, Q8)

`u_crt_audit` computes a packed dot product exactly. Each term is
`code * scale * x` with an f16 scale and an int8 or fp32 x, so all terms are
dyadic. It sums them modulo up to 16 primes just under 2^31, reconstructs
with Garner, and rounds once. The paper's window condition, P > 2 Σ|T|, is
checked before every result; a row that fails it is refused, not guessed.

On the real packs, 8 rows of every tensor with one activation vector
(real-world, Intel Core i5-12450H):

| Pack | Rows | fp32 full lane: bound use (max) | Sign-sum lane: bound use (max) | Over bound | fp64 not correctly rounded | int8 orders differ | int32 overflow |
|---|---|---|---|---|---|---|---|
| U4 | 960 | 0.0018 | 0.0017 | 0 | 275 rows (max 64 ulp) | 0 | 0 |
| U6 | 960 | 0.0019 | 0.0015 | 0 | 540 rows (max 1664 ulp) | 0 | 0 |
| U8 | 960 | 0.0021 | 0.0017 | 0 | 666 rows (max 276 ulp) | 0 | 0 |

Every row is inside its bound, using at most about 0.2% of it. The worst
fp32 ulp figures (up to 17,012 ulp at U4) come from rows that cancel to
near zero, where an ulp is tiny next to the terms; the bound is relative to
sum |T|, and those rows are inside it too.

One thing we did not expect: a plain fp64 sum is often not the correctly
rounded answer either. So fp64 is not a safe ground truth for hash or ulp
work, and the CRT reference is the one to use in audits.

## 8. Hardware assumptions: checked or taken on faith (Q7)

| # | Assumption | Status | Where |
|---|---|---|---|
| 1 | fp32 holds integers exactly up to 2^24 and not beyond | checked | a Xeon and an Intel Core i5-12450H (`u_kmax`) |
| 2 | `vpmaddubsw` adds pairs into a saturating int16 (32767) | checked | both |
| 3 | The U8 sign trick's worst pair, 32258, is exact (509 below the limit) | checked | both |
| 4 | The U6 offset-code worst pair, -16002, is exact | checked | both |
| 5 | `vpsignb(-128)` gives -128 (so U8 must never store -128) | checked, a hazard | both |
| 6 | `vpaddd` wraps silently, so int32 budgets must hold by proof | checked | both |
| 7 | The converter's output does not depend on compiler or libm | checked on the fixture | Linux gcc 14.2 and Windows gcc 16.2, same SHA-256 |
| 8 | CUDA `dp4a` sums into int32 exactly and wraps past it | on faith (PTX documentation) | to check on the RTX 3050 Ti |
| 9 | The GPU fp32 sums stay inside the γ bound (order and FMA contraction under NVRTC) | on faith | to check against `u_crt_audit` |
| 10 | The Little Nemo CUDA U kernel decodes code 0 (`neg`) correctly | not tested | must be checked before any `neg` pack runs on the GPU |
| 11 | Int8 activations never reach -128 in the int8 lanes | checked in the code: the quantizer clamps to [-127, 127] | `littlenemo/tests/retention/dtc_h2h.c` |

Rows 8 to 10 are the open part of the ledger.

## 9. What does not carry over (memo section 3)

1. The objective is different. The paper rebuilds an FP64 product exactly;
   we compress weights and lose accuracy on purpose. Their exactness becomes
   our audit and our bounds, not our product.
2. The cost runs the other way. They spend extra low-precision products to
   buy precision; we spend conversion time once to save bytes every time.
3. The loss is somewhere else. Their error is in the accumulation; ours is
   almost all in the weight rounding, which is why the pool works on scales.
4. No Blackwell speedups are claimed. Our machines are an i5-12450H and an
   RTX 3050 Ti laptop part.
5. FP4 (E2M1) is not U4. E2M1 is a floating-point format with a non-uniform
   grid; U4 is a uniform integer grid with an f16 scale. Their FP4 results
   say nothing about U4.
6. There is no per-call adaptivity. The scheme is chosen once, at
   conversion time, and the pack records it.

## 10. What happens next

The weight-error gains above are a proxy. JD's rule (1 Dec 2026): a recipe
that passes the battery becomes the default, with an off switch.
`--recipe absmax` is that switch, and it writes the pack on record byte for
byte. Passing means the 139-item retention set and the term set graded
against bf16 and the baseline, the same hashes at every thread count, U4
perplexity below 12.33, and GPU parity. Until then every new option stays
opt-in, and `absmax` stays the default.

The first overnight run tests two things against each other (JD, 12:27 PM ET):

1. **(a)** the new U4 recipe alone (`search+lattice+neg`, bounded);
2. **(b)** the mixed-width lane on the same conversion work:
   - U4M on out_proj, up_proj, down_proj and attention plus S5:1/4 on Mamba
     in_proj, both with the bounded search (`pk_mconv`);
   - and the same S5:1/4 in_proj on top of the (a) U4 pack.

The mixed-width lane itself is unchanged; only its packs get the new scale
choice. Whichever grades better on the same battery is kept.
