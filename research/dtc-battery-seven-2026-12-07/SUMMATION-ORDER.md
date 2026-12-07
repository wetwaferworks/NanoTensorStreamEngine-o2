# Summation order of every U8 path, as read from the code (Seven, 2026-12-06 ET)

Read, not run. Confirmed against Cortana's published sequence (research/speedup-2026-12-06/DTC-LANE1-SEQUENCE.md, engine commit b7b3662): same 8 lanes, same per-group fma with the scale, same end tree; her table form and my table-free mul+add are bit-equal by construction. Sources: main/tools/plusone/u_fused.h (uf_dot_c, uf_dot_avx2, uf_hsum8), main/tools/u8_direct.h,
main/tools/u8_dtc.h (Cortana, Lane 1), main/tools/plusone/u_dtc_sgn.c (Elfie), main/accel/src/glimmer_stream.c (k_u8dot_h, k_u8dot_hv,
GS_TREE), main/tools/nq2_glimmer_live.c (dispatch). Line numbers move while Cortana edits live, so none are quoted.

## Verdict

**k_u8dot_h / k_u8dot_hv (b50649d) compute per-group-then-scale, not per-weight-scaled, and they match the CPU's --no-dtc path
exactly (uf_dot, also u8d_dot under --codes-in-place). They do not match Lane 1, and they never matched --no-fused.**

## The orders, side by side (j = lane 0..7, owns elements k+j of every 8-wide step; level = code - 128, exact in fp32)

| Path | Within a 128-group | Scale | Across groups | Final |
|---|---|---|---|---|
| CPU --no-dtc (uf_unpack_row + uf_dot), --codes-in-place (u8d_dot) | part[j] = fma(level, x, part[j]), k ascending, 16 steps | acc[j] = fma(sd, part[j], acc[j]), once per group | per-lane acc, groups ascending | ((a0+a4)+(a2+a6)) + ((a1+a5)+(a3+a7)) |
| GPU k_u8dot_h / _hv (b50649d) | part = fma(level, x, part) per thread j, same k order | acc = fma(sd, part, acc), sd via an exact integer copy of up_h2f | per-thread acc, groups ascending | 8 shuffles, GS_TREE = the same tree as uf_hsum8 |
| CPU Lane 1 (u8_dtc.h, Cortana) | part[j] = part[j] + TF[k+j][c], TF = x * (float)(c-128), one rounding, plain add | acc[j] = fma(sd, part[j], acc[j]) | same | same tree |
| u_dtc_sgn "full" lane (Elfie) | one chain: sb += TF[k][c], k = 0..127 ascending | acc += sd * (sb + 0), unfused (plusone Makefile builds with -ffp-contract=off) | one acc, groups ascending | none (single chain) |
| u_dtc_sgn dense control | w = (c-off)*sd rounded per weight, then s += w*x per group, unfused | already in w | d += s | none |
| CPU --no-fused (wmat_row + dot4) | per weight: w = decoded fp32 (c-off)*sd, then 4 partial sums over stride 4, (s0+s1)+(s2+s3), tail sequential | per weight | n/a | n/a; whether gcc contracts a*b+s into fma at -O3 -march=native is UNVERIFIED |

So the only genuinely per-weight-scaled paths are --no-fused and u_dtc_sgn's dense control. Cortana's line "the old per-weight-scaled path stays
behind --no-dtc" is imprecise: --no-dtc is the fused per-group path (per-weight multiply-ADD with unscaled levels; the scale is applied once per group).
The hash that --no-dtc must keep is the fused-path hash; the anchors (runs-2026-12-06/bitid, fused AVX2, G01, U8, 8 threads) are in common.ps1.

## What the code check found about the GPU kernel

1. Per-lane order, group order, the per-group fma with sd, and the final tree are line-for-line the same as uf_dot / uf_hsum8 (tree pairs 0+4, 2+6, 1+5, 3+7).
2. Intrinsics are explicit (__fmaf_rn, __fadd_rn); NVRTC runs with --fmad=false --ftz=false --prec-div=true --prec-sqrt=true. Explicit fma intrinsics are
   unaffected by --fmad=false, which is why the GPU can reproduce the CPU's fmaf.
3. The scale conversion is an integer copy of up_h2f (no hardware half conversion): same bits for normals, subnormals, inf and NaN.
4. The self-test result recorded at commit time (2.4 M real-layer outputs, 1,000-case fuzz, lm_head, canary fires) is the empirical side of this; the battery item 6a repeats it end to end.

## Two consequences for Lane 1 landing

- **--gpu-stream currently wins over the DTC table path.** In gemm_multi_next the NQ2_GSTREAM branch runs first, so under --dtc --gpu-stream the GPU's
  U8 matvecs use the fma path (--no-dtc bits) while anything the GPU does not take uses CPU Lane 1. That mix matches neither pure CPU run. Until a GPU
  Lane 1 kernel exists, --gpu-stream should refuse or print a warning when --dtc is on (a hook for Cortana, in her file).
- **The GPU-resident lane (glimmer_resident.c, k_u8dot, layers 49-51 and lm_head, 3718e9a) is the same fma path.** A pure-GPU Lane 1 needs it too, or those
  layers keep old-path bits under --dtc.

