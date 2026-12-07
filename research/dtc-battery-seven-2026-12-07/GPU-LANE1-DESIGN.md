# GPU Lane 1 in glimmer_stream.c: design sketch (Seven, 2026-12-06 ET). DESIGN NOTE ONLY; no code in accel/src was changed.

## Target sequence (Cortana, u8_dtc.h header; DTC-LANE1-SEQUENCE.md, engine commit b7b3662, now repeats it exactly: checked 2026-12-06 ET)

8 lanes; per 128-group: part[j] = part[j] + (x_k * (float)(c_k - 128)) for k = j, j+8, ..., j+120 in order, with the product rounded once and the add in round-to-nearest;
then acc[j] = fma(sd, part[j], acc[j]); then y = ((acc0+acc4)+(acc2+acc6)) + ((acc1+acc5)+(acc3+acc7)).

## The kernel change is one line

k_u8dot_h and k_u8dot_hv already own element k+j per thread j and keep part and acc per thread. Lane 1 differs only in the inner step:

- now:     part = fma(level, x, part)
- Lane 1:  part = add_rn(part, mul_rn(x, level)), level = (float)((int)code - 128)

`mul_rn(x, level)` is bitwise the same number as the CPU table entry TF[k][c] = x_k * (c - 128): one IEEE multiply, round to nearest, commutative. So the GPU
needs **no table at all**. That avoids the 6.8 MB per vector of table memory (U8, 6656 columns), the table build, and the VRAM it would take on a 4 GB card.
Everything else stays: the per-group fma with the integer-exact h2f scale, the 8-thread shuffle tree (GS_TREE), --fmad=false --ftz=false, no atomics.
Use the explicit __fmul_rn and __fadd_rn so the compiler can never contract them into an fma, whatever the build options.

## Wiring

1. Add k_u8dot_t and k_u8dot_tv (the _hv multi-vector tile) by a macro on the one line, compiled in the same NVRTC module: no second module, no second launch path.
2. gs_setup gets a lane argument (0 = fma path as today, 1 = Lane 1). The engine hook in gs_engine_sweep passes g_dtc. Today's behaviour is unchanged when it is 0.
3. Cortana's hook refuses or warns on --gpu-stream --dtc until step 1 is in (see SUMMATION-ORDER.md, consequences).
4. The resident tail (glimmer_resident.c, her file) needs the same one-line variant, or the layers it owns keep fma bits under --dtc.
5. Self-test (test_glimmer_stream.c, mine): reference becomes u8t_row_c from u8_dtc.h for lane 1; same edge cases (denormals, +-0, inf, NaN, the
   code 128 row where TF = x*0 = +-0), same 1,000-case fuzz, same real-layer sweep; add a second canary that turns mul+add into an fma (it must DIFFER) next to the swapped-tree canary.
6. Battery 6b then compares `--gpu-stream --dtc` with `--no-gpu --dtc` through compare-dumps.ps1 (needs a flag to select lane 1, or --dtc itself once step 2 is in).

## Cost

Two ALU ops instead of one fma per weight. The streaming path is bound by the disk and PCIe, not the ALUs (the matvec is ~1.5 GFLOP per token against a 28 GB read), so the throughput change should be nil; measure it in item 5 with --gpu-stream before claiming it.

## If the pinned order changes

- If Lane 1 moves to u_dtc_sgn's single chain per group (k = 0..127 ascending, then sd * s), one thread must own a whole 128 chain: thread-per-row, 52 serial groups of 128 dependent adds, with the codes tiled through shared memory to keep reads coalesced. Slower on the ALUs, still probably disk-bound; it needs a fresh self-test.
- If the group sum stays 8-lane but the scale moves from fma to mul+add, change that one line in the same way (mul_rn, then add_rn).
- If the lane split changes (not 8), the shuffle width and the tree in GS_TREE change with it; the test's reference is always the published CPU function.

