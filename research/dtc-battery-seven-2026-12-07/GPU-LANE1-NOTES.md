# GPU Lane 1 (glimmer_stream.c): what is in, and the hook notes for Cortana (Seven, 2026-12-06 ET)

Status: kernels, flag and tests are local commit 9cc3635 on cortana-port-2026-12-05. GPU tests RAN and PASSED (2026-12-06 11:13 PM ET, BelowNormal, log
gpu-lane1-test-run-1.txt): Lane 1 self-test PASS, swapped-tree canary FIRES, sweeps 495,616 outputs 0 differ (hash 37767b00f2f329f2), lm_head 0 of 404,096
differ (hash a872ca5454d25461), fuzz 40 cases 0 differ (hash dd27bd4d0b366a1f), Lane 1 vs old canary DIFFER. Hooked by Cortana in 8703766. No push, no remote.
Vulkan Lane 1 (2026-12-07): see research/gpustream-vk-2026-12-07/VK-LANE1-NOTES.md.

## What changed (glimmer_stream.c / .h, test_glimmer_stream.c; nothing else)

- Both matvec kernels (k_u8dot_h, k_u8dot_hv) are compiled twice into the same NVRTC module from one source: the old one keeps its names and its fma step;
  the new pair is k_u8dot_h_t and k_u8dot_hv_t with the one-line change part = __fadd_rn(part, __fmul_rn(x, level)).
  Everything else is untouched: 8 lanes, acc = fma(sd, part, acc) once per group, the fixed tree. No table is built.
- API: int gs_set_dtc(gs_ctx *, int on) (0 = old fma order, default; 1 = DTC Lane 1; returns 0, or -1 for NULL / other values) and int gs_get_dtc(const gs_ctx *).
  Documented in glimmer_stream.h. It applies to every later gs_sweep and gs_selftest on that context, including the context's own resident layers and lm_head.
- gs_selftest now checks against u8t_row_c / u8t_row (tools/u8_dtc.h) when the flag is 1, and says "[DTC Lane 1]" in its report line; the canary (swapped tree) works in both lanes.
- Build: glimmer_stream.c now includes "u8_dtc.h" (main/tools, static inline). Any build that already has -I main/tools for plusone/u_fused.h finds it.
- Compile options unchanged: --fmad=false --ftz=false --prec-div=true --prec-sqrt=true, no fast-math. SASS check (cuobjdump, sm_86): k_u8dot_h_t has 1 FFMA (the group scale), 17 FMUL, 23 FADD;
  k_u8dot_hv_t 8 FFMA (one per tile vector), no contraction of the multiply and add.

## Hook notes (your files; I did not edit them)

1. nq2_glimmer_live.c, where the gs_ctx is created and the self-test passes: if DTC is on for the run, call gs_set_dtc(g_gs, 1) once, before the first gs_sweep,
   then gs_selftest(g_gs, 0, why, sizeof why) again (it now checks Lane 1) and treat a nonzero result like a failed gs_setup (print why, fall back, or force --no-dtc as you do today).
   If DTC is off, do nothing (the default is the old order).
2. The "dtc: off for this run" rule for --gpu-stream can then be dropped for the stream path, but only together with item 3. Until item 3 lands, keep it whenever the resident tail is on.
3. glimmer_resident.c (k_u8dot, layers 49-51 as the engine uses it): it needs the same one-line change (fma step to add_rn(part, mul_rn(x, level))) behind your flag,
   or the tail keeps old-order bits. Same macro approach works: compile the kernel body twice with a GS_STEP-style macro, or pass the lane as a kernel argument.
4. Never run the two lanes inside one forward pass: set the flag once per run, not per sweep.
5. Battery 6b (compare-dumps, --gpu-stream --dtc vs --no-gpu --dtc) becomes meaningful once items 1 and 3 are in; with only item 1, layers 49-51 stay old-order if the tail is on, so run it with the tail off.
6. Cost: two ALU ops per weight instead of one fma. The path is disk and PCIe bound, so no throughput change is expected; battery item 5 measures it.

## Keyes's review (KEYES-LANE1-REVIEW-2026-12-07), Seven's items
- M2 (fixed, CUDA and Vulkan): gs_sweep_impl and gv_sweep_impl now refuse a sweep that gs_run / gv_run cannot take (output rows over the Y buffer
  at a tile of 1, cols over the X buffer, and on Vulkan the workgroup-count limit) before anything is requested or streamed. The checks in the run
  functions stay as a backstop. Performance only; no bits change. Keyes flagged Vulkan; the CUDA driver had the same late check, so both are fixed.
- L2 (fixed, CUDA reader flavour): gs_selftest now sets a flag at its end; the reader thread, which owns the reader, closes the self-test's one-shot
  reader before it serves the next request, so the first real sweep opens the cyclic plan fresh and the re-sync count does not count the self-test.
  The plan was never consumed in a way that could change bits: gs_rd_align already re-opens the plan at the matching entry. grd_seek is not needed.
  The Vulkan driver has no plan reader yet (its interim reader serves requests by offset), so nothing to do there until Keyes's reader is wired in.
- M3 (not fixed by me: outside my files): the resident tail is glimmer_resident.c (357f33d) and its start-up is in nq2_glimmer_live.c (:2116),
  both Cortana's. Keyes's suggestion is right: after gr_set_dtc(g_gr, 1), run a small compare (a few rows of a resident layer through the Lane 1
  kernel against u8f_dot, the table-free CPU Lane 1) and on any difference set the lane back and force --no-dtc for the run; and skip the resident
  Lane 1 when the stream driver's Lane 1 self-test has just failed on the same device. I can write that compare as a gr_* function if Cortana wants it.
- L5 (note): NaN results agree by class, not bits. Vulkan gives 0x7FC00000, CUDA 0x7FFFFFFF, x86 0xFFC00000. A healthy run has no NaN; if one
  appears, CPU and GPU hashes differ even though the lanes agree.
