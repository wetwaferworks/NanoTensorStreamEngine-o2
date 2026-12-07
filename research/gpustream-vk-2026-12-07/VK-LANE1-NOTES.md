# Vulkan DTC Lane 1 (glimmer_stream_vk): what is in, results, hook notes (Seven, 2026-12-07 ET)

Direction: JD's rulings 2026-12-07 1:30-1:32 AM ET (relayed by Cortana): Vulkan streaming is an engine option (auto: CUDA, then Vulkan, then CPU),
and DTC Lane 1 is the default on CPU, CUDA and Vulkan. Lane 1 sequence: Cortana (DTC-LANE1-SEQUENCE.md). Implementation: Seven. Local commits only.

## What changed
- shaders/glimmer_stream_vk.comp: specialization constant DTC (constant_id 2). DTC 1 inner step: part = faddb(part, fmulb(x, level)), where fmulb is a
  new integer RNE multiply (signs of zero, inf and NaN as the CPU's float multiply; denormals kept; not fma(x, level, 0), whose zero signs differ).
  Per group acc = fmab(scale, part, acc) and the tree ((a0+a4)+(a2+a6))+((a1+a5)+(a3+a7)) are shared. SPIR-V still has no float type (build check).
- glimmer_stream_vk.c/.h: two more pipelines (dot and canary dot with DTC 1); int gsv_set_dtc(gsv_ctx *, int on) and int gsv_get_dtc(const gsv_ctx *),
  as gs_set_dtc. The old mode is the same pipeline as before (DTC 0), so its bits cannot move. gsv_selftest checks against the engine's u8t_row_c / u8t_row
  (tools/u8_dtc.h) when the flag is 1 and says "[DTC Lane 1]". glimmer_stream_vk.c now includes "u8_dtc.h" (same -I main/tools as glimmer_stream.c).
- test_glimmer_stream_vk.c section 7 (runs last; sections 1-6 and their hashes stay old-mode): API, Lane 1 self-test, swapped-tree canary, every matrix of
  layer 0 and the last layer at nv 1 and 3, lm_head, fuzz (fuzz_cases/4, at least 50), canary "Lane 1 vs old kernels differ", and canary "the Lane 1
  checker rejects the old kernels' outputs" (proves the check sees a wrong summation order).
- test_gs_cross_vk.c (new): CUDA and Vulkan in one process on the same inputs, lanes 0 and 1: engine-group sweeps of layer 0 and the last layer, nv 1
  and 3, and fuzz; counts differing values, prints a hash per backend. This is how "Vulkan Lane 1 = CUDA Lane 1 bit for bit" is checked: the CUDA
  test's 37767b00f2f329f2 comes from its own input stream (its rng state after its sections 1-5), so the Vulkan test cannot reproduce it alone.
- softfloat_check.c: fmulb against the CPU multiply (fuzz, all-pairs edge table, every x for two levels, every denormal x for six levels, strided all levels)
  and the Lane 1 step against CPU mul then add. build-gs-vk.ps1 also builds the cross test. run-lane1-gpu.ps1 runs the GPU checks (GPU-BUSY protocol).

## Results
- softfloat_check (CPU, BelowNormal): see softfloat-check-run-lane1.txt. PASS.
- softfloat_check: 30M fuzz (mul 0 differ, Lane 1 step 0 differ, hash 53f7c43d124a451c); edge table 572 values, 327,184 pairs, 0 differ (hash
  1d834ecde68a8d94); every denormal x for 6 levels, 100,663,296 products, 0 differ; all 256 levels strided, 268,632,320, 0 differ; every x bit pattern
  for levels -127 and 3, 8,589,934,592 products, 0 differ.
- test_glimmer_stream_vk (3c458eb build, 2026-12-07 1:51 AM ET, BelowNormal, 145 s; test-run-lane1.txt): PASS, 0 failing checks. Old mode unchanged:
  sweeps 88e8615c4392bd45, fuzz 51f7209e77b6a70a, denormal 1a8c1faebb431808, lm_head 0 differ. Lane 1: self-test PASS, swapped-tree canary FIRES
  (21,652), sweeps 495,616 outputs 0 differ (hash 6aa761e599fd01af), lm_head 0 of 404,096 (hash 0df4a0379b3e9060), fuzz 250 cases 359,684 outputs
  0 differ (hash 32555289a86b7885), Lane 1 vs old DIFFER (813,309 of 1,259,396), checker rejects old outputs (29,533).
- test_gs_cross_vk (c8964fe code, 1:54 AM ET, 32 s; test-run-cross.txt): CUDA vs Vulkan on the same inputs, 0 values differ in either lane.
  Lane 0 sweeps cuda e46897327985ce27 = vk e46897327985ce27; Lane 1 sweeps cuda f8da35bc6d9397a2 = vk f8da35bc6d9397a2; fuzz 202,105 outputs
  per lane 0 differ (fuzz hashes differ only by NaN payload: CUDA 0x7FFFFFFF, Vulkan 0x7FC00000).
  The CUDA test's own 37767b00f2f329f2 cannot be compared with the Vulkan test's 6aa761e599fd01af: different input streams and groupings.
- After the review fixes (c8964fe), 2:00-2:02 AM ET: test-run-lane1-after-review.txt and test-run-cuda-after-review.txt, both PASS with every hash
  unchanged (Vulkan as above; CUDA 88e8615c4392bd45, 83a75198768573fe, 37767b00f2f329f2, a872ca5454d25461, dd27bd4d0b366a1f). CUDA reader
  re-syncs over the whole test: 10 before, 5 after (L2).

## Hook notes for Cortana (your files; I did not edit them)
1. Where the gsv_ctx is created and gsv_setup has passed (its start-up self-test runs the old mode): if DTC is on for the run, call gsv_set_dtc(g_gsv, 1)
   once, before the first gsv_sweep, then gsv_selftest(g_gsv, 0, why, sizeof why) again (it now checks Lane 1).
2. On a nonzero or -1 result: print why, then either gsv_close and fall to the next backend in the auto chain (CPU with DTC on), or keep Vulkan with
   gsv_set_dtc(g_gsv, 0) and force --no-dtc for the whole run. Never run Vulkan old-order while the CPU or a CUDA resident tail runs Lane 1.
3. Same rule as CUDA: set the lane once per run, never per sweep; anything else doing U8 dots on a GPU in that run (glimmer_resident.c) must be on the same lane.
4. The forced --no-dtc on the Vulkan path can go once 1-2 are in.
5. Bits: Vulkan Lane 1 should equal CUDA Lane 1 and the CPU table-free form bit for bit: all three do an RNE multiply x * level (exact level, one rounding),
   an RNE add into part (part starts at +0), fma(scale, part, acc) once per group and the same 8-way tree. NaN results agree by class, not payload.
   test_gs_cross_vk checks this directly.

## Tiled table vs table-free on Vulkan (Elfie's brief): opinion, no benchmark
Table-free should win here. (a) Bits: a table entry is exactly mul_rn(x, level), so both forms give the same bits; the choice is speed only.
(b) Cost of a table: per x element the table needs 256 products; a 256-thread workgroup covers 32 rows, so it uses each x 32 times. Building the
table spends 256 emulated multiplies to save 32. A table shared across workgroups (a separate kernel into global memory) is cols x 256 x 4 bytes per
vector (5 to 20 MB), read 4 bytes at a random code-indexed address per 1-byte weight: more memory traffic than the weights themselves.
(c) Shared memory: a 128-wide group is 128 KB per vector; tiling k by 32 is 32 KB per vector, so tiles would have to be rebuilt per vector and per tile
for up to 64 tile vectors. (d) The stream path is disk and PCIe bound (26.9 GB per token through about 3.5 GB of VRAM), so shader ALU matters only for
resident layers. Better uses of effort, if the shader ever shows up in a profile: a multiply that knows level has 8 significant bits and is never inf
or NaN, and decoding x once per workgroup into shared memory (all 32 rows use the same x) instead of once per weight per thread.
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
