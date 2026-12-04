# GPU quantizer: `nq2-quantize --gpu`

`nq2-quantize` can run its nearest-code search on an NVIDIA GPU. The output is byte-identical to the CPU path: the same `.nq2`, `.nq2book`, `.nq2manifest` and report, for any thread count. The host side is pure C, and the CUDA kernels are compiled at run time by NVRTC, the same pattern the engine's CUDA lane uses ([ACCEL-CUDA.md](ACCEL-CUDA.md)). Implementation: Cortana, on Elfie's quantizer, at JD's direction.

**Status:** landed on 2026-11-27 and is in this tree (`tools/nq2-quantize.c`). The GPU lane is off by default and only exists in the GPU build.

## Why the GPU

A read-only measurement of the 2026-11-27 SuperVL quantize run (124.45 B weights, 12 threads, per-tensor books, RMS frame, PQ d4) showed that the run is limited by computation, not by reading from disk:

| | Measured |
|---|---|
| CPU | about 10.4 of 12 logical cores busy on average (user time 174,000 s over 16,700 s of wall time); kernel time about 1 % |
| Disk reads | about 20 MB/s over a 60 s sample, about 28 MB/s averaged over the run; drive D: about 35 % busy |
| Bytes read | about 416 GB by 92 % of the run. Each tensor is read twice (once to sample, once to pack), so a full run reads about twice the 232 GiB of shards |

Nearly all of that compute is the nearest-code search: k-means over each tensor's sample (64 sub-books x 8 iterations x up to 8,192 blocks x 256 codes) and then packing every block against its sub-books. That search is what moved to the GPU. Once it is fast, the floor becomes the two passes over the shards on disk.

## Build and run

```
accel\build-gpuquant.bat
build\gpuquant\nq2-quantize.exe --gpu  [the usual options]
```

The build needs only MinGW gcc. It writes into `build\gpuquant` and never touches the plain build (`build.bat`). The binaries load `nvcuda.dll` and NVRTC (`nvrtc64_*.dll`, found through `CUDA_PATH` or `NTSE_NVRTC_DLL`) at run time.

| Flag | Meaning |
|---|---|
| `--gpu` | nearest-code search on CUDA; everything else stays on the CPU |
| `--gpu-verify` | the same, and every GPU result is checked again on the CPU; the run stops with exit code 3 at the first difference (for testing; slow) |
| `--gpu-device N` | CUDA device index (default 0) |

Without a usable GPU, `--gpu` prints why and exits with code 1. The plain build refuses `--gpu` and names the GPU build. At exit, the GPU build prints how many searches it ran, how many were rescored in double because of near ties, how many took the full double search, and how many fell back to the CPU.

## What runs where

| Step | Where | Order |
|---|---|---|
| Reading shards, sampling (reservoir RNG), normalizing blocks | CPU | unchanged |
| Initial codes for k-means (RNG draws) | CPU | book 0 first, as before |
| Nearest code for each sample row, each k-means iteration | **GPU** | exact (below) |
| Centroid sums and the centroid update | CPU | serial in sample order, as before |
| Nearest code for each block when packing | **GPU** | exact (below) |
| Frames, first-bad-frame check, fidelity sums, writing | CPU | block order, as before |

The PQ path sends all 64 sub-books of a tensor to the GPU in one call for each k-means iteration. Packing goes in chunks of 8,192 blocks. In the per-tensor parallel path, each worker thread has its own CUDA stream and its own device buffers, and nothing is shared or locked.

## Why the bytes match

The CPU picks, for each subvector, the first code k (ascending, strict `<`, starting from best 0 and error 1e30) with the smallest double sum of `((double)x[i] - (double)c[i])^2`, added in the order i = 0..d-1. The GPU returns that same index in two passes per row:

1. **An fp32 screen.** It computes each distance in fp32 and turns it into an interval `[lo, hi]` that is proven to contain the CPU's double value. The margin is `eps = (d + 8) * 2^-22` relative, plus `A = (d + 8) * 2^-140` absolute for underflow. That is about four times the worst-case rounding of a d-term sum of squares in fp32 and in double, and the bounds themselves are computed with round-up and round-down operations. `U` is the smallest `hi`.
2. **An exact rescore.** Any code with `lo <= U` could be the winner. Every other code has a double distance greater than `U`, which is at least the smallest one, so it can never win. Each candidate is rescored in double with the CPU's exact operations and order (`__dsub_rn`, `__dmul_rn`, `__dadd_rn`; no FMA), in ascending k with a strict `<`. So ties are broken the CPU's way.

If any fp32 distance is NaN or overflows, that row skips the screen and runs the full double search. NVRTC compiles with `--fmad=false --ftz=false`. Each thread writes only its own output byte, and there are no atomics.

## Tests

| Test | What it checks |
|---|---|
| `build\gpuquant\test_gq_assign.exe` (`accel\tests\test_gq_assign.c`) | Compiles the quantizer source in unchanged and compares its own `nearest_centroid()` and `learn_book()` with the GPU lane: 975 assignment cases (widths 1 to 4096, 1 to 256 codes, 1 to 3,000 rows, plus the SuperVL shape at full chunk size) over 13 value patterns: Gaussian, duplicate codes, rows equal to codes, one-ulp near ties, grid values, subnormals, underflowing squares, fp32 overflow, NaN and infinity, all zero, mixed magnitude, RMS-normalized, all codes equal. Also 100 k-means cases, flat and 64-book PQ, where the books and the RNG state afterwards must match. `--heavy` makes the cases larger |
| `accel\tests\gpuquant-e2e.ps1` | Synthetic safetensors from `gq_mkfixture` (BF16, F16 and F32; ties, zeros, constants, subnormals, a partial-block tail, and a pack the quantizer must refuse), 11 recipes (global, per-tensor flat v2 and v3, the SuperVL recipe, PQ 8, a small PQ, budgets, residual, block 64, global block 1024), at 1, 4 and 12 threads. Pack files must match the 1-thread CPU reference, and every GPU run must match the CPU run at the same thread count, report included. With `-Shards` it runs on real checkpoints, and `-Prune` deletes the packs after hashing |

The unit test was itself checked against three broken kernels: a flipped tie-break, a screen with no error margin, and an fp32-only winner. It failed all three.

### Results (2026-11-27, RTX 3050 Ti Laptop 4 GB)

- `test_gq_assign`: **1,075 of 1,075 cases byte-identical**, 27.8 M row comparisons. 11.4 M rows had near ties and went to the double rescore, and 2.2 M took the full double search (the NaN, infinity and overflow patterns).
- Fixture e2e, first pass on one seed (run while the SuperVL quantize held the CPU, so the times can't be compared): the plain build of this source matched the shipped `nq2-quantize.exe` on all 9 recipes it reached, report included. On the 8 recipes the GPU path reached, its pack files matched the 1-thread CPU reference. A later quick pass of the small PQ recipe at 1 and 4 threads, including the pack the quantizer must refuse, also matched.
- The full fixture pass (4 seeds, 1, 4 and 12 threads, `--gpu-verify` too), the Sigma-3B pack comparison with wall times, and a re-check of the pinned anchors run after the SuperVL post-pack measurements, so the two don't compete for the GPU and CPU. Their numbers get added here.

## Open issues

- The global-book packing pass (`pack_worker`) and the residual second stage still search on the CPU. Their k-means already uses the GPU.
- On the CPU side, a known difference unrelated to the GPU: the parallel per-tensor writer (`--threads` above 1) leaves the line `product quantization: subvector dim 4, 64 sub-books per tensor` out of the report, while the serial path writes it. The pack files themselves are identical.

---

# The Ozaki II converters on the GPU: `nq2_uconv` and `pk_mconv`

Written for review (Nikki Neon): the design choices, the exactness argument, every measured number with its source, and what is still open. Timings are real-world on an Intel Core i5-12450H (12 threads; NVIDIA RTX 3050 Ti Laptop, 4 GB; Windows, MinGW gcc), unless a line says otherwise.

**Status:** in this tree as of 2026-12-01. The CUDA lane is on by default in the GPU converter build. Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX.

## What it does

`nq2_uconv` (the U4/U6/U8 packs) and `pk_mconv` (the U4M / U6M midpoint packs and the S5 / S7 / S9c plus-one packs) choose, for each 128-weight group, the f16 scale that gives the smallest squared error. The CPU does that by walking a window of candidate scales for every group (about 190 per group for U4 search+lattice). The CUDA lane does the walk on the GPU and hands back two scales per group: the best scale that clips nothing, and the best scale that clips within the bound. The host then finishes every group with the same code the CPU path uses (encode, error, clip log, statistics, revert rule). So the output is not "close to" the CPU's: it is the CPU's bytes, `.nq2` packs, `.nq2manifest`, `.recipe.tsv` / `.clips.tsv` logs and `--tsv` reports.

Recipes covered (the consortium's Ozaki II set): `search`, `lattice`, `neg` (code 0 at U4/U6), `noclip`, and their combinations; the clip bound `--clip-bound N:STEPS:GAIN` (default `1:0.25:0.10`); `--window LO:HI`; `--pool`; for `pk_mconv`, the U4M and S5:1/4 scale search with `--only-class`. Anything the kernel cannot settle is flagged and the CPU does that one group (see "What stays on the CPU").

## Build and flags

```
accel\build-gpuconv.bat            (needs only MinGW gcc; writes build\gpuconv; the CUDA driver and NVRTC load at run time)
build\gpuconv\nq2_uconv.exe  ...   the usual options
build\gpuconv\pk_mconv.exe   ...
```

| Flag | Meaning |
|---|---|
| (none) | CUDA lane on, verified; without a usable GPU it says why and runs on the CPU |
| `--no-gpu` | CPU path only (the exact old code) |
| `--gpu` | refuse to run without the GPU (exit 1) |
| `--gpu-verify` | run the CPU search too and compare every tensor member byte for byte; exit 4 on any difference |
| `--gpu-device N` | CUDA device index |
| `--no-prefetch` | turn off the read-ahead thread (below) |

`nq2_uconv-cpu.exe` / `pk_mconv-cpu.exe` are the same sources built without the lane; the plain `build.bat` builds are untouched and refuse the `--gpu*` flags with a message.

## Why the bytes match

For one group the CPU keeps the **unclipped winner** (start from the baseline scale `h0` with its error `e0`; replace on a strictly smaller error) and the **clipped winner** (among candidates that pass the step bound and the clip count; replace on a strictly smaller error). Each error is a double sum in a fixed order, and the early stop inside `uc_sse` / `score` never changes a decision (a candidate that stops early is already at least the best, and is rejected either way). So each winner is exactly the **lexicographic minimum of (exact double error, position in the candidate list)** over its class, the baseline taking position -1. The kernel finds that minimum without the order:

1. Every candidate is screened in fp32 (the CPU's own fp32 differences, then a fp32 sum of squares) and turned into an interval `[lo, hi]` that is guaranteed to contain the CPU's double value: relative bound `136 * 2^-22`, absolute `136 * 2^-140`, applied with directed-rounding double operations.
2. `U` = the smallest `hi` so far in a class. Any candidate with `lo > U` cannot win, and is dropped (also part-way, on a partial sum, which only grows).
3. Candidates still standing (at most 32 per class) are recomputed exactly the CPU's way (fp32 `d`, double sum per 16-weight block, round to nearest, explicit `_rn` intrinsics, NVRTC flags `--fmad=false --ftz=false --prec-div=true`), and the lexicographic minimum is taken. If only one stands, it is the winner and nothing is recomputed.
4. A list over 32 or a non-finite fp32 sum sets `GC_CPU` and the host runs the CPU search for that group.

On the host, `uc_from_pick` / `quant_row` rebuild the winner's exact double error with the CPU's own `uc_sse(..., INFINITY)` (an accepted winner was summed to the end, so the stop never applied) and the clip count with `uc_clip_count`, then the CPU's encoder runs. Weights reach the GPU as bf16 when every value is exactly a bf16 (it halves the bytes over PCIe), otherwise as fp32. No mutexes anywhere; one warp per group, candidates spread across lanes, weights in shared memory.

No CPU reference uses `fmaf`, and the CPU builds carry no `-mfma` / `-march` flag, so the compiler emits no fused multiply-add. The kernels carry the matching `--fmad=false`.

## What stays on the CPU

- Groups the kernel flags `GC_CPU` (a contender list over 32 or a non-finite fp32 sum). Rare: 2 of 22.9 M groups in the heavy test, 0 of 120.6 M on Little Nemo's U4+U6 sln run.
- Rows with a NaN or Inf weight (the converters refuse them, as before).
- The `lattice` and `neg` members do not carry over to the U4M / S5 grids (no zero level, not a uniform lattice); `pk_mconv` runs the bounded scale search only, as the plan says.
- Reading the checkpoint, the absmax rule, encoding, statistics and writing stay on the CPU by design: they are cheap next to the search and keep the output code identical.

## Speedups, all exact, on by default

| Speedup | Off flag | What it changes | Measured |
|---|---|---|---|
| fp32 screen plus exact recompute of the few contenders | `--no-gpu` | the search itself | Little Nemo U4+U6 sln, 4 threads: 1,104.6 s CPU -> 118.8 s GPU (9.3x) |
| read-ahead thread: the next tensor is read and its norm summed while the current one converts | `--no-prefetch` | moves the read earlier; the same load function, so the same floats | full-model U4 search+lattice, stats only, 6 threads: 97.7 s -> 59.2 s |
| threaded, chunked bf16 pack and upload (`--threads` workers over disjoint slices, each chunk's copy queued while the next packs) | follows `--threads` | host time of the upload | upload 6.7-7.8 s -> 2.6 s; the run 59.2 s -> 55.6 s |
| pinned staging buffer, bf16 detection fused into the pack | none | PCIe copy | included above |

Both host-side speedups use fork/join over disjoint slices and no locks. The parity runs below include `--no-prefetch` variants.

Where the time goes now (Little Nemo, 120 tensors, U4+U6 sln, GPU lane, 4 threads, 118.2 s tensor loop): kernels 38.1 s, upload 2.6 s, host finishing of the groups 44.6 s, statistics / hashes / writes / frees 30.2 s, read-ahead wait 0.4 s, device init 0.3 s. U4M (`pk_mconv`, 6 threads, stats only): the CPU's absmax pass before the lane (60.8 s) and the CPU finish (125.3 s) dominate over 53.2 s of kernels. Ideas not done, in order of expected gain: (1) have the kernel return the winners' exact double errors so the host skips its three `uc_sse` passes; (2) overlap the host finishing of tensor *i* with the GPU run of tensor *i+1* (needs a second set of buffers); (3) compute the clip count only for groups where the clipped winner is used; (4) encode on the GPU; (5) cache the NVRTC cubin (device init is 0.15-0.3 s, so this is small). Each must keep the byte-identical rule, and (1) and (4) need a fresh exactness argument.

## How it was verified

| Check | Result |
|---|---|
| `test_gc_pick` (GPU), light: 12 data kinds x 5 shapes x (11 recipes x 3 widths x clip variants for U, 7 formats for P); picks against `uc_search` / `scan`, and pack bytes and stats with GPU picks and CPU picks | 24,480 checks, 0 failed (also with a 3-thread, 70,001-weight chunked upload, and with `--upload-default --seed 7`) |
| `test_gc_pick --heavy` (4x rows, 5 clip variants, 3 windows) | 114,000 checks, 0 failed; 22,891,200 groups, 188.7 candidates and 1,007.8 blocks screened per group, 2 left to the CPU |
| Mutation test (the test must fail on a broken kernel) | tie-later-wins: 5,640 failures; screen bound 2^-40: 2,601; skip the exactness check: 78; no clip count: 1,231. A fused multiply-add variant passed, correctly: `v*sd` is exact in fp32, so it is an equivalent change |
| Fixture parity: 19 recipe sets x 8 variants (shipped CPU, this build's CPU, GPU, GPU `--no-prefetch`; each at 4 and 1 threads), every output file hashed | 1,240 file rows, 0 mismatches |
| `u_conv_test` (the converter's own unit test, old and new header) | 72,108 checks, 0 failed |
| Phase 1 (`nq2-quantize --gpu`): `test_gq_assign --heavy` | 1,075 cases byte-identical, 132 s |
| Phase 1: fixture e2e, 4 seeds, 1/4/12 threads, verify mode | 550 runs byte-identical to the 1-thread CPU reference |
| Little Nemo, all 120 tensors | see the table below |

Little Nemo (Nemotron Nano 9B v2, all 120 tensors), GPU lane against the shipped CPU converter at 4 threads. Every output file (pack, manifest, recipe or clips log, report) was hashed. A second GPU run at 1 thread is the thread-count check. The packs are not in this repository; the hashes are the record.

| Set | Pack | Bytes | SHA-256 | CPU t4 (s) | GPU t4 (s) | GPU t1 (s) | Match |
|---|---|---|---|---:|---:|---:|---|
| sln (search+lattice+neg) | nemo9b-u4-search-lattice-neg.nq2 | 3,980,015,360 | 10b693f6b63cc91849b9759a851bdd1e780cdf441923d6cd4fe8168e4a01b23b | 1,104.6 | 118.8 | 201.8 | yes, all 7 files |
| sln | nemo9b-u6-search-lattice-neg.nq2 | 5,909,712,640 | ab34f660f5a74ece7190167e7d10306208b12e4725a42086c009eacd2acb9f26 | (same run) | (same run) | (same run) | yes |
| s5in (S5:1/4, in_proj only, search) | nemo9b-s5-r14-search-only-in_proj.nq2 | 1,755,616,256 | 7352062dc8cbe9011c0b89760a8b8fb0d3d18f986142878105a399db40475a22 | 785.5 | 136.2 | 354.5 | yes, all 4 files |
| u4m (U4M, search) | nemo9b-u4m-search.nq2 | 3,980,015,360 | 74031cb12487a2b1bd84ee5fc93f92c2cba1662f9ee05f6b727ebce57d08a6f8 | 2,510.2 | 381.0 | 929.4 | yes, all 4 files |

The sln run covers code 0 on the CUDA converter kernel: the U4 and U6 packs that allow code 0 are byte-identical to the CPU. (The separate ledger item that the Little Nemo CUDA *inference* kernel decodes code 0 correctly is still open; see [OZAKI-II-CONVERSION.md](OZAKI-II-CONVERSION.md).)

Speed vs the CPU, on the real model, 4 threads: sln 9.3x, s5in 5.8x, u4m 6.6x.

## Open items

- The remaining Little Nemo conversions in the same parity series (`sl`, `nl`, `absmax`, and the plus-one absmax identity check) were still queued when this was written. Their hashes belong in the pack table once they match.
- Phase 1 of the earlier `nq2-quantize --gpu` work still has to run the Sigma-3B e2e (first try failed because a list of shard paths was collapsed; the call is fixed and waits for the conversions), the nq2-infer 122388 pin, the Little Nemo RMS 0.520647 pin, and the accel suites. See also the open issues in the first half of this note.
- `pk_check` on the S5:1/4 in_proj and U4M packs both passed (S5:1/4 generation 43e4d41a482377b1, U4M generation e92b006712353076). The mixed U/P dry run of the reader on rows o2a_u4, o2b_f1 and o2b_f2 was still waiting for enough free RAM when this was written.
- The overnight script's C4 check (U4 sln again at 12 threads) is already covered in spirit by the 4-thread vs 1-thread GPU identity above; a 12-thread rerun was not repeated here.
- Host finishing still dominates U4M (`pk_mconv`: absmax pass before the lane, then encode and the exact-error revert). The next exact speedups are listed above.
