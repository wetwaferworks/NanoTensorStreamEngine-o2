# NTSE CPU throughput profile, final (Nov 30 2026, 8:30 PM ET)

Machine for every timing: **TheWorkstation i5-12450H** (4 P-cores with HT + 4 E-cores, 12 logical CPUs), 16 GB RAM, D: = Crucial P3 2 TB NVMe. CPU only, no GPU. Every process ran BelowNormal.
Pinning: 1 thread on CPU 0; 4 threads on CPUs 0,2,4,6 (one per P-core); 8 threads on CPUs 0-7 (4 P-cores, both hyperthreads). SuperNemo process affinity: 0x1 / 0x55 / 0xFF.
Packs and the SuperNemo pack were opened read-only.

**Build provenance (all Release builds)**
- **Bench tool** `u_cpubench.exe`: gcc 16.2.0 -O2 -static -mavx2 -mfma, scratch commit **a196483**.
- **Guards and chains:** **28666f7**. The SuperNemo expert cache of 1536 MB was set in **efcf023**. All commits are local only, nothing pushed.
- **sn-engine.exe:** `supernemo\sn-engine.exe`, sha256 prefix dbe3ef837c72d28b, rebuilt 7:56 PM by Chief's r30 build, -O2 -ffp-contract=off. Source last changed in 36d0241.

**What was running alongside**
- **Run 1, 7:31 to 7:42 PM:** JD's Minecraft (0.3 to 2 cores), Task Manager, CrossDeviceService, Chrome.
- **Run 2, 8:11 to 8:21 PM:** Minecraft was closed and Chief had finished at 8:08 PM. Task Manager, CrossDeviceService (up to 1.3 cores) and Chrome were still running. Available RAM at idle was only **4.0 to 5.0 GB** (19.8 GB committed).

**Working files:** `D:\scratch\ntse-o2-2026-11-27\reports-roadmap-2026-11-30\throughput\`. Logs: `logs\chain-a.log`, `chain-b.log`, `chain-c.log`. Per-run output is in `logs\*.out` and `*.err`.

## Status: passes and failures
| Item | Result |
|---|---|
| RAM bandwidth, 1/4/8 threads | PASS (measured) |
| Disk, unbuffered sequential at 1 and 4 threads (offset fixed) and random at 1/4/8 | PASS (measured). The first sequential 4-thread attempt FAILED on my offset bug; the rerun passed. |
| U4 and U6 at 1/4/8 threads | PASS. Hashes are identical across thread counts. |
| U8 at 8 threads | PASS, except the B=64 prefill, which I stopped at 7:42 PM (RAM ran out next to Minecraft). |
| U8 at 4 and 1 threads, U8 B=64 prefill, U8 reference decoder | **SKIPPED by the RAM guard.** They need about 9.0 GB available and only 4.9 to 5.0 GB was free. Still pending. |
| SuperNemo CPU lane, 5 jobs (t8, t4, t8 no-spec, t8 repeat, t1), cache 1536 MB | **All 5 ABORTED by the 1.5 GB RAM guard** during prefill or the first decode token. No STATS line and no SN_PROF report were written, since both print only when the engine exits cleanly. The partial results are below. |
| bf16 reference lane | Not run; it does not fit in RAM. Only its ceiling is given. |

## What the U-pack numbers measure (read this first)
No CPU engine in the tree decodes straight from U packs. The CPU eval tools, ln_retain_u2 and ln_retain_p, expand the pack to fp32 when they load, and the U DTC kernel exists only on CUDA. So the U4/U6/U8 CPU numbers come from `u_cpubench`. It runs every one of the pack's 120 projection tensors (7.71 B weights) as one token pass:
- **unpack:** decode only
- **compute:** fp32 dot products on a row already in cache
- **gemv:** fused decode plus dot, which is one decode token
- **prefill B:** decode each row once and multiply it by B inputs

It covers the linear layers only. The Mamba scan, attention core, norms and lm_head are not included. Its dot kernel is simple (one accumulator per row), so the compute numbers are a floor for this kernel, not the processor's peak.

## Disk and RAM (measured)
| Stage | 1 thread | 4 threads | 8 threads | Peak working set |
|---|---|---|---|---|
| RAM streaming read, 2 GiB buffer, best of 5 | 18.13 GB/s | 30.53 GB/s | 33.40 GB/s | 2,052 MB |
| Disk, unbuffered sequential 8 MiB reads (device rate) | 1,687 MB/s (7:31 PM), 1,830 MB/s (8:20 PM) | 1,992 MB/s (rerun at offset 24 GiB; the first attempt FAILED on my offset bug) | - | 12 to 36 MB |
| Disk, unbuffered random 2 MiB reads (about an expert's size), 34 GB read | 1,167 MB/s | 2,281 MB/s | 2,174 MB/s | 6 to 20 MB |
| Time to resident, first touch of the mapped pack through page faults, 1 thread | U4 17.1 s (233 MB/s); U6 13.6 s (436 MB/s); U8 17.7 s (442 MB/s, only 6.6 of 7.8 GB stayed resident) | | | 3,800 / 5,640 / 6,664 MB |
| Warm re-touch, already resident | 2.3 GB/s (1 thread) to 8.7 GB/s | | | |

**Cold cache:** I did not flush the cache, since that needs admin. The unbuffered reads give the device rate without flushing anything. The first-touch times are whatever the cache held, so part of each pack may already have been in the standby list. **Finding:** filling RAM through page faults ran at 233 to 442 MB/s, 4 to 7 times slower than large explicit reads (1.7 to 2.3 GB/s).

## Stage table per width (seconds per token pass, best rep; peak working set in brackets)
Bytes per token = the pack's projection codes plus scales: U4 3.98 GB, U6 5.91 GB, U8 7.84 GB.

| Width | Threads | Unpack | Compute | Fused gemv (decode) | Decode tok/s | Prefill B=16 tok/s | Prefill B=64 tok/s | Gemv hash |
|---|---|---|---|---|---|---|---|---|
| U4 | 8 | 1.009 (noisy) | 0.175 | 0.697 | 1.44 [3,805 MB] | 3.88 [3,880] | 4.36 [4,118] | 83584efef185dd4e |
| U4 | 4 | 0.450 | 0.304 | 0.883 | 1.13 [3,805] | 2.24 [3,879] | 2.36 [4,117] | 83584efef185dd4e |
| U4 | 1 | 1.373 | 1.079 | 2.957 | 0.34 [3,805] | 0.68 [3,879] | not run | 83584efef185dd4e |
| U6 | 8 | 0.564 | 0.191 | 0.774 | 1.29 [5,645] | 4.14 [5,718] | 3.79 [5,957] | d8a0f6214761a285 |
| U6 | 4 | 0.607 | 0.353 | 0.834 | 1.20 [5,645] | 2.33 [5,720] | 2.71 [5,958] | d8a0f6214761a285 |
| U6 | 1 | 3.399 | 1.129 | 3.046 | 0.33 [5,645] | 0.58 [5,719] | not run | d8a0f6214761a285 |
| U8 | 8 | 1.069 (paging) | 0.181 | 0.572 | 1.75 [7,486] | 3.34 [7,559] | stopped (RAM) | aeabe5c0097adc0e |
| U8 | 4, 1 | skipped by guard | skipped | skipped | skipped | skipped | skipped | pending |

The tree's reference decoder (u_pack.h up_decode_row), at 8 threads: U4 3.88 s (0.26 tok/s), U6 3.51 s (0.28 tok/s). Its hash equals the fast path's hash, so the fast decoder is bit-identical to it and about 5 times faster.

**Hash check: PASS wherever more than one thread count ran.** These are bench output hashes on fixed synthetic inputs, not model text.
- Gemv: U4 and U6 are identical at 1, 4 and 8 threads and in the reference decoder.
- Compute: U4 1af567a5c5ba3703 and U6 9c7a4c3c653ad403, identical at 1, 4 and 8.
- Prefill B=16: U4 04649a637438c733 and U6 c41d2a3b35d1c2e7, identical at 1, 4 and 8.
- Prefill B=64: U4 5e754c1feeaecbcf and U6 ed6592ef8a800d1b, identical at 4 and 8.
- U8 has only the 8-thread hashes: compute d8f94e7428696603, prefill B=16 69ffc0e065625902.

## Roofline against achieved, decode, 8 threads
| Width | RAM ceiling at 33.4 GB/s, pack resident | Disk ceiling, streamed at 1.69 GB/s | Achieved (projections only) | Share of the RAM ceiling | Bottleneck |
|---|---|---|---|---|---|
| U4 | 8.4 tok/s | 0.42 tok/s | 1.44 tok/s | 17% | Unpack (nibble decode) plus the dot kernel. The pass moves only 5.7 GB/s of the 33 GB/s RAM gives. |
| U6 | 5.7 tok/s | 0.29 tok/s | 1.29 tok/s | 23% | Unpack, since the 6-bit bitstream is the costliest decode. |
| U8 | 4.3 tok/s | 0.22 tok/s | 1.75 tok/s | 41% | Unpack is cheapest here, but the 7.8 GB pack does not stay resident next to Minecraft, so it is paging-bound under real conditions. |
| bf16 ref | 2.2 tok/s (15.4 GB per token) | 0.11 tok/s | not run (does not fit in RAM) | - | Disk or RAM |

Reading: on the processor all three widths are **limited by the decode and compute kernel, not by memory bandwidth**, as long as the pack stays resident. U4 has the most headroom: it reaches 17% of its RAM ceiling, so a faster unpack is the biggest lever. Prefill at B=16 to 64 is limited by this simple compute kernel, which runs at about 30 to 60 GFLOP/s, far below what AVX2 on 4 P-cores can do.

## SuperNemo (120B-A12B) on the CPU lane
**Run conditions (chain-b):** Round 7's prompt ("List the eight planets of the solar system in order from the Sun, separated by commas."), max-new 32, MTP on (draft 3) unless noted, SN_PROF=1, `--cache-mb 1536`. The cache is 1536 rather than the 4096 default because Chief measured that 4096, 3072 and 2048 each push Available RAM below 1.5 GB within about 40 s on this machine, while 1536 kept at least 1.8 GB.

| Run | Threads | Wall before the guard abort | Peak working set | Lowest Available | Bytes the process read | Read calls | Average read size | Effective read rate | Tokens out | Token-stream hash (partial) |
|---|---|---|---|---|---|---|---|---|---|---|
| sn-cpu-t8 | 8 | 51.1 s | 1,888 MB | 997 MB | 28.77 GB | 276,160 | 104 KB | 563 MB/s | "Merc" | 9a50e7e2b2f54c5b |
| sn-cpu-t4 | 4 | 71.8 s | 1,829 MB | 1,469 MB | 28.50 GB | 274,864 | 104 KB | 397 MB/s | "Merc" | 9a50e7e2b2f54c5b |
| sn-cpu-t8-nospec | 8 | 50.3 s | 1,615 MB | 925 MB | 25.56 GB | 301,176 | 85 KB | 508 MB/s | "Merc" | 9a50e7e2b2f54c5b |
| sn-cpu-t8-b (repeat) | 8 | 50.1 s | 1,903 MB | 1,108 MB | 28.82 GB | 277,554 | 104 KB | 575 MB/s | "Merc" | 9a50e7e2b2f54c5b |
| sn-cpu-t1 | 1 | 257.7 s | 2,408 MB | 1,493 MB | 31.59 GB | 349,674 | 90 KB | 123 MB/s | "Merc" | 9a50e7e2b2f54c5b |

All five were aborted by the RAM guard, so there is no decode tok/s from these runs. Readings:
- **Thread check: partial pass.** The first token, "Merc", is identical at 1, 4 and 8 threads and with spec off. A full token-stream or logits hash across thread counts is still pending. The docs record the whole-model logits hash `b0c32d2989f86f69` as identical on the CPU at 4 and 12 threads (earlier build).
- **Prefill reads about 29 GB for a 35-token prompt**, roughly 0.8 GB per prompt token. Across 35 tokens the 22-of-512 picks per layer touch most experts, so prefill reads close to the whole expert pool.
- **The read path is the limiter.** Average read size is 85 to 104 KB, issued as single seek-and-read calls one at a time. At 8 threads that delivers 0.56 GB/s, against 1.83 to 1.99 GB/s sequential and 2.28 GB/s for 2 MiB random reads at queue depth 4 on the same disk. That is 3.5 to 4 times below the device. At 1 thread the rate falls to 0.12 GB/s, so reading is also tied to compute on the same thread.
- **Why the guard tripped:** the engine's own working set stayed at 1.6 to 2.4 GB, but Available RAM fell by about 3 to 4 GB. The extra is the Windows file cache filling from the buffered reads, roughly 29 GB of pack data streamed through it. Reading experts without the file cache, in large aligned blocks into the engine's own cache, would stop that.

**Compared with Round 7 (0.183 tok/s):**
- **Round 7 conditions:**
  - `build\gpustream\bin-x9\sn-engine.exe` with `--gpu-mb 3000`, i.e. the **GPU stream lane, not the CPU lane**
  - 8 threads, BelowNormal, MTP draft 3, early fetch mode 4, expert cache 4096 MB
  - same prompt, max-new 32 with 17 tokens returned
  - median of 6 runs, with fid-quant loading the processor
  - Source: `build\gpustream\round7e.ps1` and `data\gpustream-2026-11-27\round7\round7e.log`
- **My CPU runs at cache 1536:** no decode speed, because all five were aborted. **Pending.**
- **Best CPU-lane figures available,** from another agent's runs in `build\snchat\` at 7:22 to 7:27 PM: older binary, cache 4096, a different prompt and 5 tokens.
  - 8 threads: decode **0.168 tok/s = 0.92× of 0.183**, prefill 0.65 tok/s, peak 5,194 MB
  - 4 threads: **0.122 tok/s = 0.68×**, prefill 0.54 tok/s, peak 5,121 MB
  - Tokens and cache counters were identical at 4 and 8 threads.

**SN_PROF bottleneck findings**
None came from my runs: the profile prints only when the engine exits cleanly, and the guard killed every run. These findings are from Round 7's SN_PROF (GPU stream lane, run x9e-off-1, 4,445 ms per decode pass), combined with today's measurements:
1. **Routed experts:** 2,118 ms per token (47.6%), of which CPU fill of pinned staging was 65 s of the 93 s decode. That fill is disk reads plus copying.
2. **Router:** 663 ms per token (14.9%). It runs a 512 × 4096 fp32 gate in RAM through the thread pool, about 84 M weights per token, which should take about 10 ms, so this is pool or wake-up overhead on a loaded machine.
3. **Mamba scan:** 539 ms per token (12.1%), on the processor.
4. **Mamba in_proj:** 338 ms per token, and the shared expert 223 ms per token (both on the card in Round 7; on the CPU lane they are processor work).
5. **Today's read path:** about 100 KB average reads at queue depth 1 deliver 0.12 to 0.58 GB/s against the device's 1.8 to 2.3 GB/s, and buffered reads fill the file cache until the RAM guard trips.

**Gap against 10 tok/s (stretch goal):**
- Each token needs about 1.67 GB of routed experts (measured, 880 × 1.894 MB) plus about 3.7 GB of dense weights (an estimate), about **5.3 GB per token**.
- 10 tok/s would need 53 GB/s. This machine's limits are 33.4 GB/s from RAM, which would cap it at 6.3 tok/s even if everything were resident (it can't be: the pack is 43 GiB and 16 GB of RAM has only 4 to 5 GB available), and 2.3 GB/s from disk.
- Streaming at 10 tok/s allows only about 0.23 GB of misses per token. That needs a cache hit rate of at least 86% with every dense weight held in RAM; measured hit rates are 18 to 38%. **10 tok/s is not reachable on this machine with this pack.** It would take roughly 3 to 4 times fewer bytes per token (about 1 bpw experts) and a resident set several times larger.

**Realistic multiples of 0.18 (projections, not measurements):**
1. **Read path:** read each expert as one large aligned block without the file cache, with 4 reads in flight. 0.56 GB/s becomes about 2.0 to 2.3 GB/s, roughly 4× on read-bound stages, and it also stops the file-cache growth that trips the RAM guard.
2. **Disk-only ceiling:** at a 38% hit rate the misses are about 1.03 GB per token, so the ceiling is **about 2.2 tok/s (about 12× of 0.18)** if compute keeps up.
3. **Router and scan:** fixing the 0.66 s and 0.54 s per token found in Round 7 would remove about 1.2 s of a 4.4 s pass.
4. **Cache size:** a larger expert cache is not possible here with only 4 to 5 GB available. At 1536 MB the hit rate will be lower than at 4096.

## Pending
- **SuperNemo CPU decode tok/s, stage profile (SN_PROF) and full token hash across 1/4/8 threads:** needs a run that can finish inside the guard. Options: max-new 4 with a smaller cache (1024), running after memory is freed, or the read-path fix first.
- **U8 at 4 and 1 threads, B=64 prefill and the reference decoder:** needs about 9 GB available.
- **bf16 reference achieved speed:** does not fit in RAM.
