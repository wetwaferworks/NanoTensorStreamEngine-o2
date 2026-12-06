# NTSE CPU throughput profile, interim (Nov 30 2026, 7:45 PM ET)

Machine for every timing: **TheWorkstation i5-12450H** (4 P-cores with HT + 4 E-cores, 12 logical CPUs), 16 GB RAM, D: = Crucial P3 2 TB NVMe. CPU only, no GPU. Every process BelowNormal.
Pinning: 1 thread on CPU 0; 4 threads on CPUs 0,2,4,6 (one per P-core); 8 threads on CPUs 0-7 (4 P-cores, both hyperthreads).
Running at the same time: **JD's Minecraft (0.3 to 2 cores)**, Task Manager, CrossDeviceService, Chrome. Available RAM was about 5 GB at the start and fell to 0.3 GB during the U8 runs.
Tool: `u_cpubench.exe`, built from scratch commit **a196483** (local only, not pushed): gcc 16.2.0 -O2 -static -mavx2 -mfma, a **Release** build. Packs and the SuperNemo pack were opened read-only.
Working files: `D:\scratch\ntse-o2-2026-11-27\reports-roadmap-2026-11-30\throughput\` (log `logs\chain-a.log`).

## Status
- **U4, U6:** the bench finished at 1, 4 and 8 threads.
- **U8:** only 8 threads ran. I stopped the run myself at **7:42:10 PM ET** because available RAM had dropped to 0.3 GB with Minecraft open. The 4- and 1-thread runs, prefill B=64 and gemvref are **pending**.
- **SuperNemo CPU runs:** **on hold**. They wait for Master Chief's cache and pack-read runs and need at least 1.5 GB of free RAM. Everything below about SuperNemo comes from existing receipts plus this machine's measured disk and RAM speeds.
- **bf16 reference lane:** not run. A 9B model in bf16 is about 15.4 GB of projections, which does not fit in RAM next to the game. Its implied ceiling is shown below.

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
| Disk, unbuffered sequential 8 MiB reads (device rate) | 1,687 MB/s | FAILED (my offset ran past the end of the file; rerun pending) | - | 12 MB |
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
| U8 | 4, 1 | pending | pending | pending | pending | pending | pending | pending |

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

## SuperNemo (120B-A12B), what is known so far
- **Pack:** `D:\models\nemotron-3.5-super-vl-nanotensor`: 35.47 GB stream plus 11.11 GB books, 43.4 GiB in all, about 3.0 bpw.
- **Per token:** 40 MoE layers × 22 of 512 experts. Measured 1.894 MB per expert load (Round 7: 42,941 MB over 22,666 loads), so the routed experts come to **1.67 GB per token**.
- **Dense weights per token:** 7.39 B (Mamba projections 4.38 B, shared experts 1.76 B, lm_head 0.54 B as raw f16, latent, attention and router). That is about **3.7 GB per token**, an estimate from pack-wide averages and not measured. Total: about **5.3 GB per token**.
- **Round 7 baseline (0.183 tok/s)** ran on the **GPU stream lane**, not the CPU lane:
  - binary `build\gpustream\bin-x9\sn-engine.exe` with `--gpu-mb 3000`, 8 threads, BelowNormal
  - MTP draft 3, early fetch mode 4, prompt "List the eight planets of the solar system in order from the Sun, separated by commas.", max-new 32 (17 tokens came back)
  - median of 6 runs, with fid-quant loading the processor (script `build\gpustream\round7e.ps1`)
  - A strict like-for-like CPU comparison is the chain-b plan: same prompt, max-new 32, 8 threads, the CPU lane of today's `supernemo\sn-engine.exe`.
- **CPU lane today** (another agent's runs in `build\snchat\`, 7:22 to 7:27 PM ET, not mine; different prompt, 5 tokens):
  - 8 threads: decode 0.168 tok/s (**0.92× of 0.18**), prefill 0.65 tok/s, peak 5,194 MB
  - 4 threads: 0.122 tok/s (**0.68×**), prefill 0.54 tok/s, peak 5,121 MB
  - Same tokens and the same cache counters at 4 and 8 threads (908 hits / 4,278 misses, about 18% hit rate).
- **Gap against 10 tok/s:**
  - At 10 tok/s, 5.3 GB per token needs **53 GB/s**. The best this machine can do is 33.4 GB/s from RAM (a 6.3 tok/s ceiling, and only if the whole active set were resident, which a 43 GiB pack cannot be in 16 GB) and 2.3 GB/s from disk.
  - Streaming from disk at 10 tok/s allows only 0.23 GB of misses per token, which needs a cache hit rate of **86% or better** with every dense weight held in RAM. Today's hit rate is 18 to 38%.
  - **10 tok/s is out of reach on this machine with this pack.** It would take roughly 3 to 4 times fewer bytes per token (about 1 bpw experts) plus a far larger resident expert set.
- **Realistic next multiple:**
  - At today's 38% hit rate, misses are about 1.03 GB per token. At the measured 2.28 GB/s (4 parallel 2 MiB reads) that is a disk-only ceiling of **about 2.2 tok/s (about 12× of 0.18)**, so today's 0.17 tok/s is about 13 times below its own disk ceiling.
  - Likely limiting stages, still to be confirmed by the SN_PROF CPU profile:
    - Each expert is read with three seeks and fread calls, one at a time on a single queue.
    - The dense set, about 3.7 GB, may be getting evicted when only about 5 GB is free.
    - The PQ compute and the Mamba scan; in Round 7, the router and scan took 0.66 s and 0.54 s per token.
- **Pending:** SuperNemo CPU stage profile, tok/s at 1, 4 and 8 threads, peak working set, disk bytes per token, and token-stream identity across thread counts (chain-b, on hold).
