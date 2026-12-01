# accel/int8: measured results

All timings are real-world. The speed tables were taken on 1 December 2026
on an Intel Core i5-12450H (16 GB RAM, RTX 3050 Ti 4 GB and Intel UHD
Graphics), Windows, below-normal priority. Other work ran on the machine at
times. Correctness was also checked on a second Linux machine (Intel Core
i3-2100, software Vulkan only) and on a third Linux machine (C and llvmpipe).

Every result is compared with an independent naive int64 oracle and hashed.
The "oracle suite" hash is one SHA-256 over all 47 oracle cases. It does not
depend on the machine or the thread count: the same hash means the same exact
answers.

The full-suite hash is
`67f3cca710082c0eef6fd1dd17d058f7f81e7af56e70a0ceca13d29a1df0a745`.
The `--quick` subset (46 cases) is
`5cb980f559b0e29403c2fdc76333e3e80b94762a50b53513bce6daffa952e931`.

## Correctness

| machine / lane | result | oracle suite hash |
|---|---|---|
| Intel Core i5-12450H, 4 threads (CPU + CUDA on the RTX 3050 Ti + Vulkan on the UHD iGPU, fast kernels on and off, all block sizes) | 2,877 PASS / 0 FAIL | full hash above |
| same machine, 1 thread, full suite | 2,877 PASS / 0 FAIL | full hash above |
| same machine, Vulkan on the RTX 3050 Ti, `--quick` | 2,148 PASS / 0 FAIL | quick hash above |
| Intel Core i3-2100 (Linux), 4 threads and 1 thread, C + llvmpipe (software Vulkan, correctness only) | 1,805 PASS / 0 FAIL | full hash above |
| a third Linux machine, C + llvmpipe | 2,181 PASS / 0 FAIL | full hash above |

- **NVRTC:** compiled for sm_86; the PTX uses `dp4a.s32.s32`. NVRTC 13 no longer targets sm_61. NVRTC 12.9 compiles both compute_61 and compute_86.
- **Vulkan declarations:** the hand-written declarations match `vulkan.h` in 110 of 110 checks (headers 1.4.309 and 1.4.341).
- **Boundary cases:** (-128)×(-128) at K = 131,071 (an unchecked int32 is still exact) and at K = 131,072 (an unchecked int32 wraps); 127×127 at 133,144 / 133,145 / 133,148; 127×(-128) at 132,104 and past it; GEMM 64×64 at K = 131,072, 17×65 at 140,001, and a GEMV at 133,149; single dots up to K = 4,194,307. At each K the test also records whether an unchecked int32 would wrap.
- **Negative control:** with the flush disabled (test builds only), every lane goes wrong, which shows the suite can see a wrapped sum.

## Throughput

Intel Core i5-12450H / RTX 3050 Ti, 20 repetitions. "Kernel" is GPU time only
(CUDA events or Vulkan timestamps). "Total" also covers packing, upload,
allocation and read-back for one call. Units are milliseconds. GOPS =
2×M×N×K / kernel time. Each GPU result was compared with the CPU result, and
all were exact.

| shape (M × N × K) | C, 4 threads (AVX-VNNI) | CUDA kernel / total | Vulkan, RTX 3050 Ti, kernel / total | Vulkan, UHD iGPU, kernel / total |
|---|---|---|---|---|
| GEMV 4096 × 1 × 4096 | 1.84 | 0.100 / 10.3 | 0.092 / 18.0 | 0.295 / 10.6 |
| GEMV 11008 × 1 × 4096 | 2.31 | 0.257 / 24.0 | 0.243 / 51.8 | 0.977 / 22.7 |
| batch 4096 × 2 × 4096 | 1.44 | 0.125 / 13.1 | 0.111 / 15.9 | 0.563 / 9.7 |
| batch 4096 × 4 × 4096 | 1.49 | 0.136 / 11.5 | 0.175 / 13.6 | 0.617 / 10.8 |
| batch 4096 × 8 × 4096 | 1.56 | 0.163 / 13.4 | 0.325 / 13.5 | 0.821 / 8.5 |
| GEMM 1024 × 1024 × 4096 | 24.4 | **1.47 (5,829 GOPS)** / 9.9 | 7.26 / 16.2 | 11.8 (726 GOPS) / 16.8 |
| GEMM 2048 × 2048 × 2048 | 38.4 | **2.92 (5,890 GOPS)** / 14.2 | 13.5 / 42.4 | 23.5 (730 GOPS) / 42.6 |

### Measured speedups (fast path against `NTSE_I8_FAST=0`)

- **CUDA 8-column GEMV vs the baseline (kernel time):** N = 2, 0.125 vs 0.194 ms (1.55×); N = 4, 0.136 vs 0.384 ms (2.8×); N = 8, 0.163 vs 0.773 ms (4.7×).
- **CUDA N = 1 uses the baseline kernel:** 0.121 to 0.100 ms on GEMV 4096, and 0.308 to 0.257 ms on GEMV 11008 (about 17% faster).
- **Vulkan cached read-back, end to end:** UHD iGPU, GEMM 2048, 219 to 42.6 ms (5.1×); UHD iGPU, GEMM 1024×1024×4096, 60.8 to 16.8 ms (3.6×); RTX 3050 Ti, GEMM 2048, 2,788 to 42.4 ms; RTX 3050 Ti, GEMM 1024×1024×4096, 390 to 16.2 ms.
- **Vulkan 8-column GEMV on the UHD iGPU:** N = 4, 0.617 vs 0.959 ms; N = 8, 0.821 vs 1.945 ms; at N = 2 it lost (0.563 vs 0.493 ms), so the iGPU uses it from N = 4. Confirmed: at N = 2 the iGPU now takes the baseline path, at 0.518 ms.
- **C on one thread vs the plain loop:** AVX-VNNI GEMM 1024×1024×4096, 50.0 vs 285 ms (5.7×); GEMM 2048, 102 vs 740 ms (7.3×); batch 8, 1.18 vs 10.2 ms (8.7×).
- **Integer-dot vs plain integer math on Vulkan GEMM:** 4.4× on the iGPU, and 2.1 to 2.3× on the RTX 3050 Ti.

CUDA is the fast path: about 5.9 TOPS int8 on the GEMMs. For a single call,
upload and packing dominate: one GEMV is faster end to end on the CPU
(1.8 ms) than on any GPU (about 10 ms or more). The GPU pays off only when
the weights stay on the card across calls, which is not built yet.

## Open points

- There are no persistent GPU buffers yet. Keeping weights resident is the
  biggest remaining win for real inference.
- Vulkan on the RTX 3050 Ti trades kernel time for end-to-end time when the
  output sits in host-cached system memory (the GEMM 1024 kernel rose from
  1.70 to 7.26 ms; end-to-end time fell from 390 to 16.2 ms). A device-local
  output plus one copy into a cached staging buffer should keep both wins,
  but it is not built yet. Discrete NVIDIA GPUs use CUDA by default anyway.
- Not exercised: sm_61 (Pascal) hardware; AMD GPUs; Vulkan on an iGPU under
  Linux (the i3-2100 has no Vulkan driver, only llvmpipe). The i3-2100
  figures are correctness only, with no speed claims.
- SSE4.1 is slower than the plain C loop on the i5-12450H GEMM at 4 threads
  (152 vs 127 ms): gcc 16 auto-vectorizes the plain loop well. SSE4.1 is
  only picked automatically on CPUs without AVX2, such as the i3-2100, and
  there it is about 5% faster than plain. It is kept, but noted.
- On the CPU GEMV at N = 1, AVX2 sometimes beats AVX-VNNI (0.69 vs 1.01 ms
  for GEMV 4096 on one thread). The two are even at 4096×11008. The auto
  choice was not changed, because the data is mixed.
