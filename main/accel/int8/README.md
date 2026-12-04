# accel/int8: exact int8 sums on the GPU

Direction: **JD**. Hardware measurements behind it: the team's hardware ledger (dp4a
int32 sums wrap silently past 2^31 - 1 on the RTX 3050 Ti). Accumulation
certificate after the Ozaki II memo. Implemented by **Cortana**.

Status: in this tree under `accel/int8/`. Nothing outside `accel/int8/` is required
to build or run it. The CPU path is the reference; the GPU lanes must match it
exactly, and they fall back to C when they cannot run a size.

## What it computes

`Y[m][n] = sum_k A[m][k] * B[n][k]`: int8 inputs, **exact int64** outputs.
A is M x K and B is N x K, both row-major with K contiguous (B is the
weights^T layout). N = 1 is a GEMV.

## The certificate (why no sum can wrap)

* `p = max|A| * max|B|` is measured from the inputs on every call (one O(MK + NK) scan).
* `L = floor((2^31 - 1) / p)` is the number of products an int32 holds exactly.
  * At the worst case (-128 * -128), L = 131,071.
  * At 127 * 127, L = 133,144. At 127 * -128, L = 132,104.
  * These are the same bounds measured on the 3050 Ti.
* Every accumulator (C loop, SIMD lane, CUDA thread, Vulkan invocation)
  adds at most L products into an int32. It then folds that int32 into
  a 64-bit total and starts again from zero.
* The 64-bit total is certified while `K * p <= 2^63 - 1`, which is
  K <= 562,949,953,421,311 at the worst case.
* Past that, the call **refuses** with `NTSE_I8_E_CERT`. It never
  returns a wrapped number.
* Because every partial sum is exact, the answer does not depend on
  summation order. So it doesn't change with thread count, block size,
  kernel, lane or device. The tests check this with hashes instead of
  assuming it.

The certificate is conservative. On a GPU or SIMD path, each accumulator
sees only K / (threads or lanes) products. So in practice the int32s are
far from full (see the negative control below). Flushing costs one
64-bit add per L products, which is too small to measure.

## Lanes

| lane | where | inner op | 64-bit total | notes |
|---|---|---|---|---|
| C, plain | everywhere | `int32 += a*b` | int64 | the reference / fallback; `NTSE_I8_FAST=0` |
| C, fast | x86 with AVX-VNNI, AVX2 or SSE4.1 (run-time check) | VNNI `dpbusd` (A biased by +128, exact correction), or sign-extend to int16 + `madd_epi16` (exact, no saturation), 4 outputs per pass | int64 | default on |
| CUDA | NVIDIA sm_61+ (dp4a) | `__dp4a` | `long long` | driver API + NVRTC loaded at run time, as in accel_cuda.c |
| Vulkan | any Vulkan 1.1 GPU, including Intel/AMD iGPUs | `OpSDot` (integer-dot extension) where the device has it, else `bitfieldExtract` int math | two uint32 with add-with-carry (no shaderInt64 needed) | loader at run time; SPIR-V embedded |

AUTO order: **CUDA > Vulkan (hardware GPU only) > C**.
* Software Vulkan devices (llvmpipe) are used only when asked for
  (`NTSE_I8_F_ALLOW_SOFTWARE`). They are labelled software and used for
  correctness checks only.
* If a GPU lane declines a size (32-bit shader indexing, buffer limit,
  or free VRAM), the call falls back to C with the identical answer and
  says so in `ntse_i8_path()`.

### Kernels

* **CUDA `i8_gemm_tile`** (M, N >= 16):
  * 64x64 output tile per 256-thread block, 4x4 outputs per thread.
  * 16-word K tiles in shared memory.
  * Flush every `floor(L/4/16)` tiles.
* **CUDA `i8_gemv4n`** (fast small batch, N = 2..8 per group, default; N = 1 uses the baseline GEMV, which profiled ~20% faster for a single column on the 3050 Ti):
  * One block per row of A, holding up to 8 columns of B.
  * int4 (16-byte) loads, 4 dp4a per load.
  * Warp shuffle, then shared-memory int64 reduction.
  * Rows are zero-padded to 16 bytes. Zeros add nothing, so padding can't change a result.
* **CUDA `i8_gemv`**: the baseline scalar-load GEMV (one block per output). It is used with `NTSE_I8_FAST=0`, or when a forced chunk is shorter than 16 products.
* **Vulkan `tile`, `gemv4` (ivec4, 8 columns), `gemv`**: the same three designs in GLSL (`shaders/i8_dot.comp`). `gemv4` is used from N = 2 on discrete GPUs and from N = 4 on integrated GPUs (on the UHD iGPU it lost at N = 2 and won from N = 4). The GEMV workgroup size is a specialization constant (32 to 1024; `gemv4` up to 256).

### Build-time choices (and why)

* **No SDKs at build time.**
  * The workstation has no MSVC, so nvcc can't host-compile. It also has no glslang.
  * So CUDA is compiled at run time by NVRTC, the same way the existing `accel_cuda.c` does it.
  * SPIR-V is compiled offline (glslangValidator 15.2) and embedded in `src/i8_spirv.h`. Each blob's SHA-256 is recorded there.
  * `gen-spirv.sh` rebuilds it. A rebuild on a second machine was **byte-identical** to the embedded header.
* **Hand-declared Vulkan subset** (`src/i8_vk_decl.h`).
  * `tests/test_i8_vkdecl.c` checks every struct size, offset and enum against the real `vulkan.h` 1.4.309: 110 PASS / 0 FAIL.
* **The CUDA source is compile-checked without a GPU.**
  * `test_i8_cudasrc` builds cubins for sm_61/75/86/89 and PTX with NVRTC (12.9 and 13 were checked).
  * It also checks that the PTX really uses `dp4a.s32.s32`.
* **Vulkan buffers.** Inputs go in host-visible device-local memory (one sequential write). The output buffer prefers host-cached memory: reading 8-32 MB back from uncached device memory took seconds on the 3050 Ti. `NTSE_I8_FAST=0` restores the old choice.
* **Zero mutexes.**
  * CPU workers own disjoint output rows and are joined before return.
  * GPU contexts are driven by one thread.
* **Below-normal priority.** `ntse_i8_below_normal()` (Windows BELOW_NORMAL, POSIX nice +10) is used in the tests and bench, and the gated runner enforces it.

## Switches

| variable | effect |
|---|---|
| `NTSE_I8_GPU=0` | AUTO uses the C lane only (GPU lanes off) |
| `NTSE_I8_FAST=0` | baseline kernels: plain C loop, scalar GPU GEMV |
| `NTSE_I8_VK_DOTEXT=0` | Vulkan uses plain int math even if integer-dot exists |
| `NTSE_I8_VK_DEVICE=<i>` / `NTSE_I8_VK_PREFER=discrete` | pick a Vulkan device |
| `NTSE_NVRTC_DLL` / `CUDA_PATH` | where NVRTC is |

## Tests (`tests/test_i8.c`)

Every result is compared with an independent naive int64 oracle and
hashed (SHA-256 of the little-endian int64 output).

* **Certificate math.** Chunk lengths 131,071 / 133,144 / 132,104, the refusal past the int64 bound, and bad bounds. SHA-256 known answers are checked too.
* **Overflow boundaries** (single dot, worst-case values):
  * (-128)(-128) at K = 131,068 / 131,071 / 131,072 / 131,073 / 262,147 / 1,048,579 / 4,194,307.
  * 127*127 at 133,144 / 133,145 / 133,148.
  * 127*(-128) at 132,104 / 132,105 / 132,108.
  * Alternating extremes.
  * At each K the test also asserts whether an **unchecked int32** sum wraps, so the issue is shown alongside the fix.
* **GEMM and GEMV at the boundary.** 64x64 at K = 131,072; 17x65 at 140,001; 300x1 at 133,149.
* **Forced short chunks** (cap 4, 37, 64, 1000, 4096). These force thousands of flushes on odd K, with ragged tiles.
* **Shape sweep.** From 1x1x1 to 128x96x4096, plus small values and K = 0.
* **Multi-column GEMV at every block size.** 5xN at K = 777 for N = 1..9, blocks 32 to 1024. Added Dec 1 after the first real-GPU run found that the CUDA int4 x8-col GEMV left columns 4..7 of a group unwritten when a block had fewer warps (4 at the default 128 threads) than columns. Fixed: each warp now finishes columns w, w + warps, ...
* **Matrix of runs.** Every case runs on:
  * C at 1 and 4 threads, in AVX2, SSE4.1 and plain modes;
  * every GPU lane with fast kernels on and off;
  * GEMV block sizes 32 to 1024.
* **Off switch.** `NTSE_I8_GPU=0` must give the C lane.
* **Negative control** (test builds only):
  * With the flush disabled, every lane must go wrong at K = 4,194,304 (32 threads per output).
  * This proves the suite can see a wrapped sum on each lane.
  * Production builds have no such switch.
* **Oracle suite hash.** One hash over all oracle results. It is the same on every machine: `67f3cca710082c0eef6fd1dd17d058f7f81e7af56e70a0ceca13d29a1df0a745` for the full suite (47 cases). `--quick` runs a subset with its own hash, `5cb980f559b0e29403c2fdc76333e3e80b94762a50b53513bce6daffa952e931` (46 cases).

## Measured results

See [RESULTS.md](RESULTS.md). Every number there is labelled real-world, with the machine it was measured on.
