# Lane C: sign-sum decomposition on the CUDA U8 lane (Nov 30 2026)

Working copies of scratch sources that live and build in `build\retention\proto\lnu` (that folder is git-ignored).

- `usgn_kern.cu`: the sign-sum U8 kernels. `k_sgn_tab` builds, per activation vector, the half-size base table TB[k][j] = x_k * (2j - 128) for j = 0..127 and the nibble table QN[q][m], the 16 partial sums of x over each group of 4 activations. `k_sgn8_b1..b8` use the same warp-per-row layout and shuffle order as `k_u8_b<B>`. Each weight is a TB gather on c >> 1, and the low bits (c & 1) of 4 consecutive weights index one QN entry.
- `usgn_kern.h`: the same source as a C string (`nemo_usgn_src`) for NVRTC. If you change the .cu file, regenerate this header.
- `dtc_usgn.c`: the kernel harness. It runs all 120 U8 tensors (pack read-only) through both the current kernel and sign-sum, with fp64 and dense fp32 controls. It checks B = 8/5/3 against B = 1 and the 128-thread launch against the 256-thread launch, times each kernel (median of 7), and prints registers, shared memory and occupancy.
- `nemo_gpu_u3.c`: `nemo_gpu_u2.c` with sign-sum behind `NEMO_GPU_U_LANE=sgn`. Without that switch the U lane runs the same code as before. With it, the lane allocates 63.2 MiB of table scratch at open, which costs one resident layer.
- `lc-chain.ps1`: engine speed pass with `ln_spec3.exe` = `ln_spec.c` + `nemo_gpu_u3.c`.

Build, from `build\retention\proto\lnu`:

    gcc -O2 -std=gnu11 -Wall -Wno-misleading-indentation -I. -o dtc_usgn.exe dtc_usgn.c -lm
    gcc -O2 -std=gnu11 -static -D_FILE_OFFSET_BITS=64 -I. -I..\..\wt\littlenemo\src -I..\..\wt\accel -o ln_spec3.exe ln_spec.c nemo_gpu_u3.c ..\..\wt\accel\obj\ln_*.o -lm -lpsapi

For results, see Desktop\NTSE Plus-One Formats\Lane C - CUDA sign-sum U8 - Nov 30 2026.md.
