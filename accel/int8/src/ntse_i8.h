/* ntse_i8.h - exact int8 dot products and GEMM for NTSE, with
 * overflow-safe accumulation (research, scratch).
 *
 * Direction: JD. Hardware measurements that motivated it: the
 * team's (dp4a int32 sums wrap silently past 2^31-1 on the RTX 3050 Ti,
 * first fail K ~131k for -128*-128). Accumulation certificate after the
 * Ozaki II memo (K_max = largest inner length an accumulator holds
 * exactly). Implemented by Cortana.
 *
 *   Y[m*N + n] = sum_k A[m*K + k] * B[n*K + k]        (exact, int64)
 *
 * A is M x K, B is N x K, both int8, row-major with K contiguous
 * (so B is the "weights^T" layout; N = 1 is a GEMV).
 *
 * How the sums stay exact (the certificate):
 *   p    = max|A| * max|B|           (at most 128*128 = 16384)
 *   L    = floor((2^31 - 1) / p)     products an int32 can hold exactly
 *   Every lane sums at most L products into an int32 ("a chunk"), then
 *   adds that chunk into an int64 total. A chunk can never pass
 *   2^31 - 1 in size, so int32 never wraps. The int64 total is certified
 *   while K * p <= 2^63 - 1 (K up to 5.6e14 even at the worst case).
 *   If the certificate cannot be met the call refuses (NTSE_I8_E_CERT),
 *   it never returns a wrapped number.
 * Because every partial sum is exact, the result does not depend on
 * summation order, thread count, block size, lane, or device: all
 * lanes are hash-identical to the pure-C reference by construction,
 * and the tests check it.
 *
 * Pure C99. CUDA and Vulkan runtimes are loaded at run time; nothing
 * links against them. Zero mutexes: worker threads own disjoint rows.
 */
#ifndef NTSE_I8_H
#define NTSE_I8_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    NTSE_I8_OK = 0,
    NTSE_I8_E_ARG = -1,      /* bad arguments */
    NTSE_I8_E_CERT = -2,     /* accumulation certificate cannot be met */
    NTSE_I8_E_NODEV = -3,    /* lane not available on this machine */
    NTSE_I8_E_DEVICE = -4,   /* device or driver call failed */
    NTSE_I8_E_MEM = -5       /* out of memory (host or device) */
};

enum {
    NTSE_I8_LANE_AUTO = 0,   /* CUDA > Vulkan (hardware GPU) > CPU */
    NTSE_I8_LANE_CPU = 1,    /* pure-C reference / fallback */
    NTSE_I8_LANE_CUDA = 2,   /* NVIDIA, dp4a (sm_61+) via NVRTC */
    NTSE_I8_LANE_VULKAN = 3  /* any Vulkan 1.1 GPU incl. iGPUs */
};

/* Open flags. */
#define NTSE_I8_F_ALLOW_SOFTWARE 1u /* Vulkan: accept a CPU device such as
                                       llvmpipe (correctness checks only) */
#define NTSE_I8_F_NO_DOTEXT      2u /* Vulkan: force plain int math even if
                                       the integer-dot extension exists */

typedef struct {
    int     amax, bmax;     /* max |a|, max |b| actually seen (0..128) */
    int64_t K;              /* inner length */
    int64_t chunk;          /* L: products per int32 chunk (certified) */
    int64_t kmax_total;     /* largest K the int64 total certifies */
    int     ok;             /* 1 = certificate holds, 0 = refused */
    char    why[160];       /* reason when ok == 0 */
} ntse_i8_cert;

typedef struct ntse_i8_ctx ntse_i8_ctx;

/* max |v| over n int8 values (-128 counts as 128). */
int ntse_i8_absmax(const int8_t *v, size_t n);

/* Certificate for inner length K with the given magnitude bounds.
 * chunk_cap > 0 lowers L (used by tests to force many chunks). */
int ntse_i8_certify(int amax, int bmax, int64_t K, int64_t chunk_cap,
                    ntse_i8_cert *c);

/* Pure-C reference (the official path). threads <= 0 -> 1. Scans the
 * inputs for amax/bmax, certifies, then sums in certified chunks.
 * cert may be NULL. */
int ntse_i8_gemm_ref(const int8_t *A, const int8_t *B, int64_t *Y,
                     int M, int N, int64_t K, int threads,
                     int64_t chunk_cap, ntse_i8_cert *cert);

/* Test-only demonstrations, not for production use:
 * plain int32 accumulation with NO certificate (wraps like dp4a), and
 * a naive int64 sum with no chunking (the independent oracle). */
void ntse_i8_gemm_int32_unsafe(const int8_t *A, const int8_t *B, int32_t *Y,
                               int M, int N, int64_t K);
void ntse_i8_gemm_naive64(const int8_t *A, const int8_t *B, int64_t *Y,
                          int M, int N, int64_t K);

/* Accelerated context. lane = NTSE_I8_LANE_*. On AUTO, the environment
 * variable NTSE_I8_GPU=0 (the off switch) forces the CPU lane; GPU
 * lanes are on by default. why receives a reason when a lane is not
 * available. threads is used by the CPU lane. */
ntse_i8_ctx *ntse_i8_open(int lane, unsigned flags, int threads,
                          char *why, size_t wl);
void ntse_i8_close(ntse_i8_ctx *c);
int ntse_i8_lane(const ntse_i8_ctx *c);          /* lane actually in use */
const char *ntse_i8_device(const ntse_i8_ctx *c); /* human readable */
int ntse_i8_is_software(const ntse_i8_ctx *c);   /* 1 = CPU-emulated GPU */
const char *ntse_i8_path(const ntse_i8_ctx *c);  /* last kernel used */

/* Tuning knob for tests: GPU threads per output (CUDA gemv block size /
 * Vulkan workgroup is fixed at 64). 0 = default. */
void ntse_i8_set_block(ntse_i8_ctx *c, int threads_per_block);

/* Exact Y = A * B^T on the context's lane. Same contract as
 * ntse_i8_gemm_ref; results are bit-identical to it. */
int ntse_i8_gemm(ntse_i8_ctx *c, const int8_t *A, const int8_t *B,
                 int64_t *Y, int M, int N, int64_t K, int64_t chunk_cap,
                 ntse_i8_cert *cert);

/* Throughput helper: same as ntse_i8_gemm, but launches the kernel
 * reps times on resident data and reports seconds per launch
 * (kernel_s, device work only) and per full call including upload and
 * download (total_s). CPU lane: both are the reference call time. */
int ntse_i8_bench(ntse_i8_ctx *c, const int8_t *A, const int8_t *B,
                  int64_t *Y, int M, int N, int64_t K, int reps,
                  double *kernel_s, double *total_s);

/* CPU kernel choice. Default: SIMD (AVX-VNNI, else AVX2, else SSE4.1,
 * else plain C),
 * chosen at run time from the CPU. NTSE_I8_FAST=0 is the off switch
 * (plain C loop) for the CPU lane AND selects the baseline GPU kernels.
 * ntse_i8_set_fast(0/1) overrides the environment (tests); 2 forces the
 * SSE4.1 kernel and 3 the AVX2 madd kernel (to test them on newer CPUs);
 * -1 clears. */
void ntse_i8_set_fast(int on);
int ntse_i8_fast_enabled(void);
const char *ntse_i8_cpu_kernel(void);

/* SHA-256 helper (hex, 65 bytes) for result hashes in receipts. */
void ntse_i8_sha256_hex(const void *data, size_t n, char hex[65]);

/* Lower this process to below-normal priority (Windows
 * BELOW_NORMAL_PRIORITY_CLASS, POSIX nice +10). */
void ntse_i8_below_normal(void);

double ntse_i8_now_s(void);

#ifdef __cplusplus
}
#endif
#endif
