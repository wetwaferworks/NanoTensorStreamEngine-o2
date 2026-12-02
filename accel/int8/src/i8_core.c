/* i8_core.c - certificate, pure-C reference, lane dispatch, hashing.
 * Direction: JD. Implemented by Cortana. Zero mutexes: each worker
 * thread writes only its own output rows and is joined before return.
 */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "i8_internal.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#include <pthread.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#endif

/* ---------------- platform ---------------- */

void *i8_dl_open(const char *name)
{
#ifdef _WIN32
    return (void *)LoadLibraryA(name);
#else
    return dlopen(name, RTLD_NOW | RTLD_LOCAL);
#endif
}

void *i8_dl_sym(void *lib, const char *name)
{
    if (!lib) return NULL;
#ifdef _WIN32
    FARPROC p = GetProcAddress((HMODULE)lib, name);
    void *v;
    memcpy(&v, &p, sizeof v);
    return v;
#else
    return dlsym(lib, name);
#endif
}

void i8_dl_close(void *lib)
{
    if (!lib) return;
#ifdef _WIN32
    FreeLibrary((HMODULE)lib);
#else
    dlclose(lib);
#endif
}

void ntse_i8_below_normal(void)
{
#ifdef _WIN32
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
#else
    if (getpriority(PRIO_PROCESS, 0) < 10) setpriority(PRIO_PROCESS, 0, 10);
#endif
}

double ntse_i8_now_s(void)
{
#ifdef _WIN32
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)f.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
#endif
}

/* ---------------- certificate ---------------- */

int ntse_i8_absmax(const int8_t *v, size_t n)
{
    int mx = 0;
    for (size_t i = 0; i < n; i++) {
        int a = v[i] < 0 ? -(int)v[i] : (int)v[i];
        if (a > mx) mx = a;
    }
    return mx;
}

int ntse_i8_certify(int amax, int bmax, int64_t K, int64_t chunk_cap,
                    ntse_i8_cert *c)
{
    ntse_i8_cert t;
    memset(&t, 0, sizeof t);
    t.amax = amax; t.bmax = bmax; t.K = K;
    if (amax < 0 || amax > 128 || bmax < 0 || bmax > 128 || K < 0) {
        snprintf(t.why, sizeof t.why, "bad bounds amax=%d bmax=%d K=%lld",
                 amax, bmax, (long long)K);
        if (c) *c = t;
        return NTSE_I8_E_ARG;
    }
    int64_t p = (int64_t)amax * bmax;
    /* L: products whose sum an int32 holds exactly. p = 0 -> all zero. */
    t.chunk = p ? (int64_t)INT32_MAX / p : (int64_t)INT32_MAX;
    if (chunk_cap > 0 && chunk_cap < t.chunk) t.chunk = chunk_cap;
    t.kmax_total = p ? INT64_MAX / p : INT64_MAX;
    if (K > t.kmax_total) {
        snprintf(t.why, sizeof t.why,
                 "K=%lld exceeds int64 total certificate %lld for |a|<=%d |b|<=%d",
                 (long long)K, (long long)t.kmax_total, amax, bmax);
        if (c) *c = t;
        return NTSE_I8_E_CERT;
    }
    if (t.chunk < 1) {
        snprintf(t.why, sizeof t.why, "chunk length < 1");
        if (c) *c = t;
        return NTSE_I8_E_CERT;
    }
    t.ok = 1;
    if (c) *c = t;
    return NTSE_I8_OK;
}

static void cert_arg(ntse_i8_cert *c)
{
    if (!c) return;
    memset(c, 0, sizeof *c);
    snprintf(c->why, sizeof c->why, "invalid arguments");
}

static int scan_certify(const int8_t *A, const int8_t *B, int M, int N,
                        int64_t K, int64_t chunk_cap, ntse_i8_cert *c)
{
    if (c) memset(c, 0, sizeof *c);
    if (!A || !B || M < 0 || N < 0 || K < 0) {
        cert_arg(c);
        return NTSE_I8_E_ARG;
    }
    int am = ntse_i8_absmax(A, (size_t)M * (size_t)K);
    int bm = ntse_i8_absmax(B, (size_t)N * (size_t)K);
    return ntse_i8_certify(am, bm, K, chunk_cap, c);
}

/* ---------------- pure-C reference ---------------- */

/* One exact dot product in certified int32 chunks of `chunk`
 * products, each chunk promoted into the int64 total. */
static int64_t dot_chunked(const int8_t *a, const int8_t *b, int64_t K,
                           int64_t chunk)
{
    int64_t tot = 0;
    for (int64_t k0 = 0; k0 < K; k0 += chunk) {
        int64_t k1 = K - k0 < chunk ? K : k0 + chunk;
        int32_t acc = 0;
        for (int64_t k = k0; k < k1; k++)
            acc += (int32_t)a[k] * (int32_t)b[k];
        tot += acc;
    }
    return tot;
}

/* ---- SIMD kernels (the "fast" path, on by default; NTSE_I8_FAST=0
 * turns it off). Same certificate: the vector accumulator is flushed
 * into int64 after at most `chunk` products in total, so each of its
 * int32 lanes holds fewer than `chunk` products. madd_epi16 multiplies
 * sign-extended int16 pairs into int32 and adds neighbours: no
 * saturation (unlike maddubs), so every partial is exact. ---- */
#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
#define I8_X86 1
#include <immintrin.h>

/* 4 dot products of a against b[0..3] over [0, n) */
__attribute__((target("avx2")))
static void dot4_avx2(const int8_t *a, const int8_t *const b[4], int64_t n,
                      int64_t chunk, int64_t out[4])
{
    int64_t step = chunk >= 32 ? (chunk / 32) * 32 : 0;
    int64_t t[4] = { 0, 0, 0, 0 };
    int64_t k = 0;
    while (k < n) {
        int64_t e = step ? (n - k < step ? n : k + step) : (n - k < chunk ? n : k + chunk);
        int64_t ev = step ? k + ((e - k) / 32) * 32 : k;
        __m256i acc[4];
        for (int j = 0; j < 4; j++) acc[j] = _mm256_setzero_si256();
        for (; k < ev; k += 32) {
            __m256i a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(a + k)));
            __m256i a1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(a + k + 16)));
            for (int j = 0; j < 4; j++) {
                __m256i b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(b[j] + k)));
                __m256i b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(b[j] + k + 16)));
                acc[j] = _mm256_add_epi32(acc[j], _mm256_add_epi32(_mm256_madd_epi16(a0, b0),
                                                                   _mm256_madd_epi16(a1, b1)));
            }
        }
        int32_t tail[4] = { 0, 0, 0, 0 };
        for (; k < e; k++)
            for (int j = 0; j < 4; j++) tail[j] += (int32_t)a[k] * (int32_t)b[j][k];
        for (int j = 0; j < 4; j++) {
            int32_t l[8];
            _mm256_storeu_si256((__m256i *)l, acc[j]);
            t[j] += (int64_t)l[0] + l[1] + l[2] + l[3] + l[4] + l[5] + l[6] + l[7] + tail[j];
        }
    }
    for (int j = 0; j < 4; j++) out[j] = t[j];
}

/* AVX-VNNI (Alder Lake and newer): vpdpbusd multiplies unsigned bytes
 * by signed bytes, 4 per int32 lane, without saturation. Signed a is
 * biased to u = a + 128 (a XOR 0x80), so
 *     sum(a*b) = sum(u*b) - 128 * sum(b),
 * with sum(b) from a second vpdpbusd against bytes of 1.
 * Bound for the biased operand: |u*b| <= 255*128 = 32,640, and each
 * lane gets 4 products per 32 bytes, so flushing every 524,288 bytes
 * (or the certificate chunk if shorter) keeps a lane at most
 * 65,536 * 32,640 = 2,139,095,040 < 2^31 - 1. */
static int64_t vnni_cap(void);

/* bsum: exact sum(b_j) over [0, n) when the caller has it (GEMM columns
 * are reused by every row, so they are summed once per call); NULL:
 * the kernel sums b with a second vpdpbusd against bytes of 1. Either
 * way every product, tails included, is taken biased, and 128*sum(b)
 * is subtracted once in int64 at the end. */
__attribute__((target("avx2,avxvnni")))
static void dot4_vnni(const int8_t *a, const int8_t *const b[4], int64_t n,
                      int64_t chunk, int64_t out[4], const int64_t *bsum)
{
    int64_t cap = vnni_cap();
    int64_t c = chunk < cap ? chunk : cap;
    int64_t step = c >= 32 ? (c / 32) * 32 : 0;
    int64_t t[4] = { 0, 0, 0, 0 }, sbt[4] = { 0, 0, 0, 0 };
    const __m256i bias = _mm256_set1_epi8((char)0x80), ones = _mm256_set1_epi8(1);
    int64_t k = 0;
    while (k < n) {
        int64_t e = step ? (n - k < step ? n : k + step) : (n - k < c ? n : k + c);
        int64_t ev = step ? k + ((e - k) / 32) * 32 : k;
        __m256i acc[4], sb[4];
        for (int j = 0; j < 4; j++) { acc[j] = _mm256_setzero_si256(); sb[j] = _mm256_setzero_si256(); }
        if (bsum)
            for (; k < ev; k += 32) {
                __m256i u = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(a + k)), bias);
                for (int j = 0; j < 4; j++)
                    acc[j] = _mm256_dpbusd_avx_epi32(acc[j], u, _mm256_loadu_si256((const __m256i *)(b[j] + k)));
            }
        else
            for (; k < ev; k += 32) {
                __m256i u = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(a + k)), bias);
                for (int j = 0; j < 4; j++) {
                    __m256i bv = _mm256_loadu_si256((const __m256i *)(b[j] + k));
                    acc[j] = _mm256_dpbusd_avx_epi32(acc[j], u, bv);
                    sb[j] = _mm256_dpbusd_avx_epi32(sb[j], ones, bv);
                }
            }
        int32_t tail[4] = { 0, 0, 0, 0 }, tsb[4] = { 0, 0, 0, 0 };
        for (; k < e; k++)
            for (int j = 0; j < 4; j++) {
                tail[j] += ((int32_t)a[k] + 128) * (int32_t)b[j][k];
                tsb[j] += b[j][k];
            }
        for (int j = 0; j < 4; j++) {
            int32_t l[8], m[8];
            _mm256_storeu_si256((__m256i *)l, acc[j]);
            _mm256_storeu_si256((__m256i *)m, sb[j]);
            for (int q = 0; q < 8; q++) { t[j] += l[q]; sbt[j] += m[q]; }
            t[j] += tail[j];
            sbt[j] += tsb[j];
        }
    }
    for (int j = 0; j < 4; j++) out[j] = t[j] - 128 * (bsum ? bsum[j] : sbt[j]);
}

/* 2 rows x 4 columns, AVX-VNNI, column sums supplied (GEMM path).
 * Six loads feed eight vpdpbusd per 32 bytes instead of five loads for
 * four. Same lane bound as dot4_vnni. */
__attribute__((target("avx2,avxvnni")))
static void dot2x4_vnni(const int8_t *a0, const int8_t *a1, const int8_t *const b[4],
                        int64_t n, int64_t chunk, int64_t out0[4], int64_t out1[4],
                        const int64_t *bsum)
{
    int64_t cap = vnni_cap();
    int64_t c = chunk < cap ? chunk : cap;
    int64_t step = c >= 32 ? (c / 32) * 32 : 0;
    int64_t t0[4] = { 0, 0, 0, 0 }, t1[4] = { 0, 0, 0, 0 };
    const __m256i bias = _mm256_set1_epi8((char)0x80);
    int64_t k = 0;
    while (k < n) {
        int64_t e = step ? (n - k < step ? n : k + step) : (n - k < c ? n : k + c);
        int64_t ev = step ? k + ((e - k) / 32) * 32 : k;
        __m256i p0 = _mm256_setzero_si256(), p1 = p0, p2 = p0, p3 = p0,
                q0 = p0, q1 = p0, q2 = p0, q3 = p0;
        for (; k < ev; k += 32) {
            __m256i u0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(a0 + k)), bias);
            __m256i u1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(a1 + k)), bias);
            __m256i b0 = _mm256_loadu_si256((const __m256i *)(b[0] + k));
            __m256i b1 = _mm256_loadu_si256((const __m256i *)(b[1] + k));
            __m256i b2 = _mm256_loadu_si256((const __m256i *)(b[2] + k));
            __m256i b3 = _mm256_loadu_si256((const __m256i *)(b[3] + k));
            p0 = _mm256_dpbusd_avx_epi32(p0, u0, b0); q0 = _mm256_dpbusd_avx_epi32(q0, u1, b0);
            p1 = _mm256_dpbusd_avx_epi32(p1, u0, b1); q1 = _mm256_dpbusd_avx_epi32(q1, u1, b1);
            p2 = _mm256_dpbusd_avx_epi32(p2, u0, b2); q2 = _mm256_dpbusd_avx_epi32(q2, u1, b2);
            p3 = _mm256_dpbusd_avx_epi32(p3, u0, b3); q3 = _mm256_dpbusd_avx_epi32(q3, u1, b3);
        }
        __m256i P[4] = { p0, p1, p2, p3 }, Q[4] = { q0, q1, q2, q3 };
        for (int j = 0; j < 4; j++) {
            int32_t l[8], m[8];
            _mm256_storeu_si256((__m256i *)l, P[j]);
            _mm256_storeu_si256((__m256i *)m, Q[j]);
            for (int z = 0; z < 8; z++) { t0[j] += l[z]; t1[j] += m[z]; }
        }
        int32_t r0[4] = { 0, 0, 0, 0 }, r1[4] = { 0, 0, 0, 0 };
        for (; k < e; k++)
            for (int j = 0; j < 4; j++) {
                r0[j] += ((int32_t)a0[k] + 128) * (int32_t)b[j][k];
                r1[j] += ((int32_t)a1[k] + 128) * (int32_t)b[j][k];
            }
        for (int j = 0; j < 4; j++) { t0[j] += r0[j]; t1[j] += r1[j]; }
    }
    for (int j = 0; j < 4; j++) { out0[j] = t0[j] - 128 * bsum[j]; out1[j] = t1[j] - 128 * bsum[j]; }
}

__attribute__((target("sse4.1")))
static void dot4_sse41(const int8_t *a, const int8_t *const b[4], int64_t n,
                       int64_t chunk, int64_t out[4])
{
    int64_t step = chunk >= 16 ? (chunk / 16) * 16 : 0;
    int64_t t[4] = { 0, 0, 0, 0 };
    int64_t k = 0;
    while (k < n) {
        int64_t e = step ? (n - k < step ? n : k + step) : (n - k < chunk ? n : k + chunk);
        int64_t ev = step ? k + ((e - k) / 16) * 16 : k;
        __m128i acc[4];
        for (int j = 0; j < 4; j++) acc[j] = _mm_setzero_si128();
        for (; k < ev; k += 16) {
            __m128i av = _mm_loadu_si128((const __m128i *)(a + k));
            __m128i a0 = _mm_cvtepi8_epi16(av), a1 = _mm_cvtepi8_epi16(_mm_srli_si128(av, 8));
            for (int j = 0; j < 4; j++) {
                __m128i bv = _mm_loadu_si128((const __m128i *)(b[j] + k));
                __m128i b0 = _mm_cvtepi8_epi16(bv), b1 = _mm_cvtepi8_epi16(_mm_srli_si128(bv, 8));
                acc[j] = _mm_add_epi32(acc[j], _mm_add_epi32(_mm_madd_epi16(a0, b0), _mm_madd_epi16(a1, b1)));
            }
        }
        int32_t tail[4] = { 0, 0, 0, 0 };
        for (; k < e; k++)
            for (int j = 0; j < 4; j++) tail[j] += (int32_t)a[k] * (int32_t)b[j][k];
        for (int j = 0; j < 4; j++) {
            int32_t l[4];
            _mm_storeu_si128((__m128i *)l, acc[j]);
            t[j] += (int64_t)l[0] + l[1] + l[2] + l[3] + tail[j];
        }
    }
    for (int j = 0; j < 4; j++) out[j] = t[j];
}
#endif

/* VNNI lane bound for the biased operand (see dot4_vnni). Test builds
 * can lift it with NTSE_I8_TEST_NOFLUSH so the negative control can
 * show this kernel going wrong too. */
static int64_t vnni_cap(void)
{
#ifdef NTSE_I8_TESTING
    const char *e = getenv("NTSE_I8_TEST_NOFLUSH");
    if (e && e[0] == '1') return INT64_MAX;
#endif
    return 524288;
}

/* 0 = plain C loop, 1 = SSE4.1, 2 = AVX2 madd, 3 = AVX-VNNI. Decided
 * once per call from the CPU and NTSE_I8_FAST (and the test override:
 * 2 forces SSE4.1, 3 forces AVX2 madd). */
static int g_fast_override = -1;
void ntse_i8_set_fast(int on) { g_fast_override = on; }

static int simd_level(void)
{
    int on = g_fast_override;
    if (on < 0) {
        const char *e = getenv("NTSE_I8_FAST");
        on = !(e && (e[0] == '0' || !strcmp(e, "off") || !strcmp(e, "OFF")));
    }
    if (!on) return 0;
#ifdef I8_X86
    __builtin_cpu_init();
    if (on == 2) return __builtin_cpu_supports("sse4.1") ? 1 : 0; /* test: force SSE4.1 */
    if (on == 3) return __builtin_cpu_supports("avx2") ? 2 : 0;   /* test: force AVX2 madd */
#if defined(__GNUC__) && (__GNUC__ >= 11) && !defined(__clang__)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("avxvnni")) return 3;
#elif defined(__clang__) && (__clang_major__ >= 12)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("avxvnni")) return 3;
#endif
    if (__builtin_cpu_supports("avx2")) return 2;
    if (__builtin_cpu_supports("sse4.1")) return 1;
#endif
    return 0;
}

const char *ntse_i8_cpu_kernel(void)
{
    int l = simd_level();
    return l == 3 ? "c-fast avx-vnni" : l == 2 ? "c-fast avx2" : l == 1 ? "c-fast sse4.1" : "c-plain";
}

typedef struct {
    const int8_t *A, *B;
    int64_t *Y;
    const int64_t *colsum; /* VNNI: exact sum of each B row, or NULL */
    int N, simd;
    int64_t K, chunk;
    int r0, r1;
} ref_job;

static void ref_rows(const ref_job *j)
{
    int m = j->r0;
#ifdef I8_X86
    /* GEMV / N < 4: the dot is symmetric, so run 4 rows of A against
     * one column of B instead of repeating a column four times */
    if (j->simd && j->N < 4) {
        for (; m + 4 <= j->r1; m += 4)
            for (int n = 0; n < j->N; n++) {
                const int8_t *b[4];
                int64_t o[4];
                for (int q = 0; q < 4; q++) b[q] = j->A + (size_t)(m + q) * j->K;
                const int8_t *x = j->B + (size_t)n * j->K;
                if (j->simd == 3) dot4_vnni(x, b, j->K, j->chunk, o, NULL);
                else if (j->simd == 2) dot4_avx2(x, b, j->K, j->chunk, o);
                else dot4_sse41(x, b, j->K, j->chunk, o);
                for (int q = 0; q < 4; q++) j->Y[(size_t)(m + q) * j->N + n] = o[q];
            }
    }
#endif
#ifdef I8_X86
    /* GEMM with AVX-VNNI: rows in pairs, columns in fours */
    if (j->simd == 3 && j->colsum && j->N >= 4)
        for (; m + 2 <= j->r1; m += 2) {
            const int8_t *a0 = j->A + (size_t)m * j->K, *a1 = a0 + j->K;
            int64_t *y0 = j->Y + (size_t)m * j->N, *y1 = y0 + j->N;
            int n = 0;
            for (; n + 4 <= j->N; n += 4) {
                const int8_t *b[4];
                for (int q = 0; q < 4; q++) b[q] = j->B + (size_t)(n + q) * j->K;
                dot2x4_vnni(a0, a1, b, j->K, j->chunk, y0 + n, y1 + n, j->colsum + n);
            }
            for (; n < j->N; n++) {
                y0[n] = dot_chunked(a0, j->B + (size_t)n * j->K, j->K, j->chunk);
                y1[n] = dot_chunked(a1, j->B + (size_t)n * j->K, j->K, j->chunk);
            }
        }
#endif
    for (; m < j->r1; m++) {
        const int8_t *a = j->A + (size_t)m * j->K;
        int64_t *y = j->Y + (size_t)m * j->N;
        int n = 0;
#ifdef I8_X86
        if (j->simd)
            for (; n + 4 <= j->N; n += 4) {
                const int8_t *b[4];
                for (int q = 0; q < 4; q++) b[q] = j->B + (size_t)(n + q) * j->K;
                if (j->simd == 3) dot4_vnni(a, b, j->K, j->chunk, y + n, j->colsum ? j->colsum + n : NULL);
                else if (j->simd == 2) dot4_avx2(a, b, j->K, j->chunk, y + n);
                else dot4_sse41(a, b, j->K, j->chunk, y + n);
            }
        if (j->simd && n < j->N) {
            /* ragged columns: pad the group with a repeat of column n */
            const int8_t *b[4];
            int64_t o[4];
            for (int q = 0; q < 4; q++) b[q] = j->B + (size_t)(n + q < j->N ? n + q : n) * j->K;
            if (j->simd == 3) dot4_vnni(a, b, j->K, j->chunk, o, NULL);
            else if (j->simd == 2) dot4_avx2(a, b, j->K, j->chunk, o);
            else dot4_sse41(a, b, j->K, j->chunk, o);
            for (int q = 0; n + q < j->N; q++) y[n + q] = o[q];
            n = j->N;
        }
#endif
        for (; n < j->N; n++)
            y[n] = dot_chunked(a, j->B + (size_t)n * j->K, j->K, j->chunk);
    }
}

#ifdef _WIN32
static DWORD WINAPI ref_thread(LPVOID p) { ref_rows((const ref_job *)p); return 0; }
#else
static void *ref_thread(void *p) { ref_rows((const ref_job *)p); return NULL; }
#endif

#define I8_MAX_THREADS 64

static void ref_run(const int8_t *A, const int8_t *B, int64_t *Y, int M,
                    int N, int64_t K, int64_t chunk, int threads)
{
    if (threads < 1) threads = 1;
    if (threads > I8_MAX_THREADS) threads = I8_MAX_THREADS;
    if (threads > M) threads = M > 0 ? M : 1;
    ref_job jobs[I8_MAX_THREADS];
    int simd = simd_level();
    int64_t *colsum = NULL;
    if (simd == 3 && N >= 4 && M >= 2) {
        colsum = (int64_t *)malloc((size_t)N * sizeof *colsum);
        if (colsum)
            for (int n = 0; n < N; n++) {
                const int8_t *b = B + (size_t)n * K;
                int64_t sum = 0;
                for (int64_t k = 0; k < K; k++) sum += b[k];
                colsum[n] = sum;
            }
    }
    for (int t = 0; t < threads; t++) {
        jobs[t].simd = simd;
        jobs[t].colsum = colsum;
        jobs[t].A = A; jobs[t].B = B; jobs[t].Y = Y; jobs[t].N = N;
        jobs[t].K = K; jobs[t].chunk = chunk;
        jobs[t].r0 = (int)((int64_t)M * t / threads);
        jobs[t].r1 = (int)((int64_t)M * (t + 1) / threads);
    }
    if (threads == 1) { ref_rows(&jobs[0]); free(colsum); return; }
#ifdef _WIN32
    HANDLE h[I8_MAX_THREADS];
    for (int t = 1; t < threads; t++) {
        h[t] = CreateThread(NULL, 0, ref_thread, &jobs[t], 0, NULL);
        if (!h[t]) ref_rows(&jobs[t]); /* could not start: do it inline */
    }
    ref_rows(&jobs[0]);
    for (int t = 1; t < threads; t++)
        if (h[t]) { WaitForSingleObject(h[t], INFINITE); CloseHandle(h[t]); }
#else
    pthread_t th[I8_MAX_THREADS];
    int ok[I8_MAX_THREADS] = {0};
    for (int t = 1; t < threads; t++) {
        ok[t] = pthread_create(&th[t], NULL, ref_thread, &jobs[t]) == 0;
        if (!ok[t]) ref_rows(&jobs[t]);
    }
    ref_rows(&jobs[0]);
    for (int t = 1; t < threads; t++)
        if (ok[t]) pthread_join(th[t], NULL);
#endif
    free(colsum);
}

/* Test builds only (-DNTSE_I8_TESTING): NTSE_I8_TEST_NOFLUSH=1 drops
 * the certificate's flush so the suite can prove it detects a wrap.
 * Production builds have no such switch. */
static int64_t test_noflush(int64_t chunk, int64_t K)
{
#ifdef NTSE_I8_TESTING
    const char *e = getenv("NTSE_I8_TEST_NOFLUSH");
    if (e && e[0] == '1') return K + 64 > INT32_MAX ? INT32_MAX : K + 64;
#else
    (void)K;
#endif
    return chunk;
}

int ntse_i8_gemm_ref(const int8_t *A, const int8_t *B, int64_t *Y, int M,
                     int N, int64_t K, int threads, int64_t chunk_cap,
                     ntse_i8_cert *cert)
{
    ntse_i8_cert c;
    if (!Y) { cert_arg(&c); if (cert) *cert = c; return NTSE_I8_E_ARG; }
    int rc = scan_certify(A, B, M, N, K, chunk_cap, &c);
    c.chunk = test_noflush(c.chunk, K);
    if (cert) *cert = c;
    if (rc != NTSE_I8_OK) {
        if (c.why[0]) fprintf(stderr, "ntse_i8: refused: %s\n", c.why);
        return rc;
    }
    ref_run(A, B, Y, M, N, K, c.chunk, threads);
    return NTSE_I8_OK;
}

void ntse_i8_gemm_int32_unsafe(const int8_t *A, const int8_t *B, int32_t *Y,
                               int M, int N, int64_t K)
{
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            /* unsigned arithmetic = defined two's-complement wrap, the
             * same result dp4a gives past 2^31 - 1 */
            uint32_t acc = 0;
            const int8_t *a = A + (size_t)m * K, *b = B + (size_t)n * K;
            for (int64_t k = 0; k < K; k++)
                acc += (uint32_t)((int32_t)a[k] * (int32_t)b[k]);
            int32_t s;
            memcpy(&s, &acc, sizeof s);
            Y[(size_t)m * N + n] = s;
        }
}

void ntse_i8_gemm_naive64(const int8_t *A, const int8_t *B, int64_t *Y,
                          int M, int N, int64_t K)
{
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            int64_t acc = 0;
            const int8_t *a = A + (size_t)m * K, *b = B + (size_t)n * K;
            for (int64_t k = 0; k < K; k++) acc += (int64_t)a[k] * b[k];
            Y[(size_t)m * N + n] = acc;
        }
}

int32_t *i8_pack_words(const int8_t *src, int rows, int64_t K, int64_t K4)
{
    size_t bytes = (size_t)rows * (size_t)K4 * 4;
    int32_t *w = (int32_t *)calloc(bytes ? bytes / 4 : 1, 4);
    if (!w) return NULL;
    for (int r = 0; r < rows; r++)
        memcpy((char *)w + (size_t)r * K4 * 4, src + (size_t)r * K, (size_t)K);
    return w;
}

/* ---------------- contexts ---------------- */

struct ntse_i8_ctx {
    int lane;
    int threads;
    int software;
    int block;
    void *be;
    const i8_ops *ops;
    const char *path;
    char name[256];
};

static int env_off(void)
{
    const char *e = getenv("NTSE_I8_GPU");
    return e && (e[0] == '0' || !strcmp(e, "off") || !strcmp(e, "OFF"));
}

ntse_i8_ctx *ntse_i8_open(int lane, unsigned flags, int threads, char *why,
                          size_t wl)
{
    char tmp[256];
    if (!why) { why = tmp; wl = sizeof tmp; }
    why[0] = 0;
    ntse_i8_ctx *c = (ntse_i8_ctx *)calloc(1, sizeof *c);
    if (!c) return NULL;
    c->threads = threads > 0 ? threads : 1;
    c->path = "none";
    if (lane == NTSE_I8_LANE_AUTO && env_off()) {
        lane = NTSE_I8_LANE_CPU;
        snprintf(why, wl, "NTSE_I8_GPU=0: GPU lanes switched off");
    }
    char r1[256] = "", r2[256] = "";
    if (lane == NTSE_I8_LANE_AUTO || lane == NTSE_I8_LANE_CUDA) {
        c->be = i8_cuda_open(&c->ops, c->name, sizeof c->name, r1, sizeof r1);
        if (c->be) { c->lane = NTSE_I8_LANE_CUDA; return c; }
        if (lane == NTSE_I8_LANE_CUDA) {
            snprintf(why, wl, "cuda: %s", r1);
            free(c);
            return NULL;
        }
    }
    if (lane == NTSE_I8_LANE_AUTO || lane == NTSE_I8_LANE_VULKAN) {
        /* AUTO never picks a software Vulkan device: the CPU lane is
         * faster than emulating a GPU on the same CPU. */
        unsigned f = lane == NTSE_I8_LANE_AUTO ? (flags & ~NTSE_I8_F_ALLOW_SOFTWARE) : flags;
        c->be = i8_vk_open(&c->ops, f, c->name, sizeof c->name, &c->software,
                           r2, sizeof r2);
        if (c->be) { c->lane = NTSE_I8_LANE_VULKAN; return c; }
        if (lane == NTSE_I8_LANE_VULKAN) {
            snprintf(why, wl, "vulkan: %s", r2);
            free(c);
            return NULL;
        }
    }
    if (lane == NTSE_I8_LANE_AUTO && !why[0])
        snprintf(why, wl, "cpu fallback (cuda: %.100s; vulkan: %.100s)", r1, r2);
    if (lane != NTSE_I8_LANE_AUTO && lane != NTSE_I8_LANE_CPU) {
        snprintf(why, wl, "unknown lane %d", lane);
        free(c);
        return NULL;
    }
    c->lane = NTSE_I8_LANE_CPU;
    snprintf(c->name, sizeof c->name, "CPU reference, %d thread(s)", c->threads);
    return c;
}

void ntse_i8_close(ntse_i8_ctx *c)
{
    if (!c) return;
    if (c->be && c->ops) c->ops->destroy(c->be);
    free(c);
}

int ntse_i8_lane(const ntse_i8_ctx *c) { return c ? c->lane : 0; }
const char *ntse_i8_device(const ntse_i8_ctx *c) { return c ? c->name : ""; }
int ntse_i8_is_software(const ntse_i8_ctx *c) { return c ? c->software : 0; }
const char *ntse_i8_path(const ntse_i8_ctx *c) { return c ? c->path : ""; }
void ntse_i8_set_block(ntse_i8_ctx *c, int t) { if (c) c->block = t; }

int ntse_i8_gemm(ntse_i8_ctx *c, const int8_t *A, const int8_t *B,
                 int64_t *Y, int M, int N, int64_t K, int64_t chunk_cap,
                 ntse_i8_cert *cert)
{
    if (!c || !Y) { cert_arg(cert); return NTSE_I8_E_ARG; }
    if (c->lane == NTSE_I8_LANE_CPU) {
        c->path = ntse_i8_cpu_kernel();
        return ntse_i8_gemm_ref(A, B, Y, M, N, K, c->threads, chunk_cap, cert);
    }
    ntse_i8_cert ce;
    int rc = scan_certify(A, B, M, N, K, chunk_cap, &ce);
    if (cert) *cert = ce;
    if (rc != NTSE_I8_OK) {
        if (ce.why[0]) fprintf(stderr, "ntse_i8: refused: %s\n", ce.why);
        return rc;
    }
    if (M == 0 || N == 0) return NTSE_I8_OK;
    ce.chunk = test_noflush(ce.chunk, K);
    if (ce.chunk < 4) {
        /* a GPU word carries 4 products; below 4 only the C lane can
         * honour the certificate */
        c->path = "c-reference (chunk < 4)";
        ref_run(A, B, Y, M, N, K, ce.chunk, c->threads);
        return NTSE_I8_OK;
    }
    rc = c->ops->gemm(c->be, A, B, Y, M, N, K, ce.chunk, c->block, 1, NULL, &c->path);
    if (rc == NTSE_I8_E_NODEV || rc == NTSE_I8_E_MEM) {
        /* the GPU lane declined this size (index range, buffer limit or
         * free memory): the C path gives the identical answer */
        c->path = "c fallback (gpu declined size)";
        ref_run(A, B, Y, M, N, K, ce.chunk, c->threads);
        return NTSE_I8_OK;
    }
    return rc;
}

int ntse_i8_bench(ntse_i8_ctx *c, const int8_t *A, const int8_t *B,
                  int64_t *Y, int M, int N, int64_t K, int reps,
                  double *kernel_s, double *total_s)
{
    if (!c || !Y || reps < 1) return NTSE_I8_E_ARG;
    ntse_i8_cert ce;
    int rc = scan_certify(A, B, M, N, K, 0, &ce);
    if (rc != NTSE_I8_OK) return rc;
    if (M == 0 || N == 0) {
        if (kernel_s) *kernel_s = 0;
        if (total_s) *total_s = 0;
        return NTSE_I8_OK;
    }
    if (c->lane == NTSE_I8_LANE_CPU) {
        double t0 = ntse_i8_now_s();
        for (int r = 0; r < reps; r++) ref_run(A, B, Y, M, N, K, ce.chunk, c->threads);
        double t = (ntse_i8_now_s() - t0) / reps;
        c->path = ntse_i8_cpu_kernel();
        if (kernel_s) *kernel_s = t;
        if (total_s) *total_s = t;
        return NTSE_I8_OK;
    }
    double t0 = ntse_i8_now_s();
    rc = c->ops->gemm(c->be, A, B, Y, M, N, K, ce.chunk, c->block, 1, NULL, &c->path);
    if (total_s) *total_s = ntse_i8_now_s() - t0;
    if (rc != NTSE_I8_OK) return rc;
    return c->ops->gemm(c->be, A, B, Y, M, N, K, ce.chunk, c->block, reps,
                        kernel_s, &c->path);
}


int ntse_i8_fast_enabled(void)
{
    int on = g_fast_override;
    if (on < 0) {
        const char *e = getenv("NTSE_I8_FAST");
        on = !(e && (e[0] == '0' || !strcmp(e, "off") || !strcmp(e, "OFF")));
    }
    return on;
}
