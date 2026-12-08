/* u_fused.h - fused dot products straight from NTSE U-pack rows (U4, U6, U8).
 *
 * dot(row, x) = sum over groups g of scale_g * sum_k (code_k - off) * x_k
 *
 * In exact arithmetic this equals decoding the row to fp32 and then taking
 * the dot product, which is what up_decode_row + a plain dot do. The float
 * rounding order differs, so results can differ in the last bits; callers
 * measure that against the original path.
 *
 * Summation order is fixed per row: 8 lanes, fused multiply-add, one scale
 * per 128-wide group, and a fixed final reduction. It never depends on the
 * thread count, and the AVX2 path and the portable C path give the same bits.
 * Pure C; the AVX2 path is chosen at run time when the CPU has AVX2 and FMA.
 * Rows must be a whole number of 128-wide groups (callers check uf_ok). */
#ifndef U_FUSED_H
#define U_FUSED_H
#include <stdint.h>
#include <math.h>
#include "u_pack.h"
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define UF_X86 1
#endif

static inline int uf_ok(int cols) { return cols > 0 && cols % UP_G == 0; }
/* The unpack below is exact only for 4, 6 and 8 bits: wider codes do not fit int8_t and would wrap.
 * Callers that take the width from a pack header check this before using the fused path. */
static inline int uf_bits_ok(int b) { return b == 4 || b == 6 || b == 8; }

/* Unpack one row to centered int8 codes (code - 2^(b-1)) and fp32 group scales. */
static inline void uf_unpack_row(const uint8_t *codes, const uint16_t *scales, int cols, int b, int8_t *q, float *sd) {
    int NG = cols / UP_G, off = up_off(b), GB = up_gbytes(b);
    for (int g = 0; g < NG; g++) {
        sd[g] = up_h2f(scales[g]);
        const uint8_t *gp = codes + (size_t)g * GB; int8_t *qq = q + (size_t)g * UP_G;
        if (b == 8) {
            for (int k = 0; k < UP_G; k++) qq[k] = (int8_t)((int)gp[k] - off);
        } else if (b == 4) {
            for (int k = 0; k < UP_G; k += 2) { unsigned v = gp[k >> 1]; qq[k] = (int8_t)((int)(v & 15u) - off); qq[k + 1] = (int8_t)((int)(v >> 4) - off); }
        } else if (b == 6) {
            for (int k = 0; k < UP_G; k += 4) {
                const uint8_t *p = gp + (k >> 2) * 3; uint32_t w = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
                qq[k] = (int8_t)((int)(w & 63u) - off); qq[k + 1] = (int8_t)((int)((w >> 6) & 63u) - off);
                qq[k + 2] = (int8_t)((int)((w >> 12) & 63u) - off); qq[k + 3] = (int8_t)((int)((w >> 18) & 63u) - off);
            }
        } else {
            for (int k = 0; k < UP_G; k++) qq[k] = (int8_t)((int)up_get(b, gp, k) - off);
        }
    }
}

static inline float uf_hsum8(const float a[8]) { return ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7])); }

/* Portable reference: out[v] = dot(row, xs[v]) for v < nv. */
static inline void uf_dot_c(const int8_t *q, const float *sd, int cols, const float *const *xs, int nv, float *out) {
    int NG = cols / UP_G;
    for (int v = 0; v < nv; v++) {
        const float *x = xs[v]; float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int g = 0; g < NG; g++) {
            float part[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            const int8_t *qq = q + (size_t)g * UP_G; const float *xx = x + (size_t)g * UP_G;
            for (int k = 0; k < UP_G; k += 8)
                for (int j = 0; j < 8; j++) part[j] = fmaf((float)qq[k + j], xx[k + j], part[j]);
            for (int j = 0; j < 8; j++) acc[j] = fmaf(sd[g], part[j], acc[j]);
        }
        out[v] = uf_hsum8(acc);
    }
}

#ifdef UF_X86
__attribute__((target("avx2,fma")))
static void uf_dot_avx2(const int8_t *q, const float *sd, int cols, const float *const *xs, int nv, float *out) {
    int NG = cols / UP_G;
    int v = 0;
    for (; v + 4 <= nv; v += 4) {
        const float *x0 = xs[v], *x1 = xs[v + 1], *x2 = xs[v + 2], *x3 = xs[v + 3];
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (int g = 0; g < NG; g++) {
            __m256 p0 = _mm256_setzero_ps(), p1 = p0, p2 = p0, p3 = p0;
            const int8_t *qq = q + (size_t)g * UP_G; size_t o = (size_t)g * UP_G;
            for (int k = 0; k < UP_G; k += 8) {
                __m256 w = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qq + k))));
                p0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x0 + o + k), p0);
                p1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x1 + o + k), p1);
                p2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x2 + o + k), p2);
                p3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x3 + o + k), p3);
            }
            __m256 s = _mm256_set1_ps(sd[g]);
            a0 = _mm256_fmadd_ps(s, p0, a0); a1 = _mm256_fmadd_ps(s, p1, a1);
            a2 = _mm256_fmadd_ps(s, p2, a2); a3 = _mm256_fmadd_ps(s, p3, a3);
        }
        float t[8];
        _mm256_storeu_ps(t, a0); out[v] = uf_hsum8(t);
        _mm256_storeu_ps(t, a1); out[v + 1] = uf_hsum8(t);
        _mm256_storeu_ps(t, a2); out[v + 2] = uf_hsum8(t);
        _mm256_storeu_ps(t, a3); out[v + 3] = uf_hsum8(t);
    }
    for (; v < nv; v++) {
        const float *x0 = xs[v];
        __m256 a0 = _mm256_setzero_ps();
        for (int g = 0; g < NG; g++) {
            __m256 p0 = _mm256_setzero_ps();
            const int8_t *qq = q + (size_t)g * UP_G; size_t o = (size_t)g * UP_G;
            for (int k = 0; k < UP_G; k += 8) {
                __m256 w = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qq + k))));
                p0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x0 + o + k), p0);
            }
            a0 = _mm256_fmadd_ps(_mm256_set1_ps(sd[g]), p0, a0);
        }
        float t[8]; _mm256_storeu_ps(t, a0); out[v] = uf_hsum8(t);
    }
}
#endif

/* 1 = AVX2+FMA kernel, 0 = portable C. Both give the same bits. */
static inline int uf_have_avx2(void) {
#ifdef UF_X86
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return 0;
#endif
}
static inline void uf_dot(int use_avx2, const int8_t *q, const float *sd, int cols, const float *const *xs, int nv, float *out) {
#ifdef UF_X86
    if (use_avx2) { uf_dot_avx2(q, sd, cols, xs, nv, out); return; }
#endif
    (void)use_avx2;
    uf_dot_c(q, sd, cols, xs, nv, out);
}
#endif
