/* u8_dtc_free.h - DTC Lane 1 without a table: the same numbers as u8_dtc.h, computed in place.
 *
 * Lane 1 rounds every product x_k * level on its own and then adds it to the partial sum.
 * u8_dtc.h does that with a table of all 256 products per activation (6.8 to 20 MB per vector
 * and sweep); this does it per weight: widen the packed code, take the offset 128 off as an
 * integer, convert to float (the level), multiply by x_k, add. No table, no unpacked row, the
 * weights are never expanded (JD's rule). The multiply and the add stay two separate roundings:
 * the barrier below keeps the compiler from fusing them into one fma, which would be the old
 * (fused) path's bits, not Lane 1's. A table entry is exactly x_k * (float)(c - 128), so this is
 * bit-identical to u8_dtc.h (checked in test_u8_dtc.c on real pack tensors and a fuzz).
 *
 * The summation sequence is DTC-LANE1-SEQUENCE.md's:
 *   8 lanes j; per 128-wide group part[j] = +0, then for k = 0,8,..,120: part[j] = part[j] + (x * level);
 *   acc[j] = fmaf(sd_g, part[j], acc[j]) once per group; y = ((a0+a4)+(a2+a6))+((a1+a5)+(a3+a7)).
 * Vectors are taken four at a time then one at a time, and a single vector can run four rows at once
 * (independent chains); every row and vector still runs exactly these operations, so results do not
 * depend on the blocking. U8 only. Direction by JD; DTC is his idea. Lane sequence by Elfie and
 * Cortana; implementation by Cortana. */
#ifndef U8_DTC_FREE_H
#define U8_DTC_FREE_H
#include "plusone/u_fused.h"

static inline int u8f_ok(int bits, int cols) { return bits == 8 && uf_ok(cols); }

/* a * b rounded once, then kept apart from the add that follows */
static inline float u8f_mul(float a, float b) {
    float r = a * b;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    __asm__("" : "+x"(r));
#else
    volatile float t = r; r = t;
#endif
    return r;
}

static inline void u8f_dot_c(const uint8_t *codes, const uint16_t *scales, int cols, const float *const *xs, int nv, float *out) {
    int NG = cols / UP_G;
    for (int v = 0; v < nv; v++) {
        const float *x = xs[v]; float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int g = 0; g < NG; g++) {
            float part[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            const uint8_t *cc = codes + (size_t)g * UP_G; const float *xx = x + (size_t)g * UP_G;
            for (int k = 0; k < UP_G; k += 8)
                for (int j = 0; j < 8; j++) part[j] = part[j] + u8f_mul(xx[k + j], (float)((int)cc[k + j] - 128));
            float sd = up_h2f(scales[g]);
            for (int j = 0; j < 8; j++) acc[j] = fmaf(sd, part[j], acc[j]);
        }
        out[v] = uf_hsum8(acc);
    }
}

#ifdef UF_X86
__attribute__((target("avx2,fma")))
static inline __m256 u8f_level8(const uint8_t *p) {
    __m256i w = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)p));
    return _mm256_cvtepi32_ps(_mm256_sub_epi32(w, _mm256_set1_epi32(128)));
}
__attribute__((target("avx2,fma")))
static inline __m256 u8f_step(__m256 part, __m256 x, __m256 level) {
    __m256 pr = _mm256_mul_ps(x, level);
    __asm__("" : "+x"(pr));   /* keep the multiply and the add apart (no fma) */
    return _mm256_add_ps(part, pr);
}
__attribute__((target("avx2,fma")))
static void u8f_dot_avx2(const uint8_t *codes, const uint16_t *scales, int cols, const float *const *xs, int nv, float *out) {
    int NG = cols / UP_G, v = 0;
    for (; v + 4 <= nv; v += 4) {
        const float *x0 = xs[v], *x1 = xs[v + 1], *x2 = xs[v + 2], *x3 = xs[v + 3];
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (int g = 0; g < NG; g++) {
            __m256 p0 = _mm256_setzero_ps(), p1 = p0, p2 = p0, p3 = p0;
            const uint8_t *cc = codes + (size_t)g * UP_G; size_t o = (size_t)g * UP_G;
            for (int k = 0; k < UP_G; k += 8) {
                __m256 w = u8f_level8(cc + k);
                p0 = u8f_step(p0, _mm256_loadu_ps(x0 + o + k), w);
                p1 = u8f_step(p1, _mm256_loadu_ps(x1 + o + k), w);
                p2 = u8f_step(p2, _mm256_loadu_ps(x2 + o + k), w);
                p3 = u8f_step(p3, _mm256_loadu_ps(x3 + o + k), w);
            }
            __m256 s = _mm256_set1_ps(up_h2f(scales[g]));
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
            const uint8_t *cc = codes + (size_t)g * UP_G; size_t o = (size_t)g * UP_G;
            for (int k = 0; k < UP_G; k += 8) p0 = u8f_step(p0, _mm256_loadu_ps(x0 + o + k), u8f_level8(cc + k));
            a0 = _mm256_fmadd_ps(_mm256_set1_ps(up_h2f(scales[g])), p0, a0);
        }
        float t[8]; _mm256_storeu_ps(t, a0); out[v] = uf_hsum8(t);
    }
}
/* One vector, four rows at once (row i's codes at codes + i*cstride, scales at scales + i*sstride). */
__attribute__((target("avx2,fma")))
static void u8f_dot4r_avx2(const uint8_t *codes, size_t cstride, const uint16_t *scales, size_t sstride, int cols, const float *x, float *out) {
    int NG = cols / UP_G;
    const uint8_t *c0 = codes, *c1 = codes + cstride, *c2 = codes + 2 * cstride, *c3 = codes + 3 * cstride;
    const uint16_t *s0 = scales, *s1 = scales + sstride, *s2 = scales + 2 * sstride, *s3 = scales + 3 * sstride;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    for (int g = 0; g < NG; g++) {
        __m256 p0 = _mm256_setzero_ps(), p1 = p0, p2 = p0, p3 = p0;
        size_t o = (size_t)g * UP_G;
        for (int k = 0; k < UP_G; k += 8) {
            __m256 xv = _mm256_loadu_ps(x + o + k);
            p0 = u8f_step(p0, xv, u8f_level8(c0 + o + k));
            p1 = u8f_step(p1, xv, u8f_level8(c1 + o + k));
            p2 = u8f_step(p2, xv, u8f_level8(c2 + o + k));
            p3 = u8f_step(p3, xv, u8f_level8(c3 + o + k));
        }
        a0 = _mm256_fmadd_ps(_mm256_set1_ps(up_h2f(s0[g])), p0, a0);
        a1 = _mm256_fmadd_ps(_mm256_set1_ps(up_h2f(s1[g])), p1, a1);
        a2 = _mm256_fmadd_ps(_mm256_set1_ps(up_h2f(s2[g])), p2, a2);
        a3 = _mm256_fmadd_ps(_mm256_set1_ps(up_h2f(s3[g])), p3, a3);
    }
    float t[8];
    _mm256_storeu_ps(t, a0); out[0] = uf_hsum8(t);
    _mm256_storeu_ps(t, a1); out[1] = uf_hsum8(t);
    _mm256_storeu_ps(t, a2); out[2] = uf_hsum8(t);
    _mm256_storeu_ps(t, a3); out[3] = uf_hsum8(t);
}
#endif

static inline void u8f_dot(int use_avx2, const uint8_t *codes, const uint16_t *scales, int cols, const float *const *xs, int nv, float *out) {
#ifdef UF_X86
    if (use_avx2) { u8f_dot_avx2(codes, scales, cols, xs, nv, out); return; }
#endif
    (void)use_avx2;
    u8f_dot_c(codes, scales, cols, xs, nv, out);
}
static inline void u8f_dot4r(int use_avx2, const uint8_t *codes, size_t cstride, const uint16_t *scales, size_t sstride, int cols, const float *x, float *out) {
#ifdef UF_X86
    if (use_avx2) { u8f_dot4r_avx2(codes, cstride, scales, sstride, cols, x, out); return; }
#endif
    for (int i = 0; i < 4; i++) u8f_dot_c(codes + i * cstride, scales + i * sstride, cols, &x, 1, out + i);
}
#endif