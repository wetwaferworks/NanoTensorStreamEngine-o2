/* u8_direct.h - the U8 dot product read straight from the packed codes (DTC indexing).
 *
 * The engine's fused path first unpacks each row into a scratch buffer of centred
 * int8 codes and fp32 group scales (uf_unpack_row), then runs uf_dot over that
 * buffer. This kernel indexes the packed codes in place instead: each 8-code load is
 * widened to 32 bits, has the offset (128) taken off as an integer, and is converted
 * to float, which is exactly the value uf_unpack_row would have stored. The group
 * scale is converted from fp16 with the same up_h2f. Every multiply-add then happens
 * in uf_dot's order (8 lanes, one product sum per 128-wide group, the scale folded in
 * with one fused multiply-add per group, the same final reduction, vectors in blocks
 * of four then one at a time), so the result is the same bits as
 * uf_unpack_row + uf_dot, on the AVX2 path and the portable path alike.
 *
 * What it saves: one pass over the row and the scratch buffer per row. It is not the
 * table form of Dense Tensor Compute: a table of products rounds each product before
 * it is added, so it cannot give uf_dot's bits (see the speed-up report).
 * U8 only (the seat width is U8). Callers check u8d_ok.
 * Direction by JD. DTC is JD's idea. Implementation by Cortana. */
#ifndef U8_DIRECT_H
#define U8_DIRECT_H
#include "plusone/u_fused.h"

static inline int u8d_ok(int bits, int cols) { return bits == 8 && uf_ok(cols); }

static inline void u8d_dot_c(const uint8_t *codes, const uint16_t *scales, int cols, const float *const *xs, int nv, float *out) {
    int NG = cols / UP_G, off = up_off(8);
    for (int v = 0; v < nv; v++) {
        const float *x = xs[v]; float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int g = 0; g < NG; g++) {
            float part[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            const uint8_t *cc = codes + (size_t)g * UP_G; const float *xx = x + (size_t)g * UP_G;
            for (int k = 0; k < UP_G; k += 8)
                for (int j = 0; j < 8; j++) part[j] = fmaf((float)((int)cc[k + j] - off), xx[k + j], part[j]);
            float sd = up_h2f(scales[g]);
            for (int j = 0; j < 8; j++) acc[j] = fmaf(sd, part[j], acc[j]);
        }
        out[v] = uf_hsum8(acc);
    }
}

#ifdef UF_X86
__attribute__((target("avx2,fma")))
static inline __m256 u8d_load8(const uint8_t *p) {
    __m256i w = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)p));
    return _mm256_cvtepi32_ps(_mm256_sub_epi32(w, _mm256_set1_epi32(128)));
}
__attribute__((target("avx2,fma")))
static void u8d_dot_avx2(const uint8_t *codes, const uint16_t *scales, int cols, const float *const *xs, int nv, float *out) {
    int NG = cols / UP_G;
    int v = 0;
    for (; v + 4 <= nv; v += 4) {
        const float *x0 = xs[v], *x1 = xs[v + 1], *x2 = xs[v + 2], *x3 = xs[v + 3];
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (int g = 0; g < NG; g++) {
            __m256 p0 = _mm256_setzero_ps(), p1 = p0, p2 = p0, p3 = p0;
            const uint8_t *cc = codes + (size_t)g * UP_G; size_t o = (size_t)g * UP_G;
            for (int k = 0; k < UP_G; k += 8) {
                __m256 w = u8d_load8(cc + k);
                p0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x0 + o + k), p0);
                p1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x1 + o + k), p1);
                p2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x2 + o + k), p2);
                p3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x3 + o + k), p3);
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
            for (int k = 0; k < UP_G; k += 8)
                p0 = _mm256_fmadd_ps(u8d_load8(cc + k), _mm256_loadu_ps(x0 + o + k), p0);
            a0 = _mm256_fmadd_ps(_mm256_set1_ps(up_h2f(scales[g])), p0, a0);
        }
        float t[8]; _mm256_storeu_ps(t, a0); out[v] = uf_hsum8(t);
    }
}
#endif

static inline void u8d_dot(int use_avx2, const uint8_t *codes, const uint16_t *scales, int cols, const float *const *xs, int nv, float *out) {
#ifdef UF_X86
    if (use_avx2) { u8d_dot_avx2(codes, scales, cols, xs, nv, out); return; }
#endif
    (void)use_avx2;
    u8d_dot_c(codes, scales, cols, xs, nv, out);
}
/* One vector, four rows at once. With one vector each row's sum is a single chain of
 * dependent multiply-adds, so the core waits on the multiply-add latency; four rows give
 * it four independent chains. Each row still runs exactly u8d_dot's operations in
 * u8d_dot's order, so every row's result is the same bits as a one-row call.
 * Row i's codes start at codes + i * cstride and its scales at scales + i * sstride. */
#ifdef UF_X86
__attribute__((target("avx2,fma")))
static void u8d_dot4r_avx2(const uint8_t *codes, size_t cstride, const uint16_t *scales, size_t sstride, int cols, const float *x, float *out) {
    int NG = cols / UP_G;
    const uint8_t *c0 = codes, *c1 = codes + cstride, *c2 = codes + 2 * cstride, *c3 = codes + 3 * cstride;
    const uint16_t *s0 = scales, *s1 = scales + sstride, *s2 = scales + 2 * sstride, *s3 = scales + 3 * sstride;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    for (int g = 0; g < NG; g++) {
        __m256 p0 = _mm256_setzero_ps(), p1 = p0, p2 = p0, p3 = p0;
        size_t o = (size_t)g * UP_G;
        for (int k = 0; k < UP_G; k += 8) {
            __m256 xv = _mm256_loadu_ps(x + o + k);
            p0 = _mm256_fmadd_ps(u8d_load8(c0 + o + k), xv, p0);
            p1 = _mm256_fmadd_ps(u8d_load8(c1 + o + k), xv, p1);
            p2 = _mm256_fmadd_ps(u8d_load8(c2 + o + k), xv, p2);
            p3 = _mm256_fmadd_ps(u8d_load8(c3 + o + k), xv, p3);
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
static inline void u8d_dot4r(int use_avx2, const uint8_t *codes, size_t cstride, const uint16_t *scales, size_t sstride, int cols, const float *x, float *out) {
#ifdef UF_X86
    if (use_avx2) { u8d_dot4r_avx2(codes, cstride, scales, sstride, cols, x, out); return; }
#endif
    for (int i = 0; i < 4; i++) u8d_dot(use_avx2, codes + i * cstride, scales + i * sstride, cols, &x, 1, out + i);
}
#endif
