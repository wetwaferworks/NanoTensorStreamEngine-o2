/* u8_dtc.h - Dense Tensor Compute, Lane 1 (the full table), for U8 pack rows.
 *
 * Per activation vector, once per sweep: TF[k][c] = x_k * (float)(c - 128) for every
 * code c in 0..255 (one rounding, a plain multiply). Per row, the inner loop has no
 * multiply: each weight is one table lookup, TF[k][code(r, k)], added into a partial sum.
 *
 * The summation sequence (pinned; DTC-LANE1-SEQUENCE.md; the GPU must repeat it):
 *   for each row and each vector, 8 lanes j = 0..7, accumulators acc[j] = +0;
 *   for each 128-wide group g = 0..NG-1 in order:
 *     part[j] = +0;
 *     for k = 0, 8, ..., 120 in order:  part[j] = part[j] + TF[g*128 + k + j][code]   (round-to-nearest add)
 *     acc[j] = fmaf(sd_g, part[j], acc[j])        (sd_g = up_h2f(scale), one fused multiply-add)
 *   y = ((acc0 + acc4) + (acc2 + acc6)) + ((acc1 + acc5) + (acc3 + acc7))
 * That is uf_dot's structure with fmaf(q, x, part) replaced by part + TF[k][c]; the table
 * entry is the product already rounded, so the result differs from uf_dot in the last bits.
 *
 * Several vectors share one pass over the codes (up to U8T_NV per pass); each vector's
 * operations are exactly the single-vector ones, so batched output equals single output
 * bit for bit. The AVX2 path (8-wide gathers) and the portable path give the same bits.
 * U8 only. Callers check u8t_ok. Pure C; AVX2 chosen at run time.
 * Direction by JD. DTC is JD's idea; the lanes and parity harness are Elfie's
 * (plusone/u_dtc_sgn.c). Engine implementation by Cortana. */
#ifndef U8_DTC_H
#define U8_DTC_H
#include "plusone/u_fused.h"
#define U8T_NV 8
#define U8T_ENT 256

static inline int u8t_ok(int bits, int cols) { return bits == 8 && uf_ok(cols); }
static inline size_t u8t_floats(int cols) { return (size_t)cols * U8T_ENT; }

/* TF for activations k0..k1-1 of x into T (T holds cols * 256 floats). */
static inline void u8t_build(const float *x, int k0, int k1, float *T) {
    for (int k = k0; k < k1; k++) {
        float xk = x[k]; float *t = T + (size_t)k * U8T_ENT;
        for (int c = 0; c < U8T_ENT; c++) t[c] = xk * (float)(c - 128);
    }
}

static inline void u8t_row_c(const uint8_t *codes, const uint16_t *scales, int cols, const float *const *T, int nv, float *out) {
    int NG = cols / UP_G;
    for (int v = 0; v < nv; v++) {
        const float *tv = T[v]; float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int g = 0; g < NG; g++) {
            float part[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            const uint8_t *cc = codes + (size_t)g * UP_G; const float *tg = tv + (size_t)g * UP_G * U8T_ENT;
            for (int k = 0; k < UP_G; k += 8)
                for (int j = 0; j < 8; j++) part[j] = part[j] + tg[(size_t)(k + j) * U8T_ENT + cc[k + j]];
            float sd = up_h2f(scales[g]);
            for (int j = 0; j < 8; j++) acc[j] = fmaf(sd, part[j], acc[j]);
        }
        out[v] = uf_hsum8(acc);
    }
}

#ifdef UF_X86
__attribute__((target("avx2,fma")))
static void u8t_row_avx2(const uint8_t *codes, const uint16_t *scales, int cols, const float *const *T, int nv, float *out) {
    int NG = cols / UP_G;
    const __m256i lane = _mm256_setr_epi32(0, 256, 512, 768, 1024, 1280, 1536, 1792);
    for (int v0 = 0; v0 < nv; v0 += 4) {
        int n = nv - v0 < 4 ? nv - v0 : 4;
        __m256 a[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
        for (int g = 0; g < NG; g++) {
            __m256 p[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
            const uint8_t *cc = codes + (size_t)g * UP_G; size_t tb = (size_t)g * UP_G * U8T_ENT;
            for (int k = 0; k < UP_G; k += 8) {
                __m256i idx = _mm256_add_epi32(lane, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(cc + k))));
                size_t o = tb + (size_t)k * U8T_ENT;
                for (int v = 0; v < n; v++) p[v] = _mm256_add_ps(p[v], _mm256_i32gather_ps(T[v0 + v] + o, idx, 4));
            }
            __m256 s = _mm256_set1_ps(up_h2f(scales[g]));
            for (int v = 0; v < n; v++) a[v] = _mm256_fmadd_ps(s, p[v], a[v]);
        }
        float t[8];
        for (int v = 0; v < n; v++) { _mm256_storeu_ps(t, a[v]); out[v0 + v] = uf_hsum8(t); }
    }
}
#endif

/* out[v] = row . x_v for v < nv, from the vectors' tables T[v]. */
static inline void u8t_row(int use_avx2, const uint8_t *codes, const uint16_t *scales, int cols, const float *const *T, int nv, float *out) {
#ifdef UF_X86
    if (use_avx2) { u8t_row_avx2(codes, scales, cols, T, nv, out); return; }
#endif
    (void)use_avx2;
    u8t_row_c(codes, scales, cols, T, nv, out);
}
#endif