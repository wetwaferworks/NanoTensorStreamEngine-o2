/* j_widen_avx512.c - AVX-512 fixed-point GEMV with IN-VECTOR widening.
 * Build with -mavx512f -mavx512dq -mavx512vbmi (this TU only). Without
 * those macros it compiles to stubs so the family always links. Crew J
 * (Second Integration and Release Hardening Directive section 6).
 *
 * RESEARCH PROTOTYPE. Nothing here is wired into any production call
 * site, and no figure measured with it is a promotion (directive s.9).
 *
 * The single controlled difference from Crew C's cb_fixp_gemv_simd (the
 * form behind f_fixp_gemv_avx512): how a group's counts are staged into
 * the int32 hv[] tile that cb_fixp_group_simd consumes.
 *   Crew C:  scalar loops at every width (tile[k] copy at 12 bits,
 *            byte gather at 8, u16 pair assembly at 16).
 *   Crew J:  _mm512_cvtepi16_epi32 / _mm512_cvtepu8_epi32 /
 *            _mm512_cvtepu16_epi32 widen 16 counts per instruction; the
 *            UDEC8/16 forms subtract hmax in-vector. Scalar tails only
 *            for n % 16. The unpack stage at 12 bits is Crew C's own
 *            x12_unpack_auto, unchanged, so widening is the ONLY
 *            variable. The dot kernel is Crew C's cb_fixp_group_simd,
 *            verbatim (static inline from u_cback.h).
 * Counts, products and sums are the same integers in the same order of
 * accumulation classes, so inside the envelope this form is
 * BIT-IDENTICAL to the scalar, AVX2 and AVX-512 forms; the shared
 * battery (f_port_test.c) judges it through f_fixp_gemv_form. */
#include "f_port.h"

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>

int f_avx512w_compiled(void) { return 1; }

/* UDEC12: widen the int16 count tile (counts already carry -hmax). */
static inline void j_stage12(const int16_t *tile, int32_t *hv, int n) {
    int k = 0;
    for (; k + 16 <= n; k += 16)
        _mm512_storeu_si512(hv + k, _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i *)(tile + k))));
    for (; k < n; k++) hv[k] = tile[k];
}

/* UDEC8: widen the raw code bytes, subtract hmax in-vector. */
static inline void j_stage8(const uint8_t *gp, int32_t *hv, int n, int hmax) {
    const __m512i hm = _mm512_set1_epi32(hmax);
    int k = 0;
    for (; k + 16 <= n; k += 16)
        _mm512_storeu_si512(hv + k, _mm512_sub_epi32(
            _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(gp + k))), hm));
    for (; k < n; k++) hv[k] = (int)gp[k] - hmax;
}

/* UDEC16: widen the little-endian u16 codes, subtract hmax in-vector. */
static inline void j_stage16(const uint8_t *gp, int32_t *hv, int n, int hmax) {
    const __m512i hm = _mm512_set1_epi32(hmax);
    int k = 0;
    for (; k + 16 <= n; k += 16)
        _mm512_storeu_si512(hv + k, _mm512_sub_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(gp + 2 * (size_t)k))), hm));
    for (; k < n; k++) hv[k] = (int)((unsigned)gp[2 * k] | ((unsigned)gp[2 * k + 1] << 8)) - hmax;
}

int f_fixp_gemv_avx512w(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
                        const int32_t *xq, int shift, float *y) {
    int NG = (cols + UP_G - 1) / UP_G, GB = ud_gbytes(bits);
    int hmax = ud_hmax(bits), step = ud_step(bits);
    if (hmax < 0) return CB_ERR_WIDTH;
    double inv = ldexp(1.0, -shift);
    int32_t hv[UP_G];
    int16_t tile[UP_G];
    for (int r = 0; r < rows; r++) {
        const uint8_t *rc = codes + (size_t)r * NG * GB;
        const uint16_t *rs = scales + (size_t)r * NG;
        double acc = 0;
        for (int g = 0; g < NG; g++) {
            const uint8_t *gp = rc + (size_t)g * GB;
            const int32_t *xg = xq + (size_t)g * UP_G;
            int n = g * UP_G + UP_G <= cols ? UP_G : cols - g * UP_G;
            if (bits == 12) {
                x12_unpack_auto(gp, n, tile, hmax);
                j_stage12(tile, hv, n);
            } else if (bits == 8) {
                j_stage8(gp, hv, n, hmax);
            } else {
                j_stage16(gp, hv, n, hmax);
            }
            int64_t ia = cb_fixp_group_simd(hv, xg, n);
            double gs = rs[g] ? (double)up_h2f(rs[g]) / (double)step : 0.0;
            acc += (double)ia * gs * inv;
        }
        y[r] = (float)acc;
    }
    return CB_OK;
}

#else /* !AVX512F/DQ */
int f_avx512w_compiled(void) { return 0; }
int f_fixp_gemv_avx512w(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
                        const int32_t *xq, int shift, float *y) {
    (void)codes; (void)scales; (void)rows; (void)cols; (void)bits; (void)xq; (void)shift; (void)y;
    return F_ERR_ISA;
}
#endif
