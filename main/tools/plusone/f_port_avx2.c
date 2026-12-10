/* f_port_avx2.c - AVX2 form of the portable fixed-point family.
 * Build with -mavx2 (this TU only). Without __AVX2__ it compiles to stubs
 * so the family always links. Crew F.
 *
 * The group kernel mirrors Crew C's AVX-512 kernel at half width: counts
 * and activations are int32 lanes; _mm256_mul_epi32 yields exact 64-bit
 * products of the EVEN lanes, a srli_epi64 copy brings the ODD lanes into
 * the even positions for a second mul_epi32; both product vectors
 * accumulate in int64 lanes and reduce horizontally in a fixed order.
 * Every product satisfies |h * xq| <= 9999 * 2^31 < 2^45, so products are
 * exact, and integer addition is associative: inside the envelope the
 * result is BIT-IDENTICAL to the scalar form.
 *
 * UDEC12 groups consume Crew C's AVX2 shuffle unpacker (x12_unpack_avx2,
 * available in this TU because __AVX2__ is defined); the unpacked int16
 * tile is widened to int32 with cvtepi16_epi32. UDEC8/16 groups stage
 * counts into an int32 hv[] exactly as Crew C's SIMD lane does. */
#include "f_port.h"

#ifdef __AVX2__
#include <immintrin.h>

int f_avx2_compiled(void) { return 1; }

static inline int64_t f_group_avx2(const int32_t *hv, const int32_t *xq, int n) {
    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
    int k = 0;
    for (; k + 8 <= n; k += 8) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(hv + k));
        __m256i b = _mm256_loadu_si256((const __m256i *)(xq + k));
        acc0 = _mm256_add_epi64(acc0, _mm256_mul_epi32(a, b));
        acc1 = _mm256_add_epi64(acc1, _mm256_mul_epi32(_mm256_srli_epi64(a, 32), _mm256_srli_epi64(b, 32)));
    }
    __m256i s = _mm256_add_epi64(acc0, acc1);
    int64_t lane[4];
    _mm256_storeu_si256((__m256i *)lane, s);
    int64_t ia = (lane[0] + lane[1]) + (lane[2] + lane[3]);
    for (; k < n; k++) ia += (int64_t)hv[k] * (int64_t)xq[k];
    return ia;
}

int f_fixp_gemv_avx2(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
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
                x12_unpack_avx2(gp, n, tile, hmax);
                for (int k = 0; k + 8 <= n; k += 8)
                    _mm256_storeu_si256((__m256i *)(hv + k), _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(tile + k))));
                for (int k = (n & ~7); k < n; k++) hv[k] = tile[k];
            } else if (bits == 8) {
                for (int k = 0; k < n; k++) hv[k] = (int)gp[k] - hmax;
            } else {
                for (int k = 0; k < n; k++) hv[k] = (int)((unsigned)gp[2 * k] | ((unsigned)gp[2 * k + 1] << 8)) - hmax;
            }
            int64_t ia = f_group_avx2(hv, xg, n);
            double gs = rs[g] ? (double)up_h2f(rs[g]) / (double)step : 0.0;
            acc += (double)ia * gs * inv;
        }
        y[r] = (float)acc;
    }
    return CB_OK;
}

void f_x12_unpack_avx2_impl(const uint8_t *gp, int n, int16_t *tile, int hmax) {
    x12_unpack_avx2(gp, n, tile, hmax);
}

#else /* !__AVX2__ */
int f_avx2_compiled(void) { return 0; }
int f_fixp_gemv_avx2(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
                     const int32_t *xq, int shift, float *y) {
    (void)codes; (void)scales; (void)rows; (void)cols; (void)bits; (void)xq; (void)shift; (void)y;
    return F_ERR_ISA;
}
void f_x12_unpack_avx2_impl(const uint8_t *gp, int n, int16_t *tile, int hmax) {
    (void)gp; (void)n; (void)tile; (void)hmax;
}
#endif
