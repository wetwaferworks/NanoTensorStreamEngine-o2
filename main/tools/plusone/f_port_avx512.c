/* f_port_avx512.c - AVX-512 form of the portable fixed-point family.
 * Build with -mavx512f -mavx512dq -mavx512vbmi (this TU only). Without
 * those macros it compiles to stubs so the family always links. Crew F.
 *
 * This form forwards to Crew C's own AVX-512 lane (cb_fixp_gemv_simd) and
 * VBMI unpacker (x12_unpack_avx512): the portability prototype does not
 * re-implement what Crew C already validated, it places that form behind
 * the same explicit-form interface as the scalar and AVX2 forms so one
 * battery judges all three. */
#include "f_port.h"

#if defined(__AVX512F__) && defined(__AVX512DQ__)
int f_avx512_compiled(void) { return 1; }
int f_fixp_gemv_avx512(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
                       const int32_t *xq, int shift, float *y) {
    return cb_fixp_gemv_simd(codes, scales, rows, cols, bits, xq, shift, y);
}
#else
int f_avx512_compiled(void) { return 0; }
int f_fixp_gemv_avx512(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
                       const int32_t *xq, int shift, float *y) {
    (void)codes; (void)scales; (void)rows; (void)cols; (void)bits; (void)xq; (void)shift; (void)y;
    return F_ERR_ISA;
}
#endif

#ifdef __AVX512VBMI__
int f_vbmi_compiled(void) { return 1; }
void f_x12_unpack_avx512_impl(const uint8_t *gp, int n, int16_t *tile, int hmax) {
    x12_unpack_avx512(gp, n, tile, hmax);
}
#else
int f_vbmi_compiled(void) { return 0; }
void f_x12_unpack_avx512_impl(const uint8_t *gp, int n, int16_t *tile, int hmax) {
    (void)gp; (void)n; (void)tile; (void)hmax;
}
#endif
