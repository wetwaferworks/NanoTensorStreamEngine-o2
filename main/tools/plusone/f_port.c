/* f_port.c - dispatch and availability for the portable fixed-point family.
 * Compiled with default flags; contains no intrinsics. Crew F. */
#include "f_port.h"

/* The SIMD TUs define these to 1; in a build without them the symbols are
 * absent, so availability is a link-time fact plus a CPUID fact. To keep
 * this TU linkable in every configuration, the form entries live in the
 * ISA TUs themselves behind f_fixp_gemv_avx2 / f_fixp_gemv_avx512, which
 * the build always provides: f_port_avx2.c and f_port_avx512.c compile to
 * stubs returning F_ERR_ISA when their ISA macros are absent. */

int f_isa_available(f_isa isa) {
    switch (isa) {
    case F_ISA_SCALAR: return 1;
    case F_ISA_AVX2:
        return f_avx2_compiled() && __builtin_cpu_supports("avx2") != 0;
    case F_ISA_AVX512:
        return f_avx512_compiled() && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq");
    case F_ISA_AVX512W:
        return f_avx512w_compiled() && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq");
    }
    return 0;
}

static int f_check_args(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
                        const int32_t *xq, int64_t xq_absmax, const float *y) {
    int hmax = ud_hmax(bits);
    if (hmax < 0) return CB_ERR_WIDTH;
    if (!codes || !scales || !xq || !y || rows <= 0 || cols <= 0) return CB_ERR_ARG;
    int run = cols < UP_G ? cols : UP_G;
    if (!cb_fixp_check(hmax, run, xq_absmax)) return CB_ERR_ENVELOPE;
    return CB_OK;
}

int f_fixp_gemv_form(f_isa isa, const uint8_t *codes, const uint16_t *scales,
                     int rows, int cols, int bits,
                     const int32_t *xq, int shift, int64_t xq_absmax, float *y) {
    if (!f_isa_available(isa)) return F_ERR_ISA;
    int rc = f_check_args(codes, scales, rows, cols, bits, xq, xq_absmax, y);
    if (rc != CB_OK) return rc;
    switch (isa) {
    case F_ISA_SCALAR: return f_fixp_gemv_scalar(codes, scales, rows, cols, bits, xq, shift, y);
    case F_ISA_AVX2:   return f_fixp_gemv_avx2(codes, scales, rows, cols, bits, xq, shift, y);
    case F_ISA_AVX512: return f_fixp_gemv_avx512(codes, scales, rows, cols, bits, xq, shift, y);
    case F_ISA_AVX512W: return f_fixp_gemv_avx512w(codes, scales, rows, cols, bits, xq, shift, y);
    }
    return F_ERR_ISA;
}

int f_fixp_gemv_auto(const uint8_t *codes, const uint16_t *scales,
                     int rows, int cols, int bits,
                     const int32_t *xq, int shift, int64_t xq_absmax, float *y) {
    if (f_isa_available(F_ISA_AVX512)) return f_fixp_gemv_form(F_ISA_AVX512, codes, scales, rows, cols, bits, xq, shift, xq_absmax, y);
    if (f_isa_available(F_ISA_AVX2))   return f_fixp_gemv_form(F_ISA_AVX2, codes, scales, rows, cols, bits, xq, shift, xq_absmax, y);
    return f_fixp_gemv_form(F_ISA_SCALAR, codes, scales, rows, cols, bits, xq, shift, xq_absmax, y);
}

int f_x12_unpack_form(f_isa isa, const uint8_t *gp, int n, int16_t *tile, int hmax) {
    if (!gp || !tile || n < 0) return CB_ERR_ARG;
    switch (isa) {
    case F_ISA_SCALAR: x12_unpack(gp, n, tile, hmax); return F_OK;
    case F_ISA_AVX2:
        if (!f_isa_available(F_ISA_AVX2)) return F_ERR_ISA;
        f_x12_unpack_avx2_impl(gp, n, tile, hmax); return F_OK;
    case F_ISA_AVX512:
        if (!f_vbmi_compiled() || !__builtin_cpu_supports("avx512vbmi")) return F_ERR_ISA;
        f_x12_unpack_avx512_impl(gp, n, tile, hmax); return F_OK;
    case F_ISA_AVX512W:
        return F_ERR_ISA; /* Crew J's form changes GEMV staging only; it has no unpacker of its own */
    }
    return F_ERR_ISA;
}
