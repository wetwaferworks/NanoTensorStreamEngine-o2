/* f_neon.c - ARM NEON forms of the portable fixed-point kernels. Crew F.
 *
 * STATUS ON THIS BENCH: COMPILE-VERIFIED ONLY. The bench is x86_64; no
 * aarch64 cross-gcc, no qemu-aarch64, and no aarch64 sysroot exist on it
 * (searched 2026-12-10). The NEON translation unit below is compiled with
 * clang 20.1.8 --target=aarch64-linux-gnu -ffreestanding and the emitted
 * instructions inspected, but it has never executed. Every NEON
 * performance statement would be invented, so this file makes none.
 *
 * What IS validated on x86: the unpack ALGORITHM. The NEON unpacker is a
 * lane-parallel transcription of f_x12_unpack_neon_algo() below (plain C,
 * same index arithmetic), and the battery proves the algorithm
 * exhaustively against udec12_get. The intrinsic mapping (vqtbl1q gather,
 * vzip1q interleave, parity select) is verified by compilation and
 * disassembly inspection only. Closing this gap needs an aarch64 runner
 * (qemu-user or hardware) and is flagged in Crew F's report.
 *
 * NEON group kernel: counts and activations are int32 lanes; vmull_s32
 * yields exact 64-bit products of two lanes at a time (low and high
 * halves), accumulated in int64x2. Same exactness argument as the x86
 * forms: products < 2^45, integer addition associative, so inside the
 * envelope the NEON form is bit-identical to the scalar form BY
 * CONSTRUCTION; the battery that would prove it on silicon is the shared
 * f_port_test.c, which compiles against these entry points on aarch64. */
#include "f_port.h"

/* ---- the unpack algorithm in plain C (runs everywhere; battery target) ----
 * Per block of 8 codes (12 stream bytes): code i starts at bit 12i, i.e.
 * at byte m = (3i)/2 with bit offset 0 (even i) or 4 (odd i) inside the
 * little-endian u16 window p[m] | p[m+1]<<8. Even: code = w & 0xFFF.
 * Odd: code = (w >> 4) & 0xFFF. The NEON form gathers the 8 windows with
 * two vqtbl1q lookups (indices m and m+1), interleaves them into u16
 * lanes with vzip1q, and selects the even/odd candidate per lane. */
void f_x12_unpack_neon_algo(const uint8_t *gp, int n, int16_t *tile, int hmax) {
    int k = 0;
    for (; k + 8 <= n; k += 8) {
        const uint8_t *p = gp + (12 * k) / 8;
        for (int i = 0; i < 8; i++) {
            int m = (3 * i) / 2;
            unsigned w = (unsigned)p[m] | ((unsigned)p[m + 1] << 8);
            unsigned code = (i & 1) ? ((w >> 4) & 4095u) : (w & 4095u);
            tile[k + i] = (int16_t)((int)code - hmax);
        }
    }
    for (; k < n; k++) tile[k] = (int16_t)((int)udec12_get(gp, k) - hmax);
}

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>

int64_t f_group_neon(const int32_t *hv, const int32_t *xq, int n) {
    int64x2_t acc = vdupq_n_s64(0);
    int k = 0;
    for (; k + 4 <= n; k += 4) {
        int32x4_t a = vld1q_s32(hv + k);
        int32x4_t b = vld1q_s32(xq + k);
        acc = vaddq_s64(acc, vmull_s32(vget_low_s32(a), vget_low_s32(b)));
        acc = vaddq_s64(acc, vmull_high_s32(a, b));
    }
    int64_t ia = vgetq_lane_s64(acc, 0) + vgetq_lane_s64(acc, 1);
    for (; k < n; k++) ia += (int64_t)hv[k] * (int64_t)xq[k];
    return ia;
}

void f_x12_unpack_neon(const uint8_t *gp, int n, int16_t *tile, int hmax) {
    static const uint8_t IDXA[16] = {0, 1, 3, 4, 6, 7, 9, 10, 0, 0, 0, 0, 0, 0, 0, 0};
    static const uint8_t IDXB[16] = {1, 2, 4, 5, 7, 8, 10, 11, 0, 0, 0, 0, 0, 0, 0, 0};
    const uint8x16_t ia = vld1q_u8(IDXA), ib = vld1q_u8(IDXB);
    const uint16x8_t oddsel = {0, 0xffffu, 0, 0xffffu, 0, 0xffffu, 0, 0xffffu};
    const int16x8_t off = vdupq_n_s16((int16_t)hmax);
    int k = 0;
    /* The 16-byte load reads up to 4 bytes past the 12 this block owns;
     * run it only while >= 11 codes remain (>= 17 stream bytes), the
     * same overread discipline as Crew C's AVX2 unpacker. Tail: algo. */
    for (; n - k >= 11; k += 8) {
        const uint8_t *p = gp + (12 * k) / 8;
        uint8x16_t v = vld1q_u8(p);                       /* bytes 0..15; block owns 0..11 */
        uint8x16_t A = vqtbl1q_u8(v, ia);                 /* window low bytes  */
        uint8x16_t B = vqtbl1q_u8(v, ib);                 /* window high bytes */
        uint16x8_t w = vreinterpretq_u16_u8(vzip1q_u8(A, B));
        uint16x8_t ce = vandq_u16(w, vdupq_n_u16(4095u));
        uint16x8_t co = vandq_u16(vshrq_n_u16(w, 4), vdupq_n_u16(4095u));
        uint16x8_t code = vbslq_u16(oddsel, co, ce);
        vst1q_s16(tile + k, vsubq_s16(vreinterpretq_s16_u16(code), off));
    }
    if (k < n) f_x12_unpack_neon_algo(gp + (12 * k) / 8, n - k, tile + k, hmax);
}

int f_fixp_gemv_neon(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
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
                f_x12_unpack_neon(gp, n, tile, hmax);
                for (int k = 0; k < n; k++) hv[k] = tile[k];
            } else if (bits == 8) {
                for (int k = 0; k < n; k++) hv[k] = (int)gp[k] - hmax;
            } else {
                for (int k = 0; k < n; k++) hv[k] = (int)((unsigned)gp[2 * k] | ((unsigned)gp[2 * k + 1] << 8)) - hmax;
            }
            int64_t ia = f_group_neon(hv, xg, n);
            double gs = rs[g] ? (double)up_h2f(rs[g]) / (double)step : 0.0;
            acc += (double)ia * gs * inv;
        }
        y[r] = (float)acc;
    }
    return CB_OK;
}
#endif /* __aarch64__ && __ARM_NEON */
