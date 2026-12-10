/* u_cback.h - conventional (table-free) compute backends for NTSE packed rows.
 * Crew C, NanoTensor Implementation Hardening wave (Gizmo's directive of 2026-12-10,
 * sections 10, 11, 14). Sibling of u_x12.h (UDEC12 extraction).
 *
 * The UDEC Validation Program (Sections 3, 7, and the generalized radix investigation)
 * established that on the research bench, conventional table-free arithmetic over the
 * packed counts beats every factored Split DTC lane at every implemented width, at GEMV
 * geometries, under both canonical and native flags. This header promotes those research
 * lanes to production-quality backends behind the repository's existing public
 * interfaces (u_dec.h's ud_get / ud_decode_row / ud_quant_row; nothing in u_dec.h or
 * u_pack.h is modified). Provided, for a packed tensor in row-major [rows][groups][codes]
 * layout exactly as ud_quant_row writes it:
 *
 *   cb_dense_gemv   (a) dense decode-plus-dot: decode each row to an fp32 scratch with
 *                       ud_decode_row, then a blocked fp32 dot. Two passes over the
 *                       weights, one scratch buffer of C floats.
 *   cb_fused_gemv   (b) fused decode-and-accumulate: one pass, no scratch; per group the
 *                       scale folds to gm = sd/step once, per weight one extraction,
 *                       one multiply, one FMA-class accumulate.
 *   cb_fixp_*       (c) integer fixed-point: activations quantized once per vector to
 *                       Q-format int32 (default Q24, the research configuration), counts
 *                       accumulated in int64 per group, group scale folded once per
 *                       group in double. Exact integer accumulation; the ONLY rounding
 *                       is activation quantization and the per-group double fold.
 *   cb_fixp_gemv_auto / cb_fixp_gemv_simd
 *                   (d) the fixed-point lane with an AVX-512 integer form (exact:
 *                       32x32->64 products via mul_epi32 on both 64-bit halves, int64
 *                       accumulation; integer addition is associative, so the SIMD form
 *                       is BIT-IDENTICAL to the scalar form inside the safety envelope).
 *                       Runtime-dispatched; scalar fallback is the portable contract.
 *
 * ---- The fixed-point safety envelope (directive section 10: derive it, do not assume) ----
 * Let H = hmax (99 / 999 / 9999), XQ = max |xq| over the quantized activation vector,
 * G = the number of products accumulated into one int64 before a fold (here G = group
 * length <= UP_G = 128 for cb_fixp_gemv; G = cols for a whole-row accumulator).
 * Every product satisfies |h * xq| <= H * XQ, so every partial sum satisfies
 *     |partial| <= G * H * XQ.
 * Overflow is impossible iff G * H * XQ <= INT64_MAX. cb_fixp_check() evaluates exactly
 * this in __int128 and REFUSES (returns CB_ERR_ENVELOPE) outside it; the dot functions
 * call it before touching data. At the research configuration (Q24, XQ <= 2^31 - 1,
 * i.e. activations saturating the int32 at |x| ~ 128):
 *     per-group: 128 * 9999 * (2^31-1) = 2.75e15 <= 9.22e18   (headroom 3,357x)
 *     whole-row: safe for cols <= 429,000 at UDEC16, <= 43.4M at UDEC12, <= 434M at UDEC8.
 * Saturation behavior, defined: activation quantization SATURATES to the int32 range and
 * counts the event (cb_qstats.saturated); a non-finite activation is written as 0 and
 * counted (cb_qstats.nonfinite) - the caller decides whether either is acceptable.
 * Accumulation itself never saturates and never wraps inside the envelope, because the
 * checked entry point refuses outside it. The unchecked entry point (cb_fixp_gemv_raw)
 * exists for callers who have already run cb_fixp_check on the same parameters.
 * Activation quantization error: |x - xq * 2^-shift| <= 2^-(shift+1) (round-to-nearest),
 * i.e. <= 2^-25 = 2.98e-8 absolute at Q24, before saturation.
 * Accumulation precision: int64 partial sums are exact integers; the per-group fold
 * (double)ia * (sd/step) * 2^-shift is exact in double while |ia| < 2^53 (the envelope
 * keeps |ia| <= 2.75e15 < 2^53 = 9.01e15 at UDEC16/Q24) and rounds once per group after.
 * Model compatibility: the lane consumes the same packs and the same group scales as
 * ud_decode_row and returns the same dot products up to tolerance equivalence (directive
 * section 25 class 3): it is NOT bit-identical to the fp32 lanes (different summation
 * order and arithmetic), it IS bit-identical to itself across thread counts and across
 * scalar/SIMD dispatch, because every partial sum is an exact integer.
 * Wider formats: the envelope is a formula, not a constant. A future width with
 * H ~ 5e8 (a UDEC32-class count range) at Q24 full-range XQ gives 128 * 5e8 * 2.1e9
 * = 1.4e20 > INT64_MAX: the same code would REFUSE, correctly, until the fold length
 * or the activation format changes. Do not widen the format without re-running the check.
 *
 * Determinism: every backend here is a fixed-order single pass per row; rows are
 * independent. fp32 lanes are deterministic for a fixed build (summation order is fixed
 * by the source); the fixed-point lane is deterministic across builds and dispatch paths.
 *
 * Pure C99 + u_dec.h; SIMD forms compile only under their ISA macros and are dispatched
 * at runtime. Direction by JD. Implementation by Elfie (Muse Wonder), Crew C. */
#ifndef U_CBACK_H
#define U_CBACK_H
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "u_dec.h"
#include "u_x12.h"

#define CB_OK 0
#define CB_ERR_WIDTH (-1)     /* bits not in {8, 12, 16} */
#define CB_ERR_ENVELOPE (-2)  /* fixed-point safety envelope would be exceeded */
#define CB_ERR_ARG (-3)       /* null pointer / non-positive dimension */

typedef struct { double max_abs; int saturated; int nonfinite; int shift; } cb_qstats;

/* ---- activation quantization: xq = rint(x * 2^shift), saturating ----
 * Returns CB_OK, or CB_ERR_ARG. Statistics (if st != NULL) report the largest |x| seen,
 * how many activations saturated the int32 range, and how many were non-finite (written
 * as 0). Saturation at shift s begins at |x| >= 2^(31-s) - 2^-s; at Q24 that is ~128. */
static inline int cb_fixp_quantize(const float *x, int n, int shift, int32_t *xq, cb_qstats *st) {
    if (!x || !xq || n <= 0 || shift < 0 || shift > 30) return CB_ERR_ARG;
    double scale = ldexp(1.0, shift), mx = 0.0;
    int sat = 0, nf = 0;
    for (int k = 0; k < n; k++) {
        double v = (double)x[k];
        if (!isfinite(v)) { xq[k] = 0; nf++; continue; }
        double a = fabs(v); if (a > mx) mx = a;
        double q = rint(v * scale);
        if (q > 2147483647.0) { q = 2147483647.0; sat++; }
        else if (q < -2147483648.0) { q = -2147483648.0; sat++; }
        xq[k] = (int32_t)q;
    }
    if (st) { st->max_abs = mx; st->saturated = sat; st->nonfinite = nf; st->shift = shift; }
    return CB_OK;
}

/* ---- the envelope check: 1 if an int64 accumulating run_len products of
 * |h| <= hmax and |xq| <= xq_absmax cannot overflow, else 0. Exact (__int128). ---- */
static inline int cb_fixp_check(int hmax, int64_t run_len, int64_t xq_absmax) {
    __int128 worst = (__int128)run_len * (__int128)hmax * (__int128)xq_absmax;
    return worst <= (__int128)INT64_MAX;
}

/* ================= (a) dense decode-plus-dot =================
 * scratch: caller-provided C floats. Summation: four partial sums over stride-4 blocks,
 * combined in fixed order (deterministic; not the naive sequential order). */
static inline void cb_dense_gemv(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
                                 const float *x, float *scratch, float *y) {
    int NG = (cols + UP_G - 1) / UP_G, GB = ud_gbytes(bits);
    for (int r = 0; r < rows; r++) {
        ud_decode_row(codes + (size_t)r * NG * GB, scales + (size_t)r * NG, cols, bits, scratch);
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int k = 0;
        for (; k + 4 <= cols; k += 4) { s0 += scratch[k] * x[k]; s1 += scratch[k + 1] * x[k + 1]; s2 += scratch[k + 2] * x[k + 2]; s3 += scratch[k + 3] * x[k + 3]; }
        for (; k < cols; k++) s0 += scratch[k] * x[k];
        y[r] = (s0 + s2) + (s1 + s3);
    }
}

/* ================= (b) fused decode-and-accumulate =================
 * One pass, no scratch. Per group: gm = (sd / step) once; per weight:
 * acc += (code - hmax) * gm * x[k], the multiply folded as ((count * x) * gm) so the
 * per-weight work is extraction + 2 multiplies + 1 add, in a form the compiler can
 * contract to FMA and, at widths 8/16 where ud_get is a plain load, vectorize. */
static inline void cb_fused_gemv(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
                                 const float *x, float *y) {
    int NG = (cols + UP_G - 1) / UP_G, GB = ud_gbytes(bits);
    int hmax = ud_hmax(bits), step = ud_step(bits);
    for (int r = 0; r < rows; r++) {
        const uint8_t *rc = codes + (size_t)r * NG * GB;
        const uint16_t *rs = scales + (size_t)r * NG;
        float acc = 0;
        for (int g = 0; g < NG; g++) {
            float sd = rs[g] ? up_h2f(rs[g]) : 0.f;
            float gm = sd / (float)step;
            const uint8_t *gp = rc + (size_t)g * GB;
            int n = g * UP_G + UP_G <= cols ? UP_G : cols - g * UP_G;
            float ga = 0;
            for (int k = 0; k < n; k++) ga += (float)((int)ud_get(bits, gp, k) - hmax) * x[(size_t)g * UP_G + k];
            acc += gm * ga;
        }
        y[r] = acc;
    }
}

/* ================= (c) fixed-point accumulation, scalar =================
 * Per group: ia = sum_k h_k * xq_k in int64 (exact); fold acc += ia * (sd/step) * 2^-shift
 * in double. Checked entry: verifies the per-group envelope from the caller's stated
 * xq_absmax before running. cb_fixp_gemv_raw skips the check (caller already ran it). */
static inline int cb_fixp_gemv_raw(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
                                   const int32_t *xq, int shift, float *y) {
    int NG = (cols + UP_G - 1) / UP_G, GB = ud_gbytes(bits);
    int hmax = ud_hmax(bits), step = ud_step(bits);
    if (hmax < 0) return CB_ERR_WIDTH;
    double inv = ldexp(1.0, -shift);
    /* UDEC12 fast path: unpack each group to a count tile once, then a plain stream dot.
     * The unpack dispatch is resolved ONCE per call, not per group. */
    typedef void (*cb_x12u_fn)(const uint8_t *, int, int16_t *, int);
    cb_x12u_fn x12u = x12_unpack;
#ifdef __AVX512VBMI__
    if (__builtin_cpu_supports("avx512vbmi")) x12u = x12_unpack_avx512;
    else
#endif
#ifdef __AVX2__
    if (__builtin_cpu_supports("avx2")) x12u = x12_unpack_avx2;
#endif
    (void)x12u;
    int16_t tile[UP_G];
    for (int r = 0; r < rows; r++) {
        const uint8_t *rc = codes + (size_t)r * NG * GB;
        const uint16_t *rs = scales + (size_t)r * NG;
        double acc = 0;
        for (int g = 0; g < NG; g++) {
            const uint8_t *gp = rc + (size_t)g * GB;
            const int32_t *xg = xq + (size_t)g * UP_G;
            int n = g * UP_G + UP_G <= cols ? UP_G : cols - g * UP_G;
            int64_t ia = 0;
            if (bits == 12) {
                x12u(gp, n, tile, hmax);
                ia = x12_dot_tile(tile, xg, n);
            } else {
                for (int k = 0; k < n; k++) ia += (int64_t)((int)ud_get(bits, gp, k) - hmax) * (int64_t)xg[k];
            }
            double gs = rs[g] ? (double)up_h2f(rs[g]) / (double)step : 0.0;
            acc += (double)ia * gs * inv;
        }
        y[r] = (float)acc;
    }
    return CB_OK;
}
static inline int cb_fixp_gemv(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
                               const int32_t *xq, int shift, int64_t xq_absmax, float *y) {
    int hmax = ud_hmax(bits);
    if (hmax < 0) return CB_ERR_WIDTH;
    if (!codes || !scales || !xq || !y || rows <= 0 || cols <= 0) return CB_ERR_ARG;
    /* the accumulator run is one group (<= UP_G products) before each fold */
    int run = cols < UP_G ? cols : UP_G;
    if (!cb_fixp_check(hmax, run, xq_absmax)) return CB_ERR_ENVELOPE;
    return cb_fixp_gemv_raw(codes, scales, rows, cols, bits, xq, shift, y);
}

/* ================= (d) fixed-point, AVX-512 integer form =================
 * Products: for 16 counts at a time, counts and activations are widened to int32 lanes;
 * _mm512_mul_epi32 yields exact 64-bit products of the EVEN 32-bit lanes; a srli_epi64
 * copy brings the ODD lanes into the even positions for a second mul_epi32. The two
 * product vectors accumulate in int64 lanes; the final horizontal sum is in a fixed
 * order. Integer addition is associative and no partial sum can overflow inside the
 * envelope, so the result is bit-identical to cb_fixp_gemv_raw's per-group sums.
 *
 * Staging (Release Candidate Directive section 1, 2026-12-10): group counts are
 * staged into hv[] with in-vector widening (_mm512_cvtepi16_epi32 at 12 bits,
 * _mm512_cvtepu8_epi32 / _mm512_cvtepu16_epi32 plus an in-vector hmax subtract at
 * 8 / 16 bits), 16 counts per instruction, scalar tail below 16. Crew J's form,
 * integrated after independent reproduction (Performance Review Spec section 2).
 * Corrected production gains vs the scalar-widening staging it replaces, through
 * cb_fixp_gemv_auto: approximately 2.7x (UDEC8), 2.0x (UDEC12), 4.0x (UDEC16);
 * widened absolutes ~0.41 / ~0.66 / ~0.41 cycles per weight. (Crew J's original
 * 3.03x UDEC8 figure rested on a penalized old-form baseline; the reproduction
 * crew's corrected ~2.7x is the figure of record.) The sfmt 2 _f32 twin below
 * keeps scalar staging: the widening was verified on this lane only. */
#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
static inline int64_t cb_fixp_group_simd(const int32_t *hv, const int32_t *xq, int n) {
    __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
    int k = 0;
    for (; k + 16 <= n; k += 16) {
        __m512i a = _mm512_loadu_si512(hv + k);
        __m512i b = _mm512_loadu_si512(xq + k);
        acc0 = _mm512_add_epi64(acc0, _mm512_mul_epi32(a, b));
        acc1 = _mm512_add_epi64(acc1, _mm512_mul_epi32(_mm512_srli_epi64(a, 32), _mm512_srli_epi64(b, 32)));
    }
    __m512i s = _mm512_add_epi64(acc0, acc1);
    int64_t lane[8];
    _mm512_storeu_si512(lane, s);
    int64_t ia = ((lane[0] + lane[1]) + (lane[2] + lane[3])) + ((lane[4] + lane[5]) + (lane[6] + lane[7]));
    for (; k < n; k++) ia += (int64_t)hv[k] * (int64_t)xq[k];
    return ia;
}
/* Staging bound (code review 2026-12-10): in the group loop below, n is
 * UP_G for every full group and cols - g*UP_G, which lies in [1, UP_G), for
 * the last group, so n is in [1, UP_G] always. The vector staging stores
 * cover hv[k..k+15] only while k + 16 <= n, and the scalar tails write
 * hv[k] only for k < n, so no store ever leaves hv[UP_G] / tile[UP_G].
 * GCC's -Warray-bounds and -Waggressive-loop-optimizations warnings on
 * these tails are false positives: GCC cannot propagate the n <= UP_G
 * invariant through the inlined clone and assumes k may run to 2^31.
 * Evidence: a Clang ASan+UBSan sweep of cols 1..1024 at 8/12/16 bits
 * through cb_fixp_gemv_auto (stack redzones on hv/tile) reported nothing
 * and matched the scalar lane bit for bit, and the native battery passes
 * clean under the same sanitizers. */
static inline int cb_fixp_gemv_simd(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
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
                /* In-vector widening (Crew J, integrated per Release Candidate
                 * Directive section 1): stage 16 counts per instruction;
                 * scalar tail covers n % 16. Bit-identical to the scalar
                 * staging it replaces. */
                int k = 0;
                for (; k + 16 <= n; k += 16)
                    _mm512_storeu_si512(hv + k, _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i *)(tile + k))));
                for (; k < n; k++) hv[k] = tile[k];
            } else if (bits == 8) {
                const __m512i hm = _mm512_set1_epi32(hmax);
                int k = 0;
                for (; k + 16 <= n; k += 16)
                    _mm512_storeu_si512(hv + k, _mm512_sub_epi32(
                        _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(gp + k))), hm));
                for (; k < n; k++) hv[k] = (int)gp[k] - hmax;
            } else {
                const __m512i hm = _mm512_set1_epi32(hmax);
                int k = 0;
                for (; k + 16 <= n; k += 16)
                    _mm512_storeu_si512(hv + k, _mm512_sub_epi32(
                        _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(gp + 2 * (size_t)k))), hm));
                for (; k < n; k++) hv[k] = (int)((unsigned)gp[2 * k] | ((unsigned)gp[2 * k + 1] << 8)) - hmax;
            }
            int64_t ia = cb_fixp_group_simd(hv, xg, n);
            double gs = rs[g] ? (double)up_h2f(rs[g]) / (double)step : 0.0;
            acc += (double)ia * gs * inv;
        }
        y[r] = (float)acc;
    }
    return CB_OK;
}
#endif /* AVX512F+DQ */

/* ---- dispatched fixed-point GEMV: SIMD when compiled in and present, else scalar.
 * Both forms are bit-identical inside the envelope (exact integer accumulation). ---- */
static inline int cb_fixp_gemv_auto(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
                                    const int32_t *xq, int shift, int64_t xq_absmax, float *y) {
    int hmax = ud_hmax(bits);
    if (hmax < 0) return CB_ERR_WIDTH;
    if (!codes || !scales || !xq || !y || rows <= 0 || cols <= 0) return CB_ERR_ARG;
    int run = cols < UP_G ? cols : UP_G;
    if (!cb_fixp_check(hmax, run, xq_absmax)) return CB_ERR_ENVELOPE;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq"))
        return cb_fixp_gemv_simd(codes, scales, rows, cols, bits, xq, shift, y);
#endif
    return cb_fixp_gemv_raw(codes, scales, rows, cols, bits, xq, shift, y);
}

/* ================= binary32-scale forms (sfmt 2) =================
 * The _f32 twins of the lanes above (Second Integration Directive section 3,
 * Crew K): identical arithmetic, identical envelope, identical dispatch; the
 * group scales arrive as binary32 floats - exactly as ud_read_tensor_f32
 * produces them - instead of binary16 words. The scale enters each lane in
 * exactly one place (the dense decode, the fused group multiplier, the
 * fixed-point per-group fold), and there the float IS the value the binary16
 * form recovers with up_h2f, so on an sfmt 1 payload read through
 * ud_read_tensor_f32 (whose widening is exact) every _f32 lane reproduces its
 * binary16 twin bit for bit, and on an sfmt 2 payload the same lanes execute
 * with the exact stored scales. Nothing here converts a scale back to
 * binary16: a binary32 scale outside the binary16 range (the extreme class,
 * ideal scale ~79887 > 65504) flows through at its true value. The binary16
 * forms' `rs[g] ? up_h2f(rs[g]) : 0` zero test has no twin here because the
 * float needs no conversion: a zero scale folds to a zero multiplier in both
 * forms, value for value. */

/* ================= (a) dense decode-plus-dot, binary32 scales ================= */
static inline void cb_dense_gemv_f32(const uint8_t *codes, const float *scales, int rows, int cols, int bits,
                                     const float *x, float *scratch, float *y) {
    int NG = (cols + UP_G - 1) / UP_G, GB = ud_gbytes(bits);
    for (int r = 0; r < rows; r++) {
        ud_decode_row_f32(codes + (size_t)r * NG * GB, scales + (size_t)r * NG, cols, bits, scratch);
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int k = 0;
        for (; k + 4 <= cols; k += 4) { s0 += scratch[k] * x[k]; s1 += scratch[k + 1] * x[k + 1]; s2 += scratch[k + 2] * x[k + 2]; s3 += scratch[k + 3] * x[k + 3]; }
        for (; k < cols; k++) s0 += scratch[k] * x[k];
        y[r] = (s0 + s2) + (s1 + s3);
    }
}

/* ================= (b) fused decode-and-accumulate, binary32 scales ================= */
static inline void cb_fused_gemv_f32(const uint8_t *codes, const float *scales, int rows, int cols, int bits,
                                     const float *x, float *y) {
    int NG = (cols + UP_G - 1) / UP_G, GB = ud_gbytes(bits);
    int hmax = ud_hmax(bits), step = ud_step(bits);
    for (int r = 0; r < rows; r++) {
        const uint8_t *rc = codes + (size_t)r * NG * GB;
        const float *rs = scales + (size_t)r * NG;
        float acc = 0;
        for (int g = 0; g < NG; g++) {
            float gm = rs[g] / (float)step;
            const uint8_t *gp = rc + (size_t)g * GB;
            int n = g * UP_G + UP_G <= cols ? UP_G : cols - g * UP_G;
            float ga = 0;
            for (int k = 0; k < n; k++) ga += (float)((int)ud_get(bits, gp, k) - hmax) * x[(size_t)g * UP_G + k];
            acc += gm * ga;
        }
        y[r] = acc;
    }
}

/* ================= (c) fixed-point accumulation, binary32 scales, scalar ================= */
static inline int cb_fixp_gemv_raw_f32(const uint8_t *codes, const float *scales, int rows, int cols, int bits,
                                       const int32_t *xq, int shift, float *y) {
    int NG = (cols + UP_G - 1) / UP_G, GB = ud_gbytes(bits);
    int hmax = ud_hmax(bits), step = ud_step(bits);
    if (hmax < 0) return CB_ERR_WIDTH;
    double inv = ldexp(1.0, -shift);
    typedef void (*cb_x12u_fn)(const uint8_t *, int, int16_t *, int);
    cb_x12u_fn x12u = x12_unpack;
#ifdef __AVX512VBMI__
    if (__builtin_cpu_supports("avx512vbmi")) x12u = x12_unpack_avx512;
    else
#endif
#ifdef __AVX2__
    if (__builtin_cpu_supports("avx2")) x12u = x12_unpack_avx2;
#endif
    (void)x12u;
    int16_t tile[UP_G];
    for (int r = 0; r < rows; r++) {
        const uint8_t *rc = codes + (size_t)r * NG * GB;
        const float *rs = scales + (size_t)r * NG;
        double acc = 0;
        for (int g = 0; g < NG; g++) {
            const uint8_t *gp = rc + (size_t)g * GB;
            const int32_t *xg = xq + (size_t)g * UP_G;
            int n = g * UP_G + UP_G <= cols ? UP_G : cols - g * UP_G;
            int64_t ia = 0;
            if (bits == 12) {
                x12u(gp, n, tile, hmax);
                ia = x12_dot_tile(tile, xg, n);
            } else {
                for (int k = 0; k < n; k++) ia += (int64_t)((int)ud_get(bits, gp, k) - hmax) * (int64_t)xg[k];
            }
            double gs = (double)rs[g] / (double)step;
            acc += (double)ia * gs * inv;
        }
        y[r] = (float)acc;
    }
    return CB_OK;
}
static inline int cb_fixp_gemv_f32(const uint8_t *codes, const float *scales, int rows, int cols, int bits,
                                   const int32_t *xq, int shift, int64_t xq_absmax, float *y) {
    int hmax = ud_hmax(bits);
    if (hmax < 0) return CB_ERR_WIDTH;
    if (!codes || !scales || !xq || !y || rows <= 0 || cols <= 0) return CB_ERR_ARG;
    int run = cols < UP_G ? cols : UP_G;
    if (!cb_fixp_check(hmax, run, xq_absmax)) return CB_ERR_ENVELOPE;
    return cb_fixp_gemv_raw_f32(codes, scales, rows, cols, bits, xq, shift, y);
}

/* ================= (d) fixed-point, binary32 scales, AVX-512 integer form ================= */
#if defined(__AVX512F__) && defined(__AVX512DQ__)
static inline int cb_fixp_gemv_simd_f32(const uint8_t *codes, const float *scales, int rows, int cols, int bits,
                                        const int32_t *xq, int shift, float *y) {
    int NG = (cols + UP_G - 1) / UP_G, GB = ud_gbytes(bits);
    int hmax = ud_hmax(bits), step = ud_step(bits);
    if (hmax < 0) return CB_ERR_WIDTH;
    double inv = ldexp(1.0, -shift);
    int32_t hv[UP_G];
    int16_t tile[UP_G];
    for (int r = 0; r < rows; r++) {
        const uint8_t *rc = codes + (size_t)r * NG * GB;
        const float *rs = scales + (size_t)r * NG;
        double acc = 0;
        for (int g = 0; g < NG; g++) {
            const uint8_t *gp = rc + (size_t)g * GB;
            const int32_t *xg = xq + (size_t)g * UP_G;
            int n = g * UP_G + UP_G <= cols ? UP_G : cols - g * UP_G;
            if (bits == 12) {
                x12_unpack_auto(gp, n, tile, hmax);
                for (int k = 0; k < n; k++) hv[k] = tile[k];
            } else if (bits == 8) {
                for (int k = 0; k < n; k++) hv[k] = (int)gp[k] - hmax;
            } else {
                for (int k = 0; k < n; k++) hv[k] = (int)((unsigned)gp[2 * k] | ((unsigned)gp[2 * k + 1] << 8)) - hmax;
            }
            int64_t ia = cb_fixp_group_simd(hv, xg, n);
            double gs = (double)rs[g] / (double)step;
            acc += (double)ia * gs * inv;
        }
        y[r] = (float)acc;
    }
    return CB_OK;
}
#endif /* AVX512F+DQ */

/* ---- dispatched fixed-point GEMV, binary32 scales: same dispatch contract
 * as cb_fixp_gemv_auto; scalar and SIMD forms are bit-identical inside the
 * envelope, so the format-aware path preserves the lane's determinism class
 * per dispatch exactly as the binary16 path does. ---- */
static inline int cb_fixp_gemv_auto_f32(const uint8_t *codes, const float *scales, int rows, int cols, int bits,
                                        const int32_t *xq, int shift, int64_t xq_absmax, float *y) {
    int hmax = ud_hmax(bits);
    if (hmax < 0) return CB_ERR_WIDTH;
    if (!codes || !scales || !xq || !y || rows <= 0 || cols <= 0) return CB_ERR_ARG;
    int run = cols < UP_G ? cols : UP_G;
    if (!cb_fixp_check(hmax, run, xq_absmax)) return CB_ERR_ENVELOPE;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq"))
        return cb_fixp_gemv_simd_f32(codes, scales, rows, cols, bits, xq, shift, y);
#endif
    return cb_fixp_gemv_raw_f32(codes, scales, rows, cols, bits, xq, shift, y);
}

#endif /* U_CBACK_H */
