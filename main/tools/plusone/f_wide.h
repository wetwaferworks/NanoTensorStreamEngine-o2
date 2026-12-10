/* f_wide.h - wide-format accumulation for UDEC32-CLASS count ranges.
 * Crew F, Gizmo Integration and Verification Directive section 7.
 *
 * RESEARCH PROTOTYPE. UDEC32 does not exist as a format in this tree (the
 * spec crew's finding); what exists is the problem: a count range with
 * H ~ 5e8 (Crew C's synthetic grid: cb_fixp_check(500000000, 128,
 * 2^31-1) == 0) makes the plain int64 lane refuse at Q24 full range,
 * because G * H * XQ = 128 * 5e8 * (2^31-1) = 1.37e20 > INT64_MAX.
 * This header prototypes three accumulation strategies for that range.
 * NONE of them weakens the envelope discipline: every lane has an exact
 * envelope condition, a checked entry point that refuses outside it
 * (writing nothing), and the plain int64 lane's refusal at UDEC32-class
 * full range stands untouched.
 *
 * The lanes operate on unpacked int32 count rows (there is no UDEC32
 * packed layout to extract from), with per-group double scales supplied
 * by the caller, mirroring cb_fixp's fold structure.
 *
 * ---- Lane R: reduced-XQ fixed point ----
 * Keep the int64 accumulator; bound the activation quantizer instead.
 * Envelope (exact, Crew C's standard): G * H * XQCAP <= INT64_MAX, where
 * XQCAP is a hard cap the quantizer enforces by clipping (counted, never
 * silent). At H = 5e8, G = 128: XQCAP <= INT64_MAX / (128 * 5e8) =
 * 144,115,188 (and 144,115,189 provably refuses). The quantizer chooses
 * shift = the largest s with max|x| * 2^s <= XQCAP, so the fidelity cost
 * is data-dependent: it is ZERO while max|x| * 2^24 <= XQCAP (narrow
 * activations keep Q24) and grows one bit of quantization step per
 * doubling of activation range beyond that. The alternative policy,
 * keeping the shift and clipping only the outliers, is the same cap seen
 * from the other side; fw_quantize_capped implements the cap, the caller
 * picks the shift policy.
 *
 * ---- Lane H: two-word (hi/lo int64) accumulation ----
 * The group sum is kept as a signed 128-bit integer split as
 * T = hi * 2^64 + lo (lo unsigned). Adding a product p (int64; here
 * |p| <= H * XQ < 2^63 by the per-product condition below) is one unsigned
 * add plus a carry/borrow fix on hi. Envelope (exact): every partial sum
 * satisfies |T| <= G * H * XQ, and T must fit the signed 128-bit pair:
 *     G * H * XQ <= 2^127 - 2^64   (so hi itself never overflows)
 * evaluated by fw_check128 in overflow-guarded unsigned __int128.
 * At UDEC32-class full range: 1.37e20 against a 1.7e38 bound - the lane
 * accepts with ~18 orders of magnitude of headroom, and would accept
 * whole-row accumulation at cols up to ~1.6e17. The group sum is EXACT
 * (bit-identical integer to the __int128 reference); the only rounding
 * is the final fold, done in long double (64-bit mantissa): the fold of
 * an exact 128-bit sum is correctly rounded to long double, then to
 * double for y - stated plainly, at |T| > 2^64 the double result carries
 * the same one-rounding-per-group character as cb_fixp's fold, from a
 * wider exact integer.
 *
 * ---- Lane B: blocked accumulation with periodic consolidation ----
 * Accumulate B products in int64 (B chosen so the int64 envelope holds:
 * B <= INT64_MAX / (H * XQ); at UDEC32-class full range B = 8), then
 * consolidate the block sum into a long double accumulator and reset.
 * Envelope: B * H * XQ <= INT64_MAX, exact, same checker; the checked
 * entry refuses if even B = 1 is illegal or if the caller's B exceeds
 * the legal maximum. DETERMINISM, stated honestly: with B and the
 * traversal order fixed, the lane is deterministic and reproducible
 * bit-for-bit across runs and across any thread partitioning that
 * respects block boundaries - but it is NOT bit-identical to the exact
 * lanes: each consolidation rounds (long double holds block sums
 * exactly while |block| < 2^64, which the envelope nearly guarantees;
 * the running total rounds at long-double precision once it exceeds
 * 2^64). Class: tolerance-equivalent to the exact result (the section 25
 * class 3 relation), with error bounded by (#blocks) * ulp(total). It
 * must never be quoted as bit-exact.
 *
 * Direction by JD. Implementation by Elfie (Muse Wonder), Crew F. */
#ifndef F_WIDE_H
#define F_WIDE_H
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "u_cback.h"   /* cb_fixp_check, cb_qstats */

#define FW_OK 0
#define FW_ERR_ENVELOPE (-2)
#define FW_ERR_ARG (-3)

/* ---- exact 128-bit envelope: 1 iff run*hmax*xq fits the hi/lo pair ---- */
static inline int fw_check128(int64_t hmax, int64_t run_len, int64_t xq_absmax) {
    if (hmax <= 0 || run_len <= 0 || xq_absmax < 0) return 0;
    if (xq_absmax == 0) return 1;
    const unsigned __int128 LIM = (((unsigned __int128)1) << 127) - (((unsigned __int128)1) << 64);
    /* hmax, run_len <= INT64_MAX, so this product is < 2^126: exact. */
    unsigned __int128 p = (unsigned __int128)(uint64_t)hmax * (unsigned __int128)(uint64_t)run_len;
    if (p > LIM / (unsigned __int128)(uint64_t)xq_absmax) return 0;   /* division guard: no overflow */
    p *= (unsigned __int128)(uint64_t)xq_absmax;
    return p <= LIM;
}

/* ---- largest legal block size for lane B (0 = even B=1 is illegal) ---- */
static inline int64_t fw_block_max(int64_t hmax, int64_t xq_absmax) {
    if (hmax <= 0 || xq_absmax <= 0) return 0;
    __int128 per = (__int128)hmax * (__int128)xq_absmax;
    if (per > (__int128)INT64_MAX) return 0;
    return (int64_t)((__int128)INT64_MAX / per);
}

/* ---- capped activation quantizer (lane R's other half) ----
 * xq = rint(x * 2^shift) clipped to [-cap, +cap]; clips are counted in
 * st->saturated (the cb_qstats field, reused deliberately: a clip IS a
 * saturation event), non-finite inputs written 0 and counted. */
static inline int fw_quantize_capped(const float *x, int n, int shift, int64_t cap,
                                     int32_t *xq, cb_qstats *st) {
    if (!x || !xq || n <= 0 || shift < 0 || shift > 30 || cap <= 0 || cap > INT32_MAX) return FW_ERR_ARG;
    double scale = ldexp(1.0, shift), mx = 0.0;
    int sat = 0, nf = 0;
    for (int k = 0; k < n; k++) {
        double v = (double)x[k];
        if (!isfinite(v)) { xq[k] = 0; nf++; continue; }
        double a = fabs(v); if (a > mx) mx = a;
        double q = rint(v * scale);
        if (q > (double)cap) { q = (double)cap; sat++; }
        else if (q < -(double)cap) { q = -(double)cap; sat++; }
        xq[k] = (int32_t)q;
    }
    if (st) { st->max_abs = mx; st->saturated = sat; st->nonfinite = nf; st->shift = shift; }
    return FW_OK;
}

/* ---- group sums (shared by the GEMVs and the battery) ---- */
static inline int64_t fw_group_i64(const int32_t *h, const int32_t *xq, int n) {
    int64_t ia = 0;
    for (int k = 0; k < n; k++) ia += (int64_t)h[k] * (int64_t)xq[k];
    return ia;
}
static inline void fw_group_hilo(const int32_t *h, const int32_t *xq, int n, int64_t *hi, uint64_t *lo) {
    int64_t H = 0; uint64_t L = 0;
    for (int k = 0; k < n; k++) {
        int64_t p = (int64_t)h[k] * (int64_t)xq[k];
        uint64_t old = L;
        L += (uint64_t)p;
        if (p >= 0) { if (L < old) H++; }
        else        { if (L > old) H--; }
    }
    *hi = H; *lo = L;
}

/* ---- GEMV lanes over count rows. counts: rows x cols int32 counts;
 * gs: per-group scales, NG = ceil(cols/G) per row; y: rows doubles. ---- */
typedef int (*fw_gemv_fn)(const int32_t *, const double *, int, int, int,
                          const int32_t *, int, int64_t, int64_t, double *);

static inline int fw_gemv_i64(const int32_t *counts, const double *gs, int rows, int cols, int G,
                              const int32_t *xq, int shift, int64_t hmax, int64_t xq_absmax, double *y) {
    if (!counts || !gs || !xq || !y || rows <= 0 || cols <= 0 || G <= 0) return FW_ERR_ARG;
    if (!cb_fixp_check(hmax, G, xq_absmax)) return FW_ERR_ENVELOPE;
    double inv = ldexp(1.0, -shift);
    int NG = (cols + G - 1) / G;
    for (int r = 0; r < rows; r++) {
        double acc = 0;
        for (int g = 0; g < NG; g++) {
            int n = g * G + G <= cols ? G : cols - g * G;
            int64_t ia = fw_group_i64(counts + (size_t)r * cols + (size_t)g * G, xq + (size_t)g * G, n);
            acc += (double)ia * gs[(size_t)r * NG + g] * inv;
        }
        y[r] = acc;
    }
    return FW_OK;
}

/* Lane R checked entry: identical kernel to fw_gemv_i64; the difference
 * is contractual - xq MUST come from fw_quantize_capped with cap =
 * xq_absmax, and the envelope is evaluated at the cap. */
static inline int fw_gemv_red(const int32_t *counts, const double *gs, int rows, int cols, int G,
                              const int32_t *xq, int shift, int64_t hmax, int64_t cap, double *y) {
    return fw_gemv_i64(counts, gs, rows, cols, G, xq, shift, hmax, cap, y);
}

static inline int fw_gemv_hilo(const int32_t *counts, const double *gs, int rows, int cols, int G,
                               const int32_t *xq, int shift, int64_t hmax, int64_t xq_absmax, double *y) {
    if (!counts || !gs || !xq || !y || rows <= 0 || cols <= 0 || G <= 0) return FW_ERR_ARG;
    if (!fw_check128(hmax, G, xq_absmax)) return FW_ERR_ENVELOPE;
    long double inv = ldexpl(1.0L, -shift);
    int NG = (cols + G - 1) / G;
    for (int r = 0; r < rows; r++) {
        long double acc = 0;
        for (int g = 0; g < NG; g++) {
            int n = g * G + G <= cols ? G : cols - g * G;
            int64_t hi; uint64_t lo;
            fw_group_hilo(counts + (size_t)r * cols + (size_t)g * G, xq + (size_t)g * G, n, &hi, &lo);
            long double T = (long double)hi * 18446744073709551616.0L + (long double)lo;
            acc += T * (long double)gs[(size_t)r * NG + g] * inv;
        }
        y[r] = (double)acc;
    }
    return FW_OK;
}

/* Lane B: block parameter B (products per int64 run before consolidation).
 * B <= 0 selects the largest legal block (capped at G). */
static inline int fw_gemv_blk(const int32_t *counts, const double *gs, int rows, int cols, int G,
                              const int32_t *xq, int shift, int64_t hmax, int64_t xq_absmax,
                              int B, double *y) {
    if (!counts || !gs || !xq || !y || rows <= 0 || cols <= 0 || G <= 0) return FW_ERR_ARG;
    int64_t bmax = fw_block_max(hmax, xq_absmax);
    if (bmax < 1) return FW_ERR_ENVELOPE;
    if (B <= 0) B = bmax > G ? G : (int)bmax;
    if (B > bmax) return FW_ERR_ENVELOPE;
    long double inv = ldexpl(1.0L, -shift);
    int NG = (cols + G - 1) / G;
    for (int r = 0; r < rows; r++) {
        long double acc = 0;
        for (int g = 0; g < NG; g++) {
            int n = g * G + G <= cols ? G : cols - g * G;
            const int32_t *h = counts + (size_t)r * cols + (size_t)g * G;
            const int32_t *xv = xq + (size_t)g * G;
            long double gacc = 0;
            for (int k0 = 0; k0 < n; k0 += B) {
                int m = k0 + B <= n ? B : n - k0;
                int64_t part = fw_group_i64(h + k0, xv + k0, m);
                gacc += (long double)part;
            }
            acc += gacc * (long double)gs[(size_t)r * NG + g] * inv;
        }
        y[r] = (double)acc;
    }
    return FW_OK;
}

/* ---- exact reference: __int128 group sums, long double fold ---- */
static inline void fw_gemv_exact(const int32_t *counts, const double *gs, int rows, int cols, int G,
                                 const int32_t *xq, int shift, double *y) {
    long double inv = ldexpl(1.0L, -shift);
    int NG = (cols + G - 1) / G;
    for (int r = 0; r < rows; r++) {
        long double acc = 0;
        for (int g = 0; g < NG; g++) {
            int n = g * G + G <= cols ? G : cols - g * G;
            const int32_t *h = counts + (size_t)r * cols + (size_t)g * G;
            const int32_t *xv = xq + (size_t)g * G;
            __int128 ia = 0;
            for (int k = 0; k < n; k++) ia += (__int128)h[k] * (__int128)xv[k];
            acc += (long double)ia * (long double)gs[(size_t)r * NG + g] * inv;
        }
        y[r] = (double)acc;
    }
}

#endif /* F_WIDE_H */
