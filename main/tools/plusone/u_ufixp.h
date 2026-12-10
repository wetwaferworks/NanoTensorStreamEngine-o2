/* u_ufixp.h - fixed-point (integer) GEMV lane for NTSE uniform packs (U12 / U16).
 * Crew N research header (Comprehensive Performance Review Specification sections
 * 3-5, 2026-12-10): the uniform-family counterpart of u_cback.h's cb_fixp_* lane,
 * built to the same standards so the conversion experiment compares lanes, not
 * disciplines. NOT wired into any production tool; research only.
 *
 * Uniform semantics (u_pack.h): value = (code - off) * sd, off = 2^(b-1),
 * sd = float(stored binary16 group scale), groups of UP_G = 128 along a row.
 * The lane: activations quantized once per vector to Q-format int32 (the caller
 * uses u_cback.h's cb_fixp_quantize; quantization is format-agnostic), counts
 * accumulated in int64 per group, group scale folded once per group in double:
 *     acc += ia * sd * 2^-shift,  ia = sum_k (code_k - off) * xq_k  (exact).
 * The only differences from cb_fixp are the fold (sd * 2^-shift here; cb_fixp
 * folds (sd/step) * 2^-shift for UDEC's decimal step) and the count source
 * (code - off here; code - hmax there). Same accumulation order (group order,
 * in-group order), same double fold sequence.
 *
 * ---- Safety envelope (derived, not assumed; same form as cb_fixp_check) ----
 * Let H = qmax (2047 at U12, 32767 at U16), XQ = max |xq|, G = products per
 * int64 run (here G = group length <= UP_G = 128). Overflow is impossible iff
 *     G * H * XQ <= INT64_MAX.
 * uf_fixp_check evaluates this in __int128 exactly; the checked entry refuses
 * (UF_ERR_ENVELOPE) outside it and writes nothing. At Q24 full-range XQ
 * (2^31 - 1):
 *     U12 per-group: 128 * 2047  * (2^31-1) = 5.63e14 <= 9.22e18 (headroom ~16,000x)
 *     U16 per-group: 128 * 32767 * (2^31-1) = 9.01e15 <= 9.22e18 (headroom ~1,024x)
 * Whole-row runs are NOT the shipped discipline; at U16/Q24 full range a
 * whole-row run stays legal only while cols * 32767 * (2^31-1) <= INT64_MAX,
 * i.e. cols <= ~143,000; the per-group fold is used regardless.
 *
 * Determinism: integer partial sums are exact, so the lane is bit-identical to
 * itself across thread counts (rows are independent; per-row sums are exact
 * integers folded in a fixed group order). It is tolerance-equivalent (class 3)
 * to the fp32/fp64 decode lanes, not bit-identical to them.
 *
 * Pure C99 + u_pack.h + u_x12.h. Direction by JD. Implementation by Elfie
 * (Muse Wonder), Crew N. */
#ifndef U_UFIXP_H
#define U_UFIXP_H
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "u_pack.h"
#include "u_x12.h"

#define UF_OK 0
#define UF_ERR_WIDTH (-1)     /* bits not in {4, 6, 8, 12, 16} */
#define UF_ERR_ENVELOPE (-2)  /* fixed-point safety envelope would be exceeded */
#define UF_ERR_ARG (-3)       /* null pointer / non-positive dimension */

/* ---- the envelope check: 1 if an int64 accumulating run_len products of
 * |q| <= qmax and |xq| <= xq_absmax cannot overflow, else 0. Exact (__int128).
 * Identical in form to cb_fixp_check. ---- */
static inline int uf_fixp_check(int qmax, int64_t run_len, int64_t xq_absmax) {
    __int128 worst = (__int128)run_len * (__int128)qmax * (__int128)xq_absmax;
    return worst <= (__int128)INT64_MAX;
}

/* ---- fixed-point accumulation, scalar (unchecked entry; caller ran the check) ----
 * Per group: ia = sum_k (code_k - off) * xq_k in int64 (exact); fold
 * acc += ia * sd * 2^-shift in double. U12 groups are unpacked to a count tile
 * once per group via the x12 machinery (the U12 stream layout is byte-identical
 * to UDEC12's; the tile subtract is off = 2048 here, hmax = 999 there). U16
 * groups read aligned 2-byte codes inline. Other widths take the generic
 * up_get path. */
static inline int uf_fixp_gemv_raw(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
                                   const int32_t *xq, int shift, float *y) {
    int NG = (cols + UP_G - 1) / UP_G, GB = up_gbytes(bits);
    int off = up_off(bits);
    if (!(bits == 4 || bits == 6 || bits == 8 || bits == 12 || bits == 16)) return UF_ERR_WIDTH;
    double inv = ldexp(1.0, -shift);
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
                x12_unpack_auto(gp, n, tile, off);
                ia = x12_dot_tile(tile, xg, n);
            } else if (bits == 16) {
                for (int k = 0; k < n; k++)
                    ia += (int64_t)((int)((unsigned)gp[2 * k] | ((unsigned)gp[2 * k + 1] << 8)) - off) * (int64_t)xg[k];
            } else {
                for (int k = 0; k < n; k++)
                    ia += (int64_t)((int)up_get(bits, gp, k) - off) * (int64_t)xg[k];
            }
            double gs = rs[g] ? (double)up_h2f(rs[g]) : 0.0;
            acc += (double)ia * gs * inv;
        }
        y[r] = (float)acc;
    }
    return UF_OK;
}

/* ---- checked entry: verifies the per-group envelope from the caller's stated
 * xq_absmax before touching data; on refusal writes nothing. ---- */
static inline int uf_fixp_gemv(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
                               const int32_t *xq, int shift, int64_t xq_absmax, float *y) {
    if (!(bits == 4 || bits == 6 || bits == 8 || bits == 12 || bits == 16)) return UF_ERR_WIDTH;
    if (!codes || !scales || !xq || !y || rows <= 0 || cols <= 0) return UF_ERR_ARG;
    int run = cols < UP_G ? cols : UP_G;
    if (!uf_fixp_check(up_qmax(bits), run, xq_absmax)) return UF_ERR_ENVELOPE;
    return uf_fixp_gemv_raw(codes, scales, rows, cols, bits, xq, shift, y);
}

#endif /* U_UFIXP_H */
