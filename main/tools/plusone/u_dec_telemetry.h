/* u_dec_telemetry.h - quantization telemetry, strict group-loss mode, and the upward-rounded
 * scale experiment vehicle (hardening directive sections 6.1 and 6.2; Crew A, 2026-12-10).
 *
 * Section 6.1: ud_telemetry_row analyzes a completed quantization (the source row beside the
 * codes and scales the production quantizer produced) and counts, per row, accumulated into
 * the caller's ud_telemetry:
 *   groups            every group processed, full and short
 *   zero_groups       genuinely zero groups: source max == 0 (stored scale f16(1.0), all
 *                     zero codes, by the format's rule)
 *   underflow_groups  groups LOST to scale underflow: source max > 0 but the stored scale is
 *                     0, so the group decodes to all zeros whatever its weights were (spec
 *                     finding F2, the format's one silent data-loss path). Kept strictly
 *                     separate from zero_groups: a lost group is not a zero group.
 *   subnormal_scales  stored scales that are binary16 subnormals (exponent field 0, mantissa
 *                     nonzero): representable, but with relative error far worse than 2^-11
 *   saturated_scales  stored scales at the binary16 saturation value 0x7bff (65504): the
 *                     ideal scale exceeded binary16 range and was clamped by up_f2h
 *   clamped_weights   weights whose unclamped rounded count fell outside +-hmax against the
 *                     stored scale and were clamped (spec finding F8: routine at the group
 *                     maximum whenever the scale rounded down). Recomputed with the
 *                     quantizer's own arithmetic, so the count is exact, not sampled.
 *   weights           real weights processed (padding excluded)
 *   max_err, sse      only in diagnostic mode: max |decode - source| and the squared-error
 *                     sum over the real weights, computed with the decoder's own arithmetic
 *                     (count * fl32(sd / step)).
 * ud_quant_row_telemetry validates like the checked interface, quantizes with the production
 * quantizer, and analyzes. With strict != 0 it first pre-scans the group maxima and REFUSES
 * (outputs untouched, -1 with a reason) if any group would be lost to scale underflow: the
 * strict no-unintended-total-group-loss mode of directive 6.1.
 *
 * Section 6.2 (EXPERIMENT, not adopted): ud_f2h_ceil rounds a positive scale UP to the
 * smallest binary16 not below the ideal value, where up_f2h rounds to nearest. Because the
 * counts are computed against the stored scale, a scale that never rounds down should leave
 * the group maximum's ideal count at or below hmax and eliminate the F8 clamp term; the cost
 * is a coarser effective grid for every other weight in the group. ud_quant_row_scale_mode
 * quantizes with either scale rule (ceil_scale 0 = the production round-to-nearest rule,
 * reproduced byte-for-byte; 1 = the upward rule) so the trade-off can be measured on
 * identical data (u_scale_ceil_experiment.c). Adoption is a separate, later decision; the
 * production quantizers in u_dec.h are unchanged.
 *
 * Direction by JD. Implementation by Elfie (Muse Wonder). */
#ifndef U_DEC_TELEMETRY_H
#define U_DEC_TELEMETRY_H
#include "u_dec.h"
#include "u_dec_checked.h"

typedef struct {
    uint64_t groups, zero_groups, underflow_groups, subnormal_scales, saturated_scales;
    uint64_t clamped_weights, weights;
    double max_err, sse;
} ud_telemetry;
static inline void ud_telemetry_reset(ud_telemetry *tm) { memset(tm, 0, sizeof *tm); }

/* Analyze one quantized row. Returns 0, or -1 on an unsupported width (tm untouched then). */
static inline int ud_telemetry_row(const float *w, int cols, int bits, const uint8_t *codes, const uint16_t *scales, int diagnostic, ud_telemetry *tm) {
    if (!ud_width_ok(bits)) return -1;
    int hmax = ud_hmax(bits), step = ud_step(bits), GB = ud_gbytes(bits), NG = (cols + UP_G - 1) / UP_G;
    for (int gi = 0; gi < NG; gi++) {
        const float *s0 = w + (size_t)gi * UP_G; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G; float m = 0.f;
        for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
        uint16_t h = scales[gi];
        tm->groups++;
        if (m == 0.f) tm->zero_groups++;
        else if (h == 0) tm->underflow_groups++;
        else {
            if ((h & 0x7c00u) == 0 && (h & 0x3ffu) != 0) tm->subnormal_scales++;
            if (h == 0x7bffu) tm->saturated_scales++;
        }
        float sd = h ? up_h2f(h) : 0.f;
        if (sd > 0.f) {
            const uint8_t *gp = codes + (size_t)gi * GB;
            float gm = sd / (float)step;
            for (int k = 0; k < n; k++) {
                float q = rintf((s0[k] / sd) * (float)step);
                if (q > (float)hmax || q < -(float)hmax) tm->clamped_weights++;
                if (diagnostic) { double e = (double)((int)ud_get(bits, gp, k) - hmax) * gm - s0[k]; if (fabs(e) > tm->max_err) tm->max_err = fabs(e); tm->sse += e * e; }
            }
        }
        tm->weights += (uint64_t)n;
    }
    return 0;
}
/* Checked quantize + telemetry. strict != 0 refuses (outputs untouched) when any group
 * would be lost to scale underflow. 0 on success, -1 with a reason otherwise. */
static inline int ud_quant_row_telemetry(const float *w, int cols, int bits, uint8_t *codes, uint16_t *scales, int strict, int diagnostic, ud_telemetry *tm, char *why, size_t wl) {
    if (!w || !codes || !scales || !tm) { snprintf(why, wl, "null buffer"); return -1; }
    if (!ud_width_ok(bits)) { snprintf(why, wl, "UDEC bits %d, not 8, 12 or 16", bits); return -1; }
    if (cols <= 0) { snprintf(why, wl, "cols %d, must be positive", cols); return -1; }
    for (int k = 0; k < cols; k++) if (!isfinite(w[k])) { snprintf(why, wl, "weight %d is not finite", k); return -1; }
    if (strict) {
        float vmax = ud_vmax(bits); int NG = (cols + UP_G - 1) / UP_G;
        for (int gi = 0; gi < NG; gi++) {
            const float *s0 = w + (size_t)gi * UP_G; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G; float m = 0.f;
            for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
            if (m > 0.f && up_f2h(m / vmax) == 0) { snprintf(why, wl, "strict mode: group %d (max %g) would be lost to scale underflow", gi, (double)m); return -1; }
        }
    }
    ud_quant_row(w, cols, bits, codes, scales);
    ud_telemetry_row(w, cols, bits, codes, scales, diagnostic, tm);
    return 0;
}

/* ---- sfmt 2 (binary32 scales) telemetry twin (Crew I, 2026-12-10, directive
 * section 4) ----
 * ud_telemetry_row_f32 analyzes a quantization produced by the binary32-scale
 * quantizers (ud_quant_row_f32) under the same accounting as ud_telemetry_row,
 * so the section 6.1 distinctions stay meaningful across the format change:
 *   zero_groups       genuinely zero groups (source max == 0; stored scale 1.0,
 *                     zero codes), exactly as in sfmt 1
 *   underflow_groups  groups lost to scale underflow (source max > 0, stored
 *                     scale 0). Under binary32 storage the cliff sits at the
 *                     float subnormal floor instead of the binary16 one, some
 *                     38 orders of magnitude lower; the class is kept distinct
 *                     from zero_groups so a lost group is never read as a zero
 *                     group in either format
 *   subnormal_scales  stored scales that are binary32 subnormals
 *   saturated_scales  always 0 here: binary32 storage has no saturation ceiling
 *                     in the representable weight range (an ideal scale past
 *                     float range would be an input-magnitude problem the
 *                     checked boundary refuses before quantization)
 *   clamped_weights   recomputed with the sfmt 2 quantizer's own arithmetic
 *                     (count against the exact stored scale), as in sfmt 1 */
static inline int ud_telemetry_row_f32(const float *w, int cols, int bits, const uint8_t *codes, const float *scales, int diagnostic, ud_telemetry *tm) {
    if (!ud_width_ok(bits)) return -1;
    int hmax = ud_hmax(bits), step = ud_step(bits), GB = ud_gbytes(bits), NG = (cols + UP_G - 1) / UP_G;
    for (int gi = 0; gi < NG; gi++) {
        const float *s0 = w + (size_t)gi * UP_G; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G; float m = 0.f;
        for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
        float sd = scales[gi];
        tm->groups++;
        if (m == 0.f) tm->zero_groups++;
        else if (sd == 0.f) tm->underflow_groups++;
        else if (fpclassify(sd) == FP_SUBNORMAL) tm->subnormal_scales++;
        if (sd > 0.f) {
            const uint8_t *gp = codes + (size_t)gi * GB;
            float gm = sd / (float)step;
            for (int k = 0; k < n; k++) {
                float q = rintf((s0[k] / sd) * (float)step);
                if (q > (float)hmax || q < -(float)hmax) tm->clamped_weights++;
                if (diagnostic) { double e = (double)((int)ud_get(bits, gp, k) - hmax) * gm - s0[k]; if (fabs(e) > tm->max_err) tm->max_err = fabs(e); tm->sse += e * e; }
            }
        }
        tm->weights += (uint64_t)n;
    }
    return 0;
}
/* Checked quantize + telemetry for the binary32-scale path. strict != 0 refuses
 * (outputs untouched, -1 with a reason) if any group would be lost to scale
 * underflow at the binary32 cliff. 0 on success, -1 with a reason otherwise. */
static inline int ud_quant_row_telemetry_f32(const float *w, int cols, int bits, uint8_t *codes, float *scales, int strict, int diagnostic, ud_telemetry *tm, char *why, size_t wl) {
    if (!w || !codes || !scales || !tm) { snprintf(why, wl, "null buffer"); return -1; }
    if (!ud_width_ok(bits)) { snprintf(why, wl, "UDEC bits %d, not 8, 12 or 16", bits); return -1; }
    if (cols <= 0) { snprintf(why, wl, "cols %d, must be positive", cols); return -1; }
    for (int k = 0; k < cols; k++) if (!isfinite(w[k])) { snprintf(why, wl, "weight %d is not finite", k); return -1; }
    if (strict) {
        float vmax = ud_vmax(bits); int NG = (cols + UP_G - 1) / UP_G;
        for (int gi = 0; gi < NG; gi++) {
            const float *s0 = w + (size_t)gi * UP_G; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G; float m = 0.f;
            for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
            if (m > 0.f && !(m / vmax > 0.f)) { snprintf(why, wl, "strict mode: group %d (max %g) would be lost to scale underflow", gi, (double)m); return -1; }
        }
    }
    ud_quant_row_f32(w, cols, bits, codes, scales);
    ud_telemetry_row_f32(w, cols, bits, codes, scales, diagnostic, tm);
    return 0;
}

/* ---- section 6.2 experiment: upward-rounded scale selection ---- */
/* Smallest binary16 not below s. Precondition: s > 0 and finite (other inputs get up_f2h's
 * answer). Pattern increment is exact for non-negative binary16 patterns, subnormals
 * included; at the 0x7bff saturation ceiling the value stays 65504, which can still be below
 * an enormous s (documented: the ceiling is the format's, shared with the RNE rule). */
static inline uint16_t ud_f2h_ceil(float s) {
    if (!(s > 0.f) || !isfinite(s)) return up_f2h(s);
    uint16_t h = up_f2h(s);
    if (up_h2f(h) < s && h < 0x7bffu) h++;
    return h;
}
/* Quantize one row with a chosen scale rule: ceil_scale 0 = production round-to-nearest
 * (byte-identical to ud_quant_row; the experiment harness proves this before trusting the
 * comparison), 1 = upward-rounded scales. Preconditions as for ud_quant_row: finite inputs,
 * a supported width (an unsupported width writes nothing, via the ud_put dispatch). */
static inline void ud_quant_row_scale_mode(const float *w, int cols, int bits, int ceil_scale, uint8_t *codes, uint16_t *scales) {
    if (!ud_width_ok(bits)) return;
    int hmax = ud_hmax(bits), step = ud_step(bits), GB = ud_gbytes(bits); float vmax = ud_vmax(bits);
    int NG = (cols + UP_G - 1) / UP_G;
    for (int gi = 0; gi < NG; gi++) {
        const float *s0 = w + (size_t)gi * UP_G; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G; float m = 0.f;
        for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
        float s = m > 0.f ? m / vmax : 1.f; uint16_t h = ceil_scale ? ud_f2h_ceil(s) : up_f2h(s); float sd = up_h2f(h);
        int zs = !(sd > 0.f);
        scales[gi] = zs ? (uint16_t)0 : h;
        uint8_t *gp = codes + (size_t)gi * GB;
        for (int k = 0; k < UP_G; k++) {
            int cnt = 0;
            if (k < n && !zs) { float q = rintf((s0[k] / sd) * (float)step); if (q > (float)hmax) q = (float)hmax; if (q < -(float)hmax) q = -(float)hmax; cnt = (int)q; }
            ud_put(bits, gp, k, (unsigned)(cnt + hmax));
        }
    }
}
#endif
