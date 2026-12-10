/* u_dec.h - UDEC: JD's decimal pack family (UDEC8 / UDEC12 / UDEC16) inside the .nq2 container
 * (design session 2026-12-07; full specification: research/docs/UDEC-FORMAT.md).
 *
 * The number: a signed decimal value written the way a person writes it: an integer part and
 * decimal places, every step an exact decimal step.
 *   UDEC8 : +-D.F    one integer digit, one decimal place,  steps of 0.1,  tenths count
 *           t in [-99, +99], 199 values, one byte per code.
 *   UDEC12: +-D.DD   one integer digit, two decimal places, steps of 0.01, hundredths count
 *           h in [-999, +999], 1999 values, 12-bit codes.
 *   UDEC16: +-DD.DD  two integer digits, two decimal places, steps of 0.01, hundredths count
 *           h in [-9999, +9999], 19999 values, 16-bit codes (a plain uint16 stream).
 * The fraction counts .01..09 in JD's notation and .10 rolls over: the fraction resets and the
 * digit counts up (or borrows, counting down). Odometer arithmetic.
 *
 * Why: 0.1 and 0.01 are exact here. A binary float approximates 0.1 and its step size grows with
 * magnitude (fp8 e4m3 steps by 0.5 at 8.0); a UDEC value steps by exactly its decimal step
 * everywhere in its range. The trade is range: no tiny end, no huge end, and the decimal digits
 * use fewer codes than the field holds (199 of 256, 1999 of 4096, 19999 of 65536), so at equal
 * bit width an integer format carries more levels (about 1.28x / 2.05x / 3.28x). What the
 * unused codes buy is exact decimal steps, and (see the DTC note below) digit factoring.
 *
 * Encoding note (the one compromise, flagged to JD 2026-12-07): a signed digit -9..+9 is 19
 * states and a nibble holds 16, so the digits cannot sit in literal BCD nibbles with the sign
 * on the digit. The stored code is instead the signed count (t or h) in offset binary:
 * code = count + hmax, range 0..2*hmax; the zero code is hmax. The digit and fraction views
 * below recover JD's digits exactly.
 *
 * Grouped quantization mirrors u_pack.h: per group of UP_G (128) weights along a row, one
 * scale sd = max|w| / vmax (vmax = 9.9 / 9.99 / 99.99); a group whose scale underflows its
 * storage format to zero is stored with scale 0 and every code = the zero code. The scale
 * storage format is the container's sfmt slot: 1 = binary16, stored RNE (the original
 * format); 2 = binary32, stored exactly (adopted 2026-12-10, Crew I, under Gizmo's
 * Integration and Verification Directive section 4 as authorized by JD: Crew D's section
 * 6.3 measurements showed the binary16 scale is the fidelity wound at UDEC16, 7,209 clamped
 * weights and a 152x near-zero collapse that binary32 removes). The row quantizers and
 * decoders below are the binary16 forms; the binary32 forms carry the _f32 suffix and the
 * same names otherwise. Both compute counts against the scale AS STORED (the binary16
 * forms against the RNE-rounded value, the binary32 forms against the exact float), so a
 * pack decodes identically wherever it is read.
 *   code_k = rint((w_k / sd) * step) clamped to [-hmax, +hmax], step = 10 (UDEC8) or 100.
 *   decode w'_k = (code_k - hmax) / step * sd.
 * Byte packing within a group (16 * bits bytes: 128 / 192 / 256):
 *   UDEC8 : byte k = code k.
 *   UDEC12: little-endian 12-bit stream, code k at bits 12k..12k+11 (the u_pack.h U6 style).
 *   UDEC16: uint16 little-endian stream, code k in bytes 2k..2k+1.
 * A short last group's missing weights are padded with the zero code.
 *
 * Container: .nq2 version 3, block 128, flags 32 (the UDEC family; the uniform reader requires
 * flags 8 and the plus-one reader flags 16, and both refuse these files). The header layout is
 * the uniform family's, field for field: after the common prefix (magic, version, block,
 * entries = 1 << bits, totals, tensor count, per-tensor group counts, generation, flags) come
 * six u32 slots: bits, qmax slot = hmax, offset slot = hmax, scale format (1 = binary16
 * scales, 2 = binary32 scales; any other value is refused by name, never reinterpreted),
 * alignment 256, reserved 0; then the body offset and the tensor table (name, rows, cols,
 * groups, code offset/bytes, scale offset/bytes). Generation chain: FNV-1a from UP_FNV0 over the tag "NQ2D",
 * bits, tensor count, then per tensor (name, rows, cols), then per tensor its codes and scales.
 *
 * DTC: a UDEC code is a count of decimal digits, h = sum over places of digit * place, so Split
 * Dense Tensor Compute (Split DTC, u_dtc_dec.c) factors the table by digit place: 2 / 3 / 4
 * tables of 10 entries per activation (20 / 30 / 40 entries) instead of one table of
 * 199 / 1999 / 19999.
 *
 * Hardening contracts (2026-12-10, Crew A, per Gizmo's Implementation Hardening Directive,
 * answering spec findings F2/F3/F4/F6/F7/F8): the contracts below are now explicit and tested
 * (u_dec_hardening_test.c). udec12_put OVERWRITES its field (the old OR-into-buffer semantics
 * survive only as udec12_put_or, a named fast path for known-cleared buffers). The width-generic
 * helpers reject unsupported widths explicitly: sentinel returns from ud_hmax / ud_step /
 * ud_vmax / ud_nplaces / ud_gbytes, UD_INVALID_CODE from ud_get, and no-write no-ops from
 * ud_put / ud_quant_row / ud_decode_row; nothing silently dispatches to the UDEC16 path anymore.
 * The row quantizers in this header are the UNCHECKED internal fast path: their precondition
 * (finite inputs, a supported width) is enforced by the checked public interface in
 * u_dec_checked.h, which also carries the validated-pack boundary; quantization telemetry and
 * the strict no-group-loss mode live in u_dec_telemetry.h. Neutral (all-zero-value) code
 * buffers are produced by ud_codes_fill_neutral below: a zero-FILLED buffer is count -hmax in
 * every slot, not zero.
 * Direction by JD. Implementation by Elfie (Muse Wonder). */
#ifndef U_DEC_H
#define U_DEC_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "u_pack.h"   /* UP_G, UP_ALIGN, UP_FNV0, up_f2h, up_h2f, up_fnv */

#define UD_FLAG_DECIMAL 32u

/* ---- scale storage formats (the container's sfmt slot) ---- */
/* 1 = binary16 scales (the original format), 2 = binary32 scales (adopted 2026-12-10,
 * Crew I, directive section 4, JD-authorized). Every other value is unsupported and is
 * refused by name at open time; no reader in this family reinterprets a scale payload
 * under a format other than the one the header declares. ud_sbytes_pg is the stored
 * bytes per group scale under a format, or -1 for an unsupported format. */
#define UD_SFMT_F16 1
#define UD_SFMT_F32 2
static inline int ud_sfmt_ok(int sfmt) { return sfmt == UD_SFMT_F16 || sfmt == UD_SFMT_F32; }
static inline int ud_sbytes_pg(int sfmt) { return sfmt == UD_SFMT_F16 ? 2 : sfmt == UD_SFMT_F32 ? 4 : -1; }
/* The value of group g's scale under whichever storage format the buffer holds. */
static inline float ud_scale_value(const void *scales, int sfmt, uint64_t g) {
    if (sfmt == UD_SFMT_F32) return ((const float *)scales)[g];
    return up_h2f(((const uint16_t *)scales)[g]);
}

/* ---- the number, per width ---- */
/* Width contract (hardening directive section 4.2): the only supported widths are 8, 12 and
 * 16. Every width-generic helper below answers an unsupported width with an explicit,
 * documented invalid result (a sentinel return, UD_INVALID_CODE, or a no-write no-op); no
 * helper silently substitutes another width's representation. ud_width_ok is the predicate
 * the checked interfaces (u_dec_checked.h) gate on. */
static inline int ud_width_ok(int bits) { return bits == 8 || bits == 12 || bits == 16; }
static inline int ud_hmax(int bits) { return bits == 8 ? 99 : bits == 12 ? 999 : bits == 16 ? 9999 : -1; }   /* -1: invalid width */
static inline int ud_step(int bits) { return bits == 8 ? 10 : (bits == 12 || bits == 16) ? 100 : -1; }      /* -1: invalid width */
static inline float ud_vmax(int bits) { return bits == 8 ? 9.9f : bits == 12 ? 9.99f : bits == 16 ? 99.99f : 0.f; }   /* 0: invalid width */
static inline int ud_gbytes(int bits) { return ud_width_ok(bits) ? 16 * bits : -1; }   /* 128 / 192 / 256 at 8 / 12 / 16; -1: invalid width (was 16*bits for ANY width, e.g. 64 at bits=4) */
static inline int ud_nplaces(int bits) { return bits == 8 ? 2 : bits == 12 ? 3 : bits == 16 ? 4 : 0; }       /* 0: invalid width */

/* ---- UDEC8: the decimal byte ---- */
#define UDEC_TMAX 99
static inline int udec_clamp_t(int t) { return t > UDEC_TMAX ? UDEC_TMAX : (t < -UDEC_TMAX ? -UDEC_TMAX : t); }
/* value <-> byte */
static inline uint8_t udec_encode(float v) { if (!(v >= -9.9f)) v = -9.9f; if (v > 9.9f) v = 9.9f; return (uint8_t)(udec_clamp_t((int)rintf(v * 10.f)) + UDEC_TMAX); }   /* clamp in the float domain first: the cast of an out-of-range or non-finite rintf result would be UB */
static inline float   udec_decode(uint8_t c) { return ((int)c - UDEC_TMAX) / 10.f; }
/* digit views: sign of the value, digit 0..9, fraction 0..9 */
static inline int udec_sign(uint8_t c)  { return (int)c - UDEC_TMAX < 0 ? -1 : 1; }
static inline int udec_digit(uint8_t c) { int t = (int)c - UDEC_TMAX; return (t < 0 ? -t : t) / 10; }
static inline int udec_frac(uint8_t c)  { int t = (int)c - UDEC_TMAX; return (t < 0 ? -t : t) % 10; }
/* odometer add: add a tenths count, saturating at +-9.9. The .10 rollover is
 * inherent: t is the tenths count, so 0.9 + 0.1 lands on t = 10 = 1.0. */
static inline uint8_t udec_add_t(uint8_t c, int dt) { long long t = (long long)((int)c - UDEC_TMAX) + dt; if (t > UDEC_TMAX) t = UDEC_TMAX; if (t < -UDEC_TMAX) t = -UDEC_TMAX; return (uint8_t)((int)t + UDEC_TMAX); }   /* widened: a dt near INT_MAX would overflow int before the clamp */
/* Quantize one row into UDEC bytes (one per weight) + one binary16 scale per
 * group of UP_G, mirroring up_quant_row's structure.
 * PRECONDITION (all three row quantizers in this header; spec finding F6): every input value
 * is finite. A NaN reaching the (int) cast of a rintf result here would be undefined behavior.
 * Finite magnitude is NOT restricted: since 2026-12-10 the counts are clamped in the float
 * domain before the cast (the udec_encode discipline), so no finite value, however large,
 * reaches an out-of-range cast; huge values saturate their group's scale at 65504 and clamp
 * their counts, definedly. This is the unchecked internal fast path; the checked public
 * interface that enforces the finiteness precondition is ud_quant_row_checked
 * (u_dec_checked.h). */
static inline void udec_quant_row(const float *w, int cols, uint8_t *codes, uint16_t *scales) {
    int NG = (cols + UP_G - 1) / UP_G;
    for (int gi = 0; gi < NG; gi++) {
        const float *s0 = w + (size_t)gi * UP_G; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G; float m = 0.f;
        for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
        float s = m > 0.f ? m / 9.9f : 1.f; uint16_t h = up_f2h(s); float sd = up_h2f(h);
        int zs = !(sd > 0.f);
        scales[gi] = zs ? (uint16_t)0 : h;
        uint8_t *gp = codes + (size_t)gi * UP_G;
        for (int k = 0; k < UP_G; k++) {
            int t = 0;
            if (k < n && !zs) { float q = rintf((s0[k] / sd) * 10.f); if (q > 99.f) q = 99.f; if (q < -99.f) q = -99.f; t = (int)q; }   /* clamp in the float domain first (the udec_encode discipline): with a saturated scale (sd = 65504) and a huge finite weight the unclamped count can exceed int range, and casting it would be UB; the float clamp is bit-identical wherever the old cast was defined */
            gp[k] = (uint8_t)(t + UDEC_TMAX);
        }
    }
}
static inline void udec_decode_row(const uint8_t *codes, const uint16_t *scales, int cols, float *out) {
    int NG = (cols + UP_G - 1) / UP_G;
    for (int gi = 0; gi < NG; gi++) {
        float sd = scales[gi] ? up_h2f(scales[gi]) : 0.f;
        float gm = sd / 10.f;   /* the step folds into the group multiplier: one divide per group, not per weight */
        const uint8_t *gp = codes + (size_t)gi * UP_G;
        int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G;
        for (int k = 0; k < n; k++) out[(size_t)gi * UP_G + k] = ((int)gp[k] - UDEC_TMAX) * gm;
    }
}

/* ---- UDEC12 ---- */
#define UDEC12_HMAX 999
static inline int udec12_clamp_h(int h) { return h > UDEC12_HMAX ? UDEC12_HMAX : (h < -UDEC12_HMAX ? -UDEC12_HMAX : h); }
static inline int udec12_digit(int h) { return (h < 0 ? -h : h) / 100; }
static inline int udec12_frac(int h)  { return (h < 0 ? -h : h) % 100; }
/* udec12_put: OVERWRITE-safe field write (hardening directive section 4.1). Clears exactly the
 * 12-bit field at slot k, preserves every adjacent field, takes the code modulo 4096, and
 * touches only the field's own bytes (by, by+1, and by+2 only when the field straddles into
 * it, sh > 4; at k = 127, sh = 4, so the last group byte touched is 191 of 192). Before
 * 2026-12-10 this function OR-ed into the buffer: put(0xabc) then put(0x123) at one slot read
 * back 0xbbf, and the quantizer's memset was load-bearing. That semantics was the F4 defect;
 * it survives only as the explicitly named fast path below. */
static inline void udec12_put(uint8_t *gp, int k, unsigned c) {
    int bit = 12 * k, by = bit >> 3, sh = bit & 7;
    uint32_t w = (uint32_t)gp[by] | ((uint32_t)gp[by + 1] << 8) | (sh > 4 ? ((uint32_t)gp[by + 2] << 16) : 0u);
    w = (w & ~(0xfffu << sh)) | ((c & 4095u) << sh);
    gp[by] = (uint8_t)w; gp[by + 1] = (uint8_t)(w >> 8); if (sh > 4) gp[by + 2] = (uint8_t)(w >> 16);
}
/* udec12_put_or: the historical OR-accumulating write, kept as an internal fast path under an
 * explicit contract: the destination field MUST already hold zero (a memset-cleared or
 * neutral-managed buffer whose slot was never written). Writing a nonzero field with this
 * function yields the bitwise OR of old and new codes, by design of the fast path; callers
 * that cannot prove the precondition use udec12_put. The two semantics are never ambiguous:
 * the name states which one a call site gets. */
static inline void udec12_put_or(uint8_t *gp, int k, unsigned c) { int bit = 12 * k, by = bit >> 3, sh = bit & 7; gp[by] |= (uint8_t)(c << sh); gp[by + 1] |= (uint8_t)(c >> (8 - sh)); if (sh > 4) gp[by + 2] |= (uint8_t)(c >> (16 - sh)); }
static inline unsigned udec12_get(const uint8_t *gp, int k) { int bit = 12 * k, by = bit >> 3, sh = bit & 7; unsigned v = gp[by] >> sh; v |= (unsigned)gp[by + 1] << (8 - sh); if (sh > 4) v |= (unsigned)gp[by + 2] << (16 - sh); return v & 4095u; }
static inline void udec12_quant_row(const float *w, int cols, uint8_t *codes, uint16_t *scales) {
    int NG = (cols + UP_G - 1) / UP_G;
    memset(codes, 0, (size_t)NG * 192);
    for (int gi = 0; gi < NG; gi++) {
        const float *s0 = w + (size_t)gi * UP_G; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G; float m = 0.f;
        for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
        float s = m > 0.f ? m / 9.99f : 1.f; uint16_t h16 = up_f2h(s); float sd = up_h2f(h16);
        int zs = !(sd > 0.f);
        scales[gi] = zs ? (uint16_t)0 : h16;
        uint8_t *gp = codes + (size_t)gi * 192;
        for (int k = 0; k < UP_G; k++) {
            int hv = 0;
            if (k < n && !zs) { float q = rintf((s0[k] / sd) * 100.f); if (q > 999.f) q = 999.f; if (q < -999.f) q = -999.f; hv = (int)q; }   /* float-domain clamp before the cast, as in udec_quant_row: no finite magnitude can reach an out-of-range cast */
            udec12_put(gp, k, (unsigned)(hv + UDEC12_HMAX));
        }
    }
}
static inline void udec12_decode_row(const uint8_t *codes, const uint16_t *scales, int cols, float *out) {
    int NG = (cols + UP_G - 1) / UP_G;
    for (int gi = 0; gi < NG; gi++) {
        float sd = scales[gi] ? up_h2f(scales[gi]) : 0.f;
        float gm = sd / 100.f;   /* the step folds into the group multiplier: one divide per group, not per weight */
        const uint8_t *gp = codes + (size_t)gi * 192;
        int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G;
        for (int k = 0; k < n; k++) out[(size_t)gi * UP_G + k] = ((int)udec12_get(gp, k) - UDEC12_HMAX) * gm;
    }
}

/* ---- UDEC16 ---- */
#define UDEC16_HMAX 9999
static inline int udec16_clamp_h(int h) { return h > UDEC16_HMAX ? UDEC16_HMAX : (h < -UDEC16_HMAX ? -UDEC16_HMAX : h); }
static inline int udec16_digit(int h) { return (h < 0 ? -h : h) / 100; }        /* the two integer digits, 0..99 */
static inline int udec16_frac(int h)  { return (h < 0 ? -h : h) % 100; }        /* the two decimal digits, 0..99 */
static inline void udec16_put(uint8_t *gp, int k, unsigned c) { gp[2 * k] = (uint8_t)(c & 0xffu); gp[2 * k + 1] = (uint8_t)(c >> 8); }
static inline unsigned udec16_get(const uint8_t *gp, int k) { return (unsigned)gp[2 * k] | ((unsigned)gp[2 * k + 1] << 8); }
static inline void udec16_quant_row(const float *w, int cols, uint8_t *codes, uint16_t *scales) {
    int NG = (cols + UP_G - 1) / UP_G;
    for (int gi = 0; gi < NG; gi++) {
        const float *s0 = w + (size_t)gi * UP_G; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G; float m = 0.f;
        for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
        float s = m > 0.f ? m / 99.99f : 1.f; uint16_t h16 = up_f2h(s); float sd = up_h2f(h16);
        int zs = !(sd > 0.f);
        scales[gi] = zs ? (uint16_t)0 : h16;
        uint8_t *gp = codes + (size_t)gi * 256;
        for (int k = 0; k < UP_G; k++) {
            int hv = 0;
            if (k < n && !zs) { float q = rintf((s0[k] / sd) * 100.f); if (q > 9999.f) q = 9999.f; if (q < -9999.f) q = -9999.f; hv = (int)q; }   /* float-domain clamp before the cast, as in udec_quant_row: no finite magnitude can reach an out-of-range cast */
            udec16_put(gp, k, (unsigned)(hv + UDEC16_HMAX));
        }
    }
}
static inline void udec16_decode_row(const uint8_t *codes, const uint16_t *scales, int cols, float *out) {
    int NG = (cols + UP_G - 1) / UP_G;
    for (int gi = 0; gi < NG; gi++) {
        float sd = scales[gi] ? up_h2f(scales[gi]) : 0.f;
        float gm = sd / 100.f;   /* the step folds into the group multiplier: one divide per group, not per weight */
        const uint8_t *gp = codes + (size_t)gi * 256;
        int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G;
        for (int k = 0; k < n; k++) out[(size_t)gi * UP_G + k] = ((int)udec16_get(gp, k) - UDEC16_HMAX) * gm;
    }
}

/* ---- width-generic row access ---- */
/* Invalid-width behavior (hardening directive section 4.2; spec finding F7). Before 2026-12-10
 * every dispatcher below silently routed any width other than 8/12 to the UDEC16 path. Now:
 * ud_put / ud_quant_row / ud_decode_row write NOTHING on an unsupported width, and ud_get
 * returns UD_INVALID_CODE, a value no valid code can take (valid codes are 0..2*hmax <= 19998),
 * so a caller that range-checks its codes catches the misuse. Callers that need a status
 * return instead of these failure conventions use the checked interfaces in u_dec_checked.h. */
#define UD_INVALID_CODE 0xffffffffu
static inline void ud_put(int bits, uint8_t *gp, int k, unsigned c) {
    if (bits == 8) gp[k] = (uint8_t)c;
    else if (bits == 12) udec12_put(gp, k, c);
    else if (bits == 16) udec16_put(gp, k, c);
    /* unsupported width: no write */
}
static inline unsigned ud_get(int bits, const uint8_t *gp, int k) {
    if (bits == 8) return gp[k];
    if (bits == 12) return udec12_get(gp, k);
    if (bits == 16) return udec16_get(gp, k);
    return UD_INVALID_CODE;
}
static inline void ud_quant_row(const float *w, int cols, int bits, uint8_t *codes, uint16_t *scales) {
    if (bits == 8) udec_quant_row(w, cols, codes, scales);
    else if (bits == 12) udec12_quant_row(w, cols, codes, scales);
    else if (bits == 16) udec16_quant_row(w, cols, codes, scales);
    /* unsupported width: no write */
}
static inline void ud_decode_row(const uint8_t *codes, const uint16_t *scales, int cols, int bits, float *out) {
    if (bits == 8) udec_decode_row(codes, scales, cols, out);
    else if (bits == 12) udec12_decode_row(codes, scales, cols, out);
    else if (bits == 16) udec16_decode_row(codes, scales, cols, out);
    /* unsupported width: no write */
}
/* ---- binary32-scale row access (sfmt 2) ---- */
/* The sfmt 2 twins of the row quantizers and decoders above: identical count grids,
 * identical grouping, identical clamping discipline; only the scale storage differs.
 * The ideal scale s = max|w| / vmax is itself a float and is stored exactly, so the
 * counts are computed against s with no storage rounding at all (the binary16 forms
 * compute against the RNE-rounded value, which is where their scale error, the F8 clamp
 * term at the group maximum, and the subnormal underflow cliff come from). The zero-scale
 * path survives at the float cliff: a group whose ideal scale underflows binary32 to zero
 * (max|w| below roughly 1e-43) is stored with scale 0 and every code = the zero code,
 * the same documented loss rule as sfmt 1, at a threshold some 38 orders of magnitude
 * lower. A genuinely zero group (max == 0) stores scale 1.0 and zero codes, as in sfmt 1.
 * Preconditions as for the binary16 forms: finite inputs, a supported width (the generic
 * dispatchers write nothing on an unsupported width). */
static inline void udec_quant_row_f32(const float *w, int cols, uint8_t *codes, float *scales) {
    int NG = (cols + UP_G - 1) / UP_G;
    for (int gi = 0; gi < NG; gi++) {
        const float *s0 = w + (size_t)gi * UP_G; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G; float m = 0.f;
        for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
        float sd = m > 0.f ? m / 9.9f : 1.f;
        int zs = !(sd > 0.f);
        scales[gi] = zs ? 0.f : sd;
        uint8_t *gp = codes + (size_t)gi * UP_G;
        for (int k = 0; k < UP_G; k++) {
            int t = 0;
            if (k < n && !zs) { float q = rintf((s0[k] / sd) * 10.f); if (q > 99.f) q = 99.f; if (q < -99.f) q = -99.f; t = (int)q; }   /* float-domain clamp before the cast, as in udec_quant_row */
            gp[k] = (uint8_t)(t + UDEC_TMAX);
        }
    }
}
static inline void udec_decode_row_f32(const uint8_t *codes, const float *scales, int cols, float *out) {
    int NG = (cols + UP_G - 1) / UP_G;
    for (int gi = 0; gi < NG; gi++) {
        float gm = scales[gi] / 10.f;
        const uint8_t *gp = codes + (size_t)gi * UP_G;
        int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G;
        for (int k = 0; k < n; k++) out[(size_t)gi * UP_G + k] = ((int)gp[k] - UDEC_TMAX) * gm;
    }
}
static inline void udec12_quant_row_f32(const float *w, int cols, uint8_t *codes, float *scales) {
    int NG = (cols + UP_G - 1) / UP_G;
    memset(codes, 0, (size_t)NG * 192);
    for (int gi = 0; gi < NG; gi++) {
        const float *s0 = w + (size_t)gi * UP_G; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G; float m = 0.f;
        for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
        float sd = m > 0.f ? m / 9.99f : 1.f;
        int zs = !(sd > 0.f);
        scales[gi] = zs ? 0.f : sd;
        uint8_t *gp = codes + (size_t)gi * 192;
        for (int k = 0; k < UP_G; k++) {
            int hv = 0;
            if (k < n && !zs) { float q = rintf((s0[k] / sd) * 100.f); if (q > 999.f) q = 999.f; if (q < -999.f) q = -999.f; hv = (int)q; }   /* float-domain clamp before the cast, as in udec12_quant_row */
            udec12_put(gp, k, (unsigned)(hv + UDEC12_HMAX));
        }
    }
}
static inline void udec12_decode_row_f32(const uint8_t *codes, const float *scales, int cols, float *out) {
    int NG = (cols + UP_G - 1) / UP_G;
    for (int gi = 0; gi < NG; gi++) {
        float gm = scales[gi] / 100.f;
        const uint8_t *gp = codes + (size_t)gi * 192;
        int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G;
        for (int k = 0; k < n; k++) out[(size_t)gi * UP_G + k] = ((int)udec12_get(gp, k) - UDEC12_HMAX) * gm;
    }
}
static inline void udec16_quant_row_f32(const float *w, int cols, uint8_t *codes, float *scales) {
    int NG = (cols + UP_G - 1) / UP_G;
    for (int gi = 0; gi < NG; gi++) {
        const float *s0 = w + (size_t)gi * UP_G; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G; float m = 0.f;
        for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
        float sd = m > 0.f ? m / 99.99f : 1.f;
        int zs = !(sd > 0.f);
        scales[gi] = zs ? 0.f : sd;
        uint8_t *gp = codes + (size_t)gi * 256;
        for (int k = 0; k < UP_G; k++) {
            int hv = 0;
            if (k < n && !zs) { float q = rintf((s0[k] / sd) * 100.f); if (q > 9999.f) q = 9999.f; if (q < -9999.f) q = -9999.f; hv = (int)q; }   /* float-domain clamp before the cast, as in udec16_quant_row */
            udec16_put(gp, k, (unsigned)(hv + UDEC16_HMAX));
        }
    }
}
static inline void udec16_decode_row_f32(const uint8_t *codes, const float *scales, int cols, float *out) {
    int NG = (cols + UP_G - 1) / UP_G;
    for (int gi = 0; gi < NG; gi++) {
        float gm = scales[gi] / 100.f;
        const uint8_t *gp = codes + (size_t)gi * 256;
        int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G;
        for (int k = 0; k < n; k++) out[(size_t)gi * UP_G + k] = ((int)udec16_get(gp, k) - UDEC16_HMAX) * gm;
    }
}
static inline void ud_quant_row_f32(const float *w, int cols, int bits, uint8_t *codes, float *scales) {
    if (bits == 8) udec_quant_row_f32(w, cols, codes, scales);
    else if (bits == 12) udec12_quant_row_f32(w, cols, codes, scales);
    else if (bits == 16) udec16_quant_row_f32(w, cols, codes, scales);
    /* unsupported width: no write */
}
static inline void ud_decode_row_f32(const uint8_t *codes, const float *scales, int cols, int bits, float *out) {
    if (bits == 8) udec_decode_row_f32(codes, scales, cols, out);
    else if (bits == 12) udec12_decode_row_f32(codes, scales, cols, out);
    else if (bits == 16) udec16_decode_row_f32(codes, scales, cols, out);
    /* unsupported width: no write */
}
/* ---- neutral buffer initialization (hardening directive section 4.3) ---- */
/* The zero VALUE of every UDEC width is the offset code hmax (99 / 999 / 9999), so a buffer
 * cleared with memset or calloc does NOT hold zeros: byte 0 is code 0 = count -hmax, the most
 * negative value of the format (spec section 2). Any allocation, padding, recombination,
 * temporary-storage or partial-write path that needs a buffer of numerical zeros must fill it
 * with the zero code instead. ud_zero_code returns that code (or -1 on an invalid width);
 * ud_codes_fill_neutral fills ngroups whole group blocks (ud_gbytes(bits) bytes each) with
 * it and returns 0, or -1 on an invalid width (buffer untouched). Pair it with scales of 0
 * or f16(1.0) as the container rules require: a zero-scale group must carry all zero codes
 * (ud_check_tensor enforces exactly that), and a neutral-filled buffer with zero scales is a
 * well-formed all-zero payload, where a memset buffer is not. */
static inline int ud_zero_code(int bits) { return ud_hmax(bits); }
static inline int ud_codes_fill_neutral(int bits, uint8_t *codes, size_t ngroups) {
    if (!ud_width_ok(bits)) return -1;
    unsigned zc = (unsigned)ud_hmax(bits), GB = (unsigned)ud_gbytes(bits);
    for (size_t g = 0; g < ngroups; g++) { uint8_t *gp = codes + g * GB; for (int k = 0; k < UP_G; k++) ud_put(bits, gp, k, zc); }
    return 0;
}
/* 1 if every value in the row is finite (writers refuse NaN / Inf weights) */
static inline int ud_row_ok(const float *w, int cols) { for (int k = 0; k < cols; k++) if (!isfinite(w[k])) return 0; return 1; }

/* ---- container reader ---- */
typedef struct { char name[160]; uint32_t rows, cols, ngr; uint64_t coff, cbytes, soff, sbytes; } ud_tensor;
typedef struct { int bits, hmax, sfmt; uint32_t n; uint64_t gen, total_w, total_g, body, fsize; ud_tensor *t; char path[1024]; } ud_pack;
static inline uint64_t ud_al(uint64_t x) { return (x + UP_ALIGN - 1) / UP_ALIGN * UP_ALIGN; }
static inline uint64_t ud_gen_prefix(int bits, uint32_t n, const ud_tensor *T) {
    uint64_t g = up_fnv(UP_FNV0, "NQ2D", 4); uint32_t bb = (uint32_t)bits;
    g = up_fnv(g, &bb, 4); g = up_fnv(g, &n, 4);
    for (uint32_t i = 0; i < n; i++) { g = up_fnv(g, T[i].name, strlen(T[i].name)); g = up_fnv(g, &T[i].rows, 4); g = up_fnv(g, &T[i].cols, 4); }
    return g;
}
static inline uint64_t ud_hdr_size(uint32_t n, const ud_tensor *T) {
    uint64_t h = 4 + 4 * 3 + 8 * 2 + 4 + 8ull * n + 8 + 4 + 4 * 6 + 8;
    for (uint32_t i = 0; i < n; i++) h += 2 + strlen(T[i].name) + 4 * 3 + 8 * 4;
    return h;
}
#ifdef _WIN32
#define ud_seek _fseeki64
#define ud_tell _ftelli64
#else
#define ud_seek fseeko
#define ud_tell ftello
#endif
static inline void ud_close(ud_pack *P) { free(P->t); P->t = NULL; }
/* Open and validate a UDEC pack's header and tensor table. 0 on success, -1 with a plain-words reason. */
static inline int ud_open(ud_pack *P, const char *path, char *why, size_t wl) {
    memset(P, 0, sizeof *P); snprintf(P->path, sizeof P->path, "%s", path);
    FILE *f = fopen(path, "rb"); if (!f) { snprintf(why, wl, "cannot open %s", path); return -1; }
    ud_seek(f, 0, SEEK_END); P->fsize = (uint64_t)ud_tell(f); ud_seek(f, 0, SEEK_SET);
    char mg[4]; uint32_t ver, blk, ent, n, flags, bits, qmax, off, sfmt, aln, rsv; uint64_t tw, tg; uint64_t *gc = NULL;
#define UD_RD(p, s) if (fread(p, s, 1, f) != 1) { fclose(f); free(gc); ud_close(P); snprintf(why, wl, "%s: header truncated", path); return -1; }
#define UD_BAD(...) do { snprintf(why, wl, __VA_ARGS__); fclose(f); ud_close(P); return -1; } while (0)
    UD_RD(mg, 4); if (memcmp(mg, "NQ2\0", 4)) UD_BAD("%s: not an NQ2 stream", path);
    UD_RD(&ver, 4); UD_RD(&blk, 4); UD_RD(&ent, 4); UD_RD(&tw, 8); UD_RD(&tg, 8); UD_RD(&n, 4);
    if (ver != 3 || blk != UP_G) UD_BAD("%s: need version 3, block 128 (got %u, %u)", path, ver, blk);
    if (n == 0 || n > 100000) UD_BAD("%s: tensor count %u out of range", path, n);
    if ((uint64_t)n * 8 > P->fsize) UD_BAD("%s: tensor count %u larger than the file", path, n);
    P->n = n; P->total_w = tw; P->total_g = tg; P->t = (ud_tensor *)calloc(n, sizeof(ud_tensor));
    gc = (uint64_t *)calloc(n, 8); if (!P->t || !gc) { free(gc); gc = NULL; UD_BAD("%s: out of memory", path); }
    for (uint32_t i = 0; i < n; i++) if (fread(&gc[i], 8, 1, f) != 1) { free(gc); UD_BAD("%s: header truncated", path); }
    UD_RD(&P->gen, 8); UD_RD(&flags, 4);
    if (flags != UD_FLAG_DECIMAL) { free(gc); UD_BAD("%s: flags %u, not a UDEC family (flag 32) pack", path, flags); }
    UD_RD(&bits, 4); UD_RD(&qmax, 4); UD_RD(&off, 4); UD_RD(&sfmt, 4); UD_RD(&aln, 4); UD_RD(&rsv, 4); UD_RD(&P->body, 8);
    if (!(bits == 8 || bits == 12 || bits == 16)) { free(gc); UD_BAD("%s: UDEC bits %u, not 8, 12 or 16", path, bits); }
    if (!ud_sfmt_ok((int)sfmt)) { free(gc); UD_BAD("%s: scale format %u unsupported (this reader accepts 1 = binary16 scales and 2 = binary32 scales; the scale payload is never reinterpreted under another format)", path, sfmt); }
    if ((int)qmax != ud_hmax((int)bits) || off != qmax || aln != UP_ALIGN || rsv != 0 || ent != (1u << bits))
        { free(gc); UD_BAD("%s: inconsistent UDEC header", path); }
    P->bits = (int)bits; P->hmax = (int)qmax; P->sfmt = (int)sfmt;
    uint64_t sw = 0, sg = 0;
    for (uint32_t i = 0; i < n; i++) {
        ud_tensor *T = &P->t[i]; uint16_t L; if (fread(&L, 2, 1, f) != 1) { free(gc); UD_BAD("%s: header truncated", path); }
        if (L == 0 || L >= sizeof T->name) { free(gc); UD_BAD("%s: tensor %u name length %u out of range", path, i, L); }
        if (fread(T->name, L, 1, f) != 1) { free(gc); UD_BAD("%s: header truncated", path); } T->name[L] = 0;
        if (strlen(T->name) != L) { free(gc); UD_BAD("%s: tensor %u name holds a zero byte", path, i); }
        if (fread(&T->rows, 4, 1, f) != 1 || fread(&T->cols, 4, 1, f) != 1 || fread(&T->ngr, 4, 1, f) != 1 || fread(&T->coff, 8, 1, f) != 1 || fread(&T->cbytes, 8, 1, f) != 1 || fread(&T->soff, 8, 1, f) != 1 || fread(&T->sbytes, 8, 1, f) != 1)
            { free(gc); UD_BAD("%s: header truncated", path); }
        if (T->rows == 0 || T->cols == 0 || T->ngr != (T->cols + UP_G - 1) / UP_G) { free(gc); UD_BAD("%s: %s has a bad shape or group count", path, T->name); }
        if ((uint64_t)T->rows * T->ngr != gc[i]) { free(gc); UD_BAD("%s: %s group count disagrees with the group table", path, T->name); }
        if (T->cbytes != (uint64_t)T->rows * T->ngr * (uint64_t)ud_gbytes((int)bits) || T->sbytes != (uint64_t)T->rows * T->ngr * (uint64_t)ud_sbytes_pg((int)sfmt)) { free(gc); UD_BAD("%s: %s byte counts do not match its shape", path, T->name); }
        if (T->coff % UP_ALIGN || T->soff % UP_ALIGN) { free(gc); UD_BAD("%s: %s offset not 256-byte aligned", path, T->name); }
        if (T->coff < P->body || T->cbytes > (uint64_t)-1 - T->coff || T->soff < T->coff + T->cbytes || T->sbytes > (uint64_t)-1 - T->soff || T->soff + T->sbytes > P->fsize) { free(gc); UD_BAD("%s: %s data lies outside the body or past the end of the file", path, T->name); }
        if (i > 0 && T->coff < P->t[i - 1].soff + P->t[i - 1].sbytes) { free(gc); UD_BAD("%s: %s overlaps the previous tensor", path, T->name); }
        for (uint32_t k = 0; k < i; k++) if (!strcmp(P->t[k].name, T->name)) { free(gc); UD_BAD("%s: tensor name %s appears twice", path, T->name); }
        { uint64_t term = (uint64_t)T->rows * T->cols;
          if (term > (uint64_t)-1 - sw || gc[i] > (uint64_t)-1 - sg) { free(gc); UD_BAD("%s: header totals overflow 64 bits", path); }
          sw += term; sg += gc[i]; }
    }
    free(gc);
    if (P->t[n - 1].soff + P->t[n - 1].sbytes != P->fsize) UD_BAD("%s: file size %llu does not end at the last tensor (%llu): truncated or trailing bytes", path, (unsigned long long)P->fsize, (unsigned long long)(P->t[n - 1].soff + P->t[n - 1].sbytes));
    if (sw != tw || sg != tg) UD_BAD("%s: total weight or group count disagrees with the tensor table", path);
    if ((uint64_t)ud_tell(f) != ud_hdr_size(n, P->t) || P->body != ud_al(ud_hdr_size(n, P->t))) UD_BAD("%s: header size or body offset is wrong", path);
#undef UD_RD
#undef UD_BAD
    fclose(f); return 0;
}
static inline const ud_tensor *ud_find(const ud_pack *P, const char *name) { for (uint32_t i = 0; i < P->n; i++) if (!strcmp(P->t[i].name, name)) return &P->t[i]; return NULL; }
/* read one tensor's codes and raw scale bytes, in the pack's declared sfmt
 * (caller frees both). This is the format-agnostic read: the bytes come back
 * exactly as stored, and interpretation goes through ud_scale_value or one of
 * the typed reads below. */
static inline int ud_read_tensor_raw(const ud_pack *P, const ud_tensor *T, uint8_t **codes, uint8_t **scales) {
    *codes = NULL; *scales = NULL;
    if ((uint64_t)(size_t)T->cbytes != T->cbytes || (uint64_t)(size_t)T->sbytes != T->sbytes) return -1;   /* 32-bit size_t guard */
    uint8_t *cd = (uint8_t *)malloc((size_t)T->cbytes); uint8_t *sc = (uint8_t *)malloc((size_t)T->sbytes);
    if (!cd || !sc) { free(cd); free(sc); return -1; }
    FILE *f = fopen(P->path, "rb"); if (!f) { free(cd); free(sc); return -1; }
    int bad = ud_seek(f, (long long)T->coff, SEEK_SET) || fread(cd, 1, (size_t)T->cbytes, f) != (size_t)T->cbytes || ud_seek(f, (long long)T->soff, SEEK_SET) || fread(sc, 1, (size_t)T->sbytes, f) != (size_t)T->sbytes;
    fclose(f);
    if (bad) { free(cd); free(sc); return -1; }
    *codes = cd; *scales = sc; return 0;
}
/* read one tensor's codes and binary16 scales (caller frees). sfmt 1 packs only:
 * on an sfmt 2 pack this returns -1 rather than handing the caller binary32 bytes
 * typed as binary16 (no silent reinterpretation; sfmt 2 callers use
 * ud_read_tensor_f32 or ud_read_tensor_raw). */
static inline int ud_read_tensor(const ud_pack *P, const ud_tensor *T, uint8_t **codes, uint16_t **scales) {
    *codes = NULL; *scales = NULL;
    if (P->sfmt != UD_SFMT_F16) return -1;
    uint8_t *sc = NULL;
    if (ud_read_tensor_raw(P, T, codes, &sc)) return -1;
    *scales = (uint16_t *)sc; return 0;
}
/* read one tensor's codes and binary32 scales (caller frees). Works for both
 * formats: an sfmt 2 payload is copied as stored; an sfmt 1 payload is widened
 * value by value through up_h2f, which is exact (every binary16 is a binary32),
 * so the returned scales are the pack's scales, not an approximation of them. */
static inline int ud_read_tensor_f32(const ud_pack *P, const ud_tensor *T, uint8_t **codes, float **scales) {
    *codes = NULL; *scales = NULL;
    uint8_t *raw = NULL;
    if (ud_read_tensor_raw(P, T, codes, &raw)) return -1;
    if (P->sfmt == UD_SFMT_F32) { *scales = (float *)raw; return 0; }
    uint64_t ng = (uint64_t)T->rows * T->ngr;
    float *sc = (float *)malloc((size_t)ng * sizeof(float));
    if (!sc) { free(*codes); *codes = NULL; free(raw); return -1; }
    const uint16_t *h = (const uint16_t *)raw;
    for (uint64_t g = 0; g < ng; g++) sc[g] = up_h2f(h[g]);
    free(raw);
    *scales = sc; return 0;
}
/* Deep check of one tensor's payload under a declared scale format: scales finite
 * and non-negative (a negative-zero scale is negative, as in the binary16 bit rule);
 * every code in [0, 2*hmax]; padding and zero-scale groups all zero code. The scale
 * legality rules are the sfmt 1 rules carried across unchanged: read through
 * ud_scale_value, a binary16 payload answers exactly as the original bit-pattern
 * checks did (non-finite exponent patterns convert to non-finite floats; the sign
 * bit converts to a signbit, negative zero included). 0 or -1 with a reason. */
static inline int ud_check_tensor_sfmt(int bits, int sfmt, const ud_tensor *T, const uint8_t *codes, const void *sc, char *why, size_t wl) {
    if (!ud_width_ok(bits)) { snprintf(why, wl, "UDEC bits %d, not 8, 12 or 16", bits); return -1; }   /* was: hmax -1 and gbytes 16*bits silently produced a meaningless pass/fail */
    int spg = ud_sbytes_pg(sfmt);
    if (spg < 0) { snprintf(why, wl, "%s: scale format %d unsupported (1 = binary16, 2 = binary32)", T->name, sfmt); return -1; }
    int hmax = ud_hmax(bits), GB = ud_gbytes(bits);
    if (hmax < 0 || T->ngr != (T->cols + UP_G - 1) / UP_G || T->cbytes != (uint64_t)T->rows * T->ngr * (uint64_t)GB || T->sbytes != (uint64_t)T->rows * T->ngr * (uint64_t)spg)
        { snprintf(why, wl, "%s: byte counts do not match its shape", T->name); return -1; }
    for (uint64_t g = 0; g < (uint64_t)T->rows * T->ngr; g++) {
        float sv = ud_scale_value(sc, sfmt, g); int gi = (int)(g % T->ngr); int n = gi * UP_G + UP_G <= (int)T->cols ? UP_G : (int)T->cols - gi * UP_G;
        if (!isfinite(sv)) { snprintf(why, wl, "%s group %llu: scale is not finite", T->name, (unsigned long long)g); return -1; }
        if (sv < 0.f || (sv == 0.f && signbit(sv))) { snprintf(why, wl, "%s group %llu: negative scale", T->name, (unsigned long long)g); return -1; }
        const uint8_t *gp = codes + g * (uint64_t)GB;
        for (int k = 0; k < UP_G; k++) { unsigned c = ud_get(bits, gp, k);
            if (c > (unsigned)(2 * hmax)) { snprintf(why, wl, "%s group %llu weight %d: code %u outside the UDEC%d range 0..%d", T->name, (unsigned long long)g, k, c, bits, 2 * hmax); return -1; }
            if ((k >= n || sv == 0.f) && c != (unsigned)hmax) { snprintf(why, wl, "%s group %llu weight %d: padding or zero-scale group without the zero code", T->name, (unsigned long long)g, k); return -1; } }
    }
    return 0;
}
/* The binary16 form, as before: a call with sfmt 1 semantics on a uint16_t payload. */
static inline int ud_check_tensor(int bits, const ud_tensor *T, const uint8_t *codes, const uint16_t *sc, char *why, size_t wl) {
    return ud_check_tensor_sfmt(bits, UD_SFMT_F16, T, codes, sc, why, wl);
}
/* Deep check of the whole pack: every payload as above, and the generation hash recomputed over
 * the header parameters, tensor table, codes and scales. */
static inline int ud_deep_check(const ud_pack *P, char *why, size_t wl) {
    uint64_t g = ud_gen_prefix(P->bits, P->n, P->t);
    for (uint32_t i = 0; i < P->n; i++) {
        uint8_t *cd; uint8_t *sc; if (ud_read_tensor_raw(P, &P->t[i], &cd, &sc)) { snprintf(why, wl, "%s: read failed", P->t[i].name); return -1; }
        if (ud_check_tensor_sfmt(P->bits, P->sfmt, &P->t[i], cd, sc, why, wl)) { free(cd); free(sc); return -1; }
        g = up_fnv(g, cd, (size_t)P->t[i].cbytes); g = up_fnv(g, sc, (size_t)P->t[i].sbytes); free(cd); free(sc);
    }
    if (g != P->gen) { snprintf(why, wl, "generation hash mismatch: header %016llx, content %016llx (the pack was changed after it was written)", (unsigned long long)P->gen, (unsigned long long)g); return -1; }
    return 0;
}
#endif
