/* u_dec_checked.h - the checked public boundary for the UDEC family (hardening directive
 * sections 5.1 and 5.2; Crew A, 2026-12-10).
 *
 * u_dec.h's row quantizers and decoders are the unchecked internal fast path: they assume
 * finite inputs, a supported width, and payloads that were already validated. This header is
 * the boundary that enforces those assumptions, with explicit, documented behavior for every
 * invalid case. Nothing here changes any numerical result for valid inputs: a successful
 * checked quantization is byte-identical to the unchecked one, and a successful checked
 * decode is value-identical.
 *
 * Section 5.1 behavior table (ud_quant_row_checked / udec_encode_checked):
 *   - unsupported width            -> -1, reason given, outputs untouched
 *   - NULL buffer / cols <= 0      -> -1, reason given, outputs untouched
 *   - NaN anywhere in the row     -> -1, reason names the index, outputs untouched
 *   - +Inf / -Inf in the row      -> -1, reason names the index, outputs untouched
 *   - finite values                -> always quantizable, with defined behavior at every
 *                                     magnitude: the grouped recipe normalizes by the group
 *                                     maximum, and the quantizers clamp counts in the float
 *                                     domain before the integer cast, so no finite value
 *                                     reaches an out-of-range cast; extreme magnitudes
 *                                     saturate the binary16 scale
 *                                     at 65504 (counted by the telemetry, u_dec_telemetry.h)
 *                                     and tiny group maxima take the documented scale-0
 *                                     underflow path (strict rejection of that loss is the
 *                                     telemetry quantizer's strict mode, not this one)
 *   - scalar udec_encode_checked   -> NaN / +Inf / -Inf are REFUSED (-1). Note the deliberate
 *                                     difference from the unchecked udec_encode, which
 *                                     saturates non-finite inputs to the range ends: at the
 *                                     checked boundary an infinite weight must never be
 *                                     silently converted into apparently valid data.
 *                                     A finite value outside +-9.9 clamps, returns 0, and
 *                                     reports *saturated = 1 so the caller decides.
 *
 * Section 5.2 validated-pack boundary:
 *   - ud_validate_payload checks an in-memory tensor payload structurally (group count and
 *     byte counts against the shape: the checks ud_check_tensor itself omits) and then by
 *     payload content via ud_check_tensor (code ranges, scale legality, padding and
 *     zero-scale rules). Success issues a ud_payload_token: an FNV-1a fingerprint (a
 *     noncryptographic fingerprint, per directive 5.3's note, not an authentication
 *     mechanism) over the geometry and the payload bytes.
 *   - After admission, trusted code decodes with the unchecked hot path and NO per-weight
 *     validation branches. If the payload is externally supplied or mutable, the owner
 *     re-checks ud_payload_token_intact before trusting it again; any payload modification
 *     changes the fingerprint and invalidates the token, forcing re-validation.
 *   - ud_decode_row_checked is the per-call checked decode for buffers that were never
 *     admitted: it applies the checker's payload rules to one row, then decodes.
 *   - ud_admit_pack / ud_admission_intact do the same for whole pack files, on top of
 *     ud_open + ud_deep_check (which already recomputes the generation hash over every
 *     payload byte); the admission records that verified hash, and intactness re-verifies
 *     the file against it.
 *
 * All functions return 0 on success and -1 on failure with a plain-words reason in why
 * (why may be NULL when wl is 0). Direction by JD. Implementation by Elfie (Muse Wonder). */
#ifndef U_DEC_CHECKED_H
#define U_DEC_CHECKED_H
#include "u_dec.h"

/* ---- section 5.1: checked quantization ---- */
static inline int ud_quant_row_checked(const float *w, int cols, int bits, uint8_t *codes, uint16_t *scales, char *why, size_t wl) {
    if (!w || !codes || !scales) { snprintf(why, wl, "null buffer"); return -1; }
    if (!ud_width_ok(bits)) { snprintf(why, wl, "UDEC bits %d, not 8, 12 or 16", bits); return -1; }
    if (cols <= 0) { snprintf(why, wl, "cols %d, must be positive", cols); return -1; }
    for (int k = 0; k < cols; k++) {
        if (isnan(w[k])) { snprintf(why, wl, "weight %d is NaN", k); return -1; }
        if (isinf(w[k])) { snprintf(why, wl, "weight %d is %sinfinite", k, w[k] > 0 ? "+" : "-"); return -1; }
    }
    ud_quant_row(w, cols, bits, codes, scales);
    return 0;
}
/* Checked scalar encoder (UDEC8). 0 on success (*out written; *saturated, when non-NULL,
 * reports whether a finite out-of-range value was clamped), -1 on refusal (NaN or infinite
 * input; *out untouched). */
static inline int udec_encode_checked(float v, uint8_t *out, int *saturated, char *why, size_t wl) {
    if (!out) { snprintf(why, wl, "null buffer"); return -1; }
    if (isnan(v)) { snprintf(why, wl, "value is NaN"); return -1; }
    if (isinf(v)) { snprintf(why, wl, "value is %sinfinite", v > 0 ? "+" : "-"); return -1; }
    if (saturated) *saturated = (v > 9.9f || v < -9.9f);
    *out = udec_encode(v);
    return 0;
}

/* ---- section 5.2: checked decoding of an unadmitted row ---- */
static inline int ud_decode_row_checked(const uint8_t *codes, const uint16_t *scales, int cols, int bits, float *out, char *why, size_t wl) {
    if (!codes || !scales || !out) { snprintf(why, wl, "null buffer"); return -1; }
    if (!ud_width_ok(bits)) { snprintf(why, wl, "UDEC bits %d, not 8, 12 or 16", bits); return -1; }
    if (cols <= 0) { snprintf(why, wl, "cols %d, must be positive", cols); return -1; }
    int hmax = ud_hmax(bits), GB = ud_gbytes(bits), NG = (cols + UP_G - 1) / UP_G;
    for (int gi = 0; gi < NG; gi++) {
        uint16_t h = scales[gi]; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G;
        if ((h & 0x7c00u) == 0x7c00u) { snprintf(why, wl, "group %d: scale is not finite", gi); return -1; }
        if (h & 0x8000u) { snprintf(why, wl, "group %d: negative scale", gi); return -1; }
        const uint8_t *gp = codes + (size_t)gi * GB;
        for (int k = 0; k < UP_G; k++) { unsigned c = ud_get(bits, gp, k);
            if (c > (unsigned)(2 * hmax)) { snprintf(why, wl, "group %d weight %d: code %u outside the UDEC%d range 0..%d", gi, k, c, bits, 2 * hmax); return -1; }
            if ((k >= n || h == 0) && c != (unsigned)hmax) { snprintf(why, wl, "group %d weight %d: padding or zero-scale group without the zero code", gi, k); return -1; } }
    }
    ud_decode_row(codes, scales, cols, bits, out);
    return 0;
}

/* ---- section 5.2: validated-pack boundary, in-memory payloads ---- */
typedef struct { uint64_t fnv; int bits; uint32_t rows, cols, ngr; } ud_payload_token;
static inline uint64_t ud_payload_fingerprint(int bits, const ud_tensor *T, const uint8_t *codes, const uint16_t *sc) {
    uint64_t g = up_fnv(UP_FNV0, "NQ2V", 4); uint32_t bb = (uint32_t)bits;
    g = up_fnv(g, &bb, 4); g = up_fnv(g, &T->rows, 4); g = up_fnv(g, &T->cols, 4); g = up_fnv(g, &T->ngr, 4);
    g = up_fnv(g, codes, (size_t)T->cbytes); g = up_fnv(g, sc, (size_t)T->sbytes);
    return g;
}
/* Validate one tensor payload and issue its admission token. Structural checks (geometry
 * and byte counts against the shape) run first, then the payload content check. */
static inline int ud_validate_payload(int bits, const ud_tensor *T, const uint8_t *codes, const uint16_t *sc, ud_payload_token *tok, char *why, size_t wl) {
    if (!T || !codes || !sc || !tok) { snprintf(why, wl, "null buffer"); return -1; }
    if (!ud_width_ok(bits)) { snprintf(why, wl, "UDEC bits %d, not 8, 12 or 16", bits); return -1; }
    if (T->rows == 0 || T->cols == 0 || T->ngr != (T->cols + UP_G - 1) / UP_G)
        { snprintf(why, wl, "%s: bad shape or group count", T->name); return -1; }
    if (T->cbytes != (uint64_t)T->rows * T->ngr * (uint64_t)ud_gbytes(bits) || T->sbytes != (uint64_t)T->rows * T->ngr * 2)
        { snprintf(why, wl, "%s: byte counts do not match its shape", T->name); return -1; }
    if (ud_check_tensor(bits, T, codes, sc, why, wl)) return -1;
    tok->bits = bits; tok->rows = T->rows; tok->cols = T->cols; tok->ngr = T->ngr;
    tok->fnv = ud_payload_fingerprint(bits, T, codes, sc);
    return 0;
}
/* 1 if the payload still matches the token exactly (geometry and every payload byte);
 * 0 if anything changed since validation, in which case the payload must be re-validated
 * before any trusted decode. */
static inline int ud_payload_token_intact(const ud_payload_token *tok, int bits, const ud_tensor *T, const uint8_t *codes, const uint16_t *sc) {
    if (!tok || !T || !codes || !sc || bits != tok->bits) return 0;
    if (T->rows != tok->rows || T->cols != tok->cols || T->ngr != tok->ngr) return 0;
    if (T->cbytes != (uint64_t)T->rows * T->ngr * (uint64_t)ud_gbytes(bits) || T->sbytes != (uint64_t)T->rows * T->ngr * 2) return 0;
    return ud_payload_fingerprint(bits, T, codes, sc) == tok->fnv;
}

/* ---- section 5.2: validated-pack boundary, whole pack files ---- */
typedef struct { ud_pack P; uint64_t payload_fnv; int admitted; } ud_admitted;
/* Open a pack and admit it only after the full deep check (header discipline plus every
 * payload byte, generation hash recomputed) passes. On success A->payload_fnv holds the
 * verified content hash (the pack's generation id, proven equal to its content). */
static inline int ud_admit_pack(ud_admitted *A, const char *path, char *why, size_t wl) {
    memset(A, 0, sizeof *A);
    if (ud_open(&A->P, path, why, wl)) return -1;
    if (ud_deep_check(&A->P, why, wl)) { ud_close(&A->P); return -1; }
    A->payload_fnv = A->P.gen; A->admitted = 1;
    return 0;
}
/* 0 if the file on disk still opens, deep-checks, and hashes to the admitted fingerprint
 * with the same size and tensor geometry; -1 (with a reason) if it changed, was replaced,
 * or no longer validates. A failed check invalidates the admission: re-admit before use. */
static inline int ud_admission_intact(const ud_admitted *A, char *why, size_t wl) {
    if (!A || !A->admitted) { snprintf(why, wl, "pack was never admitted"); return -1; }
    ud_pack Q; char w2[512];
    if (ud_open(&Q, A->P.path, w2, sizeof w2)) { snprintf(why, wl, "pack no longer opens: %s", w2); return -1; }
    int bad = 0;
    if (Q.fsize != A->P.fsize || Q.n != A->P.n || Q.gen != A->payload_fnv) bad = 1;
    for (uint32_t i = 0; !bad && i < Q.n; i++)
        if (Q.t[i].rows != A->P.t[i].rows || Q.t[i].cols != A->P.t[i].cols || Q.t[i].cbytes != A->P.t[i].cbytes || Q.t[i].sbytes != A->P.t[i].sbytes) bad = 1;
    if (!bad && ud_deep_check(&Q, w2, sizeof w2)) { snprintf(why, wl, "pack no longer validates: %s", w2); ud_close(&Q); return -1; }
    ud_close(&Q);
    if (bad) { snprintf(why, wl, "pack file changed since admission (size, geometry or generation hash differs)"); return -1; }
    return 0;
}
static inline void ud_admission_close(ud_admitted *A) { if (A && A->admitted) { ud_close(&A->P); A->admitted = 0; } }
#endif
