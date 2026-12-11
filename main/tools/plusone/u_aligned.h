/* u_aligned.h - the persistent aligned-count representation for UDEC packs:
 * a LOSSLESS widening of a pack's counts into aligned 16-bit count storage,
 * implemented as a production, explicitly selectable execution option
 * (Grand Report 2 Ruling and Release Candidate Directive, 2026-12-10,
 * section 2; Gizmo; authorized in full by JD the same day). The evidence is
 * Crew N's conversion experiment (research-n-conversion): at the decode
 * geometry the aligned form was the fastest execution of UDEC12 counts at
 * every geometry, batch, thread count and build it measured (0.319 cyc/w
 * native at 67.1M weights, against ~0.74 for the transient-tile packed
 * lane), paying for its one-time conversion in roughly 16 decode tokens.
 * This header productionizes that arm; Crew N's harness is not modified.
 *
 * ---- What this representation IS, and what it is NOT ----
 * Widening is an ENCODING conversion. The aligned form holds, for every
 * weight of the source tensor, the exact integer count (code - hmax) the
 * source pack holds, in a 16-bit slot, group by group, beside a verbatim
 * copy of the source group scales in their stored format. Decoded values,
 * scales, accumulation order and the per-group fold are the packed lane's
 * own, so the aligned lane's outputs are BIT-IDENTICAL to the packed
 * fixed-point lane's (cb_fixp_gemv_auto / cb_fixp_gemv_auto_f32) on
 * identical grids - the battery proves it by memcmp, it is not argued.
 * Widening is NOT requantization, and this representation is NOT the
 * uniform U16 format (Crew M, u_pack.h at width 16): no weight is
 * re-quantized, no scale is recomputed, no count changes value. A UDEC16
 * pack widened through this header is still UDEC16 - same counts, same
 * scales, same fidelity, including its binary16-scale behavior at sfmt 1.
 * The uniform family is a different numerical object with its own measured
 * fidelity prices; nothing here converts to or from it.
 *
 * ---- Layout ----
 * counts: rows * ngr * UP_G int16 slots, [row][group][k] exactly as the
 * packed codes are laid out, one slot per weight position INCLUDING the
 * padding positions of a short last group (an admitted pack pads with the
 * zero code, so padding slots hold count 0). scales: rows * ngr entries
 * copied byte for byte in the source's declared sfmt (binary16 words at
 * sfmt 1, binary32 floats at sfmt 2); execution dispatches on the sfmt
 * tag, and a scale payload is never reinterpreted under another format.
 * Byte accounting (codes only, per group of 128): the aligned counts are
 * 256 B at every width; the packed codes are 128 / 192 / 256 B at
 * UDEC8 / 12 / 16, so the counts grow by +128 B (+100%), +64 B (+33.3%),
 * +0 B (+0%) per group respectively - the "+33% class" figure of the
 * experiment is the UDEC12 case. The scales copy adds exactly the source's
 * scale bytes (2 or 4 B per group). ua_tensor records all three figures
 * (counts_bytes, scales_bytes, packed_bytes = the source tensor's codes +
 * scales bytes) for every conversion. Every conversion also records a
 * phase timing breakdown (ua_conv_timing): admission, allocation,
 * widening, scales copy, digest seal, residual, and the full-call
 * total - so the widen-scope figure (conv_seconds) can never again be
 * quoted as the full conversion price (Crew V's scope finding;
 * Morning Technical Disposition A1/A5, 2026-12-11).
 *
 * ---- Lifetime and immutability ----
 * A ua_tensor OWNS its counts and scales buffers: the converter allocates
 * them, ua_free releases them, and no other owner exists. The buffers are
 * IMMUTABLE after conversion: the API hands them out only as const, the
 * execution entries never write them, and the converter seals the object
 * with an FNV-1a digest over counts then scales (a fingerprint, not an
 * authentication mechanism - the same evidentiary class as the pack
 * generation hash). A holder that keeps an aligned tensor across any
 * interval in which the buffers could change re-verifies with ua_intact()
 * before relying on it (the admission contract's point-in-time rule,
 * ADMISSION-AUDIT-2026-12-10.md II.1.4). Execution validates the object's
 * structure on every call (magic, declared lengths against the geometry,
 * sfmt and width tags) and refuses a truncated or inconsistent descriptor
 * by name, writing nothing.
 *
 * ---- Selection: explicit only ----
 * Nothing in this module is ever selected silently. nt_exec's AUTO policy
 * (nt_exec.h) is unchanged and never returns the aligned lane; the packed
 * and transient execution paths are untouched. A caller selects the
 * representation explicitly, either by holding a ua_tensor and calling
 * ua_gemv, or through ua_gemv_repr with UA_REPR_ALIGNED (UA_REPR_PACKED
 * routes to the production packed lane unchanged). Registering the
 * representation as a dimension of nt_exec's plan is the section 3
 * representation-policy research's decision; this module documents the
 * seam and stays beside the policy layer until then. The aligned lane's
 * determinism class is the fixed-point lane's own class 1 (bit-identical
 * across thread counts and scalar/SIMD dispatch), and against the packed
 * fixed-point lane it is stronger than tolerance equivalence: identical
 * output bits, because the per-group integer sums and the fold sequence
 * are the same operations on the same values.
 *
 * ---- Admission (contract classifications; ADMISSION-AUDIT II.4) ----
 * ua_vp_admit is the admission itself: ADMITTED. It performs the family's
 * admission exactly once (ud_open + ud_deep_check, the Part I pattern)
 * and issues an immutable verified-pack handle (ua_vpack) carrying the
 * admission's provenance; see the handle section below for its lifetime,
 * immutability and modification-after-verification rules (Morning
 * Technical Disposition A3, 2026-12-11).
 * ua_vp_convert and ua_convert_batch are INTERNAL-SAFE under the handle
 * precondition, the same class as ua_convert's caller-admits rule, with
 * the handle as the admission evidence: they validate the handle's seal
 * and the file's freshness on every call and never re-run admission.
 * ua_convert_pack is a pack consumer: ADMITTED. It is the compatibility
 * wrapper over the handle (admit, convert one tensor, close), so it
 * performs the family's admission before reading any payload, once per
 * call as it always has; a refused pack converts nothing and the output
 * object is left zeroed - no partial aligned artifact exists. Callers
 * converting more than one tensor from a pack hold a handle instead and
 * pay the admission once (Disposition A4).
 * ua_convert (the in-memory converter the pack form is built on) is
 * INTERNAL-SAFE under the caller-admits precondition, the same class as
 * nt_exec's kernels: the caller supplies a payload read from an admitted
 * pack (or produced by a trusted in-process writer), and the converter
 * validates geometry, width and sfmt before touching it.
 * ua_gemv / ua_gemv_repr / the ua_fixp_gemv_* lanes are INTERNAL-SAFE:
 * they consume the converted representation produced by the admitted
 * converter, validate its structure at entry, and never open files.
 * The hostile cases and their valid-control twins are pinned in
 * u_aligned_test.c, wired into make check in the same commit (the
 * contract delta is recorded in ADMISSION-AUDIT-2026-12-10.md).
 *
 * Pure C99 + u_dec.h / u_cback.h; the AVX-512 form compiles only under its
 * ISA macros and is dispatched at runtime, scalar fallback is the portable
 * contract - the same discipline as u_cback.h. Direction by JD.
 * Implementation by Elfie (Muse Wonder), Crew O, 2026-12-10. */
#ifndef U_ALIGNED_H
#define U_ALIGNED_H
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/stat.h>
#include "u_dec.h"
#include "u_cback.h"   /* cb_fixp_check, cb_fixp_quantize, cb_qstats, CB_* lane codes */

#define UA_MAGIC 0x55414c47u   /* "UALG": a live ua_tensor descriptor */

enum { UA_OK = 0,
       UA_ERR_ARG = -1,       /* null / inconsistent inputs */
       UA_ERR_WIDTH = -2,     /* source width not in {8, 12, 16} */
       UA_ERR_SFMT = -3,      /* scale format unsupported or mismatched; refused by name */
       UA_ERR_ADMIT = -4,     /* source pack refused at admission; reason carried */
       UA_ERR_STRUCT = -5,    /* aligned descriptor inconsistent (truncated / corrupt) */
       UA_ERR_NOMEM = -6,
       UA_ERR_ENVELOPE = -7,  /* fixed-point safety envelope (cb_fixp_check's predicate) */
       UA_ERR_CHANGED = -8 };/* the admitted pack file changed on disk after admission */

/* Representation selection for ua_gemv_repr. PACKED is the production
 * packed lane, unchanged; ALIGNED is this module's lane. No third value
 * exists, and no caller default selects ALIGNED implicitly: the value is
 * an argument, every call. */
enum { UA_REPR_PACKED = 0, UA_REPR_ALIGNED = 1 };

/* Conversion phase timing (Morning Technical Disposition A5, 2026-12-11;
 * Crew A1). Every conversion records where its wall time went, phase by
 * phase, on the module's existing clock discipline (CLOCK_MONOTONIC):
 *
 *   admission_seconds   pack form only: ud_open + ud_deep_check, the
 *                       family's full admission, completed before any
 *                       payload byte is read for conversion. Always 0
 *                       for the in-memory form (the caller admits).
 *   alloc_seconds       allocation of the counts and scales buffers.
 *   widen_seconds       the counts widening loop.
 *   scales_copy_seconds the verbatim scales memcpy.
 *   digest_seconds      the FNV-1a seal over counts then scales.
 *   residual_seconds    total minus the named phases: input validation,
 *                       the pack form's payload read, descriptor fill,
 *                       and the timing reads themselves. Named, never
 *                       silently folded into another phase.
 *   total_seconds       the whole conversion call, entry to sealed
 *                       object: the FULL-CALL price a session pays.
 *
 * total_seconds == admission + alloc + widen + scales_copy + digest +
 * residual, by construction (the residual is the difference). The point
 * of the split is scope honesty: conv_seconds (the historical field)
 * prices widen + scales copy only, and this struct makes that scope
 * mechanically visible - no figure quoted from a ua_tensor can mistake
 * the widen-scope subtotal for the full call, because the full call is
 * recorded beside it, phase by phase. Instrumentation cost: a handful
 * of CLOCK_MONOTONIC reads per conversion (vDSO, tens of ns each)
 * against conversions measured in microseconds to seconds - three-plus
 * orders below the smallest phase it attributes. */
typedef struct {
    double admission_seconds;
    double alloc_seconds;
    double widen_seconds;
    double scales_copy_seconds;
    double digest_seconds;
    double residual_seconds;
    double total_seconds;
} ua_conv_timing;

/* The module's one clock: monotonic, seconds. */
static inline double ua_clk_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    uint32_t magic;        /* UA_MAGIC while the object is live */
    int bits;              /* source UDEC width: 8, 12 or 16 */
    int sfmt;              /* UD_SFMT_F16 or UD_SFMT_F32: the scales' stored format */
    int rows, cols;
    uint32_t ngr;          /* groups per row */
    int16_t *counts;       /* owned, immutable: rows*ngr*UP_G counts (code - hmax) */
    void *scales;          /* owned, immutable: rows*ngr scales in sfmt storage */
    uint64_t ncounts;      /* declared element counts: the structural contract */
    uint64_t nscales;      /*   the execution entries validate against geometry */
    uint64_t digest;       /* FNV-1a over counts then scales, sealed at conversion */
    uint64_t src_gen;      /* source pack generation hash; 0 for an in-memory source */
    char src_name[160];    /* source tensor name */
    char src_path[1024];   /* source pack path; empty for an in-memory source */
    uint64_t counts_bytes; /* accounting: the aligned counts' bytes */
    uint64_t scales_bytes; /* accounting: the copied scales' bytes */
    uint64_t packed_bytes; /* accounting: the source tensor's codes + scales bytes */
    double conv_seconds;   /* accounting: WIDEN-SCOPE conversion time - the widen
                              loop plus the scales copy ONLY (the historical
                              Crew O figure). It excludes allocation and the
                              digest seal and is NOT the price a session pays
                              for conversion; the full-call price is
                              timing.total_seconds below (disposition A1/A5,
                              2026-12-11; Crew V's scope finding). */
    ua_conv_timing timing; /* accounting: the full-call phase breakdown */
} ua_tensor;

/* The seal: FNV-1a from UP_FNV0 over the counts bytes, then the scales
 * bytes - the writers' fingerprint discipline, not authentication. */
static inline uint64_t ua_digest_compute(const ua_tensor *A) {
    uint64_t g = up_fnv(UP_FNV0, "NQ2A", 4);
    g = up_fnv(g, A->counts, (size_t)A->ncounts * sizeof(int16_t));
    g = up_fnv(g, A->scales, (size_t)A->nscales * (size_t)ud_sbytes_pg(A->sfmt));
    return g;
}

/* Structural validation of a live descriptor: magic, width and sfmt tags,
 * geometry self-consistency, and the declared buffer lengths against the
 * geometry. This is the check that refuses a truncated aligned buffer at
 * use: the lengths ARE the descriptor's claim about the buffers, and a
 * claim that disagrees with the geometry is refused before any read.
 * 0 when the structure is exactly as the converter sealed it. */
static inline int ua_struct_ok(const ua_tensor *A, char *why, size_t wl) {
    if (!A) { if (why) snprintf(why, wl, "aligned tensor is null"); return -1; }
    if (A->magic != UA_MAGIC) { if (why) snprintf(why, wl, "aligned tensor descriptor is not live (magic missing: freed, zeroed, or never converted)"); return -1; }
    if (!ud_width_ok(A->bits)) { if (why) snprintf(why, wl, "aligned tensor holds UDEC bits %d, not 8, 12 or 16", A->bits); return -1; }
    if (!ud_sfmt_ok(A->sfmt)) { if (why) snprintf(why, wl, "aligned tensor holds scale format %d, unsupported (1 = binary16 scales, 2 = binary32 scales; a scale payload is never reinterpreted under another format)", A->sfmt); return -1; }
    if (A->rows <= 0 || A->cols <= 0 || A->ngr != (uint32_t)((A->cols + UP_G - 1) / UP_G)) { if (why) snprintf(why, wl, "aligned tensor geometry %dx%d with %u groups per row is inconsistent", A->rows, A->cols, A->ngr); return -1; }
    uint64_t want_c = (uint64_t)A->rows * A->ngr * UP_G, want_s = (uint64_t)A->rows * A->ngr;
    if (!A->counts || A->ncounts != want_c) { if (why) snprintf(why, wl, "aligned counts buffer truncated or inconsistent: descriptor declares %llu counts, the geometry requires %llu", (unsigned long long)A->ncounts, (unsigned long long)want_c); return -1; }
    if (!A->scales || A->nscales != want_s) { if (why) snprintf(why, wl, "aligned scales buffer truncated or inconsistent: descriptor declares %llu scales, the geometry requires %llu", (unsigned long long)A->nscales, (unsigned long long)want_s); return -1; }
    return 0;
}

/* Point-in-time integrity (contract II.1.4): 1 iff the descriptor is
 * structurally sound AND the buffers still hash to the conversion seal.
 * A holder re-verifies with this after any interval in which the buffers
 * could have changed; execution itself performs the structural check on
 * every call and leaves digest verification to the holder's interval,
 * exactly as the pack boundary leaves re-verification to the consumer. */
static inline int ua_intact(const ua_tensor *A) {
    if (ua_struct_ok(A, NULL, 0)) return 0;
    return ua_digest_compute(A) == A->digest;
}

static inline void ua_free(ua_tensor *A) {
    if (!A) return;
    free(A->counts); free(A->scales);
    memset(A, 0, sizeof *A);
}

/* Total owned bytes of the aligned representation (counts + scales). */
static inline uint64_t ua_total_bytes(const ua_tensor *A) { return A ? A->counts_bytes + A->scales_bytes : 0; }

/* ================= the converter (in-memory form) =================
 * Widen an admitted tensor payload into the aligned representation.
 * codes/scales are the payload exactly as read from the source pack
 * (scales in the pack's declared sfmt storage); T carries the tensor's
 * shape as the pack's table states it. The conversion is pure encoding:
 * every count is copied value for value, the scales byte for byte.
 * On any refusal *out is left zeroed: no partial aligned object exists.
 * Precondition (INTERNAL-SAFE, caller-admits): the payload comes from an
 * admitted pack or a trusted in-process writer; ua_convert_pack below is
 * the entry point that performs the admission itself. */
static inline int ua_convert(const uint8_t *codes, const void *scales, int bits, int sfmt,
                             const ud_tensor *T, ua_tensor *out, char *why, size_t wl) {
    const double t_entry = ua_clk_seconds();
    if (out) memset(out, 0, sizeof *out);
    if (!codes || !scales || !T || !out) { if (why) snprintf(why, wl, "aligned conversion: null input"); return UA_ERR_ARG; }
    if (!ud_width_ok(bits)) { if (why) snprintf(why, wl, "aligned conversion: UDEC bits %d, not 8, 12 or 16", bits); return UA_ERR_WIDTH; }
    int spg = ud_sbytes_pg(sfmt);
    if (spg < 0) { if (why) snprintf(why, wl, "aligned conversion: scale format %d unsupported (1 = binary16 scales, 2 = binary32 scales; a scale payload is never reinterpreted under another format)", sfmt); return UA_ERR_SFMT; }
    if (T->rows == 0 || T->cols == 0 || T->ngr != (T->cols + UP_G - 1) / UP_G ||
        T->cbytes != (uint64_t)T->rows * T->ngr * (uint64_t)ud_gbytes(bits) ||
        T->sbytes != (uint64_t)T->rows * T->ngr * (uint64_t)spg) {
        if (why) snprintf(why, wl, "aligned conversion: %s: byte counts do not match its shape", T->name);
        return UA_ERR_ARG;
    }
    int hmax = ud_hmax(bits), GB = ud_gbytes(bits);
    uint64_t ngroups = (uint64_t)T->rows * T->ngr;
    const double t_a0 = ua_clk_seconds();
    int16_t *cv = (int16_t *)malloc((size_t)ngroups * UP_G * sizeof(int16_t));
    void *sc = malloc((size_t)ngroups * (size_t)spg);
    const double t_a1 = ua_clk_seconds();
    if (!cv || !sc) { free(cv); free(sc); if (why) snprintf(why, wl, "aligned conversion: out of memory"); return UA_ERR_NOMEM; }
    const double t_w0 = ua_clk_seconds();
    for (uint64_t g = 0; g < ngroups; g++) {
        const uint8_t *gp = codes + g * (uint64_t)GB;
        int16_t *cg = cv + g * UP_G;
        if (bits == 12) {
            x12_unpack_auto(gp, UP_G, cg, hmax);   /* the production unpacker, Crew C/J form */
        } else if (bits == 8) {
            for (int k = 0; k < UP_G; k++) cg[k] = (int16_t)((int)gp[k] - hmax);
        } else {
            for (int k = 0; k < UP_G; k++) cg[k] = (int16_t)((int)udec16_get(gp, k) - hmax);
        }
    }
    const double t_w1 = ua_clk_seconds();
    memcpy(sc, scales, (size_t)ngroups * (size_t)spg);
    const double t_s1 = ua_clk_seconds();
    out->bits = bits; out->sfmt = sfmt;
    out->rows = (int)T->rows; out->cols = (int)T->cols; out->ngr = T->ngr;
    out->counts = cv; out->scales = sc;
    out->ncounts = ngroups * UP_G; out->nscales = ngroups;
    out->src_gen = 0;
    snprintf(out->src_name, sizeof out->src_name, "%s", T->name);
    out->src_path[0] = 0;
    out->counts_bytes = ngroups * UP_G * sizeof(int16_t);
    out->scales_bytes = ngroups * (uint64_t)spg;
    out->packed_bytes = T->cbytes + T->sbytes;
    /* conv_seconds keeps its historical scope exactly: widen + scales
     * copy, the two phases timed back to back above. The full call is
     * timing.total_seconds. */
    out->conv_seconds = (t_w1 - t_w0) + (t_s1 - t_w1);
    out->magic = UA_MAGIC;   /* sealed last: a live magic means every field above is set */
    const double t_d0 = ua_clk_seconds();
    out->digest = ua_digest_compute(out);
    const double t_d1 = ua_clk_seconds();
    out->timing.admission_seconds = 0;   /* in-memory form: the caller admits */
    out->timing.alloc_seconds = t_a1 - t_a0;
    out->timing.widen_seconds = t_w1 - t_w0;
    out->timing.scales_copy_seconds = t_s1 - t_w1;
    out->timing.digest_seconds = t_d1 - t_d0;
    out->timing.total_seconds = t_d1 - t_entry;
    out->timing.residual_seconds = out->timing.total_seconds -
        (out->timing.alloc_seconds + out->timing.widen_seconds +
         out->timing.scales_copy_seconds + out->timing.digest_seconds);
    if (out->timing.residual_seconds < 0) out->timing.residual_seconds = 0;
    return UA_OK;
}

/* ================= the admit-once verified-pack handle (A3) =================
 * Morning Technical Disposition item 3 (2026-12-11): "Retain strict
 * admission verification as the default. Investigate an admit-once
 * immutable verified-pack handle with explicit protection against
 * modification after verification." Crew V's conviction is the cost
 * this removes: the load pass IS the admission deep check, and the
 * per-tensor pack converter re-paid it on every call (a full-pack
 * admission per tensor, ~197 admissions for one 197-tensor pack). The
 * handle admits ONCE and every later consumer works from the handle.
 *
 * Lifetime: ua_vp_admit issues the handle; ua_vp_close releases it (the
 * embedded ud_pack's table) and zeroes the struct. A handle is a
 * single-owner object with the ud_pack discipline: do not copy a live
 * handle and close both copies (the copy shares the table pointer, as
 * a copied ud_pack does). Copying a handle to TAMPER with the copy is
 * detected, below; copying one to use it is a lifetime error, not a
 * security boundary.
 *
 * Immutability and forge-resistance, within the process: the only
 * construction path is ua_vp_admit, which runs the full admission
 * (ud_open + ud_deep_check, unchanged, exactly once) before the handle
 * exists. The handle's provenance fields (generation hash, file size,
 * mtime, issue serial, path) are sealed at issue with an FNV-1a digest
 * (a fingerprint, not an authentication mechanism - the family's
 * evidentiary class). Every consumer re-validates the seal and
 * cross-checks the embedded descriptor against it on every call, so a
 * hand-assembled handle, a zeroed or closed handle, and a handle whose
 * fields were edited after issue are all refused by name. The API hands
 * the admitted descriptor out only as const (ua_vp_pack); no entry
 * point mutates a live handle.
 *
 * Protection against modification after verification (the contract's
 * point-in-time rule, ADMISSION-AUDIT II.1.4, made mechanical): the
 * admission records the file's size and mtime (nanoseconds where the
 * platform reports them) TWICE - before the open and after the deep
 * check - and refuses if the file moved during its own admission.
 * Every conversion through the handle re-stats the file and refuses
 * (UA_ERR_CHANGED) if size or mtime no longer matches the admission
 * record: the bytes a consumer widens are the bytes the deep check
 * verified, or the conversion does not happen. A rewrite preserving
 * both size and mtime to the nanosecond is the residual hole, the
 * same evidentiary limit as the generation hash itself.
 *
 * Accounting: ua_admission_count() counts the admissions performed
 * through this module in this translation unit (the handle's admit and
 * the ua_convert_pack wrapper's per-call admit). The admit-once
 * property is proven against it in u_admit_test.c by call counting,
 * not by wall-clock. */

#define UA_VP_MAGIC 0x56503141u   /* "VP1A": a live verified-pack handle */

typedef struct {
    uint32_t magic;         /* UA_VP_MAGIC while the handle is live */
    ud_pack P;              /* the admitted descriptor (owns P.t); const access only */
    uint64_t gen;           /* provenance: the generation hash the deep check verified */
    uint64_t fsize;         /* provenance: file size at admission (== P.fsize) */
    int64_t mtime_sec;      /* provenance: file mtime at admission, seconds */
    int64_t mtime_nsec;     /* provenance: file mtime nanoseconds (0 where unreported) */
    uint64_t serial;        /* provenance: issue serial, process-unique, from 1 */
    double admit_seconds;   /* accounting: the one admission's open + deep-check time */
    uint64_t seal;          /* FNV-1a over the provenance fields, computed at issue */
    char path[1024];        /* provenance: the admitted path (== P.path) */
} ua_vpack;

static uint64_t ua_vp_admissions_made;   /* admissions performed, this TU */
static uint64_t ua_vp_serial_next;       /* last issue serial handed out, this TU */

/* The count of admissions (ud_open + ud_deep_check pairs) performed
 * through this module in this translation unit. The structural proof
 * instrument for the admit-once property. */
static inline uint64_t ua_admission_count(void) { return ua_vp_admissions_made; }

/* The handle seal: FNV-1a over the provenance fields and the admitted
 * descriptor's identity fields (bits, sfmt, tensor count, gen, fsize).
 * Recomputed at every use; any post-issue edit to a covered field, in
 * the handle or in the embedded descriptor, breaks it. */
static inline uint64_t ua_vp_seal_compute(const ua_vpack *H) {
    uint64_t g = up_fnv(UP_FNV0, "NQVP", 4);
    uint32_t u32; uint64_t u64; int64_t i64;
    u32 = H->magic; g = up_fnv(g, &u32, 4);
    u64 = H->gen; g = up_fnv(g, &u64, 8);
    u64 = H->fsize; g = up_fnv(g, &u64, 8);
    i64 = H->mtime_sec; g = up_fnv(g, &i64, 8);
    i64 = H->mtime_nsec; g = up_fnv(g, &i64, 8);
    u64 = H->serial; g = up_fnv(g, &u64, 8);
    u32 = (uint32_t)H->P.bits; g = up_fnv(g, &u32, 4);
    u32 = (uint32_t)H->P.sfmt; g = up_fnv(g, &u32, 4);
    u32 = H->P.n; g = up_fnv(g, &u32, 4);
    u64 = H->P.gen; g = up_fnv(g, &u64, 8);
    u64 = H->P.fsize; g = up_fnv(g, &u64, 8);
    g = up_fnv(g, H->path, strlen(H->path));
    return g;
}

static inline int ua_vp_stat(const char *path, uint64_t *fsize, int64_t *mt_s, int64_t *mt_ns) {
    struct stat st;
    if (stat(path, &st)) return -1;
    *fsize = (uint64_t)st.st_size;
    *mt_s = (int64_t)st.st_mtime;
#ifdef _WIN32
    *mt_ns = 0;
#else
    *mt_ns = (int64_t)st.st_mtim.tv_nsec;
#endif
    return 0;
}

/* Handle validation at use: live magic, seal intact, and the embedded
 * descriptor in exact agreement with the sealed provenance. */
static inline int ua_vp_ok(const ua_vpack *H, char *why, size_t wl) {
    if (!H) { if (why) snprintf(why, wl, "verified-pack handle is null"); return UA_ERR_ARG; }
    if (H->magic != UA_VP_MAGIC) { if (why) snprintf(why, wl, "verified-pack handle is not live (magic missing: never admitted, or already closed)"); return UA_ERR_STRUCT; }
    if (H->gen != H->P.gen || H->fsize != H->P.fsize || strcmp(H->path, H->P.path) != 0 ||
        ua_vp_seal_compute(H) != H->seal) {
        if (why) snprintf(why, wl, "verified-pack handle does not match its admission seal (a field was edited after issue, or the handle was assembled by hand)"); return UA_ERR_STRUCT;
    }
    return UA_OK;
}

/* Freshness at use: the file on disk is still the file that was
 * admitted (size and mtime unchanged since the admission record). */
static inline int ua_vp_fresh(const ua_vpack *H, char *why, size_t wl) {
    uint64_t fs; int64_t ms, mn;
    if (ua_vp_stat(H->path, &fs, &ms, &mn)) {
        if (why) snprintf(why, wl, "%s: admitted pack can no longer be stat'ed", H->path);
        return UA_ERR_CHANGED;
    }
    if (fs != H->fsize || ms != H->mtime_sec || mn != H->mtime_nsec) {
        if (why) snprintf(why, wl, "%s: pack file changed after admission (size or mtime differs from the admission record); re-admit to convert its new bytes", H->path);
        return UA_ERR_CHANGED;
    }
    return UA_OK;
}

/* Admit a pack once and issue its verified handle. The admission is
 * the family's own, unweakened: ud_open validates the header and
 * tensor table, ud_deep_check validates every payload and recomputes
 * the generation hash, and both complete before the handle exists.
 * The file's identity is recorded before and after the check and must
 * be the same at both reads. On any refusal *H is left zeroed: no
 * handle exists for an unadmitted pack. */
static inline int ua_vp_admit(const char *path, ua_vpack *H, char *why, size_t wl) {
    if (H) memset(H, 0, sizeof *H);
    if (!path || !H) { if (why) snprintf(why, wl, "verified-pack admission: null input"); return UA_ERR_ARG; }
    uint64_t fs0, fs1; int64_t ms0, ms1, mn0, mn1;
    if (ua_vp_stat(path, &fs0, &ms0, &mn0)) {
        if (why) snprintf(why, wl, "cannot open %s", path);
        return UA_ERR_ADMIT;
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (ud_open(&H->P, path, why, wl)) { memset(H, 0, sizeof *H); return UA_ERR_ADMIT; }
    if (ud_deep_check(&H->P, why, wl)) { ud_close(&H->P); memset(H, 0, sizeof *H); return UA_ERR_ADMIT; }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (ua_vp_stat(path, &fs1, &ms1, &mn1) || fs1 != fs0 || ms1 != ms0 || mn1 != mn0) {
        ud_close(&H->P); memset(H, 0, sizeof *H);
        if (why) snprintf(why, wl, "%s: pack file changed while it was being admitted; no handle issued", path);
        return UA_ERR_ADMIT;
    }
    H->gen = H->P.gen;
    H->fsize = fs1; H->mtime_sec = ms1; H->mtime_nsec = mn1;
    snprintf(H->path, sizeof H->path, "%s", path);
    H->serial = ++ua_vp_serial_next;
    H->admit_seconds = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    H->magic = UA_VP_MAGIC;   /* live last: a live magic means admission completed */
    H->seal = ua_vp_seal_compute(H);
    ua_vp_admissions_made++;
    return UA_OK;
}

/* Release a handle: frees the admitted descriptor's table and zeroes
 * the struct, so a closed handle fails validation by name. */
static inline void ua_vp_close(ua_vpack *H) {
    if (!H) return;
    ud_close(&H->P);
    memset(H, 0, sizeof *H);
}

/* The admitted descriptor, const: header fields and the tensor table
 * of the pack the handle was issued for. NULL for a non-live handle. */
static inline const ud_pack *ua_vp_pack(const ua_vpack *H) {
    return (H && H->magic == UA_VP_MAGIC) ? &H->P : NULL;
}

/* Tensor count of the admitted pack (0 for a non-live handle). */
static inline uint32_t ua_vp_count(const ua_vpack *H) {
    return (H && H->magic == UA_VP_MAGIC) ? H->P.n : 0;
}

/* Convert one tensor of an admitted pack through its handle: the
 * admit-once / widen-in-memory split (Crew V). The payload is read
 * from the admitted descriptor and widened by ua_convert; no
 * admission runs. The handle's seal and the file's freshness are
 * validated first, on every call. read_seconds_out (nullable) receives
 * the payload read's measured time. Provenance on the sealed object:
 * the handle's verified generation hash and the admitted path. */
static inline int ua_vp_convert(const ua_vpack *H, const char *tensor_name,
                                ua_tensor *out, double *read_seconds_out,
                                char *why, size_t wl) {
    if (out) memset(out, 0, sizeof *out);
    if (read_seconds_out) *read_seconds_out = 0.0;
    if (!tensor_name || !out) { if (why) snprintf(why, wl, "handle conversion: null input"); return UA_ERR_ARG; }
    int vrc = ua_vp_ok(H, why, wl);
    if (vrc) return vrc;
    int frc = ua_vp_fresh(H, why, wl);
    if (frc) return frc;
    const ud_tensor *T = ud_find(&H->P, tensor_name);
    if (!T) {
        if (why) snprintf(why, wl, "%s: no tensor named %s", H->path, tensor_name);
        return UA_ERR_ARG;
    }
    uint8_t *codes = NULL, *scales = NULL;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int rrc = ud_read_tensor_raw(&H->P, T, &codes, &scales);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (read_seconds_out) *read_seconds_out = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    if (rrc) {
        if (why) snprintf(why, wl, "%s: %s: read failed after admission", H->path, tensor_name);
        return UA_ERR_ADMIT;
    }
    int rc = ua_convert(codes, scales, H->P.bits, H->P.sfmt, T, out, why, wl);
    free(codes); free(scales);
    if (rc == UA_OK) {
        out->src_gen = H->gen;
        snprintf(out->src_path, sizeof out->src_path, "%s", H->path);
    }
    return rc;
}

/* ================= batch conversion (A4) =================
 * Convert every tensor of an admitted pack through its handle, in
 * tensor-table order: one admission (already paid, at ua_vp_admit),
 * then per tensor a read and an in-memory widening. out must have
 * room for ua_vp_count(H) ua_tensors; every slot is written - a
 * converted tensor is a sealed ua_tensor, a refused tensor's slot is
 * left zeroed - and the caller ua_free()s the converted ones. The
 * return is UA_OK when every tensor converted, else the first
 * refusal's code, with why naming the tensor; the report carries the
 * full accounting either way.
 *
 * Cost accounting: admit_seconds is the handle's one admission;
 * read_seconds sums the payload reads; widen_seconds sums the
 * per-tensor conv_seconds (the widen-scope figure: widen + scales
 * copy, as ua_convert defines it); total_seconds is the batch's wall
 * time. When Crew A1's ua_conv_timing lands on main, each converted
 * tensor additionally carries its own phase breakdown (its admission
 * field reads 0 there - the admission lives here, in the handle -
 * and its total covers allocation, widening, scales copy, digest
 * seal and residual for that tensor). */
typedef struct {
    uint32_t ntensors;       /* tensors in the admitted pack */
    uint32_t converted;      /* tensors converted */
    uint32_t refused;        /* tensors refused (slots left zeroed) */
    double admit_seconds;    /* the ONE admission, from the handle */
    double read_seconds;     /* payload reads, summed */
    double widen_seconds;    /* widen + scales copy, summed (conv_seconds scope) */
    double total_seconds;    /* the batch's wall time, admission excluded */
    uint64_t counts_bytes;   /* converted totals, as the ua_tensors record them */
    uint64_t scales_bytes;
    uint64_t packed_bytes;
} ua_batch_report;

static inline int ua_convert_batch(const ua_vpack *H, ua_tensor *out,
                                   ua_batch_report *rep, char *why, size_t wl) {
    if (rep) memset(rep, 0, sizeof *rep);
    if (!out || !rep) { if (why) snprintf(why, wl, "batch conversion: null input"); return UA_ERR_ARG; }
    int vrc = ua_vp_ok(H, why, wl);
    if (vrc) return vrc;
    memset(out, 0, sizeof(ua_tensor) * H->P.n);
    rep->ntensors = H->P.n;
    rep->admit_seconds = H->admit_seconds;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int first_rc = UA_OK;
    for (uint32_t i = 0; i < H->P.n; i++) {
        double rd = 0.0;
        char twhy[512];
        int rc = ua_vp_convert(H, H->P.t[i].name, &out[i], &rd, twhy, sizeof twhy);
        rep->read_seconds += rd;
        if (rc == UA_OK) {
            rep->converted++;
            rep->widen_seconds += out[i].conv_seconds;
            rep->counts_bytes += out[i].counts_bytes;
            rep->scales_bytes += out[i].scales_bytes;
            rep->packed_bytes += out[i].packed_bytes;
        } else {
            rep->refused++;
            if (first_rc == UA_OK) {
                first_rc = rc;
                if (why) snprintf(why, wl, "%s", twhy);
            }
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    rep->total_seconds = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    return first_rc;
}

/* ================= the converter (pack form) =================
 * The production entry point, unchanged in behavior: admit the pack,
 * then widen one tensor. It is now the compatibility wrapper over the
 * handle above (admit, convert, close), so the admission is the
 * handle's - the family's own (ud_open + ud_deep_check, the contract's
 * Part I pattern), completed before any payload byte is read for
 * conversion, once per call as this entry point has always paid it.
 * A refused pack converts nothing, *out is left zeroed, and the return
 * is UA_ERR_ADMIT with the admission reason carried in why.
 * Provenance: the sealed object records the pack's generation hash
 * (the deep check has just verified the content against it), the
 * tensor name, and the pack path. Callers converting more than one
 * tensor from a pack use ua_vp_admit + ua_vp_convert (or
 * ua_convert_batch) and pay the admission once. */
static inline int ua_convert_pack(const char *path, const char *tensor_name,
                                  ua_tensor *out, char *why, size_t wl) {
    const double t_entry = ua_clk_seconds();
    if (out) memset(out, 0, sizeof *out);
    if (!path || !tensor_name || !out) { if (why) snprintf(why, wl, "aligned pack conversion: null input"); return UA_ERR_ARG; }
    ua_vpack H;
    int rc = ua_vp_admit(path, &H, why, wl);
    if (rc) return rc;
    const double admit_seconds = H.admit_seconds;
    rc = ua_vp_convert(&H, tensor_name, out, NULL, why, wl);
    ua_vp_close(&H);
    if (rc == UA_OK) {
        /* Promote the in-memory breakdown to the pack-level call, as the
         * timed form did: the admission phase is the handle's own
         * measured open + deep-check span (H.admit_seconds, captured
         * before the close above), the total becomes this wrapper call
         * up to the sealed object, and the payload read / find land in
         * the named residual. */
        out->timing.admission_seconds = admit_seconds;
        out->timing.total_seconds = ua_clk_seconds() - t_entry;
        out->timing.residual_seconds = out->timing.total_seconds -
            (out->timing.admission_seconds + out->timing.alloc_seconds +
             out->timing.widen_seconds + out->timing.scales_copy_seconds +
             out->timing.digest_seconds);
        if (out->timing.residual_seconds < 0) out->timing.residual_seconds = 0;
    }
    return rc;
}

/* The phase breakdown as report lines: every phase in seconds and as a
 * share of the full-call total, with the widen-scope subtotal named as
 * what it is. Returns the number of bytes written (excluding the NUL),
 * or -1 on a bad argument. */
static inline int ua_timing_report(const ua_tensor *A, char *buf, size_t bl) {
    if (!A || !buf || bl == 0) return -1;
    const ua_conv_timing *T = &A->timing;
    double tot = T->total_seconds > 0 ? T->total_seconds : 1;
    int n = snprintf(buf, bl,
        "conversion timing (CLOCK_MONOTONIC; full-call total %.6f s over %llu count slots):\n"
        "  admission (pack form: open + deep check) %10.6f s (%5.1f%%)\n"
        "  allocation                               %10.6f s (%5.1f%%)\n"
        "  widening (counts)                        %10.6f s (%5.1f%%)\n"
        "  scales copy                              %10.6f s (%5.1f%%)\n"
        "  digest seal (FNV-1a)                     %10.6f s (%5.1f%%)\n"
        "  residual (validation, read, descriptor)  %10.6f s (%5.1f%%)\n"
        "  TOTAL (full call)                        %10.6f s\n"
        "  widen-scope subtotal (conv_seconds: widening + scales copy ONLY;\n"
        "    the historical Crew O figure - NOT the full conversion price) %.6f s\n",
        T->total_seconds, (unsigned long long)A->ncounts,
        T->admission_seconds, 100.0 * T->admission_seconds / tot,
        T->alloc_seconds, 100.0 * T->alloc_seconds / tot,
        T->widen_seconds, 100.0 * T->widen_seconds / tot,
        T->scales_copy_seconds, 100.0 * T->scales_copy_seconds / tot,
        T->digest_seconds, 100.0 * T->digest_seconds / tot,
        T->residual_seconds, 100.0 * T->residual_seconds / tot,
        T->total_seconds, A->conv_seconds);
    if (n < 0 || (size_t)n >= bl) return -1;
    return n;
}

/* ================= the aligned fixed-point lanes =================
 * The packed lane's arithmetic over aligned counts: per group the exact
 * int64 sum ia = sum_k count_k * xq_k, then the fold
 * acc += ia * (sd / step) * 2^-shift in double, group by group in row
 * order - the same operations on the same values as cb_fixp_gemv_raw, so
 * the outputs are bit-identical to the packed lane's. Return codes are
 * the cb_ family's (CB_OK / CB_ERR_WIDTH / CB_ERR_ENVELOPE / CB_ERR_ARG)
 * so the lanes compose with the existing callers' conventions. */
static inline int ua_fixp_gemv_raw(const int16_t *counts, const uint16_t *scales, int rows, int cols, int bits,
                                   const int32_t *xq, int shift, float *y) {
    int NG = (cols + UP_G - 1) / UP_G;
    int step = ud_step(bits);
    if (step < 0) return CB_ERR_WIDTH;
    double inv = ldexp(1.0, -shift);
    for (int r = 0; r < rows; r++) {
        const int16_t *rc = counts + (size_t)r * NG * UP_G;
        const uint16_t *rs = scales + (size_t)r * NG;
        double acc = 0;
        for (int g = 0; g < NG; g++) {
            const int16_t *cg = rc + (size_t)g * UP_G;
            const int32_t *xg = xq + (size_t)g * UP_G;
            int n = g * UP_G + UP_G <= cols ? UP_G : cols - g * UP_G;
            int64_t ia = 0;
            for (int k = 0; k < n; k++) ia += (int64_t)cg[k] * (int64_t)xg[k];
            double gs = rs[g] ? (double)up_h2f(rs[g]) / (double)step : 0.0;
            acc += (double)ia * gs * inv;
        }
        y[r] = (float)acc;
    }
    return CB_OK;
}
static inline int ua_fixp_gemv_raw_f32(const int16_t *counts, const float *scales, int rows, int cols, int bits,
                                       const int32_t *xq, int shift, float *y) {
    int NG = (cols + UP_G - 1) / UP_G;
    int step = ud_step(bits);
    if (step < 0) return CB_ERR_WIDTH;
    double inv = ldexp(1.0, -shift);
    for (int r = 0; r < rows; r++) {
        const int16_t *rc = counts + (size_t)r * NG * UP_G;
        const float *rs = scales + (size_t)r * NG;
        double acc = 0;
        for (int g = 0; g < NG; g++) {
            const int16_t *cg = rc + (size_t)g * UP_G;
            const int32_t *xg = xq + (size_t)g * UP_G;
            int n = g * UP_G + UP_G <= cols ? UP_G : cols - g * UP_G;
            int64_t ia = 0;
            for (int k = 0; k < n; k++) ia += (int64_t)cg[k] * (int64_t)xg[k];
            double gs = (double)rs[g] / (double)step;
            acc += (double)ia * gs * inv;
        }
        y[r] = (float)acc;
    }
    return CB_OK;
}

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
/* One group's exact int64 sum from aligned counts: 32 counts at a time
 * widened in-vector (int16 -> int32), products by the mul_epi32 even/odd
 * construction of cb_fixp_group_simd. Integer addition is associative and
 * no partial sum can overflow inside the envelope, so the result equals
 * the scalar form's sum exactly. */
static inline int64_t ua_fixp_group_simd(const int16_t *cv, const int32_t *xq, int n) {
    __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
    int k = 0;
    for (; k + 32 <= n; k += 32) {
        __m512i a0 = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i *)(cv + k)));
        __m512i a1 = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i *)(cv + k + 16)));
        __m512i b0 = _mm512_loadu_si512(xq + k);
        __m512i b1 = _mm512_loadu_si512(xq + k + 16);
        acc0 = _mm512_add_epi64(acc0, _mm512_mul_epi32(a0, b0));
        acc1 = _mm512_add_epi64(acc1, _mm512_mul_epi32(_mm512_srli_epi64(a0, 32), _mm512_srli_epi64(b0, 32)));
        acc0 = _mm512_add_epi64(acc0, _mm512_mul_epi32(a1, b1));
        acc1 = _mm512_add_epi64(acc1, _mm512_mul_epi32(_mm512_srli_epi64(a1, 32), _mm512_srli_epi64(b1, 32)));
    }
    __m512i s = _mm512_add_epi64(acc0, acc1);
    int64_t lane[8];
    _mm512_storeu_si512(lane, s);
    int64_t ia = ((lane[0] + lane[1]) + (lane[2] + lane[3])) + ((lane[4] + lane[5]) + (lane[6] + lane[7]));
    for (; k < n; k++) ia += (int64_t)cv[k] * (int64_t)xq[k];
    return ia;
}
static inline int ua_fixp_gemv_simd(const int16_t *counts, const uint16_t *scales, int rows, int cols, int bits,
                                    const int32_t *xq, int shift, float *y) {
    int NG = (cols + UP_G - 1) / UP_G;
    int step = ud_step(bits);
    if (step < 0) return CB_ERR_WIDTH;
    double inv = ldexp(1.0, -shift);
    for (int r = 0; r < rows; r++) {
        const int16_t *rc = counts + (size_t)r * NG * UP_G;
        const uint16_t *rs = scales + (size_t)r * NG;
        double acc = 0;
        for (int g = 0; g < NG; g++) {
            int n = g * UP_G + UP_G <= cols ? UP_G : cols - g * UP_G;
            int64_t ia = ua_fixp_group_simd(rc + (size_t)g * UP_G, xq + (size_t)g * UP_G, n);
            double gs = rs[g] ? (double)up_h2f(rs[g]) / (double)step : 0.0;
            acc += (double)ia * gs * inv;
        }
        y[r] = (float)acc;
    }
    return CB_OK;
}
static inline int ua_fixp_gemv_simd_f32(const int16_t *counts, const float *scales, int rows, int cols, int bits,
                                        const int32_t *xq, int shift, float *y) {
    int NG = (cols + UP_G - 1) / UP_G;
    int step = ud_step(bits);
    if (step < 0) return CB_ERR_WIDTH;
    double inv = ldexp(1.0, -shift);
    for (int r = 0; r < rows; r++) {
        const int16_t *rc = counts + (size_t)r * NG * UP_G;
        const float *rs = scales + (size_t)r * NG;
        double acc = 0;
        for (int g = 0; g < NG; g++) {
            int n = g * UP_G + UP_G <= cols ? UP_G : cols - g * UP_G;
            int64_t ia = ua_fixp_group_simd(rc + (size_t)g * UP_G, xq + (size_t)g * UP_G, n);
            double gs = (double)rs[g] / (double)step;
            acc += (double)ia * gs * inv;
        }
        y[r] = (float)acc;
    }
    return CB_OK;
}
#endif /* AVX512F+DQ */

/* Checked entries: the packed lane's envelope discipline, verbatim -
 * cb_fixp_check on (hmax, per-group run, caller's xq_absmax) before any
 * data is touched. */
static inline int ua_fixp_gemv(const int16_t *counts, const uint16_t *scales, int rows, int cols, int bits,
                               const int32_t *xq, int shift, int64_t xq_absmax, float *y) {
    int hmax = ud_hmax(bits);
    if (hmax < 0) return CB_ERR_WIDTH;
    if (!counts || !scales || !xq || !y || rows <= 0 || cols <= 0) return CB_ERR_ARG;
    int run = cols < UP_G ? cols : UP_G;
    if (!cb_fixp_check(hmax, run, xq_absmax)) return CB_ERR_ENVELOPE;
    return ua_fixp_gemv_raw(counts, scales, rows, cols, bits, xq, shift, y);
}
static inline int ua_fixp_gemv_f32(const int16_t *counts, const float *scales, int rows, int cols, int bits,
                                   const int32_t *xq, int shift, int64_t xq_absmax, float *y) {
    int hmax = ud_hmax(bits);
    if (hmax < 0) return CB_ERR_WIDTH;
    if (!counts || !scales || !xq || !y || rows <= 0 || cols <= 0) return CB_ERR_ARG;
    int run = cols < UP_G ? cols : UP_G;
    if (!cb_fixp_check(hmax, run, xq_absmax)) return CB_ERR_ENVELOPE;
    return ua_fixp_gemv_raw_f32(counts, scales, rows, cols, bits, xq, shift, y);
}
/* Dispatched entries: SIMD when compiled in and present, else scalar.
 * Bit-identical to the scalar forms inside the envelope, and to the
 * packed lane's dispatched forms on the same payload. */
static inline int ua_fixp_gemv_auto(const int16_t *counts, const uint16_t *scales, int rows, int cols, int bits,
                                    const int32_t *xq, int shift, int64_t xq_absmax, float *y) {
    int hmax = ud_hmax(bits);
    if (hmax < 0) return CB_ERR_WIDTH;
    if (!counts || !scales || !xq || !y || rows <= 0 || cols <= 0) return CB_ERR_ARG;
    int run = cols < UP_G ? cols : UP_G;
    if (!cb_fixp_check(hmax, run, xq_absmax)) return CB_ERR_ENVELOPE;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq"))
        return ua_fixp_gemv_simd(counts, scales, rows, cols, bits, xq, shift, y);
#endif
    return ua_fixp_gemv_raw(counts, scales, rows, cols, bits, xq, shift, y);
}
static inline int ua_fixp_gemv_auto_f32(const int16_t *counts, const float *scales, int rows, int cols, int bits,
                                        const int32_t *xq, int shift, int64_t xq_absmax, float *y) {
    int hmax = ud_hmax(bits);
    if (hmax < 0) return CB_ERR_WIDTH;
    if (!counts || !scales || !xq || !y || rows <= 0 || cols <= 0) return CB_ERR_ARG;
    int run = cols < UP_G ? cols : UP_G;
    if (!cb_fixp_check(hmax, run, xq_absmax)) return CB_ERR_ENVELOPE;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq"))
        return ua_fixp_gemv_simd_f32(counts, scales, rows, cols, bits, xq, shift, y);
#endif
    return ua_fixp_gemv_raw_f32(counts, scales, rows, cols, bits, xq, shift, y);
}

/* ================= object-level execution =================
 * Execute one GEMV over an aligned tensor: structural validation first
 * (a truncated or inconsistent descriptor is refused by name, y
 * untouched), activation quantization at the requested shift (0 = the
 * Q24 default, the packed lane's research configuration), then the
 * dispatched aligned lane in the object's own sfmt form. qstats_out
 * receives cb_fixp_quantize's accounting, as in ntx_gemv_udec. */
static inline int ua_gemv(const ua_tensor *A, const float *x, int shift, float *y,
                          cb_qstats *qstats_out, char *why, size_t wl) {
    if (ua_struct_ok(A, why, wl)) return UA_ERR_STRUCT;
    if (!x || !y) { if (why) snprintf(why, wl, "aligned GEMV: null activation or output"); return UA_ERR_ARG; }
    if (shift == 0) shift = 24;
    int32_t *xq = (int32_t *)malloc((size_t)A->cols * sizeof(int32_t));
    if (!xq) { if (why) snprintf(why, wl, "aligned GEMV: out of memory"); return UA_ERR_NOMEM; }
    cb_qstats qs;
    if (cb_fixp_quantize(x, A->cols, shift, xq, &qs) != CB_OK) { free(xq); if (why) snprintf(why, wl, "aligned GEMV: activation quantization refused (shift %d)", shift); return UA_ERR_ARG; }
    int64_t xq_absmax = 0;
    for (int k = 0; k < A->cols; k++) { int64_t v = xq[k] < 0 ? -(int64_t)xq[k] : (int64_t)xq[k]; if (v > xq_absmax) xq_absmax = v; }
    int rc;
    if (A->sfmt == UD_SFMT_F32)
        rc = ua_fixp_gemv_auto_f32(A->counts, (const float *)A->scales, A->rows, A->cols, A->bits, xq, shift, xq_absmax, y);
    else
        rc = ua_fixp_gemv_auto(A->counts, (const uint16_t *)A->scales, A->rows, A->cols, A->bits, xq, shift, xq_absmax, y);
    free(xq);
    if (qstats_out) *qstats_out = qs;
    if (rc == CB_ERR_ENVELOPE) { if (why) snprintf(why, wl, "aligned GEMV: fixed-point envelope refused this geometry"); return UA_ERR_ENVELOPE; }
    if (rc != CB_OK) { if (why) snprintf(why, wl, "aligned GEMV: lane refused (%d)", rc); return UA_ERR_ARG; }
    return UA_OK;
}

/* ================= explicit representation selection =================
 * The selection surface beside nt_exec: one GEMV, the representation
 * chosen by the caller's repr argument - never by policy, never by
 * default. UA_REPR_PACKED routes to the production packed fixed-point
 * lane (cb_fixp_gemv_auto / _f32) over the caller's packed payload, with
 * nt_exec's activation handling (quantize, measure, check). UA_REPR_ALIGNED
 * routes to ua_gemv over the aligned object A, after cross-checking that
 * A is the widening of THIS tensor: width, scale format, and geometry
 * must match the packed arguments exactly, or the selection is refused
 * by name - an aligned object is never executed against a different
 * tensor's identity. sfmt selects the packed payload's scale form for
 * the PACKED route and is the cross-check tag for the ALIGNED route. */
static inline int ua_gemv_repr(int repr, const ua_tensor *A,
                               const uint8_t *codes, const void *scales, int bits, int sfmt,
                               int rows, int cols, const float *x, int shift, float *y,
                               cb_qstats *qstats_out, char *why, size_t wl) {
    if (repr == UA_REPR_ALIGNED) {
        if (ua_struct_ok(A, why, wl)) return UA_ERR_STRUCT;
        if (A->bits != bits || A->sfmt != sfmt || A->rows != rows || A->cols != cols) {
            if (why) snprintf(why, wl, "aligned selection refused: the aligned object is UDEC%d sfmt %d, %dx%d, but the workload names UDEC%d sfmt %d, %dx%d - an aligned object executes only against its own tensor",
                              A->bits, A->sfmt, A->rows, A->cols, bits, sfmt, rows, cols);
            return UA_ERR_ARG;
        }
        return ua_gemv(A, x, shift, y, qstats_out, why, wl);
    }
    if (repr != UA_REPR_PACKED) {
        if (why) snprintf(why, wl, "representation %d does not exist (0 = packed, 1 = aligned); no representation is substituted", repr);
        return UA_ERR_ARG;
    }
    if (!codes || !scales || !x || !y || rows <= 0 || cols <= 0) { if (why) snprintf(why, wl, "packed selection: null or inconsistent inputs"); return UA_ERR_ARG; }
    if (!ud_sfmt_ok(sfmt)) { if (why) snprintf(why, wl, "packed selection: scale format %d unsupported (1 = binary16 scales, 2 = binary32 scales; a scale payload is never reinterpreted under another format)", sfmt); return UA_ERR_SFMT; }
    if (shift == 0) shift = 24;
    int32_t *xq = (int32_t *)malloc((size_t)cols * sizeof(int32_t));
    if (!xq) { if (why) snprintf(why, wl, "packed selection: out of memory"); return UA_ERR_NOMEM; }
    cb_qstats qs;
    if (cb_fixp_quantize(x, cols, shift, xq, &qs) != CB_OK) { free(xq); if (why) snprintf(why, wl, "packed selection: activation quantization refused (shift %d)", shift); return UA_ERR_ARG; }
    int64_t xq_absmax = 0;
    for (int k = 0; k < cols; k++) { int64_t v = xq[k] < 0 ? -(int64_t)xq[k] : (int64_t)xq[k]; if (v > xq_absmax) xq_absmax = v; }
    int rc;
    if (sfmt == UD_SFMT_F32)
        rc = cb_fixp_gemv_auto_f32(codes, (const float *)scales, rows, cols, bits, xq, shift, xq_absmax, y);
    else
        rc = cb_fixp_gemv_auto(codes, (const uint16_t *)scales, rows, cols, bits, xq, shift, xq_absmax, y);
    free(xq);
    if (qstats_out) *qstats_out = qs;
    if (rc == CB_ERR_ENVELOPE) { if (why) snprintf(why, wl, "packed selection: fixed-point envelope refused this geometry"); return UA_ERR_ENVELOPE; }
    if (rc == CB_ERR_WIDTH) { if (why) snprintf(why, wl, "packed selection: UDEC bits %d, not 8, 12 or 16", bits); return UA_ERR_WIDTH; }
    if (rc != CB_OK) { if (why) snprintf(why, wl, "packed selection: lane refused (%d)", rc); return UA_ERR_ARG; }
    return UA_OK;
}
#endif /* U_ALIGNED_H */
