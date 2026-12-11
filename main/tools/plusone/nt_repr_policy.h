/* nt_repr_policy.h - Crew R (representation policy research): a bounded,
 * deterministic, inspectable selection policy over the three runtime
 * representations of a UDEC tensor - PACKED, TRANSIENT (per-group tile),
 * and persistent ALIGNED (Crew O's u_aligned.h) - under the Post-
 * Integration Performance and Platform Expansion Directive, 2026-12-10,
 * section 2 (Gizmo; authorized in full by JD the same day).
 *
 * RESEARCH PROTOTYPE. This module RECOMMENDS; it does not select for
 * production. The directive's hard rule stands: persistent alignment
 * remains explicitly selectable until policy validation supports
 * automatic selection. Shipping behavior is unchanged by this header -
 * nt_exec's AUTO never heard of representations, and ua_gemv_repr still
 * takes the caller's explicit UA_REPR_* argument on every call. What
 * this module adds is the decision procedure, the accounting, and the
 * printed evidence a caller (or a future validated policy) needs:
 * given a tensor, a session shape, a memory ceiling, and a measured
 * cost calibration, which representation should execute, what does each
 * one cost over the session, where is the break-even, and what exactly
 * decided it. Automatic selection is exercised only inside the
 * evaluation harness (nt_repr_eval.c), as simulation.
 *
 * ---- The three representations (independent runtime choices) ----
 *   RP_PACKED    the packed store executed through the dispatched
 *                production lane (cb_fixp_gemv_auto). No conversion, no
 *                residency beyond the pack itself.
 *   RP_TRANSIENT the packed store executed through the scalar
 *                transient-tile form (cb_fixp_gemv_raw: each group is
 *                unpacked into a 256 B stack tile once, then dotted).
 *                No conversion; auxiliary residency is one tile per
 *                thread. This is Crew N's "tile" arm's production
 *                counterpart.
 *   RP_ALIGNED   Crew O's persistent widening (ua_convert /
 *                ua_fixp_gemv_auto): counts widened once into aligned
 *                16-bit storage, then executed with no per-group
 *                extraction. One-time conversion cost, additional
 *                residency, bit-identical outputs to the packed lane
 *                (Crew O's memcmp proof - the representations differ in
 *                encoding and cost, never in arithmetic).
 *
 * ---- The session cost model (dense-transformer access) ----
 * The general case is a dense transformer: in autoregressive decode
 * every weight tensor is touched exactly once per generated token, so
 * a tensor's expected reuse over a session IS the token count; prefill
 * is a separate batched pass over the same tensors, once per prompt.
 * Skewed access (a few hot tensors, many cold ones) is the MoE/adapter
 * special case, evaluated separately and labeled as such in
 * nt_repr_eval.c; it is never the model's assumption. For a tensor of
 * W weights, T expected decode tokens and P expected prefill passes:
 *
 *   cost(PACKED)    = T * W * c_packed_dec  + P * W * c_packed_batch
 *   cost(TRANSIENT) = T * W * c_tile_dec    + P * W * c_tile_batch
 *   cost(ALIGNED)   = W * c_conv
 *                   + T * W * c_aligned_dec + P * W * c_aligned_batch
 *
 * with all c in cycles per weight from the caller's calibration
 * (rp_costs). The break-even on the decode axis, against alternative
 * form f, solves cost(ALIGNED) = cost(f) for T:
 *
 *   T*_f = (c_conv + P * (c_aligned_batch - c_f_batch))
 *          / (c_f_dec - c_aligned_dec)          [cycles per weight]
 *
 * and the plan's T* is the LARGEST T*_f over the feasible
 * non-converting forms: ALIGNED must catch every alternative, so the
 * binding crossing governs (0 when ALIGNED already wins at T = 0 on
 * prefill economics; +inf when no finite crossing exists because
 * ALIGNED's decode rate does not beat some alternative's). At T
 * exactly T* the costs tie, and the tie-break recommends the
 * non-converting form - ALIGNED is recommended strictly above T*.
 *
 * ---- Memory accounting (the directive's list, made exact) ----
 * All byte figures are computed from the tensor geometry, never taken
 * on trust: groups of UP_G (128); packed codes occupy ud_gbytes(bits)
 * per group (128 / 192 / 256 B at UDEC8/12/16); aligned counts occupy
 * 256 B per group at every width, so the aligned form grows the codes
 * by +100% / +33.3% / +0% by width; scales are copied at the source's
 * stored bytes (ud_sbytes_pg: 2 B/group at sfmt 1, 4 B/group at
 * sfmt 2) in both forms. Feasibility of a form is:
 *
 *   PACKED:    pack_bytes + headroom <= ceiling
 *   TRANSIENT: pack_bytes + threads * 256 B + headroom <= ceiling
 *   ALIGNED:   (pack_bytes if the pack remains resident) + aligned_bytes
 *              + headroom <= ceiling
 *
 * headroom is the caller's reserved runtime headroom (activation
 * buffers, KV-cache growth over the session's context, runtime
 * reserve) - an explicit input, printed with every decision, never
 * estimated silently by the policy. The pack-residency question is
 * likewise an explicit input (pack_remains_resident): under cache
 * semantics the admitted pack stays the source of truth and the
 * aligned object is additional (Crew O's model); a caller that drops
 * the pack after conversion says so and is accounted accordingly.
 * Conversion's temporary allocation is the aligned object itself (the
 * converter allocates counts + scales while reading the resident
 * pack), so the ALIGNED feasibility sum is also the conversion-time
 * peak; no third term appears.
 *
 * ---- Decision procedure ----
 *   1. Validate: geometry, format, session shape, calibration.
 *      Refusals are named (RP_ERR_*) with the reason in the plan.
 *   2. Pin first, absolutely (Crew H's discipline): a pinned
 *      representation is honored if it exists and is feasible, and
 *      refused BY NAME if it is not - never silently replaced. The
 *      plan still prints what recommendation mode would have chosen.
 *   3. Otherwise recommend the feasible form of minimum session cost.
 *      Exact ties (within a relative 1e-9) break toward the
 *      non-converting form of lower residency, in the order PACKED,
 *      TRANSIENT, ALIGNED: conversion is never recommended on a tie.
 *   4. Print the deciding quantities: every form's session cost, the
 *      break-even T*, the memory sums against the ceiling, the
 *      session shape assumed. A decision a caller cannot re-derive
 *      from the plan's own printed numbers is a defect in this module.
 *
 * rp_select is a pure function of (workload, costs): no thread input,
 * no timing, no environment reads - the same inputs recommend the same
 * representation in every process. The battery (nt_repr_policy_test.c)
 * proves determinism, pin absoluteness, refusal correctness, decision
 * print, and the memory accounting against a real ua_convert object.
 *
 * Calibration provenance: rp_costs is caller-supplied. The presets
 * below (rp_costs_bench_2026_12_10) are Crew N's native-build lane
 * figures (EPYC 9D25 VM, TSC 1.498 GHz; decode B=1 medians, batched
 * B=64). The CONVERSION figure has a scope history that matters:
 *
 *   - As first shipped (Crew R, 2026-12-10) c_conv was 2.32 cyc/w:
 *     Crew O's production-converter figure (1.30-1.81 ns/w native, mid
 *     1.55 ns/w), which is the converter's internal conv_seconds clock
 *     - WIDEN-SCOPE: the widen loop plus the scales copy only. It
 *     excludes allocation and the FNV digest seal, so it is NOT the
 *     price a session pays for conversion. That historical figure is
 *     preserved, under its own differentiated name, as
 *     RP_CONV_WIDEN_SCOPE_NSPW / RP_CONV_WIDEN_SCOPE_CYCW below.
 *   - Crew V (overnight campaign, 2026-12-11) measured the FULL
 *     ua_convert call - allocation, widening, scales copy, digest
 *     seal - at 4.5-5.5 ns/w on this bench class, and showed the
 *     widen-scope preset therefore underestimated session break-evens
 *     by 56-82%; fed full-call constants, this procedure reproduces
 *     the measured crossings (its report, section 5).
 *   - Crew A1 (Morning Technical Disposition A1, 2026-12-11;
 *     authorized by JD) recalibrated the presets' c_conv to the
 *     full-call scope, per geometry class, from Crew V's medians.
 *     The lane figures are unchanged Crew N provenance.
 *
 * The presets are a starting calibration for this bench class, not
 * universal constants: nt_repr_eval.c re-measures every one of them
 * on the bench it runs on (its conversion figure is now the full
 * call, via ua_conv_timing.total_seconds), and the research report
 * records both sets. Direction by JD. Implementation by Elfie
 * (Muse Wonder), Crew R, 2026-12-10; A1 recalibration by Crew A1,
 * 2026-12-11. */
#ifndef NT_REPR_POLICY_H
#define NT_REPR_POLICY_H
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include "u_aligned.h"   /* ua_tensor accounting, ud_* geometry, UP_G */

/* Representations. Values are the policy's own; ua_gemv_repr's
 * UA_REPR_* names the two executable routes of today (PACKED and
 * ALIGNED) and RP_TRANSIENT names the packed store's tile execution
 * form, which ua_gemv_repr's PACKED route does not distinguish. */
enum { RP_PACKED = 0, RP_TRANSIENT = 1, RP_ALIGNED = 2 };
#define RP_NREPR 3

enum { RP_MODE_RECOMMEND = 0, RP_MODE_PINNED = 1 };

enum { RP_OK = 0,
       RP_ERR_ARG = -1,            /* null / inconsistent inputs */
       RP_ERR_FORMAT = -2,         /* width or sfmt the aligned converter refuses */
       RP_ERR_PIN_MEMORY = -3,     /* the pinned form cannot fit the stated ceiling */
       RP_ERR_PIN_UNAVAILABLE = -4,/* the pinned representation does not exist */
       RP_ERR_MEMORY = -5 };       /* recommend mode: no form fits the stated ceiling */

/* Measured cost calibration, cycles per weight. dec = single-row
 * decode sweep; batch = one batched (prefill-shape) sweep; conv = the
 * one-time conversion, ALIGNED only, priced at FULL-CALL scope: the
 * whole ua_convert call (allocation, widening, scales copy, digest
 * seal), never the widen-scope subtotal (see RP_CONV_WIDEN_SCOPE_*
 * below). All six lane figures and the conversion figure come from
 * the same calibration run class. */
typedef struct {
    double c_packed_dec, c_packed_batch;
    double c_tile_dec,   c_tile_batch;
    double c_aligned_dec, c_aligned_batch;
    double c_conv;
} rp_costs;

/* Workload: tensor identity and geometry, the session shape, and the
 * memory situation. All selection inputs are explicit. */
typedef struct {
    int bits;                    /* UDEC width: 8, 12 or 16 */
    int sfmt;                    /* UD_SFMT_F16 (1) or UD_SFMT_F32 (2) */
    int rows, cols;
    int64_t expected_tokens;     /* decode sweeps over this tensor */
    int64_t prefill_passes;      /* batched sweeps over this tensor */
    uint64_t memory_ceiling;     /* bytes; UINT64_MAX = unconstrained */
    uint64_t reserved_headroom;  /* activations + KV growth + runtime reserve */
    int pack_remains_resident;   /* 1: aligned is additional to the pack */
    int nthreads;                /* transient-tile auxiliary accounting */
    int mode;                    /* RP_MODE_* */
    int pinned_repr;             /* RP_* when mode is RP_MODE_PINNED */
} rp_workload;

/* The plan: the recommendation (or honored pin), the full cost and
 * memory accounting it rests on, and the printed deciding quantities. */
typedef struct {
    int repr;                    /* chosen RP_*; -1 when selection failed */
    int recommended_repr;        /* what recommendation mode chooses for these inputs */
    int pinned;                  /* 1: the choice is the caller's pin, honored */
    double cost[RP_NREPR];       /* session cycles per form; -1 when infeasible */
    int feasible;                /* bitmask: bit RP_* set when the form fits */
    double t_star;               /* break-even decode tokens vs the best alternative; HUGE_VAL = never */
    uint64_t pack_bytes;         /* the packed tensor's codes + scales bytes */
    uint64_t aligned_bytes;      /* the aligned object's counts + scales bytes */
    uint64_t required[RP_NREPR]; /* residency sum each form must fit under the ceiling */
    char reason[512];            /* the deciding quantities, printed */
} rp_plan;

static inline const char *rp_repr_name(int repr) {
    switch (repr) {
        case RP_PACKED: return "PACKED";
        case RP_TRANSIENT: return "TRANSIENT";
        case RP_ALIGNED: return "ALIGNED";
        default: return "?";
    }
}

/* Byte accounting from geometry alone - the same figures ua_convert
 * records in the object (cross-checked in the battery). */
static inline uint64_t rp_pack_bytes(int bits, int sfmt, int rows, int cols) {
    uint64_t ngr = (uint64_t)((cols + UP_G - 1) / UP_G);
    return (uint64_t)rows * ngr * (uint64_t)(ud_gbytes(bits) + ud_sbytes_pg(sfmt));
}
static inline uint64_t rp_aligned_bytes(int sfmt, int rows, int cols) {
    uint64_t ngr = (uint64_t)((cols + UP_G - 1) / UP_G);
    return (uint64_t)rows * ngr * (uint64_t)(UP_G * 2 + ud_sbytes_pg(sfmt));
}

/* Session cost of one form, cycles. Converting forms pay c_conv once. */
static inline double rp_session_cost(const rp_workload *W, const rp_costs *C, int repr) {
    double w = (double)W->rows * (double)W->cols;
    double t = (double)W->expected_tokens, p = (double)W->prefill_passes;
    switch (repr) {
        case RP_PACKED:    return w * (t * C->c_packed_dec  + p * C->c_packed_batch);
        case RP_TRANSIENT: return w * (t * C->c_tile_dec    + p * C->c_tile_batch);
        case RP_ALIGNED:   return w * (C->c_conv + t * C->c_aligned_dec + p * C->c_aligned_batch);
        default: return -1;
    }
}

/* Break-even on the decode axis against one alternative form, in
 * tokens: the smallest T at which ALIGNED's session cost (at the
 * workload's prefill count) is <= the alternative's. HUGE_VAL when
 * ALIGNED's decode rate does not beat the alternative's and it is not
 * already ahead at T = 0; 0 when it is already ahead at T = 0. */
static inline double rp_t_star_vs(const rp_workload *W, const rp_costs *C, int alt) {
    double a_dec = C->c_aligned_dec, a_bat = C->c_aligned_batch;
    double f_dec = alt == RP_PACKED ? C->c_packed_dec : C->c_tile_dec;
    double f_bat = alt == RP_PACKED ? C->c_packed_batch : C->c_tile_batch;
    double num = C->c_conv + (double)W->prefill_passes * (a_bat - f_bat);
    double den = f_dec - a_dec;
    if (num <= 0) return 0;             /* ahead before the first token */
    if (den <= 0) return HUGE_VAL;      /* never catches up on the decode axis */
    return num / den;
}

static inline int rp_costs_ok(const rp_costs *C) {
    if (!C) return 0;
    const double v[7] = { C->c_packed_dec, C->c_packed_batch, C->c_tile_dec, C->c_tile_batch,
                          C->c_aligned_dec, C->c_aligned_batch, C->c_conv };
    for (int i = 0; i < 7; i++) if (!(v[i] >= 0) || !isfinite(v[i])) return 0;
    return 1;
}

/* Select (recommend or honor a pin). Returns RP_OK and fills *P on
 * success; a negative RP_ERR_* with the reason in P->reason when no
 * legal answer exists. Pure function of (workload, costs). */
static inline int rp_select(const rp_workload *W, const rp_costs *C, rp_plan *P) {
    if (!P) return RP_ERR_ARG;
    memset(P, 0, sizeof *P);
    P->repr = -1; P->recommended_repr = -1;
    if (!W || !rp_costs_ok(C) || W->rows <= 0 || W->cols <= 0 ||
        W->expected_tokens < 0 || W->prefill_passes < 0 || W->nthreads < 0 ||
        (W->mode != RP_MODE_RECOMMEND && W->mode != RP_MODE_PINNED)) {
        snprintf(P->reason, sizeof P->reason, "invalid workload or calibration inputs");
        return RP_ERR_ARG;
    }
    if (!ud_width_ok(W->bits) || !ud_sfmt_ok(W->sfmt)) {
        snprintf(P->reason, sizeof P->reason,
                 "format refused: UDEC bits %d / sfmt %d - the aligned converter admits widths 8, 12, 16 "
                 "and scale formats 1 (binary16) and 2 (binary32) only; no representation is substituted",
                 W->bits, W->sfmt);
        return RP_ERR_FORMAT;
    }
    P->pack_bytes = rp_pack_bytes(W->bits, W->sfmt, W->rows, W->cols);
    P->aligned_bytes = rp_aligned_bytes(W->sfmt, W->rows, W->cols);
    uint64_t tile_aux = (uint64_t)(W->nthreads > 0 ? W->nthreads : 1) * (uint64_t)(UP_G * 2);
    P->required[RP_PACKED]    = P->pack_bytes + W->reserved_headroom;
    P->required[RP_TRANSIENT] = P->pack_bytes + tile_aux + W->reserved_headroom;
    P->required[RP_ALIGNED]   = (W->pack_remains_resident ? P->pack_bytes : 0) + P->aligned_bytes + W->reserved_headroom;
    for (int r = 0; r < RP_NREPR; r++) {
        if (P->required[r] <= W->memory_ceiling) {
            P->feasible |= (1 << r);
            P->cost[r] = rp_session_cost(W, C, r);
        } else {
            P->cost[r] = -1;
        }
    }
    /* Recommendation: minimum session cost among feasible forms; ties
     * within a relative 1e-9 break toward the non-converting form of
     * lower residency (iteration order PACKED, TRANSIENT, ALIGNED and
     * a strict improvement test give exactly that). */
    int rec = -1; double rec_cost = 0;
    for (int r = 0; r < RP_NREPR; r++) {
        if (!(P->feasible & (1 << r))) continue;
        if (rec < 0 || P->cost[r] < rec_cost - 1e-9 * (rec_cost > 1 ? rec_cost : 1)) { rec = r; rec_cost = P->cost[r]; }
    }
    P->recommended_repr = rec;
    /* Break-even: ALIGNED must catch EVERY feasible non-converting
     * alternative, so the binding (largest) crossing governs. */
    {
        double tstar = -1;
        for (int r = 0; r < RP_NREPR; r++) {
            if (r == RP_ALIGNED || !(P->feasible & (1 << r))) continue;
            double ts = rp_t_star_vs(W, C, r);
            if (ts > tstar) tstar = ts;
        }
        P->t_star = tstar < 0 ? HUGE_VAL : tstar;
    }
    char tsbuf[32];
    if (P->t_star == HUGE_VAL) snprintf(tsbuf, sizeof tsbuf, "never");
    else snprintf(tsbuf, sizeof tsbuf, "%.2f", P->t_star);

    if (W->mode == RP_MODE_PINNED) {
        int pin = W->pinned_repr;
        if (pin < 0 || pin >= RP_NREPR) {
            snprintf(P->reason, sizeof P->reason,
                     "pinned representation %d does not exist (0 = PACKED, 1 = TRANSIENT, 2 = ALIGNED); the pin is refused, not replaced", pin);
            return RP_ERR_PIN_UNAVAILABLE;
        }
        if (!(P->feasible & (1 << pin))) {
            snprintf(P->reason, sizeof P->reason,
                     "pinned %s refused: it requires %llu bytes (pack %llu + aligned %llu + headroom %llu) "
                     "against a ceiling of %llu; the pin is honored or refused by name, never silently replaced",
                     rp_repr_name(pin), (unsigned long long)P->required[pin],
                     (unsigned long long)P->pack_bytes, (unsigned long long)P->aligned_bytes,
                     (unsigned long long)W->reserved_headroom, (unsigned long long)W->memory_ceiling);
            return RP_ERR_PIN_MEMORY;
        }
        P->repr = pin; P->pinned = 1;
        snprintf(P->reason, sizeof P->reason,
                 "pinned %s honored: session cost %.4g cyc (recommendation mode would choose %s at %.4g cyc); "
                 "break-even T* = %s tokens; residency %llu of ceiling %llu bytes",
                 rp_repr_name(pin), P->cost[pin],
                 rec >= 0 ? rp_repr_name(rec) : "none", rec >= 0 ? rec_cost : -1.0, tsbuf,
                 (unsigned long long)P->required[pin], (unsigned long long)W->memory_ceiling);
        return RP_OK;
    }

    if (rec < 0) {
        snprintf(P->reason, sizeof P->reason,
                 "no representation fits: even PACKED requires %llu bytes (pack %llu + headroom %llu) "
                 "against a ceiling of %llu; the ceiling or the headroom must move, no form is substituted",
                 (unsigned long long)P->required[RP_PACKED], (unsigned long long)P->pack_bytes,
                 (unsigned long long)W->reserved_headroom, (unsigned long long)W->memory_ceiling);
        return RP_ERR_MEMORY;
    }
    P->repr = rec;
    snprintf(P->reason, sizeof P->reason,
             "recommend %s: session cost %.4g cyc vs PACKED %.4g, TRANSIENT %.4g, ALIGNED %.4g "
             "(T = %lld tokens, P = %lld prefill, W = %lld weights); break-even T* = %s tokens; "
             "residency %llu (pack %llu, aligned %llu, headroom %llu) of ceiling %llu bytes",
             rp_repr_name(rec), rec_cost,
             P->cost[RP_PACKED], P->cost[RP_TRANSIENT], P->cost[RP_ALIGNED],
             (long long)W->expected_tokens, (long long)W->prefill_passes,
             (long long)W->rows * (long long)W->cols, tsbuf,
             (unsigned long long)P->required[rec], (unsigned long long)P->pack_bytes,
             (unsigned long long)P->aligned_bytes, (unsigned long long)W->reserved_headroom,
             (unsigned long long)W->memory_ceiling);
    return RP_OK;
}

/* ---- The historical WIDEN-SCOPE conversion figure, preserved under
 * its own differentiated name (Disposition A1, 2026-12-11) ----
 * Crew O's production-converter measurement (2026-12-10): 1.30-1.81
 * ns/w, mid 1.55 ns/w = 2.32 cyc/w at 1.498 GHz. This is the scope of
 * the converter's internal conv_seconds clock: the widen loop plus
 * the scales copy ONLY. It excludes allocation and the digest seal.
 * It is a true measurement of the quantity it prices, and it is NOT
 * the price a session pays for conversion - never feed it to
 * rp_costs.c_conv. The session price is the full call (presets
 * below); ua_conv_timing in u_aligned.h now records both scopes on
 * every conversion, so the distinction is mechanical, not editorial. */
#define RP_CONV_WIDEN_SCOPE_NSPW 1.55   /* Crew O, 2026-12-10, widen+copy only */
#define RP_CONV_WIDEN_SCOPE_CYCW 2.32   /* the same figure at 1.498 GHz */

/* ---- Bench calibration presets (provenance in the header comment) ----
 * Geometry classes by weight count, from Crew N's measured geometries:
 * XS <= 2M (256x4096), S <= 16M (2048x4096), L above (16384x4096).
 * UDEC12, sfmt 1, native build. Lane figures: Crew N. Conversion
 * figure: FULL-CALL scope, per class - Crew V's wall-clock medians of
 * the complete ua_convert call (30 repetitions, two allocator
 * patterns, EPYC 9D25 VM class; overnight campaign, 2026-12-11),
 * converted at TSC 1.498 GHz:
 *   XS: 4.40-4.85 ns/w, median 4.63 -> 6.93 cyc/w
 *   S:  4.53-4.67 ns/w, median 4.60 -> 6.89 cyc/w
 *   L:  5.52-5.54 ns/w, median 5.53 -> 8.28 cyc/w
 * (Crew A1 recalibration under Morning Technical Disposition A1,
 * 2026-12-11. The digest seal is the largest single component at L;
 * per-phase attribution is ua_conv_timing's, u_aligned.h.) */
enum { RP_GEOM_XS = 0, RP_GEOM_S = 1, RP_GEOM_L = 2 };
static inline int rp_geom_class(int64_t weights) {
    if (weights <= 2000000) return RP_GEOM_XS;
    if (weights <= 16000000) return RP_GEOM_S;
    return RP_GEOM_L;
}
static inline rp_costs rp_costs_bench_2026_12_10(int geom_class) {
    rp_costs C;
    memset(&C, 0, sizeof C);
    switch (geom_class) {
        case RP_GEOM_XS: C.c_packed_dec = 0.494; C.c_packed_batch = 0.649;
                         C.c_tile_dec = 0.869;   C.c_tile_batch = 0.740;
                         C.c_aligned_dec = 0.293; C.c_aligned_batch = 0.428;
                         C.c_conv = 6.93;   /* full call, Crew V median 4.63 ns/w */
                         break;
        case RP_GEOM_S:  C.c_packed_dec = 0.835; C.c_packed_batch = 0.839;
                         C.c_tile_dec = 0.985;   C.c_tile_batch = 0.755;
                         C.c_aligned_dec = 0.308; C.c_aligned_batch = 0.402;
                         C.c_conv = 6.89;   /* full call, Crew V median 4.60 ns/w */
                         break;
        default:         C.c_packed_dec = 0.714; C.c_packed_batch = 1.039;
                         C.c_tile_dec = 0.740;   C.c_tile_batch = 0.750;
                         C.c_aligned_dec = 0.319; C.c_aligned_batch = 0.438;
                         C.c_conv = 8.28;   /* full call, Crew V median 5.53 ns/w */
                         break;
    }
    return C;
}
#endif /* NT_REPR_POLICY_H */
