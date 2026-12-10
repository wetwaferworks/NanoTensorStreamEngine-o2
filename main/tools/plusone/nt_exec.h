/* nt_exec.h - Crew H (execution backend policy): the PRODUCTION execution
 * policy for NanoTensor GEMV backends (Integration and Verification
 * Directive, 2026-12-10, section 3; JD authorized the full directive).
 *
 * This module productionizes Crew D's Layer D prototype (nt_policy.h). The
 * prototype selected among Layer C REFERENCE bindings from measured
 * profiles; this module selects among the PRODUCTION lanes and executes
 * them: Crew C's conventional backends (u_cback.h) are bound inline, and
 * Crew B's factored lanes (Split DTC V5 / V0 in u_dtc_dec.c, radix-16 PRE
 * in u_dtc_r16.c) are bound through the repository's established route for
 * tool-resident kernels (the lane's own translation unit, driven with its
 * main renamed out of the way, exactly as Crew B's batteries drive them).
 * No lane's arithmetic is changed by this module; it selects, reports, and
 * calls.
 *
 * The policy (directive section 3):
 *   - Conventional fixed-point execution (cb_fixp) is the PREFERRED backend
 *     whenever its validated safety envelope holds for the tensor's
 *     geometry. The preference rests on the verified numbers, not the
 *     research figures: Crew C's floors (1.77 / 2.53 / 2.48 cycles/weight
 *     at canonical -O2 for UDEC8/12/16; 0.31 / 0.43 / 0.37 native) were
 *     reproduced by Crew E within ~5%, and Crew E measured production
 *     Split V5 apply at ~1.00x / 1.03x / 1.08x of V0 - the factored lanes
 *     are several times slower than fixed-point at every width, so AUTO
 *     never selects a factored lane on speed grounds.
 *   - V5 is the preferred FACTORED backend (Crew B: bit-identical to V0,
 *     build 5.3x cheaper and tables 10x smaller, both reproduced by Crew
 *     E). V0 is retained and selectable for factored reference verification.
 *   - Radix-16 PRE and V10 are EXPERIMENTAL: selectable only by an
 *     explicit pin with the caller's experimental opt-in set, never by
 *     AUTO. PRE has a production binding (u_dtc_r16.c, U12 family). V10
 *     exists only in the u_dtc_exp.c research harness and has NO
 *     production binding; the policy registers it so the refusal is a
 *     named diagnostic, not a silent absence.
 *   - Explicit pinning is preserved and absolute: a pinned selection is
 *     never overridden by policy, in either direction. A pin that cannot
 *     be honored (unknown id, experimental without opt-in, tolerance-class
 *     pin against a bit-exact requirement, family mismatch, or a pinned
 *     fixed-point lane whose envelope fails at every ladder shift) is
 *     REFUSED with the reason in the diagnostic - never silently replaced.
 *   - Strict deterministic mode forbids AUTO (Crew D's semantics, kept):
 *     selection must be an explicit pin, and the plan records the pinned
 *     backend's accumulation configuration.
 *   - A caller who requires bit-exactness gets the dense reference lane,
 *     whatever the envelope says (fixed-point and the factored lanes are
 *     tolerance-class against the reference; see the class notes below).
 *
 * Determinism classes (validation directive section 25, kept separate):
 *   - FIXP: class 1 within itself - bit-identical across thread counts and
 *     across scalar/SIMD dispatch (exact integer partial sums; Crew C,
 *     verified by Crew E). Class 3 against the fp32 reference lanes:
 *     tolerance-equivalent, stated bound 1e-5 rel L2 (measured ~1e-7).
 *   - DENSE (cb_dense): the conventional family's reference lane -
 *     decode-then-dot with a fixed summation order; deterministic for a
 *     fixed build, and the lane a bit-exact requirement selects.
 *   - V5 / V0: fp32 table lanes; class 1 across thread counts (row
 *     partition, no shared writes; Crew B's battery), bit-identical to
 *     EACH OTHER (V5 = V0 is a proven invariant of the two lanes, not a
 *     policy claim), class 3 against the reference at the lanes' own
 *     1e-6 per-tensor bar.
 *   - PRE: bit-identical to its inline-extraction sibling by construction
 *     (the r16 battery requires PRE = INL bit for bit); class 3 against
 *     the reference at 1e-6.
 * Diagnostics always state the class of the lane that will run; tolerance
 * equivalence is never reported as bit-exactness.
 *
 * ---- The deterministic envelope fallback (directive section 3) ----
 * The fixed-point envelope is Crew C's predicate: an int64 accumulating
 * run products of |count| <= hmax and |xq| <= xq_absmax cannot overflow
 * iff run * hmax * xq_absmax <= INT64_MAX (evaluated in __int128;
 * cb_fixp_check). cb_fixp accumulates per group, so run = min(UP_G, cols)
 * <= 128. When the envelope fails, the fallback is a PURE FUNCTION of the
 * tensor geometry and pack metadata (width, hmax, rows, cols) and the
 * activation bound (max |x| over finite activations): same inputs, same
 * choice, in every process and at every thread count - the selection
 * function takes no thread input, no timing, no environment. The order:
 *
 *   1. FIXP per-group at the requested activation shift (default Q24).
 *      With run <= 128 and int32 activations (|xq| <= 2^31), this rung
 *      holds for every implemented width with 3,357x headroom at UDEC16
 *      full range (Crew C). Per-group accumulation is both the primary
 *      form and the first fallback rung relative to any longer-run
 *      configuration: a whole-row accumulator at UDEC16 full range would
 *      already fail beyond ~429,000 columns, the per-group form does not.
 *   2. FIXP per-group at reduced shift Q16 (one rung). Requantizing at a
 *      lower shift shrinks xq_absmax proportionally and restores the
 *      envelope for wider count ranges - this is the rung that admits
 *      Crew C's documented UDEC32-class case (hmax ~ 5e8), which the Q24
 *      full-range form correctly refuses. The rung stops at Q16: below
 *      it the activation quantization error bound (2^-(shift+1)) exceeds
 *      the fp32 reference lane's own error, so descending further would
 *      trade away accuracy the fallback exists to protect. The shift is a
 *      parameter of the fixed-point lane (Crew C's quantizer takes it as
 *      an argument), so this rung is lane-internal behavior, reported in
 *      the diagnostic - not a policy override of a caller's lane choice.
 *   3. DENSE decode-plus-dot. fp32 accumulation has no int64 envelope;
 *      it is the reference lane and always available, so the chain
 *      terminates. Its measured cost still beats every factored lane.
 *
 * When even the per-group form fails: run * hmax * xq_absmax > INT64_MAX
 * with run <= 128 requires hmax >~ 3.4e7 at full-range activations - no
 * implemented width (hmax <= 9999) can reach it at any activation range
 * an int32 can hold; it is a wide-format (Stage B) condition, and the
 * ladder + dense terminus is the defined behavior for it. Every fallback
 * step is reported in the plan (fallback_taken, the shift fallen from,
 * the lane and class fallen to); a fallback is never silent.
 *
 * Under a PIN, the ladder still applies inside the fixed-point lane (it
 * is that lane's defined envelope behavior), but the chain never crosses
 * to another lane: if no ladder shift admits the geometry, a pinned FIXP
 * selection is refused with NTX_ERR_ENVELOPE rather than substituted.
 *
 * Direction by JD. Implementation by Elfie (Muse Wonder), Crew H,
 * 2026-12-10. */
#ifndef NT_EXEC_H
#define NT_EXEC_H
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include "nt_layers.h"   /* NT_EQ_* / NT_ACC_* vocabulary (Layer A-D terms) */
#include "u_cback.h"     /* production conventional lanes + cb_fixp_check */

/* Backend ids. */
enum { NTX_BE_FIXP = 1,   /* conventional fixed-point (cb_fixp_gemv_auto) */
       NTX_BE_DENSE = 2,  /* conventional dense decode-plus-dot (cb_dense) */
       NTX_BE_V5 = 3,     /* Split DTC bases-only (u_dtc_dec.c lane 2) */
       NTX_BE_V0 = 4,     /* Split DTC full digit tables (u_dtc_dec.c lane 1) */
       NTX_BE_PRE = 5,    /* radix-16 split-pre (u_dtc_r16.c lane 2), EXPERIMENTAL */
       NTX_BE_V10 = 6 };  /* V10 digit planes (u_dtc_exp.c only), EXPERIMENTAL, unbound */

enum { NTX_FAM_CONVENTIONAL = 1, NTX_FAM_FACTORED = 2 };
/* Selection modes: the same values as Crew D's prototype (NT_POL_AUTO /
 * NT_POL_PINNED in nt_policy.h), named here so the production module is
 * self-contained. */
enum { NTX_MODE_AUTO = 0, NTX_MODE_PINNED = 1 };
/* Where a lane's production binding lives. */
enum { NTX_BIND_INLINE = 1,   /* bound in this header (Crew C's header lanes) */
       NTX_BIND_TOOL_TU = 2,  /* bound via the lane's tool translation unit (Crew B's lanes) */
       NTX_BIND_NONE = 3 };   /* no production binding exists */

enum { NTX_OK = 0,
       NTX_ERR_ARG = -1,        /* null / inconsistent inputs */
       NTX_ERR_NO_BACKEND = -2, /* AUTO has no legal selection for this workload */
       NTX_ERR_PIN_REFUSED = -3,/* the pin cannot be honored; reason in the plan */
       NTX_ERR_STRICT_AUTO = -4,/* strict deterministic mode forbids AUTO */
       NTX_ERR_ENVELOPE = -5,   /* pinned FIXP geometry outside the envelope at every shift */
       NTX_ERR_UNBOUND = -6 };  /* selected backend has no binding on this exec path */

typedef struct {
    const char *name;
    int id;
    int family;         /* NTX_FAM_* */
    int equiv_class;    /* NT_EQ_* against the dense reference */
    double tol_rel_l2;  /* stated bound when equiv_class is NT_EQ_TOLERANCE */
    int accumulation;   /* NT_ACC_* */
    int experimental;   /* 1: pin + opt-in only, never AUTO */
    int binding;        /* NTX_BIND_* */
    int code_family;    /* pack family the lane consumes: 32 = UDEC (ud), 12 = U12 (up) */
} ntx_backend_info;

static const ntx_backend_info NTX_BACKENDS[] = {
    {"fixed-point int64 MAC (cb_fixp)", NTX_BE_FIXP, NTX_FAM_CONVENTIONAL,
     NT_EQ_TOLERANCE, 1e-5, NT_ACC_INT64_Q24, 0, NTX_BIND_INLINE, 32},
    {"dense decode-plus-dot (cb_dense, reference)", NTX_BE_DENSE, NTX_FAM_CONVENTIONAL,
     NT_EQ_BITEXACT, 0.0, NT_ACC_FP32_GROUPED, 0, NTX_BIND_INLINE, 32},
    {"Split DTC V5 (bases-only factored)", NTX_BE_V5, NTX_FAM_FACTORED,
     NT_EQ_TOLERANCE, 1e-6, NT_ACC_FACTORED_FP32, 0, NTX_BIND_TOOL_TU, 32},
    {"Split DTC V0 (digit-table factored, reference)", NTX_BE_V0, NTX_FAM_FACTORED,
     NT_EQ_TOLERANCE, 1e-6, NT_ACC_FACTORED_FP32, 0, NTX_BIND_TOOL_TU, 32},
    {"radix-16 Split PRE (precomputed digits)", NTX_BE_PRE, NTX_FAM_FACTORED,
     NT_EQ_TOLERANCE, 1e-6, NT_ACC_FACTORED_FP32, 1, NTX_BIND_TOOL_TU, 12},
    {"V10 digit planes", NTX_BE_V10, NTX_FAM_FACTORED,
     NT_EQ_TOLERANCE, 1e-6, NT_ACC_FACTORED_FP32, 1, NTX_BIND_NONE, 32},
};
#define NTX_NBACKENDS (sizeof NTX_BACKENDS / sizeof NTX_BACKENDS[0])

static inline const ntx_backend_info *ntx_backend_info_by_id(int id) {
    for (size_t i = 0; i < NTX_NBACKENDS; i++)
        if (NTX_BACKENDS[i].id == id) return &NTX_BACKENDS[i];
    return NULL;
}

/* Workload: tensor geometry + pack metadata + the activation bound. All
 * selection inputs are explicit; nothing is read from the environment. */
typedef struct {
    int bits;            /* packed width (8/12/16 UDEC; 12 for the U12 family) */
    int code_family;     /* 32 = UDEC pack (ud_*), 12 = uniform U12 pack (up_*) */
    int64_t hmax;        /* count-range bound from pack metadata (ud_hmax(bits); 2047 for U12) */
    int rows, cols;
    double act_max_abs;  /* max |x| over finite activations: the envelope plan's activation bound */
} ntx_workload;

typedef struct {
    int mode;                  /* NTX_MODE_AUTO or NTX_MODE_PINNED (Crew D's mode values) */
    int pinned_backend;        /* NTX_BE_* when mode is NTX_MODE_PINNED */
    int strict_deterministic;  /* 1: AUTO forbidden; the pin and its accumulation are recorded */
    int require_bitexact;      /* caller accepts only the reference lane */
    int require_factored;      /* AUTO: restrict selection to the factored family */
    int allow_experimental;    /* opt-in: experimental backends may be pinned */
    int fixp_shift;            /* requested FIXP activation shift; 0 = default (24) */
} ntx_cfg;

/* The plan: a selection and its full diagnostic record. */
typedef struct {
    int backend_id;            /* NTX_BE_*; 0 when selection failed */
    int equiv_class;           /* NT_EQ_* of the lane that will run */
    double tol_rel_l2;         /* stated tolerance when tolerance-class */
    int accumulation;          /* NT_ACC_* of the lane that will run */
    int fixp_shift;            /* the shift the FIXP lane will run at; 0 when not FIXP */
    int fallback_taken;        /* 1: an envelope fallback step was required */
    int fallback_from_shift;   /* the requested shift when fallback_taken (FIXP rungs) */
    int strict;                /* selection made under strict deterministic mode */
    double envelope_headroom;  /* INT64_MAX / worst-case at the chosen FIXP configuration; -1 when not FIXP */
    char reason[256];
} ntx_plan;

/* The envelope predicate, Crew C's semantics: identical formula and
 * __int128 evaluation to cb_fixp_check, widened to int64 hmax so wide-
 * format metadata can be planned before a width exists. The battery
 * cross-checks this against cb_fixp_check on every in-range case. */
static inline int ntx_envelope_ok(int64_t hmax, int64_t run_len, int64_t xq_absmax) {
    __int128 worst = (__int128)run_len * (__int128)hmax * (__int128)xq_absmax;
    return worst <= (__int128)INT64_MAX;
}

/* Conservative bound on max |xq| after quantizing activations bounded by
 * act_max_abs at the given shift, including cb_fixp_quantize's saturation:
 * |rint(v)| <= |v| + 1/2 and saturation caps |xq| at 2^31 (the INT32_MIN
 * edge). The true xq_absmax never exceeds this bound, so a plan that
 * passes with it also passes cb_fixp_gemv's own check with the true max. */
static inline int64_t ntx_xq_bound(double act_max_abs, int shift) {
    double v = act_max_abs * ldexp(1.0, shift);
    if (!(v < 2147483647.0)) return (int64_t)2147483648LL;   /* saturated range, incl. NaN-safe */
    return (int64_t)(v + 1.0);
}

/* Walk the FIXP shift ladder for a workload. Returns the admitted shift
 * (>= 0) and fills *headroom, or -1 when no ladder shift admits the
 * geometry. Ladder: the requested shift, then Q16 when the request was
 * above it; never a shift above the request, never below Q16. Pure. */
static inline int ntx_fixp_shift_for(const ntx_workload *W, int requested, double *headroom) {
    int64_t run = W->cols < UP_G ? W->cols : UP_G;
    int cand[2], nc = 0;
    cand[nc++] = requested;
    if (requested > 16) cand[nc++] = 16;
    for (int i = 0; i < nc; i++) {
        int64_t xq = ntx_xq_bound(W->act_max_abs, cand[i]);
        if (ntx_envelope_ok(W->hmax, run, xq)) {
            if (headroom) {
                __int128 worst = (__int128)run * (__int128)W->hmax * (__int128)xq;
                *headroom = worst > 0 ? (double)((long double)INT64_MAX / (long double)worst) : 1e300;
            }
            return cand[i];
        }
    }
    if (headroom) *headroom = 0;
    return -1;
}

static inline void ntx_plan_fill(ntx_plan *P, const ntx_backend_info *B, const ntx_cfg *cfg) {
    P->backend_id = B->id;
    P->equiv_class = B->equiv_class;
    P->tol_rel_l2 = B->tol_rel_l2;
    P->accumulation = B->accumulation;
    P->strict = cfg->strict_deterministic;
}

/* Select a backend. Returns NTX_OK and fills *P on success; a negative
 * NTX_ERR_* with the reason in P->reason when no legal selection exists.
 * Pure function of (workload, cfg): no thread input, no timing, no
 * environment reads - the same inputs select the same backend in every
 * process and at every thread count. */
static inline int ntx_select(const ntx_workload *W, const ntx_cfg *cfg, ntx_plan *P) {
    if (!P) return NTX_ERR_ARG; /* the plan is written before any other guard can run */
    memset(P, 0, sizeof *P);
    P->envelope_headroom = -1;
    if (!W || !cfg || W->rows <= 0 || W->cols <= 0 || W->hmax <= 0) {
        snprintf(P->reason, sizeof P->reason, "invalid workload geometry");
        return NTX_ERR_ARG;
    }
    int requested = cfg->fixp_shift ? cfg->fixp_shift : 24;
    if (requested < 0 || requested > 30) {
        snprintf(P->reason, sizeof P->reason, "fixp_shift %d outside the quantizer's 0..30 range", requested);
        return NTX_ERR_ARG;
    }
    P->strict = cfg->strict_deterministic;

    if (cfg->mode == NTX_MODE_PINNED || cfg->strict_deterministic) {
        if (cfg->mode != NTX_MODE_PINNED) {
            snprintf(P->reason, sizeof P->reason,
                     "strict deterministic mode forbids AUTO selection: pin a backend explicitly");
            return NTX_ERR_STRICT_AUTO;
        }
        const ntx_backend_info *B = ntx_backend_info_by_id(cfg->pinned_backend);
        if (!B) {
            snprintf(P->reason, sizeof P->reason, "pinned backend id %d does not exist", cfg->pinned_backend);
            return NTX_ERR_PIN_REFUSED;
        }
        if (B->experimental && !cfg->allow_experimental) {
            snprintf(P->reason, sizeof P->reason,
                     "pinned backend %s is experimental: selection requires the explicit experimental opt-in", B->name);
            return NTX_ERR_PIN_REFUSED;
        }
        if (B->code_family != W->code_family) {
            snprintf(P->reason, sizeof P->reason,
                     "pinned backend %s consumes pack family %d, the workload is family %d", B->name, B->code_family, W->code_family);
            return NTX_ERR_PIN_REFUSED;
        }
        if (cfg->require_bitexact && B->equiv_class != NT_EQ_BITEXACT) {
            snprintf(P->reason, sizeof P->reason,
                     "pinned backend %s is tolerance-class but the workload requires bit-exactness", B->name);
            return NTX_ERR_PIN_REFUSED;
        }
        ntx_plan_fill(P, B, cfg);
        if (B->id == NTX_BE_FIXP) {
            double hr = 0;
            int s = ntx_fixp_shift_for(W, requested, &hr);
            if (s < 0) {
                P->backend_id = 0;
                snprintf(P->reason, sizeof P->reason,
                         "pinned fixed-point lane cannot run this geometry: envelope fails at shift %d and at Q16 "
                         "(run %lld x hmax %lld x activation bound); the pin is honored, not overridden - no lane substituted",
                         requested, (long long)(W->cols < UP_G ? W->cols : UP_G), (long long)W->hmax);
                return NTX_ERR_ENVELOPE;
            }
            P->fixp_shift = s;
            P->envelope_headroom = hr;
            if (s != requested) {
                P->fallback_taken = 1;
                P->fallback_from_shift = requested;
                snprintf(P->reason, sizeof P->reason,
                         "pinned fixed-point; envelope fallback within the lane: shift %d -> %d (deterministic ladder), headroom %.3gx",
                         requested, s, hr);
            } else {
                snprintf(P->reason, sizeof P->reason, "pinned fixed-point at shift %d, envelope headroom %.3gx%s",
                         s, hr, cfg->strict_deterministic ? ", under strict deterministic mode" : "");
            }
            return NTX_OK;
        }
        snprintf(P->reason, sizeof P->reason, "pinned by configuration%s: %s (%s-class)",
                 cfg->strict_deterministic ? " under strict deterministic mode" : "", B->name,
                 B->equiv_class == NT_EQ_BITEXACT ? "bit-exact reference" : "tolerance");
        return NTX_OK;
    }

    /* AUTO. The uniform (U12) family has no conventional production
     * binding in this module; its lanes are pinned explicitly. */
    if (W->code_family != 32) {
        snprintf(P->reason, sizeof P->reason,
                 "AUTO has no bound conventional backend for pack family %d: pin a backend explicitly", W->code_family);
        return NTX_ERR_NO_BACKEND;
    }
    if (cfg->require_bitexact) {
        ntx_plan_fill(P, ntx_backend_info_by_id(NTX_BE_DENSE), cfg);
        snprintf(P->reason, sizeof P->reason,
                 "AUTO: bit-exact requirement selects the dense reference lane, whatever the envelope says");
        return NTX_OK;
    }
    if (cfg->require_factored) {
        ntx_plan_fill(P, ntx_backend_info_by_id(NTX_BE_V5), cfg);
        snprintf(P->reason, sizeof P->reason,
                 "AUTO: factored execution required; V5 is the preferred factored backend (bit-identical to V0, cheaper build, 10x smaller tables)");
        return NTX_OK;
    }
    /* Default: fixed-point first, inside its envelope; deterministic
     * fallback ladder, then the dense terminus. Factored lanes are never
     * AUTO-selected: measured conventional execution beats them at every
     * width (Crew C floors; Crew E's V5 production ratios ~1.0x of V0). */
    {
        double hr = 0;
        int s = ntx_fixp_shift_for(W, requested, &hr);
        if (s >= 0) {
            ntx_plan_fill(P, ntx_backend_info_by_id(NTX_BE_FIXP), cfg);
            P->fixp_shift = s;
            P->envelope_headroom = hr;
            if (s != requested) {
                P->fallback_taken = 1;
                P->fallback_from_shift = requested;
                snprintf(P->reason, sizeof P->reason,
                         "AUTO: envelope fallback - fixed-point at shift %d exceeds the int64 envelope for hmax %lld; "
                         "deterministic ladder admits shift %d (headroom %.3gx); lane class: tolerance (bit-identical within itself)",
                         requested, (long long)W->hmax, s, hr);
            } else {
                snprintf(P->reason, sizeof P->reason,
                         "AUTO: fixed-point preferred backend, envelope headroom %.3gx at shift %d; lane class: tolerance vs reference (bit-identical within itself)",
                         hr, s);
            }
            return NTX_OK;
        }
        ntx_plan_fill(P, ntx_backend_info_by_id(NTX_BE_DENSE), cfg);
        P->fallback_taken = 1;
        P->fallback_from_shift = requested;
        snprintf(P->reason, sizeof P->reason,
                 "AUTO: envelope fallback - fixed-point exceeds the int64 envelope at shift %d and at Q16 for hmax %lld; "
                 "terminal fallback to the dense reference lane (fp32, no envelope, bit-exact reference class)",
                 requested, (long long)W->hmax);
        return NTX_OK;
    }
}

/* ---- execution: the UDEC conventional path (INLINE bindings) ----
 * Plans and executes one GEMV over a UDEC pack tensor in row layout
 * (codes/scales exactly as ud_read_tensor produces). Factored backends
 * (TOOL_TU binding) and V10 (no binding) return NTX_ERR_UNBOUND here with
 * the binding route named in the plan's reason; the factored lanes are
 * executed through their tool-TU adapters under the same plan (see
 * nt_exec_test.c). Returns NTX_OK, a selection error from ntx_select, or
 * NTX_ERR_UNBOUND. On NTX_OK the plan describes the lane that ran -
 * including any fallback actually taken. */
static inline int ntx_gemv_udec(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
                                const float *x, const ntx_cfg *cfg, float *y, ntx_plan *plan,
                                cb_qstats *qstats_out) {
    if (!codes || !scales || !x || !y || !cfg || !plan || rows <= 0 || cols <= 0) return NTX_ERR_ARG;
    int hmax = ud_hmax(bits);
    if (hmax < 0) return CB_ERR_WIDTH;
    /* The activation bound, measured exactly as cb_fixp_quantize accounts
     * it: max |x| over finite activations (non-finite entries quantize to
     * 0 in the lane and are counted in the stats, never silently). */
    double mx = 0;
    for (int k = 0; k < cols; k++) if (isfinite(x[k])) { double a = fabs((double)x[k]); if (a > mx) mx = a; }
    ntx_workload W = { bits, 32, hmax, rows, cols, mx };
    int rc = ntx_select(&W, cfg, plan);
    if (rc != NTX_OK) return rc;
    const ntx_backend_info *B = ntx_backend_info_by_id(plan->backend_id);
    if (!B || B->binding != NTX_BIND_INLINE) {
        char keep[192];
        snprintf(keep, sizeof keep, "%s", plan->reason);
        snprintf(plan->reason, sizeof plan->reason,
                 "backend %s is not bound on the conventional exec path (%s); execute it through its %s. Selection stood: %s",
                 B ? B->name : "?", B && B->binding == NTX_BIND_NONE ? "no production binding exists" : "binding lives in its tool translation unit",
                 B && B->binding == NTX_BIND_NONE ? "research harness only - refusing, not substituting" : "tool-TU adapter under this plan", keep);
        return NTX_ERR_UNBOUND;
    }
    if (plan->backend_id == NTX_BE_DENSE) {
        float *scratch = (float *)malloc((size_t)cols * sizeof(float));
        if (!scratch) return NTX_ERR_ARG;
        cb_dense_gemv(codes, scales, rows, cols, bits, x, scratch, y);
        free(scratch);
        if (qstats_out) memset(qstats_out, 0, sizeof *qstats_out);
        return NTX_OK;
    }
    /* FIXP at the planned shift. */
    int32_t *xq = (int32_t *)malloc((size_t)cols * sizeof(int32_t));
    if (!xq) return NTX_ERR_ARG;
    cb_qstats qs;
    if (cb_fixp_quantize(x, cols, plan->fixp_shift, xq, &qs) != CB_OK) { free(xq); return NTX_ERR_ARG; }
    int64_t xq_absmax = 0;
    for (int k = 0; k < cols; k++) { int64_t v = xq[k] < 0 ? -(int64_t)xq[k] : (int64_t)xq[k]; if (v > xq_absmax) xq_absmax = v; }
    rc = cb_fixp_gemv_auto(codes, scales, rows, cols, bits, xq, plan->fixp_shift, xq_absmax, y);
    if (rc == CB_ERR_ENVELOPE) {
        /* Defense in depth: the plan's conservative bound guarantees the
         * checked lane admits the true max, so this is unreachable while
         * the bound and the lane agree. If a future lane changes that,
         * the defined behavior is the terminal fallback, reported - never
         * a silent retry at different arithmetic. */
        float *scratch = (float *)malloc((size_t)cols * sizeof(float));
        if (!scratch) { free(xq); return NTX_ERR_ARG; }
        cb_dense_gemv(codes, scales, rows, cols, bits, x, scratch, y);
        free(scratch);
        char keep[160];
        snprintf(keep, sizeof keep, "%s", plan->reason);
        ntx_plan_fill(plan, ntx_backend_info_by_id(NTX_BE_DENSE), cfg);
        plan->fallback_taken = 1;
        plan->fallback_from_shift = qs.shift;
        snprintf(plan->reason, sizeof plan->reason,
                 "checked fixed-point lane refused at execution (CB_ERR_ENVELOPE) despite the plan bound; terminal fallback to the dense reference lane, reported. Plan was: %s", keep);
        rc = NTX_OK;
    }
    if (qstats_out) *qstats_out = qs;
    free(xq);
    return rc == CB_OK ? NTX_OK : rc;
}

/* ---- execution: the format-aware UDEC path (INLINE bindings) ----
 * The binary32-scale twin of ntx_gemv_udec (Second Integration Directive
 * section 3, Crew K): same selection (ntx_select is a pure function of
 * geometry, hmax and the activation bound - it never sees the scale
 * storage), same plan semantics, same named refusals, same deterministic
 * fallback ladder; the conventional lanes run in their _f32 forms
 * (u_cback.h) over scales exactly as ud_read_tensor_f32 produces them.
 * Two consequences, both battery-proven (nt_sfmt2_exec_test):
 *   - on an sfmt 1 pack read through ud_read_tensor_f32, this path's
 *     outputs are bit-identical to ntx_gemv_udec's on the same pack,
 *     because the widening is exact and each lane folds the same float;
 *   - on an sfmt 2 pack, the same plans execute with the exact stored
 *     scales. No scale is narrowed to binary16 anywhere on this path.
 * Factored backends and V10 answer NTX_ERR_UNBOUND here exactly as on the
 * binary16 path; the factored lanes execute through their tool-TU
 * adapters and tools, which are themselves format-aware (u_dtc_dec reads
 * through ud_read_tensor_f32). */
static inline int ntx_gemv_udec_f32(const uint8_t *codes, const float *scales, int rows, int cols, int bits,
                                    const float *x, const ntx_cfg *cfg, float *y, ntx_plan *plan,
                                    cb_qstats *qstats_out) {
    if (!codes || !scales || !x || !y || !cfg || !plan || rows <= 0 || cols <= 0) return NTX_ERR_ARG;
    int hmax = ud_hmax(bits);
    if (hmax < 0) return CB_ERR_WIDTH;
    double mx = 0;
    for (int k = 0; k < cols; k++) if (isfinite(x[k])) { double a = fabs((double)x[k]); if (a > mx) mx = a; }
    ntx_workload W = { bits, 32, hmax, rows, cols, mx };
    int rc = ntx_select(&W, cfg, plan);
    if (rc != NTX_OK) return rc;
    const ntx_backend_info *B = ntx_backend_info_by_id(plan->backend_id);
    if (!B || B->binding != NTX_BIND_INLINE) {
        char keep[192];
        snprintf(keep, sizeof keep, "%s", plan->reason);
        snprintf(plan->reason, sizeof plan->reason,
                 "backend %s is not bound on the conventional exec path (%s); execute it through its %s. Selection stood: %s",
                 B ? B->name : "?", B && B->binding == NTX_BIND_NONE ? "no production binding exists" : "binding lives in its tool translation unit",
                 B && B->binding == NTX_BIND_NONE ? "research harness only - refusing, not substituting" : "tool-TU adapter under this plan", keep);
        return NTX_ERR_UNBOUND;
    }
    if (plan->backend_id == NTX_BE_DENSE) {
        float *scratch = (float *)malloc((size_t)cols * sizeof(float));
        if (!scratch) return NTX_ERR_ARG;
        cb_dense_gemv_f32(codes, scales, rows, cols, bits, x, scratch, y);
        free(scratch);
        if (qstats_out) memset(qstats_out, 0, sizeof *qstats_out);
        return NTX_OK;
    }
    /* FIXP at the planned shift (Q24, or the ladder's Q16 rung). */
    int32_t *xq = (int32_t *)malloc((size_t)cols * sizeof(int32_t));
    if (!xq) return NTX_ERR_ARG;
    cb_qstats qs;
    if (cb_fixp_quantize(x, cols, plan->fixp_shift, xq, &qs) != CB_OK) { free(xq); return NTX_ERR_ARG; }
    int64_t xq_absmax = 0;
    for (int k = 0; k < cols; k++) { int64_t v = xq[k] < 0 ? -(int64_t)xq[k] : (int64_t)xq[k]; if (v > xq_absmax) xq_absmax = v; }
    rc = cb_fixp_gemv_auto_f32(codes, scales, rows, cols, bits, xq, plan->fixp_shift, xq_absmax, y);
    if (rc == CB_ERR_ENVELOPE) {
        /* The same defense in depth as the binary16 path: unreachable
         * while the plan bound and the lane agree; the defined behavior
         * is the terminal fallback to the dense reference lane, reported. */
        float *scratch = (float *)malloc((size_t)cols * sizeof(float));
        if (!scratch) { free(xq); return NTX_ERR_ARG; }
        cb_dense_gemv_f32(codes, scales, rows, cols, bits, x, scratch, y);
        free(scratch);
        char keep[160];
        snprintf(keep, sizeof keep, "%s", plan->reason);
        ntx_plan_fill(plan, ntx_backend_info_by_id(NTX_BE_DENSE), cfg);
        plan->fallback_taken = 1;
        plan->fallback_from_shift = qs.shift;
        snprintf(plan->reason, sizeof plan->reason,
                 "checked fixed-point lane refused at execution (CB_ERR_ENVELOPE) despite the plan bound; terminal fallback to the dense reference lane, reported. Plan was: %s", keep);
        rc = NTX_OK;
    }
    if (qstats_out) *qstats_out = qs;
    free(xq);
    return rc == CB_OK ? NTX_OK : rc;
}
#endif
