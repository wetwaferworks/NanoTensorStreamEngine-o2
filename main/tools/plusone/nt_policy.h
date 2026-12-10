/* nt_policy.h - Crew D (engine architecture): Layer D, the adaptive execution
 * policy PROTOTYPE (hardening directive section 13).
 *
 * The policy selects a Layer C backend for a workload from VERIFIED
 * performance profiles: the cycles-per-weight figures the validation crews
 * measured on the research bench (complexity crew, canonical -O2 geometry
 * C=4096, R=64; encoding crew cross-checked the Split DTC figure within 3%).
 * Profiles are data with a stated provenance and geometry, not folklore;
 * a selection made from them is a prediction, and the diagnostics say so.
 *
 * Rules (section 13):
 *   - Conservative by default: AUTO prefers the fastest profiled backend
 *     whose equivalence class the caller accepts. A caller who requires
 *     bit-exactness gets the dense reference, whatever the profiles say.
 *   - Explicitly configurable: the caller may pin a backend by id. A pin is
 *     honored or refused with a reason, never silently overridden.
 *   - Reproducible: selection is a pure function of (workload, config,
 *     profile table). Same inputs, same backend, on any machine, in any
 *     process. No timing, no randomness, no environment reads.
 *   - Strict deterministic mode: AUTO is forbidden; the caller must pin the
 *     backend and the accumulation configuration is recorded. A selection
 *     made in strict mode names its arithmetic exactly.
 *   - Diagnostics: every selection records the backend, its numerical mode
 *     (accumulation configuration), its equivalence class (bit-exact vs
 *     tolerance, with the tolerance), and the reason. Cross-backend
 *     TOLERANCE equivalence is never reported as bit-exactness.
 *
 * Prototype scope: single-threaded GEMV profiles only; batched-shape
 * profiles await the Stage A crossover investigation, and GPU backends
 * (section 20) are not yet in the table. Unprofiled workloads fall back to
 * the dense reference with the reason recorded. */
#ifndef NT_POLICY_H
#define NT_POLICY_H
#include <stdint.h>
#include <string.h>
#include "nt_layers.h"

/* Measured cycles per weight at the canonical geometry, per packed width.
 * Source: complexity crew FACTORIZATION-COMPLEXITY.md (split apply and dense
 * decode+dot sweeps) and its fixed-point baseline (the int-MAC profile);
 * table build cost is charged separately via build_cycles_per_activation. */
typedef struct {
    int backend_id;
    int packed_bits;          /* profile applies to this packed width */
    double apply_cyc_per_weight;
    double build_cyc_per_activation;   /* per-activation preprocessing, 0 if none */
    const char *provenance;
} nt_profile;

static const nt_profile NT_PROFILES[] = {
    {NT_BE_INTMAC,   8,  1.87, 0.0,  "complexity crew fixed-point baseline, UDEC8 geometry"},
    {NT_BE_INTMAC,   12, 3.75, 0.0,  "complexity crew fixed-point baseline, UDEC12 geometry"},
    {NT_BE_INTMAC,   16, 2.72, 0.0,  "complexity crew fixed-point baseline, UDEC16 geometry"},
    {NT_BE_DENSE,    8,  2.82, 0.0,  "complexity crew dense decode+dot, UDEC8 geometry"},
    {NT_BE_DENSE,    12, 4.88, 0.0,  "complexity crew dense decode+dot, UDEC12 geometry"},
    {NT_BE_DENSE,    16, 2.96, 0.0,  "complexity crew dense decode+dot, UDEC16 geometry"},
    {NT_BE_SPLITDTC, 8,  8.21, 21.1, "complexity crew split apply; build 86,505 cycles at C=4096 = 21.1 per activation element"},
    {NT_BE_SPLITDTC, 12, 7.21, 17.2, "complexity crew split apply; build 70,350 cycles at C=4096 = 17.2 per activation element"},
    {NT_BE_SPLITDTC, 16, 8.45, 21.3, "complexity crew split apply; build 87,300 cycles at C=4096 = 21.3 per activation element"},
};
#define NT_NPROFILES (sizeof NT_PROFILES / sizeof NT_PROFILES[0])

typedef struct {
    int packed_bits;
    uint64_t weights;          /* rows * cols: the work one activation vector performs */
    uint64_t activations;      /* activation elements (the vector length): table builds are charged per element and amortize over rows */
    int require_bitexact;      /* caller accepts only NT_EQ_BITEXACT backends */
} nt_workload;

typedef struct {
    int mode;                  /* NT_POL_AUTO or NT_POL_PINNED */
    int pinned_backend;        /* backend id when mode is NT_POL_PINNED */
    int strict_deterministic;  /* 1: AUTO forbidden, arithmetic configuration pinned and recorded */
} nt_policy_cfg;
enum { NT_POL_AUTO = 0, NT_POL_PINNED = 1 };

typedef struct {
    const nt_backend *backend; /* NULL when selection failed */
    int equiv_class;           /* the selected backend's NT_EQ_* class */
    double tol_rel_l2;         /* stated tolerance when equiv_class is NT_EQ_TOLERANCE */
    int accumulation;          /* the backend's NT_ACC_* configuration */
    double predicted_cyc_per_weight;  /* profile prediction, amortized; -1 when unprofiled */
    int strict;                /* the selection was made under strict deterministic mode */
    char reason[192];
} nt_diag;

static inline const nt_backend *nt_backend_by_id(int id) {
    switch (id) {
    case NT_BE_DENSE: return &NT_BACKEND_DENSE;
    case NT_BE_INTMAC: return &NT_BACKEND_INTMAC;
    case NT_BE_SPLITDTC: return &NT_BACKEND_SPLITDTC;
    }
    return NULL;
}
static inline const nt_profile *nt_profile_for(int backend_id, int packed_bits) {
    for (size_t i = 0; i < NT_NPROFILES; i++)
        if (NT_PROFILES[i].backend_id == backend_id && NT_PROFILES[i].packed_bits == packed_bits) return &NT_PROFILES[i];
    return NULL;
}

/* Predicted amortized cost of a backend for a workload, or -1 unprofiled. */
static inline double nt_predict(const nt_profile *P, const nt_workload *W) {
    if (!P || W->weights == 0) return -1;
    double build = W->activations ? P->build_cyc_per_activation * (double)W->activations / (double)W->weights : 0.0;
    return P->apply_cyc_per_weight + build;
}

/* Select a backend. Returns 0 and fills diag on success; -1 with the reason
 * in diag->reason when no legal selection exists. Pure function of its
 * inputs: the same (workload, config) always selects the same backend. */
static inline int nt_select(const nt_workload *W, const nt_policy_cfg *cfg, nt_diag *diag) {
    memset(diag, 0, sizeof *diag);
    diag->strict = cfg->strict_deterministic;
    diag->predicted_cyc_per_weight = -1;
    if (cfg->mode == NT_POL_PINNED || cfg->strict_deterministic) {
        if (cfg->mode != NT_POL_PINNED) { snprintf(diag->reason, sizeof diag->reason, "strict deterministic mode forbids AUTO selection: pin a backend explicitly"); return -1; }
        const nt_backend *B = nt_backend_by_id(cfg->pinned_backend);
        if (!B) { snprintf(diag->reason, sizeof diag->reason, "pinned backend id %d does not exist", cfg->pinned_backend); return -1; }
        if (W->require_bitexact && B->equiv_class != NT_EQ_BITEXACT) {
            snprintf(diag->reason, sizeof diag->reason, "pinned backend %s is tolerance-class but the workload requires bit-exactness", B->name);
            return -1;
        }
        diag->backend = B; diag->equiv_class = B->equiv_class; diag->tol_rel_l2 = B->tol_rel_l2; diag->accumulation = B->accumulation;
        const nt_profile *P = nt_profile_for(B->id, W->packed_bits);
        diag->predicted_cyc_per_weight = nt_predict(P, W);
        snprintf(diag->reason, sizeof diag->reason, "pinned by configuration%s", cfg->strict_deterministic ? " under strict deterministic mode" : "");
        return 0;
    }
    /* AUTO: fastest profiled backend in an acceptable equivalence class. */
    const nt_backend *best = NULL; double best_cost = 0;
    static const int order[3] = {NT_BE_INTMAC, NT_BE_DENSE, NT_BE_SPLITDTC};   /* fixed order: ties break deterministically */
    for (int i = 0; i < 3; i++) {
        const nt_backend *B = nt_backend_by_id(order[i]);
        if (W->require_bitexact && B->equiv_class != NT_EQ_BITEXACT) continue;
        const nt_profile *P = nt_profile_for(B->id, W->packed_bits);
        double c = nt_predict(P, W);
        if (c < 0) continue;
        if (!best || c < best_cost) { best = B; best_cost = c; }
    }
    if (!best) {
        diag->backend = &NT_BACKEND_DENSE; diag->equiv_class = NT_BACKEND_DENSE.equiv_class;
        diag->accumulation = NT_BACKEND_DENSE.accumulation;
        snprintf(diag->reason, sizeof diag->reason, "no profiled backend for width %d: conservative fallback to the dense reference", W->packed_bits);
        return 0;
    }
    diag->backend = best; diag->equiv_class = best->equiv_class; diag->tol_rel_l2 = best->tol_rel_l2;
    diag->accumulation = best->accumulation; diag->predicted_cyc_per_weight = best_cost;
    snprintf(diag->reason, sizeof diag->reason, "AUTO: fastest profiled %s backend for width %d at this reuse count (predicted %.2f cycles/weight)",
             best->equiv_class == NT_EQ_BITEXACT ? "bit-exact" : "tolerance-class", W->packed_bits, best_cost);
    return 0;
}
#endif
