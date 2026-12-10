/* nt_layers.h - Crew D (engine architecture): the decoupled NanoTensor layers
 * (hardening directive sections 12 and 6.3).
 *
 * The encoding investigation (validation program, supplemental section 7)
 * established that value semantics, physical encoding, and computational
 * decomposition are independent properties, and recommended naming the
 * separation the shipped code already has in fact. This header makes the
 * separation a real interface:
 *
 *   Layer A - numerical representation: the count grid (range, zero code,
 *             step divisor, scale semantics, rounding and saturation rules),
 *             described as DATA (nt_rep), not as code paths.
 *   Layer B - physical encoding: packed width, group layout, scale storage
 *             format (nt_enc + nt_sfmt), container identity. A representation
 *             is bound to an encoding explicitly; nothing in Layer C knows
 *             either one's internals.
 *   Layer C - computational execution: backends (nt_backend) that consume a
 *             representation through its public contract (counts and group
 *             scales obtained via the Layer B accessors) and compute a GEMV.
 *   Layer D - execution policy: nt_policy.h; selects among Layer C backends.
 *
 * The separation is demonstrated, not just drawn (nt_layers_test.c):
 *   - the UDEC16 decimal representation executes through the conventional
 *     integer-arithmetic backend (int64 MAC over counts, one scale fold);
 *   - the full-width U12 integer representation (4095 levels) executes
 *     through the decimal Split DTC backend (radix-10 digit factoring).
 * A decimal representation running on integer arithmetic and an integer
 * representation running on decimal factoring is the decoupling proof.
 *
 * Backend provenance: the int-MAC and dense bindings follow the research
 * lanes' measured algorithms (encoding crew's conventional lanes; the
 * complexity crew's fixed-point baseline used Q24 activations and int64
 * accumulation). The Split DTC binding follows the shipped research lane's
 * algorithm shape (per-code digit LUT built once per pack, per-place
 * activation tables, u_dtc_dec.c). These are REFERENCE BINDINGS at the layer
 * boundary, labeled as such; the production lanes themselves are Crew B's
 * (Split DTC) and Crew C's (conventional) pens, and these bindings are
 * pending their delivery for performance purposes. Correctness here is
 * checked against decode-then-dot in double precision.
 *
 * Scale storage formats (section 6.3): the container's scale-format slot
 * (sfmt) carries 1 (binary16) or, since the Crew I production adoption
 * (2026-12-10, Gizmo's Integration and Verification Directive section 4,
 * authorized by JD), 2 (binary32): the UDEC reader (u_dec.h) accepts both and
 * dispatches on the slot, writers emit 2 only on explicit opt-in, and any
 * other value is refused by name. 3 (binary64) remains an experimental
 * assignment, implemented only inside the investigation program
 * (nt_scale_experiment.c) and this layer's in-memory scale accessor; no
 * production reader accepts it, and an existing pack is never silently
 * reinterpreted under any format but its own. */
#ifndef NT_LAYERS_H
#define NT_LAYERS_H
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "u_pack.h"   /* up_get, up_f2h, up_h2f, UP_G */
#include "u_dec.h"    /* ud_get, ud_hmax, ud_step, ud_gbytes */

/* ---------------- Layer A: numerical representation ---------------- */
enum { NT_GRID_DECIMAL = 1,   /* counts are decimal digit counts (JD's UDEC grids) */
       NT_GRID_INTEGER = 2 }; /* counts are plain integer levels (uniform grids) */
enum { NT_SCALE_ABSMAX_VMAX = 1,  /* scale = max|w| / vmax, the production rule */
       NT_SCALE_ABSMAX_QMAX = 2 };/* scale = max|w| / qmax, the uniform rule (same shape, different divisor) */
enum { NT_ROUND_RNE = 1 };        /* round to nearest, ties to even (rint) */
enum { NT_SAT_CLAMP = 1 };        /* counts clamp to the grid range */

typedef struct {
    const char *name;
    int grid_kind;        /* NT_GRID_* */
    int count_min;        /* signed count range, e.g. -9999..9999 or -2047..2047 */
    int count_max;
    int zero_code;        /* stored code that represents count 0 */
    int step_div;         /* counts per unit of scale: value = count / step_div * scale (100, 10, or 1) */
    int nplaces;          /* decimal digit places of |count_max| (for radix-10 decomposition); 0 = not decimal-decomposable by table */
    int scale_semantics;  /* NT_SCALE_* */
    int rounding;         /* NT_ROUND_* */
    int saturation;       /* NT_SAT_* */
} nt_rep;

/* The representations the current tree implements, as data. */
static const nt_rep NT_REP_UDEC8  = {"UDEC8",  NT_GRID_DECIMAL, -99,   99,   99,   10,  2, NT_SCALE_ABSMAX_VMAX, NT_ROUND_RNE, NT_SAT_CLAMP};
static const nt_rep NT_REP_UDEC12 = {"UDEC12", NT_GRID_DECIMAL, -999,  999,  999,  100, 3, NT_SCALE_ABSMAX_VMAX, NT_ROUND_RNE, NT_SAT_CLAMP};
static const nt_rep NT_REP_UDEC16 = {"UDEC16", NT_GRID_DECIMAL, -9999, 9999, 9999, 100, 4, NT_SCALE_ABSMAX_VMAX, NT_ROUND_RNE, NT_SAT_CLAMP};
static const nt_rep NT_REP_U4     = {"U4",     NT_GRID_INTEGER, -7,    7,    8,    1,   0, NT_SCALE_ABSMAX_QMAX, NT_ROUND_RNE, NT_SAT_CLAMP};
static const nt_rep NT_REP_U6     = {"U6",     NT_GRID_INTEGER, -31,   31,   32,   1,   0, NT_SCALE_ABSMAX_QMAX, NT_ROUND_RNE, NT_SAT_CLAMP};
static const nt_rep NT_REP_U8     = {"U8",     NT_GRID_INTEGER, -127,  127,  128,  1,   0, NT_SCALE_ABSMAX_QMAX, NT_ROUND_RNE, NT_SAT_CLAMP};
static const nt_rep NT_REP_U12    = {"U12",    NT_GRID_INTEGER, -2047, 2047, 2048, 1,   4, NT_SCALE_ABSMAX_QMAX, NT_ROUND_RNE, NT_SAT_CLAMP};

/* ---------------- Layer B: physical encoding ---------------- */
enum { NT_SFMT_F16 = 1,  /* binary16 scales: the original production format */
       NT_SFMT_F32 = 2,  /* binary32 scales: production in the UDEC container since the Crew I adoption (2026-12-10) */
       NT_SFMT_F64 = 3 };/* EXPERIMENTAL (Crew D proposal, 2026-12-10): binary64 scales; no production reader accepts it */
static inline int nt_sfmt_bytes(int sfmt) { return sfmt == NT_SFMT_F16 ? 2 : sfmt == NT_SFMT_F32 ? 4 : sfmt == NT_SFMT_F64 ? 8 : -1; }

typedef struct {
    const char *name;
    int packed_bits;      /* storage bits per code */
    int group;            /* weights per group (UP_G today) */
    int gbytes;           /* packed bytes per group */
    int sfmt;             /* NT_SFMT_* */
    uint32_t container_flags; /* .nq2 family flag this encoding serializes under; 0 = not serializable in the current container revision */
    int code_family;      /* which family's public accessor reads the codes: 32 = ud_get, 8 = up_get */
} nt_enc;

static const nt_enc NT_ENC_UDEC8  = {"UDEC8/f16",  8,  UP_G, 128, NT_SFMT_F16, 32, 32};
static const nt_enc NT_ENC_UDEC12 = {"UDEC12/f16", 12, UP_G, 192, NT_SFMT_F16, 32, 32};
static const nt_enc NT_ENC_UDEC16 = {"UDEC16/f16", 16, UP_G, 256, NT_SFMT_F16, 32, 32};
static const nt_enc NT_ENC_U8     = {"U8/f16",     8,  UP_G, 128, NT_SFMT_F16, 8, 8};
static const nt_enc NT_ENC_U12    = {"U12/f16",    12, UP_G, 192, NT_SFMT_F16, 8, 8};
/* Wider-scale encodings: identical grids and packing, wider scale storage.
 * UDEC16/f32 is carried by the container as of the Crew I adoption (sfmt 2,
 * flags 32). UDEC16/f64 remains in-memory only: container_flags 0 records
 * that no current container carries sfmt 3, while code_family still names
 * the accessor for the packed codes. */
static const nt_enc NT_ENC_UDEC16_F32 = {"UDEC16/f32", 16, UP_G, 256, NT_SFMT_F32, 32, 32};
static const nt_enc NT_ENC_UDEC16_F64 = {"UDEC16/f64-experimental", 16, UP_G, 256, NT_SFMT_F64, 0, 32};

/* Layer B accessors: the only route Layer C has to counts and scales.
 * Counts come from the family public contracts (ud_get / up_get chosen by
 * code family); scales come through the sfmt-aware accessor so a wider
 * scale storage does not change any backend. */
static inline unsigned nt_code_at(const nt_enc *E, const uint8_t *group_codes, int k) {
    if (E->code_family == 32) return ud_get(E->packed_bits, group_codes, k);
    return up_get(E->packed_bits, group_codes, k);
}
static inline double nt_scale_at(const nt_enc *E, const void *scales, uint64_t g) {
    switch (E->sfmt) {
    case NT_SFMT_F16: return (double)up_h2f(((const uint16_t *)scales)[g]);
    case NT_SFMT_F32: return (double)((const float *)scales)[g];
    case NT_SFMT_F64: return ((const double *)scales)[g];
    }
    return 0.0;
}

/* ---------------- Layer C: computational execution ---------------- */
enum { NT_EQ_BITEXACT = 1,    /* bit-exact against decode-then-dot in the same precision */
       NT_EQ_TOLERANCE = 2 }; /* equal within a stated rel L2 tolerance, not bit-exact */

typedef struct {
    const nt_rep *rep;
    const nt_enc *enc;
    const uint8_t *codes;     /* packed codes, rows * ngr * gbytes */
    const void *scales;       /* group scales in enc->sfmt storage */
    int rows, cols;
} nt_tensor;

/* A backend computes y[r] = sum_k W[r][k] * x[k] for every row.
 * prep() runs once per (tensor, activation) pair and returns an opaque
 * context plus the persistent auxiliary bytes it allocated (digit LUTs,
 * activation tables), which the memory accounting (section 14) charges to
 * the backend. prep may be NULL for backends with no per-pair state. */
typedef struct nt_backend {
    const char *name;
    int id;
    int equiv_class;          /* NT_EQ_* vs the dense reference backend */
    double tol_rel_l2;        /* stated bound when equiv_class is NT_EQ_TOLERANCE */
    int accumulation;         /* NT_ACC_* : the arithmetic configuration, for diagnostics */
    void *(*prep)(const nt_tensor *T, const float *x, uint64_t *aux_bytes);
    void (*gemv)(const nt_tensor *T, const float *x, void *ctx, float *y);
    void (*free_ctx)(void *ctx);
} nt_backend;
enum { NT_ACC_FP32_GROUPED = 1,  /* fp32 sums per group, folded by group scale (the decode order) */
       NT_ACC_INT64_Q24 = 2,     /* int64 accumulation of count * Q24 activation, one scale fold per group */
       NT_ACC_FACTORED_FP32 = 3 };/* per-place fp32 table sums, folded by group scale */

/* ---- reference binding: dense decode + dot (the equivalence reference) ---- */
static inline void nt_gemv_dense(const nt_tensor *T, const float *x, void *ctx, float *y) {
    (void)ctx;
    int ngr = (T->cols + T->enc->group - 1) / T->enc->group;
    for (int r = 0; r < T->rows; r++) {
        double acc = 0;
        for (int g = 0; g < ngr; g++) {
            const uint8_t *gp = T->codes + ((size_t)r * ngr + g) * (size_t)T->enc->gbytes;
            double gm = nt_scale_at(T->enc, T->scales, (size_t)r * ngr + g) / T->rep->step_div;
            int n = g * T->enc->group + T->enc->group <= T->cols ? T->enc->group : T->cols - g * T->enc->group;
            double part = 0;
            for (int k = 0; k < n; k++) part += (double)((int)nt_code_at(T->enc, gp, k) - T->rep->zero_code) * (double)x[(size_t)g * T->enc->group + k];
            acc += gm * part;
        }
        y[r] = (float)acc;
    }
}

/* ---- reference binding: conventional integer arithmetic (int64 MAC) ----
 * The whole point of the layer separation: this backend knows nothing about
 * decimal anything. It consumes counts and scales through Layer B and runs
 * the encoding crew's conventional lane shape: activations quantized once to
 * Q24, one int64 multiply-accumulate per weight, one scale fold per group. */
typedef struct { int32_t *xq; } nt_intmac_ctx;
static inline void *nt_prep_intmac(const nt_tensor *T, const float *x, uint64_t *aux) {
    nt_intmac_ctx *C = (nt_intmac_ctx *)malloc(sizeof *C);
    if (!C) { *aux = 0; return NULL; }
    C->xq = (int32_t *)malloc((size_t)T->cols * sizeof(int32_t));
    if (!C->xq) { free(C); *aux = 0; return NULL; }
    for (int k = 0; k < T->cols; k++) C->xq[k] = (int32_t)rint((double)x[k] * 16777216.0);   /* Q24 */
    *aux = (uint64_t)T->cols * sizeof(int32_t);
    return C;
}
static inline void nt_gemv_intmac(const nt_tensor *T, const float *x, void *vctx, float *y) {
    (void)x; const nt_intmac_ctx *C = (const nt_intmac_ctx *)vctx;
    int ngr = (T->cols + T->enc->group - 1) / T->enc->group;
    for (int r = 0; r < T->rows; r++) {
        double acc = 0;
        for (int g = 0; g < ngr; g++) {
            const uint8_t *gp = T->codes + ((size_t)r * ngr + g) * (size_t)T->enc->gbytes;
            double gm = nt_scale_at(T->enc, T->scales, (size_t)r * ngr + g) / (T->rep->step_div * 16777216.0);
            int n = g * T->enc->group + T->enc->group <= T->cols ? T->enc->group : T->cols - g * T->enc->group;
            int64_t iacc = 0;
            for (int k = 0; k < n; k++) iacc += (int64_t)((int)nt_code_at(T->enc, gp, k) - T->rep->zero_code) * (int64_t)C->xq[(size_t)g * T->enc->group + k];
            acc += gm * (double)iacc;
        }
        y[r] = (float)acc;
    }
}
static inline void nt_free_intmac(void *vctx) { nt_intmac_ctx *C = (nt_intmac_ctx *)vctx; if (C) { free(C->xq); free(C); } }

/* ---- reference binding: decimal Split DTC over ANY grid with nplaces ----
 * Follows the shipped research lane's shape (u_dtc_dec.c): a per-code digit
 * LUT built once per pack (digits of |count| per decimal place, plus the
 * count's sign), and per-activation place tables TP[k][place][digit] =
 * x_k * place_value * digit. Apply gathers by code. Works unchanged for a
 * decimal representation (UDEC) and for a full-width integer representation
 * (U12), which is the section 12 demonstration. */
typedef struct {
    int ncodes, nplaces;
    uint8_t *digits;   /* ncodes * nplaces, digit per place, low place first */
    int8_t *sign;      /* ncodes: sign of the count */
    float *TP;         /* cols * nplaces * 10 */
    uint64_t lut_bytes, table_bytes;
} nt_dtc_ctx;
static inline void *nt_prep_dtc(const nt_tensor *T, const float *x, uint64_t *aux) {
    const nt_rep *R = T->rep;
    if (R->nplaces <= 0) { *aux = 0; return NULL; }
    nt_dtc_ctx *C = (nt_dtc_ctx *)calloc(1, sizeof *C);
    if (!C) { *aux = 0; return NULL; }
    C->nplaces = R->nplaces;
    C->ncodes = R->zero_code + R->count_max + 1;      /* stored codes run 0..zero_code+count_max */
    C->digits = (uint8_t *)malloc((size_t)C->ncodes * C->nplaces);
    C->sign = (int8_t *)malloc((size_t)C->ncodes);
    C->TP = (float *)malloc((size_t)T->cols * C->nplaces * 10 * sizeof(float));
    if (!C->digits || !C->sign || !C->TP) { free(C->digits); free(C->sign); free(C->TP); free(C); *aux = 0; return NULL; }
    static const int PLACE[8] = {1, 10, 100, 1000, 10000, 100000, 1000000, 10000000};
    for (int c = 0; c < C->ncodes; c++) {
        int cnt = c - R->zero_code;
        C->sign[c] = (int8_t)(cnt < 0 ? -1 : 1);
        int a = cnt < 0 ? -cnt : cnt;
        for (int pl = 0; pl < C->nplaces; pl++) { C->digits[(size_t)c * C->nplaces + pl] = (uint8_t)(a % 10); a /= 10; }
    }
    for (int k = 0; k < T->cols; k++)
        for (int pl = 0; pl < C->nplaces; pl++) {
            float base = x[k] * (float)PLACE[pl];
            for (int d = 0; d < 10; d++) C->TP[((size_t)k * C->nplaces + pl) * 10 + d] = base * (float)d;
        }
    C->lut_bytes = (uint64_t)C->ncodes * C->nplaces + (uint64_t)C->ncodes;
    C->table_bytes = (uint64_t)T->cols * C->nplaces * 10 * sizeof(float);
    *aux = C->lut_bytes + C->table_bytes;
    return C;
}
static inline void nt_gemv_dtc(const nt_tensor *T, const float *x, void *vctx, float *y) {
    (void)x; const nt_dtc_ctx *C = (const nt_dtc_ctx *)vctx;
    int ngr = (T->cols + T->enc->group - 1) / T->enc->group;
    for (int r = 0; r < T->rows; r++) {
        float acc = 0;
        for (int g = 0; g < ngr; g++) {
            const uint8_t *gp = T->codes + ((size_t)r * ngr + g) * (size_t)T->enc->gbytes;
            float gm = (float)(nt_scale_at(T->enc, T->scales, (size_t)r * ngr + g) / T->rep->step_div);
            int n = g * T->enc->group + T->enc->group <= T->cols ? T->enc->group : T->cols - g * T->enc->group;
            float part = 0;
            for (int k = 0; k < n; k++) {
                size_t kk = (size_t)g * T->enc->group + k;
                unsigned c = nt_code_at(T->enc, gp, k);
                const uint8_t *dp = C->digits + (size_t)c * C->nplaces;
                float s = 0;
                for (int pl = 0; pl < C->nplaces; pl++) s += C->TP[(kk * C->nplaces + pl) * 10 + dp[pl]];
                part += (float)C->sign[c] * s;
            }
            acc += gm * part;
        }
        y[r] = acc;
    }
}
static inline void nt_free_dtc(void *vctx) { nt_dtc_ctx *C = (nt_dtc_ctx *)vctx; if (C) { free(C->digits); free(C->sign); free(C->TP); free(C); } }

enum { NT_BE_DENSE = 1, NT_BE_INTMAC = 2, NT_BE_SPLITDTC = 3 };
static const nt_backend NT_BACKEND_DENSE    = {"dense-decode-dot (reference)", NT_BE_DENSE, NT_EQ_BITEXACT, 0.0, NT_ACC_FP32_GROUPED, NULL, nt_gemv_dense, NULL};
static const nt_backend NT_BACKEND_INTMAC   = {"conventional int64 MAC (Q24 activations)", NT_BE_INTMAC, NT_EQ_TOLERANCE, 1e-5, NT_ACC_INT64_Q24, nt_prep_intmac, nt_gemv_intmac, nt_free_intmac};
static const nt_backend NT_BACKEND_SPLITDTC = {"decimal Split DTC (radix-10 factored)", NT_BE_SPLITDTC, NT_EQ_TOLERANCE, 1e-5, NT_ACC_FACTORED_FP32, nt_prep_dtc, nt_gemv_dtc, nt_free_dtc};
#endif
