/* nt_layers_test.c - Crew D demonstration and battery for the decoupled
 * layers (directive sections 12, 13, 14).
 *
 * The section 12 demonstration, in code:
 *   1. The UDEC16 DECIMAL representation executes through the conventional
 *      INTEGER backend (int64 MAC over counts). Nothing in that backend
 *      knows what a decimal digit is.
 *   2. The full-width U12 INTEGER representation (4095 levels) executes
 *      through the DECIMAL Split DTC backend (radix-10 digit factoring).
 *      Nothing in that backend knows the grid is an integer grid.
 * Both are checked against the dense decode-then-dot reference, and the
 * measured equivalence is printed with its class: tolerance, not bit-exact.
 * A third check stores the UDEC16 scales as binary32 (experimental Layer B
 * encoding) and requires the dense backend's output to be bit-identical,
 * proving scale storage is a Layer B choice invisible to Layer C.
 *
 * Then: the Layer D policy prototype (selection, pinning, strict mode,
 * reproducibility, honest fallback) and the section 14 memory accounting
 * (cold/warm passes over both cross-boundary paths, with the factored
 * lane's auxiliary storage charged next to the integer lane's).
 *
 * Build: cc -O2 -std=gnu11 -ffp-contract=off -o nt_layers_test nt_layers_test.c -lm
 * Pure C. Exit status is the failure count. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include "nt_layers.h"
#include "nt_policy.h"
#include "nt_memacct.h"

static int checks = 0, failures = 0;
static void expect(int ok, const char *label, const char *detail) {
    checks++;
    if (!ok) { failures++; printf("FAIL %s: %s\n", label, detail ? detail : ""); }
    else printf("ok   %s%s%s\n", label, detail ? "  -- " : "", detail ? detail : "");
}
static uint64_t rs_state = 0x1122334455667788ull;
static uint64_t rs_next(void) { uint64_t z = (rs_state += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
static float frand(void) { return (float)((rs_next() >> 11) * (1.0 / 9007199254740992.0)) * 2.f - 1.f; }
static double rel_l2(const float *a, const float *b, int n) {
    double e = 0, d = 0; for (int i = 0; i < n; i++) { double t = (double)a[i] - b[i]; e += t * t; d += (double)b[i] * (double)b[i]; }
    return sqrt(e / (d > 0 ? d : 1));
}

#define ROWS 64
#define COLS 4096
#define NG ((COLS + UP_G - 1) / UP_G)

int main(void) {
    float *W = malloc((size_t)ROWS * COLS * 4), *x = malloc((size_t)COLS * 4);
    float *yref = malloc(ROWS * 4), *y = malloc(ROWS * 4);
    if (!W || !x || !yref || !y) { fprintf(stderr, "oom\n"); return 1; }
    rs_state = 0x1122334455667788ull;
    for (int i = 0; i < ROWS * COLS; i++) { float s = 0; for (int j = 0; j < 12; j++) s += frand(); W[i] = s * 0.08f; }
    /* Activations from the full-precision generator, cast to float: generic
     * fp32 values, NOT on the Q24 grid (frand's outputs are exact multiples
     * of 2^-24, which would make the int-MAC activation quantization exact
     * and the equivalence measurement dishonest). */
    for (int k = 0; k < COLS; k++) x[k] = (float)((double)(rs_next() >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0);

    /* ---- quantize the same weights into both representations, through the
     * families' public contracts (Crew A's code, consumed as-is) ---- */
    uint8_t *cd16 = malloc((size_t)ROWS * NG * 256); uint16_t *sc16 = malloc((size_t)ROWS * NG * 2);
    uint8_t *cd12 = malloc((size_t)ROWS * NG * 192); uint16_t *sc12 = malloc((size_t)ROWS * NG * 2);
    if (!cd16 || !sc16 || !cd12 || !sc12) { fprintf(stderr, "oom\n"); return 1; }
    for (int r = 0; r < ROWS; r++) {
        ud_quant_row(W + (size_t)r * COLS, COLS, 16, cd16 + (size_t)r * NG * 256, sc16 + (size_t)r * NG);
        up_quant_row(W + (size_t)r * COLS, COLS, 12, cd12 + (size_t)r * NG * 192, sc12 + (size_t)r * NG);
    }
    nt_tensor T16 = {&NT_REP_UDEC16, &NT_ENC_UDEC16, cd16, sc16, ROWS, COLS};
    nt_tensor T12 = {&NT_REP_U12, &NT_ENC_U12, cd12, sc12, ROWS, COLS};

    char msg[256];
    /* ---- demonstration 1: decimal representation, integer backend ---- */
    NT_BACKEND_DENSE.gemv(&T16, x, NULL, yref);
    { uint64_t aux = 0; void *ctx = NT_BACKEND_INTMAC.prep(&T16, x, &aux);
      NT_BACKEND_INTMAC.gemv(&T16, x, ctx, y);
      double e = rel_l2(y, yref, ROWS);
      snprintf(msg, sizeof msg, "UDEC16 x int64-MAC rel L2 %.3e (tolerance class, stated bound %.0e; aux %llu B)", e, NT_BACKEND_INTMAC.tol_rel_l2, (unsigned long long)aux);
      expect(ctx && e < 1e-4, "decimal representation through conventional integer arithmetic", msg);
      NT_BACKEND_INTMAC.free_ctx(ctx); }
    /* ---- demonstration 2: integer representation, decimal factored backend ---- */
    NT_BACKEND_DENSE.gemv(&T12, x, NULL, yref);
    { uint64_t aux = 0; void *ctx = NT_BACKEND_SPLITDTC.prep(&T12, x, &aux);
      NT_BACKEND_SPLITDTC.gemv(&T12, x, ctx, y);
      double e = rel_l2(y, yref, ROWS);
      snprintf(msg, sizeof msg, "U12 x Split DTC rel L2 %.3e (tolerance class, stated bound %.0e; aux %llu B)", e, NT_BACKEND_SPLITDTC.tol_rel_l2, (unsigned long long)aux);
      expect(ctx && e < 1e-4, "full-width integer representation through decimal Split DTC", msg);
      NT_BACKEND_SPLITDTC.free_ctx(ctx); }
    /* ---- the other two crossings, for completeness ---- */
    NT_BACKEND_DENSE.gemv(&T16, x, NULL, yref);
    { uint64_t aux = 0; void *ctx = NT_BACKEND_SPLITDTC.prep(&T16, x, &aux);
      NT_BACKEND_SPLITDTC.gemv(&T16, x, ctx, y);
      double e = rel_l2(y, yref, ROWS);
      snprintf(msg, sizeof msg, "UDEC16 x Split DTC rel L2 %.3e", e);
      expect(ctx && e < 1e-4, "decimal representation through its own factored backend", msg);
      NT_BACKEND_SPLITDTC.free_ctx(ctx); }
    NT_BACKEND_DENSE.gemv(&T12, x, NULL, yref);
    { uint64_t aux = 0; void *ctx = NT_BACKEND_INTMAC.prep(&T12, x, &aux);
      NT_BACKEND_INTMAC.gemv(&T12, x, ctx, y);
      double e = rel_l2(y, yref, ROWS);
      snprintf(msg, sizeof msg, "U12 x int64-MAC rel L2 %.3e", e);
      expect(ctx && e < 1e-4, "integer representation through conventional integer arithmetic", msg);
      NT_BACKEND_INTMAC.free_ctx(ctx); }
    /* ---- Layer B independence: f32 scale storage, bit-identical output ---- */
    { float *sc16f = malloc((size_t)ROWS * NG * 4);
      for (int i = 0; i < ROWS * NG; i++) sc16f[i] = up_h2f(sc16[i]);
      nt_tensor T16f = {&NT_REP_UDEC16, &NT_ENC_UDEC16_F32, cd16, sc16f, ROWS, COLS};
      NT_BACKEND_DENSE.gemv(&T16, x, NULL, yref);
      NT_BACKEND_DENSE.gemv(&T16f, x, NULL, y);
      expect(!memcmp(y, yref, ROWS * 4), "scale storage f16 -> f32 (experimental encoding) leaves Layer C output bit-identical", "same values, wider storage, no backend change");
      free(sc16f); }
    /* ---- the factored binding refuses a grid with no decimal places ---- */
    { nt_tensor T6 = {&NT_REP_U6, &NT_ENC_U12, cd12, sc12, ROWS, COLS}; uint64_t aux = 0;
      expect(NT_BACKEND_SPLITDTC.prep(&T6, x, &aux) == NULL, "Split DTC binding refuses a representation with no decimal digit places", "nplaces 0 grids are not decimal-decomposable"); }

    /* ---- Layer D policy prototype ---- */
    nt_diag D;
    nt_workload W12 = {12, (uint64_t)ROWS * COLS, COLS, 0};
    nt_policy_cfg AUTO = {NT_POL_AUTO, 0, 0};
    expect(nt_select(&W12, &AUTO, &D) == 0 && D.backend && D.backend->id == NT_BE_INTMAC && D.equiv_class == NT_EQ_TOLERANCE,
           "AUTO at width 12 selects the fastest profiled backend and reports it as tolerance-class, not bit-exact", D.reason);
    nt_workload W12x = W12; W12x.require_bitexact = 1;
    expect(nt_select(&W12x, &AUTO, &D) == 0 && D.backend && D.backend->id == NT_BE_DENSE && D.equiv_class == NT_EQ_BITEXACT,
           "AUTO with a bit-exact requirement selects the dense reference despite its profile cost", D.reason);
    nt_workload W6 = {6, (uint64_t)ROWS * COLS, COLS, 0};
    expect(nt_select(&W6, &AUTO, &D) == 0 && D.backend && D.backend->id == NT_BE_DENSE && D.predicted_cyc_per_weight < 0,
           "AUTO at an unprofiled width falls back to the dense reference and says why", D.reason);
    nt_policy_cfg PIN_DTC = {NT_POL_PINNED, NT_BE_SPLITDTC, 0};
    expect(nt_select(&W12, &PIN_DTC, &D) == 0 && D.backend && D.backend->id == NT_BE_SPLITDTC && D.accumulation == NT_ACC_FACTORED_FP32,
           "a pinned backend is honored and its accumulation configuration is recorded", D.reason);
    expect(nt_select(&W12x, &PIN_DTC, &D) != 0, "a pinned tolerance-class backend is refused for a bit-exact workload, not silently overridden", D.reason);
    nt_policy_cfg STRICT_AUTO = {NT_POL_AUTO, 0, 1};
    expect(nt_select(&W12, &STRICT_AUTO, &D) != 0, "strict deterministic mode forbids AUTO selection", D.reason);
    nt_policy_cfg STRICT_PIN = {NT_POL_PINNED, NT_BE_INTMAC, 1};
    expect(nt_select(&W12, &STRICT_PIN, &D) == 0 && D.strict && D.backend && D.backend->id == NT_BE_INTMAC,
           "strict deterministic mode with an explicit pin selects it and marks the diagnosis strict", D.reason);
    { int same = 1; const nt_backend *first = NULL;
      for (int i = 0; i < 1000; i++) { nt_diag d2; if (nt_select(&W12, &AUTO, &d2) || (first && d2.backend != first)) { same = 0; break; } first = d2.backend; }
      expect(same, "selection is reproducible: 1000 identical calls, one answer", "pure function of workload, config, and profile table"); }
    { nt_workload R1 = {12, COLS, COLS, 0}, R64 = {12, (uint64_t)ROWS * COLS, COLS, 0};
      const nt_profile *P = nt_profile_for(NT_BE_SPLITDTC, 12);
      double c1 = nt_predict(P, &R1), c64 = nt_predict(P, &R64);
      snprintf(msg, sizeof msg, "Split DTC predicted cost: %.2f cycles/weight at 1 row vs %.2f at 64 rows (table build amortizes over rows)", c1, c64);
      expect(c1 > c64 + 10.0, "the profile model charges table construction honestly at low reuse", msg); }

    /* ---- section 14 memory accounting over both crossed paths ---- */
    uint8_t *flush = malloc((size_t)32 * 1024 * 1024);
    { nt_acct A; nt_acct_init(&A);
      A.compressed_bytes = (uint64_t)ROWS * NG * 256 + (uint64_t)ROWS * NG * 2;
      float *yy = malloc(ROWS * 4); nt_acct_temp_alloc(&A, ROWS * 4);
      void *ctx = nt_acct_time_gemv(&A, &NT_BACKEND_INTMAC, &T16, x, yy, 3, flush, (size_t)32 * 1024 * 1024);
      nt_acct_temp_free(&A, ROWS * 4);
      expect(A.bytes_transferred == A.compressed_bytes && A.passes == 4, "accounting: one cold pass charges the full compressed size, warm passes charge no storage traffic", "");
      expect(A.persistent_aux_bytes == (uint64_t)COLS * 4, "accounting: int-MAC persistent auxiliary is the Q24 activation array", "");
      expect(A.peak_temp_bytes == (uint64_t)ROWS * 4, "accounting: temporary watermark tracks the output buffer", "");
      nt_acct_print(&A, "UDEC16 through int64 MAC", stdout);
      NT_BACKEND_INTMAC.free_ctx(ctx); free(yy); }
    { nt_acct A; nt_acct_init(&A);
      A.compressed_bytes = (uint64_t)ROWS * NG * 192 + (uint64_t)ROWS * NG * 2;
      float *yy = malloc(ROWS * 4);
      void *ctx = nt_acct_time_gemv(&A, &NT_BACKEND_SPLITDTC, &T12, x, yy, 3, flush, (size_t)32 * 1024 * 1024);
      nt_dtc_ctx *DC = (nt_dtc_ctx *)ctx;
      snprintf(msg, sizeof msg, "LUT %llu B + activation tables %llu B, against %llu B of pack", (unsigned long long)DC->lut_bytes, (unsigned long long)DC->table_bytes, (unsigned long long)A.compressed_bytes);
      expect(A.persistent_aux_bytes == DC->lut_bytes + DC->table_bytes, "accounting: Split DTC auxiliary storage is charged in full, LUT plus tables", msg);
      nt_acct_print(&A, "U12 through Split DTC", stdout);
      NT_BACKEND_SPLITDTC.free_ctx(ctx); free(yy); }
    free(flush);

    free(W); free(x); free(yref); free(y); free(cd16); free(sc16); free(cd12); free(sc12);
    printf("nt_layers_test: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
