/* nt_exec_pre_test.c - battery for the experimental radix-16 PRE backend
 * under the production execution policy (nt_exec.h, Crew H, Integration
 * and Verification Directive section 3).
 *
 * PRE (u_dtc_r16.c lane split-pre) is EXPERIMENTAL in the policy: it is
 * selectable only by an explicit pin with the caller's experimental
 * opt-in set, never by AUTO, and only for the U12 pack family it
 * consumes. This battery proves the policy treatment and, through the
 * repository's established route for tool-resident kernels (the lane's
 * own translation unit included with its main renamed, as the r16 PRE
 * battery does), that the lane the policy names is the lane that runs:
 * PRE output bit-identical to the inline-extraction sibling (the lanes'
 * proven invariant), bit-identical across thread counts, and within the
 * factored class's 1e-6 bar of the fp64 reference.
 *
 * Build: gcc -O2 -std=gnu11 -ffp-contract=off -o nt_exec_pre_test nt_exec_pre_test.c -lm -pthread
 * Direction by JD. Implementation by Elfie (Muse Wonder), Crew H, 2026-12-10. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#include "nt_exec.h"

#define main u_dtc_r16_tool_main
#include "u_dtc_r16.c"
#undef main

static int fails = 0, checks = 0;
static void expect(int cond, const char *what) {
    checks++;
    if (!cond) { fails++; printf("FAIL: %s\n", what); }
}
static void expectf(int cond, const char *fmt, double a) {
    checks++;
    if (!cond) { fails++; printf("FAIL: %s (%.3e)\n", fmt, a); }
}

/* The split-pre lane's per-code nibble table, built once per process
 * exactly as the tool builds it. */
static uint8_t ndg_tab[4096 * 3];
static void build_ndg(void) {
    for (int c = 0; c < 4096; c++) {
        ndg_tab[(size_t)c * 3 + 0] = (uint8_t)(c >> 8);
        ndg_tab[(size_t)c * 3 + 1] = (uint8_t)((c >> 4) & 15);
        ndg_tab[(size_t)c * 3 + 2] = (uint8_t)(c & 15);
    }
}

/* Adapter: the tool's own table setup for a single vector and lane
 * (1 = split-c inline, 2 = split-pre). Arithmetic untouched. */
static int r16_adapter(int lane, const uint8_t *cd, const uint16_t *sc, int R, int C,
                       const float *x, float *y, int nt) {
    int NG = (C + UP_G - 1) / UP_G;
    float *TP = (float *)malloc((size_t)C * 48 * sizeof(float));
    if (!TP) return -1;
    tctx tc = {C, x, NULL, TP};
    pk_parallel(nt, C, tjob, &tc);
    actx A = {C, NG, lane, 1, cd, sc, ndg_tab, {0}, {0}, {0}};
    A.TP[0] = TP; A.Y[0] = y;
    pk_parallel(nt, R, ajob, &A);
    free(TP);
    return 0;
}

static uint64_t p_lcg;
static float plrand(void) { p_lcg = p_lcg * 6364136223846793005ull + 1442695040888963407ull; return (float)((p_lcg >> 11) * (1.0 / 9007199254740992.0)) * 4.f - 2.f; }

static int plan_same(const ntx_plan *a, const ntx_plan *b) {
    return a->backend_id == b->backend_id && a->equiv_class == b->equiv_class &&
           a->accumulation == b->accumulation && a->strict == b->strict && !strcmp(a->reason, b->reason);
}

int main(void) {
    build_ndg();
    ntx_plan P;

    /* ---- policy treatment of PRE ---- */
    ntx_workload WU = {12, 12, 2047, 8, 640, 1.0};   /* U12 family geometry */
    ntx_cfg PP; memset(&PP, 0, sizeof PP); PP.mode = NTX_MODE_PINNED; PP.pinned_backend = NTX_BE_PRE;
    expect(ntx_select(&WU, &PP, &P) == NTX_ERR_PIN_REFUSED && P.reason[0],
           "PRE pin without the experimental opt-in is refused, with a reason");
    PP.allow_experimental = 1;
    expect(ntx_select(&WU, &PP, &P) == NTX_OK && P.backend_id == NTX_BE_PRE && P.equiv_class == NT_EQ_TOLERANCE,
           "PRE pin with the opt-in selects PRE and states its tolerance class");
    {
        ntx_plan first = P; int same = 1;
        for (int i = 0; i < 1000; i++) { ntx_plan p; if (ntx_select(&WU, &PP, &p) != NTX_OK || !plan_same(&p, &first)) { same = 0; break; } }
        expect(same, "PRE selection determinism: 1,000 calls, one answer");
    }
    PP.strict_deterministic = 1;
    expect(ntx_select(&WU, &PP, &P) == NTX_OK && P.strict && P.backend_id == NTX_BE_PRE,
           "PRE pin under strict deterministic mode: allowed, strictness recorded");
    PP.strict_deterministic = 0;
    ntx_cfg AU; memset(&AU, 0, sizeof AU); AU.mode = NTX_MODE_AUTO; AU.allow_experimental = 1;
    expect(ntx_select(&WU, &AU, &P) == NTX_ERR_NO_BACKEND,
           "AUTO never selects PRE, even with the experimental opt-in set");

    /* ---- the lane itself, through its tool-TU binding ---- */
    static const int CS[] = {401, 640};
    for (size_t ci = 0; ci < 2; ci++) {
        int C = CS[ci], R = 8, NG = (C + UP_G - 1) / UP_G, GB = up_gbytes(12);
        uint8_t *cd = (uint8_t *)malloc((size_t)R * NG * GB);
        uint16_t *sc = (uint16_t *)malloc((size_t)R * NG * 2);
        float *w = (float *)malloc((size_t)C * 4), *x = (float *)malloc((size_t)C * 4);
        float *y_pre = (float *)malloc((size_t)R * 4), *y_inl = (float *)malloc((size_t)R * 4), *y_pre4 = (float *)malloc((size_t)R * 4);
        double *y64 = (double *)malloc((size_t)R * 8);
        float *wrow = (float *)malloc((size_t)C * 4);
        expect(cd && sc && w && x && y_pre && y_inl && y_pre4 && y64 && wrow, "PRE battery allocations");
        if (!(cd && sc && w && x && y_pre && y_inl && y_pre4 && y64 && wrow)) return 1;
        p_lcg = 0x5eed0000ull + (uint64_t)C;
        for (int r = 0; r < R; r++) {
            for (int k = 0; k < C; k++) w[k] = plrand();
            up_quant_row(w, C, 12, cd + (size_t)r * NG * GB, sc + (size_t)r * NG);
        }
        g_rs = 0x5eed1234ull + (uint64_t)C;
        for (int k = 0; k < C; k++) x[k] = frand();
        expect(r16_adapter(2, cd, sc, R, C, x, y_pre, 1) == 0, "PRE adapter runs (nt=1)");
        expect(r16_adapter(1, cd, sc, R, C, x, y_inl, 1) == 0, "INL adapter runs (nt=1)");
        expect(!memcmp(y_pre, y_inl, (size_t)R * 4), "PRE output is bit-identical to INL output (the lanes' invariant)");
        expect(r16_adapter(2, cd, sc, R, C, x, y_pre4, 4) == 0 && !memcmp(y_pre, y_pre4, (size_t)R * 4),
               "PRE output is bit-identical across thread counts 1 and 4");
        for (int r = 0; r < R; r++) {
            up_decode_row(cd + (size_t)r * NG * GB, sc + (size_t)r * NG, C, 12, wrow);
            double a = 0; for (int k = 0; k < C; k++) a += (double)wrow[k] * (double)x[k];
            y64[r] = a;
        }
        double e = rel64(y_pre, y64, (size_t)R);
        expectf(e <= 1e-6, "PRE vs fp64 within the factored class's 1e-6 bar", e);
        printf("  PRE smoke U12 %4dx%-5d PRE-vs-fp64 %.2e\n", R, C, e);
        free(cd); free(sc); free(w); free(x); free(y_pre); free(y_inl); free(y_pre4); free(y64); free(wrow);
    }
    printf("nt_exec_pre_test: %d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
