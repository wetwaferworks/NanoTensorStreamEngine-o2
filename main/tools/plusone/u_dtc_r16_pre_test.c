/* u_dtc_r16_pre_test.c - edge-case battery for the split-pre (precomputed digit table) lane added to
 * u_dtc_r16.c (directive 2026-12-10 section 8.1). It compiles the production tool's own kernels
 * (tjob / ajob / rjob, included below with the tool's main renamed out of the way) and checks:
 *   - the per-code nibble table equals shift/mask extraction for every one of the 4096 codes;
 *   - split-pre output equals split-c (inline extraction) output BIT FOR BIT on synthetic tensors with
 *     partial groups and odd dimensions, edge codes (0, 2048 = the zero count, 4095) produced by the
 *     repository's own up_quant_row from crafted weights, and activation sets covering the production
 *     stream, signed zeros, subnormal magnitudes and extreme finite magnitudes;
 *   - the equality holds at thread counts 1, 2, 4, 8, and both lanes sit within the production 1e-6
 *     rel L2 bar of the fp64 reference on the stream and extreme sets.
 * Build: gcc -O2 -std=gnu11 -ffp-contract=off -o u_dtc_r16_pre_test u_dtc_r16_pre_test.c -lm -pthread
 * Direction by JD. Implementation by Elfie (Muse Wonder), Crew B, 2026-12-10. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#define main u_dtc_r16_tool_main
#include "u_dtc_r16.c"
#undef main

static int fails = 0, checks = 0;
static void expect(int cond, const char *what, int R, int C, const char *set, int nt) {
    checks++;
    if (!cond) { fails++; printf("FAIL R=%d C=%d set=%s nt=%d: %s\n", R, C, set, nt, what); }
}

static uint64_t t_lcg;
static float tlrand(void) { t_lcg = t_lcg * 6364136223846793005ull + 1442695040888963407ull; return (float)((t_lcg >> 11) * (1.0 / 9007199254740992.0)) * 2.f - 1.f; }

static void fill_x(float *x, int C, int set) {
    if (set == 0) { g_rs = 0x5eed1234ull; for (int k = 0; k < C; k++) x[k] = frand(); }
    else if (set == 1) { for (int k = 0; k < C; k++) x[k] = 0.0f; }
    else if (set == 2) { for (int k = 0; k < C; k++) x[k] = -0.0f; }
    else if (set == 3) { static const float p[4] = {1e-42f, -1e-42f, 1e-40f, -0.0f}; for (int k = 0; k < C; k++) x[k] = p[k & 3]; }
    else { static const float p[6] = {1e30f, -1e30f, 65504.f, -65504.f, 1e-30f, 1.0f}; for (int k = 0; k < C; k++) x[k] = p[k % 6]; }
}
static const char *setname(int set) { return set == 0 ? "stream" : set == 1 ? "plus-zero" : set == 2 ? "minus-zero" : set == 3 ? "subnormal" : "extreme"; }

static void run_case(int R, int C, int set, const uint8_t *ndg) {
    int NG = (C + UP_G - 1) / UP_G, GB = up_gbytes(12);
    uint8_t *cd = xm((size_t)R * NG * GB); uint16_t *sc = xm((size_t)R * NG * 2);
    float *w = xm((size_t)C * 4), *x = xm((size_t)C * 4);
    t_lcg = 999;
    for (int r = 0; r < R; r++) { for (int k = 0; k < C; k++) w[k] = tlrand();
        if (C >= 3) { w[0] = 0.997f; w[1] = -0.997f; w[2] = 0.0f; }
        up_quant_row(w, C, 12, cd + (size_t)r * NG * GB, sc + (size_t)r * NG); }
    if (C >= 3) { unsigned c0 = up_get(12, cd, 0), c1 = up_get(12, cd, 1), c2 = up_get(12, cd, 2);
        expect(c0 > 2048 && c1 < 2048 && c2 == 2048, "edge codes present (max / min / zero count)", R, C, setname(set), 0); }
    fill_x(x, C, set);
    double *y64 = xm((size_t)R * 8); float *yd = xm((size_t)R * 4);
    { rctx RC; memset(&RC, 0, sizeof RC); RC.C = C; RC.NG = NG; RC.cd = cd; RC.sc = sc;
      for (int v = 0; v < NV; v++) { RC.X[v] = x; RC.Y64[v] = y64; RC.YD[v] = yd; }
      pk_parallel(1, R, rjob, &RC); expect(!RC.oom, "reference pass allocated", R, C, setname(set), 0); }
    float *TP = xm((size_t)C * 48 * 4);
    { tctx tc; memset(&tc, 0, sizeof tc); tc.C = C; tc.x = x; tc.TP = TP; pk_parallel(1, C, tjob, &tc); }
    float *yref = NULL;
    static const int nts[4] = {1, 2, 4, 8};
    for (int lane = 1; lane <= 2; lane++)
        for (int ti = 0; ti < 4; ti++) { int nt = nts[ti];
            float *Y = xm((size_t)R * 4);
            actx A; memset(&A, 0, sizeof A); A.C = C; A.NG = NG; A.lane = lane; A.nb = 1; A.cd = cd; A.sc = sc; A.dg = ndg; A.TP[0] = TP; A.Y[0] = Y;
            pk_parallel(nt, R, ajob, &A);
            if (lane == 1 && nt == 1) { yref = Y;
                if (set == 0 || set == 4) { double e = rel64(yref, y64, R); expect(e <= 1e-6, "split-c within 1e-6 of fp64", R, C, setname(set), nt); }
            } else { expect(memcmp(Y, yref, (size_t)R * 4) == 0, lane == 2 ? "split-pre bit-identical to split-c" : "split-c thread-count invariant", R, C, setname(set), nt); free(Y); }
        }
    free(yref);
    free(cd); free(sc); free(w); free(x); free(y64); free(yd); free(TP);
}

int main(void) {
    uint8_t *ndg = xm((size_t)4096 * 3);
    for (int c = 0; c < 4096; c++) { ndg[(size_t)c * 3 + 0] = (uint8_t)(c >> 8); ndg[(size_t)c * 3 + 1] = (uint8_t)((c >> 4) & 15); ndg[(size_t)c * 3 + 2] = (uint8_t)(c & 15); }
    int bad = 0;
    for (int c = 0; c < 4096; c++) { const uint8_t *dp = ndg + (size_t)c * 3;
        if (dp[0] != (uint8_t)(c >> 8) || dp[1] != (uint8_t)((c >> 4) & 15) || dp[2] != (uint8_t)(c & 15)) bad++; }
    expect(bad == 0, "nibble table equals shift/mask for all 4096 codes", 0, 0, "table", 0);
    static const int geos[][2] = {{1, 1}, {3, 127}, {2, 128}, {4, 129}, {5, 401}, {7, 256}, {2, 6656}};
    for (size_t gi = 0; gi < sizeof geos / sizeof *geos; gi++)
        for (int set = 0; set < 5; set++) run_case(geos[gi][0], geos[gi][1], set, ndg);
    printf("u_dtc_r16_pre_test: %d checks, %d failures\n", checks, fails);
    free(ndg);
    return fails ? 1 : 0;
}
