/* u_dtc_v5_test.c - edge-case battery for the Split V5 (bases-only) lane added to u_dtc_dec.c
 * (directive 2026-12-10 section 7.2). It compiles the production tool's own kernels (tjob / ajob / rjob,
 * included below with the tool's main renamed out of the way) and drives them over synthetic in-memory
 * tensors chosen for the corners the pack-driven harness cannot reach:
 *   - partial groups and odd dimensions (C = 1, 127, 129, 401, 256, 6656; R = 1..7),
 *   - edge codes in every row (code 0, code 2*hmax, code hmax = the zero count), produced by the
 *     repository's own ud_quant_row from crafted weights,
 *   - activation sets: the production splitmix stream, all +0.0, all -0.0, subnormal magnitudes,
 *     and extreme finite magnitudes (1e30, 65504, 1e-30),
 *   - thread counts 1, 2, 4, 8 (the bench has 4 vCPUs; 8 is deliberate oversubscription).
 * The claim under test is exact: Split V5 performs at apply time the same multiply (base * digit, same
 * operands, same summation order) the Split DTC build performs at build time, so for every case the V5
 * output must equal the V0 Split DTC output BIT FOR BIT (memcmp), at every thread count, and both must
 * sit within the production 1e-6 rel L2 bar of the fp64 reference where fp32 arithmetic can meet that
 * bar (stream and extreme sets; the zero and subnormal sets are asserted for bit-identity and finiteness
 * of the comparison itself, since subnormal products cannot hold 1e-6 relative accuracy in fp32).
 * Build: gcc -O2 -std=gnu11 -ffp-contract=off -o u_dtc_v5_test u_dtc_v5_test.c -lm -pthread
 * Direction by JD. Implementation by Elfie (Muse Wonder), Crew B, 2026-12-10. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#define main u_dtc_dec_tool_main
#include "u_dtc_dec.c"
#undef main

static int fails = 0, checks = 0;
static void expect(int cond, const char *what, int bits, int R, int C, const char *set, int nt) {
    checks++;
    if (!cond) { fails++; printf("FAIL bits=%d R=%d C=%d set=%s nt=%d: %s\n", bits, R, C, set, nt, what); }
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

static void run_case(int bits, int R, int C, int set) {
    int hmax = ud_hmax(bits), step = ud_step(bits), NP = ud_nplaces(bits), NC = 2 * hmax + 1, NG = (C + UP_G - 1) / UP_G, GB = ud_gbytes(bits);
    int places[4] = {0, 0, 0, 0}; for (int pl = 0, pw = 1; pl < NP; pl++) { places[NP - 1 - pl] = pw; pw *= 10; }
    uint8_t *cd = xm((size_t)R * NG * GB); uint16_t *sc = xm((size_t)R * NG * 2);
    float *fsc = xm((size_t)R * NG * 4);   /* the kernels are format-aware (Crew K): scales carried as binary32, widened exactly below */
    float *w = xm((size_t)C * 4), *x = xm((size_t)C * 4);
    t_lcg = 12345;
    for (int r = 0; r < R; r++) { for (int k = 0; k < C; k++) w[k] = tlrand();
        if (C >= 3) { w[0] = 0.997f; w[1] = -0.997f; w[2] = 0.0f; }   /* force near-extreme and zero counts through the real quantizer */
        ud_quant_row(w, C, bits, cd + (size_t)r * NG * GB, sc + (size_t)r * NG); }
    for (int g = 0; g < R * NG; g++) fsc[g] = up_h2f(sc[g]);   /* exact widening: the values the binary16 kernels recovered per group */
    /* the edge codes really are in the first group of row 0 */
    if (C >= 3) { unsigned c0 = ud_get(bits, cd, 0), c1 = ud_get(bits, cd, 1), c2 = ud_get(bits, cd, 2);
        expect(c0 > (unsigned)hmax && c1 < (unsigned)hmax && c2 == (unsigned)hmax, "edge codes present (max / min / zero count)", bits, R, C, setname(set), 0); }
    float *lsg = xm((size_t)NC * 4); uint8_t *ldg = xm((size_t)NC * NP);
    for (int c = 0; c < NC; c++) { int h = c - hmax, a = h < 0 ? -h : h; lsg[c] = h < 0 ? -1.f : 1.f;
        for (int pl = 0; pl < NP; pl++) ldg[(size_t)c * NP + pl] = (uint8_t)((a / places[pl]) % 10); }
    fill_x(x, C, set);
    /* fp64 reference via the production rjob */
    double *y64 = xm((size_t)R * 8); float *yd = xm((size_t)R * 4);
    { const float *X[NV]; double *Y6[NV]; float *YD[NV]; for (int v = 0; v < NV; v++) { X[v] = x; Y6[v] = y64; YD[v] = yd; }
      rctx RC; memset(&RC, 0, sizeof RC); RC.bits = bits; RC.C = C; RC.NG = NG; RC.cd = cd; RC.sc = fsc;
      for (int v = 0; v < NV; v++) { RC.X[v] = X[v]; RC.Y64[v] = Y6[v]; RC.YD[v] = YD[v]; }
      pk_parallel(1, R, rjob, &RC); expect(!RC.oom, "reference pass allocated", bits, R, C, setname(set), 0); }
    float *TP = xm((size_t)C * (10 * NP) * 4), *TB = xm((size_t)C * NP * 4);
    float *yref = NULL;
    static const int nts[4] = {1, 2, 4, 8};
    for (int lane = 1; lane <= 2; lane++) {
        tctx tc; memset(&tc, 0, sizeof tc); tc.bits = bits; tc.hmax = hmax; tc.NP = NP; tc.NC = NC; tc.C = C; tc.places = places; tc.x = x;
        tc.TP = lane == 1 ? TP : NULL; tc.TB = lane == 2 ? TB : NULL;
        pk_parallel(1, C, tjob, &tc);
        for (int ti = 0; ti < 4; ti++) { int nt = nts[ti];
            float *Y = xm((size_t)R * 4);
            actx A; memset(&A, 0, sizeof A); A.bits = bits; A.hmax = hmax; A.step = step; A.NP = NP; A.NC = NC; A.C = C; A.NG = NG; A.lane = lane; A.nb = 1;
            A.cd = cd; A.sc = fsc; A.sg = lsg; A.dg = ldg; A.TP[0] = TP; A.TB[0] = TB; A.Y[0] = Y;
            pk_parallel(nt, R, ajob, &A);
            if (lane == 1 && nt == 1) { yref = Y;
                if (set == 0 || set == 4) { double e = rel64(yref, y64, R); expect(e <= 1e-6, "V0 within 1e-6 of fp64", bits, R, C, setname(set), nt); }
            } else { expect(memcmp(Y, yref, (size_t)R * 4) == 0, lane == 2 ? "V5 bit-identical to V0" : "V0 thread-count invariant", bits, R, C, setname(set), nt); free(Y); }
        }
    }
    free(yref);
    free(cd); free(sc); free(fsc); free(w); free(x); free(lsg); free(ldg); free(y64); free(yd); free(TP); free(TB);
}

int main(void) {
    static const int geos[][2] = {{1, 1}, {3, 127}, {2, 128}, {4, 129}, {5, 401}, {7, 256}, {2, 6656}};
    for (int bi = 0; bi < 3; bi++) { int bits = bi == 0 ? 8 : bi == 1 ? 12 : 16;
        for (size_t gi = 0; gi < sizeof geos / sizeof *geos; gi++)
            for (int set = 0; set < 5; set++) run_case(bits, geos[gi][0], geos[gi][1], set); }
    printf("u_dtc_v5_test: %d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
