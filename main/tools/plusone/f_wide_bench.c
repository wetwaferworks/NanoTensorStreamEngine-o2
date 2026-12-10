/* f_wide_bench.c - interleaved benchmark + fidelity for the wide-format
 * lanes (Crew F). Same discipline as f_port_bench.c: 15 rounds, rotated
 * order, calibrated reps, min + median, loadavg per section.
 * Geometries: count rows directly (no UDEC32 packed format exists),
 * C=4096, R=64, G=128.
 *   (a) UDEC16-class: H=9999, Q24. All lanes legal, incl. plain int64.
 *   (b) UDEC32-class: H=5e8. int64 refuses at Q24 full range; lanes R
 *       (capped quantizer), H (hi/lo), B (blocked, B=8) compared, each
 *       against the exact __int128 reference, on two activation
 *       distributions: narrow (|x| <= 8, lane R keeps Q24) and wide
 *       (|x| <= ~120, lane R is forced to a coarser shift). The wide
 *       distribution uses the non-dyadic scale 119.97 on purpose: the
 *       splitmix stream times 120 lands exactly on the Q20 grid
 *       (120 / 2^23 = 15 / 2^20), which would fake a zero cost for
 *       lane R; 119.97 breaks the alignment, as real activations do.
 * Fidelity is reported as rel L2 vs the exact reference computed from
 * each lane's OWN quantized activations, and - the number that prices
 * lane R's trade - vs the exact reference at Q24. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "f_wide.h"

static inline uint64_t rdtsc(void) { unsigned lo, hi; __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi)); return ((uint64_t)hi << 32) | lo; }
static uint64_t g_rs = 0x5eed1234ull;
static float frand(void) {
    g_rs += 0x9e3779b97f4a7c15ull; uint64_t z = g_rs;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; z ^= z >> 31;
    return (float)(z >> 40) / 16777216.f * 2.f - 1.f;
}
static uint64_t g_lcg = 12345;
static int32_t crand(int64_t H) {
    g_lcg = g_lcg * 6364136223846793005ull + 1442695040888963407ull;
    return (int32_t)((int64_t)(g_lcg % (uint64_t)(2 * H + 1)) - H);
}
static void loadavg(char *buf, size_t n) {
    FILE *f = fopen("/proc/loadavg", "r");
    if (f) { if (!fgets(buf, (int)n, f)) buf[0] = 0; fclose(f); } else buf[0] = 0;
    char *nl = strchr(buf, '\n'); if (nl) *nl = 0;
}
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double rel_l2(const double *a, const double *b, int n) {
    double e = 0, d = 0;
    for (int i = 0; i < n; i++) { double t = a[i] - b[i]; e += t * t; d += b[i] * b[i]; }
    return sqrt(e / (d > 0 ? d : 1));
}

#define ROUNDS 15
typedef struct { const char *name; double samples[ROUNDS]; } res_t;

enum { L_I64, L_RED, L_HILO, L_BLK, L_EXACT, NL };
typedef struct {
    const int32_t *counts; const double *gs; int rows, cols, G;
    const int32_t *xq24; const int32_t *xqr; int shiftR; int64_t H; int64_t xqm24; int64_t cap;
    double *y;
} wctx;
static void lane_call(int li, wctx *c) {
    switch (li) {
    case L_I64:   fw_gemv_i64(c->counts, c->gs, c->rows, c->cols, c->G, c->xq24, 24, c->H, c->xqm24, c->y); break;
    case L_RED:   fw_gemv_red(c->counts, c->gs, c->rows, c->cols, c->G, c->xqr, c->shiftR, c->H, c->cap, c->y); break;
    case L_HILO:  fw_gemv_hilo(c->counts, c->gs, c->rows, c->cols, c->G, c->xq24, 24, c->H, c->xqm24, c->y); break;
    case L_BLK:   fw_gemv_blk(c->counts, c->gs, c->rows, c->cols, c->G, c->xq24, 24, c->H, c->xqm24, 0, c->y); break;
    case L_EXACT: fw_gemv_exact(c->counts, c->gs, c->rows, c->cols, c->G, c->xq24, 24, c->y); break;
    }
}

static void run_section(int64_t H, float xrange, const char *tag) {
    int with_i64 = 0; /* computed below from the actual quantized range */
    const int R = 64, C = 4096, G = 128, NG = C / G;
    int32_t *counts = malloc((size_t)R * C * 4);
    float *x = malloc((size_t)C * 4);
    int32_t *xq24 = malloc((size_t)C * 4), *xqr = malloc((size_t)C * 4);
    double *gs = malloc((size_t)R * NG * 8);
    double *y = malloc((size_t)R * 8), *ye24 = malloc((size_t)R * 8), *yer = malloc((size_t)R * 8);
    g_lcg = 777; for (int i = 0; i < R * C; i++) counts[i] = crand(H);
    g_rs = 0x5eed1234ull; for (int k = 0; k < C; k++) x[k] = frand() * xrange;
    for (int i = 0; i < R * NG; i++) gs[i] = 0.001 + 0.5 * (0.5 + 0.5 * frand());
    cb_qstats st; cb_fixp_quantize(x, C, 24, xq24, &st);
    int64_t xqm24 = 0; for (int k = 0; k < C; k++) { int64_t a = xq24[k] < 0 ? -(int64_t)xq24[k] : xq24[k]; if (a > xqm24) xqm24 = a; }
    with_i64 = cb_fixp_check(H, G, xqm24);
    int64_t cap = (int64_t)INT64_MAX / ((int64_t)G * H); if (cap > INT32_MAX) cap = INT32_MAX;
    int shiftR = 30; while (shiftR > 0 && st.max_abs * ldexp(1.0, shiftR) > (double)cap) shiftR--;
    cb_qstats rst; fw_quantize_capped(x, C, shiftR, cap, xqr, &rst);
    wctx ctx = {counts, gs, R, C, G, xq24, xqr, shiftR, H, xqm24, cap, y};
    fw_gemv_exact(counts, gs, R, C, G, xq24, 24, ye24);
    fw_gemv_exact(counts, gs, R, C, G, xqr, shiftR, yer);
    static const char *names[NL] = {"i64", "red(R)", "hilo(H)", "blk(B)", "exact128"};
    static const int order_all[NL] = {L_I64, L_RED, L_HILO, L_BLK, L_EXACT};
    char lb[128]; loadavg(lb, sizeof lb);
    printf("\n== %s: H=%lld xrange=%.0f (load: %s) ==\n", tag, (long long)H, (double)xrange, lb);
    printf("lane R: cap=%lld shift=%d (Q24 lanes use shift 24) clips=%d | blk bmax=%lld\n",
           (long long)cap, shiftR, rst.saturated, (long long)fw_block_max(H, xqm24));
    res_t res[NL]; memset(res, 0, sizeof res);
    int reps[NL];
    for (int li = 0; li < NL; li++) {
        uint64_t a = rdtsc(); lane_call(li, &ctx); double c = (double)(rdtsc() - a);
        reps[li] = c > 0 ? (int)(40000000.0 / c) + 1 : 100;
        if (reps[li] < 1) reps[li] = 1;
    }
    for (int round = 0; round < ROUNDS; round++) {
        for (int oi = 0; oi < NL; oi++) {
            int li = order_all[(oi + round) % NL];
            uint64_t a = rdtsc();
            for (int rep = 0; rep < reps[li]; rep++) lane_call(li, &ctx);
            res[li].samples[round] = (double)(rdtsc() - a) / reps[li] / ((double)R * C);
        }
    }
    for (int li = 0; li < NL; li++) {
        double s[ROUNDS]; memcpy(s, res[li].samples, sizeof s);
        qsort(s, ROUNDS, sizeof(double), cmp_d);
        lane_call(li, &ctx);
        double own = (li == L_RED) ? rel_l2(y, yer, R) : rel_l2(y, ye24, R);
        double vs24 = rel_l2(y, ye24, R);
        if (li == L_I64 && !with_i64)
            printf("%-9s : REFUSED at Q24 full range (envelope) - no timing\n", names[li]);
        else
            printf("%-9s : min %.3f  median %.3f cyc/w | rel L2 vs own-xq exact %.3e | vs Q24 exact %.3e\n",
                   names[li], s[0], s[ROUNDS / 2], own, vs24);
    }
    free(counts); free(x); free(xq24); free(xqr); free(gs); free(y); free(ye24); free(yer);
}

int main(void) {
    run_section(9999, 120.f, "UDEC16-class");
    run_section(500000000LL, 8.f, "UDEC32-class narrow activations");
    run_section(500000000LL, 119.97f, "UDEC32-class wide activations");
    return 0;
}
