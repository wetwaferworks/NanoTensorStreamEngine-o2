/* f_port_bench.c - interleaved A/B benchmark for the portable forms
 * (Crew F). Methodology follows Crew C's section 23 discipline: 15
 * rounds, lane order rotated per round, reps calibrated per lane to
 * ~40M TSC ticks per sample, min and median reported, loadavg recorded
 * per section. TSC ticks are reported as cycles (the program's
 * convention); same-session ratios are the robust claims.
 * Sections: (1) UDEC12 unpackers by form, cycles/code, C=4096 codes.
 * (2) fixed-point GEMV by form and width, C=4096, R=64 (R=1 also shown),
 * cycles/weight. Quantization is per-vector preprocessing and excluded,
 * as in Crew C's tables. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "f_port.h"

static inline uint64_t rdtsc(void) { unsigned lo, hi; __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi)); return ((uint64_t)hi << 32) | lo; }
static uint64_t g_rs = 0x5eed1234ull;
static float frand(void) {
    g_rs += 0x9e3779b97f4a7c15ull; uint64_t z = g_rs;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; z ^= z >> 31;
    return (float)(z >> 40) / 16777216.f * 2.f - 1.f;
}
static uint64_t g_lcg = 12345;
static float wrand(void) { g_lcg = g_lcg * 6364136223846793005ull + 1442695040888963407ull; return (float)((g_lcg >> 40) & 0xffffff) / 16777216.f * 2.f - 1.f; }
static void loadavg(char *buf, size_t n) {
    FILE *f = fopen("/proc/loadavg", "r");
    if (f) { if (!fgets(buf, (int)n, f)) buf[0] = 0; fclose(f); } else buf[0] = 0;
    char *nl = strchr(buf, '\n'); if (nl) *nl = 0;
}
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

#define ROUNDS 15
#define MAXLANES 5
typedef struct { const char *name; double samples[ROUNDS]; double mn, med; } res_t;
static void summarize(res_t *r) {
    double s[ROUNDS]; memcpy(s, r->samples, sizeof s);
    qsort(s, ROUNDS, sizeof(double), cmp_d);
    r->mn = s[0]; r->med = s[ROUNDS / 2];
}

/* ---------- section 1: unpackers ---------- */
typedef struct { const uint8_t *cd; int C; int16_t *tile; f_isa isa; int avail; } uctx;
static void lane_unpack(void *p) { uctx *c = p; f_x12_unpack_form(c->isa, c->cd, c->C, c->tile, 999); }

static void run_unpack_section(void) {
    const int C = 4096, NG = C / UP_G, GB = ud_gbytes(12);
    float *w = malloc((size_t)C * 4);
    uint8_t *cd = malloc((size_t)NG * GB); uint16_t *sc = malloc((size_t)NG * 2);
    int16_t *tile = malloc((size_t)C * 2);
    g_lcg = 12345; for (int i = 0; i < C; i++) w[i] = wrand();
    ud_quant_row(w, C, 12, cd, sc);
    const struct { const char *name; f_isa isa; } lanes[MAXLANES] = {
        {"scalar", F_ISA_SCALAR}, {"avx2", F_ISA_AVX2}, {"avx512-vbmi", F_ISA_AVX512}, {NULL, F_ISA_SCALAR}
    };
    int NL = 0; while (lanes[NL].name) NL++;
    res_t res[MAXLANES]; memset(res, 0, sizeof res);
    uctx ctxs[MAXLANES]; int reps[MAXLANES];
    for (int li = 0; li < NL; li++) {
        res[li].name = lanes[li].name;
        ctxs[li] = (uctx){cd, C, tile, lanes[li].isa, 1};
        int16_t probe[1]; uint8_t one[2] = {0, 0};
        if (f_x12_unpack_form(lanes[li].isa, one, 1, probe, 999) == F_ERR_ISA) ctxs[li].avail = 0;
        /* calibrate */
        uint64_t a = rdtsc(); lane_unpack(&ctxs[li]); double one_cyc = (double)(rdtsc() - a);
        reps[li] = one_cyc > 0 ? (int)(40000000.0 / one_cyc) + 1 : 1000;
        if (reps[li] < 1) reps[li] = 1;
    }
    char lb[128]; loadavg(lb, sizeof lb);
    printf("\n== unpack UDEC12, C=%d codes, cycles/code (load: %s) ==\n", C, lb);
    for (int round = 0; round < ROUNDS; round++) {
        for (int oi = 0; oi < NL; oi++) {
            int li = (oi + round) % NL;
            if (!ctxs[li].avail) { res[li].samples[round] = 0; continue; }
            uint64_t a = rdtsc();
            for (int rep = 0; rep < reps[li]; rep++) lane_unpack(&ctxs[li]);
            res[li].samples[round] = (double)(rdtsc() - a) / reps[li] / C;
        }
    }
    for (int li = 0; li < NL; li++) {
        if (!ctxs[li].avail) { printf("%-14s : not available\n", res[li].name); continue; }
        summarize(&res[li]);
        printf("%-14s : min %.3f  median %.3f\n", res[li].name, res[li].mn, res[li].med);
    }
    free(w); free(cd); free(sc); free(tile);
}

/* ---------- section 2: GEMV forms ---------- */
typedef struct { const uint8_t *cd; const uint16_t *sc; int rows, cols, bits; const int32_t *xq; int64_t xqm; float *y; f_isa isa; } gctx;
static void lane_gemv(void *p) { gctx *c = p; f_fixp_gemv_form(c->isa, c->cd, c->sc, c->rows, c->cols, c->bits, c->xq, 24, c->xqm, c->y); }

static void run_gemv_section(void) {
    const int C = 4096, RMAX = 64, NG = C / UP_G;
    float *x = malloc((size_t)C * 4); int32_t *xq = malloc((size_t)C * 4);
    float *w = malloc((size_t)RMAX * C * 4);
    float *y = malloc((size_t)RMAX * 4), *yref = malloc((size_t)RMAX * 4);
    g_rs = 0x5eed1234ull; for (int k = 0; k < C; k++) x[k] = frand();
    cb_fixp_quantize(x, C, 24, xq, NULL);
    int64_t xqm = 0; for (int k = 0; k < C; k++) { int64_t a = xq[k] < 0 ? -(int64_t)xq[k] : xq[k]; if (a > xqm) xqm = a; }
    g_lcg = 12345; for (int i = 0; i < RMAX * C; i++) w[i] = wrand();
    const struct { const char *name; f_isa isa; } lanes[MAXLANES] = {
        {"scalar", F_ISA_SCALAR}, {"avx2", F_ISA_AVX2}, {"avx512", F_ISA_AVX512}, {"avx512w", F_ISA_AVX512W}, {NULL, F_ISA_SCALAR}
    };
    int NL = 0; while (lanes[NL].name) NL++;
    static const int widths[] = {8, 12, 16};
    char lb[128]; loadavg(lb, sizeof lb);
    printf("\n== fixp GEMV by form, C=%d (load: %s) ==\n", C, lb);
    for (unsigned wi = 0; wi < 3; wi++) {
        int bits = widths[wi], GB = ud_gbytes(bits);
        uint8_t *cd = malloc((size_t)RMAX * NG * GB); uint16_t *sc = malloc((size_t)RMAX * NG * 2);
        for (int r = 0; r < RMAX; r++) ud_quant_row(w + (size_t)r * C, C, bits, cd + (size_t)r * NG * GB, sc + (size_t)r * NG);
        f_fixp_gemv_form(F_ISA_SCALAR, cd, sc, RMAX, C, bits, xq, 24, xqm, yref);
        for (int ri = 0; ri < 2; ri++) {
            int R = ri == 0 ? 64 : 1;
            res_t res[MAXLANES]; memset(res, 0, sizeof res);
            gctx ctxs[MAXLANES]; int reps[MAXLANES], avail[MAXLANES];
            for (int li = 0; li < NL; li++) {
                res[li].name = lanes[li].name;
                ctxs[li] = (gctx){cd, sc, R, C, bits, xq, xqm, y, lanes[li].isa};
                int rc = f_fixp_gemv_form(lanes[li].isa, cd, sc, R, C, bits, xq, 24, xqm, y);
                avail[li] = (rc != F_ERR_ISA);
                if (avail[li] && memcmp(y, yref, (size_t)R * 4) != 0)
                    printf("WARN: %s bits=%d R=%d not bit-identical in bench setup\n", lanes[li].name, bits, R);
                uint64_t a = rdtsc(); lane_gemv(&ctxs[li]); double one_cyc = (double)(rdtsc() - a);
                reps[li] = one_cyc > 0 ? (int)(40000000.0 / one_cyc) + 1 : 1000;
                if (reps[li] < 1) reps[li] = 1;
            }
            for (int round = 0; round < ROUNDS; round++) {
                for (int oi = 0; oi < NL; oi++) {
                    int li = (oi + round) % NL;
                    if (!avail[li]) { res[li].samples[round] = 0; continue; }
                    uint64_t a = rdtsc();
                    for (int rep = 0; rep < reps[li]; rep++) lane_gemv(&ctxs[li]);
                    res[li].samples[round] = (double)(rdtsc() - a) / reps[li] / ((double)R * C);
                }
            }
            printf("UDEC%d R=%d cycles/weight:\n", bits, R);
            for (int li = 0; li < NL; li++) {
                if (!avail[li]) { printf("  %-10s : not available\n", res[li].name); continue; }
                summarize(&res[li]);
                printf("  %-10s : min %.3f  median %.3f\n", res[li].name, res[li].mn, res[li].med);
            }
        }
        free(cd); free(sc);
    }
    free(x); free(xq); free(w); free(y); free(yref);
}

int main(void) {
    printf("f_port_bench: scalar=%d avx2=%d avx512=%d avx512w=%d\n",
           f_isa_available(F_ISA_SCALAR), f_isa_available(F_ISA_AVX2), f_isa_available(F_ISA_AVX512), f_isa_available(F_ISA_AVX512W));
    run_unpack_section();
    run_gemv_section();
    return 0;
}
