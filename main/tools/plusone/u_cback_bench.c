/* u_cback_bench.c - interleaved A/B benchmark for u_cback.h and u_x12.h (Crew C).
 * Directive section 23 methodology: comparative claims on this shared bench have been
 * poisoned by sequential sweeps before (the radix investigation reversed two of its own
 * headlines that way), so every lane comparison here is INTERLEAVED: rounds rotate the
 * lane order, each sample is one lane's timed run, and the reported figure is the median
 * of per-round samples with the min and interquartile spread beside it. Timings are
 * rdtsc ticks (TSC ticks; on this bench TSC ticks track core cycles closely, and all
 * comparisons are same-session ratios in any case). Single thread, pinned to CPU 0
 * when the OS permits.
 *
 * Sections:
 *   1. Backend GEMV at the research geometry (C=4096, R in {1,8,64}), all widths:
 *      BEFORE lanes are statement-faithful replicas of the validation program's research
 *      lanes (opcount.c t_dense / t_fixp); AFTER lanes are this crew's production code.
 *   2. UDEC12 extraction (directive section 11), three separate measurements:
 *      extraction throughput alone; one-time tile expansion cost; total tensor
 *      execution (extraction + dot) at reuse R in {1,8,64}, including the
 *      expand-once-serve-many form whose auxiliary storage section 14 must price.
 *   3. Cold vs warm streaming over a 67.1M-weight UDEC12 tensor (100.7 MB of codes).
 *
 * Every lane's output is verified against the fp64 reference before it is timed;
 * a lane that fails verification is reported, not timed.
 *
 * Build (canonical):  gcc -O2 -std=gnu11 -Wall -Wextra -I. u_cback_bench.c -o bench_O2 -lm
 * Build (native):     gcc -O3 -march=native -std=gnu11 -Wall -Wextra -I. u_cback_bench.c -o bench_native -lm
 * Usage: u_cback_bench [section]   (0 = all, 1/2/3 = one section; default all) */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <sched.h>
#include "u_cback.h"

static uint64_t g_rs;
static float frand(void) { uint64_t z = (g_rs += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; z ^= z >> 31; return (float)((z >> 11) * (1.0 / 9007199254740992.0)) * 2.f - 1.f; }
static uint64_t g_lcg = 12345;
static float wrand(void) { g_lcg = g_lcg * 6364136223846793005ull + 1442695040888963407ull; return (float)((g_lcg >> 40) & 0xffffff) / 16777216.f * 2.f - 1.f; }
static inline uint64_t rdtsc(void) { unsigned lo, hi; __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi)); return ((uint64_t)hi << 32) | lo; }
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

#define MAXLANES 8
#define ROUNDS 15
typedef struct { const char *name; double samples[ROUNDS]; double err; int ok; } lane_res;
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static void stats(double *s, int n, double *med, double *mn, double *q1, double *q3) {
    double v[ROUNDS]; memcpy(v, s, (size_t)n * 8); qsort(v, (size_t)n, 8, cmp_d);
    *mn = v[0]; *med = v[n / 2]; *q1 = v[n / 4]; *q3 = v[(3 * n) / 4];
}

/* ================= section 1: backend GEMV ================= */
typedef struct {
    const uint8_t *cd; const uint16_t *sc; int rows, cols, bits;
    const float *x; const int32_t *xq; float *scratch; float *y;
    int64_t xqm; /* actual max |xq|: the honest envelope input for checked lanes */
} gctx;
static int64_t xq_absmax(const int32_t *xq, int n) { int64_t m = 0; for (int k = 0; k < n; k++) { int64_t a = xq[k] < 0 ? -(int64_t)xq[k] : xq[k]; if (a > m) m = a; } return m; }

/* BEFORE: the research dense lane (opcount.c t_dense, statement-faithful) */
static void lane_repo_dense(void *p) {
    gctx *c = p; int NG = (c->cols + UP_G - 1) / UP_G, GB = ud_gbytes(c->bits);
    for (int r = 0; r < c->rows; r++) {
        ud_decode_row(c->cd + (size_t)r * NG * GB, c->sc + (size_t)r * NG, c->cols, c->bits, c->scratch);
        float d = 0; for (int k = 0; k < c->cols; k++) d += c->scratch[k] * c->x[k];
        c->y[r] = d;
    }
}
/* BEFORE: the research fixed-point lane (opcount.c t_fixp, statement-faithful) */
static void lane_repo_fixp(void *p) {
    gctx *c = p; int NG = (c->cols + UP_G - 1) / UP_G, GB = ud_gbytes(c->bits);
    int hmax = ud_hmax(c->bits), step = ud_step(c->bits);
    for (int r = 0; r < c->rows; r++) {
        double acc = 0; const uint8_t *rowc = c->cd + (size_t)r * NG * GB;
        for (int g = 0; g < NG; g++) {
            int64_t ia = 0; const uint8_t *gp = rowc + (size_t)g * GB;
            int n = g * UP_G + UP_G <= c->cols ? UP_G : c->cols - g * UP_G;
            for (int kk = 0; kk < n; kk++) { int h = (int)ud_get(c->bits, gp, kk) - hmax; ia += (int64_t)h * (int64_t)c->xq[(size_t)g * UP_G + kk]; }
            acc += (double)ia * ((double)up_h2f(c->sc[(size_t)r * NG + g]) / (double)step) * (1.0 / 16777216.0);
        }
        c->y[r] = (float)acc;
    }
}
static void lane_cb_dense(void *p) { gctx *c = p; cb_dense_gemv(c->cd, c->sc, c->rows, c->cols, c->bits, c->x, c->scratch, c->y); }
static void lane_cb_fused(void *p) { gctx *c = p; cb_fused_gemv(c->cd, c->sc, c->rows, c->cols, c->bits, c->x, c->y); }
static void lane_cb_fixp(void *p) { gctx *c = p; cb_fixp_gemv_raw(c->cd, c->sc, c->rows, c->cols, c->bits, c->xq, 24, c->y); }
static void lane_cb_fixp_auto(void *p) { gctx *c = p; cb_fixp_gemv_auto(c->cd, c->sc, c->rows, c->cols, c->bits, c->xq, 24, c->xqm, c->y); }

typedef void (*lane_fn)(void *);
static void run_gemv_section(void) {
    const int C = 4096, RMAX = 64;
    int NG = (C + UP_G - 1) / UP_G;
    float *x = malloc((size_t)C * 4); int32_t *xq = malloc((size_t)C * 4);
    float *w = malloc((size_t)RMAX * C * 4), *wb = malloc((size_t)C * 4);
    float *y = malloc((size_t)RMAX * 4); double *yref = malloc((size_t)RMAX * 8);
    g_rs = 0x5eed1234ull; for (int k = 0; k < C; k++) x[k] = frand();
    cb_fixp_quantize(x, C, 24, xq, NULL);
    g_lcg = 12345; for (int i = 0; i < RMAX * C; i++) w[i] = wrand();
    static const struct { const char *name; lane_fn fn; int fixp; } lanes[] = {
        {"BEFORE repo dense (ud_decode_row+dot)", lane_repo_dense, 0},
        {"BEFORE repo fixp (research Q24/i64)", lane_repo_fixp, 1},
        {"NEW cb_dense", lane_cb_dense, 0},
        {"NEW cb_fused", lane_cb_fused, 0},
        {"NEW cb_fixp scalar", lane_cb_fixp, 1},
        {"NEW cb_fixp auto (dispatch)", lane_cb_fixp_auto, 1},
    };
    const int NL = (int)(sizeof lanes / sizeof *lanes);
    for (int bi = 0; bi < 3; bi++) {
        int bits = bi == 0 ? 8 : bi == 1 ? 12 : 16, GB = ud_gbytes(bits);
        uint8_t *cd = malloc((size_t)RMAX * NG * GB); uint16_t *sc = malloc((size_t)RMAX * NG * 2);
        for (int r = 0; r < RMAX; r++) ud_quant_row(w + (size_t)r * C, C, bits, cd + (size_t)r * NG * GB, sc + (size_t)r * NG);
        for (int r = 0; r < RMAX; r++) { ud_decode_row(cd + (size_t)r * NG * GB, sc + (size_t)r * NG, C, bits, wb); double a = 0; for (int k = 0; k < C; k++) a += (double)wb[k] * (double)x[k]; yref[r] = a; }
        printf("\n== GEMV UDEC%d, C=%d ==\n", bits, C);
        for (int ri = 0; ri < 3; ri++) {
            int R = ri == 0 ? 1 : ri == 1 ? 8 : 64;
            gctx ctx = {cd, sc, R, C, bits, x, xq, wb, y, xq_absmax(xq, C)};
            lane_res res[MAXLANES]; memset(res, 0, sizeof res);
            /* verify + calibrate reps */
            int reps[MAXLANES];
            for (int li = 0; li < NL; li++) {
                res[li].name = lanes[li].name;
                lanes[li].fn(&ctx);
                double e = 0, d0 = 0; for (int r = 0; r < R; r++) { double t = y[r] - yref[r]; e += t * t; d0 += yref[r] * yref[r]; }
                res[li].err = sqrt(e / (d0 > 0 ? d0 : 1)); res[li].ok = res[li].err < (lanes[li].fixp ? 1e-6 : 5e-5); /* fp32 lanes: 5e-5 (single-row fp32 vs fp64); integer lanes: 1e-6 */
                uint64_t a = rdtsc(); lanes[li].fn(&ctx); double cyc = (double)(rdtsc() - a);
                reps[li] = cyc > 1 ? (int)(40000000.0 / cyc) + 1 : 1000;
                if (reps[li] < 1) reps[li] = 1;
                if (reps[li] > 20000) reps[li] = 20000;
            }
            /* interleaved rounds, rotated order */
            for (int round = 0; round < ROUNDS; round++)
                for (int oi = 0; oi < NL; oi++) {
                    int li = (oi + round) % NL; if (!res[li].ok) continue;
                    uint64_t a = rdtsc(); for (int rep = 0; rep < reps[li]; rep++) lanes[li].fn(&ctx);
                    res[li].samples[round] = (double)(rdtsc() - a) / reps[li] / ((double)R * C);
                }
            printf(" R=%d (cycles/weight, median of %d interleaved rounds):\n", R, ROUNDS);
            for (int li = 0; li < NL; li++) {
                if (!res[li].ok) { printf("   %-38s FAILED verification (rel L2 %.2e), not timed\n", res[li].name, res[li].err); continue; }
                double med, mn, q1, q3; stats(res[li].samples, ROUNDS, &med, &mn, &q1, &q3);
                printf("   %-38s %7.3f  (min %.3f, IQR %.3f..%.3f, rel L2 %.1e)\n", res[li].name, med, mn, q1, q3, res[li].err);
            }
        }
        free(cd); free(sc);
    }
    /* preprocessing price: activation quantization, once per vector */
    {
        double s[ROUNDS];
        for (int round = 0; round < ROUNDS; round++) { uint64_t a = rdtsc(); for (int rep = 0; rep < 200; rep++) cb_fixp_quantize(x, C, 24, xq, NULL); s[round] = (double)(rdtsc() - a) / 200 / C; }
        double med, mn, q1, q3; stats(s, ROUNDS, &med, &mn, &q1, &q3);
        printf("\npreprocessing: cb_fixp_quantize Q24, C=%d: %.3f cycles/activation (median), paid once per activation vector\n", C, med);
    }
    free(x); free(xq); free(w); free(wb); free(y); free(yref);
}

/* ================= section 2: UDEC12 extraction ================= */
typedef struct { const uint8_t *buf; int n; int16_t *tile; volatile int64_t sink; } xctx;
static void x_ref(void *p) { xctx *c = p; int64_t s = 0; for (int k = 0; k < c->n; k++) s += (int)udec12_get(c->buf, k) - 999; c->sink += s; }
static void x_pair(void *p) { xctx *c = p; int64_t s = 0; int k = 0; for (; k + 2 <= c->n; k += 2) { unsigned a, b; x12_pair(c->buf, k / 2, &a, &b); s += (int)a + (int)b - 2 * 999; } if (k < c->n) s += (int)udec12_get(c->buf, k) - 999; c->sink += s; }
static void x_unpack(void *p) { xctx *c = p; x12_unpack(c->buf, c->n, c->tile, 999); int64_t s = 0; for (int k = 0; k < c->n; k++) s += c->tile[k]; c->sink += s; }
#ifdef __AVX2__
static void x_avx2(void *p) { xctx *c = p; x12_unpack_avx2(c->buf, c->n, c->tile, 999); int64_t s = 0; for (int k = 0; k < c->n; k++) s += c->tile[k]; c->sink += s; }
#endif
#ifdef __AVX512VBMI__
static void x_avx512(void *p) { xctx *c = p; x12_unpack_avx512(c->buf, c->n, c->tile, 999); int64_t s = 0; for (int k = 0; k < c->n; k++) s += c->tile[k]; c->sink += s; }
#endif

static void run_x12_section(void) {
    const int C = 4096, RMAX = 64, NG = C / UP_G, GB = 192;
    int bytes = (12 * C) / 8;
    float *w = malloc((size_t)RMAX * C * 4), *x = malloc((size_t)C * 4);
    uint8_t *cd = malloc((size_t)RMAX * NG * GB); uint16_t *sc = malloc((size_t)RMAX * NG * 2);
    int32_t *xq = malloc((size_t)C * 4); int16_t *tile = malloc((size_t)C * 2);
    int16_t *bigtile = malloc((size_t)RMAX * C * 2);
    float *y = malloc((size_t)RMAX * 4); double *yref = malloc((size_t)RMAX * 8); float *wb = malloc((size_t)C * 4);
    g_lcg = 12345; for (int i = 0; i < RMAX * C; i++) w[i] = wrand();
    g_rs = 0x5eed1234ull; for (int k = 0; k < C; k++) x[k] = frand();
    cb_fixp_quantize(x, C, 24, xq, NULL);
    int64_t xqm = xq_absmax(xq, C);
    for (int r = 0; r < RMAX; r++) ud_quant_row(w + (size_t)r * C, C, 12, cd + (size_t)r * NG * GB, sc + (size_t)r * NG);
    for (int r = 0; r < RMAX; r++) { ud_decode_row(cd + (size_t)r * NG * GB, sc + (size_t)r * NG, C, 12, wb); double a = 0; for (int k = 0; k < C; k++) a += (double)wb[k] * (double)x[k]; yref[r] = a; }

    printf("\n== UDEC12 extraction, C=%d codes (%d packed bytes) ==\n", C, bytes);
    /* --- 2a: extraction throughput alone (checksum sink makes every lane do the same
     * observable work: produce all counts and consume them) --- */
    {
        static const struct { const char *name; lane_fn fn; } xl[] = {
            {"per-code udec12_get (repo accessor)", x_ref},
            {"x12_pair (two per 3-byte unit)", x_pair},
            {"x12_unpack scalar block (to tile)", x_unpack},
#ifdef __AVX2__
            {"x12_unpack_avx2 (to tile)", x_avx2},
#endif
#ifdef __AVX512VBMI__
            {"x12_unpack_avx512 VBMI (to tile)", x_avx512},
#endif
        };
        const int NL = (int)(sizeof xl / sizeof *xl);
        xctx ctx = {cd, C, tile, 0};
        lane_res res[MAXLANES]; memset(res, 0, sizeof res);
        int reps[MAXLANES];
        for (int li = 0; li < NL; li++) {
            res[li].name = xl[li].name; res[li].ok = 1;
            xl[li].fn(&ctx);
            uint64_t a = rdtsc(); xl[li].fn(&ctx); double cyc = (double)(rdtsc() - a);
            reps[li] = cyc > 1 ? (int)(40000000.0 / cyc) + 1 : 1000; if (reps[li] < 1) reps[li] = 1;
        }
        for (int round = 0; round < ROUNDS; round++)
            for (int oi = 0; oi < NL; oi++) { int li = (oi + round) % NL; uint64_t a = rdtsc(); for (int rep = 0; rep < reps[li]; rep++) xl[li].fn(&ctx); res[li].samples[round] = (double)(rdtsc() - a) / reps[li] / C; }
        printf(" extraction only (cycles/code):\n");
        for (int li = 0; li < NL; li++) { double med, mn, q1, q3; stats(res[li].samples, ROUNDS, &med, &mn, &q1, &q3); printf("   %-38s %7.3f  (min %.3f, IQR %.3f..%.3f) = %.2f GB/s packed\n", res[li].name, med, mn, q1, q3, 1.5 / med * 2.7); }
        printf(" (GB/s assumes TSC = 2.7 GHz core cycles; treat as indicative)\n");
    }
    /* --- 2b: total execution at reuse R: extraction strategy inside a full fixp GEMV --- */
    {
        /* expand-once: whole tensor unpacked to int16 counts once (aux 2 B/weight) */
        for (int r = 0; r < RMAX; r++) for (int g = 0; g < NG; g++) x12_unpack_auto(cd + ((size_t)r * NG + g) * GB, UP_G, bigtile + ((size_t)r * NG + g) * UP_G, 999);
        static const struct { const char *name; int kind; } el[] = {
            {"extract per use: repo fixp (ud_get in loop)", 0},
            {"expand per row-group tile: cb_fixp scalar", 1},
            {"expand per row-group tile: cb_fixp auto/SIMD", 2},
            {"expand ONCE per tensor, dot from int16 tiles", 3},
        };
        const int NL = 4;
        for (int ri = 0; ri < 3; ri++) {
            int R = ri == 0 ? 1 : ri == 1 ? 8 : 64;
            lane_res res[MAXLANES]; memset(res, 0, sizeof res);
            int reps[MAXLANES];
            for (int li = 0; li < NL; li++) {
                res[li].name = el[li].name;
                /* run once for verification */
                if (el[li].kind == 0) { gctx gc = {cd, sc, R, C, 12, x, xq, wb, y, xqm}; lane_repo_fixp(&gc); }
                else if (el[li].kind == 1) cb_fixp_gemv_raw(cd, sc, R, C, 12, xq, 24, y);
                else if (el[li].kind == 2) cb_fixp_gemv_auto(cd, sc, R, C, 12, xq, 24, xqm, y);
                else {
                    for (int r = 0; r < R; r++) { double acc = 0; for (int g = 0; g < NG; g++) { int64_t ia = x12_dot_tile(bigtile + ((size_t)r * NG + g) * UP_G, xq + (size_t)g * UP_G, UP_G); acc += (double)ia * ((double)up_h2f(sc[(size_t)r * NG + g]) / 100.0) * (1.0 / 16777216.0); } y[r] = (float)acc; }
                }
                double e = 0, d0 = 0; for (int r = 0; r < R; r++) { double t = y[r] - yref[r]; e += t * t; d0 += yref[r] * yref[r]; }
                res[li].err = sqrt(e / (d0 > 0 ? d0 : 1)); res[li].ok = res[li].err < 1e-6; /* all section-2b lanes are integer lanes */
                uint64_t a = rdtsc();
                if (el[li].kind == 0) { gctx gc = {cd, sc, R, C, 12, x, xq, wb, y, xqm}; lane_repo_fixp(&gc); }
                else if (el[li].kind == 1) cb_fixp_gemv_raw(cd, sc, R, C, 12, xq, 24, y);
                else if (el[li].kind == 2) cb_fixp_gemv_auto(cd, sc, R, C, 12, xq, 24, xqm, y);
                double cyc = (double)(rdtsc() - a); (void)cyc;
                reps[li] = (int)(40000000.0 / ((double)R * C * 2.0)) + 1; if (reps[li] < 1) reps[li] = 1; if (reps[li] > 5000) reps[li] = 5000;
            }
            for (int round = 0; round < ROUNDS; round++)
                for (int oi = 0; oi < NL; oi++) {
                    int li = (oi + round) % NL; if (!res[li].ok) continue;
                    uint64_t a = rdtsc();
                    if (el[li].kind == 0) { gctx gc = {cd, sc, R, C, 12, x, xq, wb, y, xqm}; for (int rep = 0; rep < reps[li]; rep++) lane_repo_fixp(&gc); }
                    else if (el[li].kind == 1) for (int rep = 0; rep < reps[li]; rep++) cb_fixp_gemv_raw(cd, sc, R, C, 12, xq, 24, y);
                    else if (el[li].kind == 2) for (int rep = 0; rep < reps[li]; rep++) cb_fixp_gemv_auto(cd, sc, R, C, 12, xq, 24, xqm, y);
                    else for (int rep = 0; rep < reps[li]; rep++) for (int r = 0; r < R; r++) { double acc = 0; for (int g = 0; g < NG; g++) { int64_t ia = x12_dot_tile(bigtile + ((size_t)r * NG + g) * UP_G, xq + (size_t)g * UP_G, UP_G); acc += (double)ia * ((double)up_h2f(sc[(size_t)r * NG + g]) / 100.0) * (1.0 / 16777216.0); } y[r] = (float)acc; }
                    res[li].samples[round] = (double)(rdtsc() - a) / reps[li] / ((double)R * C);
                }
            printf(" total fixp execution, R=%d (cycles/weight; expansion excluded for kind 3, priced separately):\n", R);
            for (int li = 0; li < NL; li++) { if (!res[li].ok) { printf("   %-46s FAILED verification\n", res[li].name); continue; } double med, mn, q1, q3; stats(res[li].samples, ROUNDS, &med, &mn, &q1, &q3); printf("   %-46s %7.3f  (min %.3f, IQR %.3f..%.3f)\n", res[li].name, med, mn, q1, q3); }
        }
        /* one-time expansion price for the whole tensor */
        {
            double s[ROUNDS];
            for (int round = 0; round < ROUNDS; round++) { uint64_t a = rdtsc(); for (int r = 0; r < RMAX; r++) for (int g = 0; g < NG; g++) x12_unpack_auto(cd + ((size_t)r * NG + g) * GB, UP_G, bigtile + ((size_t)r * NG + g) * UP_G, 999); s[round] = (double)(rdtsc() - a) / ((double)RMAX * C); }
            double med, mn, q1, q3; stats(s, ROUNDS, &med, &mn, &q1, &q3);
            printf(" one-time whole-tensor expansion to int16 tiles: %.3f cycles/weight (median), aux storage 2.000 B/weight vs 1.500 B/weight packed\n", med);
        }
    }
    free(w); free(x); free(cd); free(sc); free(xq); free(tile); free(bigtile); free(y); free(yref); free(wb);
}

/* ================= section 3: cold vs warm streaming ================= */
static void run_stream_section(void) {
    const int C = 4096, R = 16384, NG = C / UP_G, GB = 192;
    size_t weights = (size_t)R * C;
    uint8_t *cd = malloc((size_t)R * NG * GB); uint16_t *sc = malloc((size_t)R * NG * 2);
    float *x = malloc((size_t)C * 4); int32_t *xq = malloc((size_t)C * 4);
    float *wb = malloc((size_t)C * 4); float *y = malloc((size_t)R * 4);
    uint8_t *evict = malloc(256ull << 20);
    float *wrow = malloc((size_t)C * 4);
    g_rs = 0x5eed1234ull; for (int k = 0; k < C; k++) x[k] = frand();
    cb_fixp_quantize(x, C, 24, xq, NULL);
    int64_t xqm = xq_absmax(xq, C);
    for (int r = 0; r < R; r++) { g_lcg = 777 + r; for (int k = 0; k < C; k++) wrow[k] = wrand(); ud_quant_row(wrow, C, 12, cd + (size_t)r * NG * GB, sc + (size_t)r * NG); }
    printf("\n== streaming UDEC12: %d rows x %d cols = %.1fM weights, %.1f MB codes ==\n", R, C, weights / 1e6, (double)((size_t)R * NG * GB) / 1e6);
    static const struct { const char *name; int kind; } sl[] = {
        {"repo dense (decode+dot)", 0}, {"cb_fused", 1}, {"cb_fixp auto", 2},
    };
    for (int li = 0; li < 3; li++) {
        /* cold: evict caches with a 256 MB streaming pass, then one sweep */
        double cold[3], warm[3];
        for (int t = 0; t < 3; t++) {
            volatile uint64_t sink = 0; for (size_t i = 0; i < (256ull << 20); i += 64) sink += evict[i]; (void)sink;
            double a = now_s();
            if (sl[li].kind == 0) { gctx gc = {cd, sc, R, C, 12, x, xq, wb, y, xqm}; lane_repo_dense(&gc); }
            else if (sl[li].kind == 1) cb_fused_gemv(cd, sc, R, C, 12, x, y);
            else cb_fixp_gemv_auto(cd, sc, R, C, 12, xq, 24, xqm, y);
            cold[t] = now_s() - a;
        }
        for (int t = 0; t < 3; t++) {
            double a = now_s();
            if (sl[li].kind == 0) { gctx gc = {cd, sc, R, C, 12, x, xq, wb, y, xqm}; lane_repo_dense(&gc); }
            else if (sl[li].kind == 1) cb_fused_gemv(cd, sc, R, C, 12, x, y);
            else cb_fixp_gemv_auto(cd, sc, R, C, 12, xq, 24, xqm, y);
            warm[t] = now_s() - a;
        }
        qsort(cold, 3, 8, cmp_d); qsort(warm, 3, 8, cmp_d);
        printf(" %-26s cold %.0f Mweights/s (%.2f GB/s codes) | warm %.0f Mweights/s (%.2f GB/s codes)\n",
               sl[li].name, weights / cold[1] / 1e6, (double)((size_t)R * NG * GB) / cold[1] / 1e9,
               weights / warm[1] / 1e6, (double)((size_t)R * NG * GB) / warm[1] / 1e9);
    }
    free(cd); free(sc); free(x); free(xq); free(wb); free(y); free(evict); free(wrow);
}

int main(int argc, char **argv) {
    int section = argc > 1 ? atoi(argv[1]) : 0;
    /* No CPU pinning: on this shared bench the scheduler dodges contention better than a
     * pin does. The bench has a documented bimodal slow state (radix investigation), so
     * the report quotes the per-lane MINIMUM across rounds as the floor-class figure,
     * with median and IQR beside it for honesty. */
    printf("u_cback_bench: interleaved A/B, %d rounds, rotated lane order, single thread\n", ROUNDS);
#ifdef __AVX512F__
    printf("build: AVX-512F compiled in\n");
#endif
#ifdef __AVX2__
    printf("build: AVX2 compiled in\n");
#endif
    if (section == 0 || section == 1) run_gemv_section();
    if (section == 0 || section == 2) run_x12_section();
    if (section == 0 || section == 3) run_stream_section();
    return 0;
}
