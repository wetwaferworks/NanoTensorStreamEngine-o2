/* u_aligned_bench.c - Crew O performance smoke for the aligned lane
 * (u_aligned.h). NOT a benchmark study: a production smoke confirming the
 * aligned path lands in Crew N's measured neighborhood (~0.31-0.32 cyc/w
 * native at the 67.1M-weight decode geometry) rather than merely
 * existing. Built by the Makefile, run manually, like u_cback_bench.
 *
 * Method, kept honest: UDEC12 sfmt 1, gaussian weights and activations,
 * Q24, single thread, decode shape (one activation vector per sweep).
 * Each lane is timed over repeated full sweeps; the median and the
 * minimum are both printed, with the TSC rate calibrated against
 * CLOCK_MONOTONIC on the spot and /proc/loadavg recorded so contention
 * is visible in the record. Outputs of the two lanes are memcmp-checked
 * once per geometry before timing. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "u_aligned.h"

static uint64_t rng_s;
static uint64_t rng_u(void) { rng_s += 0x9e3779b97f4a7c15ull; uint64_t z = rng_s; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
static float frand(void) { return (float)(rng_u() >> 40) / 16777216.f; }
static float gauss(void) { float u1 = frand(); if (u1 < 1e-9f) u1 = 1e-9f; float u2 = frand(); return sqrtf(-2.f * logf(u1)) * cosf(6.283185307179586f * u2); }

#if defined(__x86_64__) || defined(__i386__)
#include <x86intrin.h>
static uint64_t rdtsc(void) { return __rdtsc(); }
#else
static uint64_t rdtsc(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec; }
#endif

static double calibrate_ghz(void) {
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    uint64_t t0 = rdtsc();
    struct timespec req = { 0, 100000000L };
    nanosleep(&req, NULL);
    uint64_t t1 = rdtsc();
    clock_gettime(CLOCK_MONOTONIC, &b);
    double s = (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) * 1e-9;
    return (double)(t1 - t0) / s / 1e9;
}

static int cmp_d(const void *p, const void *q) { double a = *(const double *)p, b = *(const double *)q; return (a > b) - (a < b); }

static void run_geom(int rows, int cols, double ghz) {
    int bits = 12, NG = (cols + UP_G - 1) / UP_G, GB = ud_gbytes(bits);
    float *w = (float *)malloc((size_t)rows * cols * 4);
    uint8_t *codes = (uint8_t *)malloc((size_t)rows * NG * GB);
    uint16_t *scales = (uint16_t *)malloc((size_t)rows * NG * 2);
    rng_s = 0xBE11ull ^ (uint64_t)rows;
    for (size_t i = 0; i < (size_t)rows * cols; i++) w[i] = gauss();
    for (int r = 0; r < rows; r++) ud_quant_row(w + (size_t)r * cols, cols, bits, codes + (size_t)r * NG * GB, scales + (size_t)r * NG);
    free(w);
    ud_tensor T; memset(&T, 0, sizeof T); snprintf(T.name, sizeof T.name, "bench");
    T.rows = (uint32_t)rows; T.cols = (uint32_t)cols; T.ngr = (uint32_t)NG;
    T.cbytes = (uint64_t)rows * NG * GB; T.sbytes = (uint64_t)rows * NG * 2;
    ua_tensor A; char why[256];
    if (ua_convert(codes, scales, bits, UD_SFMT_F16, &T, &A, why, sizeof why) != UA_OK) { printf("convert failed: %s\n", why); exit(1); }
    float *x = (float *)malloc((size_t)cols * 4), *y1 = (float *)malloc((size_t)rows * 4), *y2 = (float *)malloc((size_t)rows * 4);
    int32_t *xq = (int32_t *)malloc((size_t)cols * 4);
    rng_s = 0xACE5ull;
    for (int k = 0; k < cols; k++) x[k] = gauss();
    cb_fixp_quantize(x, cols, 24, xq, NULL);
    int64_t xqmax = 0;
    for (int k = 0; k < cols; k++) { int64_t v = xq[k] < 0 ? -(int64_t)xq[k] : (int64_t)xq[k]; if (v > xqmax) xqmax = v; }
    if (cb_fixp_gemv_auto(codes, scales, rows, cols, bits, xq, 24, xqmax, y1) != CB_OK ||
        ua_fixp_gemv_auto(A.counts, A.scales, rows, cols, bits, xq, 24, xqmax, y2) != CB_OK ||
        memcmp(y1, y2, (size_t)rows * 4) != 0) { printf("identity check failed at %dx%d\n", rows, cols); exit(1); }
    double nw = (double)rows * cols;
    printf("%dx%d (%.1fM weights): conversion %.2f ns/w, aligned %.1f MB vs packed %.1f MB\n",
           rows, cols, nw / 1e6, A.conv_seconds * 1e9 / nw, (double)ua_total_bytes(&A) / 1e6, (double)A.packed_bytes / 1e6);
    enum { REPS = 7 };
    double tp[REPS], ta[REPS];
    for (int rep = 0; rep < REPS; rep++) {
        uint64_t t0 = rdtsc();
        cb_fixp_gemv_auto(codes, scales, rows, cols, bits, xq, 24, xqmax, y1);
        uint64_t t1 = rdtsc();
        ua_fixp_gemv_auto(A.counts, A.scales, rows, cols, bits, xq, 24, xqmax, y2);
        uint64_t t2 = rdtsc();
        tp[rep] = (double)(t1 - t0) / ghz / nw;   /* ns per weight */
        ta[rep] = (double)(t2 - t1) / ghz / nw;
    }
    double tp_s[REPS], ta_s[REPS];
    memcpy(tp_s, tp, sizeof tp); memcpy(ta_s, ta, sizeof ta);
    qsort(tp_s, REPS, sizeof(double), cmp_d); qsort(ta_s, REPS, sizeof(double), cmp_d);
    printf("  packed : median %.3f cyc/w (min %.3f)\n", tp_s[REPS / 2] * ghz, tp_s[0] * ghz);
    printf("  aligned: median %.3f cyc/w (min %.3f)\n", ta_s[REPS / 2] * ghz, ta_s[0] * ghz);
    ua_free(&A);
    free(codes); free(scales); free(x); free(y1); free(y2); free(xq);
}

int main(void) {
    double ghz = calibrate_ghz();
    char la[128] = "?";
    FILE *f = fopen("/proc/loadavg", "r");
    if (f) { if (!fgets(la, sizeof la, f)) la[0] = 0; fclose(f); }
    printf("u_aligned_bench: TSC %.3f GHz, loadavg %s", ghz, la);
    run_geom(2048, 4096, ghz);
    run_geom(16384, 4096, ghz);
    return 0;
}
