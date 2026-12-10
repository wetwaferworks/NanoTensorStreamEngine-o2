/* f_wide_test.c - correctness battery for the wide-format accumulation
 * lanes (Crew F). Judges: the exact envelope conditions (including the
 * cap boundary at UDEC32-class), hi/lo group sums against an __int128
 * reference (exact equality - it is an integer claim), every lane
 * against the exact GEMV reference, refusal behavior (nothing written),
 * and lane B's determinism (same input twice, memcmp).
 * Build: gcc -O2 -std=gnu11 -I. f_wide_test.c -o f_wide_test -lm */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "f_wide.h"

static int g_fail = 0, g_checks = 0;
#define CHECK(cond, msg) do { g_checks++; if (!(cond)) { g_fail++; printf("FAIL: %s\n", msg); } } while (0)

static uint64_t g_rs = 0x5eed1234ull;
static float frand(void) {
    g_rs += 0x9e3779b97f4a7c15ull; uint64_t z = g_rs;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; z ^= z >> 31;
    return (float)(z >> 40) / 16777216.f * 2.f - 1.f;
}
static uint64_t g_lcg = 12345;
static int32_t crand(int64_t H) { /* counts in [-H, +H] */
    g_lcg = g_lcg * 6364136223846793005ull + 1442695040888963407ull;
    uint64_t span = (uint64_t)(2 * H + 1);
    return (int32_t)((int64_t)(g_lcg % span) - H);
}
static double rel_l2(const double *a, const double *b, int n) {
    double e = 0, d = 0;
    for (int i = 0; i < n; i++) { double t = a[i] - b[i]; e += t * t; d += b[i] * b[i]; }
    return sqrt(e / (d > 0 ? d : 1));
}

static void test_envelopes(void) {
    /* Crew C's grid cases, re-derived here */
    CHECK(cb_fixp_check(500000000, 128, 2147483647LL) == 0, "int64 refuses UDEC32-class at Q24 full range");
    CHECK(cb_fixp_check(500000000, 128, 144115188LL) == 1, "lane R cap 144115188 is legal at H=5e8, G=128");
    CHECK(cb_fixp_check(500000000, 128, 144115189LL) == 0, "lane R cap 144115189 refuses (exact boundary)");
    CHECK(fw_check128(500000000, 128, 2147483647LL) == 1, "hi/lo envelope accepts UDEC32-class full range");
    CHECK(fw_check128(9999, 128, 2147483647LL) == 1, "hi/lo envelope accepts UDEC16-class");
    CHECK(fw_check128(INT64_MAX, INT64_MAX, INT64_MAX) == 0, "hi/lo envelope refuses absurd parameters");
    CHECK(fw_check128(500000000, 128, 0) == 1, "hi/lo envelope: zero activations trivially safe");
    CHECK(fw_block_max(500000000, 2147483647LL) == 8, "lane B block max is 8 at UDEC32-class full range");
    CHECK(fw_block_max(9999, 2147483647LL) >= 128, "lane B block max covers a full group at UDEC16-class");
    CHECK(fw_block_max(INT64_MAX, INT64_MAX) == 0, "lane B: even B=1 illegal for absurd parameters");
    printf("envelopes: exact boundaries verified\n");
}

static void test_group_hilo(void) {
    const int N = 128;
    int32_t h[128], xq[128];
    int bad = 0;
    for (int trial = 0; trial < 200 && !bad; trial++) {
        int64_t H = trial % 2 ? 500000000LL : 9999LL;
        g_lcg = 999 + trial;
        for (int k = 0; k < N; k++) h[k] = crand(H);
        g_rs = 0x5eed1234ull + trial;
        for (int k = 0; k < N; k++) { float v = frand() * 120.f; xq[k] = (int32_t)rint((double)v * 16777216.0); }
        __int128 exact = 0;
        for (int k = 0; k < N; k++) exact += (__int128)h[k] * (__int128)xq[k];
        int64_t hi; uint64_t lo;
        fw_group_hilo(h, xq, N, &hi, &lo);
        __int128 got = (__int128)hi * (((__int128)1) << 64) + (__int128)lo;
        if (got != exact) bad = 1;
        /* adversarial: all products at the negative extreme */
        for (int k = 0; k < N; k++) { h[k] = (int32_t)(-H); xq[k] = INT32_MAX; }
        exact = 0; for (int k = 0; k < N; k++) exact += (__int128)h[k] * (__int128)xq[k];
        fw_group_hilo(h, xq, N, &hi, &lo);
        got = (__int128)hi * (((__int128)1) << 64) + (__int128)lo;
        if (got != exact) bad = 1;
    }
    CHECK(!bad, "hi/lo group sums exactly equal the __int128 reference (400 trials incl. extremes)");
    printf("hi/lo group sums: exact vs __int128\n");
}

static void run_lanes(int64_t H, int shift, float xrange, const char *tag) {
    const int ROWS = 8, COLS = 1024, G = 128, NG = COLS / G;
    int32_t *counts = malloc((size_t)ROWS * COLS * 4);
    int32_t *xq = malloc((size_t)COLS * 4);
    float *x = malloc((size_t)COLS * 4);
    double *gs = malloc((size_t)ROWS * NG * 8);
    double *ye = malloc((size_t)ROWS * 8), *y = malloc((size_t)ROWS * 8), *y2 = malloc((size_t)ROWS * 8);
    g_lcg = 4242; for (int i = 0; i < ROWS * COLS; i++) counts[i] = crand(H);
    g_rs = 0x5eed1234ull; for (int k = 0; k < COLS; k++) x[k] = frand() * xrange;
    for (int i = 0; i < ROWS * NG; i++) gs[i] = 0.001 + 0.5 * (0.5 + 0.5 * frand());
    char msg[160];

    /* Q-format activations for the exact lanes */
    cb_qstats st;
    cb_fixp_quantize(x, COLS, shift, xq, &st);
    int64_t xqm = 0; for (int k = 0; k < COLS; k++) { int64_t a = xq[k] < 0 ? -(int64_t)xq[k] : xq[k]; if (a > xqm) xqm = a; }
    fw_gemv_exact(counts, gs, ROWS, COLS, G, xq, shift, ye);

    int i64_legal = cb_fixp_check((int)H, G, xqm);
    for (int r = 0; r < ROWS; r++) y[r] = -777.25;
    int rc = fw_gemv_i64(counts, gs, ROWS, COLS, G, xq, shift, H, xqm, y);
    if (i64_legal) {
        snprintf(msg, sizeof msg, "%s: i64 lane runs inside envelope", tag);
        CHECK(rc == FW_OK, msg);
        snprintf(msg, sizeof msg, "%s: i64 lane vs exact rel L2 < 1e-12", tag);
        CHECK(rel_l2(y, ye, ROWS) < 1e-12, msg);
    } else {
        snprintf(msg, sizeof msg, "%s: i64 lane REFUSES outside envelope", tag);
        CHECK(rc == FW_ERR_ENVELOPE, msg);
        int untouched = 1; for (int r = 0; r < ROWS; r++) if (y[r] != -777.25) untouched = 0;
        CHECK(untouched, "i64 refusal writes nothing");
    }

    rc = fw_gemv_hilo(counts, gs, ROWS, COLS, G, xq, shift, H, xqm, y);
    snprintf(msg, sizeof msg, "%s: hi/lo lane runs", tag);
    CHECK(rc == FW_OK, msg);
    snprintf(msg, sizeof msg, "%s: hi/lo lane vs exact rel L2 < 1e-12", tag);
    CHECK(rel_l2(y, ye, ROWS) < 1e-12, msg);

    int64_t bmax = fw_block_max(H, xqm);
    rc = fw_gemv_blk(counts, gs, ROWS, COLS, G, xq, shift, H, xqm, 0, y);
    snprintf(msg, sizeof msg, "%s: blocked lane (auto B) runs", tag);
    CHECK(rc == FW_OK, msg);
    snprintf(msg, sizeof msg, "%s: blocked lane vs exact rel L2 < 1e-9 (tolerance class, not bit-exact)", tag);
    CHECK(rel_l2(y, ye, ROWS) < 1e-9, msg);
    rc = fw_gemv_blk(counts, gs, ROWS, COLS, G, xq, shift, H, xqm, 0, y2);
    CHECK(rc == FW_OK && memcmp(y, y2, (size_t)ROWS * 8) == 0, "blocked lane deterministic: two runs bit-identical");
    if (bmax >= 1 && bmax < G) {
        rc = fw_gemv_blk(counts, gs, ROWS, COLS, G, xq, shift, H, xqm, (int)bmax + 1, y);
        snprintf(msg, sizeof msg, "%s: blocked lane refuses B > block max", tag);
        CHECK(rc == FW_ERR_ENVELOPE, msg);
    }

    /* Lane R: capped quantizer + envelope at the cap */
    int64_t cap = (int64_t)INT64_MAX / ((int64_t)G * H);
    if (cap > INT32_MAX) cap = INT32_MAX;
    int rshift = 30;
    while (rshift > 0 && (double)st.max_abs * ldexp(1.0, rshift) > (double)cap) rshift--;
    int32_t *xqr = malloc((size_t)COLS * 4);
    cb_qstats rst;
    fw_quantize_capped(x, COLS, rshift, cap, xqr, &rst);
    double *yer = malloc((size_t)ROWS * 8);
    fw_gemv_exact(counts, gs, ROWS, COLS, G, xqr, rshift, yer);
    rc = fw_gemv_red(counts, gs, ROWS, COLS, G, xqr, rshift, H, cap, y);
    snprintf(msg, sizeof msg, "%s: lane R runs at cap %lld, shift %d (vs %d)", tag, (long long)cap, rshift, shift);
    CHECK(rc == FW_OK, msg);
    snprintf(msg, sizeof msg, "%s: lane R vs its own exact reference rel L2 < 1e-12", tag);
    CHECK(rel_l2(y, yer, ROWS) < 1e-12, msg);
    printf("%s: H=%lld shift=%d xqm=%lld | laneR shift=%d cap=%lld clips=%d | blk bmax=%lld\n",
           tag, (long long)H, shift, (long long)xqm, rshift, (long long)cap, rst.saturated, (long long)bmax);
    free(counts); free(xq); free(x); free(gs); free(ye); free(y); free(y2); free(xqr); free(yer);
}

static void test_capped_quantizer(void) {
    float x[8] = {0.5f, -0.5f, 200.f, -200.f, 8.0f, -8.0f, 0.0f, 1e30f};
    int32_t xq[8]; cb_qstats st;
    int rc = fw_quantize_capped(x, 8, 24, 144115188LL, xq, &st);
    CHECK(rc == FW_OK, "capped quantizer runs");
    /* |x|*2^24 > cap for +200, -200 (3.36e9) and 1e30: exactly 3 clips; 8.0 -> 134217728 < cap passes */
    CHECK(st.saturated == 3, "capped quantizer counts exactly the clips");
    CHECK(xq[2] == 144115188 && xq[3] == -144115188, "clipped values sit exactly at the cap");
    CHECK(xq[4] == 134217728, "in-range value passes through exactly");
    CHECK(st.nonfinite == 0, "no non-finite in this vector");
    float xn[3] = {NAN, INFINITY, 1.0f};
    rc = fw_quantize_capped(xn, 3, 24, 144115188LL, xq, &st);
    CHECK(rc == FW_OK && st.nonfinite == 2 && xq[0] == 0 && xq[1] == 0, "non-finite written 0 and counted");
    printf("capped quantizer: clip counting exact\n");
}

int main(void) {
    test_envelopes();
    test_group_hilo();
    test_capped_quantizer();
    run_lanes(9999, 24, 120.f, "UDEC16-class");
    run_lanes(500000000LL, 24, 120.f, "UDEC32-class wide-range");
    run_lanes(500000000LL, 24, 8.f, "UDEC32-class narrow-range");
    printf("f_wide_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
