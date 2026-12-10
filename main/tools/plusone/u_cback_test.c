/* u_cback_test.c - correctness battery for u_cback.h and u_x12.h (Crew C).
 * Build (canonical):  gcc -O2 -std=gnu11 -Wall -Wextra -I. u_cback_test.c -o u_cback_test -lm
 * Build (native):     gcc -O3 -march=native -std=gnu11 -Wall -Wextra -I. u_cback_test.c -o u_cback_test_native -lm
 * Exit status 0 iff every check passes. Prints one line per battery plus a summary. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include "u_cback.h"

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...) do { if (cond) { g_pass++; } else { g_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); putchar('\n'); } } while (0)

static uint64_t g_rs;
static float frand(void) { uint64_t z = (g_rs += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; z ^= z >> 31; return (float)((z >> 11) * (1.0 / 9007199254740992.0)) * 2.f - 1.f; }
static uint64_t g_lcg = 12345;
static float wrand(void) { g_lcg = g_lcg * 6364136223846793005ull + 1442695040888963407ull; return (float)((g_lcg >> 40) & 0xffffff) / 16777216.f * 2.f - 1.f; }

static double rel_l2(const float *a, const double *b, int n) {
    double e = 0, d = 0;
    for (int i = 0; i < n; i++) { double t = (double)a[i] - b[i]; e += t * t; d += b[i] * b[i]; }
    return sqrt(e / (d > 0 ? d : 1));
}

/* ---------- 1. UDEC12 extraction: every variant against udec12_get ---------- */
static void test_x12(void) {
    const int hmax = 999;
    /* exhaustive: every code value at every position of a 128-code group */
    {
        uint8_t buf[192 + 64];
        int16_t tile[128];
        for (int pos = 0; pos < 128; pos++) {
            for (unsigned c = 0; c < 4096; c++) {
                /* place code c at pos, zero code (hmax) elsewhere. udec12_put ORs into
                 * its field, so: clear, write pos first, then the disjoint other fields. */
                memset(buf, 0, sizeof buf);
                ud_put(12, buf, pos, c);
                for (int k = 0; k < 128; k++) if (k != pos) ud_put(12, buf, k, hmax);
                x12_unpack(buf, 128, tile, hmax);
                if (tile[pos] != (int)c - hmax) { CHECK(0, "x12_unpack exhaustive pos=%d code=%u got %d", pos, c, tile[pos]); return; }
            }
        }
        CHECK(1, "x12_unpack exhaustive");
    }
    /* random streams, many lengths, all variants agree */
    static const int lens[] = {1, 2, 3, 5, 8, 13, 16, 17, 20, 31, 32, 33, 40, 64, 100, 127, 128, 129, 200, 256, 1000};
    for (unsigned li = 0; li < sizeof lens / sizeof *lens; li++) {
        int n = lens[li];
        int bytes = (12 * n + 7) / 8;
        uint8_t *buf = malloc(bytes + 64);
        int16_t *tref = malloc((size_t)n * 2), *t = malloc((size_t)n * 2);
        g_lcg = 999 + li;
        for (int i = 0; i < bytes + 64; i++) buf[i] = (uint8_t)(wrand() * 128.f + 128.f);
        for (int k = 0; k < n; k++) tref[k] = (int16_t)((int)udec12_get(buf, k) - hmax);
        x12_unpack(buf, n, t, hmax);
        CHECK(memcmp(t, tref, (size_t)n * 2) == 0, "x12_unpack n=%d", n);
        x12_unpack_auto(buf, n, t, hmax);
        CHECK(memcmp(t, tref, (size_t)n * 2) == 0, "x12_unpack_auto n=%d", n);
#ifdef __AVX2__
        if (__builtin_cpu_supports("avx2")) { x12_unpack_avx2(buf, n, t, hmax); CHECK(memcmp(t, tref, (size_t)n * 2) == 0, "x12_unpack_avx2 n=%d", n); }
#endif
#ifdef __AVX512VBMI__
        if (__builtin_cpu_supports("avx512vbmi")) { x12_unpack_avx512(buf, n, t, hmax); CHECK(memcmp(t, tref, (size_t)n * 2) == 0, "x12_unpack_avx512 n=%d", n); }
#endif
        free(buf); free(tref); free(t);
    }
    /* pair decoder against the reference accessor */
    {
        uint8_t buf[192];
        g_lcg = 4242;
        for (int i = 0; i < 192; i++) buf[i] = (uint8_t)(wrand() * 128.f + 128.f);
        int ok = 1;
        for (int j = 0; j < 64; j++) { unsigned c0, c1; x12_pair(buf, j, &c0, &c1); if (c0 != udec12_get(buf, 2 * j) || c1 != udec12_get(buf, 2 * j + 1)) ok = 0; }
        CHECK(ok, "x12_pair vs udec12_get");
    }
    /* dot-from-tile against an __int128 reference, including extremes */
    {
        int16_t tile[128]; int32_t xq[128];
        for (int k = 0; k < 128; k++) { tile[k] = (k & 1) ? -999 : 999; xq[k] = 2147483647; }
        __int128 want = 0; for (int k = 0; k < 128; k++) want += (__int128)tile[k] * xq[k];
        int64_t got = x12_dot_tile(tile, xq, 128);
        CHECK((__int128)got == want, "x12_dot_tile extremes: got %lld", (long long)got);
    }
    printf("x12 extraction battery done\n");
}

/* ---------- 2. backends against the fp64 reference ---------- */
static void test_backends_one(int bits, int cols, int rows, float xamp, const char *tag) {
    int NG = (cols + UP_G - 1) / UP_G, GB = ud_gbytes(bits);
    float *w = malloc((size_t)rows * cols * 4), *x = malloc((size_t)cols * 4);
    uint8_t *cd = malloc((size_t)rows * NG * GB); uint16_t *sc = malloc((size_t)rows * NG * 2);
    float *wb = malloc((size_t)cols * 4), *y = malloc((size_t)rows * 4);
    double *yref = malloc((size_t)rows * 8);
    int32_t *xq = malloc((size_t)cols * 4);
    g_lcg = 12345 + bits * 7 + cols;
    for (int i = 0; i < rows * cols; i++) w[i] = wrand();
    g_rs = 0x5eed1234ull + cols;
    for (int k = 0; k < cols; k++) x[k] = frand() * xamp;
    for (int r = 0; r < rows; r++) ud_quant_row(w + (size_t)r * cols, cols, bits, cd + (size_t)r * NG * GB, sc + (size_t)r * NG);
    for (int r = 0; r < rows; r++) {
        ud_decode_row(cd + (size_t)r * NG * GB, sc + (size_t)r * NG, cols, bits, wb);
        double a = 0; for (int k = 0; k < cols; k++) a += (double)wb[k] * (double)x[k];
        yref[r] = a;
    }
    cb_dense_gemv(cd, sc, rows, cols, bits, x, wb, y);
    CHECK(rel_l2(y, yref, rows) < 1e-5, "dense %s bits=%d cols=%d rel %.2e", tag, bits, cols, rel_l2(y, yref, rows));
    cb_fused_gemv(cd, sc, rows, cols, bits, x, y);
    CHECK(rel_l2(y, yref, rows) < 1e-5, "fused %s bits=%d cols=%d rel %.2e", tag, bits, cols, rel_l2(y, yref, rows));
    cb_qstats st;
    CHECK(cb_fixp_quantize(x, cols, 24, xq, &st) == CB_OK, "quantize rc");
    int64_t xqm = 0; for (int k = 0; k < cols; k++) { int64_t a = xq[k] < 0 ? -(int64_t)xq[k] : xq[k]; if (a > xqm) xqm = a; }
    float *y2 = malloc((size_t)rows * 4);
    CHECK(cb_fixp_gemv(cd, sc, rows, cols, bits, xq, 24, xqm, y) == CB_OK, "fixp rc %s bits=%d", tag, bits);
    CHECK(rel_l2(y, yref, rows) < 1e-6, "fixp %s bits=%d cols=%d rel %.2e", tag, bits, cols, rel_l2(y, yref, rows));
    CHECK(cb_fixp_gemv_auto(cd, sc, rows, cols, bits, xq, 24, xqm, y2) == CB_OK, "fixp_auto rc");
    CHECK(memcmp(y, y2, (size_t)rows * 4) == 0, "fixp auto bit-identical to scalar %s bits=%d cols=%d", tag, bits, cols);
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq")) {
        CHECK(cb_fixp_gemv_simd(cd, sc, rows, cols, bits, xq, 24, y2) == CB_OK, "fixp_simd rc");
        CHECK(memcmp(y, y2, (size_t)rows * 4) == 0, "fixp simd bit-identical to scalar %s bits=%d cols=%d", tag, bits, cols);
    }
#endif
    free(w); free(x); free(cd); free(sc); free(wb); free(y); free(y2); free(yref); free(xq);
}

static void test_backends(void) {
    static const int colset[] = {100, 127, 128, 129, 1000, 4096};
    for (int bi = 0; bi < 3; bi++) {
        int bits = bi == 0 ? 8 : bi == 1 ? 12 : 16;
        for (unsigned ci = 0; ci < sizeof colset / sizeof *colset; ci++)
            test_backends_one(bits, colset[ci], 4, 1.0f, "random");
        test_backends_one(bits, 4096, 4, 100.0f, "large-x");
    }
    /* zero-scale groups: weights so small the f16 scale underflows to zero */
    {
        int bits = 12, cols = 256, rows = 2, NG = 2, GB = ud_gbytes(bits);
        float *w = calloc((size_t)rows * cols, 4), *x = malloc((size_t)cols * 4);
        uint8_t *cd = malloc((size_t)rows * NG * GB); uint16_t *sc = malloc((size_t)rows * NG * 2);
        float *wb = malloc((size_t)cols * 4), *y = malloc((size_t)rows * 4);
        for (int i = 0; i < rows * cols; i++) w[i] = 1e-9f;
        for (int k = 0; k < cols; k++) x[k] = 1.0f;
        for (int r = 0; r < rows; r++) ud_quant_row(w + (size_t)r * cols, cols, bits, cd + (size_t)r * NG * GB, sc + (size_t)r * NG);
        cb_fused_gemv(cd, sc, rows, cols, bits, x, y);
        CHECK(y[0] == 0.f && y[1] == 0.f, "zero-scale fused gives 0 (got %g)", y[0]);
        cb_dense_gemv(cd, sc, rows, cols, bits, x, wb, y);
        CHECK(y[0] == 0.f, "zero-scale dense gives 0");
        free(w); free(x); free(cd); free(sc); free(wb); free(y);
    }
    printf("backend battery done\n");
}

/* ---------- 3. fixed-point envelope and quantization contract ---------- */
static void test_envelope(void) {
    CHECK(cb_fixp_check(9999, 128, 2147483647LL) == 1, "envelope: UDEC16 per-group Q24 full range is safe");
    CHECK(cb_fixp_check(999, 128, 2147483647LL) == 1, "envelope: UDEC12 per-group safe");
    CHECK(cb_fixp_check(99, 128, 2147483647LL) == 1, "envelope: UDEC8 per-group safe");
    CHECK(cb_fixp_check(9999, 429000, 2147483647LL) == 1, "envelope: UDEC16 whole-row boundary inside");
    CHECK(cb_fixp_check(9999, 1000000, 2147483647LL) == 0, "envelope: UDEC16 whole-row 1M cols refused");
    CHECK(cb_fixp_check(500000000, 128, 2147483647LL) == 0, "envelope: UDEC32-class hmax refused at Q24 full range");
    CHECK(cb_fixp_check(500000000, 128, 2147483647LL / 4096) == 1, "envelope: UDEC32-class hmax safe at reduced XQ");
    /* the checked GEMV refuses an absurd stated xq_absmax */
    {
        int bits = 16, cols = 128, rows = 1, NG = 1, GB = ud_gbytes(bits);
        float *w = malloc((size_t)cols * 4), *y = malloc(4);
        uint8_t *cd = malloc((size_t)NG * GB); uint16_t *sc = malloc((size_t)NG * 2);
        int32_t *xq = calloc(cols, 4);
        for (int k = 0; k < cols; k++) w[k] = 0.5f;
        ud_quant_row(w, cols, bits, cd, sc);
        CHECK(cb_fixp_gemv(cd, sc, rows, cols, bits, xq, 24, INT64_MAX, y) == CB_ERR_ENVELOPE, "checked gemv refuses absurd xq_absmax");
        CHECK(cb_fixp_gemv(cd, sc, rows, cols, 24, xq, 24, 1000, y) == CB_ERR_WIDTH, "checked gemv refuses width 24");
        free(w); free(y); free(cd); free(sc); free(xq);
    }
    /* quantization contract: saturation and non-finite handling, counted */
    {
        float x[5] = {200.f, -200.f, 1.5f, NAN, INFINITY};
        int32_t xq[5]; cb_qstats st;
        CHECK(cb_fixp_quantize(x, 5, 24, xq, &st) == CB_OK, "quantize mixed rc");
        CHECK(st.saturated == 2, "quantize saturated count = %d (want 2)", st.saturated);
        CHECK(st.nonfinite == 2, "quantize nonfinite count = %d (want 2)", st.nonfinite);
        CHECK(xq[0] == INT32_MAX && xq[1] == INT32_MIN, "quantize clamps to int32 range");
        CHECK(xq[2] == (int32_t)(1.5 * 16777216.0), "quantize exact 1.5 at Q24");
        CHECK(xq[3] == 0 && xq[4] == 0, "quantize nonfinite written as 0");
        CHECK(st.max_abs == 200.0, "quantize max_abs");
        /* rounding: worst-case error is half a Q24 step */
        float v = 0.1f; int32_t q; cb_fixp_quantize(&v, 1, 24, &q, NULL);
        double err = fabs((double)v - (double)q / 16777216.0);
        CHECK(err <= 0.5 / 16777216.0 + 1e-12, "quantize rounding bound (err %.3e)", err);
    }
    printf("envelope battery done\n");
}

int main(void) {
    test_x12();
    test_backends();
    test_envelope();
    printf("u_cback_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
