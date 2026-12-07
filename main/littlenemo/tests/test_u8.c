/* test_u8.c - the U8 kernel Little Nemo shares with the Glimmer engine (nn_u8.c).
 * Synthetic matrices at Nemotron-Nano-9B-v2's real widths, no checkpoint needed. Checks: a hand-worked
 * value; the AVX2 and portable kernels give identical bits; any split of the rows (as threads would make)
 * gives identical bits; the zero padding of the 15680-wide MLP down projection changes nothing. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/nn_u8.h"

static int fails = 0;
#define CHECK(c, what) do { int ok_ = (c); printf("%s %s\n", ok_ ? "ok  " : "FAIL", what); if (!ok_) fails++; } while (0)

static uint32_t rng = 777u;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }
static uint16_t half_of(float f) {   /* a finite half float from a small positive value */
    uint32_t u; memcpy(&u, &f, 4);
    int e = (int)((u >> 23) & 255) - 127 + 15;
    return (uint16_t)((e << 10) | ((u >> 13) & 1023));
}

int main(void) {
    /* 1: x = 1 everywhere, level +1 (code 129), scale 1.0: the row sum is the width */
    {
        int cols = 256; uint8_t c[256]; uint16_t s[2] = { 0x3C00, 0x3C00 }; float x[256], y[1];
        for (int i = 0; i < cols; i++) { c[i] = 129; x[i] = 1.0f; }
        nemo_linear_u8_rows(0, c, s, cols, x, y, 0, 1);
        CHECK(y[0] == 256.0f, "hand-worked value (256 weights of +1, scale 1) is 256");
    }
    const int widths[4] = { 4480, 5120, 10240, 15680 };   /* hidden, attention out, Mamba out, MLP mid */
    const int rows = 37;                                   /* odd on purpose: not a multiple of 4 */
    for (int w = 0; w < 4; w++) {
        int cols = widths[w], cp = nemo_u8_padded_cols(cols), ng = cp / NEMO_U8_GROUP;
        uint8_t *codes = (uint8_t *)malloc((size_t)rows * cp); uint16_t *sc = (uint16_t *)malloc((size_t)rows * ng * 2);
        float *x = (float *)calloc((size_t)cp, sizeof(float)), *ya = (float *)malloc(rows * sizeof(float)), *yb = (float *)malloc(rows * sizeof(float)), *yc = (float *)malloc(rows * sizeof(float));
        for (int r = 0; r < rows; r++)
            for (int i = 0; i < cp; i++) codes[(size_t)r * cp + i] = i < cols ? (uint8_t)(rnd() & 255) : 128;   /* padding: level 0 */
        for (size_t i = 0; i < (size_t)rows * ng; i++) sc[i] = half_of(0.001f + (float)(rnd() & 255) * 1e-5f);
        for (int i = 0; i < cols; i++) x[i] = ((float)(int)(rnd() & 65535) - 32768.0f) / 8192.0f;   /* padding stays 0 */
        char what[160];
        nemo_linear_u8_rows(0, codes, sc, cp, x, ya, 0, rows);
        if (nemo_u8_have_avx2()) {
            nemo_linear_u8_rows(1, codes, sc, cp, x, yb, 0, rows);
            snprintf(what, sizeof what, "width %5d: AVX2 and portable kernels give identical bits", cols);
            CHECK(!memcmp(ya, yb, rows * sizeof(float)), what);
        } else printf("skip AVX2 comparison on this CPU (width %d)\n", cols);
        /* row splits as 1, 3 and 8 threads would make */
        int ok = 1;
        const int splits[3] = { 1, 3, 8 };
        for (int si = 0; si < 3; si++) {
            int nt = splits[si];
            memset(yc, 0, rows * sizeof(float));
            for (int t = 0; t < nt; t++) nemo_linear_u8_rows(nemo_u8_have_avx2(), codes, sc, cp, x, yc, rows * t / nt, rows * (t + 1) / nt);
            if (memcmp(ya, yc, rows * sizeof(float))) ok = 0;
        }
        snprintf(what, sizeof what, "width %5d: rows split across 1, 3 and 8 threads give identical bits", cols);
        CHECK(ok, what);
        /* padding: the same row evaluated with one more all-zero group must not change */
        if (cp != cols) {
            int cp2 = cp + NEMO_U8_GROUP, ng2 = cp2 / NEMO_U8_GROUP;
            uint8_t *c2 = (uint8_t *)malloc((size_t)rows * cp2); uint16_t *s2 = (uint16_t *)malloc((size_t)rows * ng2 * 2); float *x2 = (float *)calloc((size_t)cp2, sizeof(float));
            for (int r = 0; r < rows; r++) {
                memcpy(c2 + (size_t)r * cp2, codes + (size_t)r * cp, cp); memset(c2 + (size_t)r * cp2 + cp, 128, NEMO_U8_GROUP);
                memcpy(s2 + (size_t)r * ng2, sc + (size_t)r * ng, (size_t)ng * 2); s2[(size_t)r * ng2 + ng] = half_of(0.003f);
            }
            memcpy(x2, x, cp * sizeof(float));
            nemo_linear_u8_rows(0, c2, s2, cp2, x2, yc, 0, rows);
            snprintf(what, sizeof what, "width %5d: an extra all-zero group changes nothing (padding is exact)", cols);
            CHECK(!memcmp(ya, yc, rows * sizeof(float)), what);
            free(c2); free(s2); free(x2);
        }
        free(codes); free(sc); free(x); free(ya); free(yb); free(yc);
    }
    printf("RESULT: %s\n", fails ? "FAILURES" : "ALL PASS");
    return fails ? 1 : 0;
}