/* test_u8.c - the U8 kernel Little Nemo shares with the Glimmer engine (nn_u8.c).
 * Synthetic matrices at Nemotron-Nano-9B-v2's real widths, no checkpoint needed. Checks: a hand-worked
 * value; the AVX2 and portable kernels give identical bits; any split of the rows (as threads would make)
 * gives identical bits; the zero padding of the 15680-wide MLP down projection changes nothing, checked against
 * an independent scalar reference that stops at column 15680; signed zeros and NaN in the activations behave
 * as the reference does; and a width that is not whole groups is refused loudly. */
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

/* half float to float, finite values only (the scales the test makes) */
static float half_to_float(uint16_t h) {
    int e = (h >> 10) & 31; uint32_t m = h & 1023u;
    if (e == 0) return (float)m / 1024.0f * (1.0f / 16384.0f) * (h & 0x8000u ? -1.0f : 1.0f);
    uint32_t u = ((uint32_t)(h & 0x8000u) << 16) | ((uint32_t)(e - 15 + 127) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
}

/* Lane 1, written out plainly and independently of the kernel: 8 lanes, each weight adds its own rounded
 * product, one fused step per group with the scale, the fixed sum of the lanes. It stops at column cols_real
 * (columns past it contribute nothing), so a padded row can be checked against the unpadded truth. */
static float ref_lane1(const uint8_t *codes, const uint16_t *scales, int cols_real, const float *x) {
    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    int ng = (cols_real + 127) / 128;
    for (int g = 0; g < ng; g++) {
        float part[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (int k = 0; k < 128; k++) {
            int col = g * 128 + k;
            if (col >= cols_real) break;
            volatile float prod = x[col] * (float)((int)codes[col] - 128);   /* rounded on its own, not fused with the add */
            part[k % 8] = part[k % 8] + prod;
        }
        float sd = half_to_float(scales[g]);
        for (int j = 0; j < 8; j++) acc[j] = fmaf(sd, part[j], acc[j]);
    }
    return ((acc[0] + acc[4]) + (acc[2] + acc[6])) + ((acc[1] + acc[5]) + (acc[3] + acc[7]));
}

static int same_bits(float a, float b) { return !memcmp(&a, &b, 4) || (isnan(a) && isnan(b)); }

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
    /* the half group, against the independent reference, with +0, -0 and (separately) NaN activations */
    {
        const int widths2[3] = { 200, 4480, 15680 };
        for (int w = 0; w < 3; w++) {
            int cols = widths2[w], cp = nemo_u8_padded_cols(cols), ng = cp / NEMO_U8_GROUP, rows2 = 6;
            uint8_t *codes = (uint8_t *)malloc((size_t)rows2 * cp); uint16_t *sc = (uint16_t *)malloc((size_t)rows2 * ng * 2);
            float *x = (float *)calloc((size_t)cp, sizeof(float)), *y = (float *)malloc(rows2 * sizeof(float)), *y1 = (float *)malloc(rows2 * sizeof(float));
            for (int r = 0; r < rows2; r++)
                for (int i = 0; i < cp; i++) codes[(size_t)r * cp + i] = i < cols ? (uint8_t)(rnd() & 255) : 128;
            for (size_t i = 0; i < (size_t)rows2 * ng; i++) sc[i] = half_of(0.001f + (float)(rnd() & 255) * 1e-5f);
            for (int i = 0; i < cols; i++) {
                x[i] = ((float)(int)(rnd() & 65535) - 32768.0f) / 8192.0f;
                if (i % 17 == 0) x[i] = 0.0f;
                if (i % 19 == 0) x[i] = -0.0f;
            }
            char what[160]; int ok_avx = 1, ok_c = 1;
            for (int pass = 0; pass < 2; pass++) {
                if (pass == 1) { x[cols / 2] = NAN; }   /* a NaN at a real column must reach the row, as in the reference */
                nemo_linear_u8_rows(0, codes, sc, cp, x, y, 0, rows2);
                if (nemo_u8_have_avx2()) nemo_linear_u8_rows(1, codes, sc, cp, x, y1, 0, rows2);
                for (int r = 0; r < rows2; r++) {
                    float want = ref_lane1(codes + (size_t)r * cp, sc + (size_t)r * ng, cols, x);
                    if (!same_bits(y[r], want)) ok_c = 0;
                    if (nemo_u8_have_avx2() && !same_bits(y1[r], want)) ok_avx = 0;
                }
            }
            snprintf(what, sizeof what, "width %5d: portable kernel matches the scalar reference (incl. +-0 and NaN activations)", cols);
            CHECK(ok_c, what);
            if (nemo_u8_have_avx2()) { snprintf(what, sizeof what, "width %5d: AVX2 kernel matches the scalar reference (incl. +-0 and NaN activations)", cols); CHECK(ok_avx, what); }
            if (cols != cp) {   /* the pad must stay +0: a NaN there poisons the row (so the caller keeps it zero) */
                x[cols / 2] = 1.0f; x[cp - 1] = NAN;
                nemo_linear_u8_rows(0, codes, sc, cp, x, y, 0, 1);
                snprintf(what, sizeof what, "width %5d: a NaN in the padded part of x reaches the row (the caller must keep it +0)", cols);
                CHECK(isnan(y[0]), what);
            }
            free(codes); free(sc); free(x); free(y); free(y1);
        }
    }
    /* a half-group cut that is not a multiple of 8 (so one lane has fewer real columns than the others) */
    {
        const int cuts[2] = { 133, 201 };   /* 128+5 and 128+73; neither cut is a multiple of 8 */
        for (int w = 0; w < 2; w++) {
            int cols = cuts[w], cp = nemo_u8_padded_cols(cols), ng = cp / NEMO_U8_GROUP, rows2 = 6;
            uint8_t *codes = (uint8_t *)malloc((size_t)rows2 * cp); uint16_t *sc = (uint16_t *)malloc((size_t)rows2 * ng * 2);
            float *x = (float *)calloc((size_t)cp, sizeof(float)), *y = (float *)malloc(rows2 * sizeof(float)), *y1 = (float *)malloc(rows2 * sizeof(float));
            for (int r = 0; r < rows2; r++)
                for (int i = 0; i < cp; i++) codes[(size_t)r * cp + i] = i < cols ? (uint8_t)(rnd() & 255) : 128;
            for (size_t i = 0; i < (size_t)rows2 * ng; i++) sc[i] = half_of(0.001f + (float)(rnd() & 255) * 1e-5f);
            for (int i = 0; i < cols; i++) x[i] = ((float)(int)(rnd() & 65535) - 32768.0f) / 8192.0f;
            char what[160]; int ok_c = 1, ok_avx = 1;
            nemo_linear_u8_rows(0, codes, sc, cp, x, y, 0, rows2);
            if (nemo_u8_have_avx2()) nemo_linear_u8_rows(1, codes, sc, cp, x, y1, 0, rows2);
            for (int r = 0; r < rows2; r++) {
                float want = ref_lane1(codes + (size_t)r * cp, sc + (size_t)r * ng, cols, x);
                if (!same_bits(y[r], want)) ok_c = 0;
                if (nemo_u8_have_avx2() && !same_bits(y1[r], want)) ok_avx = 0;
            }
            snprintf(what, sizeof what, "width %5d (cut not a multiple of 8): portable kernel matches the scalar reference", cols);
            CHECK(ok_c, what);
            if (nemo_u8_have_avx2()) { snprintf(what, sizeof what, "width %5d (cut not a multiple of 8): AVX2 kernel matches the scalar reference", cols); CHECK(ok_avx, what); }
            free(codes); free(sc); free(x); free(y); free(y1);
        }
    }
    /* zero and subnormal scales: the row must still match the reference (zero scale zeroes that group) */
    {
        int cols = 256, ng = 2, rows2 = 4;
        uint8_t *codes = (uint8_t *)malloc((size_t)rows2 * cols); uint16_t *sc = (uint16_t *)malloc((size_t)rows2 * ng * 2);
        float *x = (float *)malloc((size_t)cols * sizeof(float)), *y = (float *)malloc(rows2 * sizeof(float)), *y1 = (float *)malloc(rows2 * sizeof(float));
        for (int r = 0; r < rows2; r++)
            for (int i = 0; i < cols; i++) codes[(size_t)r * cols + i] = (uint8_t)(rnd() & 255);
        for (int i = 0; i < cols; i++) x[i] = ((float)(int)(rnd() & 65535) - 32768.0f) / 8192.0f;
        /* row 0: both groups normal; row 1: first group scale 0; row 2: first group a subnormal, second zero;
         * row 3: both groups the smallest positive subnormal (0x0001) */
        sc[0] = half_of(0.01f); sc[1] = half_of(0.02f);
        sc[2] = 0;              sc[3] = half_of(0.02f);
        sc[4] = 0x0001;         sc[5] = 0;
        sc[6] = 0x0001;         sc[7] = 0x0001;
        int ok_c = 1, ok_avx = 1;
        nemo_linear_u8_rows(0, codes, sc, cols, x, y, 0, rows2);
        if (nemo_u8_have_avx2()) nemo_linear_u8_rows(1, codes, sc, cols, x, y1, 0, rows2);
        for (int r = 0; r < rows2; r++) {
            float want = ref_lane1(codes + (size_t)r * cols, sc + (size_t)r * ng, cols, x);
            if (!same_bits(y[r], want)) ok_c = 0;
            if (nemo_u8_have_avx2() && !same_bits(y1[r], want)) ok_avx = 0;
        }
        CHECK(ok_c, "zero and subnormal scales: portable kernel matches the scalar reference");
        if (nemo_u8_have_avx2()) CHECK(ok_avx, "zero and subnormal scales: AVX2 kernel matches the scalar reference");
        free(codes); free(sc); free(x); free(y); free(y1);
    }
    /* a width that is not whole groups is refused: NaN, never a silently short sum */
    {
        uint8_t c[200]; uint16_t s[2] = { 0x3C00, 0x3C00 }; float x[200], y[1] = { 0.0f };
        for (int i = 0; i < 200; i++) { c[i] = 129; x[i] = 1.0f; }
        nemo_linear_u8_rows(0, c, s, 200, x, y, 0, 1);
        CHECK(isnan(y[0]), "a width that is not a multiple of 128 gives NaN, not a short sum");
    }
    printf("RESULT: %s\n", fails ? "FAILURES" : "ALL PASS");
    return fails ? 1 : 0;
}