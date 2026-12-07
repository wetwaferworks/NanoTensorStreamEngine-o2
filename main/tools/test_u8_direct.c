/* test_u8_direct.c - u8d_dot (codes read in place) must equal uf_unpack_row + uf_dot
 * bit for bit (and u8d_dot4r, four rows at once, row by row), on the AVX2 and portable paths, for 1 to 8 vectors, on random rows and
 * on edge values (codes 0, 1, 128, 255; scales 0, subnormal, large; activations with
 * mixed signs and magnitudes). No pack needed.
 * Build: gcc -O3 -march=native -std=gnu11 -I . -o test_u8_direct.exe test_u8_direct.c -lm
 * Direction by JD. Implementation by Cortana. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "u8_direct.h"
static uint64_t rs = 0x243f6a8885a308d3ull;
static uint64_t rnd(void) { uint64_t z = (rs += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
static float frnd(void) { float u = (float)((rnd() >> 40) * (1.0 / 16777216.0)) * 2.f - 1.f; int e = (int)(rnd() % 24) - 12; return ldexpf(u, e); }
int main(void) {
    const int colsv[] = {128, 4096, 6656, 19968};
    int avx = uf_have_avx2(), fails = 0; long long checked = 0;
    for (int ci = 0; ci < 4; ci++) {
        int cols = colsv[ci], NG = cols / UP_G;
        uint8_t *cd = malloc(cols); uint16_t *sc = malloc(NG * 2); int8_t *q = malloc(cols); float *sd = malloc(NG * 4);
        float *xs[8]; for (int v = 0; v < 8; v++) xs[v] = malloc(cols * 4);
        for (int trial = 0; trial < 200; trial++) {
            for (int k = 0; k < cols; k++) { uint64_t r = rnd(); cd[k] = trial % 10 == 0 ? (uint8_t)((r & 3) == 0 ? 0 : (r & 3) == 1 ? 1 : (r & 3) == 2 ? 128 : 255) : (uint8_t)r; }
            for (int g = 0; g < NG; g++) { uint64_t r = rnd(); sc[g] = trial % 10 == 1 ? (uint16_t)((r & 3) == 0 ? 0x0000 : (r & 3) == 1 ? 0x0001 : (r & 3) == 2 ? 0x7bff : 0x3c00) : (uint16_t)(r & 0x3fff); }
            for (int v = 0; v < 8; v++) for (int k = 0; k < cols; k++) xs[v][k] = frnd();
            uf_unpack_row(cd, sc, cols, 8, q, sd);
            for (int nv = 1; nv <= 8; nv++) for (int pa = 0; pa <= avx; pa++) {
                float a[8], b[8];
                uf_dot(pa, q, sd, cols, (const float *const *)xs, nv, a);
                u8d_dot(pa, cd, sc, cols, (const float *const *)xs, nv, b);
                checked += nv;
                if (memcmp(a, b, nv * 4)) { if (fails < 5) printf("MISMATCH cols %d trial %d nv %d avx %d: %.9g vs %.9g\n", cols, trial, nv, pa, a[0], b[0]); fails++; }
            }
        }
        /* four rows at once, one vector: each row must equal its one-row call */
        uint8_t *cd4 = malloc((size_t)cols * 4); uint16_t *sc4 = malloc((size_t)NG * 8);
        for (int trial = 0; trial < 100; trial++) {
            for (int k = 0; k < cols * 4; k++) cd4[k] = (uint8_t)rnd();
            for (int g = 0; g < NG * 4; g++) sc4[g] = (uint16_t)(rnd() & 0x3fff);
            for (int k = 0; k < cols; k++) xs[0][k] = frnd();
            for (int pa = 0; pa <= avx; pa++) {
                float a[4], b[4];
                for (int i = 0; i < 4; i++) { uf_unpack_row(cd4 + (size_t)i * cols, sc4 + (size_t)i * NG, cols, 8, q, sd); uf_dot(pa, q, sd, cols, (const float *const *)xs, 1, a + i); }
                u8d_dot4r(pa, cd4, (size_t)cols, sc4, (size_t)NG, cols, xs[0], b);
                checked += 4;
                if (memcmp(a, b, 16)) { if (fails < 5) printf("MISMATCH 4-row cols %d trial %d avx %d\n", cols, trial, pa); fails++; }
            }
        }
        free(cd4); free(sc4);
        for (int v = 0; v < 8; v++) free(xs[v]);
        free(cd); free(sc); free(q); free(sd);
    }
    printf("test_u8_direct: %lld outputs compared (avx2 %s), %d mismatching calls: %s\n", checked, avx ? "and portable" : "unavailable, portable only", fails, fails ? "FAIL" : "PASS");
    return fails != 0;
}