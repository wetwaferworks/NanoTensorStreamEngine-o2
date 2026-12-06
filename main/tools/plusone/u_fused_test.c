/* u_fused_test.c - checks plusone/u_fused.h against the original decode path.
 *   1. the AVX2 kernel and the portable C kernel give the same bits;
 *   2. a vector gives the same bits whether it is dotted alone or in a batch;
 *   3. the fused result matches decode-then-dot to float rounding.
 * Random rows in U4, U6 and U8, 6656 and 19968 columns. Exit 0 on pass. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "u_fused.h"

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static float frand(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (float)((rs >> 11) * (1.0 / 9007199254740992.0)) * 2.f - 1.f; }

int main(void) {
    int fails = 0, avx = uf_have_avx2();
    const int bits[3] = {4, 6, 8}, colsv[2] = {6656, 19968};
    for (int bi = 0; bi < 3; bi++) for (int ci = 0; ci < 2; ci++) {
        int b = bits[bi], cols = colsv[ci], ng = cols / UP_G, NV = 7;
        float *w = malloc(cols * 4), *dec = malloc(cols * 4); uint8_t *codes = calloc((size_t)ng * up_gbytes(b), 1); uint16_t *sc = malloc(ng * 2);
        float *xs_m[7]; for (int v = 0; v < NV; v++) { xs_m[v] = malloc(cols * 4); for (int k = 0; k < cols; k++) xs_m[v][k] = frand(); }
        double worst = 0;
        for (int rep = 0; rep < 20; rep++) {
            for (int k = 0; k < cols; k++) w[k] = frand() * 0.05f;
            memset(codes, 0, (size_t)ng * up_gbytes(b));
            up_quant_row(w, cols, b, codes, sc);
            up_decode_row(codes, sc, cols, b, dec);
            int8_t *q = malloc(cols); float *sd = malloc(ng * 4); uf_unpack_row(codes, sc, cols, b, q, sd);
            for (int k = 0; k < cols; k++) if ((float)q[k] * sd[k / UP_G] != dec[k]) { fails++; printf("unpack mismatch b%d k%d\n", b, k); break; }
            float oc[7], oa[7], one;
            const float *const *xs = (const float *const *)xs_m;
            uf_dot(0, q, sd, cols, xs, NV, oc);
            uf_dot(avx, q, sd, cols, xs, NV, oa);
            for (int v = 0; v < NV; v++) {
                if (memcmp(&oc[v], &oa[v], 4)) { fails++; printf("C vs AVX2 differ b%d cols%d v%d: %.9g %.9g\n", b, cols, v, oc[v], oa[v]); }
                uf_dot(avx, q, sd, cols, xs + v, 1, &one);
                if (memcmp(&one, &oa[v], 4)) { fails++; printf("alone vs batch differ b%d v%d\n", b, v); }
                double ref = 0, mag = 0; for (int k = 0; k < cols; k++) { ref += (double)dec[k] * xs_m[v][k]; mag += fabs((double)dec[k] * xs_m[v][k]); }
                double rel = fabs(oa[v] - ref) / (mag > 0 ? mag : 1); if (rel > worst) worst = rel;
            }
            free(q); free(sd);
        }
        if (worst > 1e-6) { fails++; }
        printf("U%d cols %5d: C == AVX2 %s, batch == alone, worst error vs exact dot %.2e of sum|terms| %s\n", b, cols, avx ? "checked" : "(no AVX2 here)", worst, worst > 1e-6 ? "FAIL" : "ok");
        for (int v = 0; v < NV; v++) free(xs_m[v]);
        free(w); free(dec); free(codes); free(sc);
    }
    printf("%s\n", fails ? "u_fused_test: FAIL" : "u_fused_test: all passed");
    return fails != 0;
}
