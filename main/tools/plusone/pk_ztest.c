/* pk_ztest.c - lane 6 unit tests for S9z (8-bit integer base with zero plus one half-step bit).
 * Checks: the format table is the U9 lattice; S9z and the U9 control quantize every row to the same
 * scales and the same decoded values, bit for bit (zero groups, f16-underflow groups and short
 * final groups included); block packing round-trips; the deep check refuses code 0.
 * Pure C. Direction by JD. Lane 6 implementation by Douglas, built with Grok Bot. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "pk1.h"
static unsigned long long g_s = 0x9e3779b97f4a7c15ull;
static double urand(void) { g_s ^= g_s << 13; g_s ^= g_s >> 7; g_s ^= g_s << 17; return (double)(g_s >> 11) / 9007199254740992.0; }
static float grand(void) { double a = urand(), b = urand(); if (a < 1e-300) a = 1e-300; return (float)(sqrt(-2.0 * log(a)) * cos(6.283185307179586 * b)); }
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); } } while (0)
int main(void) {
    char why[256]; pk_fmt Z, U;
    CHECK(!pk_fmt_parse(&Z, "S9z", why, sizeof why), "parse S9z: %s", why);
    CHECK(!pk_fmt_parse(&U, "U9", why, sizeof why), "parse U9: %s", why);
    CHECK(pk_fmt_parse(&Z, "S9z:1/4", why, sizeof why) != 0, "S9z with a ratio must be refused");
    pk_fmt_parse(&Z, "S9z", why, sizeof why);
    { char n[32], f[32]; pk_fmt_name(&Z, n, sizeof n); pk_fmt_file(&Z, f, sizeof f); CHECK(!strcmp(n, "S9z") && !strcmp(f, "s9z"), "name %s file %s", n, f); }
    CHECK(Z.zcode == 256 && Z.nval == 511 && Z.bbytes == 9 && Z.gbytes == 144, "zcode %d nval %d bbytes %d gbytes %d", Z.zcode, Z.nval, Z.bbytes, Z.gbytes);
    CHECK(!Z.canon[0], "code 0 must not be canonical");
    for (int c = 1; c < 512; c++) CHECK(Z.val[c] == U.val[c] && Z.val[c] == c - 256 && Z.canon[c], "code %d value %d (U9 %d)", c, Z.val[c], U.val[c]);
    /* block packing round trip */
    for (int it = 0; it < 20000; it++) { int c8[8], d8[8]; uint8_t blk[9]; for (int t = 0; t < 8; t++) c8[t] = 1 + (int)(urand() * 511); pk_put_block(&Z, blk, c8); pk_get_block(&Z, blk, d8);
        if (memcmp(c8, d8, sizeof c8)) { CHECK(0, "block round trip %d", it); break; } }
    /* rows: S9z and U9 give identical scales and decoded values */
    int colsv[4] = {4480, 300, 128, 15680}; long nd = 0, nrows = 0;
    for (int ci = 0; ci < 4; ci++) for (int r = 0; r < 64; r++) {
        int C = colsv[ci], NG = (C + PK_G - 1) / PK_G; float *w = malloc((size_t)C * 4), *a = malloc((size_t)C * 4), *b = malloc((size_t)C * 4);
        float amp = r % 8 == 7 ? 1e-9f : 0.02f;   /* every 8th row: scales that underflow f16 */
        for (int k = 0; k < C; k++) w[k] = amp * grand() * (urand() < 0.001 ? 40.f : 1.f);
        if (r % 5 == 0) for (int k = 0; k < C && k < PK_G; k++) w[k] = 0.f;   /* an all-zero group */
        if (r % 7 == 0) for (int k = 0; k < C; k++) w[k] = (float)((int)(w[k] * 4096.f)) / 4096.f;   /* coarse lattice, like deep-layer weights */
        uint8_t *cz = malloc((size_t)NG * Z.gbytes), *cu = malloc((size_t)NG * U.gbytes); uint16_t *sz = malloc((size_t)NG * 2), *su = malloc((size_t)NG * 2);
        int nzz = pk_quant_row(&Z, w, C, cz, sz), nzu = pk_quant_row(&U, w, C, cu, su);
        CHECK(nzz == nzu && !memcmp(sz, su, (size_t)NG * 2), "row %d cols %d: scales differ", r, C);
        pk_decode_row(&Z, cz, sz, C, a); pk_decode_row(&U, cu, su, C, b);
        if (memcmp(a, b, (size_t)C * 4)) { nd++; CHECK(0, "row %d cols %d: decoded values differ", r, C); }
        pk_tensor T; memset(&T, 0, sizeof T); snprintf(T.name, sizeof T.name, "t%d", r); T.rows = 1; T.cols = (uint32_t)C; T.ngr = (uint32_t)NG;
        CHECK(!pk_check_tensor(&Z, &T, cz, sz, why, sizeof why), "check refused a good row: %s", why);
        if (C > 8) { int c8[8]; int gi = 0; while (gi < NG && sz[gi] == 0) gi++;
            if (gi < NG && (gi + 1) * PK_G <= C) { pk_get_block(&Z, cz + (size_t)gi * Z.gbytes, c8); c8[0] = 0; pk_put_block(&Z, cz + (size_t)gi * Z.gbytes, c8);
                CHECK(pk_check_tensor(&Z, &T, cz, sz, why, sizeof why) != 0, "check accepted code 0"); } }
        free(w); free(a); free(b); free(cz); free(cu); free(sz); free(su); nrows++;
    }
    printf("pk_ztest: %ld rows, %ld with S9z/U9 decode differences, %d failures -> %s\n", nrows, nd, fails, fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}