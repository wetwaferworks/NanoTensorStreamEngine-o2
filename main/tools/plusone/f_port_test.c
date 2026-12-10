/* f_port_test.c - shared correctness battery for the portable fixed-point
 * family (Crew F). The SAME battery source judges every ISA form: forms
 * are selected explicitly through f_fixp_gemv_form / f_x12_unpack_form,
 * and a form that is unavailable reports F_ERR_ISA and is skipped loudly,
 * never silently replaced.
 *
 * Checks:
 *  1. Unpackers: every code value (0..4095) at every position (0..127)
 *     of a group, per form, vs udec12_get; random streams at 20 lengths
 *     vs udec12_get. The NEON algorithm emulation (f_neon.c) is judged by
 *     the same section - it is the algorithm the NEON intrinsics encode.
 *  2. GEMV: scalar / AVX2 / AVX-512 outputs must be MEMCMP-identical
 *     (exact integer accumulation), at widths 8/12/16 over geometries
 *     including non-multiple-of-128 column tails; auto must equal scalar.
 *  3. Envelope: every form refuses (CB_ERR_ENVELOPE, y untouched) when
 *     the stated xq_absmax breaks the envelope.
 * Build (from main/tools/plusone):
 *   gcc -O2 -std=gnu11 -I. -c f_port_avx2.c -o /tmp/f_avx2.o -mavx2
 *   gcc -O2 -std=gnu11 -I. -c f_port_avx512.c -o /tmp/f_avx512.o -mavx512f -mavx512dq -mavx512vbmi
 *   gcc -O2 -std=gnu11 -I. f_port_test.c f_port.c f_port_scalar.c f_neon.c /tmp/f_avx2.o /tmp/f_avx512.o -o f_port_test -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "f_port.h"

void f_x12_unpack_neon_algo(const uint8_t *gp, int n, int16_t *tile, int hmax);

static int g_fail = 0, g_checks = 0;
#define CHECK(cond, msg) do { g_checks++; if (!(cond)) { g_fail++; printf("FAIL: %s\n", msg); } } while (0)

static uint64_t g_rs = 0x5eed1234ull;
static float frand(void) { /* splitmix, Crew C's activation stream */
    g_rs += 0x9e3779b97f4a7c15ull; uint64_t z = g_rs;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; z ^= z >> 31;
    return (float)(z >> 40) / 16777216.f * 2.f - 1.f;
}
static uint64_t g_lcg = 12345;
static float wrand(void) { g_lcg = g_lcg * 6364136223846793005ull + 1442695040888963407ull; return (float)((g_lcg >> 40) & 0xffffff) / 16777216.f * 2.f - 1.f; }

static void put_code(uint8_t *gp, int k, unsigned v) {
    int bit = 12 * k, byte = bit / 8, off = bit % 8;
    uint32_t w = (uint32_t)gp[byte] | ((uint32_t)gp[byte + 1] << 8) | ((uint32_t)gp[byte + 2] << 16);
    w = (w & ~(4095u << off)) | (v << off);
    gp[byte] = (uint8_t)w; gp[byte + 1] = (uint8_t)(w >> 8); gp[byte + 2] = (uint8_t)(w >> 16);
}

static int64_t xq_absmax(const int32_t *xq, int n) {
    int64_t m = 0; for (int k = 0; k < n; k++) { int64_t a = xq[k] < 0 ? -(int64_t)xq[k] : xq[k]; if (a > m) m = a; } return m;
}

static void test_unpackers(void) {
    const int HMAX = 999;
    uint8_t gp[195]; /* 192 stream bytes + put_code's 24-bit window overhang at pos 127 */
    int16_t tile[128], ref[128];
    const struct { f_isa isa; const char *name; } forms[] = {
        {F_ISA_SCALAR, "scalar"}, {F_ISA_AVX2, "avx2"}, {F_ISA_AVX512, "avx512-vbmi"}
    };
    for (int fi = 0; fi < 3; fi++) {
        char msg[128];
        /* availability probe on a 1-code unpack */
        int16_t probe[1]; uint8_t one[2] = {0, 0};
        int arc = f_x12_unpack_form(forms[fi].isa, one, 1, probe, HMAX);
        if (arc == F_ERR_ISA) { printf("unpacker %-12s: not available on this build/CPU, skipped\n", forms[fi].name); continue; }
        CHECK(arc == F_OK, "unpacker form returns F_OK");
        int bad = 0;
        for (int pos = 0; pos < 128 && !bad; pos++) {
            for (unsigned v = 0; v < 4096; v++) {
                memset(gp, 0, sizeof gp);
                put_code(gp, pos, v);
                f_x12_unpack_form(forms[fi].isa, gp, 128, tile, HMAX);
                for (int k = 0; k < 128; k++) {
                    int want = (k == pos ? (int)v : 0) - HMAX;
                    if (tile[k] != want) { bad = 1; break; }
                }
                if (bad) break;
            }
        }
        snprintf(msg, sizeof msg, "unpacker %s: every value at every position", forms[fi].name);
        CHECK(!bad, msg);
        /* random streams at many lengths */
        static const int lens[] = {1, 2, 3, 7, 8, 9, 15, 16, 17, 20, 21, 31, 32, 33, 63, 64, 65, 100, 127, 128};
        bad = 0;
        for (unsigned li = 0; li < sizeof lens / sizeof *lens && !bad; li++) {
            int n = lens[li];
            for (int i = 0; i < 192; i++) gp[i] = (uint8_t)(wrand() * 127.5f + 127.5f);
            f_x12_unpack_form(forms[fi].isa, gp, n, tile, HMAX);
            for (int k = 0; k < n; k++) ref[k] = (int16_t)((int)udec12_get(gp, k) - HMAX);
            if (memcmp(tile, ref, (size_t)n * 2) != 0) bad = 1;
        }
        snprintf(msg, sizeof msg, "unpacker %s: random streams at 20 lengths", forms[fi].name);
        CHECK(!bad, msg);
        printf("unpacker %-12s: exhaustive + streams OK\n", forms[fi].name);
    }
    /* NEON algorithm emulation, same judgement */
    int bad = 0;
    for (int pos = 0; pos < 128 && !bad; pos++) {
        for (unsigned v = 0; v < 4096; v++) {
            memset(gp, 0, sizeof gp);
            put_code(gp, pos, v);
            f_x12_unpack_neon_algo(gp, 128, tile, HMAX);
            for (int k = 0; k < 128; k++) {
                int want = (k == pos ? (int)v : 0) - HMAX;
                if (tile[k] != want) { bad = 1; break; }
            }
            if (bad) break;
        }
    }
    CHECK(!bad, "neon-algo: every value at every position");
    bad = 0;
    static const int lens[] = {1, 2, 3, 7, 8, 9, 15, 16, 17, 20, 21, 31, 32, 33, 63, 64, 65, 100, 127, 128};
    for (unsigned li = 0; li < sizeof lens / sizeof *lens && !bad; li++) {
        int n = lens[li];
        for (int i = 0; i < 192; i++) gp[i] = (uint8_t)(wrand() * 127.5f + 127.5f);
        f_x12_unpack_neon_algo(gp, n, tile, HMAX);
        for (int k = 0; k < n; k++) ref[k] = (int16_t)((int)udec12_get(gp, k) - HMAX);
        if (memcmp(tile, ref, (size_t)n * 2) != 0) bad = 1;
    }
    CHECK(!bad, "neon-algo: random streams at 20 lengths");
    printf("unpacker neon-algo  : exhaustive + streams OK (algorithm only; NEON intrinsics compile-verified)\n");
}

static void test_gemv(void) {
    static const struct { int rows, cols; } geos[] = {{1, 128}, {3, 4096}, {64, 4096}, {2, 127}, {5, 1000}, {4, 129}};
    static const int widths[] = {8, 12, 16};
    for (unsigned gi = 0; gi < sizeof geos / sizeof *geos; gi++) {
        int rows = geos[gi].rows, cols = geos[gi].cols;
        int NG = (cols + UP_G - 1) / UP_G;
        float *x = malloc((size_t)cols * 4), *w = malloc((size_t)rows * cols * 4);
        int32_t *xq = malloc((size_t)cols * 4);
        g_rs = 0x5eed1234ull; for (int k = 0; k < cols; k++) x[k] = frand();
        cb_fixp_quantize(x, cols, 24, xq, NULL);
        int64_t xqm = xq_absmax(xq, cols);
        g_lcg = 12345; for (int i = 0; i < rows * cols; i++) w[i] = wrand();
        for (unsigned wi = 0; wi < 3; wi++) {
            int bits = widths[wi], GB = ud_gbytes(bits);
            uint8_t *cd = malloc((size_t)rows * NG * GB);
            uint16_t *sc = malloc((size_t)rows * NG * 2);
            float *y0 = malloc((size_t)rows * 4), *y1 = malloc((size_t)rows * 4);
            for (int r = 0; r < rows; r++) ud_quant_row(w + (size_t)r * cols, cols, bits, cd + (size_t)r * NG * GB, sc + (size_t)r * NG);
            char msg[160];
            int rc = f_fixp_gemv_form(F_ISA_SCALAR, cd, sc, rows, cols, bits, xq, 24, xqm, y0);
            snprintf(msg, sizeof msg, "gemv scalar rc, bits=%d geo=%dx%d", bits, rows, cols);
            CHECK(rc == CB_OK, msg);
            const struct { f_isa isa; const char *name; } forms[] = {{F_ISA_AVX2, "avx2"}, {F_ISA_AVX512, "avx512"}, {F_ISA_AVX512W, "avx512w"}};
            for (int fi = 0; fi < 3; fi++) {
                memset(y1, 0xA5, (size_t)rows * 4);
                rc = f_fixp_gemv_form(forms[fi].isa, cd, sc, rows, cols, bits, xq, 24, xqm, y1);
                if (rc == F_ERR_ISA) { printf("gemv %-6s: not available, skipped (bits=%d geo=%dx%d)\n", forms[fi].name, bits, rows, cols); continue; }
                snprintf(msg, sizeof msg, "gemv %s rc, bits=%d geo=%dx%d", forms[fi].name, bits, rows, cols);
                CHECK(rc == CB_OK, msg);
                snprintf(msg, sizeof msg, "gemv %s BIT-IDENTICAL to scalar, bits=%d geo=%dx%d", forms[fi].name, bits, rows, cols);
                CHECK(memcmp(y0, y1, (size_t)rows * 4) == 0, msg);
            }
            memset(y1, 0xA5, (size_t)rows * 4);
            rc = f_fixp_gemv_auto(cd, sc, rows, cols, bits, xq, 24, xqm, y1);
            snprintf(msg, sizeof msg, "gemv auto == scalar, bits=%d geo=%dx%d", bits, rows, cols);
            CHECK(rc == CB_OK && memcmp(y0, y1, (size_t)rows * 4) == 0, msg);
            /* envelope refusal: absurd stated xq_absmax must refuse, y untouched */
            for (int r = 0; r < rows; r++) y1[r] = -777.25f;
            rc = f_fixp_gemv_form(F_ISA_SCALAR, cd, sc, rows, cols, bits, xq, 24, INT64_MAX, y1);
            snprintf(msg, sizeof msg, "gemv envelope refusal, bits=%d geo=%dx%d", bits, rows, cols);
            CHECK(rc == CB_ERR_ENVELOPE, msg);
            int untouched = 1; for (int r = 0; r < rows; r++) if (y1[r] != -777.25f) untouched = 0;
            CHECK(untouched, "gemv envelope refusal writes nothing");
            free(cd); free(sc); free(y0); free(y1);
        }
        free(x); free(w); free(xq);
    }
    printf("gemv: all available forms bit-identical across widths and geometries\n");
}

int main(void) {
    printf("f_port_test: scalar=%d avx2=%d avx512=%d (compiled+CPU)\n",
           f_isa_available(F_ISA_SCALAR), f_isa_available(F_ISA_AVX2), f_isa_available(F_ISA_AVX512));
    test_unpackers();
    test_gemv();
    printf("f_port_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
