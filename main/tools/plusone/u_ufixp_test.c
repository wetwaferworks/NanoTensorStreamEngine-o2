/* u_ufixp_test.c - battery for the uniform fixed-point lane (u_ufixp.h).
 * Crew N research battery, to Crew C's bar for cb_fixp:
 *   - envelope derivation points accepted, constructed violations refused;
 *   - checked entry refuses outside the envelope and writes NOTHING;
 *   - invalid widths refused by name (return code);
 *   - outputs match an fp64 reference over up_decode_row within the lane's
 *     class (rel L2 <= 1e-6 at Q24: activation quantization is the only error);
 *   - the U12 tile path is memcmp-identical to a generic up_get fixed-point
 *     implementation written independently in this file;
 *   - row-partition invariance (the thread bit-identity claim reduces to it:
 *     rows are independent and per-row sums are exact integers);
 *   - zero rows and underflowed (zero-scale) groups decode to exact zeros.
 * Exit 0 iff every check passes. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "u_pack.h"
#include "u_cback.h"   /* cb_fixp_quantize: format-agnostic activation quantization */
#include "u_ufixp.h"

static int fails = 0, checks = 0;
#define CK(cond) do { checks++; if (!(cond)) { fails++; printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)

/* deterministic rng (splitmix64) */
static uint64_t rs_ = 88172645463325252ull;
static uint64_t rnd64(void) { uint64_t z = (rs_ += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
static double rnd01(void) { return (double)(rnd64() >> 11) * (1.0 / 9007199254740992.0); }
static double gauss(void) { double u1 = rnd01() + 1e-12, u2 = rnd01(); return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2); }

/* fp64 reference GEMV over the decoded weights */
static void ref_gemv(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
                     const float *x, double *y) {
    int NG = (cols + UP_G - 1) / UP_G, GB = up_gbytes(bits);
    float *dec = (float *)malloc((size_t)cols * sizeof(float));
    for (int r = 0; r < rows; r++) {
        up_decode_row(codes + (size_t)r * NG * GB, scales + (size_t)r * NG, cols, bits, dec);
        double a = 0; for (int k = 0; k < cols; k++) a += (double)dec[k] * (double)x[k];
        y[r] = a;
    }
    free(dec);
}
static double rel_l2(const float *a, const double *b, int n) {
    double num = 0, den = 0; for (int i = 0; i < n; i++) { double d = (double)a[i] - b[i]; num += d * d; den += b[i] * b[i]; }
    return den > 0 ? sqrt(num / den) : sqrt(num);
}

/* test-local generic fixed-point GEMV: per-code up_get extraction, same fold.
 * Exists to prove the lane's U12 tile path computes identical integers. */
static void generic_fixp(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
                         const int32_t *xq, int shift, float *y) {
    int NG = (cols + UP_G - 1) / UP_G, GB = up_gbytes(bits), off = up_off(bits);
    double inv = ldexp(1.0, -shift);
    for (int r = 0; r < rows; r++) {
        double acc = 0;
        for (int g = 0; g < NG; g++) {
            const uint8_t *gp = codes + (size_t)r * NG * GB + (size_t)g * GB;
            int n = g * UP_G + UP_G <= cols ? UP_G : cols - g * UP_G;
            int64_t ia = 0;
            for (int k = 0; k < n; k++) ia += (int64_t)((int)up_get(bits, gp, k) - off) * (int64_t)xq[(size_t)g * UP_G + k];
            acc += (double)ia * (scales[(size_t)r * NG + g] ? (double)up_h2f(scales[(size_t)r * NG + g]) : 0.0) * inv;
        }
        y[r] = (float)acc;
    }
}

static void run_case(int bits, int rows, int cols, double wscale, int shift) {
    int NG = (cols + UP_G - 1) / UP_G, GB = up_gbytes(bits);
    float *w = (float *)malloc((size_t)rows * cols * sizeof(float));
    float *x = (float *)malloc((size_t)cols * sizeof(float));
    uint8_t *codes = (uint8_t *)malloc((size_t)rows * NG * GB);
    uint16_t *scales = (uint16_t *)malloc((size_t)rows * NG * 2);
    int32_t *xq = (int32_t *)malloc((size_t)cols * sizeof(int32_t));
    float *y = (float *)malloc((size_t)rows * sizeof(float));
    float *yg = (float *)malloc((size_t)rows * sizeof(float));
    double *yr = (double *)malloc((size_t)rows * sizeof(double));
    for (int i = 0; i < rows * cols; i++) w[i] = (float)(gauss() * wscale);
    for (int i = 0; i < cols; i++) x[i] = (float)gauss();
    for (int r = 0; r < rows; r++) { CK(up_row_ok(w + (size_t)r * cols, cols)); up_quant_row(w + (size_t)r * cols, cols, bits, codes + (size_t)r * NG * GB, scales + (size_t)r * NG); }
    cb_qstats st; CK(cb_fixp_quantize(x, cols, shift, xq, &st) == CB_OK); CK(st.saturated == 0); CK(st.nonfinite == 0);
    int64_t xqmax = 0; for (int i = 0; i < cols; i++) { int64_t a = xq[i] < 0 ? -(int64_t)xq[i] : xq[i]; if (a > xqmax) xqmax = a; }
    CK(uf_fixp_gemv(codes, scales, rows, cols, bits, xq, shift, xqmax, y) == UF_OK);
    ref_gemv(codes, scales, rows, cols, bits, x, yr);
    double e = rel_l2(y, yr, rows);
    if (e > 1e-6) printf("  case bits=%d rows=%d cols=%d shift=%d rel_l2=%.3g\n", bits, rows, cols, shift, e);
    CK(e <= 1e-6);
    generic_fixp(codes, scales, rows, cols, bits, xq, shift, yg);
    CK(memcmp(y, yg, (size_t)rows * sizeof(float)) == 0);
    /* row-partition invariance: two half calls == one whole call, bit for bit */
    if (rows >= 2) {
        int h = rows / 2;
        float *yp = (float *)malloc((size_t)rows * sizeof(float));
        CK(uf_fixp_gemv(codes, scales, h, cols, bits, xq, shift, xqmax, yp) == UF_OK);
        CK(uf_fixp_gemv(codes + (size_t)h * NG * GB, scales + (size_t)h * NG, rows - h, cols, bits, xq, shift, xqmax, yp + h) == UF_OK);
        CK(memcmp(y, yp, (size_t)rows * sizeof(float)) == 0);
        free(yp);
    }
    free(w); free(x); free(codes); free(scales); free(xq); free(y); free(yg); free(yr);
}

int main(void) {
    /* ---- envelope derivation points ---- */
    CK(uf_fixp_check(2047, 128, (int64_t)INT32_MAX) == 1);          /* U12 per-group Q24 full range: 5.63e14 */
    CK(uf_fixp_check(32767, 128, (int64_t)INT32_MAX) == 1);         /* U16 per-group Q24 full range: 9.01e15 */
    CK(uf_fixp_check(32767, 1000000, (int64_t)INT32_MAX) == 0);     /* constructed violation */
    CK(uf_fixp_check(1, 1, INT64_MAX) == 1);                        /* exact boundary is legal */
    CK(uf_fixp_check(1, 2, INT64_MAX) == 0);                        /* one past refuses */
    CK(uf_fixp_check(9999, 128, (int64_t)INT32_MAX) == 1);          /* UDEC16-class point, for the record */

    /* ---- checked entry: refusal writes nothing; width refused ---- */
    {
        int rows = 2, cols = 256, bits = 16, NG = 2, GB = up_gbytes(16);
        uint8_t *codes = (uint8_t *)calloc((size_t)rows * NG * GB, 1);
        uint16_t *scales = (uint16_t *)malloc((size_t)rows * NG * 2);
        int32_t *xq = (int32_t *)calloc(cols, sizeof(int32_t));
        float y[2]; y[0] = 12345.0f; y[1] = -6789.0f;
        for (int i = 0; i < rows * NG; i++) scales[i] = 0x3c00; /* 1.0 */
        CK(uf_fixp_gemv(codes, scales, rows, cols, bits, xq, 24, INT64_MAX, y) == UF_ERR_ENVELOPE);
        CK(y[0] == 12345.0f && y[1] == -6789.0f);                   /* untouched */
        CK(uf_fixp_gemv(codes, scales, rows, cols, 10, xq, 24, 1000, y) == UF_ERR_WIDTH);
        CK(uf_fixp_gemv_raw(codes, scales, rows, cols, 10, xq, 24, y) == UF_ERR_WIDTH);
        CK(uf_fixp_gemv(NULL, scales, rows, cols, bits, xq, 24, 1000, y) == UF_ERR_ARG);
        free(codes); free(scales); free(xq);
    }

    /* ---- correctness across widths and shapes ---- */
    run_case(12, 4, 128, 1.0, 24);      /* exactly one group */
    run_case(12, 4, 401, 1.0, 24);      /* short last group */
    run_case(12, 8, 4096, 1.0, 24);
    run_case(12, 8, 4096, 1.0, 20);     /* wide-activation shift */
    run_case(16, 4, 128, 1.0, 24);
    run_case(16, 4, 401, 1.0, 24);
    run_case(16, 8, 4096, 1.0, 24);
    run_case(16, 8, 4096, 0.01, 24);    /* small-magnitude weights */
    run_case(8, 4, 1024, 1.0, 24);      /* generic path width */

    /* ---- zero row and underflowed group decode to exact zeros ---- */
    {
        int rows = 2, cols = 256, bits = 12, NG = 2, GB = up_gbytes(12);
        float *w = (float *)calloc((size_t)rows * cols, sizeof(float));
        float *x = (float *)malloc((size_t)cols * sizeof(float));
        uint8_t *codes = (uint8_t *)malloc((size_t)rows * NG * GB);
        uint16_t *scales = (uint16_t *)malloc((size_t)rows * NG * 2);
        int32_t *xq = (int32_t *)malloc((size_t)cols * sizeof(int32_t));
        float y[2] = { 1.f, 1.f };
        for (int i = 0; i < cols; i++) x[i] = (float)gauss();
        for (int i = 0; i < cols; i++) w[cols + i] = 1e-30f;   /* row 1: scale underflows f16 to 0 */
        for (int r = 0; r < rows; r++) up_quant_row(w + (size_t)r * cols, cols, bits, codes + (size_t)r * NG * GB, scales + (size_t)r * NG);
        CK(scales[NG] == 0);                                    /* row 1 group 0 stored scale 0 */
        cb_fixp_quantize(x, cols, 24, xq, NULL);
        CK(uf_fixp_gemv(codes, scales, rows, cols, bits, xq, 24, (int64_t)INT32_MAX, y) == UF_OK);
        CK(y[0] == 0.0f && y[1] == 0.0f);
        free(w); free(x); free(codes); free(scales); free(xq);
    }

    printf("u_ufixp_test: %d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
