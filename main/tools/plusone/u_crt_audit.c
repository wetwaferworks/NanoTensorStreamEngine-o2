/* u_crt_audit.c - audit the arithmetic of the U4 / U6 / U8 DTC lanes against an exact reference (u_crt.h).
 * AUDIT TOOL ONLY, never in the inference path. Packs are opened read-only.
 *
 * For each audited row and activation vector it computes:
 *   exact   the true value of sum_g scale_g * sum_k q_k x_k, by residues and the CRT, correctly rounded once;
 *   fp64    the harnesses' fp64 reference (decode, sum in double in k order);
 *   full    the full-table lane's order (u_dtc_sgn lane full: fp32 table x*(c-off), fp32 sum per group, acc += sd * sum);
 *   sgn     the sign-sum lane's order (u_dtc_sgn lane sgn: half table x*(2j-off) plus nibble partial sums of the low bits);
 *   int8    an int8-activation lane in the dtc_h2h style (x quantized per row to [-127, 127], int32 per group), where
 *           it also checks that the full and sign-sum orders give the same int32 sums, i.e. that on integer
 *           activations the sign-sum reordering is exact (memo question 3).
 * For the fp32 lanes it checks the observed error against the stated bound (docs/OZAKI-II-CONVERSION.md, section 4):
 *   |lane - exact| <= gamma(n) * sum |scale * q * x|,  gamma(n) = n u / (1 - n u),  u = 2^-24,
 *   n = 128 + 2 + number of groups (full), 128 + 34 + number of groups (sign-sum).
 * usage: u_crt_audit (--pack FILE.nq2 | --synthetic BITS) [--max-tensors N] [--rows R] [--vectors V] [--seed S] [--spread E]
 * Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "u_crt.h"
#ifdef _WIN32
#define FSEEK _fseeki64
#else
#define FSEEK fseeko
#endif
static uint64_t rs = 0x2545f4914f6cdd1dull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static double unif(void) { return ((rnd() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
static float gauss(void) { return (float)(sqrt(-2 * log(unif())) * cos(6.283185307179586 * unif())); }
typedef struct { long rows, refused, bound_viol_full, bound_viol_sgn, full_ne_sgn, fp64_not_cr, int_order_ne, int32_over;
                 double max_ulp_full, max_ulp_sgn, max_ulp_f64, sum_ulp_full, sum_ulp_sgn, max_ratio_full, max_ratio_sgn; int max_primes, max_bits; } aud;
static void audit_row(const uint8_t *cd, const uint16_t *sc, int C, int b, const float *x, aud *A) {
    int NG = (C + UP_G - 1) / UP_G, GB = up_gbytes(b), off = up_off(b);
    ucrt_val v; if (ucrt_dot(cd, sc, C, b, x, &v)) { A->refused++; return; }
    if (v.nprimes > A->max_primes) A->max_primes = v.nprimes; if (v.bound_bits > A->max_bits) A->max_bits = v.bound_bits;
    double y64 = 0, absum = 0; float yfull = 0.f, ysgn = 0.f;
    for (int g = 0; g < NG; g++) {
        float sd = up_h2f(sc[g]); const uint8_t *gp = cd + (size_t)g * GB; int n = g * UP_G + UP_G <= C ? UP_G : C - g * UP_G;
        float sf = 0.f, sb = 0.f, sp = 0.f;
        for (int k = 0; k < n; k++) { unsigned c = up_get(b, gp, k); float xv = x[(size_t)g * UP_G + k]; int q = (int)c - off;
            y64 += (double)(q * sd) * xv; absum += fabs((double)sd * q * xv);
            sf += xv * (float)q;                                   /* full lane: TF[k][c] = x_k * (c - off) */
            sb += xv * (float)(2 * (int)(c >> 1) - off); }         /* sign-sum lane: TB[k][c >> 1] */
        for (int b8 = 0; b8 * 8 < n; b8++) {                       /* sign-sum lane: QN nibble partial sums of the low bits */
            int nv = n - b8 * 8 < 8 ? n - b8 * 8 : 8; unsigned m = 0; for (int t = 0; t < nv; t++) m |= (up_get(b, gp, b8 * 8 + t) & 1u) << t;
            float q0 = 0.f, q1 = 0.f; size_t k0 = (size_t)g * UP_G + b8 * 8;
            for (int i = 0; i < 4; i++) if (m >> i & 1) q0 += (b8 * 8 + i < n) ? x[k0 + i] : 0.f;
            for (int i = 0; i < 4; i++) if (m >> (4 + i) & 1) q1 += (b8 * 8 + 4 + i < n) ? x[k0 + 4 + i] : 0.f;
            sp += nv > 4 ? q0 + q1 : q0; }
        yfull += sd * sf; ysgn += sd * (sb + sp);
    }
    double ex = v.zero ? 0.0 : v.d, u = ldexp(1.0, -24);
    double nf = UP_G + 2 + NG, ns = UP_G + 34 + NG, gf = nf * u / (1 - nf * u), gs = ns * u / (1 - ns * u);
    double ef = fabs((double)yfull - ex), es = fabs((double)ysgn - ex);
    if (ef > gf * absum) A->bound_viol_full++; if (es > gs * absum) A->bound_viol_sgn++;
    if (absum > 0) { if (ef / (gf * absum) > A->max_ratio_full) A->max_ratio_full = ef / (gf * absum); if (es / (gs * absum) > A->max_ratio_sgn) A->max_ratio_sgn = es / (gs * absum); }
    double uf = ucrt_ulps_f(yfull, &v), us = ucrt_ulps_f(ysgn, &v); A->sum_ulp_full += uf; A->sum_ulp_sgn += us;
    if (uf > A->max_ulp_full) A->max_ulp_full = uf; if (us > A->max_ulp_sgn) A->max_ulp_sgn = us;
    if (memcmp(&yfull, &ysgn, 4)) A->full_ne_sgn++;
    if (y64 != ex) { A->fp64_not_cr++; double ul = fabs(y64 - ex) / (ex == 0 ? ldexp(1.0, -1074) : fabs(nextafter(ex, INFINITY) - ex)); if (ul > A->max_ulp_f64) A->max_ulp_f64 = ul; }
    /* int8-activation lane: integer sums per group in both orders */
    float xm = 0.f; for (int k = 0; k < C; k++) if (fabsf(x[k]) > xm) xm = fabsf(x[k]);
    float sx = xm > 0.f ? xm / 127.f : 1.f;
    for (int g = 0; g < NG; g++) {
        const uint8_t *gp = cd + (size_t)g * GB; int n = g * UP_G + UP_G <= C ? UP_G : C - g * UP_G; int64_t s1 = 0, s2 = 0, sb = 0, sp = 0;
        for (int k = 0; k < n; k++) { unsigned c = up_get(b, gp, k); int xq = (int)rintf(x[(size_t)g * UP_G + k] / sx); if (xq > 127) xq = 127; if (xq < -127) xq = -127;
            s1 += (int64_t)xq * ((int)c - off); sb += (int64_t)xq * (2 * (int)(c >> 1) - off); if (c & 1u) sp += xq; }
        s2 = sb + sp; if (s1 != s2) A->int_order_ne++; if (s1 > 2147483647ll || s1 < -2147483648ll) A->int32_over++;
    }
    A->rows++;
}
static void report(const char *name, int b, const aud *A) {
    printf("%-44s U%d rows %5ld  refused %ld  primes<=%d (%d bits)  full: max %.2f ulp mean %.3f, bound use %.4f, over bound %ld  sgn: max %.2f ulp mean %.3f, bound use %.4f, over bound %ld  full!=sgn %ld  fp64 not correctly rounded %ld (max %.2f ulp)  int8 orders differ %ld, int32 overflow %ld\n",
        name, b, A->rows, A->refused, A->max_primes, A->max_bits, A->max_ulp_full, A->rows ? A->sum_ulp_full / A->rows : 0, A->max_ratio_full, A->bound_viol_full,
        A->max_ulp_sgn, A->rows ? A->sum_ulp_sgn / A->rows : 0, A->max_ratio_sgn, A->bound_viol_sgn, A->full_ne_sgn, A->fp64_not_cr, A->max_ulp_f64, A->int_order_ne, A->int32_over);
}
static void add(aud *T, const aud *A) {
    T->rows += A->rows; T->refused += A->refused; T->bound_viol_full += A->bound_viol_full; T->bound_viol_sgn += A->bound_viol_sgn; T->full_ne_sgn += A->full_ne_sgn; T->fp64_not_cr += A->fp64_not_cr;
    T->int_order_ne += A->int_order_ne; T->int32_over += A->int32_over; T->sum_ulp_full += A->sum_ulp_full; T->sum_ulp_sgn += A->sum_ulp_sgn;
    if (A->max_ulp_full > T->max_ulp_full) T->max_ulp_full = A->max_ulp_full; if (A->max_ulp_sgn > T->max_ulp_sgn) T->max_ulp_sgn = A->max_ulp_sgn; if (A->max_ulp_f64 > T->max_ulp_f64) T->max_ulp_f64 = A->max_ulp_f64;
    if (A->max_ratio_full > T->max_ratio_full) T->max_ratio_full = A->max_ratio_full; if (A->max_ratio_sgn > T->max_ratio_sgn) T->max_ratio_sgn = A->max_ratio_sgn;
    if (A->max_primes > T->max_primes) T->max_primes = A->max_primes; if (A->max_bits > T->max_bits) T->max_bits = A->max_bits;
}
static void make_x(float *x, int C, int spread) { for (int k = 0; k < C; k++) { x[k] = gauss(); if (spread) x[k] = ldexpf(x[k], (int)(rnd() % (unsigned)(2 * spread + 1)) - spread); } }
int main(int argc, char **argv) {
    const char *pack = NULL; int syn = 0, maxt = 1 << 30, rows = 64, nv = 2, spread = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--pack") && i + 1 < argc) pack = argv[++i]; else if (!strcmp(argv[i], "--synthetic") && i + 1 < argc) syn = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-tensors") && i + 1 < argc) maxt = atoi(argv[++i]); else if (!strcmp(argv[i], "--rows") && i + 1 < argc) rows = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--vectors") && i + 1 < argc) nv = atoi(argv[++i]); else if (!strcmp(argv[i], "--seed") && i + 1 < argc) rs ^= strtoull(argv[++i], NULL, 10) * 0x9e3779b97f4a7c15ull;
        else if (!strcmp(argv[i], "--spread") && i + 1 < argc) spread = atoi(argv[++i]);
        else { fprintf(stderr, "usage: u_crt_audit (--pack FILE.nq2 | --synthetic BITS) [--max-tensors N] [--rows R] [--vectors V] [--seed S] [--spread E]\n"); return 2; }
    }
    if (rows < 1 || nv < 1 || maxt < 1) { fprintf(stderr, "--rows, --vectors and --max-tensors must each be at least 1 (a zero-sized audit proves nothing)\n"); return 2; }
    aud T; memset(&T, 0, sizeof T); int bits = 0;
    if (syn) {
        if (syn != 4 && syn != 6 && syn != 8) { fprintf(stderr, "--synthetic wants 4, 6 or 8\n"); return 2; }
        bits = syn; const int Cs[4] = {4480, 8192, 15680, 32768};
        for (int t = 0; t < 4; t++) { int C = Cs[t], NG = (C + 127) / 128; aud A; memset(&A, 0, sizeof A); float *w = malloc(C * 4), *x = malloc(C * 4); uint8_t *cd = malloc((size_t)NG * up_gbytes(bits)); uint16_t *sc = malloc(NG * 2); if (!w || !x || !cd || !sc) { fprintf(stderr, "out of memory\n"); return 1; }
            for (int r = 0; r < rows; r++) { for (int k = 0; k < C; k++) w[k] = gauss() * 0.02f * ((rnd() & 255) == 0 ? 6.f : 1.f); up_quant_row(w, C, bits, cd, sc); for (int v = 0; v < nv; v++) { make_x(x, C, spread); audit_row(cd, sc, C, bits, x, &A); } }
            char nm[64]; snprintf(nm, sizeof nm, "synthetic K = %d", C); report(nm, bits, &A); add(&T, &A); free(w); free(x); free(cd); free(sc); }
    } else {
        if (!pack) { fprintf(stderr, "need --pack or --synthetic\n"); return 2; }
        up_pack P; char why[512]; if (up_open(&P, pack, why, sizeof why)) { fprintf(stderr, "%s\n", why); return 1; }
        /* Admission (Crew L permanence audit, 2026-12-10): payload admitted (deep check)
         * before any row is decoded, as at every other production consumer. This tool's
         * own per-row representability refusal below remains as a second gate; it does
         * not verify provenance, and a payload-flipped pack (finite, in range, wrong
         * generation hash) previously audited to PASS. */
        if (up_deep_check(&P, why, sizeof why)) { fprintf(stderr, "%s\n", why); free(P.t); return 1; } bits = P.bits;
        FILE *f = fopen(pack, "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", pack); free(P.t); return 1; }
        int nt = (int)P.n < maxt ? (int)P.n : maxt;
        for (int i = 0; i < nt; i++) {
            const up_tensor *t = &P.t[i]; int C = (int)t->cols, NG = (int)t->ngr, GB = up_gbytes(bits), R = (int)t->rows < rows ? (int)t->rows : rows; aud A; memset(&A, 0, sizeof A);
            uint8_t *cd = malloc((size_t)NG * GB); uint16_t *sc = malloc((size_t)NG * 2); float *x = malloc((size_t)C * 4); if (!cd || !sc || !x) { fprintf(stderr, "out of memory\n"); return 1; }
            for (int r = 0; r < R; r++) {
                long row = (long)((uint64_t)r * t->rows / (uint64_t)R);   /* rows spread over the tensor */
                if (FSEEK(f, (long long)(t->coff + (uint64_t)row * NG * GB), SEEK_SET) || fread(cd, 1, (size_t)NG * GB, f) != (size_t)NG * GB) { fprintf(stderr, "read failed\n"); return 1; }
                if (FSEEK(f, (long long)(t->soff + (uint64_t)row * NG * 2), SEEK_SET) || fread(sc, 1, (size_t)NG * 2, f) != (size_t)NG * 2) { fprintf(stderr, "read failed\n"); return 1; }
                for (int v = 0; v < nv; v++) { make_x(x, C, spread); audit_row(cd, sc, C, bits, x, &A); }
            }
            report(t->name, bits, &A); add(&T, &A); free(cd); free(sc); free(x);
        }
        fclose(f); free(P.t);
    }
    report("ALL", bits, &T);
    int bad = T.refused || T.bound_viol_full || T.bound_viol_sgn || T.int_order_ne || T.int32_over;
    printf("%s\n", bad ? "AUDIT: FAIL (see the counts above)" : "AUDIT: PASS (every row inside its stated bound; integer orders identical; no int32 overflow)");
    return bad ? 1 : 0;
}
