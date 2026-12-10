/* u_dtc_sgn.c - the sign-sum DTC lane (see pk_dtc.c) applied to the existing U4 / U6 / U8 packs, pure C CPU, with a
 * full-table CPU lane and the Gate 2 style parity harness beside it. The packs are opened read-only ("rb") and never written.
 *
 * Why it applies. A U code is offset binary, c = q + 2^(b-1) in 1 .. 2^b - 1 (u_pack.h). Split c = 2j + s with j = c >> 1 and
 * s = c & 1. Then the level is q = c - off = (2j - off) + s, so for an activation x_k
 *     x_k * q_k = TB[k][j_k] + s_k * x_k,      TB[k][j] = x_k * (2j - off), 2^(b-1) entries per activation.
 * Over a 128-weight group the second term is P_g = sum of x_k over the codes whose low bit is set. The low bits of a block
 * of 8 codes form one byte, and P_g is read a nibble at a time from QN[q][m] = sum of x_{4q+i} over the set bits i of m
 * (16 entries per 4 activations): 2 lookups per 8 weights instead of 8. Unlike the plus-one packs there is no -1 side, so
 * no group activation sum is needed:  y[r] = sum_g sd_g * (sum_k TB[k][j_k] + P_g).
 *   lane full: one table TF[k][c] = x_k * (c - off), 2^b entries per activation, one lookup per weight.
 *   lane sgn : TB (2^(b-1) entries) + QN (4 per activation), as above.
 * Controls: an fp32 dense GEMV on the matrix expanded by u_pack.h's own up_decode_row (summed per 128-weight group) and an
 * fp64 reference on the same matrix. Per tensor PASS: each lane within 1e-6 rel L2 of fp64 and of the dense control, and the
 * B = 3 and B = 2 batched passes equal the B = 1 passes bit for bit. Rows are split over threads with no shared writes and
 * no mutexes (pk_thr.h), so the output hash does not depend on --threads. Timings are real-world wall time, vector 0, B = 1.
 * Build: gcc -O2 -std=gnu11 -o u_dtc_sgn.exe u_dtc_sgn.c -lm   (u_pack.h, the U-series pack header, sits beside this file; the root build makes it)
 * usage: u_dtc_sgn --pack FILE.nq2 [--threads T] [--tensor i] [--max-tensors N]
 * Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "u_pack.h"
#include "pk_thr.h"
#define NV 3
#ifdef _WIN32
#define FSEEK _fseeki64
#else
#define FSEEK fseeko
#endif
static double now_s(void) { struct timespec t; timespec_get(&t, TIME_UTC); return t.tv_sec + 1e-9 * t.tv_nsec; }
typedef struct { int b, off, N, NC, C, NG; const float *x; float *TB, *QN, *TF; } tctx;
typedef struct { int b, off, N, NC, C, NG, lane, nb; const uint8_t *cd; const uint16_t *sc; const float *TB[NV], *QN[NV], *TF[NV]; float *Y[NV]; } actx;
typedef struct { int b, C, NG; const uint8_t *cd; const uint16_t *sc; const float *X[NV]; double *Y64[NV]; float *YD[NV]; int oom; } rctx;
/* tables: TB / TF per activation, QN per 4 activations (zero past the row end) */
static void tjob(void *p, long lo, long hi) {
    tctx *t = p;
    for (long k = lo; k < hi; k++) { float x = t->x[k];
        if (t->TB) for (int j = 0; j < t->N; j++) t->TB[k * t->N + j] = x * (float)(2 * j - t->off);
        if (t->TF) for (int c = 0; c < t->NC; c++) t->TF[k * t->NC + c] = x * (float)(c - t->off); }
}
static void qjob(void *p, long lo, long hi) {
    tctx *t = p;
    for (long q = lo; q < hi; q++) { float x4[4]; for (int i = 0; i < 4; i++) x4[i] = 4 * q + i < t->C ? t->x[4 * q + i] : 0.f;
        for (int m = 0; m < 16; m++) { float s = 0; for (int i = 0; i < 4; i++) if (m >> i & 1) s += x4[i]; t->QN[q * 16 + m] = s; } }
}
static void ajob(void *p, long lo, long hi) {
    actx *X = p; int b = X->b, C = X->C, NG = X->NG, nb = X->nb, GB = up_gbytes(b);
    for (long r = lo; r < hi; r++) {
        float acc[NV] = {0}; const uint8_t *rowc = X->cd + (size_t)r * NG * GB;
        for (int g = 0; g < NG; g++) {
            float sd = up_h2f(X->sc[(size_t)r * NG + g]); float sb[NV] = {0}, sp[NV] = {0}; const uint8_t *gp = rowc + (size_t)g * GB;
            int n = g * UP_G + UP_G <= C ? UP_G : C - g * UP_G;
            for (int b8 = 0; b8 * 8 < n; b8++) {
                int nv = n - b8 * 8 < 8 ? n - b8 * 8 : 8; size_t k0 = (size_t)g * UP_G + b8 * 8;
                if (X->lane == 1) { unsigned m = 0;
                    for (int t = 0; t < nv; t++) { unsigned c = up_get(b, gp, b8 * 8 + t); m |= (c & 1u) << t; for (int v = 0; v < nb; v++) sb[v] += X->TB[v][(k0 + t) * X->N + (c >> 1)]; }
                    size_t q0 = k0 >> 2;
                    for (int v = 0; v < nb; v++) sp[v] += nv > 4 ? X->QN[v][q0 * 16 + (m & 15)] + X->QN[v][(q0 + 1) * 16 + (m >> 4)] : X->QN[v][q0 * 16 + (m & 15)];
                } else {
                    for (int t = 0; t < nv; t++) { unsigned c = up_get(b, gp, b8 * 8 + t); for (int v = 0; v < nb; v++) sb[v] += X->TF[v][(k0 + t) * X->NC + c]; }
                }
            }
            for (int v = 0; v < nb; v++) acc[v] += sd * (sb[v] + sp[v]);
        }
        for (int v = 0; v < nb; v++) X->Y[v][r] = acc[v];
    }
}
static void rjob(void *p, long lo, long hi) {
    rctx *X = p; int C = X->C, NG = X->NG, GB = up_gbytes(X->b); float *w = malloc((size_t)C * 4); if (!w) { X->oom = 1; return; }
    for (long r = lo; r < hi; r++) {
        up_decode_row(X->cd + (size_t)r * NG * GB, X->sc + (size_t)r * NG, C, X->b, w);
        for (int v = 0; v < NV; v++) { double a = 0; float d = 0; const float *x = X->X[v]; for (int k = 0; k < C; k++) a += (double)w[k] * (double)x[k];
            for (int k0 = 0; k0 < C; k0 += UP_G) { float s = 0; for (int k = k0; k < C && k < k0 + UP_G; k++) s += w[k] * x[k]; d += s; }
            X->Y64[v][r] = a; X->YD[v][r] = d; }
    }
    free(w);
}
static double rel64(const float *a, const double *r, size_t n) { double e = 0, d = 0; for (size_t i = 0; i < n; i++) { double t = a[i] - r[i]; e += t * t; d += r[i] * r[i]; } return sqrt(e / (d > 0 ? d : 1)); }
static double relf(const float *a, const float *b, size_t n) { double e = 0, d = 0; for (size_t i = 0; i < n; i++) { double t = (double)a[i] - b[i]; e += t * t; d += (double)b[i] * b[i]; } return sqrt(e / (d > 0 ? d : 1)); }
static uint64_t g_rs;   /* same activation generator as pk_dtc: seeded by the tensor name */
static float frand(void) { uint64_t z = (g_rs += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; z ^= z >> 31; return (float)((z >> 11) * (1.0 / 9007199254740992.0)) * 2.f - 1.f; }
static void *xm(size_t n) { void *p = malloc(n); if (!p) { fprintf(stderr, "out of memory\n"); exit(1); } return p; }   /* harness allocations: fail loudly, never dereference NULL */
int main(int argc, char **argv) {
    const char *pkp = NULL; int nt = 4, only = -1, maxt = 1 << 30;
    for (int i = 1; i < argc; i++) { if (!strcmp(argv[i], "--pack") && i + 1 < argc) pkp = argv[++i]; else if (!strcmp(argv[i], "--threads") && i + 1 < argc) nt = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tensor") && i + 1 < argc) only = atoi(argv[++i]); else if (!strcmp(argv[i], "--max-tensors") && i + 1 < argc) maxt = atoi(argv[++i]);
        else { fprintf(stderr, "usage: u_dtc_sgn --pack FILE.nq2 [--threads T] [--tensor i] [--max-tensors N]\n"); return 2; } }
    if (!pkp) { fprintf(stderr, "need --pack\n"); return 2; }
    up_pack P; char why[512]; if (up_open(&P, pkp, why, sizeof why)) { fprintf(stderr, "%s\n", why); return 1; }
    /* Admission (Crew G audit, 2026-12-10): payload admitted (up_deep_check) before any lane reads it. */
    if (up_deep_check(&P, why, sizeof why)) { fprintf(stderr, "%s: %s\n", pkp, why); free(P.t); return 1; }
    FILE *f = fopen(pkp, "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", pkp); return 1; }
    int b = P.bits, off = P.off, N = 1 << (b - 1), NC = 1 << b;
    printf("u_dtc_sgn: U%d pack, generation %016llx, %u tensors, threads %d; table entries per activation: full %d, sign-sum %d + 4\n", b, (unsigned long long)P.gen, P.n, nt, NC, N);
    int npass = 0, nrun = 0; double worst[2] = {0, 0}, worstd[2] = {0, 0}, tb[2] = {0, 0}, ta[2] = {0, 0}; uint64_t H[2] = {UP_FNV0, UP_FNV0};
    for (uint32_t i = 0; i < P.n && nrun < maxt; i++) {
        if (only >= 0 && (int)i != only) continue;
        const up_tensor *T = &P.t[i]; int R = (int)T->rows, C = (int)T->cols, NG = (int)T->ngr;
        if ((uint32_t)NG != (T->cols + UP_G - 1) / UP_G || T->cbytes != (uint64_t)R * NG * up_gbytes(b) || T->sbytes != (uint64_t)R * NG * 2) { fprintf(stderr, "%s: sizes do not match its shape\n", T->name); return 1; }
        uint8_t *cd = malloc(T->cbytes); uint16_t *sc = malloc(T->sbytes);
        if (!cd || !sc) { fprintf(stderr, "%s: out of memory\n", T->name); return 1; }
        if (FSEEK(f, (long long)T->coff, SEEK_SET) || fread(cd, 1, T->cbytes, f) != T->cbytes || FSEEK(f, (long long)T->soff, SEEK_SET) || fread(sc, 1, T->sbytes, f) != T->sbytes) { fprintf(stderr, "%s: read failed\n", T->name); return 1; }
        float *xs[NV]; double *y64[NV]; float *yd[NV]; g_rs = up_fnv(UP_FNV0, T->name, strlen(T->name));
        rctx RC = {b, C, NG, cd, sc, {0}, {0}, {0}};
        for (int v = 0; v < NV; v++) { xs[v] = xm((size_t)C * 4); for (int k = 0; k < C; k++) xs[v][k] = frand(); y64[v] = xm((size_t)R * 8); yd[v] = xm((size_t)R * 4); RC.X[v] = xs[v]; RC.Y64[v] = y64[v]; RC.YD[v] = yd[v]; }
        pk_parallel(nt, R, rjob, &RC);
        if (RC.oom) { fprintf(stderr, "%s: out of memory in the reference pass\n", T->name); return 1; }
        int ok = 1; char line[1024]; int lp = snprintf(line, sizeof line, "%3u %-44s %6dx%-6d", i, T->name, R, C);
        size_t nq = (size_t)((C + 3) / 4) * 16;
        for (int L = 0; L < 2; L++) {   /* L 0 = full, L 1 = sign-sum */
            float *TBv[NV], *QNv[NV], *TFv[NV], *y1[NV], *yb[NV];
            for (int v = 0; v < NV; v++) { TBv[v] = L ? xm((size_t)C * N * 4) : NULL; QNv[v] = L ? xm(nq * 4) : NULL; TFv[v] = L ? NULL : xm((size_t)C * NC * 4); y1[v] = xm((size_t)R * 4); yb[v] = xm((size_t)R * 4); }
            actx A = {b, off, N, NC, C, NG, L, 1, cd, sc, {0}, {0}, {0}, {0}};
            for (int v = 0; v < NV; v++) {
                double t1 = now_s(); tctx tc = {b, off, N, NC, C, NG, xs[v], TBv[v], QNv[v], TFv[v]}; pk_parallel(nt, C, tjob, &tc);
                if (L) pk_parallel(nt, (C + 3) / 4, qjob, &tc);
                double t2 = now_s();
                A.nb = 1; A.TB[0] = TBv[v]; A.QN[0] = QNv[v]; A.TF[0] = TFv[v]; A.Y[0] = y1[v]; pk_parallel(nt, R, ajob, &A); double t3 = now_s();
                if (v == 0) { tb[L] += t2 - t1; ta[L] += t3 - t2; }
            }
            int binv = 1;
            for (int B = NV; B >= 2; B--) { A.nb = B; for (int v = 0; v < B; v++) { A.TB[v] = TBv[v]; A.QN[v] = QNv[v]; A.TF[v] = TFv[v]; A.Y[v] = yb[v]; }
                pk_parallel(nt, R, ajob, &A); for (int v = 0; v < B; v++) if (memcmp(yb[v], y1[v], (size_t)R * 4)) binv = 0; }
            double e64 = 0, ed = 0; for (int v = 0; v < NV; v++) { double a = rel64(y1[v], y64[v], R), d = relf(y1[v], yd[v], R); if (a > e64) e64 = a; if (d > ed) ed = d; H[L] = up_fnv(H[L], y1[v], (size_t)R * 4); }
            if (e64 > worst[L]) worst[L] = e64;
            if (ed > worstd[L]) worstd[L] = ed;
            int lok = binv && e64 <= 1e-6 && ed <= 1e-6; ok &= lok;
            lp += snprintf(line + lp, sizeof line - lp, "  %s %s B-inv %s vs fp64 %.2e vs dense %.2e", L ? "sgn" : "full", lok ? "PASS" : "FAIL", binv ? "bit-identical" : "DIFFERS", e64, ed);
            for (int v = 0; v < NV; v++) { free(TBv[v]); free(QNv[v]); free(TFv[v]); free(y1[v]); free(yb[v]); }
        }
        printf("%s  %s\n", line, ok ? "PASS" : "FAIL"); fflush(stdout);
        npass += ok; nrun++;
        for (int v = 0; v < NV; v++) { free(xs[v]); free(y64[v]); free(yd[v]); } free(cd); free(sc);
    }
    fclose(f);
    printf("RESULT U%d: %d/%d PASS\n", b, npass, nrun);
    for (int L = 0; L < 2; L++)
        printf("  lane %-4s (%d entries): worst rel L2 vs fp64 %.2e, vs dense %.2e, output hash %016llx, vector-0 B=1 time: tables %.1f ms + apply %.1f ms (real-world, %d threads)\n",
               L ? "sgn" : "full", L ? N + 4 : NC, worst[L], worstd[L], (unsigned long long)H[L], tb[L] * 1e3, ta[L] * 1e3, nt);
    if (nrun == 0) fprintf(stderr, "u_dtc_sgn: no tensors ran; refusing a vacuous pass\n");
    free(P.t); return nrun > 0 && npass == nrun ? 0 : 1;
}
