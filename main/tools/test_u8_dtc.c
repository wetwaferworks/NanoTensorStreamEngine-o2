/* test_u8_dtc.c - Dense Tensor Compute Lane 1 (u8_dtc.h) gates on a U8 pack, read-only.
 *   Gate 1: every tensor within 1e-6 relative L2 of an fp64 reference on the same codes and
 *           scales, and within 1e-6 of u_dtc_sgn's full-table lane (sequential sum per group).
 *   Gate 3: batched (B = 3 and 2) equals single (B = 1) bit for bit; AVX2 equals portable C.
 *   Gate 4: the output hash is the same at 1, 4, 8 and 12 threads (rows split, no shared writes).
 * Activations: the same generator as u_dtc_sgn.c (seeded by the tensor name), 3 vectors.
 * --synthetic: no pack; random rows of the engine's shapes (a quick check of gate 3).
 * Build: gcc -O3 -march=native -std=gnu11 -I . -I plusone -o test_u8_dtc.exe test_u8_dtc.c -lm
 * usage: test_u8_dtc (--pack FILE.nq2 [--max-tensors N] [--tensor i] | --synthetic)
 * Direction by JD. Lanes and the parity harness: Elfie (u_dtc_sgn.c). This test: Cortana. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "u8_dtc.h"
#include "plusone/pk_thr.h"
#define NV 3
#ifdef _WIN32
#define FSEEK _fseeki64
#else
#define FSEEK fseeko
#endif
static uint64_t g_rs;
static float frand(void) { uint64_t z = (g_rs += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; z ^= z >> 31; return (float)((z >> 11) * (1.0 / 9007199254740992.0)) * 2.f - 1.f; }
typedef struct { int C, NG, nb, avx; const uint8_t *cd; const uint16_t *sc; const float *T[NV]; float *Y[NV]; } ajob_t;
static void ajob(void *p, long lo, long hi) {
    ajob_t *A = p; float o[NV];
    for (long r = lo; r < hi; r++) {
        u8t_row(A->avx, A->cd + (size_t)r * A->C, A->sc + (size_t)r * A->NG, A->C, A->T, A->nb, o);
        for (int v = 0; v < A->nb; v++) A->Y[v][r] = o[v];
    }
}
typedef struct { int C, NG; const uint8_t *cd; const uint16_t *sc; const float *X[NV]; double *Y64[NV]; float *YS[NV]; } rjob_t;
static void rjob(void *p, long lo, long hi) {   /* fp64 reference and u_dtc_sgn's full-lane order (sequential per group) */
    rjob_t *R = p;
    for (long r = lo; r < hi; r++)
        for (int v = 0; v < NV; v++) {
            double a = 0; float acc = 0; const float *x = R->X[v];
            for (int g = 0; g < R->NG; g++) {
                double sd = up_h2f(R->sc[(size_t)r * R->NG + g]); float sb = 0;
                for (int k = 0; k < UP_G; k++) { int c = R->cd[(size_t)r * R->C + g * UP_G + k]; a += sd * (double)(c - 128) * (double)x[g * UP_G + k]; sb += x[g * UP_G + k] * (float)(c - 128); }
                acc += (float)sd * sb;
            }
            R->Y64[v][r] = a; R->YS[v][r] = acc;
        }
}
static double rel64(const float *a, const double *r, size_t n) { double e = 0, d = 0; for (size_t i = 0; i < n; i++) { double t = a[i] - r[i]; e += t * t; d += r[i] * r[i]; } return sqrt(e / (d > 0 ? d : 1)); }
static double relf(const float *a, const float *b, size_t n) { double e = 0, d = 0; for (size_t i = 0; i < n; i++) { double t = (double)a[i] - b[i]; e += t * t; d += (double)b[i] * b[i]; } return sqrt(e / (d > 0 ? d : 1)); }
static uint64_t fnv(uint64_t h, const void *p, size_t n) { const uint8_t *b = p; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } return h; }
/* one tensor: returns 1 on pass; adds to the hash at each thread count */
static int run_tensor(const char *name, int R, int C, const uint8_t *cd, const uint16_t *sc, uint64_t H[4], double *w64, double *wsg, int verbose) {
    int NG = C / UP_G, avx = uf_have_avx2(), ok = 1; const int thr[4] = {1, 4, 8, 12};
    float *xs[NV], *T[NV], *y1[NV], *yb[NV], *yc[NV], *ys[NV]; double *y64[NV];
    g_rs = fnv(1469598103934665603ull, name, strlen(name));
    for (int v = 0; v < NV; v++) {
        xs[v] = malloc((size_t)C * 4); for (int k = 0; k < C; k++) xs[v][k] = frand();
        T[v] = malloc(u8t_floats(C) * 4); u8t_build(xs[v], 0, C, T[v]);
        y1[v] = malloc((size_t)R * 4); yb[v] = malloc((size_t)R * 4); yc[v] = malloc((size_t)R * 4); ys[v] = malloc((size_t)R * 4); y64[v] = malloc((size_t)R * 8);
    }
    rjob_t RJ = {C, NG, cd, sc, {xs[0], xs[1], xs[2]}, {y64[0], y64[1], y64[2]}, {ys[0], ys[1], ys[2]}};
    pk_parallel(12, R, rjob, &RJ);
    ajob_t A = {C, NG, 1, avx, cd, sc, {0}, {0}};
    for (int v = 0; v < NV; v++) { A.nb = 1; A.T[0] = T[v]; A.Y[0] = y1[v]; pk_parallel(8, R, ajob, &A); }
    int binv = 1, cinv = 1, tinv = 1;
    for (int B = NV; B >= 2; B--) { A.nb = B; for (int v = 0; v < B; v++) { A.T[v] = T[v]; A.Y[v] = yb[v]; } pk_parallel(8, R, ajob, &A);
        for (int v = 0; v < B; v++) if (memcmp(yb[v], y1[v], (size_t)R * 4)) binv = 0; }
    A.avx = 0; A.nb = NV; for (int v = 0; v < NV; v++) { A.T[v] = T[v]; A.Y[v] = yc[v]; } pk_parallel(8, R, ajob, &A);
    for (int v = 0; v < NV; v++) if (memcmp(yc[v], y1[v], (size_t)R * 4)) cinv = 0;
    A.avx = avx;
    for (int ti = 0; ti < 4; ti++) {
        A.nb = NV; for (int v = 0; v < NV; v++) { A.T[v] = T[v]; A.Y[v] = yb[v]; } pk_parallel(thr[ti], R, ajob, &A);
        for (int v = 0; v < NV; v++) { if (memcmp(yb[v], y1[v], (size_t)R * 4)) tinv = 0; H[ti] = fnv(H[ti], yb[v], (size_t)R * 4); }
    }
    double e64 = 0, es = 0; for (int v = 0; v < NV; v++) { double a = rel64(y1[v], y64[v], R), s = relf(y1[v], ys[v], R); if (a > e64) e64 = a; if (s > es) es = s; }
    if (e64 > *w64) *w64 = e64;
    if (es > *wsg) *wsg = es;
    ok = binv && cinv && tinv && e64 <= 1e-6 && es <= 1e-6;
    if (verbose || !ok) printf("%-56s %6dx%-6d vs fp64 %.2e vs u_dtc_sgn full %.2e  batched %s  C=AVX2 %s  threads %s  %s\n", name, R, C, e64, es,
                               binv ? "same" : "DIFFERS", cinv ? "same" : "DIFFERS", tinv ? "same" : "DIFFERS", ok ? "PASS" : "FAIL");
    for (int v = 0; v < NV; v++) { free(xs[v]); free(T[v]); free(y1[v]); free(yb[v]); free(yc[v]); free(ys[v]); free(y64[v]); }
    fflush(stdout);
    return ok;
}
int main(int argc, char **argv) {
    const char *pkp = NULL; int maxt = 1 << 30, only = -1, syn = 0;
    for (int i = 1; i < argc; i++) { if (!strcmp(argv[i], "--pack") && i + 1 < argc) pkp = argv[++i]; else if (!strcmp(argv[i], "--max-tensors") && i + 1 < argc) maxt = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tensor") && i + 1 < argc) only = atoi(argv[++i]); else if (!strcmp(argv[i], "--synthetic")) syn = 1;
        else { fprintf(stderr, "usage: test_u8_dtc (--pack FILE.nq2 [--max-tensors N] [--tensor i] | --synthetic)\n"); return 2; } }
    uint64_t H[4] = {1469598103934665603ull, 1469598103934665603ull, 1469598103934665603ull, 1469598103934665603ull};
    double w64 = 0, wsg = 0; int npass = 0, nrun = 0;
    if (syn) {
        const int shp[4][2] = {{4096, 6656}, {256, 6656}, {6656, 4096}, {1024, 19968}};
        for (int s = 0; s < 4; s++) {
            int R = shp[s][0], C = shp[s][1], NG = C / UP_G; uint8_t *cd = malloc((size_t)R * C); uint16_t *sc = malloc((size_t)R * NG * 2);
            g_rs = 12345 + s; for (size_t i = 0; i < (size_t)R * C; i++) cd[i] = (uint8_t)(frand() * 127.f + 128.f);
            for (size_t i = 0; i < (size_t)R * NG; i++) sc[i] = up_f2h(0.001f + 0.01f * fabsf(frand()));
            char nm[64]; snprintf(nm, sizeof nm, "synthetic.%dx%d", R, C);
            npass += run_tensor(nm, R, C, cd, sc, H, &w64, &wsg, 1); nrun++; free(cd); free(sc);
        }
    } else {
        if (!pkp) { fprintf(stderr, "need --pack or --synthetic\n"); return 2; }
        up_pack P; char why[512]; if (up_open(&P, pkp, why, sizeof why)) { fprintf(stderr, "%s\n", why); return 1; }
        if (P.bits != 8) { fprintf(stderr, "U8 packs only\n"); return 1; }
        FILE *f = fopen(pkp, "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", pkp); return 1; }
        for (uint32_t i = 0; i < P.n && nrun < maxt; i++) {
            if (only >= 0 && (int)i != only) continue;
            const up_tensor *T = &P.t[i]; int R = (int)T->rows, C = (int)T->cols, NG = C / UP_G;
            if (!u8t_ok(8, C) || T->cbytes != (uint64_t)R * C || T->sbytes != (uint64_t)R * NG * 2) { printf("%s: skipped (shape)\n", T->name); continue; }
            uint8_t *cd = malloc(T->cbytes); uint16_t *sc = malloc(T->sbytes);
            if (!cd || !sc || FSEEK(f, (long long)T->coff, SEEK_SET) || fread(cd, 1, T->cbytes, f) != T->cbytes || FSEEK(f, (long long)T->soff, SEEK_SET) || fread(sc, 1, T->sbytes, f) != T->sbytes) { fprintf(stderr, "%s: read failed\n", T->name); return 1; }
            npass += run_tensor(T->name, R, C, cd, sc, H, &w64, &wsg, 0); nrun++; free(cd); free(sc);
            if (nrun % 50 == 0) { printf("  ... %d tensors, %d pass\n", nrun, npass); fflush(stdout); }
        }
        fclose(f);
    }
    printf("RESULT Lane 1: %d/%d PASS; worst rel L2 vs fp64 %.2e, vs u_dtc_sgn full %.2e; hash at 1/4/8/12 threads %016llx %016llx %016llx %016llx (%s)\n", npass, nrun, w64, wsg,
           (unsigned long long)H[0], (unsigned long long)H[1], (unsigned long long)H[2], (unsigned long long)H[3], H[0] == H[1] && H[1] == H[2] && H[2] == H[3] ? "identical" : "DIFFER");
    return npass == nrun ? 0 : 1;
}