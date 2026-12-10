/* u_dtc_r16.c - the Radix-16 Split DTC lane for the U12 uniform pack (u_pack.h bits = 12), pure C CPU, with a
 * full-table CPU lane as its control and the Gate 2 style parity harness beside it (see u_dtc_sgn.c, u_dtc_dec.c).
 * The pack is opened read-only ("rb") and never written. This lane runs U12 packs only; other uniform widths are
 * refused (their lanes are u_dtc_sgn.c and pk_dtc.c).
 *
 * Why it applies. A U12 code is offset binary, c = q + 2048 in 1 .. 4095, q in -2047 .. +2047 (code 0 appears only
 * under the converter's neg recipe, as q = -2048; the construction below holds for it too). Write the code in
 * radix 16: c = 256*n2 + 16*n1 + n0 with nibbles n2, n1, n0 in 0 .. 15, extracted by shift and mask. Then
 *     q = c - 2048 = 256*(n2 - 8) + 16*n1 + n0,
 * so the DTC table factors into three 16-entry tables per activation (48 entries instead of 4096):
 *     T2[k][n] = x_k * 256 * (n - 8),   T1[k][n] = x_k * 16 * n,   T0[k][n] = x_k * n,
 *     y[r] = sum_g sd_g * sum_k ( T2[k][n2_k] + T1[k][n1_k] + T0[k][n0_k] ),
 * the group scale applied once per group. This is Split Dense Tensor Compute at radix 16 (docs/UDEC-FORMAT.md
 * section 8): the same factoring JD's UDEC digit-split uses at radix 10, generalized as Gizmo's review proposed.
 *
 * The centered high place is REQUIRED, and the naive form is a measured dead end. The first form tried kept the
 * high place uncentered (T2[k][n] = x_k * 256 * n) and removed the offset once per group, y = sd * (sb - 2048 * Sx_g)
 * with Sx_g the group's activation sum. It FAILED the 1e-6 parity bar, marginally: worst 1.07e-06 vs the fp64
 * reference and 1.12e-06 vs the dense control, 5 of 8 tensors passing (bench battery, 2026-12-07,
 * bench-tmp/udec-experiments/REPORT.md experiment 1). The group sum accumulates terms up to 4095 * x and then
 * subtracts 2048 * Sx_g, two large nearly cancelling quantities whose fp32 rounding difference lands on a much
 * smaller result. Centering the high place (n2 - 8) makes every accumulated term the same magnitude the dense
 * control sums, no offset correction and no Sx_g are needed, and the lane passes 8 / 8 at 2.94e-07 vs fp64.
 * Do not re-ship the offset-corrected form.
 *   lane full   : one table TF[k][c] = x_k * (c - 2048), 4096 entries per activation, one lookup per weight (control).
 *   lane split-c: the centered radix-16 tables above, 48 entries per activation, three lookups + two adds per weight.
 *   lane split-pre: the same centered tables, but the three nibbles come from a per-code digit table built once
 * over all 4096 codes (4096 * 3 bytes, a pack-level preprocessing step whose cost and size are printed at startup)
 * instead of being extracted inline by shift and mask per weight. The generalized radix investigation
 * (2026-12-10) measured precomputed digit extraction (PRE) beating inline extraction (INL) by about 3.4x on the
 * apply stage at this geometry, INL losing at every radix; split-c is retained unchanged as the inline control.
 * The two lanes read the same table entries in the same order, so their outputs must agree bit for bit; that
 * equality is checked per tensor (memcmp against the split-c outputs) and required for the lane's PASS.
 * Controls: an fp32 dense GEMV on the matrix expanded by u_pack.h's own up_decode_row (summed per 128-weight group)
 * and an fp64 reference on the same matrix. Per tensor PASS: each lane within 1e-6 rel L2 of fp64 and of the dense
 * control, and the B = 3 and B = 2 batched passes equal the B = 1 passes bit for bit. Rows are split over threads
 * with no shared writes and no mutexes (pk_thr.h), so the output hash does not depend on --threads. Timings are
 * real-world wall time, vector 0, B = 1.
 * Build: gcc -O2 -std=gnu11 -o u_dtc_r16.exe u_dtc_r16.c -lm   (u_pack.h sits beside this file; the root build makes it)
 * usage: u_dtc_r16 --pack FILE.nq2 [--threads T] [--tensor i] [--max-tensors N]
 * Direction by JD. Implementation by Elfie (Muse Wonder). */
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
typedef struct { int C; const float *x; float *TF, *TP; } tctx;
typedef struct { int C, NG, lane, nb; const uint8_t *cd; const uint16_t *sc; const uint8_t *dg; const float *TF[NV], *TP[NV]; float *Y[NV]; } actx;
typedef struct { int C, NG; const uint8_t *cd; const uint16_t *sc; const float *X[NV]; double *Y64[NV]; float *YD[NV]; int oom; } rctx;
/* tables: TF per activation (full, 4096 entries); TP per activation (split-c, (k * 3 + p) * 16 + n, p = 0 high, 1 mid, 2 low) */
static void tjob(void *p, long lo, long hi) {
    tctx *t = p;
    for (long k = lo; k < hi; k++) { float x = t->x[k];
        if (t->TF) for (int c = 0; c < 4096; c++) t->TF[k * 4096 + c] = x * (float)(c - 2048);
        if (t->TP) { float *tp = t->TP + (size_t)k * 48;
            for (int n = 0; n < 16; n++) { tp[n] = x * (float)(256 * (n - 8)); tp[16 + n] = x * (float)(16 * n); tp[32 + n] = x * (float)n; } }
    }
}
static void ajob(void *p, long lo, long hi) {
    actx *X = p; int C = X->C, NG = X->NG, nb = X->nb, GB = up_gbytes(12);
    for (long r = lo; r < hi; r++) {
        float acc[NV] = {0}; const uint8_t *rowc = X->cd + (size_t)r * NG * GB;
        for (int g = 0; g < NG; g++) {
            float sd = up_h2f(X->sc[(size_t)r * NG + g]); float sb[NV] = {0}; const uint8_t *gp = rowc + (size_t)g * GB;
            int n = g * UP_G + UP_G <= C ? UP_G : C - g * UP_G;
            for (int kk = 0; kk < n; kk++) { unsigned c = up_get(12, gp, kk); size_t k = (size_t)g * UP_G + kk;
                if (X->lane == 1) { unsigned n2 = c >> 8, n1 = (c >> 4) & 15u, n0 = c & 15u;
                    for (int v = 0; v < nb; v++) { const float *tv = X->TP[v] + k * 48; sb[v] += tv[n2] + tv[16 + n1] + tv[32 + n0]; }
                } else if (X->lane == 2) { const uint8_t *dp = X->dg + (size_t)c * 3;
                    for (int v = 0; v < nb; v++) { const float *tv = X->TP[v] + k * 48; sb[v] += tv[dp[0]] + tv[16 + dp[1]] + tv[32 + dp[2]]; }
                } else {
                    for (int v = 0; v < nb; v++) sb[v] += X->TF[v][k * 4096 + c];
                }
            }
            for (int v = 0; v < nb; v++) acc[v] += sd * sb[v];
        }
        for (int v = 0; v < nb; v++) X->Y[v][r] = acc[v];
    }
}
static void rjob(void *p, long lo, long hi) {
    rctx *X = p; int C = X->C, NG = X->NG, GB = up_gbytes(12); float *w = malloc((size_t)C * 4); if (!w) { X->oom = 1; return; }
    for (long r = lo; r < hi; r++) {
        up_decode_row(X->cd + (size_t)r * NG * GB, X->sc + (size_t)r * NG, C, 12, w);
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
        else { fprintf(stderr, "usage: u_dtc_r16 --pack FILE.nq2 [--threads T] [--tensor i] [--max-tensors N]\n"); return 2; } }
    if (!pkp) { fprintf(stderr, "need --pack\n"); return 2; }
    up_pack P; char why[512]; if (up_open(&P, pkp, why, sizeof why)) { fprintf(stderr, "%s\n", why); return 1; }
    /* Admission (Crew G audit, 2026-12-10): payload admitted (up_deep_check) before any lane reads it. */
    if (up_deep_check(&P, why, sizeof why)) { fprintf(stderr, "%s: %s\n", pkp, why); free(P.t); return 1; }
    if (P.bits != 12) { fprintf(stderr, "%s: U%d pack; the Radix-16 Split DTC lane runs U12 packs only\n", pkp, P.bits); free(P.t); return 1; }
    FILE *f = fopen(pkp, "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", pkp); free(P.t); return 1; }
    /* per-code nibble table for the split-pre lane: built once per run over all 4096 codes (12 KiB), shared by
     * every tensor and vector; its build cost is the preprocessing the PRE form pays instead of per-weight shifts */
    uint8_t *ndg = xm((size_t)4096 * 3);
    double tp0 = now_s();
    for (int c = 0; c < 4096; c++) { ndg[(size_t)c * 3 + 0] = (uint8_t)(c >> 8); ndg[(size_t)c * 3 + 1] = (uint8_t)((c >> 4) & 15); ndg[(size_t)c * 3 + 2] = (uint8_t)(c & 15); }
    double tpre = now_s() - tp0;
    printf("u_dtc_r16: U12 pack, generation %016llx, %u tensors, threads %d; table entries per activation: full 4096, Split DTC (radix 16, centered) 48; split-pre digit table: %d bytes built once in %.3f ms\n",
           (unsigned long long)P.gen, P.n, nt, 4096 * 3, tpre * 1e3);
    int npass = 0, nrun = 0; double worst[3] = {0, 0, 0}, worstd[3] = {0, 0, 0}, tb[3] = {0, 0, 0}, ta[3] = {0, 0, 0}; uint64_t H[3] = {UP_FNV0, UP_FNV0, UP_FNV0};
    const char *lname[3] = {"full", "split-c", "split-pre"};
    for (uint32_t i = 0; i < P.n && nrun < maxt; i++) {
        if (only >= 0 && (int)i != only) continue;
        const up_tensor *T = &P.t[i]; int R = (int)T->rows, C = (int)T->cols, NG = (int)T->ngr;
        if ((uint32_t)NG != (T->cols + UP_G - 1) / UP_G || T->cbytes != (uint64_t)R * NG * up_gbytes(12) || T->sbytes != (uint64_t)R * NG * 2) { fprintf(stderr, "%s: sizes do not match its shape\n", T->name); fclose(f); free(P.t); return 1; }
        uint8_t *cd = malloc(T->cbytes); uint16_t *sc = malloc(T->sbytes);
        if (!cd || !sc) { fprintf(stderr, "%s: out of memory\n", T->name); fclose(f); free(P.t); return 1; }
        if (FSEEK(f, (long long)T->coff, SEEK_SET) || fread(cd, 1, T->cbytes, f) != T->cbytes || FSEEK(f, (long long)T->soff, SEEK_SET) || fread(sc, 1, T->sbytes, f) != T->sbytes) { fprintf(stderr, "%s: read failed\n", T->name); fclose(f); free(P.t); return 1; }
        float *xs[NV]; double *y64[NV]; float *yd[NV]; g_rs = up_fnv(UP_FNV0, T->name, strlen(T->name));
        rctx RC = {C, NG, cd, sc, {0}, {0}, {0}};
        for (int v = 0; v < NV; v++) { xs[v] = xm((size_t)C * 4); for (int k = 0; k < C; k++) xs[v][k] = frand(); y64[v] = xm((size_t)R * 8); yd[v] = xm((size_t)R * 4); RC.X[v] = xs[v]; RC.Y64[v] = y64[v]; RC.YD[v] = yd[v]; }
        pk_parallel(nt, R, rjob, &RC);
        if (RC.oom) { fprintf(stderr, "%s: out of memory in the reference pass\n", T->name); fclose(f); free(P.t); return 1; }
        int ok = 1; char line[1024]; int lp = snprintf(line, sizeof line, "%3u %-44s %6dx%-6d", i, T->name, R, C);
        float *ysp[NV] = {0};   /* the split-c lane's B = 1 outputs, kept so split-pre is checked against them bit for bit */
        for (int L = 0; L < 3; L++) {   /* L 0 = full, L 1 = split-c (inline extraction), L 2 = split-pre (digit table) */
            float *TFv[NV], *TPv[NV], *y1[NV], *yb[NV];
            for (int v = 0; v < NV; v++) { TFv[v] = L == 0 ? xm((size_t)C * 4096 * 4) : NULL; TPv[v] = L ? xm((size_t)C * 48 * 4) : NULL; y1[v] = xm((size_t)R * 4); yb[v] = xm((size_t)R * 4); }
            actx A = {C, NG, L, 1, cd, sc, ndg, {0}, {0}, {0}};
            for (int v = 0; v < NV; v++) {
                double t1 = now_s(); tctx tc = {C, xs[v], TFv[v], TPv[v]}; pk_parallel(nt, C, tjob, &tc);
                double t2 = now_s();
                A.nb = 1; A.TF[0] = TFv[v]; A.TP[0] = TPv[v]; A.Y[0] = y1[v]; pk_parallel(nt, R, ajob, &A); double t3 = now_s();
                if (v == 0) { tb[L] += t2 - t1; ta[L] += t3 - t2; }
            }
            int binv = 1;
            for (int B = NV; B >= 2; B--) { A.nb = B; for (int v = 0; v < B; v++) { A.TF[v] = TFv[v]; A.TP[v] = TPv[v]; A.Y[v] = yb[v]; }
                pk_parallel(nt, R, ajob, &A); for (int v = 0; v < B; v++) if (memcmp(yb[v], y1[v], (size_t)R * 4)) binv = 0; }
            double e64 = 0, ed = 0; for (int v = 0; v < NV; v++) { double a = rel64(y1[v], y64[v], R), d = relf(y1[v], yd[v], R); if (a > e64) e64 = a; if (d > ed) ed = d; H[L] = up_fnv(H[L], y1[v], (size_t)R * 4); }
            if (e64 > worst[L]) worst[L] = e64;
            if (ed > worstd[L]) worstd[L] = ed;
            int preeq = 1;
            if (L == 1) for (int v = 0; v < NV; v++) { ysp[v] = xm((size_t)R * 4); memcpy(ysp[v], y1[v], (size_t)R * 4); }
            if (L == 2) for (int v = 0; v < NV; v++) if (memcmp(y1[v], ysp[v], (size_t)R * 4)) preeq = 0;
            int lok = binv && e64 <= 1e-6 && ed <= 1e-6 && (L != 2 || preeq); ok &= lok;
            lp += snprintf(line + lp, sizeof line - lp, "  %s %s B-inv %s vs fp64 %.2e vs dense %.2e", lname[L], lok ? "PASS" : "FAIL", binv ? "bit-identical" : "DIFFERS", e64, ed);
            if (L == 2) lp += snprintf(line + lp, sizeof line - lp, " PRE=INL %s", preeq ? "bit-identical" : "DIFFERS");
            for (int v = 0; v < NV; v++) { free(TFv[v]); free(TPv[v]); free(y1[v]); free(yb[v]); }
        }
        for (int v = 0; v < NV; v++) free(ysp[v]);
        printf("%s  %s\n", line, ok ? "PASS" : "FAIL"); fflush(stdout);
        npass += ok; nrun++;
        for (int v = 0; v < NV; v++) { free(xs[v]); free(y64[v]); free(yd[v]); } free(cd); free(sc);
    }
    fclose(f);
    printf("RESULT U12: %d/%d PASS\n", npass, nrun);
    for (int L = 0; L < 3; L++)
        printf("  lane %-9s (%d entries): worst rel L2 vs fp64 %.2e, vs dense %.2e, output hash %016llx, vector-0 B=1 time: tables %.1f ms + apply %.1f ms (real-world, %d threads)\n",
               lname[L], L ? 48 : 4096, worst[L], worstd[L], (unsigned long long)H[L], tb[L] * 1e3, ta[L] * 1e3, nt);
    if (nrun == 0) fprintf(stderr, "u_dtc_r16: no tensors ran; refusing a vacuous pass\n");
    free(ndg); free(P.t); return nrun > 0 && npass == nrun ? 0 : 1;
}
