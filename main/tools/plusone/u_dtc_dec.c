/* u_dtc_dec.c - the UDEC Dense Tensor Compute lane (see u_dtc_sgn.c) applied to JD's decimal packs (UDEC8 / UDEC12 /
 * UDEC16, u_dec.h), pure C CPU, with a full-table CPU lane, a Split DTC lane, and the same parity harness beside it.
 * The packs are opened read-only ("rb") and never written.
 *
 * Why it applies. A UDEC code is a signed decimal count in offset binary, c in 0 .. 2*hmax with h = c - hmax, and the
 * decoded weight is (h / step) * sd over a 128-weight group with one binary16 scale sd. For an activation x_k the
 * full table is TF[k][c] = x_k * (c - hmax), 2*hmax + 1 entries per activation (199 / 1999 / 19999), and a group sums as
 *     y[r] = sum_g (sd_g / step) * sum_k TF[k][c_k].
 * But h is a count of decimal digits, h = sum over places of digit * place, so the table factors by digit place:
 * TP[p][k*10 + d] = x_k * place_p * d for digit d in 0 .. 9, with places {10, 1} (UDEC8), {100, 10, 1} (UDEC12) or
 * {1000, 100, 10, 1} (UDEC16): 10 * nplaces entries per activation (20 / 30 / 40) instead of 199 / 1999 / 19999.
 * Per-code digit and sign lookups are precomputed once over c in 0 .. 2*hmax (sign = h < 0 ? -1 : +1; h == 0 has
 * all-zero digits, so its sign never contributes), and per weight the Split DTC lane sums
 *     sb += sgn[c] * sum_p TP[p][k*10 + dig_p[c]],      y[r] = sum_g (sd_g / step) * sb,
 * the group scale applied once per group, exactly as in the measured Split DTC prototype. For UDEC16 the full
 * table is 19999 entries per activation (about 508 MiB per vector at C = 6656); it is still run, but if its
 * allocation fails the lane is reported skipped for that tensor and the Split DTC lane carries the tensor alone.
 *   lane full    : one table TF[k][c] = x_k * (c - hmax), 2*hmax + 1 entries per activation, one lookup per weight.
 *   lane Split DTC: TP digit-place tables, 10 * nplaces entries per activation, nplaces lookups per weight.
 *   lane Split V5 : the bases-only form of Split DTC (directive 2026-12-10 section 7, from the table-minimization
 * investigation): TB[k*nplaces + p] = x_k * place_p, nplaces entries per activation; per weight it sums
 * sgn[c] * sum_p TB * digit, performing at apply time the very multiply (base * digit) the Split DTC build
 * performs at build time, with the same operands in the same order, so its outputs must equal the Split DTC
 * lane's bit for bit. That equality is checked per tensor (memcmp against the Split DTC outputs) and required
 * for the lane's PASS; a difference is reported, never smoothed over.
 * Controls: an fp32 dense GEMV on the matrix expanded by u_dec.h's own ud_decode_row (summed per 128-weight group) and an
 * fp64 reference on the same matrix. Per tensor PASS: each lane that ran within 1e-6 rel L2 of fp64 and of the dense
 * control, and the B = 3 and B = 2 batched passes equal the B = 1 passes bit for bit. Rows are split over threads with
 * no shared writes and no mutexes (pk_thr.h), so the output hash does not depend on --threads. Timings are real-world
 * wall time, vector 0, B = 1.
 * Build: gcc -O2 -std=gnu11 -o u_dtc_dec.exe u_dtc_dec.c -lm   (u_dec.h, the UDEC pack header, sits beside this file; the root build makes it)
 * usage: u_dtc_dec --pack FILE.nq2 [--threads T] [--tensor i] [--max-tensors N]
 *
 * Scale formats (Second Integration Directive section 3, Crew K): tensors are read through
 * ud_read_tensor_f32, the format-aware read, and the lanes carry binary32 scales. An sfmt 1
 * payload is widened exactly (every binary16 is a binary32), so the group multiplier each lane
 * computes is the very float the binary16 read produced before this wiring - the lanes' sfmt 1
 * outputs are unchanged bit for bit (the make-check output hashes stand as the regression
 * record). An sfmt 2 payload executes with its exact stored scales; nothing narrows them back
 * to binary16 anywhere in this tool.
 * Direction by JD. Implementation by Elfie (Muse Wonder). */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "u_dec.h"
#include "pk_thr.h"
#define NV 3
static double now_s(void) { struct timespec t; timespec_get(&t, TIME_UTC); return t.tv_sec + 1e-9 * t.tv_nsec; }
typedef struct { int bits, hmax, NP, NC, C; const int *places; const float *x; float *TF, *TP, *TB; } tctx;
typedef struct { int bits, hmax, step, NP, NC, C, NG, lane, nb; const uint8_t *cd; const float *sc; const float *sg; const uint8_t *dg; const float *TF[NV], *TP[NV], *TB[NV]; float *Y[NV]; } actx;
typedef struct { int bits, C, NG; const uint8_t *cd; const float *sc; const float *X[NV]; double *Y64[NV]; float *YD[NV]; int oom; } rctx;
/* tables: TF per activation (full), TP per activation (digit places, (k * NP + p) * 10 + d),
 * TB per activation (Split V5 bases only, k * NP + p) */
static void tjob(void *p, long lo, long hi) {
    tctx *t = p;
    for (long k = lo; k < hi; k++) { float x = t->x[k];
        if (t->TF) for (int c = 0; c < t->NC; c++) t->TF[k * t->NC + c] = x * (float)(c - t->hmax);
        if (t->TP) for (int pl = 0; pl < t->NP; pl++) { float base = x * (float)t->places[pl];
            for (int d = 0; d < 10; d++) t->TP[(k * t->NP + pl) * 10 + d] = base * (float)d; }
        if (t->TB) for (int pl = 0; pl < t->NP; pl++) t->TB[k * t->NP + pl] = x * (float)t->places[pl]; }
}
static void ajob(void *p, long lo, long hi) {
    actx *X = p; int bits = X->bits, C = X->C, NG = X->NG, NP = X->NP, nb = X->nb, GB = ud_gbytes(bits);
    for (long r = lo; r < hi; r++) {
        float acc[NV] = {0}; const uint8_t *rowc = X->cd + (size_t)r * NG * GB;
        for (int g = 0; g < NG; g++) {
            float gm = X->sc[(size_t)r * NG + g] / (float)X->step; float sb[NV] = {0}; const uint8_t *gp = rowc + (size_t)g * GB;
            int n = g * UP_G + UP_G <= C ? UP_G : C - g * UP_G;
            for (int kk = 0; kk < n; kk++) { unsigned c = ud_get(bits, gp, kk); size_t k = (size_t)g * UP_G + kk;
                if (X->lane == 1) { const uint8_t *dp = X->dg + (size_t)c * NP; float sg = X->sg[c];
                    for (int v = 0; v < nb; v++) { float s = 0; for (int pl = 0; pl < NP; pl++) s += X->TP[v][(k * NP + pl) * 10 + dp[pl]]; sb[v] += sg * s; }
                } else if (X->lane == 2) { const uint8_t *dp = X->dg + (size_t)c * NP; float sg = X->sg[c];
                    for (int v = 0; v < nb; v++) { float s = 0; for (int pl = 0; pl < NP; pl++) s += X->TB[v][k * NP + pl] * (float)dp[pl]; sb[v] += sg * s; }
                } else {
                    for (int v = 0; v < nb; v++) sb[v] += X->TF[v][k * X->NC + c];
                }
            }
            for (int v = 0; v < nb; v++) acc[v] += gm * sb[v];
        }
        for (int v = 0; v < nb; v++) X->Y[v][r] = acc[v];
    }
}
static void rjob(void *p, long lo, long hi) {
    rctx *X = p; int C = X->C, NG = X->NG, GB = ud_gbytes(X->bits); float *w = malloc((size_t)C * 4); if (!w) { X->oom = 1; return; }
    for (long r = lo; r < hi; r++) {
        ud_decode_row_f32(X->cd + (size_t)r * NG * GB, X->sc + (size_t)r * NG, C, X->bits, w);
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
        else { fprintf(stderr, "usage: u_dtc_dec --pack FILE.nq2 [--threads T] [--tensor i] [--max-tensors N]\n"); return 2; } }
    if (!pkp) { fprintf(stderr, "need --pack\n"); return 2; }
    ud_pack P; char why[512]; if (ud_open(&P, pkp, why, sizeof why)) { fprintf(stderr, "%s\n", why); return 1; }
    /* Admission (Crew G audit, 2026-12-10): the lanes index tables by raw code, so the payload is
     * admitted (ud_deep_check: code ranges, finite scales, generation hash) before any read. */
    if (ud_deep_check(&P, why, sizeof why)) { fprintf(stderr, "%s: %s\n", pkp, why); ud_close(&P); return 1; }
    int bits = P.bits, hmax = ud_hmax(bits), step = ud_step(bits), NP = ud_nplaces(bits), NC = 2 * hmax + 1, NE = 10 * NP;
    int places[4] = {0, 0, 0, 0}; for (int pl = 0, pw = 1; pl < NP; pl++) { places[NP - 1 - pl] = pw; pw *= 10; }
    /* per-code digit and sign lookups, built once over c in 0 .. 2*hmax and shared by every vector and tensor */
    float *lsg = malloc((size_t)(unsigned)NC * sizeof(float)); uint8_t *ldg = malloc((size_t)(unsigned)NC * (unsigned)NP);
    if (!lsg || !ldg) { fprintf(stderr, "out of memory building the digit lookups\n"); free(lsg); free(ldg); ud_close(&P); return 1; }
    for (int c = 0; c < NC; c++) { int h = c - hmax, a = h < 0 ? -h : h; lsg[c] = h < 0 ? -1.f : 1.f;
        for (int pl = 0; pl < NP; pl++) ldg[(size_t)c * NP + pl] = (uint8_t)((a / places[pl]) % 10); }
    printf("u_dtc_dec: UDEC%d pack (sfmt %d), generation %016llx, %u tensors, threads %d; table entries per activation: full %d, Split DTC %d (%d places x 10), Split V5 %d (bases only); controls: fp64 reference + fp32 dense (ud_decode_row_f32)\n",
           bits, P.sfmt,
           (unsigned long long)P.gen, P.n, nt, NC, NE, NP, NP);
    if (bits == 16) printf("  note: the UDEC16 full table is %d entries per activation, %.1f MiB per vector at C = 6656; if that allocation fails the full lane is skipped per tensor and the Split DTC lane runs alone\n",
                           NC, (double)NC * 6656 * 4 / 1048576.0);
    int npass = 0, nrun = 0, lrun[3] = {0, 0, 0}, lskip[3] = {0, 0, 0}; double worst[3] = {0, 0, 0}, worstd[3] = {0, 0, 0}, tb[3] = {0, 0, 0}, ta[3] = {0, 0, 0}; uint64_t H[3] = {UP_FNV0, UP_FNV0, UP_FNV0};
    const char *lname[3] = {"full", "Split DTC", "Split V5"};
    for (uint32_t i = 0; i < P.n && nrun < maxt; i++) {
        if (only >= 0 && (int)i != only) continue;
        const ud_tensor *T = &P.t[i]; int R = (int)T->rows, C = (int)T->cols, NG = (int)T->ngr;
        if ((uint32_t)NG != (T->cols + UP_G - 1) / UP_G || T->cbytes != (uint64_t)R * NG * ud_gbytes(bits) || T->sbytes != (uint64_t)R * NG * (uint64_t)ud_sbytes_pg(P.sfmt)) { fprintf(stderr, "%s: sizes do not match its shape\n", T->name); free(lsg); free(ldg); ud_close(&P); return 1; }
        uint8_t *cd; float *sc;
        if (ud_read_tensor_f32(&P, T, &cd, &sc)) { fprintf(stderr, "%s: read failed\n", T->name); free(lsg); free(ldg); ud_close(&P); return 1; }
        float *xs[NV]; double *y64[NV]; float *yd[NV]; g_rs = up_fnv(UP_FNV0, T->name, strlen(T->name));
        rctx RC = {bits, C, NG, cd, sc, {0}, {0}, {0}};
        for (int v = 0; v < NV; v++) { xs[v] = xm((size_t)C * 4); for (int k = 0; k < C; k++) xs[v][k] = frand(); y64[v] = xm((size_t)R * 8); yd[v] = xm((size_t)R * 4); RC.X[v] = xs[v]; RC.Y64[v] = y64[v]; RC.YD[v] = yd[v]; }
        pk_parallel(nt, R, rjob, &RC);
        if (RC.oom) { fprintf(stderr, "%s: out of memory in the reference pass\n", T->name); free(lsg); free(ldg); ud_close(&P); return 1; }
        int ok = 1; char line[1024]; int lp = snprintf(line, sizeof line, "%3u %-44s %6dx%-6d", i, T->name, R, C);
        float *ysp[NV] = {0};   /* the Split DTC lane's B = 1 outputs, kept so Split V5 is checked against them bit for bit */
        for (int L = 0; L < 3; L++) {   /* L 0 = full, L 1 = Split DTC, L 2 = Split V5 (bases only) */
            float *TFv[NV], *TPv[NV], *TBv[NV], *y1[NV], *yb[NV]; int skipped = 0;
            for (int v = 0; v < NV; v++) { TFv[v] = L == 0 ? malloc((size_t)C * NC * 4) : NULL; TPv[v] = L == 1 ? malloc((size_t)C * NE * 4) : NULL; TBv[v] = L == 2 ? malloc((size_t)C * NP * 4) : NULL; y1[v] = NULL; yb[v] = NULL; if ((L == 0 && !TFv[v]) || (L == 1 && !TPv[v]) || (L == 2 && !TBv[v])) skipped = 1; }
            if (skipped) {   /* only the full table can plausibly fail; never crash, the other lanes still run */
                for (int v = 0; v < NV; v++) { free(TFv[v]); free(TPv[v]); free(TBv[v]); }
                lskip[L]++;
                lp += snprintf(line + lp, sizeof line - lp, "  %s lane skipped (table too large)", lname[L]);
                continue;
            }
            for (int v = 0; v < NV; v++) { y1[v] = xm((size_t)R * 4); yb[v] = xm((size_t)R * 4); }
            actx A = {bits, hmax, step, NP, NC, C, NG, L, 1, cd, sc, lsg, ldg, {0}, {0}, {0}, {0}};
            for (int v = 0; v < NV; v++) {
                double t1 = now_s(); tctx tc = {bits, hmax, NP, NC, C, places, xs[v], TFv[v], TPv[v], TBv[v]}; pk_parallel(nt, C, tjob, &tc);
                double t2 = now_s();
                A.nb = 1; A.TF[0] = TFv[v]; A.TP[0] = TPv[v]; A.TB[0] = TBv[v]; A.Y[0] = y1[v]; pk_parallel(nt, R, ajob, &A); double t3 = now_s();
                if (v == 0) { tb[L] += t2 - t1; ta[L] += t3 - t2; }
            }
            int binv = 1;
            for (int B = NV; B >= 2; B--) { A.nb = B; for (int v = 0; v < B; v++) { A.TF[v] = TFv[v]; A.TP[v] = TPv[v]; A.TB[v] = TBv[v]; A.Y[v] = yb[v]; }
                pk_parallel(nt, R, ajob, &A); for (int v = 0; v < B; v++) if (memcmp(yb[v], y1[v], (size_t)R * 4)) binv = 0; }
            double e64 = 0, ed = 0; for (int v = 0; v < NV; v++) { double a = rel64(y1[v], y64[v], R), d = relf(y1[v], yd[v], R); if (a > e64) e64 = a; if (d > ed) ed = d; H[L] = up_fnv(H[L], y1[v], (size_t)R * 4); }
            if (e64 > worst[L]) worst[L] = e64;
            if (ed > worstd[L]) worstd[L] = ed;
            int v5eq = 1;
            if (L == 1) for (int v = 0; v < NV; v++) { ysp[v] = xm((size_t)R * 4); memcpy(ysp[v], y1[v], (size_t)R * 4); }
            if (L == 2 && ysp[0]) for (int v = 0; v < NV; v++) if (memcmp(y1[v], ysp[v], (size_t)R * 4)) v5eq = 0;
            int lok = binv && e64 <= 1e-6 && ed <= 1e-6 && (L != 2 || v5eq); ok &= lok; lrun[L]++;
            lp += snprintf(line + lp, sizeof line - lp, "  %s %s B-inv %s vs fp64 %.2e vs dense %.2e", lname[L], lok ? "PASS" : "FAIL", binv ? "bit-identical" : "DIFFERS", e64, ed);
            if (L == 2) lp += snprintf(line + lp, sizeof line - lp, " V5=V0 %s", ysp[0] ? (v5eq ? "bit-identical" : "DIFFERS") : "unchecked (Split DTC skipped)");
            for (int v = 0; v < NV; v++) { free(TFv[v]); free(TPv[v]); free(TBv[v]); free(y1[v]); free(yb[v]); }
        }
        for (int v = 0; v < NV; v++) free(ysp[v]);
        printf("%s  %s\n", line, ok ? "PASS" : "FAIL"); fflush(stdout);
        npass += ok; nrun++;
        for (int v = 0; v < NV; v++) { free(xs[v]); free(y64[v]); free(yd[v]); } free(cd); free(sc);
    }
    printf("RESULT UDEC%d: %d/%d PASS\n", bits, npass, nrun);
    for (int L = 0; L < 3; L++) {
        int ent = L == 0 ? NC : L == 1 ? NE : NP;
        if (!lrun[L]) printf("  lane %-9s (%d entries): skipped on every tensor (table too large), no tensors checked\n", lname[L], ent);
        else printf("  lane %-9s (%d entries): worst rel L2 vs fp64 %.2e, vs dense %.2e, output hash %016llx, vector-0 B=1 time: tables %.1f ms + apply %.1f ms (real-world, %d threads)%s\n",
                    lname[L], ent, worst[L], worstd[L], (unsigned long long)H[L], tb[L] * 1e3, ta[L] * 1e3, nt, lskip[L] ? " (skipped on some tensors: table too large)" : "");
    }
    if (nrun == 0) fprintf(stderr, "u_dtc_dec: no tensors ran; refusing a vacuous pass\n");
    free(lsg); free(ldg); ud_close(&P); return nrun > 0 && npass == nrun ? 0 : 1;
}
