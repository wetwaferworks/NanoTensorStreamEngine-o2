/* pk_dtc.c - Dense Tensor Compute for plus-one and uniform-control packs, pure C CPU lane, and the
 * Gate 2 parity harness. The DTC lanes read the packed codes straight from the pack bytes:
 *   decomposed (plus-one packs): per activation element x_k, a base table TB[k][j] = x_k * L_j (N entries,
 *     L_j in units) and a 2-entry correction table TC[k][s] = x_k * (s ? +R : -R); a weight costs two
 *     lookups:  y[r] = sum_g qf_g * ( sum_k TB[k][j_k] + sum_k TC[k][s_k] ).  N + 2 entries per element.
 *   full (every pack): one table TF[k][c] = x_k * v(c), 2^bits entries per element, one lookup per weight.
 *   sign-sum (plus-one packs): the base table TB as above, and no per-weight correction lookup. Over a
 *     group, sum_k x_k * s_k * R = R * (2 * P_g - S_g), where S_g is the group's activation sum and P_g the
 *     sum of x_k over the weights whose sign bit is set. P_g is read a nibble at a time from the block's
 *     sign byte: QN[q][m] = sum of x_{4q+i} over the set bits i of m (16 entries per 4 activations), so the
 *     correction costs 2 lookups per 8 weights instead of 8.  N + 4 entries per element, plus S_g.
 * Controls: an fp32 dense GEMV (summed per 128-weight group, then across groups) and an fp64 reference, both on the matrix expanded by the independent row
 * decoder (pk_decode_row). Per tensor PASS: every lane within 1e-6 rel L2 of fp64 and of the dense
 * control, and the B = 3 and B = 2 batched passes equal the B = 1 passes bit for bit. Rows are split
 * over threads with no shared writes and no mutexes, so the output hash does not depend on --threads.
 * Timings are real-world wall time on whatever machine runs it, under whatever load it has.
 * usage: pk_dtc --pack FILE [--threads T] [--tensor i] [--max-tensors N]
 * Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "pk1.h"
#include "pk_thr.h"
#define NV 3
static double now_s(void) { struct timespec t; timespec_get(&t, TIME_UTC); return t.tv_sec + 1e-9 * t.tv_nsec; }
typedef struct {
    const pk_fmt *F; const pk_tensor *T; const uint8_t *cd; const uint16_t *sc; const float *X[NV];
    const float *TB[NV], *TC[NV], *TF[NV], *QN[NV], *SG[NV]; int nb, lane; float *Y[NV]; double *Y64[NV]; float *YD[NV]; int oom;
} ctx;
/* ---- tables ---- */
typedef struct { const pk_fmt *F; const float *x; float *TB, *TC, *TF, *QN; int C; } tctx;
static void tjob(void *p, long lo, long hi) {
    tctx *t = p; const pk_fmt *F = t->F;
    for (long k = lo; k < hi; k++) { float x = t->x[k];
        if (t->TB) { for (int j = 0; j < F->N; j++) t->TB[k * F->N + j] = x * (float)(4 * (2 * j + 1 - F->N)); if (t->TC) { t->TC[k * 2] = x * (float)(-F->R); t->TC[k * 2 + 1] = x * (float)F->R; } }
        if (t->TF) for (int c = 0; c < F->ncodes; c++) t->TF[k * F->ncodes + c] = x * (float)F->val[c]; }
}
/* sign-sum lane: nibble partial sums QN (16 per 4 activations, zero past the row end) and group sums S_g */
static void qjob(void *p, long lo, long hi) {
    tctx *t = p; int C = t->C, NG = (C + PK_G - 1) / PK_G; float *SGp = t->QN + (size_t)((C + 3) / 4) * 16;
    for (long q = lo; q < hi; q++) { float x4[4]; for (int i = 0; i < 4; i++) x4[i] = 4 * q + i < C ? t->x[4 * q + i] : 0.f;
        for (int m = 0; m < 16; m++) { float s = 0; for (int i = 0; i < 4; i++) if (m >> i & 1) s += x4[i]; t->QN[q * 16 + m] = s; }
        if ((4 * q) % PK_G == 0) { int g = (int)(4 * q / PK_G); if (g < NG) { float s = 0; for (int k = g * PK_G; k < C && k < g * PK_G + PK_G; k++) s += t->x[k]; SGp[g] = s; } } }
}
/* ---- DTC apply ---- */
static void ajob(void *p, long lo, long hi) {
    ctx *X = p; const pk_fmt *F = X->F; int C = (int)X->T->cols, NG = (int)X->T->ngr, nb = X->nb, c8[8];
    for (long r = lo; r < hi; r++) {
        float acc[NV] = {0}; const uint8_t *rowc = X->cd + (size_t)r * NG * F->gbytes;
        for (int g = 0; g < NG; g++) {
            float qf = pk_h2f(X->sc[(size_t)r * NG + g]) * F->inv_unit; float sb[NV] = {0}, sc[NV] = {0}; const uint8_t *gp = rowc + (size_t)g * F->gbytes;
            int n = g * PK_G + PK_G <= C ? PK_G : C - g * PK_G;
            for (int b8 = 0; b8 * 8 < n; b8++) {
                if (X->lane == 2) { const uint8_t *bp = gp + b8 * F->bbytes; int nv = n - b8 * 8 < 8 ? n - b8 * 8 : 8; unsigned sg = bp[0] & (nv == 8 ? 0xFFu : (1u << nv) - 1u);
                    pk_u128 v = pk_ld(bp + 1, F->base); unsigned mk = (1u << F->base) - 1; size_t k0 = (size_t)g * PK_G + b8 * 8, q0 = k0 >> 2;
                    for (int t = 0; t < nv; t++) { int j = (int)((unsigned)v & mk); v >>= F->base; for (int b = 0; b < nb; b++) sb[b] += X->TB[b][(k0 + t) * F->N + j]; }
                    for (int b = 0; b < nb; b++) sc[b] += nv > 4 ? X->QN[b][q0 * 16 + (sg & 15)] + X->QN[b][(q0 + 1) * 16 + (sg >> 4)] : X->QN[b][q0 * 16 + (sg & 15)];
                    continue; }
                pk_get_block(F, gp + b8 * F->bbytes, c8);
                for (int t = 0; t < 8 && b8 * 8 + t < n; t++) { size_t k = (size_t)g * PK_G + b8 * 8 + t; int c = c8[t];
                    if (X->lane == 0) { int j = c >> 1, s = c & 1; for (int b = 0; b < nb; b++) { sb[b] += X->TB[b][k * F->N + j]; sc[b] += X->TC[b][k * 2 + s]; } }
                    else for (int b = 0; b < nb; b++) sb[b] += X->TF[b][k * F->ncodes + c]; }
            }
            if (X->lane == 2) for (int b = 0; b < nb; b++) sc[b] = (float)F->R * (2.f * sc[b] - X->SG[b][g]);
            for (int b = 0; b < nb; b++) acc[b] += qf * (X->lane == 1 ? sb[b] : sb[b] + sc[b]);
        }
        for (int b = 0; b < nb; b++) X->Y[b][r] = acc[b];
    }
}
/* ---- references on the independently decoded matrix ---- */
static void rjob(void *p, long lo, long hi) {
    ctx *X = p; int C = (int)X->T->cols, NG = (int)X->T->ngr; float *w = malloc((size_t)C * 4); if (!w) { X->oom = 1; return; }
    for (long r = lo; r < hi; r++) {
        pk_decode_row(X->F, X->cd + (size_t)r * NG * X->F->gbytes, X->sc + (size_t)r * NG, C, w);
        for (int b = 0; b < NV; b++) { double a = 0; float d = 0; const float *x = X->X[b]; for (int k = 0; k < C; k++) a += (double)w[k] * (double)x[k];
            for (int k0 = 0; k0 < C; k0 += PK_G) { float s = 0; for (int k = k0; k < C && k < k0 + PK_G; k++) s += w[k] * x[k]; d += s; }   /* fp32, summed per 128-weight group */
            X->Y64[b][r] = a; X->YD[b][r] = d; }
    }
    free(w);
}
static double rel64(const float *a, const double *r, size_t n) { double e = 0, d = 0; for (size_t i = 0; i < n; i++) { double t = a[i] - r[i]; e += t * t; d += r[i] * r[i]; } return sqrt(e / (d > 0 ? d : 1)); }
static double relf(const float *a, const float *b, size_t n) { double e = 0, d = 0; for (size_t i = 0; i < n; i++) { double t = (double)a[i] - b[i]; e += t * t; d += (double)b[i] * b[i]; } return sqrt(e / (d > 0 ? d : 1)); }
static uint64_t g_rs;
static float frand(void) { uint64_t z = (g_rs += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; z ^= z >> 31; return (float)((z >> 11) * (1.0 / 9007199254740992.0)) * 2.f - 1.f; }
static void *xm(size_t n) { void *p = malloc(n); if (!p) { fprintf(stderr, "out of memory\n"); exit(1); } return p; }   /* harness allocations: fail loudly, never dereference NULL */
int main(int argc, char **argv) {
    const char *pkp = NULL; int nt = 4, only = -1, maxt = 1 << 30;
    for (int i = 1; i < argc; i++) { if (!strcmp(argv[i], "--pack") && i + 1 < argc) pkp = argv[++i]; else if (!strcmp(argv[i], "--threads") && i + 1 < argc) nt = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tensor") && i + 1 < argc) only = atoi(argv[++i]); else if (!strcmp(argv[i], "--max-tensors") && i + 1 < argc) maxt = atoi(argv[++i]);
        else { fprintf(stderr, "usage: pk_dtc --pack FILE [--threads T] [--tensor i] [--max-tensors N]\n"); return 2; } }
    if (!pkp) { fprintf(stderr, "need --pack\n"); return 2; }
    pk_pack P; char why[512]; if (pk_open(&P, pkp, why, sizeof why)) { fprintf(stderr, "%s\n", why); return 1; }
    /* Admission (Crew G audit, 2026-12-10): payload admitted (pk_deep_check) before any lane reads it. */
    if (pk_deep_check(&P, why, sizeof why)) { fprintf(stderr, "%s: %s\n", pkp, why); pk_close(&P); return 1; }
    const pk_fmt *F = &P.F; int S = F->kind == PK_S; char fn[32]; pk_fmt_name(F, fn, sizeof fn);
    printf("pk_dtc: %s pack, generation %016llx, %u tensors, threads %d; table entries per activation: %s%d%s\n", fn, (unsigned long long)P.gen, P.n, nt,
           S ? "decomposed " : "", S ? F->N + 2 : F->ncodes, S ? "" : " (full)");
    if (S) printf("  (full-table lane on the same pack: %d entries; sign-sum lane: %d entries plus one sum per group)\n", F->ncodes, F->N + 4);
    int npass = 0, nrun = 0; double worst[3] = {0, 0, 0}, worstd[3] = {0, 0, 0}; double tb[3] = {0, 0, 0}, ta[3] = {0, 0, 0}; uint64_t H[3] = {PK_FNV0, PK_FNV0, PK_FNV0}; int nl = S ? 3 : 1;
    for (uint32_t i = 0; i < P.n && (int)nrun < maxt; i++) {
        if (only >= 0 && (int)i != only) continue;
        const pk_tensor *T = &P.t[i]; uint8_t *cd; uint16_t *sc; if (pk_read_tensor(&P, T, &cd, &sc)) { fprintf(stderr, "%s: read failed\n", T->name); return 1; }
        int R = (int)T->rows, C = (int)T->cols; ctx X; memset(&X, 0, sizeof X); X.F = F; X.T = T; X.cd = cd; X.sc = sc;
        float *xs[NV]; g_rs = pk_fnv(PK_FNV0, T->name, strlen(T->name));
        for (int b = 0; b < NV; b++) { xs[b] = xm((size_t)C * 4); for (int k = 0; k < C; k++) xs[b][k] = frand(); X.X[b] = xs[b]; X.Y64[b] = xm((size_t)R * 8); X.YD[b] = xm((size_t)R * 4); }
        pk_parallel(nt, R, rjob, &X);
        if (X.oom) { fprintf(stderr, "%s: out of memory in the reference pass\n", T->name); return 1; }
        int ok = 1; char line[1024]; int lp = snprintf(line, sizeof line, "%3u %-44s %6dx%-6d", i, T->name, R, C);
        for (int L = 0; L < nl; L++) {
            int lane = S ? L : 1; X.lane = lane;
            float *tbl[NV][3]; float *y1[NV], *yb[NV];
            size_t nq = (size_t)((C + 3) / 4) * 16 + (size_t)T->ngr;
            for (int b = 0; b < NV; b++) { tbl[b][0] = lane != 1 ? xm((size_t)C * F->N * 4) : NULL; tbl[b][1] = lane == 0 ? xm((size_t)C * 2 * 4) : lane == 2 ? xm(nq * 4) : NULL; tbl[b][2] = lane == 1 ? xm((size_t)C * F->ncodes * 4) : NULL;
                y1[b] = xm((size_t)R * 4); yb[b] = xm((size_t)R * 4); }
            /* B = 1 passes, vector 0 timed */
            for (int b = 0; b < NV; b++) {
                double t1 = now_s(); tctx tc = {F, xs[b], tbl[b][0], lane == 0 ? tbl[b][1] : NULL, tbl[b][2], lane == 2 ? tbl[b][1] : NULL, C}; pk_parallel(nt, C, tjob, &tc);
                if (lane == 2) pk_parallel(nt, (C + 3) / 4, qjob, &tc);
                double t2 = now_s();
                X.nb = 1; X.TB[0] = tbl[b][0]; X.TC[0] = tbl[b][1]; X.TF[0] = tbl[b][2]; X.QN[0] = tbl[b][1]; X.SG[0] = tbl[b][1] + (size_t)((C + 3) / 4) * 16; X.Y[0] = y1[b]; pk_parallel(nt, R, ajob, &X); double t3 = now_s();
                if (b == 0) { tb[L] += t2 - t1; ta[L] += t3 - t2; }
            }
            /* batched B = 3 and B = 2 */
            int binv = 1;
            for (int B = NV; B >= 2; B--) { X.nb = B; for (int b = 0; b < B; b++) { X.TB[b] = tbl[b][0]; X.TC[b] = tbl[b][1]; X.TF[b] = tbl[b][2]; X.QN[b] = tbl[b][1]; X.SG[b] = tbl[b][1] + (size_t)((C + 3) / 4) * 16; X.Y[b] = yb[b]; }
                pk_parallel(nt, R, ajob, &X); for (int b = 0; b < B; b++) if (memcmp(yb[b], y1[b], (size_t)R * 4)) binv = 0; }
            double e64 = 0, ed = 0; for (int b = 0; b < NV; b++) { double a = rel64(y1[b], X.Y64[b], R), d = relf(y1[b], X.YD[b], R); if (a > e64) e64 = a; if (d > ed) ed = d; H[L] = pk_fnv(H[L], y1[b], (size_t)R * 4); }
            if (e64 > worst[L]) worst[L] = e64;
            if (ed > worstd[L]) worstd[L] = ed;
            int lok = binv && e64 <= 1e-6 && ed <= 1e-6; ok &= lok;
            lp += snprintf(line + lp, sizeof line - lp, "  %s %s B-inv %s vs fp64 %.2e vs dense %.2e", lane == 0 ? "dec" : lane == 1 ? "full" : "sgn", lok ? "PASS" : "FAIL", binv ? "bit-identical" : "DIFFERS", e64, ed);
            for (int b = 0; b < NV; b++) { free(tbl[b][0]); free(tbl[b][1]); free(tbl[b][2]); free(y1[b]); free(yb[b]); }
        }
        double edc = 0; for (int b = 0; b < NV; b++) { double d = 0, n2 = 0; for (int r = 0; r < R; r++) { double t = X.YD[b][r] - X.Y64[b][r]; d += t * t; n2 += X.Y64[b][r] * X.Y64[b][r]; } d = sqrt(d / (n2 > 0 ? n2 : 1)); if (d > edc) edc = d; }
        printf("%s  (dense vs fp64 %.2e)  %s\n", line, edc, ok ? "PASS" : "FAIL"); fflush(stdout);
        npass += ok; nrun++;
        for (int b = 0; b < NV; b++) { free(xs[b]); free(X.Y64[b]); free(X.YD[b]); } free(cd); free(sc);
    }
    printf("RESULT %s: %d/%d PASS\n", fn, npass, nrun);
    for (int L = 0; L < nl; L++) { int lane = S ? L : 1;
        printf("  lane %-4s (%d entries): worst rel L2 vs fp64 %.2e, vs dense %.2e, output hash %016llx, vector-0 B=1 time: tables %.1f ms + apply %.1f ms (real-world, %d threads)\n",
               lane == 0 ? "dec" : lane == 1 ? "full" : "sgn", lane == 0 ? F->N + 2 : lane == 1 ? F->ncodes : F->N + 4, worst[L], worstd[L], (unsigned long long)H[L], tb[L] * 1e3, ta[L] * 1e3, nt); }
    if (nrun == 0) fprintf(stderr, "pk_dtc: no tensors ran; refusing a vacuous pass\n");
    pk_close(&P); return nrun > 0 && npass == nrun ? 0 : 1;
}
