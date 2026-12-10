/* pk_mixstat.c - lane 2 (mixed packs): per-tensor weight statistics and exact weight error of every
 * given pack against the bf16 checkpoint, so any per-tensor mix of formats can be scored for Gate 1
 * (weight rel L2 and bits per weight) without writing a pack per mix.
 * Packs are opened read-only: --upack takes a U-series pack (flag 8, u_pack.h), --ppack a plus-one
 * family pack (flag 16, pk1.h). Both are decoded exactly as their readers decode them.
 * Output TSV, one line per tensor: name, class, rows, cols, weights, sum w^2, kurtosis (n sum w^4 / (sum w^2)^2),
 * mean group crest (absmax / rms over 128-weight groups), share of groups with crest above 6, then
 * per pack: code+scale bytes and sum of squared error. Rows are split over threads, each thread
 * owns its own accumulators and they are summed in a fixed order, so the output does not depend
 * on --threads. No mutexes.
 * usage: pk_mixstat --ckpt DIR --out FILE.tsv [--upack FILE]... [--ppack FILE]... [--threads T] [--max-tensors N]
 * Pure C. Direction by JD. Lane 2 implementation by Douglas, built with Grok Bot. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "loader.h"
#include "forward.h"
#include "pk1.h"
#include "u_pack.h"
#include "pk_thr.h"
#define MAXP 12
#define MAXT 64
static double now_s(void) { struct timespec t; timespec_get(&t, TIME_UTC); return t.tv_sec + 1e-9 * t.tv_nsec; }
static const char *leaf_of(char t, int j) {
    if (t == 'M') return j == 0 ? "in_proj" : j == 1 ? "out_proj" : NULL;
    if (t == '-') return j == 0 ? "up_proj" : j == 1 ? "down_proj" : NULL;
    static const char *a[4] = {"q_proj", "k_proj", "v_proj", "o_proj"}; return j < 4 ? a[j] : NULL;
}
static int nslots(char t) { return t == '*' ? 4 : 2; }
static const char *cls_of(const char *leaf) { if (!strcmp(leaf, "in_proj")) return "mamba_in_proj"; if (!strcmp(leaf, "out_proj")) return "mamba_out_proj"; if (!strcmp(leaf, "up_proj")) return "mlp_up_proj"; if (!strcmp(leaf, "down_proj")) return "mlp_down_proj"; return "attention"; }
typedef struct { int isu, bits; up_pack U; pk_pack P; char tag[16]; } src;
static src g_S[MAXP]; static int g_n = 0;
typedef struct { const float *w; int R, C, NG; uint8_t *cd[MAXP]; uint16_t *sc[MAXP]; int nthr; double ss[MAXT], s4[MAXT], crest[MAXT], err[MAXT][MAXP]; long nhi[MAXT], ngrp[MAXT]; } job;
static void run(void *p, long lo, long hi) {
    job *J = p; int ti = 0; /* pk_parallel splits rows at lo = R * t / nthr */
    for (int t = 0; t < J->nthr; t++) if ((long)J->R * t / J->nthr == lo) { ti = t; break; }
    float *dec = malloc((size_t)J->C * 4); double ss = 0, s4 = 0, cr = 0, er[MAXP] = {0}; long nh = 0, ng = 0;
    for (long r = lo; r < hi; r++) {
        const float *w = J->w + (size_t)r * J->C;
        for (int g = 0; g < J->NG; g++) { int k0 = g * PK_G, n = k0 + PK_G <= J->C ? PK_G : J->C - k0; double q = 0, m = 0;
            for (int k = k0; k < k0 + n; k++) { double a = w[k], a2 = a * a; q += a2; s4 += a2 * a2; if (fabs(a) > m) m = fabs(a); }
            ss += q; if (q > 0) { double c = m / sqrt(q / n); cr += c; ng++; if (c > 6.0) nh++; } }
        for (int s = 0; s < g_n; s++) {
            if (g_S[s].isu) up_decode_row(J->cd[s] + (size_t)r * J->NG * up_gbytes(g_S[s].bits), J->sc[s] + (size_t)r * J->NG, J->C, g_S[s].bits, dec);
            else pk_decode_row(&g_S[s].P.F, J->cd[s] + (size_t)r * J->NG * g_S[s].P.F.gbytes, J->sc[s] + (size_t)r * J->NG, J->C, dec);
            double e = 0; for (int k = 0; k < J->C; k++) { double d = (double)w[k] - (double)dec[k]; e += d * d; } er[s] += e;
        }
    }
    J->ss[ti] = ss; J->s4[ti] = s4; J->crest[ti] = cr; J->nhi[ti] = nh; J->ngrp[ti] = ng; for (int s = 0; s < g_n; s++) J->err[ti][s] = er[s];
    free(dec);
}
static int read_at(const char *path, uint64_t off, void *buf, uint64_t n) {
    FILE *f = fopen(path, "rb"); if (!f) return -1;
    int bad = pk_seek(f, (long long)off, SEEK_SET) || fread(buf, 1, (size_t)n, f) != (size_t)n; fclose(f); return bad ? -1 : 0;
}
int main(int argc, char **argv) {
    const char *ckpt = NULL, *out = NULL; int nt = 4, maxt = 1 << 30; char why[512];
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--ckpt") && i + 1 < argc) ckpt = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) nt = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-tensors") && i + 1 < argc) maxt = atoi(argv[++i]);
        else if ((!strcmp(argv[i], "--upack") || !strcmp(argv[i], "--ppack")) && i + 1 < argc && g_n < MAXP) {
            src *S = &g_S[g_n]; S->isu = argv[i][2] == 'u'; const char *p = argv[++i];
            /* Admission (Crew G audit, 2026-12-10): payload admitted (deep check) before any row is decoded. */
            if (S->isu) { if (up_open(&S->U, p, why, sizeof why)) { fprintf(stderr, "--upack: %s\n", why); return 2; } if (up_deep_check(&S->U, why, sizeof why)) { fprintf(stderr, "--upack: %s\n", why); return 2; } S->bits = S->U.bits; snprintf(S->tag, sizeof S->tag, "U%d", S->bits); }
            else { if (pk_open(&S->P, p, why, sizeof why)) { fprintf(stderr, "--ppack: %s\n", why); return 2; } if (pk_deep_check(&S->P, why, sizeof why)) { fprintf(stderr, "--ppack: %s\n", why); return 2; } S->bits = S->P.F.bits; { char tb[16]; pk_fmt_name(&S->P.F, tb, sizeof tb); memcpy(S->tag, tb, sizeof tb); } }
            g_n++; }
        else { fprintf(stderr, "usage: pk_mixstat --ckpt DIR --out FILE.tsv [--upack FILE]... [--ppack FILE]... [--threads T] [--max-tensors N]\n"); return 2; } }
    if (!ckpt || !out || g_n == 0) { fprintf(stderr, "need --ckpt, --out and at least one pack\n"); return 2; }
    if (nt < 1) nt = 1; if (nt > MAXT) nt = MAXT;
    if (pk_exists(out)) { fprintf(stderr, "refusing: %s exists\n", out); return 1; } FILE *f = fopen(out, "w"); if (!f) { fprintf(stderr, "cannot create %s\n", out); return 1; }
    nemo_checkpoint cp; if (nemo_checkpoint_open(&cp, ckpt)) { fprintf(stderr, "cannot open checkpoint %s\n", ckpt); return 1; }
    fprintf(f, "tensor\tclass\trows\tcols\tweights\tsumsq\tkurtosis\tcrest_mean\tcrest_gt6_share"); for (int s = 0; s < g_n; s++) fprintf(f, "\tbytes_%s\terr2_%s", g_S[s].tag, g_S[s].tag); fprintf(f, "\n");
    double t0 = now_s(); int done = 0;
    for (int l = 0; l < NEMO_LAYERS && done < maxt; l++) { char ty = nemo_layer_type(l); for (int j = 0; j < nslots(ty) && done < maxt; j++) {
        char nm[160]; snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.%s.weight", l, leaf_of(ty, j));
        const nemo_tensor_info *ti = nemo_find(&cp, nm); if (!ti || !ti->is_bf16) { fprintf(stderr, "%s missing or not bf16\n", nm); return 1; }
        int C = (int)ti->shape[ti->ndim - 1], R = (int)(ti->count / C), NG = (C + PK_G - 1) / PK_G;
        static job J; memset(&J, 0, sizeof J); J.R = R; J.C = C; J.NG = NG; J.nthr = nt < R ? nt : R;
        uint64_t by[MAXP];
        for (int s = 0; s < g_n; s++) {
            uint64_t coff, cb, soff, sb; const char *path;
            if (g_S[s].isu) { const up_tensor *T = up_find(&g_S[s].U, nm); if (!T || T->rows != (uint32_t)R || T->cols != (uint32_t)C) { fprintf(stderr, "%s: not in %s or wrong shape\n", nm, g_S[s].tag); return 1; } coff = T->coff; cb = T->cbytes; soff = T->soff; sb = T->sbytes; path = g_S[s].U.path; }
            else { const pk_tensor *T = pk_find(&g_S[s].P, nm); if (!T || T->rows != (uint32_t)R || T->cols != (uint32_t)C) { fprintf(stderr, "%s: not in %s or wrong shape\n", nm, g_S[s].tag); return 1; } coff = T->coff; cb = T->cbytes; soff = T->soff; sb = T->sbytes; path = g_S[s].P.path; }
            J.cd[s] = malloc((size_t)cb); J.sc[s] = malloc((size_t)sb);
            if (!J.cd[s] || !J.sc[s] || read_at(path, coff, J.cd[s], cb) || read_at(path, soff, J.sc[s], sb)) { fprintf(stderr, "%s: read failed in %s\n", nm, g_S[s].tag); return 1; }
            by[s] = cb + sb;
        }
        float *w = nemo_load_f32(&cp, ti); if (!w) { fprintf(stderr, "%s: load failed\n", nm); return 1; } J.w = w;
        pk_parallel(J.nthr, R, run, &J);
        double ss = 0, s4 = 0, cr = 0, er[MAXP] = {0}; long nh = 0, ng = 0;
        for (int t = 0; t < J.nthr; t++) { ss += J.ss[t]; s4 += J.s4[t]; cr += J.crest[t]; nh += J.nhi[t]; ng += J.ngrp[t]; for (int s = 0; s < g_n; s++) er[s] += J.err[t][s]; }
        double n = (double)R * C;
        fprintf(f, "%s\t%s\t%d\t%d\t%.0f\t%.17g\t%.6f\t%.6f\t%.6f", nm, cls_of(leaf_of(ty, j)), R, C, n, ss, n * s4 / (ss * ss), ng ? cr / ng : 0.0, ng ? (double)nh / ng : 0.0);
        for (int s = 0; s < g_n; s++) fprintf(f, "\t%llu\t%.17g", (unsigned long long)by[s], er[s]);
        fprintf(f, "\n"); fflush(f);
        fprintf(stderr, "[%6.0f s] %3d %s %dx%d", now_s() - t0, done + 1, nm, R, C); for (int s = 0; s < g_n; s++) fprintf(stderr, " %s %.5f", g_S[s].tag, sqrt(er[s] / ss)); fprintf(stderr, "\n");
        free(w); for (int s = 0; s < g_n; s++) { free(J.cd[s]); free(J.sc[s]); }
        done++; } }
    fclose(f); printf("pk_mixstat: %d tensors, %d packs, %.0f s\n", done, g_n, now_s() - t0);
    nemo_checkpoint_close(&cp); /* exit-path cleanup (code review 2026-12-10): the loader index was never released */
    return 0;
}