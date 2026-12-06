/* pk_lane3.c - lane 3 (scratch): where does the r = 1/2 plus-one shape (17 / 65 / 257 values, zero and
 * +-max on the grid) earn anything? Rel L2 (double) of every shape at every rung against the U-recipe
 * base (U4 / U6 / U8) and the same-size uniform control (U5 / U7 / U9), on:
 *   weights: sampled rows of real Little Nemo projections, dense, magnitude-pruned per row (50 / 75 /
 *            90%), 2:4 structured, and clipped per row at the 99th / 99.9th |w| percentile;
 *   activations and KV: a pk_lane3_cap record file (relu^2 MLP hidden, Mamba and attention mixer
 *            outputs, normed layer inputs, residual stream, K and V per token and per channel).
 * Groups of 128 with one f16 absmax scale, the pack recipe (pk1.h). The reference of each item is the
 * item itself (pruned or clipped tensors are their own reference). Rows are split over threads; each row
 * owns its accumulators and totals are summed in row order, so the output is identical at any thread count.
 * usage: pk_lane3 [--ckpt DIR] [--acts FILE] [--threads 4] [--rows 1024]   (TSV on stdout)
 * Direction by JD. Lane 3 by Seven, built with Grok Bot by SpaceX. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "loader.h"
#include "forward.h"
#include "pk1.h"
#include "pk_thr.h"

#define NF 15
static const char *fname[NF] = {"U4", "S5:1/4", "S5:3/8", "S5:1/2", "U5", "U6", "S7:1/4", "S7:3/8", "S7:1/2", "U7", "U8", "S9c:1/4", "S9c:3/8", "S9c:1/2", "U9"};
static pk_fmt FM[NF]; static int ubase[NF];
static uint64_t HASH = 1469598103934665603ull;
static void hadd(const void *p, size_t n) { const uint8_t *b = p; for (size_t i = 0; i < n; i++) { HASH ^= b[i]; HASH *= 1099511628211ull; } }

/* U-recipe integer grid at 4 / 6 / 8 bits (u_pack rule: s = absmax / qmax, f16, round to nearest) */
static void ub_quant(int bits, const float *w, int cols, float *d) {
    int qmax = (1 << (bits - 1)) - 1;
    for (int g0 = 0; g0 < cols; g0 += PK_G) {
        int n = cols - g0 < PK_G ? cols - g0 : PK_G; float m = 0.f;
        for (int k = 0; k < n; k++) { float a = fabsf(w[g0 + k]); if (a > m) m = a; }
        float s = m > 0.f ? m / (float)qmax : 1.f, sd = pk_h2f(pk_f2h(s));
        for (int k = 0; k < n; k++) {
            if (!(sd > 0.f)) { d[g0 + k] = 0.f; continue; }
            float q = rintf(w[g0 + k] / sd); if (q > qmax) q = (float)qmax; if (q < -qmax) q = (float)-qmax; d[g0 + k] = q * sd;
        }
    }
}
typedef struct { const float *X; long R; int C; double *E, *EZ, *N2, *RR; long *EX, *NZ; } rjob;
static void rows_fn(void *p, long lo, long hi) {
    rjob *J = p; int C = J->C, NG = (C + PK_G - 1) / PK_G;
    uint8_t *cd = malloc((size_t)NG * 16 * 9); uint16_t *sc = malloc((size_t)NG * 2); float *d = malloc((size_t)C * 4);
    for (long r = lo; r < hi; r++) {
        const float *x = J->X + (size_t)r * C; double n2 = 0; long nz = 0;
        if (!pk_row_ok(x, C)) { J->N2[r] = -1; continue; }
        for (int k = 0; k < C; k++) { n2 += (double)x[k] * x[k]; nz += x[k] == 0.f; }
        J->N2[r] = n2; J->NZ[r] = nz;
        for (int f = 0; f < NF; f++) {
            if (ubase[f]) ub_quant(ubase[f], x, C, d);
            else { pk_quant_row(&FM[f], x, C, cd, sc); pk_decode_row(&FM[f], cd, sc, C, d); }
            double e = 0, ez = 0; long ex = 0;
            for (int k = 0; k < C; k++) { double t = (double)x[k] - (double)d[k]; e += t * t; if (x[k] == 0.f) ez += t * t; ex += t == 0.0; }
            J->E[r * NF + f] = e; J->EZ[r * NF + f] = ez; J->EX[r * NF + f] = ex; J->RR[r * NF + f] = n2 > 0 ? sqrt(e / n2) : 0;
        }
    }
    free(cd); free(sc); free(d);
}
/* pooled totals per (domain, kind, variant) */
#define MAXK 128
typedef struct { char key[96]; double e[NF], ez[NF], n2, rr[NF]; long ex[NF], nz, nel, nrow; } pool;
static pool PL[MAXK]; static int NPL;
static pool *pget(const char *k) { for (int i = 0; i < NPL; i++) if (!strcmp(PL[i].key, k)) return &PL[i]; if (NPL >= MAXK) return NULL; snprintf(PL[NPL].key, sizeof PL[NPL].key, "%s", k); return &PL[NPL++]; }
static int NT = 4;
static void eval_item(const char *dom, const char *kind, const char *var, const char *item, const float *X, long R, int C) {
    rjob J = {X, R, C, calloc(R * NF, 8), calloc(R * NF, 8), calloc(R, 8), calloc(R * NF, 8), calloc(R * NF, 8), calloc(R, 8)};
    pk_parallel(NT, R, rows_fn, &J);
    double e[NF] = {0}, ez[NF] = {0}, rr[NF] = {0}, n2 = 0; long ex[NF] = {0}, nz = 0, nr = 0;
    for (long r = 0; r < R; r++) {
        if (J.N2[r] < 0) continue; nr++; n2 += J.N2[r]; nz += J.NZ[r];
        for (int f = 0; f < NF; f++) { e[f] += J.E[r * NF + f]; ez[f] += J.EZ[r * NF + f]; ex[f] += J.EX[r * NF + f]; rr[f] += J.RR[r * NF + f]; }
    }
    hadd(&n2, 8); hadd(e, sizeof e); hadd(ez, sizeof ez); hadd(ex, sizeof ex); hadd(rr, sizeof rr);
    double nel = (double)nr * C;
    for (int f = 0; f < NF; f++)
        printf("item\t%s\t%s\t%s\t%s\t%ld\t%d\t%.4f\t%s\t%.6f\t%.6f\t%.4f\t%.4f\n", dom, kind, var, item, nr, C, nz / nel, fname[f],
               n2 > 0 ? sqrt(e[f] / n2) : 0, nr ? rr[f] / nr : 0, e[f] > 0 ? ez[f] / e[f] : 0, ex[f] / nel);
    char key[96]; snprintf(key, sizeof key, "%s\t%s\t%s", dom, kind, var); pool *P = pget(key);
    if (P) { P->n2 += n2; P->nz += nz; P->nel += (long)nel; P->nrow += nr; for (int f = 0; f < NF; f++) { P->e[f] += e[f]; P->ez[f] += ez[f]; P->ex[f] += ex[f]; P->rr[f] += rr[f]; } }
    free(J.E); free(J.EZ); free(J.N2); free(J.RR); free(J.EX); free(J.NZ);
    fflush(stdout);
}
static int cmpf(const void *a, const void *b) { float x = *(const float *)a, y = *(const float *)b; return x < y ? -1 : x > y; }
/* weight variants, per row */
static void v_prune(float *w, long R, int C, double p, float *tmp) {
    for (long r = 0; r < R; r++) { float *x = w + (size_t)r * C; for (int k = 0; k < C; k++) tmp[k] = fabsf(x[k]); qsort(tmp, C, 4, cmpf);
        float t = tmp[(int)(p * C)]; for (int k = 0; k < C; k++) if (fabsf(x[k]) < t) x[k] = 0.f; }
}
static void v_24(float *w, long R, int C) {
    for (long r = 0; r < R; r++) { float *x = w + (size_t)r * C;
        for (int b = 0; b + 4 <= C; b += 4) { int o[4] = {0, 1, 2, 3};
            for (int i = 1; i < 4; i++) { int j = i; while (j > 0 && fabsf(x[b + o[j]]) < fabsf(x[b + o[j - 1]])) { int t = o[j]; o[j] = o[j - 1]; o[j - 1] = t; j--; } }
            x[b + o[0]] = 0.f; x[b + o[1]] = 0.f; } }
}
static void v_clip(float *w, long R, int C, double q, float *tmp) {
    for (long r = 0; r < R; r++) { float *x = w + (size_t)r * C; for (int k = 0; k < C; k++) tmp[k] = fabsf(x[k]); qsort(tmp, C, 4, cmpf);
        float t = tmp[(int)(q * C)]; for (int k = 0; k < C; k++) { if (x[k] > t) x[k] = t; if (x[k] < -t) x[k] = -t; } }
}
static const char *leaf_of(char t, int j) {
    if (t == 'M') return j == 0 ? "in_proj" : j == 1 ? "out_proj" : NULL;
    if (t == '-') return j == 0 ? "up_proj" : j == 1 ? "down_proj" : NULL;
    static const char *a[4] = {"q_proj", "k_proj", "v_proj", "o_proj"}; return j < 4 ? a[j] : NULL;
}
static void do_weights(const char *ckpt, int maxrows) {
    nemo_checkpoint cp; if (nemo_checkpoint_open(&cp, ckpt)) { fprintf(stderr, "checkpoint open failed\n"); exit(1); }
    /* layers: first, middle and last of each block type, plus layer 46 (the coarse-mantissa in_proj) */
    int pick[NEMO_LAYERS] = {0};
    for (int ty = 0; ty < 3; ty++) { char T = "M-*"[ty]; int L[NEMO_LAYERS], n = 0; for (int i = 0; i < NEMO_LAYERS; i++) if (nemo_layer_type(i) == T) L[n++] = i;
        if (n) { pick[L[0]] = 1; pick[L[n / 2]] = 1; pick[L[n - 1]] = 1; } }
    if (nemo_layer_type(46) == 'M') pick[46] = 1;
    for (int Lr = 0; Lr < NEMO_LAYERS; Lr++) { if (!pick[Lr]) continue; char T = nemo_layer_type(Lr);
        for (int j = 0; leaf_of(T, j); j++) {
            char nm[160]; snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.%s.weight", Lr, leaf_of(T, j));
            const nemo_tensor_info *ti = nemo_find(&cp, nm); if (!ti) { fprintf(stderr, "missing %s\n", nm); continue; }
            float *w = nemo_load_f32(&cp, ti); if (!w) { fprintf(stderr, "load failed %s\n", nm); continue; }
            int C = (int)ti->shape[ti->ndim - 1]; long R = (long)(ti->count / (uint64_t)C), st = R > maxrows ? R / maxrows : 1, S = (R + st - 1) / st; if (S > maxrows) S = maxrows;
            float *base = malloc((size_t)S * C * 4), *v = malloc((size_t)S * C * 4), *tmp = malloc((size_t)C * 4);
            for (long s = 0; s < S; s++) memcpy(base + (size_t)s * C, w + (size_t)(s * st) * C, (size_t)C * 4);
            free(w);
            const char *kind = T == 'M' ? (j == 0 ? "mamba in_proj" : "mamba out_proj") : T == '-' ? (j == 0 ? "mlp up_proj" : "mlp down_proj") : "attention q/k/v/o";
            char item[96]; snprintf(item, sizeof item, "L%d.%s", Lr, leaf_of(T, j));
            static const char *vn[7] = {"dense", "prune50", "prune75", "prune90", "sparse2:4", "clip99", "clip99.9"};
            for (int vi = 0; vi < 7; vi++) {
                memcpy(v, base, (size_t)S * C * 4);
                if (vi == 1) v_prune(v, S, C, 0.50, tmp); else if (vi == 2) v_prune(v, S, C, 0.75, tmp); else if (vi == 3) v_prune(v, S, C, 0.90, tmp);
                else if (vi == 4) v_24(v, S, C); else if (vi == 5) v_clip(v, S, C, 0.99, tmp); else if (vi == 6) v_clip(v, S, C, 0.999, tmp);
                eval_item("weight", kind, vn[vi], item, v, S, C);
            }
            fprintf(stderr, "  weights %s done (%ld rows sampled of %ld)\n", item, S, R);
            free(base); free(v); free(tmp);
        } }
    nemo_checkpoint_close(&cp);
}
static void do_acts(const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
    static const char *kn[8] = {"", "relu2 mlp hidden", "mamba out (out_proj in)", "attn out (o_proj in)", "normed layer input", "residual stream", "K cache", "V cache"};
    /* activation kinds 1..5: gather all rows of a kind into one matrix */
    float *M[6] = {0}; long MR[6] = {0}; int MC[6] = {0};
    uint32_t h[4];
    while (fread(h, 4, 4, f) == 4) {
        size_t n = (size_t)h[2] * h[3]; float *d = malloc(n * 4); if (fread(d, 4, n, f) != n) { fprintf(stderr, "truncated record\n"); exit(1); }
        if (h[0] >= 1 && h[0] <= 5) { int k = h[0]; MC[k] = h[3]; M[k] = realloc(M[k], (size_t)(MR[k] + h[2]) * h[3] * 4); memcpy(M[k] + (size_t)MR[k] * h[3], d, n * 4); MR[k] += h[2]; }
        else if (h[0] == 6 || h[0] == 7) {
            char item[64]; snprintf(item, sizeof item, "L%u", h[1]);
            eval_item("kv", kn[h[0]], "per-token", item, d, h[2], (int)h[3]);
            float *t = malloc(n * 4); for (uint32_t r = 0; r < h[2]; r++) for (uint32_t c = 0; c < h[3]; c++) t[(size_t)c * h[2] + r] = d[(size_t)r * h[3] + c];
            eval_item("kv", kn[h[0]], "per-channel", item, t, h[3], (int)h[2]); free(t);
            fprintf(stderr, "  %s %s done\n", kn[h[0]], item);
        }
        free(d);
    }
    fclose(f);
    for (int k = 1; k <= 5; k++) if (MR[k]) { eval_item("act", kn[k], "real", "all", M[k], MR[k], MC[k]); fprintf(stderr, "  %s done (%ld rows)\n", kn[k], MR[k]); free(M[k]); }
}
int main(int argc, char **argv) {
    const char *ckpt = NULL, *acts = NULL; int rows = 1024;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--ckpt")) ckpt = argv[i + 1]; else if (!strcmp(argv[i], "--acts")) acts = argv[i + 1];
        else if (!strcmp(argv[i], "--threads")) NT = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--rows")) rows = atoi(argv[i + 1]);
        else { fprintf(stderr, "pk_lane3: unknown option %s\n", argv[i]); return 2; }
    }
    if (!ckpt && !acts) { fprintf(stderr, "usage: pk_lane3 [--ckpt DIR] [--acts FILE] [--threads 4] [--rows 1024]\n"); return 2; }
    char why[256];
    for (int f = 0; f < NF; f++) { ubase[f] = 0; if (!strcmp(fname[f], "U4")) ubase[f] = 4; else if (!strcmp(fname[f], "U6")) ubase[f] = 6; else if (!strcmp(fname[f], "U8")) ubase[f] = 8;
        else if (pk_fmt_parse(&FM[f], fname[f], why, sizeof why)) { fprintf(stderr, "%s\n", why); return 2; } }
    printf("#\tdomain\tkind\tvariant\titem\trows\tcols\tzero_frac\tformat\trel_l2_pooled\trel_l2_row_mean\tzero_err_share\texact_frac\n");
    if (ckpt) do_weights(ckpt, rows);
    if (acts) do_acts(acts);
    for (int i = 0; i < NPL; i++) { pool *P = &PL[i];
        for (int f = 0; f < NF; f++) printf("pool\t%s\t-\t%ld\t-\t%.4f\t%s\t%.6f\t%.6f\t%.4f\t%.4f\n", P->key, P->nrow, (double)P->nz / P->nel, fname[f],
            P->n2 > 0 ? sqrt(P->e[f] / P->n2) : 0, P->nrow ? P->rr[f] / P->nrow : 0, P->e[f] > 0 ? P->ez[f] / P->e[f] : 0, (double)P->ex[f] / P->nel); }
    printf("# result hash %016llx (threads %d)\n", (unsigned long long)HASH, NT);
    fprintf(stderr, "pk_lane3: result hash %016llx threads %d\n", (unsigned long long)HASH, NT);
    return 0;
}
