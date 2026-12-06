/* pk_lane4.c - lane 4 (scratch): do the stacking techniques help plus-one and the U-series alike?
 * Weight rel L2 (double, against bf16) of every shape at every rung (U4, S5:1/4, S5:3/8, S5:1/2, U5, U6,
 * S7:*, U7, U8, S9c:*, U9) under seven scale/rotation stacks, on sampled rows of all 120 Little Nemo
 * projections, pooled per tensor class:
 *   g128     one f16 absmax scale per 128 (the pack recipe)                      +0.125 bpw
 *   g64      one f16 scale per 64                                                +0.250 bpw
 *   g128r    row scales: one fp32 row max, a u8 per group (ceil, never clips)    +0.0625 bpw
 *   g64r     row scales at group 64                                              +0.125 bpw
 *   H+g128   block-128 Walsh-Hadamard rotation of the row, then g128             +0.125 bpw
 *   H+g64r   rotation, then row scales at group 64                               +0.125 bpw
 *   H+g64    rotation, then g64                                                  +0.250 bpw
 * Rotation is orthonormal, so error in the rotated frame equals error in the weight frame (the engine
 * would rotate activations to match; that runtime cost is not measured here). Shape levels come from
 * pk1.h (pk_fmt sv / vmax) for S and U5/7/9; U4/6/8 use the integer grid. Each value takes the nearest
 * level (ties to the smaller |level|). Rows split over threads, row-owned accumulators, row-order sums:
 * output identical at any thread count.
 * usage: pk_lane4 --ckpt DIR [--threads 4] [--rows 64]   (TSV on stdout)
 * Direction by JD. Lane 4 by Seven, built with Grok Bot by SpaceX. */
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
#define NT_ 7
static const char *fname[NF] = {"U4", "S5:1/4", "S5:3/8", "S5:1/2", "U5", "U6", "S7:1/4", "S7:3/8", "S7:1/2", "U7", "U8", "S9c:1/4", "S9c:3/8", "S9c:1/2", "U9"};
static const double fbits[NF] = {4, 5, 5, 5, 5, 6, 7, 7, 7, 7, 8, 9, 9, 9, 9};
static const char *tname[NT_] = {"g128", "g64", "g128r", "g64r", "H+g128", "H+g64r", "H+g64"};
static const int tg[NT_] = {128, 64, 128, 64, 128, 64, 64}, trow[NT_] = {0, 0, 1, 1, 0, 1, 0}, thad[NT_] = {0, 0, 0, 0, 1, 1, 1};
static double LV[NF][520]; static int NL[NF]; static double TOP[NF]; /* levels in units, sorted; top level */
static uint64_t HASH = 1469598103934665603ull;
static void hadd(const void *p, size_t n) { const uint8_t *b = p; for (size_t i = 0; i < n; i++) { HASH ^= b[i]; HASH *= 1099511628211ull; } }
static inline double nearest(int f, double x) {
    const double *v = LV[f]; int lo = 0, hi = NL[f];
    while (lo < hi) { int mid = (lo + hi) >> 1; if (v[mid] > x) hi = mid; else lo = mid + 1; }
    int a = lo - 1 < 0 ? 0 : lo - 1, b = lo >= NL[f] ? NL[f] - 1 : lo;
    double da = fabs(x - v[a]), db = fabs(x - v[b]);
    if (da < db) return v[a]; if (db < da) return v[b]; return fabs(v[a]) <= fabs(v[b]) ? v[a] : v[b];
}
static void fwht128(float *x) { /* orthonormal, in place, length 128 */
    for (int h = 1; h < 128; h <<= 1) for (int i = 0; i < 128; i += h << 1) for (int j = i; j < i + h; j++) { float a = x[j], b = x[j + h]; x[j] = a + b; x[j + h] = a - b; }
    for (int i = 0; i < 128; i++) x[i] *= 0.08838834764831845f; /* 1/sqrt(128) */
}
/* error of one row under format f and stack t; x is the (possibly rotated) row */
static double row_err(int f, int t, const float *x, int C) {
    int G = tg[t]; double e = 0; float rmax = 0.f;
    if (trow[t]) for (int k = 0; k < C; k++) { float a = fabsf(x[k]); if (a > rmax) rmax = a; }
    for (int g0 = 0; g0 < C; g0 += G) {
        int n = C - g0 < G ? C - g0 : G; float m = 0.f;
        for (int k = 0; k < n; k++) { float a = fabsf(x[g0 + k]); if (a > m) m = a; }
        float sd;
        if (!trow[t]) sd = pk_h2f(pk_f2h(m > 0.f ? (float)(m / TOP[f]) : 0.f));
        else { int q = rmax > 0.f ? (int)ceil(255.0 * m / rmax) : 0; if (q > 255) q = 255; sd = (float)(rmax * (q / 255.0) / TOP[f]); }
        for (int k = 0; k < n; k++) { double w = x[g0 + k], d = sd > 0.f ? nearest(f, w / sd) * sd : 0.0; double r = w - d; e += r * r; }
    }
    return e;
}
typedef struct { const float *X; long R; int C; double *E, *N2; } rjob;
static void rows_fn(void *p, long lo, long hi) {
    rjob *J = p; int C = J->C; float *h = malloc((size_t)C * 4);
    for (long r = lo; r < hi; r++) {
        const float *x = J->X + (size_t)r * C; double n2 = 0; for (int k = 0; k < C; k++) n2 += (double)x[k] * x[k]; J->N2[r] = n2;
        memcpy(h, x, (size_t)C * 4); for (int b = 0; b + 128 <= C; b += 128) fwht128(h + b);
        for (int t = 0; t < NT_; t++) for (int f = 0; f < NF; f++) J->E[(r * NT_ + t) * NF + f] = row_err(f, t, thad[t] ? h : x, C);
    }
    free(h);
}
static const char *leaf_of(char t, int j) {
    if (t == 'M') return j == 0 ? "in_proj" : j == 1 ? "out_proj" : NULL;
    if (t == '-') return j == 0 ? "up_proj" : j == 1 ? "down_proj" : NULL;
    static const char *a[4] = {"q_proj", "k_proj", "v_proj", "o_proj"}; return j < 4 ? a[j] : NULL;
}
static int cls_of(const char *leaf) { if (!strcmp(leaf, "in_proj")) return 0; if (!strcmp(leaf, "out_proj")) return 1; if (!strcmp(leaf, "up_proj")) return 2; if (!strcmp(leaf, "down_proj")) return 3; return 4; }
static const char *cls_name[6] = {"mamba in_proj", "mamba out_proj", "mlp up_proj", "mlp down_proj", "attention q/k/v/o", "all"};
int main(int argc, char **argv) {
    const char *ckpt = NULL; int nt = 4, rows = 64;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--ckpt")) ckpt = argv[i + 1]; else if (!strcmp(argv[i], "--threads")) nt = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--rows")) rows = atoi(argv[i + 1]);
        else { fprintf(stderr, "pk_lane4: unknown option %s\n", argv[i]); return 2; }
    }
    if (!ckpt) { fprintf(stderr, "usage: pk_lane4 --ckpt DIR [--threads 4] [--rows 64]\n"); return 2; }
    char why[256];
    for (int f = 0; f < NF; f++) {
        if (fname[f][0] == 'U' && (fname[f][1] - '0') % 2 == 0) { int q = (1 << (fname[f][1] - '0' - 1)) - 1; NL[f] = 0; for (int k = -q; k <= q; k++) LV[f][NL[f]++] = k; TOP[f] = q; }
        else { pk_fmt F; if (pk_fmt_parse(&F, fname[f], why, sizeof why)) { fprintf(stderr, "%s\n", why); return 2; } NL[f] = F.nval; for (int i = 0; i < F.nval; i++) LV[f][i] = F.sv[i]; TOP[f] = F.vmax; }
    }
    nemo_checkpoint cp; if (nemo_checkpoint_open(&cp, ckpt)) { fprintf(stderr, "checkpoint open failed\n"); return 1; }
    static double E[6][NT_][NF], N2[6]; static long NR[6];
    printf("#\tclass\tstack\tformat\tbpw\trows\trel_l2\n");
    for (int L = 0; L < NEMO_LAYERS; L++) { char T = nemo_layer_type(L);
        for (int j = 0; leaf_of(T, j); j++) {
            char nm[160]; snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.%s.weight", L, leaf_of(T, j));
            const nemo_tensor_info *ti = nemo_find(&cp, nm); if (!ti) { fprintf(stderr, "missing %s\n", nm); return 1; }
            float *w = nemo_load_f32(&cp, ti); if (!w) { fprintf(stderr, "load failed %s\n", nm); return 1; }
            int C = (int)ti->shape[ti->ndim - 1]; long R = (long)(ti->count / (uint64_t)C), st = R > rows ? R / rows : 1, S = (R + st - 1) / st; if (S > rows) S = rows;
            float *X = malloc((size_t)S * C * 4); for (long s = 0; s < S; s++) memcpy(X + (size_t)s * C, w + (size_t)(s * st) * C, (size_t)C * 4); free(w);
            rjob J = {X, S, C, calloc((size_t)S * NT_ * NF, 8), calloc(S, 8)};
            pk_parallel(nt, S, rows_fn, &J);
            int c = cls_of(leaf_of(T, j));
            for (long r = 0; r < S; r++) { N2[c] += J.N2[r]; N2[5] += J.N2[r]; NR[c]++; NR[5]++;
                for (int t = 0; t < NT_; t++) for (int f = 0; f < NF; f++) { double e = J.E[(r * NT_ + t) * NF + f]; E[c][t][f] += e; E[5][t][f] += e; } }
            hadd(J.E, (size_t)S * NT_ * NF * 8); hadd(J.N2, (size_t)S * 8);
            free(J.E); free(J.N2); free(X);
            fprintf(stderr, "  L%d.%s (%ld rows)\n", L, leaf_of(T, j), S);
        } }
    for (int c = 0; c < 6; c++) for (int t = 0; t < NT_; t++) for (int f = 0; f < NF; f++) {
        double bpw = fbits[f] + (trow[t] ? 8.0 : 16.0) / tg[t];
        printf("pool\t%s\t%s\t%s\t%.4f\t%ld\t%.6f\n", cls_name[c], tname[t], fname[f], bpw, NR[c], N2[c] > 0 ? sqrt(E[c][t][f] / N2[c]) : 0);
    }
    printf("# result hash %016llx (threads %d)\n", (unsigned long long)HASH, nt);
    fprintf(stderr, "pk_lane4: result hash %016llx threads %d\n", (unsigned long long)HASH, nt);
    nemo_checkpoint_close(&cp);
    return 0;
}
