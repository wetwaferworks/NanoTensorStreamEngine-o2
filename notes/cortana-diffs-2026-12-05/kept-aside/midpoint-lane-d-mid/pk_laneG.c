/* pk_laneG.c - lane G (scratch, Seven): the r = 1/2 plus-one shape off the weight path. Rel L2 (double)
 * of S5:1/2, S7:1/2, S9c:1/2 against the same-width uniform control (U5, U7, U9), with r = 1/4 and 3/8 for
 * context, on synthetic targets chosen for exact zero and exact endpoints, and on one real layer per kind
 * from a pk_lane3_cap record file (the middle captured layer of each activation kind, the middle attention
 * layer's K and V, per token and per channel). Groups of 128, one f16 absmax scale (pk1.h recipe).
 * Row-owned accumulators, row-order sums: output identical at any thread count.
 * usage: pk_laneG [--acts FILE] [--threads 4]
 * Direction by JD. Lane G by Seven, built with Grok Bot by SpaceX. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "pk1.h"
#include "pk_thr.h"
#define NF 9
static const char *fname[NF] = {"S5:1/4", "S5:3/8", "S5:1/2", "U5", "S7:1/4", "S7:3/8", "S7:1/2", "U7", "S9c:1/2"};
static const char *fname2[3] = {"S9c:1/4", "S9c:3/8", "U9"};
static pk_fmt FM[NF + 3]; static const char *FN[NF + 3]; static int NFM = NF + 3;
static uint64_t HASH = PK_FNV0; static int NT = 4;
typedef struct { const float *X; long R; int C; double *E, *N2; long *EX; } rjob;
static void rows_fn(void *p, long lo, long hi) {
    rjob *J = p; int C = J->C, NG = (C + PK_G - 1) / PK_G; uint8_t *cd = malloc((size_t)NG * 16 * 9); uint16_t *sc = malloc((size_t)NG * 2); float *d = malloc((size_t)C * 4);
    for (long r = lo; r < hi; r++) { const float *x = J->X + (size_t)r * C; double n2 = 0; for (int k = 0; k < C; k++) n2 += (double)x[k] * x[k]; J->N2[r] = n2;
        for (int f = 0; f < NFM; f++) { pk_quant_row(&FM[f], x, C, cd, sc); pk_decode_row(&FM[f], cd, sc, C, d); double e = 0; long ex = 0;
            for (int k = 0; k < C; k++) { double t = (double)x[k] - d[k]; e += t * t; ex += t == 0.0; } J->E[r * NFM + f] = e; J->EX[r * NFM + f] = ex; } }
    free(cd); free(sc); free(d);
}
static void eval(const char *dom, const char *name, const float *X, long R, int C) {
    rjob J = {X, R, C, calloc(R * NFM, 8), calloc(R, 8), calloc(R * NFM, 8)}; pk_parallel(NT, R, rows_fn, &J);
    double e[NF + 3] = {0}, n2 = 0; long ex[NF + 3] = {0}, nz = 0;
    for (long r = 0; r < R; r++) { n2 += J.N2[r]; for (int f = 0; f < NFM; f++) { e[f] += J.E[r * NFM + f]; ex[f] += J.EX[r * NFM + f]; } }
    for (size_t i = 0; i < (size_t)R * C; i++) nz += X[i] == 0.f;
    HASH = pk_fnv(HASH, e, sizeof e); HASH = pk_fnv(HASH, &n2, 8); HASH = pk_fnv(HASH, ex, sizeof ex);
    printf("%s\t%s\t%ld\t%d\t%.4f", dom, name, R, C, (double)nz / ((double)R * C));
    for (int f = 0; f < NFM; f++) printf("\t%.6f", n2 > 0 ? sqrt(e[f] / n2) : 0);
    for (int f = 0; f < NFM; f++) printf("\t%.4f", ex[f] / ((double)R * C));
    printf("\n"); fflush(stdout);
    free(J.E); free(J.N2); free(J.EX);
}
static uint64_t rs = 0x5eed5eed12345ull;
static double urand(void) { uint64_t z = (rs += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; z ^= z >> 31; return ((z >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
static double grand(void) { double u = urand(), v = urand(); return sqrt(-2 * log(u)) * cos(6.283185307179586 * v); }
static void synth(void) {
    long R = 1024; int C = 4096; float *X = malloc((size_t)R * C * 4);
    for (int s = 0; s < 9; s++) { const char *nm = "";
        for (size_t i = 0; i < (size_t)R * C; i++) { double g = grand(), u = urand(), v;
            switch (s) {
            case 0: nm = "gaussian"; v = g; break;
            case 1: nm = "laplace"; v = (u < 0.5 ? 1 : -1) * -log(urand()); break;
            case 2: nm = "relu(gaussian) 50% zero"; v = g > 0 ? g : 0; break;
            case 3: nm = "relu^2 90% zero"; { double t = g - 1.2816; v = t > 0 ? t * t : 0; } break;
            case 4: nm = "hard-tanh saturated (gaussian sd 2 clipped to +-1)"; v = 2 * g; if (v > 1) v = 1; if (v < -1) v = -1; break;
            case 5: nm = "ternary {-1,0,+1}, half zero"; v = u < 0.5 ? 0 : (urand() < 0.5 ? -1 : 1); break;
            case 6: nm = "mix 40% zero, 30% at +-max, 30% gaussian*0.3"; v = u < 0.4 ? 0 : u < 0.7 ? (urand() < 0.5 ? -1 : 1) : 0.3 * g; if (v > 1) v = 1; if (v < -1) v = -1; break;
            case 7: nm = "pre-quantized: multiples of 1/8 in [-1,1] (17 levels)"; v = ((int)(urand() * 17) - 8) / 8.0; break;
            default: nm = "pre-quantized: multiples of 1/16 in [-1,1] (33 levels)"; v = ((int)(urand() * 33) - 16) / 16.0; break; }
            X[i] = (float)v; }
        /* make sure every group of 128 reaches its absmax on the grid targets: force element 0 of each group to +1 */
        if (s >= 4) for (long r = 0; r < R; r++) for (int g = 0; g < C; g += 128) X[(size_t)r * C + g] = 1.f;
        eval("synthetic", nm, X, R, C); fprintf(stderr, "  synthetic %s\n", nm); }
    free(X);
}
static void real(const char *path) {
    static const char *kn[8] = {"", "relu2 mlp hidden", "mamba out (out_proj in)", "attn out (o_proj in)", "normed layer input", "residual stream", "K cache", "V cache"};
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
    int seen[8][64] = {{0}}; uint32_t h[4];
    while (fread(h, 4, 4, f) == 4) { if (h[0] < 8 && h[1] < 64) seen[h[0]][h[1]] = 1; if (_fseeki64(f, (long long)h[2] * h[3] * 4, SEEK_CUR)) break; }
    int pick[8]; for (int k = 1; k < 8; k++) { int L[64], n = 0; for (int l = 0; l < 64; l++) if (seen[k][l]) L[n++] = l; pick[k] = n ? L[n / 2] : -1; }
    rewind(f); float *M[8] = {0}; long MR[8] = {0}; int MC[8] = {0};
    while (fread(h, 4, 4, f) == 4) { size_t n = (size_t)h[2] * h[3]; float *d = malloc(n * 4); if (fread(d, 4, n, f) != n) { fprintf(stderr, "truncated\n"); exit(1); }
        if (h[0] < 8 && (int)h[1] == pick[h[0]]) { int k = h[0]; MC[k] = h[3]; M[k] = realloc(M[k], (size_t)(MR[k] + h[2]) * h[3] * 4); memcpy(M[k] + (size_t)MR[k] * h[3], d, n * 4); MR[k] += h[2]; }
        free(d); }
    fclose(f);
    for (int k = 1; k < 8; k++) { if (!MR[k]) continue; char nm[96]; snprintf(nm, sizeof nm, "%s L%d%s", kn[k], pick[k], k >= 6 ? " per-token" : "");
        eval("real", nm, M[k], MR[k], MC[k]);
        if (k >= 6) { long R = MR[k]; int C = MC[k]; float *t = malloc((size_t)R * C * 4); for (long r = 0; r < R; r++) for (int c = 0; c < C; c++) t[(size_t)c * R + r] = M[k][(size_t)r * C + c];
            snprintf(nm, sizeof nm, "%s L%d per-channel", kn[k], pick[k]); eval("real", nm, t, C, (int)R); free(t); }
        fprintf(stderr, "  real %s\n", nm); free(M[k]); }
}
int main(int argc, char **argv) {
    const char *acts = NULL; for (int i = 1; i + 1 < argc; i += 2) { if (!strcmp(argv[i], "--acts")) acts = argv[i + 1]; else if (!strcmp(argv[i], "--threads")) NT = atoi(argv[i + 1]); else { fprintf(stderr, "pk_laneG: unknown option %s\n", argv[i]); return 2; } }
    char why[256]; for (int f = 0; f < NFM; f++) { FN[f] = f < NF ? fname[f] : fname2[f - NF]; if (pk_fmt_parse(&FM[f], FN[f], why, sizeof why)) { fprintf(stderr, "%s\n", why); return 2; } }
    printf("domain\ttarget\trows\tcols\tzero_frac"); for (int f = 0; f < NFM; f++) printf("\trelL2 %s", FN[f]); for (int f = 0; f < NFM; f++) printf("\texact %s", FN[f]); printf("\n");
    synth(); if (acts) real(acts);
    printf("# result hash %016llx (threads %d)\n", (unsigned long long)HASH, NT); fprintf(stderr, "pk_laneG: result hash %016llx threads %d\n", (unsigned long long)HASH, NT);
    return 0;
}
