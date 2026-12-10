/* nt_scale_experiment.c - Crew D controlled investigation (hardening directive
 * section 6.3): alternative group-scale representations on IDENTICAL count grids.
 *
 * Question: the production container stores one binary16 scale per 128-weight
 * group (0.125 bits/weight). The validation program's spec crew found the
 * scale's own representation error can exceed the count-rounding error at
 * UDEC16. What do wider or different scale representations buy, at what storage
 * cost, on the same count grids?
 *
 * Method: for each dataset and each count grid (UDEC8 / UDEC12 / UDEC16 / U8),
 * every group is quantized exactly as production does (ideal scale =
 * max|w| / vmax; counts = clamp(rint(w / stored_scale * step)); decode =
 * count / step * stored_scale), with only the scale's stored value varying by
 * format. Counts are computed in double precision so the measurement isolates
 * the scale representation itself; the production fp32 path is Crew A's domain
 * and is not what is being varied here. An IDEAL row (stored = the exact
 * double ideal) is the ceiling every format is compared against.
 *
 * Formats: F16 (production binary16, 2 B), BF16 (binary32 rounded to 8
 * mantissa bits, 2 B: the exponent-plus-mantissa alternative at equal width),
 * POW2 (smallest power of two >= ideal, stored as an int8 exponent, 1 B),
 * FIXED (scale as a uint32 multiple of 2^-30, 4 B), F32 (4 B), F64 (8 B).
 * Overhead at group 128: F16/BF16 0.125, POW2 0.0625, FIXED/F32 0.250,
 * F64 0.500 bits per weight.
 *
 * Also measured: copy-cycle stability (requantize the decoded tensor with the
 * same grid and format, 100 cycles) as the cheap proxy for the recombinant
 * stability question; the full recombinant lineage investigation is Stage B
 * (directive section 19) and is not claimed here.
 *
 * Datasets: two real Qwen3-1.7B tensors (the fidelity crew's extracts,
 * 1024x2048 bf16 each) and four synthetic distributions at 2,097,152 values
 * with a fixed seed. Pure C. Prints tables; exit 0 unless a dataset is missing
 * AND no real data could be loaded. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include "u_pack.h"   /* up_f2h / up_h2f, UP_G */

#define NV 2097152
static uint64_t rs_state = 0x243F6A8885A308D3ull;
static uint64_t rs_next(void) { uint64_t z = (rs_state += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
static double rs_uni(void) { return (double)(rs_next() >> 11) * (1.0 / 9007199254740992.0); }
static double rs_gauss(void) { double u = 0; for (int i = 0; i < 12; i++) u += rs_uni(); return u - 6.0; }   /* ~N(0,1), bounded */

typedef struct { const char *name; int hmax, step; double vmax; } grid;
static const grid GRIDS[4] = {
    {"UDEC8", 99, 10, 9.9}, {"UDEC12", 999, 100, 9.99}, {"UDEC16", 9999, 100, 99.99}, {"U8", 127, 1, 127.0}
};
enum { SF_IDEAL, SF_F16, SF_BF16, SF_POW2, SF_FIXED, SF_F32, SF_F64, SF_N };
static const char *SF_NAME[SF_N] = {"IDEAL", "F16", "BF16", "POW2", "FIXED", "F32", "F64"};
static const double SF_BPW[SF_N] = {0.500, 0.125, 0.125, 0.0625, 0.250, 0.250, 0.500};

static double sf_store(int fmt, double ideal, int *subnormal) {
    *subnormal = 0;
    switch (fmt) {
    case SF_IDEAL: return ideal;
    case SF_F16: { uint16_t h = up_f2h((float)ideal); if (h && (h & 0x7c00u) == 0) *subnormal = 1; return (double)up_h2f(h); }
    case SF_BF16: { float f = (float)ideal; uint32_t u; memcpy(&u, &f, 4); uint32_t lsb = (u >> 16) & 1u; u += 0x7fffu + lsb; u &= 0xffff0000u; memcpy(&f, &u, 4); return (double)f; }
    case SF_POW2: { if (ideal <= 0) return 0; int e; (void)frexp(ideal, &e); return ldexp(1.0, e); }   /* frexp: ideal = m*2^e, m in [0.5,1) -> 2^e >= ideal */
    case SF_FIXED: { double s = round(ideal * 1073741824.0) / 1073741824.0; return s; }
    case SF_F32: return (double)(float)ideal;
    case SF_F64: return ideal;
    }
    return ideal;
}

typedef struct { double rel_l2, max_abs; uint64_t clamped, lost_groups, subnormal_groups, groups; } result;
static void quant_eval(const float *w, size_t n, const grid *G, int fmt, result *R, float *out) {
    memset(R, 0, sizeof *R);
    double se = 0, sw = 0;
    size_t ng = (n + UP_G - 1) / UP_G;
    R->groups = ng;
    for (size_t g = 0; g < ng; g++) {
        size_t lo = g * UP_G, hi = lo + UP_G < n ? lo + UP_G : n;
        double m = 0; for (size_t k = lo; k < hi; k++) { double a = fabs((double)w[k]); if (a > m) m = a; }
        double ideal = m > 0 ? m / G->vmax : 1.0;
        int sub = 0; double sd = sf_store(fmt, ideal, &sub);
        if (sub) R->subnormal_groups++;
        if (m > 0 && !(sd > 0)) { R->lost_groups++; for (size_t k = lo; k < hi; k++) out[k] = 0; continue; }
        for (size_t k = lo; k < hi; k++) {
            double q = rint((double)w[k] / sd * G->step);
            if (q > G->hmax) { q = G->hmax; R->clamped++; } else if (q < -G->hmax) { q = -G->hmax; R->clamped++; }
            double v = q / G->step * sd; out[k] = (float)v;
            double d = (double)w[k] - v; se += d * d; sw += (double)w[k] * (double)w[k];
            if (fabs(d) > R->max_abs) R->max_abs = fabs(d);
        }
    }
    R->rel_l2 = sqrt(se / (sw > 0 ? sw : 1));
}

static float *load_bf16(const char *path, int rows, int cols) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    size_t n = (size_t)rows * cols; uint16_t *raw = malloc(n * 2); float *w = malloc(n * 4);
    if (!raw || !w || fread(raw, 2, n, f) != n) { fclose(f); free(raw); free(w); return NULL; }
    fclose(f);
    for (size_t i = 0; i < n; i++) { uint32_t u = (uint32_t)raw[i] << 16; memcpy(&w[i], &u, 4); }
    free(raw); return w;
}

static void run_dataset(const char *name, const float *w, size_t n, float *out, float *tmp) {
    printf("== %s (%zu weights)\n", name, n);
    printf("%-7s %-6s %10s %11s %9s %9s %9s %8s\n", "grid", "scale", "bpw", "rel L2", "max abs", "clamped", "lost grp", "subnorm");
    for (int gi = 0; gi < 4; gi++) {
        for (int f = 0; f < SF_N; f++) {
            result R; quant_eval(w, n, &GRIDS[gi], f, &R, out);
            printf("%-7s %-6s %10.4f %11.6f %9.2e %9llu %9llu %8llu\n", GRIDS[gi].name, SF_NAME[f], GRIDS[gi].hmax == 127 ? 8.0 + SF_BPW[f] : (GRIDS[gi].hmax == 99 ? 8.0 : GRIDS[gi].hmax == 999 ? 12.0 : 16.0) + SF_BPW[f],
                   R.rel_l2, R.max_abs, (unsigned long long)R.clamped, (unsigned long long)R.lost_groups, (unsigned long long)R.subnormal_groups);
        }
    }
    /* copy-cycle stability at UDEC16 and UDEC12: requantize the decoded tensor */
    for (int gi = 1; gi <= 2; gi++) {
        for (int f = 0; f < SF_N; f++) {
            result R; quant_eval(w, n, &GRIDS[gi], f, &R, out);
            double d1 = R.rel_l2, d10 = 0, d100 = 0;
            memcpy(tmp, out, n * sizeof(float));
            for (int cyc = 2; cyc <= 100; cyc++) {
                quant_eval(tmp, n, &GRIDS[gi], f, &R, out);
                double se = 0, sw = 0; for (size_t k = 0; k < n; k++) { double d = (double)w[k] - out[k]; se += d * d; sw += (double)w[k] * (double)w[k]; }
                if (cyc == 10) d10 = sqrt(se / (sw > 0 ? sw : 1));
                if (cyc == 100) d100 = sqrt(se / (sw > 0 ? sw : 1));
                memcpy(tmp, out, n * sizeof(float));
            }
            printf("copycycle %-7s %-6s rel L2 vs original: cycle 1 %.6f, cycle 10 %.6f, cycle 100 %.6f\n", GRIDS[gi].name, SF_NAME[f], d1, d10, d100);
        }
    }
    printf("\n");
}

static const char *only = NULL;   /* optional dataset-name substring filter (argv[2]) */
static int want(const char *name) { return !only || strstr(name, only); }

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : "/home/hatch/workspace/bench-tmp/udec-validation-2026-12-10/fidelity/data";
    only = argc > 2 ? argv[2] : NULL;
    float *out = malloc((size_t)NV * 4), *tmp = malloc((size_t)NV * 4), *w = malloc((size_t)NV * 4);
    if (!out || !tmp || !w) { fprintf(stderr, "oom\n"); return 1; }
    char path[1200]; int real = 0;
    snprintf(path, sizeof path, "%s/qwen3_kproj.bf16", dir);
    float *kw = load_bf16(path, 1024, 2048);
    if (kw) { real = 1; if (want("real_qwen3_kproj")) run_dataset("real_qwen3_kproj", kw, NV, out, tmp); free(kw); } else printf("MISSING %s\n", path);
    snprintf(path, sizeof path, "%s/qwen3_gateproj.bf16", dir);
    float *gw = load_bf16(path, 1024, 2048);
    if (gw) { real = 1; if (want("real_qwen3_gateproj")) run_dataset("real_qwen3_gateproj", gw, NV, out, tmp); free(gw); } else printf("MISSING %s\n", path);
    rs_state = 0xC0FFEE123456789ull;
    for (size_t i = 0; i < NV; i++) w[i] = (float)rs_gauss();
    if (want("synthetic_gauss_s1")) run_dataset("synthetic_gauss_s1", w, NV, out, tmp);
    rs_state = 0x5EED5EED5EED5EEDull;
    for (size_t i = 0; i < NV; i++) w[i] = (float)(rs_gauss() * 1e-5);
    if (want("synthetic_nearzero_s1e-5")) run_dataset("synthetic_nearzero_s1e-5", w, NV, out, tmp);
    rs_state = 0x0DDB0DDB0DDB0DDBull;
    for (size_t i = 0; i < NV; i++) { double v = rs_gauss(); if (rs_uni() < 0.001) v *= 100.0; w[i] = (float)v; }
    if (want("synthetic_outlier_heavy")) run_dataset("synthetic_outlier_heavy", w, NV, out, tmp);
    rs_state = 0x9A55E9A55E9A55E9ull;
    for (size_t i = 0; i < NV; i++) w[i] = rs_uni() < 0.9 ? 0.f : (float)rs_gauss();
    if (want("synthetic_sparse90")) run_dataset("synthetic_sparse90", w, NV, out, tmp);
    free(out); free(tmp); free(w);
    return real ? 0 : 1;
}
