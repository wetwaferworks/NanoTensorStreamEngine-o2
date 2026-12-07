/* test_gs_cross_vk.c - CUDA (glimmer_stream.c) and Vulkan (glimmer_stream_vk.c)
 * on the same inputs must give the same bits, in both lanes.
 *   test_gs_cross_vk PACK.nq2 [vram_mb_each] [fuzz_cases] [seed]
 * Both contexts open in one process with a small VRAM share each. For DTC 0
 * and DTC 1: every matrix of layer 0 and of the last layer in engine groups
 * (q,k,v,gate / o / gate,up / down), nv 1 and 3, one input set per group;
 * then random-shape fuzz through the test hooks. Counts values whose bits
 * differ between the backends (both NaN counts as equal) and prints an FNV-1a
 * 64 hash per backend and lane. Exit 0 = no value differs. Seven. */
#define _FILE_OFFSET_BITS 64
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "plusone/u_fused.h"
#include "glimmer_stream.h"
#include "glimmer_stream_vk.h"
static uint32_t rng = 12345u;
static uint32_t rnext(void) { rng = rng * 1664525u + 1013904223u; return rng; }
static float frand(void) { return ((int)(rnext() >> 8) - (1 << 23)) / (float)(1 << 23) * 3.0f; }
static uint64_t fnv(uint64_t h, const void *p, size_t n) { const uint8_t *b = (const uint8_t *)p; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } return h; }
static int isnanbits(const float *f) { uint32_t u; memcpy(&u, f, 4); return (u & 0x7f800000u) == 0x7f800000u && (u & 0x7fffffu); }
static long long ndiff(const float *a, const float *b, int n) {
    long long d = 0;
    for (int i = 0; i < n; i++) if (memcmp(&a[i], &b[i], 4) && !(isnanbits(&a[i]) && isnanbits(&b[i]))) d++;
    return d;
}
static const char *const LM[8] = { "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                   "self_attn.gate_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" };
static const up_tensor *lt(const up_pack *P, int L, int k) {
    char nm[160]; snprintf(nm, sizeof nm, "model.language_model.layers.%d.%s.weight", L, LM[k]); return up_find(P, nm);
}
int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_gs_cross_vk PACK.nq2 [vram_mb_each] [fuzz_cases] [seed]\n"); return 2; }
    long long vram = argc > 2 ? atoll(argv[2]) : 900;
    int ncase = argc > 3 ? atoi(argv[3]) : 200;
    rng = argc > 4 ? (uint32_t)strtoul(argv[4], NULL, 10) : 20261207u;
    char why[1200]; up_pack pk;
    if (up_open(&pk, argv[1], why, sizeof why)) { fprintf(stderr, "%s\n", why); return 1; }
    if (pk.bits != 8) { fprintf(stderr, "needs a U8 pack\n"); return 1; }
    int layers = 0; while (lt(&pk, layers, 7)) layers++;
    gs_ctx *c = NULL; gsv_ctx *v = NULL;
    if (gs_setup(&c, &pk, argv[1], 2, vram, 0, why, sizeof why)) { printf("FAIL gs_setup: %s\n", why); return 1; }
    printf("%s\n", gs_describe(c));
    if (gsv_setup(&v, &pk, argv[1], 2, vram, 0, why, sizeof why)) { printf("FAIL gsv_setup: %s\n", why); gs_close(c); return 1; }
    printf("%s\n", gsv_describe(v));
    int fails = 0;
    static const int grp[4][4] = { { 0, 1, 2, 4 }, { 3, -1, -1, -1 }, { 5, 6, -1, -1 }, { 7, -1, -1, -1 } };
    const int Ls[2] = { 0, layers - 1 };
    uint32_t seed_sw = rng;
    for (int dtc = 0; dtc < 2; dtc++) {
        if (gs_set_dtc(c, dtc) || gsv_set_dtc(v, dtc)) { printf("FAIL: set_dtc %d\n", dtc); return 1; }
        int m1 = gs_selftest(c, 0, why, sizeof why); printf("CUDA self-test (lane %d): %s\n", dtc, why);
        int m2 = gsv_selftest(v, 0, why, sizeof why); printf("Vulkan self-test (lane %d): %s\n", dtc, why);
        if (m1 || m2) fails++;
        rng = seed_sw;                       /* the same inputs in both lanes */
        long long outs = 0, diff = 0; uint64_t hc = 1469598103934665603ull, hv = hc;
        for (int li = 0; li < 2; li++) for (int g = 0; g < 4; g++) {
            const up_tensor *u0 = lt(&pk, Ls[li], grp[g][0]);
            float *x[3]; for (int k = 0; k < 3; k++) { x[k] = malloc((size_t)u0->cols * 4); for (int i = 0; i < (int)u0->cols; i++) x[k][i] = frand(); }
            for (int ni = 0; ni < 2; ni++) {
                int nv = ni ? 3 : 1; gs_mat mc[4], mv[4]; float *yc[4][3], *yv[4][3]; int n = 0;
                for (int i = 0; i < 4 && grp[g][i] >= 0; i++) {
                    const up_tensor *u = lt(&pk, Ls[li], grp[g][i]);
                    memset(&mc[n], 0, sizeof mc[n]);
                    mc[n].coff = u->coff; mc[n].soff = u->soff; mc[n].rows = (int)u->rows; mc[n].cols = (int)u->cols; mc[n].ramc = NULL; mc[n].rams = NULL;
                    mv[n] = mc[n];
                    for (int k = 0; k < nv; k++) { yc[n][k] = malloc((size_t)u->rows * 4); yv[n][k] = malloc((size_t)u->rows * 4); }
                    mc[n].ys = yc[n]; mv[n].ys = yv[n]; n++;
                }
                int r1 = gs_sweep(c, mc, n, (const float *const *)x, nv), r2 = gsv_sweep(v, mv, n, (const float *const *)x, nv);
                if (r1 || r2) { printf("FAIL: sweep lane %d layer %d group %d (cuda %d, vk %d)\n", dtc, Ls[li], g, r1, r2); return 1; }
                for (int i = 0; i < n; i++) for (int k = 0; k < nv; k++) {
                    long long d = ndiff(yc[i][k], yv[i][k], mc[i].rows);
                    if (d) printf("  lane %d layer %d %s nv %d vec %d: %lld of %d differ\n", dtc, Ls[li], LM[grp[g][i]], nv, k, d, mc[i].rows);
                    diff += d; outs += mc[i].rows;
                    hc = fnv(hc, yc[i][k], (size_t)mc[i].rows * 4); hv = fnv(hv, yv[i][k], (size_t)mc[i].rows * 4);
                    free(yc[i][k]); free(yv[i][k]);
                }
            }
            for (int k = 0; k < 3; k++) free(x[k]);
        }
        printf("lane %d sweeps (layers 0 and %d, engine groups, nv 1 and 3): %lld outputs, %lld differ CUDA vs Vulkan; hash cuda %016llx vk %016llx\n",
               dtc, layers - 1, outs, diff, (unsigned long long)hc, (unsigned long long)hv);
        if (diff || hc != hv) fails++;
        long long fo = 0, fd = 0; uint64_t fc = 1469598103934665603ull, fv = fc;
        for (int cs = 0; cs < ncase; cs++) {
            int cols = 128 * (1 + (int)(rnext() % 156)), nv = 1 + (int)(rnext() % 64), rows = 1 + (int)(rnext() % 20000);
            while (rows > 1 && ((long long)rows * cols * nv > 6000000ll || (long long)rows * cols > 48000000ll)) rows = rows / 2;
            int ng = cols / UP_G;
            uint8_t *cb = malloc((size_t)rows * cols); uint16_t *sb = malloc((size_t)rows * ng * 2);
            for (size_t i = 0; i < (size_t)rows * cols; i++) cb[i] = (uint8_t)(rnext() >> 24);
            for (size_t i = 0; i < (size_t)rows * ng; i++) {
                uint32_t z = rnext(), cl = z % 100; uint16_t sg = (uint16_t)((z >> 7) & 1u) << 15, mm = (uint16_t)((z >> 12) & 1023u);
                uint16_t e = (uint16_t)(5 + (z >> 22) % 16);
                if (cl < 5) e = 0; else if (cl < 7) { e = 0; mm = 0; } else if (cl == 7) { e = 31; mm = 0; } else if (cl == 8) { e = 31; mm |= 1; } else if (cl == 9) { e = 30; mm = 1023; }
                sb[i] = (uint16_t)(sg | (e << 10) | mm);
            }
            float **x = malloc(sizeof(float *) * nv), **y1 = malloc(sizeof(float *) * nv), **y2 = malloc(sizeof(float *) * nv);
            for (int k = 0; k < nv; k++) {
                x[k] = malloc((size_t)cols * 4); y1[k] = malloc((size_t)rows * 4); y2[k] = malloc((size_t)rows * 4);
                for (int i = 0; i < cols; i++) {
                    uint32_t z = rnext() % 100; x[k][i] = frand();
                    if (z < 2) x[k][i] = (z & 1) ? -0.0f : 0.0f; else if (z == 2) x[k][i] = 1e-40f; else if (z == 3) x[k][i] *= 1e15f;
                }
            }
            int r1 = gs_test_gemv_host(c, cb, sb, rows, cols, (const float *const *)x, nv, y1, 0);
            int r2 = gsv_test_gemv_host(v, cb, sb, rows, cols, (const float *const *)x, nv, y2, 0);
            if (r1 == -2 || r2 == -2) { cs--; }       /* too big for one backend's slot: draw again */
            else if (r1 || r2) { printf("FAIL: fuzz lane %d case %d (cuda %d, vk %d)\n", dtc, cs, r1, r2); return 1; }
            else for (int k = 0; k < nv; k++) { fd += ndiff(y1[k], y2[k], rows); fo += rows; fc = fnv(fc, y1[k], (size_t)rows * 4); fv = fnv(fv, y2[k], (size_t)rows * 4); }
            for (int k = 0; k < nv; k++) { free(x[k]); free(y1[k]); free(y2[k]); }
            free(x); free(y1); free(y2); free(cb); free(sb);
        }
        printf("lane %d fuzz: %d cases, %lld outputs, %lld differ CUDA vs Vulkan (NaN by class); hash cuda %016llx vk %016llx\n",
               dtc, ncase, fo, fd, (unsigned long long)fc, (unsigned long long)fv);
        if (fd) fails++;
    }
    gsv_close(v); gs_close(c);
    printf("%s: %d failing checks\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}