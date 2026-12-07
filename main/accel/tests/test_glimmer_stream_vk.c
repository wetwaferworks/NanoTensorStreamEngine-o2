/* test_glimmer_stream_vk.c - --gpu-stream-vk gives the same bits as the
 * engine's C kernel (plusone/u_fused.h, portable C and AVX2).
 *   test_glimmer_stream_vk PACK.nq2 [vram_mb] [fuzz_cases] [seed]
 * 1. gsv_setup (start-up self-test included) must pass.
 * 2. Canary: the swapped reduction tree must make the self-test fail, and
 *    gsv_setup with the canary must refuse (the engine would fall back).
 * 3. Real sweeps in engine order (q,k,v,gate / o / gate,up / down) on streamed,
 *    RAM-tier and resident layers and on lm_head, against the C kernel; then a
 *    second pass (prefetch hits) must give the same bits again.
 * 4. Random-shape fuzz (default 1,000 cases, cols up to 19,968) against C and AVX2.
 * 5. Denormal stress: inputs, scales and sums in and around the denormal range;
 *    the GPU must match, and the CPU run again with FTZ+DAZ must differ (proof
 *    the case depends on denormals being kept).
 * 6. Slot assembly fuzz: random tensors, row counts and chunk sizes; the slot's
 *    bytes must equal the file's.
 * NaN results compare by class. Exit 0 = every check passed. Prints FNV-1a 64
 * hashes of the GPU outputs. Seven. */
#define _FILE_OFFSET_BITS 64
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#ifdef _WIN32
#include "win_pread.h"
#else
#include <unistd.h>
#endif
#include "plusone/u_fused.h"
#include "glimmer_stream_vk.h"

static uint32_t rng = 12345u;
static uint32_t rnext(void) { rng = rng * 1664525u + 1013904223u; return rng; }
static float frand(void) { return ((int)(rnext() >> 8) - (1 << 23)) / (float)(1 << 23) * 3.0f; }
static uint64_t fnv(uint64_t h, const void *p, size_t n) { const uint8_t *b = (const uint8_t *)p; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } return h; }
static int isnanbits(const float *f) { uint32_t u; memcpy(&u, f, 4); return (u & 0x7f800000u) == 0x7f800000u && (u & 0x7fffffu); }
static int isdenbits(const float *f) { uint32_t u; memcpy(&u, f, 4); return (u & 0x7f800000u) == 0 && (u & 0x7fffffu); }

static long long check(const uint8_t *cb, const uint16_t *sb, int rows, int cols, float **x, int nv, float **yg, int do_c, long long *nan_class) {
    int ng = cols / UP_G, avx2 = uf_have_avx2(); long long bad = 0;
    int8_t *q = malloc((size_t)cols); float *sd = malloc((size_t)ng * 4), *o1 = malloc((size_t)nv * 4), *o2 = malloc((size_t)nv * 4);
    for (int r = 0; r < rows; r++) {
        uf_unpack_row(cb + (size_t)r * cols, sb + (size_t)r * ng, cols, 8, q, sd);
        uf_dot(avx2, q, sd, cols, (const float *const *)x, nv, o2);
        if (do_c) uf_dot(0, q, sd, cols, (const float *const *)x, nv, o1);
        for (int v = 0; v < nv; v++) {
            int same = !memcmp(&o2[v], &yg[v][r], 4) && (!do_c || !memcmp(&o1[v], &yg[v][r], 4));
            if (!same && isnanbits(&o2[v]) && isnanbits(&yg[v][r]) && (!do_c || isnanbits(&o1[v]))) { if (nan_class) (*nan_class)++; continue; }
            if (!same) bad++;
        }
    }
    free(q); free(sd); free(o1); free(o2);
    return bad;
}
static int read_rows(int fd, const up_tensor *u, int rows, uint8_t **cb, uint16_t **sb) {
    size_t c = (size_t)rows * u->cols, s = (size_t)rows * (u->cols / UP_G) * 2;
    *cb = malloc(c); *sb = malloc(s);
    if (!*cb || !*sb) return -1;
    if (pread(fd, *cb, c, (off_t)u->coff) != (long long)c || pread(fd, *sb, s, (off_t)u->soff) != (long long)s) return -1;
    return 0;
}
static const char *const LM[8] = { "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                   "self_attn.gate_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" };
static const up_tensor *lt(const up_pack *P, int L, int k) {
    char nm[160]; snprintf(nm, sizeof nm, "model.language_model.layers.%d.%s.weight", L, LM[k]); return up_find(P, nm);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_glimmer_stream_vk PACK.nq2 [vram_mb] [fuzz_cases] [seed]\n"); return 2; }
    long long vram = argc > 2 ? atoll(argv[2]) : 2600;
    int ncase = argc > 3 ? atoi(argv[3]) : 1000;
    rng = argc > 4 ? (uint32_t)strtoul(argv[4], NULL, 10) : 20261206u;
    uint32_t seed0 = rng;
    char why[1200]; up_pack pk;
    if (up_open(&pk, argv[1], why, sizeof why)) { fprintf(stderr, "%s\n", why); return 1; }
    if (pk.bits != 8) { fprintf(stderr, "needs a U8 pack\n"); return 1; }
    int fd = open(argv[1], O_RDONLY);
    int fails = 0;
    int layers = 0; while (lt(&pk, layers, 7)) layers++;

    /* 2b first: gsv_setup with the canary must refuse (small VRAM so it is quick) */
    {
        gsv_ctx *c = NULL;
        int r = gsv_setup(&c, &pk, argv[1], 2, 700, 1, why, sizeof why);
        int fired = r != 0 && strstr(why, "self-test FAIL") != NULL;
        printf("canary in gsv_setup: %s (%s)\n", fired ? "FIRES, setup refused, engine would fall back" : "DID NOT FIRE", why);
        if (!fired) fails++;
        if (c) gsv_close(c);
    }
    /* 1 */
    gsv_ctx *s = NULL;
    if (gsv_setup(&s, &pk, argv[1], 2, vram, 0, why, sizeof why)) {
        if (strstr(why, "no Vulkan")) { printf("SKIP: %s\n", why); return 0; }
        printf("FAIL gsv_setup: %s\n", why); return 1;
    }
    printf("%s\n", gsv_describe(s));
    /* 2a: canary through gsv_selftest on the open context */
    {
        int m = gsv_selftest(s, 1, why, sizeof why);
        printf("canary in gsv_selftest: %s (%d mismatches) %s\n", m > 0 ? "FIRES" : "DID NOT FIRE", m, why);
        if (m <= 0) fails++;
        m = gsv_selftest(s, 0, why, sizeof why);
        printf("self-test again (normal tree): %s\n", why);
        if (m != 0) fails++;
    }

    /* 3: real sweeps */
    {
        int Ls[4] = { 0, 1, 2, layers - 1 };   /* streamed, streamed, RAM tier, resident (when it fits) */
        uint8_t *ramc[8] = { 0 }; uint16_t *rams[8] = { 0 };
        for (int k = 0; k < 8; k++) {
            const up_tensor *u = lt(&pk, 2, k);
            if (read_rows(fd, u, (int)u->rows, &ramc[k], &rams[k])) { printf("FAIL: RAM-tier read\n"); return 1; }
            gsv_host_register(s, ramc[k], (size_t)u->rows * u->cols);
        }
        static const int grp[4][4] = { { 0, 1, 2, 4 }, { 3, -1, -1, -1 }, { 5, 6, -1, -1 }, { 7, -1, -1, -1 } };
        int nvs[2] = { 1, 3 };
        float *keep[4][8][3]; memset(keep, 0, sizeof keep);
        float *xin[4][4][3];
        for (int li = 0; li < 4; li++) for (int g = 0; g < 4; g++) {
            const up_tensor *u = lt(&pk, Ls[li], grp[g][0]);
            for (int v = 0; v < 3; v++) { xin[li][g][v] = malloc((size_t)u->cols * 4); for (int k = 0; k < (int)u->cols; k++) xin[li][g][v][k] = frand(); }
        }
        uint64_t h = 1469598103934665603ull; long long outs = 0, bad = 0;
        for (int pass = 0; pass < 2; pass++) {
            for (int ni = 0; ni < 2; ni++) {
                int nv = nvs[ni];
                for (int li = 0; li < 4; li++) for (int g = 0; g < 4; g++) {
                    gs_mat m[4]; int n = 0; float *y[4][3];
                    for (int i = 0; i < 4 && grp[g][i] >= 0; i++) {
                        int k = grp[g][i]; const up_tensor *u = lt(&pk, Ls[li], k);
                        m[n].coff = u->coff; m[n].soff = u->soff; m[n].rows = (int)u->rows; m[n].cols = (int)u->cols;
                        m[n].ramc = li == 2 ? ramc[k] : NULL; m[n].rams = li == 2 ? rams[k] : NULL;
                        for (int v = 0; v < nv; v++) y[n][v] = malloc((size_t)u->rows * 4);
                        m[n].ys = y[n]; n++;
                    }
                    if (gsv_sweep(s, m, n, (const float *const *)xin[li][g], nv)) { printf("FAIL: gsv_sweep layer %d group %d\n", Ls[li], g); return 1; }
                    for (int i = 0; i < n; i++) {
                        int k = grp[g][i]; const up_tensor *u = lt(&pk, Ls[li], k);
                        for (int v = 0; v < nv; v++) h = fnv(h, y[i][v], (size_t)u->rows * 4);
                        outs += (long long)u->rows * nv;
                        if (pass == 0 && ni == 1) {
                            uint8_t *cb; uint16_t *sb;
                            if (li == 2) { cb = ramc[k]; sb = rams[k]; } else if (read_rows(fd, u, (int)u->rows, &cb, &sb)) { printf("FAIL: read\n"); return 1; }
                            long long b = check(cb, sb, (int)u->rows, (int)u->cols, xin[li][g], nv, y[i], u->rows <= 4096, NULL);
                            if (b) printf("  layer %d %s: %lld of %lld differ\n", Ls[li], LM[k], b, (long long)u->rows * nv);
                            bad += b;
                            if (li != 2) { free(cb); free(sb); }
                            for (int v = 0; v < nv; v++) keep[li][k][v] = y[i][v];
                        } else {
                            if (pass == 1 && ni == 1)
                                for (int v = 0; v < nv; v++) if (memcmp(keep[li][k][v], y[i][v], (size_t)u->rows * 4)) { bad++; printf("  pass 2 differs: layer %d %s\n", Ls[li], LM[k]); }
                            for (int v = 0; v < nv; v++) free(y[i][v]);
                        }
                    }
                }
            }
        }
        const up_tensor *u = up_find(&pk, "lm_head.weight");
        if (u) {
            float *x[2], *y[2]; for (int v = 0; v < 2; v++) { x[v] = malloc((size_t)u->cols * 4); y[v] = malloc((size_t)u->rows * 4); for (int k = 0; k < (int)u->cols; k++) x[v][k] = frand(); }
            gs_mat m = { u->coff, u->soff, (int)u->rows, (int)u->cols, NULL, NULL, y };
            int r = gsv_sweep(s, &m, 1, (const float *const *)x, 2);
            if (r == -2) printf("lm_head: not resident and larger than a slot (gsv_sweep -2: engine keeps its own path)\n");
            else if (r) { printf("FAIL: lm_head sweep\n"); return 1; }
            else {
                uint8_t *cb; uint16_t *sb;
                if (read_rows(fd, u, (int)u->rows, &cb, &sb)) { printf("FAIL: read lm_head\n"); return 1; }
                long long b = check(cb, sb, (int)u->rows, (int)u->cols, x, 2, y, 0, NULL);
                printf("lm_head: %lld of %lld differ\n", b, (long long)u->rows * 2);
                bad += b; outs += (long long)u->rows * 2;
                for (int v = 0; v < 2; v++) h = fnv(h, y[v], (size_t)u->rows * 4);
                free(cb); free(sb);
            }
        }
        long long sw, hits, res; gsv_test_counters(s, &sw, &hits, &res);
        printf("real sweeps (layers 0, 1 streamed; 2 RAM tier; %d resident if it fit; lm_head): %lld outputs, %lld differ, %lld sweeps, %lld prefetch hits, %lld resident matrix calls; hash %016llx\n",
               layers - 1, outs, bad, sw, hits, res, (unsigned long long)h);
        if (bad) fails++;
    }

    /* 4: fuzz */
    {
        long long bad = 0, outs = 0, nanc = 0; uint64_t h = 1469598103934665603ull; int worst = -1;
        for (int c = 0; c < ncase; c++) {
            int cols = 128 * (1 + (int)(rnext() % 156));   /* up to 19968, the widest input the engine has */
            int nv = 1 + (int)(rnext() % 64);
            int rows = 1 + (int)(rnext() % 20000);
            while (rows > 1 && ((long long)rows * cols * nv > 6000000ll || (long long)rows * cols > 48000000ll)) rows = rows / 2;
            int ng = cols / UP_G;
            uint8_t *cb = malloc((size_t)rows * cols); uint16_t *sb = malloc((size_t)rows * ng * 2);
            for (size_t i = 0; i < (size_t)rows * cols; i++) cb[i] = (uint8_t)(rnext() >> 24);
            for (size_t i = 0; i < (size_t)rows * ng; i++) {
                uint32_t z = rnext(), cls = z % 100; uint16_t sgn = (uint16_t)((z >> 7) & 1u) << 15, m = (uint16_t)((z >> 12) & 1023u);
                uint16_t e = (uint16_t)(5 + (z >> 22) % 16);
                if (cls < 5) e = 0; else if (cls < 7) { e = 0; m = 0; } else if (cls == 7) { e = 31; m = 0; } else if (cls == 8) { e = 31; m |= 1; } else if (cls == 9) { e = 30; m = 1023; }
                sb[i] = (uint16_t)(sgn | (e << 10) | m);
            }
            float **x = malloc(sizeof(float *) * nv), **y = malloc(sizeof(float *) * nv);
            for (int v = 0; v < nv; v++) {
                x[v] = malloc((size_t)cols * 4); y[v] = malloc((size_t)rows * 4);
                for (int k = 0; k < cols; k++) {
                    uint32_t z = rnext() % 100; x[v][k] = frand();
                    if (z < 2) x[v][k] = (z & 1) ? -0.0f : 0.0f; else if (z == 2) x[v][k] = 1e-40f; else if (z == 3) x[v][k] *= 1e15f;
                }
            }
            int r = gsv_test_gemv_host(s, cb, sb, rows, cols, (const float *const *)x, nv, y, 0);
            if (r) { printf("FAIL: fuzz case %d run (%d) rows %d cols %d nv %d\n", c, r, rows, cols, nv); return 1; }
            long long b = check(cb, sb, rows, cols, x, nv, y, (c % 4) == 0, &nanc);
            if (b && worst < 0) { worst = c; printf("  fuzz case %d differs: rows %d cols %d nv %d, %lld values\n", c, rows, cols, nv, b); }
            bad += b; outs += (long long)rows * nv;
            for (int v = 0; v < nv; v++) { h = fnv(h, y[v], (size_t)rows * 4); free(x[v]); free(y[v]); }
            free(x); free(y); free(cb); free(sb);
        }
        printf("fuzz: %d cases (seed %u), %lld outputs, %lld differ, %lld NaN-class pairs (both NaN); hash %016llx\n",
               ncase, (unsigned)seed0, outs, bad, nanc, (unsigned long long)h);
        if (bad) fails++;
    }

    /* 5: denormal stress */
    {
        int rows = 512, cols = 4096, nv = 8, ng = cols / UP_G;
        uint8_t *cb = malloc((size_t)rows * cols); uint16_t *sb = malloc((size_t)rows * ng * 2);
        for (size_t i = 0; i < (size_t)rows * cols; i++) cb[i] = (uint8_t)(rnext() >> 24);
        for (size_t i = 0; i < (size_t)rows * ng; i++) {
            uint32_t z = rnext(), k = (z >> 8) % 10; uint16_t sg = (uint16_t)((z & 1u) << 15), m = (uint16_t)((z >> 16) & 1023u);
            uint16_t e = k < 4 ? 0 : k < 8 ? (uint16_t)(1 + (z >> 12) % 4) : (uint16_t)(10 + (z >> 12) % 8);
            if (k < 4 && !m) m = 1;
            sb[i] = (uint16_t)(sg | (e << 10) | m);
        }
        float *x[8], *y[8], *cpu[8], *ftz[8];
        for (int v = 0; v < nv; v++) {
            x[v] = malloc((size_t)cols * 4); y[v] = malloc((size_t)rows * 4); cpu[v] = malloc((size_t)rows * 4); ftz[v] = malloc((size_t)rows * 4);
            for (int k = 0; k < cols; k++) {
                uint32_t z = rnext(), k2 = (z >> 28) % 16, b = rnext();
                if (k2 < 9) b &= 0x807FFFFFu;                                          /* denormal */
                else if (k2 < 14) b = (b & 0x807FFFFFu) | ((1u + (z >> 4) % 3u) << 23); /* tiny normal */
                else b &= 0x80000000u;                                                  /* signed zero */
                memcpy(&x[v][k], &b, 4);
            }
        }
        int r = gsv_test_gemv_host(s, cb, sb, rows, cols, (const float *const *)x, nv, y, 0);
        if (r) { printf("FAIL: denormal stress run (%d)\n", r); return 1; }
        long long b = check(cb, sb, rows, cols, x, nv, y, 1, NULL);
        int8_t *q = malloc((size_t)cols); float *sd = malloc((size_t)ng * 4), o[8];
        long long den_out = 0, ftz_diff = 0;
        for (int rr = 0; rr < rows; rr++) {
            uf_unpack_row(cb + (size_t)rr * cols, sb + (size_t)rr * ng, cols, 8, q, sd);
            uf_dot(0, q, sd, cols, (const float *const *)x, nv, o);
            for (int v = 0; v < nv; v++) { cpu[v][rr] = o[v]; if (isdenbits(&o[v])) den_out++; }
        }
#ifdef UF_X86
        unsigned int csr = _mm_getcsr();
        _mm_setcsr(csr | 0x8040u);               /* FTZ + DAZ: what a flushing GPU would do */
        for (int rr = 0; rr < rows; rr++) {
            uf_unpack_row(cb + (size_t)rr * cols, sb + (size_t)rr * ng, cols, 8, q, sd);
            uf_dot(0, q, sd, cols, (const float *const *)x, nv, o);
            for (int v = 0; v < nv; v++) ftz[v][rr] = o[v];
        }
        _mm_setcsr(csr);
        for (int v = 0; v < nv; v++) for (int rr = 0; rr < rows; rr++) if (memcmp(&ftz[v][rr], &cpu[v][rr], 4)) ftz_diff++;
#endif
        uint64_t h = 1469598103934665603ull;
        for (int v = 0; v < nv; v++) h = fnv(h, y[v], (size_t)rows * 4);
        printf("denormal stress: %d x %d, %d vectors, %lld outputs, %lld differ, %lld CPU outputs denormal; CPU with FTZ+DAZ differs in %lld outputs (the case depends on denormals); hash %016llx\n",
               rows, cols, nv, (long long)rows * nv, b, den_out, ftz_diff, (unsigned long long)h);
        if (b || !den_out || !ftz_diff) fails++;
        for (int v = 0; v < nv; v++) { free(x[v]); free(y[v]); free(cpu[v]); free(ftz[v]); }
        free(q); free(sd); free(cb); free(sb);
    }

    /* 6: slot assembly */
    {
        static const size_t chunks[5] = { 4096, 8192, 65536, (size_t)1 << 20, (size_t)4 << 20 };
        int bad = 0, cases = 24;
        for (int c = 0; c < cases; c++) {
            int L = (int)(rnext() % (unsigned)layers), k = (int)(rnext() % 8u);
            const up_tensor *u = lt(&pk, L, k);
            size_t ch = chunks[rnext() % 5];
            int maxr = (int)u->rows; long long lim = ch < 65536 ? 300000ll : 60000000ll;
            while (maxr > 1 && (long long)maxr * u->cols > lim) maxr /= 2;
            int rows = 1 + (int)(rnext() % (unsigned)maxr);
            gs_mat m = { u->coff, u->soff, rows, (int)u->cols, NULL, NULL, NULL };
            uint8_t *gc = malloc((size_t)rows * u->cols), *fc; uint16_t *gsb = malloc((size_t)rows * (u->cols / UP_G) * 2), *fs;
            if (gsv_test_roundtrip(s, &m, ch, gc, gsb)) { printf("FAIL: roundtrip run\n"); return 1; }
            if (read_rows(fd, u, rows, &fc, &fs)) { printf("FAIL: read\n"); return 1; }
            int ok = !memcmp(gc, fc, (size_t)rows * u->cols) && !memcmp(gsb, fs, (size_t)rows * (u->cols / UP_G) * 2);
            if (!ok) { bad++; printf("  slot bytes differ: layer %d %s rows %d chunk %zu\n", L, LM[k], rows, ch); }
            free(gc); free(gsb); free(fc); free(fs);
        }
        printf("slot assembly: %d cases, %d differ (copies %s)\n", cases, bad, gsv_test_threaded(s) ? "on their own queue" : "inline");
        if (bad) fails++;
    }
    gsv_close(s);
    printf("%s: %d failing checks\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}