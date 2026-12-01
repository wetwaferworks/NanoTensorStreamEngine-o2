/* test_gc_pick.c - the CUDA lane of the Ozaki II scale search against the CPU search, group by group and byte by byte.
 *
 * For synthetic tensors built to hit the corners (bf16 and plain fp32 values, Gaussian and heavy tails, one outlier
 * per group, lattice groups that pack with zero error, ties, f16-subnormal and zero scales, one-sided groups, short
 * last groups) and every recipe / clip bound / window below, it checks:
 *   1. the picks: the GPU's two winners per group equal the CPU search's (uc_search, pk_mconv scan), except for
 *      groups the GPU hands back to the CPU (counted, and they must stay rare);
 *   2. the pick path: codes, scales and per-row counters from uc_quant_row_pk / quant_row with the GPU's picks are
 *      byte-identical to the CPU path; also with the CPU's own picks (this checks the host side without a GPU).
 * usage: test_gc_pick [--cpu-only] [--heavy] [--upload-default] [--seed N]     exit 0 only if every check passes.
 * Build: accel\build-gpuconv.bat. Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "u_conv.h"
/* The plus-one half needs pk_mconv.c (tools/plusone/o2mid) and PK_M in pk1.h; a tree without those tests the U half
 * only. pk_mconv.c's own main becomes an unused static function (so the test needs no checkpoint loader). */
#if defined(__has_include)
#if __has_include("pk_mconv.c")
#define GC_TEST_P 1
#endif
#endif
#ifdef GC_TEST_P
#define main static pk_mconv_main_unused
#include "pk_mconv.c"
#undef main
#else
#include <time.h>
#endif
#ifdef NQ2_GPU
#include "gc_cuda.h"
#endif

static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static double uni(void) { return ((rnd() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
static double gauss(void) { return sqrt(-2.0 * log(uni())) * cos(6.283185307179586 * uni()); }
static float bf16(float x) { uint32_t u; memcpy(&u, &x, 4); u += 0x7fffu + ((u >> 16) & 1u); u &= 0xffff0000u; memcpy(&x, &u, 4); return x; }

#define NKIND 12
static const char *kind_name[NKIND] = {"gauss", "laplace", "outlier", "lattice", "ties", "tiny", "subnormal-scale", "huge", "one-sided", "sparse", "fp32", "mixed"};
static void gen(float *w, int R, int C, int kind)
{
    for (int r = 0; r < R; r++) for (int g0 = 0; g0 < C; g0 += 128) {
        int n = C - g0 < 128 ? C - g0 : 128; float *p = w + (size_t)r * C + g0;
        int k = kind == 11 ? (int)(rnd() % 10) : kind; double sc = 0.02 * pow(2.0, (double)(rnd() % 9) - 4.0);
        for (int i = 0; i < n; i++) {
            double v;
            switch (k) {
            case 0: v = gauss() * sc; break;
            case 1: v = (uni() < 0.5 ? -1 : 1) * -log(uni()) * sc; break;
            case 2: v = gauss() * sc; break;
            case 3: { int q = (int)(rnd() % 15) - 7; v = q * ldexp(1.0, -9 - (int)(r % 5)); if (r % 3 == 1) v *= 3; break; }
            case 4: { static const double t[5] = {-0.03, -0.01, 0.0, 0.01, 0.03}; v = t[rnd() % 5] * (1 + (r % 4)); break; }
            case 5: v = gauss() * 1e-6; break;
            case 6: v = gauss() * 3e-8 * (1 + (rnd() % 4)); break;
            case 7: v = gauss() * 900.0; break;
            case 8: v = fabs(gauss()) * sc * ((r & 1) ? -1 : 1); break;
            case 9: v = (rnd() % 16 == 0) ? gauss() * sc : 0.0; break;
            default: v = gauss() * sc; break;
            }
            p[i] = kind == 10 ? (float)v : bf16((float)v);
        }
        if (k == 2) { int j = (int)(rnd() % n); p[j] = bf16(p[j] * (float)(8 + rnd() % 24)); }
        if (kind != 10 && k == 9 && rnd() % 4 == 0) for (int i = 0; i < n; i++) p[i] = 0.f;   /* whole zero groups */
    }
}

static long fails, checks;
#ifdef NQ2_GPU
static long gpu_cpu_groups, gpu_groups;
#endif
static void fail(const char *what, const char *ctx) { fails++; if (fails <= 30) fprintf(stderr, "FAIL %s: %s\n", what, ctx); }

/* the CPU search's answer for every group of a row, in the lane's terms */
static void ref_upicks(const uc_opts *o, const float *w, int cols, uc_pick *pk)
{
    int NG = (cols + 127) / 128, qmax = up_qmax(o->bits), lo_n = o->neg ? -(qmax + 1) : -qmax;
    for (int gi = 0; gi < NG; gi++) {
        const float *s0 = w + (size_t)gi * 128; int n = gi * 128 + 128 <= cols ? 128 : cols - gi * 128; float m = 0.f, pm = 0.f, nm = 0.f;
        for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; if (s0[k] > pm) pm = s0[k]; if (-s0[k] > nm) nm = -s0[k]; }
        float s = m > 0.f ? m / (float)qmax : 1.f; uint16_t h0 = up_f2h(s); float sd0 = up_h2f(h0); int zs0 = !(sd0 > 0.f);
        double e0 = 0; if (zs0) { for (int k = 0; k < n; k++) e0 += (double)s0[k] * s0[k]; } else e0 = uc_sse_div(s0, n, sd0, -qmax, qmax);
        memset(&pk[gi], 0, sizeof pk[gi]); pk[gi].hnc = h0;
        if (m == 0.f) continue;
        uc_best B; uc_best_init(&B, h0, e0, -qmax); uc_search(o, s0, n, m, pm, nm, s, h0, lo_n, qmax, &B);
        pk[gi].snc = (uint8_t)B.snc; if (B.snc != UC_SRC_BASE) pk[gi].hnc = B.hnc;
        if (B.ec < INFINITY) { pk[gi].flags = UC_PICK_CLIP; pk[gi].hc = B.hc; pk[gi].sc = (uint8_t)B.sc; }
    }
}
#ifdef GC_TEST_P
static void ref_ppicks(const pk_fmt *F, const mopt *o, const float *w, int cols, const uint16_t *h0s, mpick *pk)
{
    int NG = (cols + 127) / 128;
    for (int gi = 0; gi < NG; gi++) {
        const float *s0 = w + (size_t)gi * 128; int n = gi * 128 + 128 <= cols ? 128 : cols - gi * 128; float m = 0.f;
        for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
        memset(&pk[gi], 0, sizeof pk[gi]); pk[gi].hnc = h0s[gi];
        if (!(pk_h2f(h0s[gi]) > 0.f) || m == 0.f) continue;
        double enc, ec; uint16_t hnc, hc; int cc; float cm, cr;
        scan(F, o, s0, n, m, h0s[gi], &enc, &hnc, &ec, &hc, &cc, &cm, &cr);
        pk[gi].hnc = hnc; pk[gi].snc = hnc != h0s[gi];
        if (ec < INFINITY) { pk[gi].flags = MP_CLIP; pk[gi].hc = hc; pk[gi].sc = 1; }
    }
}
#endif
static int same_pick(const uc_pick *a, const uc_pick *b)
{
    if (a->hnc != b->hnc || a->snc != b->snc || (a->flags & UC_PICK_CLIP) != (b->flags & UC_PICK_CLIP)) return 0;
    if ((a->flags & UC_PICK_CLIP) && (a->hc != b->hc || a->sc != b->sc)) return 0;
    return 1;
}

static int use_gpu = 1;
static void run_u(const float *w, int R, int C, const char *rec, int bits, const char *clip, const char *win, const char *kn)
{
    uc_opts o; char why[256], ctx[400];
    if (uc_parse(&o, bits, rec, why, sizeof why)) return;   /* neg at U8 is refused, as in the converter */
    if (clip && !o.noclip) { sscanf(clip, "%d:%f:%f", &o.clip_max_count, &o.clip_max_steps, &o.clip_min_gain); if (uc_check(&o, why, sizeof why)) return; }
    if (win) { sscanf(win, "%f:%f", &o.win_lo, &o.win_hi); if (uc_check(&o, why, sizeof why)) return; }
    snprintf(ctx, sizeof ctx, "U%d %s clip %s window %s data %s %dx%d", bits, rec, clip ? clip : "default", win ? win : "default", kn, R, C);
    int NG = (C + 127) / 128, GB = up_gbytes(bits); size_t cb = (size_t)R * NG * GB, sb = (size_t)R * NG;
    uint8_t *c1 = malloc(cb), *c2 = malloc(cb); uint16_t *s1 = malloc(sb * 2), *s2 = malloc(sb * 2); uc_stats *t1 = calloc(R, sizeof(uc_stats)), *t2 = calloc(R, sizeof(uc_stats));
    uc_pick *pr = malloc(sb * sizeof(uc_pick)), *pg = malloc(sb * sizeof(uc_pick));
    for (int r = 0; r < R; r++) { uc_quant_row(&o, w + (size_t)r * C, C, c1 + (size_t)r * NG * GB, s1 + (size_t)r * NG, &t1[r]); ref_upicks(&o, w + (size_t)r * C, C, pr + (size_t)r * NG); }
    /* the host side alone: the CPU's own picks through the pick path */
    memset(t2, 0, R * sizeof(uc_stats));
    for (int r = 0; r < R; r++) uc_quant_row_pk(&o, w + (size_t)r * C, C, c2 + (size_t)r * NG * GB, s2 + (size_t)r * NG, &t2[r], pr + (size_t)r * NG);
    checks++; if (memcmp(c1, c2, cb) || memcmp(s1, s2, sb * 2) || memcmp(t1, t2, R * sizeof(uc_stats))) fail("pick path with CPU picks", ctx);
#ifdef NQ2_GPU
    if (use_gpu) {
        int qm = up_qmax(bits); gc_uopt go = {qm, o.neg ? -(qm + 1) : -qm, o.search, o.lattice, o.neg && !o.search, o.clip_max_count, o.clip_max_steps, o.win_lo, o.win_hi};
        checks++;
        if (gc_set_tensor(w, R, C) || gc_upick(&go, (gc_pick *)pg)) fail("gc_upick call", ctx);
        else {
            long bad = 0;
            for (size_t g = 0; g < sb; g++) { gpu_groups++; if (pg[g].flags & UC_PICK_CPU) { gpu_cpu_groups++; continue; }
                const float *s0 = w + (g / NG) * (size_t)C + (g % NG) * 128; int n = (int)(g % NG) * 128 + 128 <= C ? 128 : C - (int)(g % NG) * 128; float m = 0.f; for (int k = 0; k < n; k++) if (fabsf(s0[k]) > m) m = fabsf(s0[k]);
                if (m == 0.f) continue;
                if (!same_pick(&pg[g], &pr[g])) { if (bad++ < 3) fprintf(stderr, "  group %zu: gpu nc %04x/%d clip %d %04x/%d, cpu nc %04x/%d clip %d %04x/%d\n", g, pg[g].hnc, pg[g].snc, pg[g].flags, pg[g].hc, pg[g].sc, pr[g].hnc, pr[g].snc, pr[g].flags, pr[g].hc, pr[g].sc); } }
            checks++; if (bad) fail("GPU picks differ from the CPU search", ctx);
            memset(t2, 0, R * sizeof(uc_stats));
            for (int r = 0; r < R; r++) uc_quant_row_pk(&o, w + (size_t)r * C, C, c2 + (size_t)r * NG * GB, s2 + (size_t)r * NG, &t2[r], pg + (size_t)r * NG);
            checks++; if (memcmp(c1, c2, cb) || memcmp(s1, s2, sb * 2) || memcmp(t1, t2, R * sizeof(uc_stats))) fail("pack bytes with GPU picks", ctx);
        }
    }
#endif
    free(c1); free(c2); free(s1); free(s2); free(t1); free(t2); free(pr); free(pg);
}
#ifdef GC_TEST_P
static void run_p(const float *w, int R, int C, const char *fmt, const mopt *O, const char *kn)
{
    pk_fmt F; char why[256], ctx[400];
    if (pk_fmt_parse(&F, fmt, why, sizeof why)) { fail("format", fmt); return; }
    snprintf(ctx, sizeof ctx, "%s clip %d:%.2f:%.2f window %.2f:%.2f data %s %dx%d", fmt, O->clip_n, O->clip_s, O->clip_g, O->wlo, O->whi, kn, R, C);
    int NG = (C + 127) / 128; size_t cb = (size_t)R * NG * F.gbytes, sb = (size_t)R * NG;
    uint8_t *c1 = malloc(cb), *c2 = malloc(cb); uint16_t *s1 = malloc(sb * 2), *s2 = malloc(sb * 2); mstat *t1 = calloc(R, sizeof(mstat)), *t2 = calloc(R, sizeof(mstat));
    mpick *pr = malloc(sb * sizeof(mpick)), *pg = malloc(sb * sizeof(mpick)); int *bad = calloc(R, sizeof(int));
    job J1 = {&F, O, w, C, NG, c1, s1, t1, bad, NULL, 0}; run_rows(&J1, 0, R);
    job Ja = {&F, O, w, C, NG, c2, s2, t2, bad, NULL, 1}; run_rows(&Ja, 0, R);   /* absmax scales, the lane's start */
    for (int r = 0; r < R; r++) ref_ppicks(&F, O, w + (size_t)r * C, C, s2 + (size_t)r * NG, pr + (size_t)r * NG);
    job J2 = {&F, O, w, C, NG, c2, s2, t2, bad, pr, 2}; run_rows(&J2, 0, R);
    checks++; if (memcmp(c1, c2, cb) || memcmp(s1, s2, sb * 2) || memcmp(t1, t2, R * sizeof(mstat))) fail("pick path with CPU picks (P)", ctx);
#ifdef NQ2_GPU
    if (use_gpu) {
        run_rows(&Ja, 0, R);
        int nv = F.nval; gc_popt go = {nv, (float)F.sv[nv - 1], (float)F.sv[0], (float)(F.sv[nv - 1] - F.sv[nv - 2]), F.inv_unit, F.vtop, F.sv, O->clip_n, O->clip_s, O->wlo, O->whi};
        checks++;
        if (gc_set_tensor(w, R, C) || gc_ppick(&go, s2, (gc_pick *)pg)) fail("gc_ppick call", ctx);
        else {
            long nb = 0;
            for (size_t g = 0; g < sb; g++) { gpu_groups++; if (pg[g].flags & MP_CPU) { gpu_cpu_groups++; continue; }
                if (!(pk_h2f(s2[g]) > 0.f)) continue;
                const float *s0 = w + (g / NG) * (size_t)C + (g % NG) * 128; int n = (int)(g % NG) * 128 + 128 <= C ? 128 : C - (int)(g % NG) * 128; float m = 0.f; for (int k = 0; k < n; k++) if (fabsf(s0[k]) > m) m = fabsf(s0[k]);
                if (m == 0.f) continue;
                if (pg[g].hnc != pr[g].hnc || (pg[g].flags & MP_CLIP) != (pr[g].flags & MP_CLIP) || ((pr[g].flags & MP_CLIP) && pg[g].hc != pr[g].hc)) { if (nb++ < 3) fprintf(stderr, "  group %zu: gpu nc %04x clip %d %04x, cpu nc %04x clip %d %04x\n", g, pg[g].hnc, pg[g].flags, pg[g].hc, pr[g].hnc, pr[g].flags, pr[g].hc); } }
            checks++; if (nb) fail("GPU picks differ from the CPU scan (P)", ctx);
            job J3 = {&F, O, w, C, NG, c2, s2, t2, bad, pg, 2}; run_rows(&J3, 0, R);
            checks++; if (memcmp(c1, c2, cb) || memcmp(s1, s2, sb * 2) || memcmp(t1, t2, R * sizeof(mstat))) fail("pack bytes with GPU picks (P)", ctx);
        }
    }
#endif
    free(c1); free(c2); free(s1); free(s2); free(t1); free(t2); free(pr); free(pg); free(bad);
}
#endif

int main(int argc, char **argv)
{
    int heavy = 0, upload_default = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--cpu-only")) use_gpu = 0; else if (!strcmp(argv[i], "--heavy")) heavy = 1; else if (!strcmp(argv[i], "--upload-default")) upload_default = 1;
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) rs = strtoull(argv[++i], NULL, 0) | 1;
        else { fprintf(stderr, "usage: test_gc_pick [--cpu-only] [--heavy] [--upload-default] [--seed N]\n"); return 2; }
    }
#ifdef NQ2_GPU
    if (use_gpu) { char why[1100]; if (gc_init(0, why, sizeof why)) { fprintf(stderr, "no CUDA lane: %s\n", why); return 1; } printf("device: %s\n", gc_device_name());
        if (!upload_default) { gc_set_threads(3); gc_set_chunk(70001); printf("upload: 3 packing threads, chunks of 70001 weights (--upload-default: 1 thread, one chunk)\n"); } }
#else
    use_gpu = 0;
#endif
    static const char *recs[] = {"search", "noclip", "lattice", "neg", "search+lattice", "search+neg", "lattice+neg", "search+lattice+neg", "noclip+lattice", "noclip+neg", "noclip+lattice+neg"};
    static const char *clips[] = {NULL, "0:0.25:0.10", "2:0.5:0.05", "128:2:0", "1:0:0.10"};
    static const char *wins[] = {NULL, "0.5:1.5", "1:1"};
#ifdef GC_TEST_P
    static const char *fmts[] = {"U4M", "U6M", "S5:1/4", "S5:3/8", "S5:1/2", "S7:1/4", "S9c:1/2"};
#endif
    int shapes[][2] = {{24, 4480}, {16, 300}, {8, 1000}, {40, 128}, {12, 1}};
    int nshape = 5, nclip = heavy ? 5 : 3, nwin = heavy ? 3 : 1;
    for (int kind = 0; kind < NKIND; kind++) for (int si = 0; si < nshape; si++) {
        int R = shapes[si][0] * (heavy ? 4 : 1), C = shapes[si][1]; float *w = malloc((size_t)R * C * 4); gen(w, R, C, kind);
        for (int bi = 0; bi < 3; bi++) for (size_t ri = 0; ri < sizeof recs / sizeof recs[0]; ri++) for (int ci = 0; ci < nclip; ci++) for (int wi = 0; wi < nwin; wi++)
            run_u(w, R, C, recs[ri], 4 + 2 * bi, clips[ci], wins[wi], kind_name[kind]);
#ifdef GC_TEST_P
        for (size_t fi = 0; fi < sizeof fmts / sizeof fmts[0]; fi++) for (int ci = 0; ci < nclip; ci++) {
            mopt O = {1, 1, 0.25f, 0.10f, 0.70f, 1.02f};
            if (ci == 1) O.clip_n = 0; else if (ci == 2) { O.clip_n = 2; O.clip_s = 0.5f; O.clip_g = 0.05f; } else if (ci == 3) { O.clip_n = 128; O.clip_s = 2.f; O.clip_g = 0.f; } else if (ci == 4) O.clip_s = 0.f;
            run_p(w, R, C, fmts[fi], &O, kind_name[kind]);
            if (heavy) { O.wlo = 0.5f; O.whi = 1.5f; run_p(w, R, C, fmts[fi], &O, kind_name[kind]); }
        }
#endif
        free(w);
        fprintf(stderr, "  %-16s done: %ld checks, %ld failed\n", kind_name[kind], checks, fails);
    }
#ifdef NQ2_GPU
    if (use_gpu) { gc_tele t; gc_telemetry(&t);
        printf("GPU groups %llu: %.1f candidates and %.1f blocks screened per group, %llu settled by the exact recompute, %llu left to the CPU (%.4f%%)\n",
            (unsigned long long)t.groups, t.groups ? (double)t.cands / t.groups : 0.0, t.groups ? (double)t.blocks / t.groups : 0.0, (unsigned long long)t.exact, (unsigned long long)t.cpu, gpu_groups ? 100.0 * gpu_cpu_groups / gpu_groups : 0.0);
        gc_shutdown(); }
#endif
#ifndef GC_TEST_P
    printf("note: pk_mconv.c not in this tree; the plus-one half was not tested\n");
#endif
    printf("test_gc_pick: %ld checks, %ld failed%s\n", checks, fails, use_gpu ? "" : " (CPU-side checks only)");
    return fails ? 1 : 0;
}
