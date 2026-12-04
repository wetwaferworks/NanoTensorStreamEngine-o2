/* test_sn_r32.c - the read-path flags must not change a single bit of output.
 *
 *   test_sn_r32 PREFIX SHAPES CONFIG
 *
 * SN_XS_PIN (1: non-expert matrices in RAM, 2: plus the embedding table; on by default, 0 = off, falls back to
 * unpinned when Available at load < pin size + cache budget + SN_XS_PIN_MARGIN_MB (default 4800), off by default when the CUDA lane is
 * planned; the GPU case is only a flag here, no GPU code runs), SN_XS_ROUTER32 (fp32 router gate) and
 * SN_XS_PFX_WHOLE (whole-prompt expert-major prefill; on by default, 0 = off, and the "flags-off" runs set 0) are each run alone, together, with SN_XS_DIRECT and with the
 * hot-expert cache, at 1, 4 and 8 lanes, against flags-off. The stream: a 300-token prompt (more than one 128-token
 * prefill chunk), 24 decode steps, 6 fused verify steps with rollback; every logit is hashed. The engine byte counters
 * (sn_model_io_stats) must show the flags doing their job: PIN moves the dense bytes from disk to RAM, PFX_WHOLE reads
 * fewer prefill bytes than 128-token chunks. Ends with a router micro-benchmark (fp16 table lookups vs fp32). Pure C99. */
#include "../src/sn_model.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

static int fails = 0, checks = 0;
#define CHECK(c, ...) do { checks++; if (!(c)) { fails++; printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); } } while (0)

static void env_set(const char *k, const char *v)
{
#ifdef _WIN32
    char b[200]; snprintf(b, sizeof b, "%s=%s", k, v ? v : ""); _putenv(b);
#else
    if (v) setenv(k, v, 1); else unsetenv(k);
#endif
}

static uint64_t fnv(uint64_t h, const void *p, size_t n)
{
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

static int V;
static int argmax(const float *l) { int b = 0; for (int i = 1; i < V; i++) if (l[i] > l[b]) b = i; return b; }

typedef struct { unsigned long long disk_pf, pin_pf, disk_all, pin_all, pinned, ops_pf; } iost;

static uint64_t run(const char *pfx, const char *shp, const char *cfg, int threads, long long ram, iost *io)
{
    sn_model *m = sn_model_open(pfx, shp, cfg, 512, threads);
    if (!m) { fails++; printf("FAIL: open\n"); return 0; }
    char why[300] = "";
    if (ram) sn_model_cache(m, ram, 0, why, sizeof why);
    V = sn_model_geom(m)->vocab;
    float *lg = (float *)malloc((size_t)8 * V * 4);
    uint64_t h = 1469598103934665603ull;
    enum { NP = 300 };
    int prompt[NP]; for (int i = 0; i < NP; i++) prompt[i] = (i * 37 + 11) % V;
    sn_model_reset(m);
    if (sn_model_prefill(m, prompt, NULL, NULL, NP, lg) != 0) { fails++; printf("FAIL: prefill\n"); }
    h = fnv(h, lg, (size_t)V * 4);
    sn_model_io_stats(m, &io->disk_pf, &io->pin_pf, &io->pinned); io->ops_pf = sn_model_io_ops(m);
    for (int i = 0; i < 24; i++) { int t = argmax(lg); sn_model_step(m, t, lg); h = fnv(h, lg, (size_t)V * 4); }
    for (int i = 0; i < 6; i++) {
        int base = sn_model_pos(m), t = argmax(lg), toks[4] = { t, (t + 5) % V, (t + 9) % V, (t + 13) % V };
        sn_model_step_n(m, toks, 4, lg + V, 1); h = fnv(h, lg + V, (size_t)4 * V * 4);
        sn_model_rollback(m, base, 1 + i % 3, 4);
        sn_model_step(m, toks[0] ^ 1, lg); h = fnv(h, lg, (size_t)V * 4);
    }
    sn_model_io_stats(m, &io->disk_all, &io->pin_all, &io->pinned);
    free(lg); sn_model_close(m);
    return h;
}

typedef struct { const char *name; const char *pin, *r32, *whole, *direct; long long ram; const char *dpf; } cfgv;

/* ---- router micro-benchmark: the two inner loops of sn_model.c gate_job / gate32_job (sums only) ---- */
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static float f16f(uint16_t h)
{
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, f = h & 1023; float v;
    if (e == 0) v = ldexpf((float)f, -24); else if (e == 31) v = f ? NAN : INFINITY; else v = ldexpf((float)(f | 1024), (int)e - 25);
    return s ? -v : v;
}
static void router_bench(int E, int H)
{
    float *lut = (float *)malloc(65536 * 4); for (int i = 0; i < 65536; i++) lut[i] = f16f((uint16_t)i);
    uint16_t *w = (uint16_t *)malloc((size_t)E * H * 2); float *wf = (float *)malloc((size_t)E * H * 4), *x = (float *)malloc((size_t)H * 4);
    double *s0 = (double *)malloc((size_t)E * 8), *s1 = (double *)malloc((size_t)E * 8);
    uint32_t r = 12345;
    for (size_t i = 0; i < (size_t)E * H; i++) { r = r * 1103515245u + 12345u; w[i] = (uint16_t)(0x2000 + (r >> 16) % 0x1800) | (uint16_t)((r & 1) << 15); wf[i] = lut[w[i]]; }
    for (int j = 0; j < H; j++) x[j] = (float)((j * 7919) % 1000) / 1000.0f - 0.5f;
    int reps = 5; double t0 = now_s();
    for (int k = 0; k < reps; k++) for (int ex = 0; ex < E; ex++) { const uint16_t *wr = w + (size_t)ex * H; double a = 0.0; for (int j = 0; j < H; j++) a += (double)lut[wr[j]] * x[j]; s0[ex] = a; }
    double t1 = now_s();
    for (int k = 0; k < reps; k++) {
        int ex = 0;
        for (; ex + 4 <= E; ex += 4) {
            const float *w0 = wf + (size_t)ex * H, *w1 = w0 + H, *w2 = w1 + H, *w3 = w2 + H; double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            for (int j = 0; j < H; j++) { double xj = (double)x[j]; a0 += (double)w0[j] * xj; a1 += (double)w1[j] * xj; a2 += (double)w2[j] * xj; a3 += (double)w3[j] * xj; }
            s1[ex] = a0; s1[ex + 1] = a1; s1[ex + 2] = a2; s1[ex + 3] = a3;
        }
        for (; ex < E; ex++) { const float *wr = wf + (size_t)ex * H; double a = 0; for (int j = 0; j < H; j++) a += (double)wr[j] * (double)x[j]; s1[ex] = a; }
    }
    double t2 = now_s();
    CHECK(memcmp(s0, s1, (size_t)E * 8) == 0, "router fp32 sums differ from fp16-table sums (E %d H %d)", E, H);
    printf("  router E=%d H=%d, one lane, per layer per token: fp16 table %.2f ms, fp32 x4 %.2f ms (%.2fx), sums bit-identical\n",
           E, H, (t1 - t0) * 1e3 / reps, (t2 - t1) * 1e3 / reps, (t1 - t0) / (t2 - t1));
    free(lut); free(w); free(wf); free(x); free(s0); free(s1);
}

int main(int argc, char **argv)
{
    if (argc != 4) { fprintf(stderr, "usage: test_sn_r32 PREFIX SHAPES CONFIG\n"); return 2; }
    const cfgv C[] = {
        { "off",                   NULL, NULL, NULL, NULL, 0, NULL },
        { "PIN=1",                 "1",  NULL, NULL, NULL, 0, NULL },
        { "PIN=2",                 "2",  NULL, NULL, NULL, 0, NULL },
        { "ROUTER32",              NULL, "1",  NULL, NULL, 0, NULL },
        { "PFX_WHOLE",             NULL, NULL, "1",  NULL, 0, NULL },
        { "PIN+ROUTER32+WHOLE",    "1",  "1",  "1",  NULL, 0, NULL },
        { "DIRECT",                NULL, NULL, NULL, "1",  0, NULL },
        { "DIRECT+PIN+R32+WHOLE",  "1",  "1",  "1",  "1",  0, NULL },
        { "cache3MB",              NULL, NULL, NULL, NULL, 3ll << 20, NULL },
        { "cache3MB+PIN+R32+WHOLE","1",  "1",  "1",  NULL, 3ll << 20, NULL },
        { "DIRECT_PF (buffered)",  NULL, NULL, NULL, NULL, 0, "1" },
        { "DIRECT+DIRECT_PF",      NULL, NULL, NULL, "1",  0, "1" },
        { "DIRECT+DIRECT_PF+WHOLE",NULL, NULL, "1",  "1",  0, "1" },
        { "all flags + cache3MB",  "1",  "1",  "1",  "1",  3ll << 20, "1" },
    };
    const int NC = (int)(sizeof C / sizeof C[0]), TH[3] = { 1, 4, 8 };
    uint64_t ref = 0; iost io_off[3], io[3];
    iost io_pin = { 0 }, io_whole = { 0 }, io_dir = { 0 }, io_dpf = { 0 };
    for (int c = 0; c < NC; c++) {
        env_set("SN_XS_PIN", C[c].pin ? C[c].pin : "0"); env_set("SN_XS_PIN_AVAIL_MB", C[c].pin ? "1000000" : NULL); env_set("SN_XS_ROUTER32", C[c].r32); env_set("SN_XS_PFX_WHOLE", C[c].whole ? C[c].whole : "0"); env_set("SN_XS_DIRECT", C[c].direct); env_set("SN_XS_DIRECT_PF", C[c].dpf);
        uint64_t h[3];
        for (int k = 0; k < 3; k++) {
            memset(&io[k], 0, sizeof io[k]);
            h[k] = run(argv[1], argv[2], argv[3], TH[k], C[c].ram, &io[k]);
            if (c == 0 && k == 0) ref = h[0];
            CHECK(h[k] == ref, "%s at %d lanes: hash %016llx differs from flags-off %016llx", C[c].name, TH[k], (unsigned long long)h[k], (unsigned long long)ref);
        }
        printf("  %-24s hash %016llx %016llx %016llx | 4 lanes: prefill disk %8.2f MB pin %8.2f MB, decode disk %8.2f MB pin %8.2f MB, pinned %.2f MB\n",
               C[c].name, (unsigned long long)h[0], (unsigned long long)h[1], (unsigned long long)h[2],
               io[1].disk_pf / 1048576.0, io[1].pin_pf / 1048576.0, (io[1].disk_all - io[1].disk_pf) / 1048576.0, (io[1].pin_all - io[1].pin_pf) / 1048576.0, io[1].pinned / 1048576.0);
        printf("  %-24s prefill read calls (4 lanes) %llu\n", "", io[1].ops_pf);
        if (c == 0) memcpy(io_off, io, sizeof io);
        if (c == 1) io_pin = io[1];
        if (c == 4) io_whole = io[1];
        if (c == 6) io_dir = io[1];
        if (c == 11) io_dpf = io[1];
        CHECK(io[1].disk_all > 0 || C[c].pin, "%s: the byte counter saw no disk reads", C[c].name);
    }
    env_set("SN_XS_PIN", NULL); env_set("SN_XS_PIN_AVAIL_MB", NULL); env_set("SN_XS_ROUTER32", NULL); env_set("SN_XS_PFX_WHOLE", NULL); env_set("SN_XS_DIRECT", NULL); env_set("SN_XS_DIRECT_PF", NULL);
    CHECK(io_dpf.ops_pf < io_dir.ops_pf, "DIRECT_PF: fewer prefill read calls than DIRECT (%llu vs %llu)", io_dpf.ops_pf, io_dir.ops_pf);
    printf("  prefill read calls, 4 lanes: DIRECT %llu, DIRECT+DIRECT_PF %llu; prefill disk bytes %.2f vs %.2f MB\n", io_dir.ops_pf, io_dpf.ops_pf, io_dir.disk_pf / 1048576.0, io_dpf.disk_pf / 1048576.0);
    {   /* PFX_WHOLE is on by default: with the variable unset, prefill must read exactly what PFX_WHOLE=1 reads, same hash */
        iost iod = { 0 };
        env_set("SN_XS_PIN", "0");
        uint64_t hd = run(argv[1], argv[2], argv[3], 4, 0, &iod);
        env_set("SN_XS_PIN", NULL);
        CHECK(hd == ref, "PFX_WHOLE default: hash %016llx differs from flags-off %016llx", (unsigned long long)hd, (unsigned long long)ref);
        CHECK(iod.disk_pf == io_whole.disk_pf, "PFX_WHOLE default: prefill disk bytes %llu != PFX_WHOLE=1 %llu", iod.disk_pf, io_whole.disk_pf);
        printf("  PFX_WHOLE default (unset), 4 lanes: hash %016llx, prefill disk %.2f MB\n", (unsigned long long)hd, iod.disk_pf / 1048576.0);
    }
    CHECK(io_off[1].pin_all == 0 && io_off[1].pinned == 0, "flags off: nothing pinned");
    CHECK(io_pin.pinned > 0 && io_pin.pin_all > 0, "PIN: pinned bytes were used");
    CHECK(io_pin.disk_all - io_pin.disk_pf < io_off[1].disk_all - io_off[1].disk_pf, "PIN: decode reads fewer disk bytes (%llu vs %llu)",
          io_pin.disk_all - io_pin.disk_pf, io_off[1].disk_all - io_off[1].disk_pf);
    CHECK(io_whole.disk_pf <= io_off[1].disk_pf, "PFX_WHOLE: prefill reads no more disk bytes (%llu vs %llu)", io_whole.disk_pf, io_off[1].disk_pf);
    printf("  decode disk bytes, 4 lanes: off %.2f MB, PIN=1 %.2f MB (%.1f%%)\n", (io_off[1].disk_all - io_off[1].disk_pf) / 1048576.0,
           (io_pin.disk_all - io_pin.disk_pf) / 1048576.0, 100.0 * (io_pin.disk_all - io_pin.disk_pf) / (double)(io_off[1].disk_all - io_off[1].disk_pf));
    printf("  prefill disk bytes (300 tokens), 4 lanes: 128-token chunks %.2f MB, whole prompt %.2f MB (%.1f%%)\n", io_off[1].disk_pf / 1048576.0,
           io_whole.disk_pf / 1048576.0, 100.0 * io_whole.disk_pf / (double)io_off[1].disk_pf);
    /* PIN on by default for lane=cpu, SN_XS_PIN=0 off, off by default with the CUDA lane,
     * fallback to unpinned when Available at load < pin + cache + SN_XS_PIN_MARGIN_MB (default 4800), and the default
     * cache's step from 1024 to 512 MB when that is what lets pinning fit.
     * avail: a number = that many MB; "+N" / "-N" = the PIN=1 size (rounded up to whole MB) plus / minus N MB. */
    {
        const struct { const char *name, *pin, *avail, *margin; int want_pin; } D[] = {
            { "default, Available ample",              NULL, "1000000", NULL,   1 },
            { "default, Available 1 MB",               NULL, "1",       NULL,   0 },
            { "default, real Available",               NULL, NULL,      NULL,   -1 },
            { "PIN=1, Available 1 MB",                 "1",  "1",       NULL,   0 },
            { "PIN=0, Available ample",                "0",  "1000000", NULL,   0 },
            { "PIN=2, Available ample",                "2",  "1000000", NULL,   1 },
            { "default, margin 0, avail = pin",        NULL, "+0",      "0",    1 },
            { "default, margin 0, avail < pin",        NULL, "-2",      "0",    0 },
            { "default, avail = pin + 4798 MB",        NULL, "+4798",   NULL,   0 },
            { "default, avail = pin + 4800 MB",        NULL, "+4800",   NULL,   1 },
            { "default, avail = pin + 1536 MB",        NULL, "+1536",   NULL,   0 },
            { "default, cache 100, avail = pin+4900",  NULL, "+4900",   NULL,   1 },
            { "default, cache 100, avail = pin+4898",  NULL, "+4898",   NULL,   0 },
            { "default, cache 100, avail = pin+4800",  NULL, "+4800",   NULL,   0 },
            { "override margin 1536, avail = pin+1536",NULL, "+1536",   "1536", 1 },
            { "override margin 1536, avail = pin+1534",NULL, "+1534",   "1536", 0 },
            { "PIN=0, override margin 0, ample",       "0",  "1000000", "0",    0 },
            { "PIN=1, avail = pin + 4798 MB",          "1",  "+4798",   NULL,   0 },
            { "default, GPU lane planned",             NULL, "1000000", NULL,   0 },
            { "PIN=1, GPU lane planned",               "1",  "1000000", NULL,   1 },
            { "PIN=2, GPU lane planned",               "2",  "1000000", NULL,   1 },
            { "PIN=0, GPU lane planned",               "0",  "1000000", NULL,   0 },
        };
        unsigned long long pmb = (io_pin.pinned + 1048575ull) / 1048576ull;   /* PIN=1 size, rounded up to whole MB */
        printf("  default PIN: PIN=1 holds %llu bytes (%llu MB rounded up)\n", io_pin.pinned, pmb);
        for (size_t c = 0; c < sizeof D / sizeof D[0]; c++) {
            const char *av = D[c].avail; char avb[32];
            if (av && (av[0] == '+' || av[0] == '-')) {
                long long d = atoll(av + 1), v = av[0] == '+' ? (long long)pmb + d : (long long)pmb - d;
                snprintf(avb, sizeof avb, "%lld", v < 0 ? 0 : v); av = avb;
            }
            sn_model_pin_plan(strstr(D[c].name, "cache 100") ? 100ll << 20 : 0, strstr(D[c].name, "GPU lane") != NULL);   /* flag only: no GPU code runs */
            env_set("SN_XS_PIN", D[c].pin); env_set("SN_XS_PIN_AVAIL_MB", av); env_set("SN_XS_PIN_MARGIN_MB", D[c].margin); env_set("SN_XS_PFX_WHOLE", "0");
            uint64_t h[3];
            for (int k = 0; k < 3; k++) {
                memset(&io[k], 0, sizeof io[k]);
                h[k] = run(argv[1], argv[2], argv[3], TH[k], 0, &io[k]);
                CHECK(h[k] == ref, "%s at %d lanes: hash %016llx differs from flags-off %016llx", D[c].name, TH[k], (unsigned long long)h[k], (unsigned long long)ref);
                if (D[c].want_pin == 1) CHECK(io[k].pinned > 0 && io[k].pin_all > 0, "%s at %d lanes: expected pinned, got %llu bytes", D[c].name, TH[k], io[k].pinned);
                if (D[c].want_pin == 0) CHECK(io[k].pinned == 0 && io[k].pin_all == 0, "%s at %d lanes: expected unpinned, got %llu bytes", D[c].name, TH[k], io[k].pinned);
                if (D[c].want_pin == 1 && !(D[c].pin && !strcmp(D[c].pin, "2"))) CHECK(io[k].pinned == io_pin.pinned, "%s: pinned %llu != PIN=1 %llu", D[c].name, io[k].pinned, io_pin.pinned);
                if (D[c].want_pin == 0) CHECK(io[k].disk_all == io_off[k].disk_all, "%s at %d lanes: unpinned disk bytes %llu != flags-off %llu", D[c].name, TH[k], io[k].disk_all, io_off[k].disk_all);
            }
            printf("  %-40s hash %016llx %016llx %016llx | pinned %.2f MB\n", D[c].name, (unsigned long long)h[0], (unsigned long long)h[1], (unsigned long long)h[2], io[1].pinned / 1048576.0);
        }
        /* The default expert cache steps down from 1024 to 512 MB when that is what lets pinning fit (sn_model_pin_step).
         * avail is relative to the PIN=1 size as above; margin is the default 4800 MB unless set. */
        const struct { const char *name, *pin, *avail, *margin; long long cache_mb, step_mb; int gpu, want_pin; long long want_used_mb; } S[] = {
            { "cache 1024 step 512, fits at 1024",        NULL, "+5824",   NULL,  1024, 512, 0, 1, 1024 },
            { "cache 1024 step 512, fits only at 512",    NULL, "+5823",   NULL,  1024, 512, 0, 1,  512 },
            { "cache 1024 step 512, fits at 512 exactly", NULL, "+5312",   NULL,  1024, 512, 0, 1,  512 },
            { "cache 1024 step 512, fits at neither",     NULL, "+5310",   NULL,  1024, 512, 0, 0, 1024 },
            { "cache 1024 no step, fits only at 512",     NULL, "+5823",   NULL,  1024,   0, 0, 0, 1024 },
            { "cache 1024 step 512, margin 0, at 512",    NULL, "+512",    "0",   1024, 512, 0, 1,  512 },
            { "cache 1024 step 512, PIN=0",               "0",  "+5312",   NULL,  1024, 512, 0, 0, 1024 },
            { "cache 1024 step 512, GPU lane planned",    NULL, "+5312",   NULL,  1024, 512, 1, 0, 1024 },
            { "cache 1024 step 512, PIN=1, at 512",       "1",  "+5312",   NULL,  1024, 512, 0, 1,  512 },
            { "cache 1024 step 512, ample",               NULL, "1000000", NULL,  1024, 512, 0, 1, 1024 },
        };
        for (size_t c = 0; c < sizeof S / sizeof S[0]; c++) {
            const char *av = S[c].avail; char avb[32];
            if (av && (av[0] == '+' || av[0] == '-')) {
                long long d = atoll(av + 1), v = av[0] == '+' ? (long long)pmb + d : (long long)pmb - d;
                snprintf(avb, sizeof avb, "%lld", v < 0 ? 0 : v); av = avb;
            }
            sn_model_pin_plan(S[c].cache_mb << 20, S[c].gpu); sn_model_pin_step(S[c].step_mb << 20);
            env_set("SN_XS_PIN", S[c].pin); env_set("SN_XS_PIN_AVAIL_MB", av); env_set("SN_XS_PIN_MARGIN_MB", S[c].margin); env_set("SN_XS_PFX_WHOLE", "0");
            uint64_t h[3];
            for (int k = 0; k < 3; k++) {
                memset(&io[k], 0, sizeof io[k]);
                h[k] = run(argv[1], argv[2], argv[3], TH[k], 0, &io[k]);
                long long used = sn_model_pin_reserve_used() >> 20;
                CHECK(h[k] == ref, "%s at %d lanes: hash %016llx differs from flags-off %016llx", S[c].name, TH[k], (unsigned long long)h[k], (unsigned long long)ref);
                if (S[c].want_pin) CHECK(io[k].pinned == io_pin.pinned && io[k].pin_all > 0, "%s at %d lanes: expected pinned, got %llu bytes", S[c].name, TH[k], io[k].pinned);
                else CHECK(io[k].pinned == 0 && io[k].pin_all == 0 && io[k].disk_all == io_off[k].disk_all, "%s at %d lanes: expected unpinned, got %llu bytes", S[c].name, TH[k], io[k].pinned);
                CHECK(used == S[c].want_used_mb, "%s at %d lanes: cache settled on %lld MB, expected %lld", S[c].name, TH[k], used, S[c].want_used_mb);
            }
            printf("  %-40s hash %016llx %016llx %016llx | pinned %.2f MB, cache %lld MB\n", S[c].name, (unsigned long long)h[0], (unsigned long long)h[1], (unsigned long long)h[2],
                   io[1].pinned / 1048576.0, sn_model_pin_reserve_used() >> 20);
        }
        sn_model_pin_step(0);
        env_set("SN_XS_PIN", NULL); env_set("SN_XS_PIN_AVAIL_MB", NULL); env_set("SN_XS_PIN_MARGIN_MB", NULL); env_set("SN_XS_PFX_WHOLE", NULL); sn_model_pin_plan(0, 0);
    }
    router_bench(512, 4096);
    router_bench(512, 2688);
    printf("%d checks, %d failed\n", checks, fails);
    return fails ? 1 : 0;
}
