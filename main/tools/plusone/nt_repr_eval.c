/* nt_repr_eval.c - Crew R evaluation harness for the representation
 * policy research prototype (nt_repr_policy.h). Built native, run
 * manually (like u_cback_bench / u_aligned_bench), never in check.
 *
 * What it does:
 *   1. Re-measures every policy constant on THIS bench (packed
 *      dispatched lane cb_fixp_gemv_auto, transient-tile form
 *      cb_fixp_gemv, persistent aligned ua_fixp_gemv_auto after
 *      ua_convert, and the production converter's full-call cost) at
 *      Crew N's three geometries plus the largest projection-shaped
 *      tensor of the field Qwen3-1.7B UDEC8 pack, decode (B=1) and
 *      batched (B=64 independent sweeps, Crew N's definition). The
 *      per-sweep timing includes activation quantization, as Crew N's
 *      headline figures did. Form outputs are memcmp-checked against
 *      each other once per geometry.
 *   2. Runs the policy against an independently coded oracle over the
 *      grid: session lengths {1, 8, 32, 128, 512, 2048} tokens,
 *      prefill 1, memory ceilings {tight, comfortable, unconstrained}
 *      under a stated headroom model. Agreement and cost regret are
 *      reported per geometry, with the regimes map printed.
 *   3. Runs the skewed-access special case (six tensors, access
 *      counts [32, 16, 8, 4, 2, 1]) - labeled MoE/adapter pattern,
 *      NOT the dense-transformer general case.
 *
 * Usage: nt_repr_eval [pack_path] [csv_path]
 * Defaults follow the Makefile's convention for the field pack
 * (relative to the build output dir). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "nt_repr_policy.h"

static uint64_t rng_s;
static uint64_t rng_u(void) { rng_s += 0x9e3779b97f4a7c15ull; uint64_t z = rng_s; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
static float frand(void) { return (float)(rng_u() >> 40) / 16777216.f; }
static float gauss(void) { float u1 = frand(); if (u1 < 1e-9f) u1 = 1e-9f; float u2 = frand(); return sqrtf(-2.f * logf(u1)) * cosf(6.283185307179586f * u2); }

#if defined(__x86_64__) || defined(__i386__)
#include <x86intrin.h>
static uint64_t rdtsc(void) { return __rdtsc(); }
#else
static uint64_t rdtsc(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec; }
#endif
static double calibrate_ghz(void) {
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    uint64_t t0 = rdtsc();
    struct timespec req = { 0, 100000000L };
    nanosleep(&req, NULL);
    uint64_t t1 = rdtsc();
    clock_gettime(CLOCK_MONOTONIC, &b);
    double s = (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) * 1e-9;
    return (double)(t1 - t0) / s / 1e9;
}
static int cmp_d(const void *p, const void *q) { double a = *(const double *)p, b = *(const double *)q; return (a > b) - (a < b); }
static double median(double *v, int n) { qsort(v, (size_t)n, sizeof(double), cmp_d); return v[n / 2]; }

#define NB 64   /* batched = NB independent sweeps (Crew N's definition) */

typedef struct {
    char name[64];
    int bits, sfmt, rows, cols;
    rp_costs meas;        /* measured on this bench */
    double conv_ns_w;     /* measured converter cost, ns per weight */
    uint64_t weights;
} geom_t;

/* One full token step for a form: quantize the activation, scan its
 * bound, run the lane. Returns 0 on success. form: RP_*. */
static int sweep(int form, const uint8_t *codes, const void *scales, const ua_tensor *A,
                 int bits, int sfmt, int rows, int cols,
                 const float *x, int32_t *xq, float *y) {
    cb_qstats qs;
    if (cb_fixp_quantize(x, cols, 24, xq, &qs) != CB_OK) return -1;
    int64_t xm = 0;
    for (int k = 0; k < cols; k++) { int64_t v = xq[k] < 0 ? -(int64_t)xq[k] : (int64_t)xq[k]; if (v > xm) xm = v; }
    if (form == RP_ALIGNED) {
        if (sfmt == UD_SFMT_F32) return ua_fixp_gemv_auto_f32(A->counts, (const float *)A->scales, rows, cols, bits, xq, 24, xm, y);
        return ua_fixp_gemv_auto(A->counts, (const uint16_t *)A->scales, rows, cols, bits, xq, 24, xm, y);
    }
    if (sfmt == UD_SFMT_F32) {
        if (form == RP_PACKED) return cb_fixp_gemv_auto_f32(codes, (const float *)scales, rows, cols, bits, xq, 24, xm, y);
        return -2;   /* no scalar _f32 raw entry measured; not used on the sfmt 2 path here */
    }
    if (form == RP_PACKED) return cb_fixp_gemv_auto(codes, (const uint16_t *)scales, rows, cols, bits, xq, 24, xm, y);
    return cb_fixp_gemv(codes, (const uint16_t *)scales, rows, cols, bits, xq, 24, xm, y);
}

static void measure(geom_t *G, const uint8_t *codes, const void *scales, const ud_tensor *T, double ghz) {
    int rows = G->rows, cols = G->cols, bits = G->bits, sfmt = G->sfmt;
    double W = (double)rows * cols;
    G->weights = (uint64_t)rows * cols;
    /* conversion: Crew O's production converter, priced at FULL-CALL
     * scope (ua_conv_timing.total_seconds: allocation, widening,
     * scales copy, digest seal - Disposition A1, 2026-12-11). The
     * widen-scope subtotal (Ai.conv_seconds) is a different, smaller
     * quantity and is never a session price. */
    int nconv = G->weights > 20000000 ? 3 : 5;
    double *cv = (double *)malloc((size_t)nconv * sizeof(double));
    ua_tensor A; char why[256];
    for (int i = 0; i < nconv; i++) {
        ua_tensor Ai;
        if (ua_convert(codes, scales, bits, sfmt, T, &Ai, why, sizeof why) != UA_OK) { printf("convert failed: %s\n", why); exit(1); }
        cv[i] = Ai.timing.total_seconds * 1e9 / W;
        if (i == 0) A = Ai; else ua_free(&Ai);
    }
    G->conv_ns_w = median(cv, nconv); free(cv);
    G->meas.c_conv = G->conv_ns_w * ghz;
    /* activations */
    float *xs = (float *)malloc((size_t)NB * cols * 4);
    rng_s = 0xAC71E5ull ^ (uint64_t)rows;
    for (size_t i = 0; i < (size_t)NB * cols; i++) xs[i] = gauss();
    int32_t *xq = (int32_t *)malloc((size_t)cols * 4);
    float *y = (float *)malloc((size_t)rows * 4);
    float *yref = (float *)malloc((size_t)rows * 4);
    /* identity across forms, once */
    for (int f = 0; f < 3; f++) {
        if (sweep(f, codes, scales, &A, bits, sfmt, rows, cols, xs, xq, y) != CB_OK) { printf("sweep failed form %d at %s\n", f, G->name); exit(1); }
        if (f == 0) memcpy(yref, y, (size_t)rows * 4);
        else if (memcmp(yref, y, (size_t)rows * 4) != 0) { printf("FORM OUTPUT MISMATCH at %s form %d\n", G->name, f); exit(1); }
    }
    int reps = G->weights > 20000000 ? 7 : 9;
    double *buf = (double *)malloc((size_t)reps * sizeof(double));
    double *dst[3] = { &G->meas.c_packed_dec, &G->meas.c_tile_dec, &G->meas.c_aligned_dec };
    for (int f = 0; f < 3; f++) {
        for (int r = 0; r < reps; r++) {
            const float *x = xs + (size_t)(r % NB) * cols;
            uint64_t t0 = rdtsc();
            if (sweep(f, codes, scales, &A, bits, sfmt, rows, cols, x, xq, y) != CB_OK) { printf("timed sweep failed\n"); exit(1); }
            uint64_t t1 = rdtsc();
            buf[r] = (double)(t1 - t0) / W;
        }
        *dst[f] = median(buf, reps);
    }
    int breps = G->weights > 20000000 ? 2 : 3;
    double *bdst[3] = { &G->meas.c_packed_batch, &G->meas.c_tile_batch, &G->meas.c_aligned_batch };
    for (int f = 0; f < 3; f++) {
        for (int r = 0; r < breps; r++) {
            uint64_t t0 = rdtsc();
            for (int b = 0; b < NB; b++)
                if (sweep(f, codes, scales, &A, bits, sfmt, rows, cols, xs + (size_t)b * cols, xq, y) != CB_OK) { printf("batched sweep failed\n"); exit(1); }
            uint64_t t1 = rdtsc();
            buf[r] = (double)(t1 - t0) / (W * NB);
        }
        *bdst[f] = median(buf, breps);
    }
    free(buf); free(xs); free(xq); free(y); free(yref);
    ua_free(&A);
}

static void build_synthetic(geom_t *G, int bits, int rows, int cols,
                            uint8_t **codes_out, uint16_t **scales_out, ud_tensor *T) {
    int NG = (cols + UP_G - 1) / UP_G, GB = ud_gbytes(bits);
    float *w = (float *)malloc((size_t)rows * cols * 4);
    uint8_t *codes = (uint8_t *)malloc((size_t)rows * NG * (size_t)GB);
    uint16_t *scales = (uint16_t *)malloc((size_t)rows * NG * 2);
    rng_s = 0xBE11ull ^ (uint64_t)rows ^ ((uint64_t)bits << 40);
    for (size_t i = 0; i < (size_t)rows * cols; i++) w[i] = gauss();
    for (int r = 0; r < rows; r++) ud_quant_row(w + (size_t)r * cols, cols, bits, codes + (size_t)r * NG * (size_t)GB, scales + (size_t)r * NG);
    free(w);
    memset(T, 0, sizeof *T); snprintf(T->name, sizeof T->name, "%s", G->name);
    T->rows = (uint32_t)rows; T->cols = (uint32_t)cols; T->ngr = (uint32_t)NG;
    T->cbytes = (uint64_t)rows * NG * (uint64_t)GB; T->sbytes = (uint64_t)rows * NG * 2;
    G->bits = bits; G->sfmt = UD_SFMT_F16; G->rows = rows; G->cols = cols;
    *codes_out = codes; *scales_out = scales;
}

/* ---- the oracle: independent enumeration over the same measured
 * constants (shares the model, not the procedure) ---- */
static int oracle_pick(const rp_workload *W, const rp_costs *C, double *best_cost) {
    double w = (double)W->rows * (double)W->cols;
    uint64_t ngr = (uint64_t)((W->cols + UP_G - 1) / UP_G);
    uint64_t pack = (uint64_t)W->rows * ngr * (uint64_t)(ud_gbytes(W->bits) + ud_sbytes_pg(W->sfmt));
    uint64_t alig = (uint64_t)W->rows * ngr * (uint64_t)(UP_G * 2 + ud_sbytes_pg(W->sfmt));
    uint64_t req[3];
    req[RP_PACKED] = pack + W->reserved_headroom;
    req[RP_TRANSIENT] = pack + (uint64_t)(W->nthreads > 0 ? W->nthreads : 1) * (UP_G * 2) + W->reserved_headroom;
    req[RP_ALIGNED] = (W->pack_remains_resident ? pack : 0) + alig + W->reserved_headroom;
    double t = (double)W->expected_tokens, p = (double)W->prefill_passes;
    double cost[3];
    cost[RP_PACKED] = w * (t * C->c_packed_dec + p * C->c_packed_batch);
    cost[RP_TRANSIENT] = w * (t * C->c_tile_dec + p * C->c_tile_batch);
    cost[RP_ALIGNED] = w * (C->c_conv + t * C->c_aligned_dec + p * C->c_aligned_batch);
    int best = -1; double bc = 0;
    for (int r = 0; r < 3; r++) {
        if (req[r] > W->memory_ceiling) continue;
        if (best < 0 || cost[r] < bc - 1e-9 * (bc > 1 ? bc : 1)) { best = r; bc = cost[r]; }
    }
    if (best_cost) *best_cost = bc;
    return best;
}

static FILE *csv = NULL;
static int grid_cells = 0, grid_agree = 0;
static double regret_max = 0, regret_sum = 0;

static void run_grid(const geom_t *G) {
    static const int64_t toks[6] = { 1, 8, 32, 128, 512, 2048 };
    uint64_t pack = rp_pack_bytes(G->bits, G->sfmt, G->rows, G->cols);
    uint64_t alig = rp_aligned_bytes(G->sfmt, G->rows, G->cols);
    printf("\n== regimes: %s (UDEC%d sfmt %d, %dx%d, %.2fM weights; pack %.1f MB, aligned %.1f MB) ==\n",
           G->name, G->bits, G->sfmt, G->rows, G->cols, (double)G->weights / 1e6,
           (double)pack / 1e6, (double)alig / 1e6);
    printf("   rows: tokens; columns: ceiling {tight, comfortable, unconstrained}; letters: policy choice (P/T/A)\n");
    for (int ti = 0; ti < 6; ti++) {
        int64_t T = toks[ti];
        uint64_t headroom = 32ull * 1024 * 1024 + (uint64_t)T * 4096;   /* stated model: 32 MiB reserve + 4 KiB/token KV growth */
        uint64_t ceilings[3];
        ceilings[0] = pack + alig + headroom - 1;                        /* tight: aligned cannot fit */
        ceilings[1] = pack + alig + headroom + (pack + alig) / 4;        /* comfortable */
        ceilings[2] = UINT64_MAX;                                        /* unconstrained */
        const char *cname[3] = { "tight", "comfortable", "unconstrained" };
        printf("   T=%-5lld ", (long long)T);
        for (int ci = 0; ci < 3; ci++) {
            rp_workload W; memset(&W, 0, sizeof W);
            W.bits = G->bits; W.sfmt = G->sfmt; W.rows = G->rows; W.cols = G->cols;
            W.expected_tokens = T; W.prefill_passes = 1;
            W.memory_ceiling = ceilings[ci]; W.reserved_headroom = headroom;
            W.pack_remains_resident = 1; W.nthreads = 1; W.mode = RP_MODE_RECOMMEND;
            rp_plan P;
            int rc = rp_select(&W, &G->meas, &P);
            double ocost = 0; int orc = oracle_pick(&W, &G->meas, &ocost);
            grid_cells++;
            int pol = rc == RP_OK ? P.repr : -1;
            int agree = pol == orc;
            double regret = 0;
            if (agree) grid_agree++;
            else if (pol >= 0 && orc >= 0 && ocost > 0) {
                regret = (P.cost[pol] - ocost) / ocost;
                if (regret > regret_max) regret_max = regret;
                regret_sum += regret;
            }
            printf("%c%s ", pol == RP_PACKED ? 'P' : pol == RP_TRANSIENT ? 'T' : pol == RP_ALIGNED ? 'A' : '!',
                   agree ? " " : "*");
            if (csv) fprintf(csv, "%s,%lld,1,%s,%llu,%llu,%s,%s,%d,%.6g,%.6g,%.6g\n",
                             G->name, (long long)T, cname[ci],
                             (unsigned long long)ceilings[ci], (unsigned long long)headroom,
                             pol >= 0 ? rp_repr_name(pol) : "REFUSED", orc >= 0 ? rp_repr_name(orc) : "NONE",
                             agree, pol >= 0 ? P.cost[pol] : -1.0, ocost, regret);
        }
        printf("\n");
    }
}

int main(int argc, char **argv) {
    const char *pack_path = argc > 1 ? argv[1] : "../../../../../qwen3-web/qwen3-1.7b-udec8.nq2";
    const char *csv_path = argc > 2 ? argv[2] : NULL;
    double ghz = calibrate_ghz();
    char la[128] = "?";
    FILE *f = fopen("/proc/loadavg", "r");
    if (f) { if (!fgets(la, sizeof la, f)) la[0] = 0; fclose(f); }
    char cpu[256] = "?";
    f = fopen("/proc/cpuinfo", "r");
    if (f) { char line[512]; while (fgets(line, sizeof line, f)) if (strstr(line, "model name")) { snprintf(cpu, sizeof cpu, "%s", strchr(line, ':') + 2); cpu[strcspn(cpu, "\n")] = 0; break; } fclose(f); }
    printf("nt_repr_eval: %s, TSC %.3f GHz, loadavg %s", cpu, ghz, la);
    if (csv_path) { csv = fopen(csv_path, "w"); if (csv) fprintf(csv, "geometry,tokens,prefill,ceiling_class,ceiling_bytes,headroom_bytes,policy,oracle,agree,policy_cost_cyc,oracle_cost_cyc,regret\n"); }

    geom_t geoms[4]; int ng = 0;
    /* Crew N's three geometries, UDEC12 sfmt 1 */
    const struct { const char *n; int r, c; } syn[3] = { { "XS", 256, 4096 }, { "S", 2048, 4096 }, { "L", 16384, 4096 } };
    for (int i = 0; i < 3; i++) {
        geom_t *G = &geoms[ng]; memset(G, 0, sizeof *G); snprintf(G->name, sizeof G->name, "%s", syn[i].n);
        uint8_t *codes; uint16_t *scales; ud_tensor T;
        build_synthetic(G, 12, syn[i].r, syn[i].c, &codes, &scales, &T);
        measure(G, codes, scales, &T, ghz);
        free(codes); free(scales);
        ng++;
    }
    /* the field pack's largest projection-shaped tensor */
    {
        ud_pack P; char why[512];
        if (ud_open(&P, pack_path, why, sizeof why) == 0 && P.sfmt == UD_SFMT_F16) {
            const ud_tensor *best = NULL;
            for (uint32_t i = 0; i < P.n; i++) {
                const ud_tensor *T = &P.t[i];
                if (T->rows < 512 || T->cols < 512) continue;
                if (strstr(T->name, "embed") || strstr(T->name, "Embed")) continue;
                if (!best || (uint64_t)T->rows * T->cols > (uint64_t)best->rows * best->cols) best = T;
            }
            if (best) {
                geom_t *G = &geoms[ng]; memset(G, 0, sizeof *G);
                snprintf(G->name, sizeof G->name, "Q3:%s", best->name);
                G->bits = P.bits; G->sfmt = P.sfmt; G->rows = (int)best->rows; G->cols = (int)best->cols;
                uint8_t *codes = NULL, *scales = NULL;
                if (ud_read_tensor_raw(&P, best, &codes, &scales) == 0) {
                    measure(G, codes, (uint16_t *)scales, best, ghz);
                    ng++;
                }
                free(codes); free(scales);
            }
            ud_close(&P);
        } else {
            printf("field pack not measured (%s)\n", why);
            if (P.t) ud_close(&P);
        }
    }

    printf("\n== measured constants (cyc/w, this bench) vs the header presets (Crew N lanes + Crew V full-call conversion) ==\n");
    printf("%-28s %8s %8s %8s %8s | %8s %8s %8s %8s | %7s %7s\n", "geometry",
           "pk_dec", "tile_dec", "al_dec", "conv", "pk_bat", "tile_bat", "al_bat", "conv", "preset*", "N conv");
    for (int i = 0; i < ng; i++) {
        geom_t *G = &geoms[i];
        rp_costs pr = rp_costs_bench_2026_12_10(rp_geom_class((int64_t)G->weights));
        printf("%-28s %8.3f %8.3f %8.3f %8.2f | %8.3f %8.3f %8.3f %8.2f | %7.2f %7.2f\n", G->name,
               G->meas.c_packed_dec, G->meas.c_tile_dec, G->meas.c_aligned_dec, G->meas.c_conv,
               G->meas.c_packed_batch, G->meas.c_tile_batch, G->meas.c_aligned_batch, G->meas.c_conv,
               pr.c_conv, 6.99);
        printf("%-28s preset rates: packed %.3f/%.3f tile %.3f/%.3f aligned %.3f/%.3f (dec/batch); measured conv %.2f ns/w\n", "",
               pr.c_packed_dec, pr.c_packed_batch, pr.c_tile_dec, pr.c_tile_batch, pr.c_aligned_dec, pr.c_aligned_batch, G->conv_ns_w);
    }
    printf("(* preset conv is the FULL ua_convert call (Crew V medians, recalibrated under Disposition A1);\n   the historical widen-scope figure (Crew O, 1.55 ns/w = 2.32 cyc/w) is RP_CONV_WIDEN_SCOPE_* in the header;\n   N conv is Crew N's research converter at M-L.)\n");

    for (int i = 0; i < ng; i++) run_grid(&geoms[i]);
    printf("\ngrid: %d cells, policy == oracle in %d (%.1f%%); max regret %.4f%%, mean regret over disagreements %.4f%%\n",
           grid_cells, grid_agree, 100.0 * grid_agree / (grid_cells ? grid_cells : 1),
           regret_max * 100, grid_cells > grid_agree ? regret_sum / (grid_cells - grid_agree) * 100 : 0);

    /* ---- skewed-access special case (labeled; NOT the general case) ---- */
    {
        geom_t *G = &geoms[1];   /* S geometry */
        static const int counts[6] = { 32, 16, 8, 4, 2, 1 };
        uint64_t pack = rp_pack_bytes(G->bits, G->sfmt, G->rows, G->cols);
        uint64_t alig = rp_aligned_bytes(G->sfmt, G->rows, G->cols);
        uint64_t headroom = 32ull * 1024 * 1024;
        uint64_t ceiling = 6 * (pack + alig) + headroom;
        double tot_packed = 0, tot_policy = 0, tot_aligned = 0; uint64_t pol_res = 6 * pack + headroom;
        printf("\n== SPECIAL CASE, skewed access (MoE/adapter pattern; NOT the dense-transformer general case) ==\n");
        printf("six S-geometry tensors, access counts [32 16 8 4 2 1], ceiling fits all-aligned\n");
        for (int i = 0; i < 6; i++) {
            rp_workload W; memset(&W, 0, sizeof W);
            W.bits = G->bits; W.sfmt = G->sfmt; W.rows = G->rows; W.cols = G->cols;
            W.expected_tokens = counts[i]; W.prefill_passes = 0;
            W.memory_ceiling = ceiling; W.reserved_headroom = headroom;
            W.pack_remains_resident = 1; W.nthreads = 1; W.mode = RP_MODE_RECOMMEND;
            rp_plan P;
            if (rp_select(&W, &G->meas, &P) != RP_OK) { printf("tensor %d: refused\n", i); continue; }
            double w = (double)G->weights;
            tot_packed += w * counts[i] * G->meas.c_packed_dec;
            tot_aligned += w * (G->meas.c_conv + counts[i] * G->meas.c_aligned_dec);
            tot_policy += P.cost[P.repr];
            if (P.repr == RP_ALIGNED) pol_res += alig;
            printf("  tensor %d (x%-3d): policy %s\n", i, counts[i], rp_repr_name(P.repr));
        }
        printf("session cycles: all-packed %.4g | policy %.4g | all-aligned %.4g\n", tot_packed, tot_policy, tot_aligned);
        printf("residency: policy %.1f MB vs all-aligned %.1f MB (packs + headroom %.1f MB)\n",
               (double)pol_res / 1e6, (double)(6 * pack + 6 * alig + headroom) / 1e6, (double)(6 * pack + headroom) / 1e6);
        if (csv) fprintf(csv, "SKEW-S,,,,,,policy-total %.6g,packed-total %.6g,,aligned-total %.6g,,\n", tot_policy, tot_packed, tot_aligned);
    }

    if (csv) fclose(csv);
    printf("\ndone.\n");
    return 0;
}
