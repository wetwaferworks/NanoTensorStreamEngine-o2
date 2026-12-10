/* n_conv_bench.c - Crew N: uniform format and conversion experiment harness.
 * Comprehensive Performance Review Specification sections 3-5 (2026-12-10).
 * Research only; not wired into the Makefile or any production tool.
 *
 * Arms (all fixed-point GEMV over identical source weights, UDEC12 primary):
 *   prod     arm 1: cb_fixp_gemv_auto on packed UDEC12 (the production lane).
 *   direct   arm 1b: fixed-point with per-code ud_get extraction inline
 *            (bench-local; prices the tile by differing from arm 2 only in
 *            extraction).
 *   tile     arm 2: cb_fixp_gemv (checked scalar entry; per-group count tile).
 *   aligned  arm 3: UDEC12 counts widened ONCE at load to aligned int16
 *            (lossless: same counts, same scales, same fold, same order;
 *            outputs must be memcmp-identical to arm 2).
 *   u12      arm 4a: uniform U12 through u_ufixp.h's checked lane
 *            (REQUANTIZATION: different counts and scales; fidelity separate).
 *   u16      arm 4b: uniform U16 through the same lane (REQUANTIZATION).
 * Arm 5 (selective aligned caching) is a session-level driver at the end.
 *
 * Conventions: a "sweep" applies ONE activation vector to the whole matrix
 * (one decode token's worth of that matrix). Batched B = B independent sweeps
 * back to back (this engine's batched reality: B tokens). B=1 cells add the
 * per-token activation quantization time to the headline figure (Crew C's
 * decode discipline). Timing: CLOCK_MONOTONIC; cycles from a calibrated
 * rdtsc. Arms interleaved round-robin per sample; medians reported.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include "u_pack.h"
#include "u_dec.h"
#include "u_cback.h"
#include "u_ufixp.h"

static const char *BUILD_TAG = "unknown";
static char OUTDIR[512] = ".";

/* ---------- time / machine ---------- */
static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9; }
static uint64_t rdtsc(void) { unsigned lo, hi; __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi)); return ((uint64_t)hi << 32) | lo; }
static double tsc_hz = 2.0e9;
static void calibrate_tsc(void) {
    double t0 = now_s(); uint64_t c0 = rdtsc();
    double target = t0 + 0.4; volatile double s = 0; while (now_s() < target) s += 1.0;
    double t1 = now_s(); uint64_t c1 = rdtsc();
    tsc_hz = (double)(c1 - c0) / (t1 - t0);
    (void)s;
}
static double loadavg1(void) { FILE *f = fopen("/proc/loadavg", "r"); if (!f) return -1.0; double v = -1.0; if (fscanf(f, "%lf", &v) != 1) v = -1.0; fclose(f); return v; }
static long rss_kb(void) { FILE *f = fopen("/proc/self/status", "r"); if (!f) return -1; char ln[256]; long v = -1; while (fgets(ln, sizeof ln, f)) if (sscanf(ln, "VmRSS: %ld kB", &v) == 1) break; fclose(f); return v; }

/* ---------- rng ---------- */
static uint64_t rs_;
static void rng_seed(uint64_t s) { rs_ = s; }
static uint64_t rnd64(void) { uint64_t z = (rs_ += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
static double rnd01(void) { return (double)(rnd64() >> 11) * (1.0 / 9007199254740992.0); }
static double gauss(void) { double u1 = rnd01() + 1e-12, u2 = rnd01(); return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2); }

/* ---------- tensor ---------- */
typedef struct {
    int rows, cols, NG;
    uint8_t *d_codes; uint16_t *d_scales;      /* UDEC12 */
    int16_t *a_counts;                          /* arm 3: widened UDEC12 counts */
    uint8_t *u12_codes; uint16_t *u12_scales;
    uint8_t *u16_codes; uint16_t *u16_scales;
    double fmt_l2_udec, fmt_l2_u12, fmt_l2_u16; /* decoded-vs-source rel L2 */
} Tensor;

static void tensor_free(Tensor *t) {
    free(t->d_codes); free(t->d_scales); free(t->a_counts);
    free(t->u12_codes); free(t->u12_scales); free(t->u16_codes); free(t->u16_scales);
    memset(t, 0, sizeof *t);
}

/* Build all representations from source w (consumed by caller). Conversion
 * times (seconds) returned through the conv[] out-params, in ns/weight too. */
static void tensor_build(Tensor *t, const float *w, int rows, int cols,
                         double *conv_udec, double *conv_widen_fast, double *conv_widen_slow,
                         double *conv_u12, double *conv_u16) {
    int NG = (cols + UP_G - 1) / UP_G, GBd = ud_gbytes(12), GBu = up_gbytes(12), GB16 = up_gbytes(16);
    t->rows = rows; t->cols = cols; t->NG = NG;
    t->d_codes = (uint8_t *)malloc((size_t)rows * NG * GBd);
    t->d_scales = (uint16_t *)malloc((size_t)rows * NG * 2);
    t->u12_codes = (uint8_t *)malloc((size_t)rows * NG * GBu);
    t->u12_scales = (uint16_t *)malloc((size_t)rows * NG * 2);
    t->u16_codes = (uint8_t *)malloc((size_t)rows * NG * GB16);
    t->u16_scales = (uint16_t *)malloc((size_t)rows * NG * 2);
    double t0;
    t0 = now_s();
    for (int r = 0; r < rows; r++) ud_quant_row(w + (size_t)r * cols, cols, 12, t->d_codes + (size_t)r * NG * GBd, t->d_scales + (size_t)r * NG);
    *conv_udec = now_s() - t0;
    t0 = now_s();
    for (int r = 0; r < rows; r++) up_quant_row(w + (size_t)r * cols, cols, 12, t->u12_codes + (size_t)r * NG * GBu, t->u12_scales + (size_t)r * NG);
    *conv_u12 = now_s() - t0;
    t0 = now_s();
    for (int r = 0; r < rows; r++) up_quant_row(w + (size_t)r * cols, cols, 16, t->u16_codes + (size_t)r * NG * GB16, t->u16_scales + (size_t)r * NG);
    *conv_u16 = now_s() - t0;
    /* widen, fast form: block unpack per group (the production-realistic converter) */
    t->a_counts = (int16_t *)malloc((size_t)rows * cols * sizeof(int16_t));
    t0 = now_s();
    for (int r = 0; r < rows; r++)
        for (int g = 0; g < NG; g++) {
            int n = g * UP_G + UP_G <= cols ? UP_G : cols - g * UP_G;
            x12_unpack_auto(t->d_codes + (size_t)r * NG * GBd + (size_t)g * GBd, n, t->a_counts + (size_t)r * cols + (size_t)g * UP_G, ud_hmax(12));
        }
    *conv_widen_fast = now_s() - t0;
    /* widen, slow form: per-code ud_get (reference converter), into a scratch to keep timings honest */
    {
        int16_t *scratch = (int16_t *)malloc((size_t)rows * cols * sizeof(int16_t));
        t0 = now_s();
        for (int r = 0; r < rows; r++)
            for (int g = 0; g < NG; g++) {
                const uint8_t *gp = t->d_codes + (size_t)r * NG * GBd + (size_t)g * GBd;
                int n = g * UP_G + UP_G <= cols ? UP_G : cols - g * UP_G;
                for (int k = 0; k < n; k++) scratch[(size_t)r * cols + (size_t)g * UP_G + k] = (int16_t)((int)ud_get(12, gp, k) - ud_hmax(12));
            }
        *conv_widen_slow = now_s() - t0;
        if (memcmp(scratch, t->a_counts, (size_t)rows * cols * sizeof(int16_t)) != 0) { printf("ERROR: widen forms disagree\n"); exit(2); }
        free(scratch);
    }
    /* format fidelity: decoded vs source, accumulated row by row */
    {
        float *dec = (float *)malloc((size_t)cols * sizeof(float));
        double num_d = 0, num_12 = 0, num_16 = 0, den = 0;
        for (int r = 0; r < rows; r++) {
            const float *wr = w + (size_t)r * cols;
            ud_decode_row(t->d_codes + (size_t)r * NG * GBd, t->d_scales + (size_t)r * NG, cols, 12, dec);
            for (int k = 0; k < cols; k++) { double d = (double)dec[k] - wr[k]; num_d += d * d; }
            up_decode_row(t->u12_codes + (size_t)r * NG * GBu, t->u12_scales + (size_t)r * NG, cols, 12, dec);
            for (int k = 0; k < cols; k++) { double d = (double)dec[k] - wr[k]; num_12 += d * d; }
            up_decode_row(t->u16_codes + (size_t)r * NG * GB16, t->u16_scales + (size_t)r * NG, cols, 16, dec);
            for (int k = 0; k < cols; k++) { double d = (double)dec[k] - wr[k]; num_16 += d * d; den += (double)wr[k] * wr[k]; }
        }
        t->fmt_l2_udec = sqrt(num_d / den); t->fmt_l2_u12 = sqrt(num_12 / den); t->fmt_l2_u16 = sqrt(num_16 / den);
        free(dec);
    }
}

/* ---------- arms ---------- */
enum { ARM_PROD, ARM_DIRECT, ARM_TILE, ARM_ALIGNED, ARM_U12, ARM_U16, NARMS };
static const char *arm_names[NARMS] = { "prod", "direct", "tile", "aligned", "u12", "u16" };
static double arm_bpw[NARMS] = { 1.515625, 1.515625, 1.515625, 2.015625, 1.515625, 2.015625 }; /* codes + scales bytes per weight at C=4096 (scales: 2B per 128 w) */

static void run_rows(int arm, const Tensor *t, int r0, int r1, const int32_t *xq, int shift, int64_t xqmax, float *y) {
    int cols = t->cols, NG = t->NG;
    switch (arm) {
    case ARM_PROD: {
        int GB = ud_gbytes(12);
        int rc = cb_fixp_gemv_auto(t->d_codes + (size_t)r0 * NG * GB, t->d_scales + (size_t)r0 * NG, r1 - r0, cols, 12, xq, shift, xqmax, y + r0);
        if (rc != CB_OK) { printf("ERROR: prod rc=%d\n", rc); exit(2); }
        break; }
    case ARM_TILE: {
        int GB = ud_gbytes(12);
        int rc = cb_fixp_gemv(t->d_codes + (size_t)r0 * NG * GB, t->d_scales + (size_t)r0 * NG, r1 - r0, cols, 12, xq, shift, xqmax, y + r0);
        if (rc != CB_OK) { printf("ERROR: tile rc=%d\n", rc); exit(2); }
        break; }
    case ARM_DIRECT: { /* cb_fixp_gemv_raw's structure, per-code ud_get extraction */
        int GB = ud_gbytes(12), hmax = ud_hmax(12), step = ud_step(12);
        double inv = ldexp(1.0, -shift);
        for (int r = r0; r < r1; r++) {
            const uint8_t *rc = t->d_codes + (size_t)r * NG * GB;
            const uint16_t *rs = t->d_scales + (size_t)r * NG;
            double acc = 0;
            for (int g = 0; g < NG; g++) {
                const uint8_t *gp = rc + (size_t)g * GB;
                const int32_t *xg = xq + (size_t)g * UP_G;
                int n = g * UP_G + UP_G <= cols ? UP_G : cols - g * UP_G;
                int64_t ia = 0;
                for (int k = 0; k < n; k++) ia += (int64_t)((int)ud_get(12, gp, k) - hmax) * (int64_t)xg[k];
                double gs = rs[g] ? (double)up_h2f(rs[g]) / (double)step : 0.0;
                acc += (double)ia * gs * inv;
            }
            y[r] = (float)acc;
        }
        break; }
    case ARM_ALIGNED: { /* identical fold and order to the UDEC lane; aligned counts */
        int step = ud_step(12);
        double inv = ldexp(1.0, -shift);
        for (int r = r0; r < r1; r++) {
            const uint16_t *rs = t->d_scales + (size_t)r * NG;
            const int16_t *crow = t->a_counts + (size_t)r * cols;
            double acc = 0;
            for (int g = 0; g < NG; g++) {
                const int16_t *cg = crow + (size_t)g * UP_G;
                const int32_t *xg = xq + (size_t)g * UP_G;
                int n = g * UP_G + UP_G <= cols ? UP_G : cols - g * UP_G;
                int64_t ia = 0;
                for (int k = 0; k < n; k++) ia += (int64_t)cg[k] * (int64_t)xg[k];
                double gs = rs[g] ? (double)up_h2f(rs[g]) / (double)step : 0.0;
                acc += (double)ia * gs * inv;
            }
            y[r] = (float)acc;
        }
        break; }
    case ARM_U12: {
        int GB = up_gbytes(12);
        int rc = uf_fixp_gemv(t->u12_codes + (size_t)r0 * NG * GB, t->u12_scales + (size_t)r0 * NG, r1 - r0, cols, 12, xq, shift, xqmax, y + r0);
        if (rc != UF_OK) { printf("ERROR: u12 rc=%d\n", rc); exit(2); }
        break; }
    case ARM_U16: {
        int GB = up_gbytes(16);
        int rc = uf_fixp_gemv(t->u16_codes + (size_t)r0 * NG * GB, t->u16_scales + (size_t)r0 * NG, r1 - r0, cols, 16, xq, shift, xqmax, y + r0);
        if (rc != UF_OK) { printf("ERROR: u16 rc=%d\n", rc); exit(2); }
        break; }
    }
}

/* threaded row partition */
typedef struct { int arm; const Tensor *t; int r0, r1; const int32_t *xq; int shift; int64_t xqmax; float *y; } Job;
static void *job_main(void *p) { Job *j = (Job *)p; run_rows(j->arm, j->t, j->r0, j->r1, j->xq, j->shift, j->xqmax, j->y); return NULL; }
static void run_threaded(int arm, const Tensor *t, const int32_t *xq, int shift, int64_t xqmax, float *y, int T) {
    if (T <= 1) { run_rows(arm, t, 0, t->rows, xq, shift, xqmax, y); return; }
    pthread_t th[16]; Job jobs[16];
    for (int i = 0; i < T; i++) {
        jobs[i] = (Job){ arm, t, t->rows * i / T, t->rows * (i + 1) / T, xq, shift, xqmax, y };
        pthread_create(&th[i], NULL, job_main, &jobs[i]);
    }
    for (int i = 0; i < T; i++) pthread_join(th[i], NULL);
}

/* eviction: two 256 MB buffers swept alternately */
static uint8_t *evict_buf[2];
static void evict(void) {
    if (!evict_buf[0]) { evict_buf[0] = (uint8_t *)malloc(256ull << 20); evict_buf[1] = (uint8_t *)malloc(256ull << 20); }
    memset(evict_buf[0], 0xA5, 256ull << 20); memset(evict_buf[1], 0x5A, 256ull << 20);
    volatile uint8_t s = 0; for (size_t i = 0; i < (256ull << 20); i += 4096) s ^= evict_buf[0][i] ^ evict_buf[1][i];
    (void)s;
}

/* ---------- activations ---------- */
typedef struct { int B, cols, shift; float *x; int32_t *xq; int64_t xqmax; double quant_s; } Acts;
static Acts make_acts(int B, int cols, int wide, uint64_t seed) {
    Acts A; A.B = B; A.cols = cols; A.shift = wide ? 20 : 24;
    A.x = (float *)malloc((size_t)B * cols * sizeof(float));
    A.xq = (int32_t *)malloc((size_t)B * cols * sizeof(int32_t));
    rng_seed(seed);
    double mx = 0;
    for (int i = 0; i < B * cols; i++) { double v = gauss() * (wide ? 119.97 : 1.0); A.x[i] = (float)v; if (fabs(v) > mx) mx = fabs(v); }
    A.xqmax = 0;
    double best = 1e300;
    for (int rep = 0; rep < 7; rep++) {
        double t0 = now_s();
        for (int v = 0; v < B; v++) { cb_qstats st; cb_fixp_quantize(A.x + (size_t)v * cols, cols, A.shift, A.xq + (size_t)v * cols, &st); if (st.saturated || st.nonfinite) { printf("ERROR: activation quantization saturated/nonfinite (wide=%d)\n", wide); exit(2); } }
        double dt = now_s() - t0; if (dt < best) best = dt;
    }
    A.quant_s = best / B;
    for (int i = 0; i < B * cols; i++) { int64_t a = A.xq[i] < 0 ? -(int64_t)A.xq[i] : A.xq[i]; if (a > A.xqmax) A.xqmax = a; }
    printf("  acts wide=%d shift=%d max|x|=%.1f xqmax=%lld quant=%.2f us/vec\n", wide, A.shift, mx, (long long)A.xqmax, A.quant_s * 1e6);
    return A;
}

/* ---------- CSV ---------- */
static FILE *csv_main, *csv_conv, *csv_fid;
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double median(double *v, int n) { qsort(v, (size_t)n, sizeof(double), cmp_d); return v[n / 2]; }

/* One benchmark set: a list of arms under one configuration, samples rotated. */
typedef struct { double med_cycw, min_cycw, med_mws; } Res;
static void bench_set(const Tensor *t, const Acts *A, const int *arms, int narms, int B, int T,
                      int inner, int samples, int cold, const char *geom, const char *dist, Res *out) {
    int rows = t->rows, cols = t->cols;
    float *y = (float *)malloc((size_t)B * rows * sizeof(float));
    double *samp = (double *)malloc((size_t)samples * sizeof(double));
    double wu = (double)rows * cols * B * inner;   /* weight-uses per sample */
    for (int ai = 0; ai < narms; ai++) {
        int arm = arms[ai];
        if (!cold) for (int rep = 0; rep < 2; rep++)
            for (int v = 0; v < B; v++) run_threaded(arm, t, A->xq + (size_t)v * cols, A->shift, A->xqmax, y + (size_t)v * rows, T);
        for (int s = 0; s < samples; s++) {
            double la = loadavg1();
            if (cold) evict();
            double t0 = now_s();
            for (int it = 0; it < inner; it++)
                for (int v = 0; v < B; v++) run_threaded(arm, t, A->xq + (size_t)v * cols, A->shift, A->xqmax, y + (size_t)v * rows, T);
            samp[s] = now_s() - t0;
            (void)la;
        }
        double med_t = median(samp, samples), min_t = samp[0];
        for (int s = 0; s < samples; s++) if (samp[s] < min_t) min_t = samp[s];
        double exec_cycw = med_t * tsc_hz / wu;
        double quant_cycw = A->quant_s * tsc_hz / ((double)rows * cols);   /* per sweep */
        double head_cycw = exec_cycw + quant_cycw;
        double mws = wu / med_t / 1e6;
        out[ai] = (Res){ head_cycw, min_t * tsc_hz / wu + quant_cycw, mws };
        fprintf(csv_main, "%s,%s,%s,%d,%d,%s,%s,%d,%.4f,%.4f,%.4f,%.1f,%.4f,%.2f,%.2f\n",
                BUILD_TAG, arm_names[arm], geom, B, T, dist, cold ? "cold" : "warm", samples,
                head_cycw, min_t * tsc_hz / wu + quant_cycw, exec_cycw, mws, arm_bpw[arm],
                arm_bpw[arm] * mws / 1000.0, loadavg1());
        printf("  %-8s %-6s B=%-3d T=%d %-4s %-4s med %.3f cyc/w (exec %.3f)  %.0f Mw/s\n",
               arm_names[arm], geom, B, T, dist, cold ? "cold" : "warm", head_cycw, exec_cycw, mws);
    }
    free(y); free(samp);
}

/* single B=1 sweep per arm into caller buffers (identity + fidelity) */
static void sweep_into(int arm, const Tensor *t, const Acts *A, float *y) {
    run_rows(arm, t, 0, t->rows, A->xq, A->shift, A->xqmax, y);
}
static double rel_l2f(const float *a, const double *b, int n) {
    double num = 0, den = 0; for (int i = 0; i < n; i++) { double d = (double)a[i] - b[i]; num += d * d; den += b[i] * b[i]; }
    return den > 0 ? sqrt(num / den) : sqrt(num);
}

/* ---------- storage-streamed cell ---------- */
static void write_file(const char *path, const void *p, size_t n) {
    FILE *f = fopen(path, "wb"); if (!f) { perror("fopen"); exit(2); }
    if (fwrite(p, 1, n, f) != n) { perror("fwrite"); exit(2); }
    fclose(f);
}
static double read_file_cold(const char *path, void *buf, size_t n) {
    int fd = open(path, O_RDONLY); if (fd < 0) { perror("open"); exit(2); }
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    double t0 = now_s();
    size_t got = 0; while (got < n) { ssize_t r = read(fd, (uint8_t *)buf + got, n - got); if (r <= 0) { perror("read"); exit(2); } got += (size_t)r; }
    double dt = now_s() - t0;
    close(fd);
    return dt;
}
static void storage_cell(const Tensor *t, const Acts *A) {
    int rows = t->rows, cols = t->cols, NG = t->NG, GB = ud_gbytes(12);
    size_t cbytes = (size_t)rows * NG * GB, sbytes = (size_t)rows * NG * 2, abytes = (size_t)rows * cols * 2;
    char pc[600], ps[600], pa[600];
    snprintf(pc, sizeof pc, "/tmp/nconv/stream_codes.bin"); snprintf(ps, sizeof ps, "/tmp/nconv/stream_scales.bin"); snprintf(pa, sizeof pa, "/tmp/nconv/stream_aligned.bin");
    write_file(pc, t->d_codes, cbytes); write_file(ps, t->d_scales, sbytes); write_file(pa, t->a_counts, abytes);
    float *y = (float *)malloc((size_t)rows * sizeof(float));
    for (int rep = 0; rep < 3; rep++) {
        uint8_t *cb = (uint8_t *)malloc(cbytes); uint16_t *sb = (uint16_t *)malloc(sbytes);
        double tr = read_file_cold(pc, cb, cbytes) + read_file_cold(ps, sb, sbytes);
        Tensor tt = *t; tt.d_codes = cb; tt.d_scales = sb;
        double t0 = now_s(); run_rows(ARM_TILE, &tt, 0, rows, A->xq, A->shift, A->xqmax, y); double te = now_s() - t0;
        printf("  stream_packed rep%d read %.3fs (%.2f GB/s) exec %.3fs total %.3fs\n", rep, tr, (double)(cbytes + sbytes) / tr / 1e9, te, tr + te);
        fprintf(csv_main, "%s,stream_packed,M-L,1,1,std,storage,1,%.4f,%.4f,%.4f,%.1f,%.4f,%.2f,%.2f\n",
                BUILD_TAG, (tr + te) * tsc_hz / ((double)rows * cols), 0.0, te * tsc_hz / ((double)rows * cols),
                (double)rows * cols / (tr + te) / 1e6, arm_bpw[ARM_TILE], arm_bpw[ARM_TILE] * ((double)rows * cols / (tr + te) / 1e6) / 1000.0, loadavg1());
        free(cb); free(sb);
        int16_t *ab = (int16_t *)malloc(abytes); uint16_t *sb2 = (uint16_t *)malloc(sbytes);
        tr = read_file_cold(pa, ab, abytes) + read_file_cold(ps, sb2, sbytes);
        Tensor ta = *t; ta.a_counts = ab; ta.d_scales = sb2;
        t0 = now_s(); run_rows(ARM_ALIGNED, &ta, 0, rows, A->xq, A->shift, A->xqmax, y); te = now_s() - t0;
        printf("  stream_aligned rep%d read %.3fs (%.2f GB/s) exec %.3fs total %.3fs\n", rep, tr, (double)(abytes + sbytes) / tr / 1e9, te, tr + te);
        fprintf(csv_main, "%s,stream_aligned,M-L,1,1,std,storage,1,%.4f,%.4f,%.4f,%.1f,%.4f,%.2f,%.2f\n",
                BUILD_TAG, (tr + te) * tsc_hz / ((double)rows * cols), 0.0, te * tsc_hz / ((double)rows * cols),
                (double)rows * cols / (tr + te) / 1e6, arm_bpw[ARM_ALIGNED], arm_bpw[ARM_ALIGNED] * ((double)rows * cols / (tr + te) / 1e6) / 1000.0, loadavg1());
        free(ab); free(sb2);
    }
    free(y);
}

/* ---------- arm 5: selective aligned caching, session level ---------- */
typedef struct { int rows, cols, NG; uint8_t *codes; uint16_t *scales; int16_t *aligned; } T5;
static void arm5_session(void) {
    const int rows = 2048, cols = 4096, NT = 6, GB = 192 /* ud_gbytes(12) */;
    const int counts[6] = { 32, 16, 8, 4, 2, 1 };
    int NG = (cols + UP_G - 1) / UP_G;
    T5 ts[6];
    Acts A = make_acts(1, cols, 0, 777);
    float *y = (float *)malloc((size_t)rows * sizeof(float));
    double widen_s[6];
    for (int i = 0; i < NT; i++) {
        float *w = (float *)malloc((size_t)rows * cols * sizeof(float));
        rng_seed(1000 + i);
        for (int k = 0; k < rows * cols; k++) w[k] = (float)gauss();
        ts[i] = (T5){ rows, cols, NG, (uint8_t *)malloc((size_t)rows * NG * GB), (uint16_t *)malloc((size_t)rows * NG * 2), NULL };
        for (int r = 0; r < rows; r++) ud_quant_row(w + (size_t)r * cols, cols, 12, ts[i].codes + (size_t)r * NG * GB, ts[i].scales + (size_t)r * NG);
        free(w);
    }
    /* policies: 0 = all packed(tile), 1 = top-2 aligned, 2 = all aligned */
    for (int pol = 0; pol < 3; pol++) {
        double conv = 0;
        for (int i = 0; i < NT; i++) {
            int want = pol == 2 || (pol == 1 && i < 2);
            if (want && !ts[i].aligned) {
                ts[i].aligned = (int16_t *)malloc((size_t)rows * cols * sizeof(int16_t));
                double t0 = now_s();
                for (int r = 0; r < rows; r++) for (int g = 0; g < NG; g++) {
                    int n = g * UP_G + UP_G <= cols ? UP_G : cols - g * UP_G;
                    x12_unpack_auto(ts[i].codes + (size_t)r * NG * GB + (size_t)g * GB, n, ts[i].aligned + (size_t)r * cols + (size_t)g * UP_G, ud_hmax(12));
                }
                widen_s[i] = now_s() - t0; conv += widen_s[i];
            }
        }
        double best = 1e300;
        for (int rep = 0; rep < 3; rep++) {
            double t0 = now_s();
            for (int i = 0; i < NT; i++) {
                Tensor tt; memset(&tt, 0, sizeof tt); tt.rows = rows; tt.cols = cols; tt.NG = NG;
                tt.d_codes = ts[i].codes; tt.d_scales = ts[i].scales; tt.a_counts = ts[i].aligned;
                int arm = ts[i].aligned ? ARM_ALIGNED : ARM_TILE;
                for (int c = 0; c < counts[i]; c++) run_rows(arm, &tt, 0, rows, A.xq, A.shift, A.xqmax, y);
            }
            double dt = now_s() - t0; if (dt < best) best = dt;
        }
        double resident_mb = NT * (double)rows * NG * (GB + 2) / 1e6;
        double extra_mb = 0; for (int i = 0; i < NT; i++) if (ts[i].aligned) extra_mb += (double)rows * cols * 2 / 1e6;
        printf("  arm5 policy %d: exec %.3fs conv %.4fs total %.3fs resident %.0f MB (+%.0f MB aligned cache)\n",
               pol, best, conv, best + conv, resident_mb, extra_mb);
        fprintf(csv_main, "%s,arm5_pol%d,M-Sx6,1,1,std,warm,3,%.4f,0,%.4f,%.1f,%.4f,0,%.2f\n",
                BUILD_TAG, pol, (best + conv) * tsc_hz / (63.0 * rows * cols), best * tsc_hz / (63.0 * rows * cols),
                63.0 * rows * cols / best / 1e6, arm_bpw[ARM_TILE], loadavg1());
        /* free aligned for the next policy's honest conversion timing */
        if (pol < 2) for (int i = 0; i < NT; i++) { free(ts[i].aligned); ts[i].aligned = NULL; }
    }
    for (int i = 0; i < NT; i++) { free(ts[i].codes); free(ts[i].scales); free(ts[i].aligned); }
    free(y); free(A.x); free(A.xq);
}

/* ---------- one geometry ---------- */
static void run_geometry(const char *geom, int rows, int cols, uint64_t seed, int big) {
    printf("== %s: %d x %d (%.2fM weights) ==\n", geom, rows, cols, (double)rows * cols / 1e6);
    long rss0 = rss_kb();
    float *w = (float *)malloc((size_t)rows * cols * sizeof(float));
    rng_seed(seed);
    for (int i = 0; i < rows * cols; i++) w[i] = (float)gauss();
    Tensor t; double c_udec, c_wf, c_ws, c_u12, c_u16;
    tensor_build(&t, w, rows, cols, &c_udec, &c_wf, &c_ws, &c_u12, &c_u16);
    double nw = (double)rows * cols;
    fprintf(csv_conv, "%s,%s,source->UDEC12,%.4f,%.2f\n", BUILD_TAG, geom, c_udec, c_udec * 1e9 / nw);
    fprintf(csv_conv, "%s,%s,UDEC12->aligned(block widen),%.4f,%.2f\n", BUILD_TAG, geom, c_wf, c_wf * 1e9 / nw);
    fprintf(csv_conv, "%s,%s,UDEC12->aligned(per-code widen),%.4f,%.2f\n", BUILD_TAG, geom, c_ws, c_ws * 1e9 / nw);
    fprintf(csv_conv, "%s,%s,source->U12(pass1),%.4f,%.2f\n", BUILD_TAG, geom, c_u12, c_u12 * 1e9 / nw);
    fprintf(csv_conv, "%s,%s,source->U16(pass1),%.4f,%.2f\n", BUILD_TAG, geom, c_u16, c_u16 * 1e9 / nw);
    printf("  conv: udec %.3fs widen %.3fs (slow %.3fs) u12 %.3fs u16 %.3fs | fmt rel L2: udec %.3e u12 %.3e u16 %.3e | rss %+ld MB\n",
           c_udec, c_wf, c_ws, c_u12, c_u16, t.fmt_l2_udec, t.fmt_l2_u12, t.fmt_l2_u16, (rss_kb() - rss0) / 1024);
    fprintf(csv_fid, "%s,%s,UDEC12,format,%.6e\n", BUILD_TAG, geom, t.fmt_l2_udec);
    fprintf(csv_fid, "%s,%s,U12,format,%.6e\n", BUILD_TAG, geom, t.fmt_l2_u12);
    fprintf(csv_fid, "%s,%s,U16,format,%.6e\n", BUILD_TAG, geom, t.fmt_l2_u16);

    Acts Astd = make_acts(64, cols, 0, seed + 11);
    Acts Awide = make_acts(64, cols, 1, seed + 23);

    /* references + identity + end-to-end fidelity (std, B=1, T=1) */
    {
        double *ref_src = (double *)malloc((size_t)rows * sizeof(double));
        double *ref_dec[3]; for (int i = 0; i < 3; i++) ref_dec[i] = (double *)malloc((size_t)rows * sizeof(double));
        float *dec = (float *)malloc((size_t)cols * sizeof(float));
        int NG = t.NG, GBd = ud_gbytes(12), GBu = up_gbytes(12), GB16 = up_gbytes(16);
        for (int r = 0; r < rows; r++) {
            double a = 0; const float *wr = w + (size_t)r * cols;
            for (int k = 0; k < cols; k++) a += (double)wr[k] * (double)Astd.x[k];
            ref_src[r] = a;
            ud_decode_row(t.d_codes + (size_t)r * NG * GBd, t.d_scales + (size_t)r * NG, cols, 12, dec);
            a = 0; for (int k = 0; k < cols; k++) a += (double)dec[k] * (double)Astd.x[k]; ref_dec[0][r] = a;
            up_decode_row(t.u12_codes + (size_t)r * NG * GBu, t.u12_scales + (size_t)r * NG, cols, 12, dec);
            a = 0; for (int k = 0; k < cols; k++) a += (double)dec[k] * (double)Astd.x[k]; ref_dec[1][r] = a;
            up_decode_row(t.u16_codes + (size_t)r * NG * GB16, t.u16_scales + (size_t)r * NG, cols, 16, dec);
            a = 0; for (int k = 0; k < cols; k++) a += (double)dec[k] * (double)Astd.x[k]; ref_dec[2][r] = a;
        }
        free(dec);
        float *ys[NARMS];
        for (int arm = 0; arm < NARMS; arm++) {
            ys[arm] = (float *)malloc((size_t)rows * sizeof(float));
            sweep_into(arm, &t, &Astd, ys[arm]);
            int refidx = arm == ARM_U12 ? 1 : arm == ARM_U16 ? 2 : 0;
            double e2e = rel_l2f(ys[arm], ref_src, rows), lane = rel_l2f(ys[arm], ref_dec[refidx], rows);
            fprintf(csv_fid, "%s,%s,%s,e2e,%.6e\n", BUILD_TAG, geom, arm_names[arm], e2e);
            fprintf(csv_fid, "%s,%s,%s,lane,%.6e\n", BUILD_TAG, geom, arm_names[arm], lane);
            printf("  fid %-8s e2e %.3e lane %.3e\n", arm_names[arm], e2e, lane);
        }
        printf("  identity: aligned==tile %d, aligned==prod %d, tile==prod %d, direct==tile %d\n",
               memcmp(ys[ARM_ALIGNED], ys[ARM_TILE], (size_t)rows * 4) == 0,
               memcmp(ys[ARM_ALIGNED], ys[ARM_PROD], (size_t)rows * 4) == 0,
               memcmp(ys[ARM_TILE], ys[ARM_PROD], (size_t)rows * 4) == 0,
               memcmp(ys[ARM_DIRECT], ys[ARM_TILE], (size_t)rows * 4) == 0);
        /* thread bit-identity at T=4 */
        {
            float *yt = (float *)malloc((size_t)rows * sizeof(float));
            int tarms[4] = { ARM_TILE, ARM_ALIGNED, ARM_U12, ARM_U16 };
            for (int i = 0; i < 4; i++) {
                run_threaded(tarms[i], &t, Astd.xq, Astd.shift, Astd.xqmax, yt, 4);
                printf("  thread identity T=4 %-8s %d\n", arm_names[tarms[i]], memcmp(yt, ys[tarms[i]], (size_t)rows * 4) == 0);
            }
            free(yt);
        }
        for (int arm = 0; arm < NARMS; arm++) free(ys[arm]);
        free(ref_src); for (int i = 0; i < 3; i++) free(ref_dec[i]);
    }
    free(w);

    int all_arms[NARMS] = { 0, 1, 2, 3, 4, 5 };
    Res res[NARMS];
    int inner64 = big == 2 ? 1 : big == 1 ? 1 : 4, inner1 = big == 2 ? 1 : big == 1 ? 16 : 100;
    int samp64 = big == 2 ? 3 : 5, samp1 = big == 2 ? 5 : 7;
    bench_set(&t, &Astd, all_arms, NARMS, 64, 1, inner64, samp64, 0, geom, "std", res);
    bench_set(&t, &Astd, all_arms, NARMS, 1, 1, inner1, samp1, 0, geom, "std", res);
    if (big < 2) {
        bench_set(&t, &Awide, all_arms, NARMS, 64, 1, inner64, samp64, 0, geom, "wide", res);
        bench_set(&t, &Awide, all_arms, NARMS, 1, 1, inner1, samp1, 0, geom, "wide", res);
    }
    if (big >= 1) { /* threaded, std B=1 */
        int tarms[5] = { ARM_PROD, ARM_TILE, ARM_ALIGNED, ARM_U12, ARM_U16 };
        Res tres[5];
        bench_set(&t, &Astd, tarms, 5, 1, 4, inner1, big == 2 ? 3 : 5, 0, geom, "std", tres);
        if (big == 2) bench_set(&t, &Astd, tarms, 5, 1, 2, 1, 3, 0, geom, "std", tres);
        int carms[4] = { ARM_TILE, ARM_ALIGNED, ARM_U12, ARM_U16 };
        Res cres[4];
        bench_set(&t, &Astd, carms, 4, 1, 1, 1, 3, 1, geom, "std", cres);
    }
    if (big == 2) storage_cell(&t, &Astd);
    free(Astd.x); free(Astd.xq); free(Awide.x); free(Awide.xq);
    tensor_free(&t);
}

int main(int argc, char **argv) {
    BUILD_TAG = argc > 1 ? argv[1] : "o2";
    if (argc > 2) snprintf(OUTDIR, sizeof OUTDIR, "%s", argv[2]);
    char path[700];
    snprintf(path, sizeof path, "%s/results-n.csv", OUTDIR);
    csv_main = fopen(path, "a");
    snprintf(path, sizeof path, "%s/conversions-n.csv", OUTDIR);
    csv_conv = fopen(path, "a");
    snprintf(path, sizeof path, "%s/fidelity-n.csv", OUTDIR);
    csv_fid = fopen(path, "a");
    if (!csv_main || !csv_conv || !csv_fid) { perror("csv"); return 2; }
    calibrate_tsc();
    printf("build=%s tsc=%.0f Hz load=%.2f\n", BUILD_TAG, tsc_hz, loadavg1());
    run_geometry("M-XS", 256, 4096, 4242, 0);
    run_geometry("M-S", 2048, 4096, 5151, 1);
    arm5_session();
    run_geometry("M-L", 16384, 4096, 6262, 2);
    fclose(csv_main); fclose(csv_conv); fclose(csv_fid);
    printf("done build=%s load=%.2f\n", BUILD_TAG, loadavg1());
    return 0;
}
