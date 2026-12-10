/* u_scale_ceil_experiment.c - section 6.2 of the hardening directive: the upward-rounded
 * scale EXPERIMENT (not adopted). For identical data, quantize with the production
 * round-to-nearest binary16 scale rule and with the upward rule (smallest binary16 not
 * below the ideal scale, ud_f2h_ceil) and measure the trade-off the directive names:
 * clamping frequency, relative L2, maximum absolute error, effective quantization
 * resolution (mean stored/ideal scale ratio and mean decode step), and copy-cycle
 * stability (100 decode->requantize cycles; the full recombinant-lineage study is the
 * staged Section 8 investigation, this is the repeated-quantization proxy for it).
 *
 * Data: real pretrained tensors (bf16 files named on the command line, read as rows of
 * 4096: the fidelity program's Qwen3-1.7B k_proj and gate_proj extracts) plus seeded
 * synthetic distributions (Gaussian, uniform, heavy-tail Laplace, near-zero), 1 Mi samples
 * each. Method follows the fidelity crew's: the repo's own quantizers, fp64 error
 * accumulation, fixed LCG seeds, everything reproducible from the commands in the report.
 *
 * usage: u_scale_ceil_experiment [tensor.bf16 ...]
 * Build: gcc -O2 -std=gnu11 -ffp-contract=off -Wall -Wextra -I. u_scale_ceil_experiment.c -o u_scale_ceil_experiment -lm
 * Direction by JD. Implementation by Elfie (Muse Wonder). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "u_dec.h"
#include "u_dec_telemetry.h"

static uint64_t lcg_s;
static void lcg_seed(uint64_t s) { lcg_s = s; }
static float frand1(void) { lcg_s = lcg_s * 6364136223846793005ull + 1442695040888963407ull; return (float)((lcg_s >> 40) & 0xffffff) / 16777216.f; }
static float gauss1(void) { float u1 = frand1(); if (u1 < 1e-9f) u1 = 1e-9f; float u2 = frand1(); return sqrtf(-2.f * logf(u1)) * cosf(6.283185307179586f * u2); }
static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }

#define ROWC 4096
static const int WIDTHS[3] = { 8, 12, 16 };

typedef struct { double ref; uint64_t groups; } dset_info;

/* one full pass over a dataset at one width and scale mode; prints one result line */
static void run_pass(const char *name, const float *w, int rows, int bits, int ceil_mode, const dset_info *info) {
    int GB = ud_gbytes(bits), NG = ROWC / UP_G; float vmax = ud_vmax(bits);
    uint8_t *codes = malloc((size_t)NG * GB); uint16_t *sc = malloc((size_t)NG * 2);
    ud_telemetry tm; ud_telemetry_reset(&tm);
    double ratio_sum = 0, step_sum = 0; uint64_t ratio_n = 0;
    for (int r = 0; r < rows; r++) {
        const float *row = w + (size_t)r * ROWC;
        ud_quant_row_scale_mode(row, ROWC, bits, ceil_mode, codes, sc);
        ud_telemetry_row(row, ROWC, bits, codes, sc, 1, &tm);
        for (int g = 0; g < NG; g++) {
            float m = 0.f; for (int k = 0; k < UP_G; k++) { float a = fabsf(row[g * UP_G + k]); if (a > m) m = a; }
            if (m > 0.f && sc[g]) { ratio_sum += up_h2f(sc[g]) / (m / vmax); step_sum += up_h2f(sc[g]); ratio_n++; }
        }
    }
    (void)name;
    double rel = info->ref > 0 ? sqrt(tm.sse / info->ref) : 0;
    printf("  UDEC%-3d %s  clamped %8llu (%7.4f%%)  relL2 %.6e  maxerr %.6e  scale/ideal %.6f  mean step %.6e  underflow %llu  subnormal %llu\n",
           bits, ceil_mode ? "CEIL" : "RNE ",
           (unsigned long long)tm.clamped_weights, tm.weights ? 100.0 * (double)tm.clamped_weights / (double)tm.weights : 0.0,
           rel, tm.max_err, ratio_n ? ratio_sum / ratio_n : 0.0, ratio_n ? (step_sum / ratio_n) / ud_step(bits) : 0.0,
           (unsigned long long)tm.underflow_groups, (unsigned long long)tm.subnormal_scales);
    free(codes); free(sc);
}

/* copy-cycle stability on the first 64 rows: decode, requantize the decoded values with
 * the same mode, 100 cycles; report drift of the cycle-100 decode against cycle 1 and
 * against the source */
static void run_cycles(const char *name, const float *w, int bits, int ceil_mode) {
    int GB = ud_gbytes(bits), NG = ROWC / UP_G, rows = 64;
    uint8_t *codes = malloc((size_t)NG * GB); uint16_t *sc = malloc((size_t)NG * 2);
    float *cur = malloc((size_t)rows * ROWC * 4), *first = malloc((size_t)rows * ROWC * 4);
    memcpy(cur, w, (size_t)rows * ROWC * 4);
    for (int cyc = 0; cyc < 100; cyc++) {
        for (int r = 0; r < rows; r++) {
            ud_quant_row_scale_mode(cur + (size_t)r * ROWC, ROWC, bits, ceil_mode, codes, sc);
            ud_decode_row(codes, sc, ROWC, bits, cur + (size_t)r * ROWC);
        }
        if (cyc == 0) memcpy(first, cur, (size_t)rows * ROWC * 4);
    }
    double d1 = 0, d0 = 0, rf = 0;
    for (int i = 0; i < rows * ROWC; i++) { double a = cur[i] - first[i], b = cur[i] - w[i]; d1 += a * a; d0 += b * b; rf += (double)w[i] * w[i]; }
    printf("  UDEC%-3d %s  copy-cycle x100: drift vs cycle 1 %.6e, vs source %.6e (rel L2)\n",
           bits, ceil_mode ? "CEIL" : "RNE ", sqrt(d1 / rf), sqrt(d0 / rf));
    (void)name;
    free(codes); free(sc); free(cur); free(first);
}

static void run_dataset(const char *name, const float *w, int rows) {
    dset_info info; info.ref = 0; info.groups = (uint64_t)rows * (ROWC / UP_G);
    for (int i = 0; i < rows * ROWC; i++) info.ref += (double)w[i] * w[i];
    printf("dataset %s: %d rows x %d, %llu groups per width\n", name, rows, ROWC, (unsigned long long)info.groups);
    for (int bi = 0; bi < 3; bi++) { run_pass(name, w, rows, WIDTHS[bi], 0, &info); run_pass(name, w, rows, WIDTHS[bi], 1, &info); }
    for (int bi = 0; bi < 3; bi++) { run_cycles(name, w, WIDTHS[bi], 0); run_cycles(name, w, WIDTHS[bi], 1); }
}

int main(int argc, char **argv) {
    printf("u_scale_ceil_experiment: upward-rounded scale (section 6.2 experiment; RNE = production rule)\n");
    printf("vehicle check: scale-mode RNE output is byte-identical to ud_quant_row (proven in u_dec_hardening_test part 8)\n");
    for (int a = 1; a < argc; a++) {
        FILE *f = fopen(argv[a], "rb");
        if (!f) { printf("dataset %s: cannot open, skipped\n", argv[a]); continue; }
        fseeko(f, 0, SEEK_END); long sz = (long)ftello(f); fseeko(f, 0, SEEK_SET);
        int n = (int)(sz / 2); if (n > 2097152) n = 2097152; int rows = n / ROWC; n = rows * ROWC;
        uint16_t *raw = malloc((size_t)n * 2); float *w = malloc((size_t)n * 4);
        if (fread(raw, 2, (size_t)n, f) != (size_t)n) { printf("dataset %s: short read, skipped\n", argv[a]); fclose(f); free(raw); free(w); continue; }
        fclose(f);
        for (int i = 0; i < n; i++) w[i] = bf2f(raw[i]);
        free(raw);
        const char *base = strrchr(argv[a], '/'); base = base ? base + 1 : argv[a];
        run_dataset(base, w, rows);
        free(w);
    }
    /* synthetic distributions, 256 rows x 4096, seeded */
    { const int rows = 256; float *w = malloc((size_t)rows * ROWC * 4);
      static const char *NM[4] = { "synthetic gaussian sigma 0.05", "synthetic gaussian sigma 1", "synthetic laplace (heavy tail)", "synthetic near-zero sigma 1e-5" };
      for (int d = 0; d < 4; d++) {
          lcg_seed(0x5eed0000ull + (uint64_t)d);
          for (int i = 0; i < rows * ROWC; i++) {
              float v;
              if (d == 0) v = gauss1() * 0.05f;
              else if (d == 1) v = gauss1();
              else if (d == 2) { float u = frand1() - 0.5f; v = (u < 0 ? -1.f : 1.f) * -logf(1.f - 2.f * fabsf(u)) * 0.05f; }
              else v = gauss1() * 1e-5f;
              w[i] = v;
          }
          run_dataset(NM[d], w, rows);
      }
      free(w); }
    return 0;
}
