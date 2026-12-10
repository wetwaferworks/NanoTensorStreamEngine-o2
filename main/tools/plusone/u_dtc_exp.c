/* u_dtc_exp.c - EXPERIMENTAL harness for directive 2026-12-10 sections 8.2 and 9: V10 digit planes in
 * streaming-compatible forms, and the V5 + V10 hybrid. Not a production lane; nothing here is promoted.
 *
 * Lanes (all Split DTC family members share the production summation order, so every factored lane must
 * reproduce V0 BIT FOR BIT; that is checked, not assumed):
 *   V0    production Split DTC: materialized 10*NP tables, per-code digit/sign gather.
 *   V5    bases-only tables (NP entries), per-code digit/sign gather. (Integrated in u_dtc_dec.c.)
 *   V10P  V0 tables + PERMANENT digit planes (uint8 per place per weight) + float sign plane (tabmin V10).
 *   V10C  V0 tables + permanent COMPACT planes: digit planes + packed sign bitset (1 bit per weight).
 *   V10T  V0 tables + TILE-LOCAL transient compact planes: planes are generated per tile of TR rows from
 *         the packed codes as the tensor streams past, used, and discarded. No persistent expansion;
 *         generation cost is paid on every use and is included in this lane's apply time.
 *   V10G  V0 tables + GROUP-LOCAL transient digits: each group's digits are extracted into a stack
 *         buffer, applied, and discarded (the smallest possible transient form).
 *   HYB   the section 9 hybrid, permanent form: V5 bases + compact digit planes + packed sign bitset +
 *         precomputed group multipliers.
 *   HYBT  the hybrid in streaming form: V5 bases + tile-local transient compact planes.
 *   HYBG  the hybrid with group-local transient digits.
 * Sign from the packed bitset is applied BRANCHLESSLY (sgn = 1 - 2*bit, an exact +-1.0 multiply, so
 * bit-identity is preserved). A branchy form (sb += bit ? -s : s) was measured first and rejected:
 * at UDEC12 it cost 21.2 ticks/weight against the branchless form's 4.7, the per-weight data-dependent
 * branch being the whole difference (probe, crew workdir; outputs bit-identical either way).
 *   DENSE production dense control (ud_decode_row + grouped fp32 dot).   FX  Q24/int64 fixed-point control.
 *
 * Method (directive section 23): interleaved A/B timing - in every round the lanes run in rotating
 * order, one rdtsc timing each, so bench drift and co-tenant contention land on all lanes alike;
 * reported figures are medians over ROUNDS rounds with the min-max spread beside them. Geometry and
 * data follow the table-minimization investigation: C = 4096, R in {1, 8, 64}, groups of 128,
 * activations splitmix seed 0x5eed1234, weights LCG seed 12345 quantized by the repository's own
 * ud_quant_row; group multipliers precomputed per (row, group), the tabmin convention. Preprocessing
 * (per-code lookups, plane generation) is timed separately and amortized explicitly at stated reuse
 * counts; memory is accounted per directive section 14 (persistent auxiliary bytes, peak transient
 * bytes, bytes per weight against the packed code size).
 * Build: gcc -O2 -std=gnu11 -ffp-contract=off -I. -o u_dtc_exp u_dtc_exp.c -lm
 * Direction by JD. Implementation by Elfie (Muse Wonder), Crew B, 2026-12-10. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "u_dec.h"

#define C 4096
#define RMAX 64
#define TR 8            /* tile height in rows for the transient-plane lanes */
#define ROUNDS 15

static uint64_t rdtsc(void) { unsigned lo, hi; __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi)); return ((uint64_t)hi << 32) | lo; }
static void *xm(size_t n) { void *p = malloc(n); if (!p) { fprintf(stderr, "oom\n"); exit(1); } return p; }
static int cmp_u64(const void *a, const void *b) { uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return (x > y) - (x < y); }
static double med_of(uint64_t *v, int n) { qsort(v, n, 8, cmp_u64); return (double)v[n / 2]; }

static uint64_t g_rs;
static float frand(void) { uint64_t z = (g_rs += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; z ^= z >> 31; return (float)((z >> 11) * (1.0 / 9007199254740992.0)) * 2.f - 1.f; }
static uint64_t g_lcg;
static float lrand(void) { g_lcg = g_lcg * 6364136223846793005ull + 1442695040888963407ull; return (float)((g_lcg >> 11) * (1.0 / 9007199254740992.0)) * 2.f - 1.f; }

static int bits_, NP_, hmax_, step_, NC_, NG_;
static int places_[4];
static float *x_, *codes_f;              /* activations; scratch decode buffer */
static uint8_t *codes_;                  /* packed codes, all rows */
static uint16_t *scales_;
static float *gm_;                       /* per (row, group) multiplier */
static float *lsg_;                      /* per-code sign [NC] */
static uint8_t *ldg_;                    /* per-code digits [NC*NP] */
static uint8_t *dplane_;                 /* permanent digit planes [NP][RMAX*C] */
static float *sgnplane_f_;               /* permanent float sign plane [RMAX*C] */
static uint8_t *sgnbits_;                /* permanent packed sign bitset [RMAX*C/8] */
static int32_t *xq_;                     /* FX activations */
static double *y64_;
static float *Yref_, *Y_;
static volatile double sink_;
static int GB_(void) { return ud_gbytes(bits_); }

/* ---------- table builds ---------- */
static float *build_v0(const float *x) {
    float *TP = xm((size_t)C * NP_ * 10 * 4);
    for (int k = 0; k < C; k++) { float xv = x[k];
        for (int pl = 0; pl < NP_; pl++) { float base = xv * (float)places_[pl];
            for (int d = 0; d < 10; d++) TP[(k * NP_ + pl) * 10 + d] = base * (float)d; } }
    return TP;
}
static float *build_v5(const float *x) {
    float *BS = xm((size_t)C * NP_ * 4);
    for (int k = 0; k < C; k++) { float xv = x[k];
        for (int pl = 0; pl < NP_; pl++) BS[k * NP_ + pl] = xv * (float)places_[pl]; }
    return BS;
}

/* ---------- plane generation ---------- */
/* permanent planes over R rows starting at row 0; returns ticks spent */
static uint64_t gen_planes_perm(int R, int compact) {
    uint64_t a = rdtsc();
    int GB = GB_();
    for (int r = 0; r < R; r++) for (int g = 0; g < NG_; g++) { const uint8_t *gp = codes_ + ((size_t)r * NG_ + g) * GB;
        int n = g * UP_G + UP_G <= C ? UP_G : C - g * UP_G;
        for (int kk = 0; kk < n; kk++) { unsigned c = ud_get(bits_, gp, kk); size_t slot = (size_t)r * C + (size_t)g * UP_G + kk;
            for (int pl = 0; pl < NP_; pl++) dplane_[(size_t)pl * RMAX * C + slot] = ldg_[(size_t)c * NP_ + pl];
            if (compact) { if (lsg_[c] < 0) sgnbits_[slot >> 3] |= (uint8_t)(1u << (slot & 7)); }
            else sgnplane_f_[slot] = lsg_[c]; } }
    return rdtsc() - a;
}
/* transient planes for one tile of TR rows starting at row r0, into caller buffers */
static void gen_planes_tile(int r0, uint8_t *tdp, uint8_t *tsb) {
    int GB = GB_();
    memset(tsb, 0, (size_t)TR * C / 8);
    for (int r = 0; r < TR; r++) for (int g = 0; g < NG_; g++) { const uint8_t *gp = codes_ + ((size_t)(r0 + r) * NG_ + g) * GB;
        int n = g * UP_G + UP_G <= C ? UP_G : C - g * UP_G;
        for (int kk = 0; kk < n; kk++) { unsigned c = ud_get(bits_, gp, kk); size_t slot = (size_t)r * C + (size_t)g * UP_G + kk;
            for (int pl = 0; pl < NP_; pl++) tdp[(size_t)pl * TR * C + slot] = ldg_[(size_t)c * NP_ + pl];
            if (lsg_[c] < 0) tsb[slot >> 3] |= (uint8_t)(1u << (slot & 7)); } }
}

/* ---------- applies ---------- */
#define HEAD \
    int GB = GB_(); \
    for (int r = 0; r < R; r++) { float acc = 0; const uint8_t *rowc = codes_ + (size_t)r * NG_ * GB; \
        for (int g = 0; g < NG_; g++) { float sb = 0; const uint8_t *gp = rowc + (size_t)g * GB; \
            int n = g * UP_G + UP_G <= C ? UP_G : C - g * UP_G;
#define TAIL \
            acc += gm_[(size_t)r * NG_ + g] * sb; } \
        Y_[r] = acc; }

static void apply_v0(const float *TP, int R) { HEAD
    for (int kk = 0; kk < n; kk++) { unsigned c = ud_get(bits_, gp, kk); size_t k = (size_t)g * UP_G + kk;
        const uint8_t *dp = ldg_ + (size_t)c * NP_; float s = 0;
        for (int pl = 0; pl < NP_; pl++) s += TP[(k * NP_ + pl) * 10 + dp[pl]];
        sb += lsg_[c] * s; }
    TAIL }
static void apply_v5(const float *BS, int R) { HEAD
    for (int kk = 0; kk < n; kk++) { unsigned c = ud_get(bits_, gp, kk); size_t k = (size_t)g * UP_G + kk;
        const uint8_t *dp = ldg_ + (size_t)c * NP_; float s = 0;
        for (int pl = 0; pl < NP_; pl++) s += BS[k * NP_ + pl] * (float)dp[pl];
        sb += lsg_[c] * s; }
    TAIL }
static void apply_v10p(const float *TP, int R) {
    for (int r = 0; r < R; r++) { float acc = 0;
        for (int g = 0; g < NG_; g++) { float sb = 0; int n = g * UP_G + UP_G <= C ? UP_G : C - g * UP_G;
            for (int kk = 0; kk < n; kk++) { size_t k = (size_t)g * UP_G + kk; size_t slot = (size_t)r * C + k; float s = 0;
                for (int pl = 0; pl < NP_; pl++) s += TP[(k * NP_ + pl) * 10 + dplane_[(size_t)pl * RMAX * C + slot]];
                sb += sgnplane_f_[slot] * s; }
            acc += gm_[(size_t)r * NG_ + g] * sb; }
        Y_[r] = acc; }
}
static float bit_sgn(const uint8_t *bits, size_t slot) { return 1.0f - 2.0f * (float)((bits[slot >> 3] >> (slot & 7)) & 1); }
static void apply_v10c(const float *TP, int R) {
    for (int r = 0; r < R; r++) { float acc = 0;
        for (int g = 0; g < NG_; g++) { float sb = 0; int n = g * UP_G + UP_G <= C ? UP_G : C - g * UP_G;
            for (int kk = 0; kk < n; kk++) { size_t k = (size_t)g * UP_G + kk; size_t slot = (size_t)r * C + k; float s = 0;
                for (int pl = 0; pl < NP_; pl++) s += TP[(k * NP_ + pl) * 10 + dplane_[(size_t)pl * RMAX * C + slot]];
                sb += bit_sgn(sgnbits_, slot) * s; }
            acc += gm_[(size_t)r * NG_ + g] * sb; }
        Y_[r] = acc; }
}
static void apply_hyb(const float *BS, int R) {
    for (int r = 0; r < R; r++) { float acc = 0;
        for (int g = 0; g < NG_; g++) { float sb = 0; int n = g * UP_G + UP_G <= C ? UP_G : C - g * UP_G;
            for (int kk = 0; kk < n; kk++) { size_t k = (size_t)g * UP_G + kk; size_t slot = (size_t)r * C + k; float s = 0;
                for (int pl = 0; pl < NP_; pl++) s += BS[k * NP_ + pl] * (float)dplane_[(size_t)pl * RMAX * C + slot];
                sb += bit_sgn(sgnbits_, slot) * s; }
            acc += gm_[(size_t)r * NG_ + g] * sb; }
        Y_[r] = acc; }
}
/* tile-streaming lanes: planes generated per tile inside the timed region */
static uint8_t tdp_[4 * TR * C];         /* NP <= 4 */
static uint8_t tsb_[TR * C / 8];
static void apply_v10t(const float *TP, int R) {
    for (int r0 = 0; r0 < R; r0 += TR) { gen_planes_tile(r0, tdp_, tsb_);
        for (int r = r0; r < r0 + TR; r++) { float acc = 0;
            for (int g = 0; g < NG_; g++) { float sb = 0; int n = g * UP_G + UP_G <= C ? UP_G : C - g * UP_G;
                for (int kk = 0; kk < n; kk++) { size_t k = (size_t)g * UP_G + kk; size_t slot = (size_t)(r - r0) * C + k; float s = 0;
                    for (int pl = 0; pl < NP_; pl++) s += TP[(k * NP_ + pl) * 10 + tdp_[(size_t)pl * TR * C + slot]];
                    sb += bit_sgn(tsb_, slot) * s; }
                acc += gm_[(size_t)r * NG_ + g] * sb; }
            Y_[r] = acc; } }
}
static void apply_hybt(const float *BS, int R) {
    for (int r0 = 0; r0 < R; r0 += TR) { gen_planes_tile(r0, tdp_, tsb_);
        for (int r = r0; r < r0 + TR; r++) { float acc = 0;
            for (int g = 0; g < NG_; g++) { float sb = 0; int n = g * UP_G + UP_G <= C ? UP_G : C - g * UP_G;
                for (int kk = 0; kk < n; kk++) { size_t k = (size_t)g * UP_G + kk; size_t slot = (size_t)(r - r0) * C + k; float s = 0;
                    for (int pl = 0; pl < NP_; pl++) s += BS[k * NP_ + pl] * (float)tdp_[(size_t)pl * TR * C + slot];
                    sb += bit_sgn(tsb_, slot) * s; }
                acc += gm_[(size_t)r * NG_ + g] * sb; }
            Y_[r] = acc; } }
}
/* group-local transient digits: extract one group's digits into a stack buffer, apply, discard */
static void apply_v10g(const float *TP, int R) { HEAD
    { uint8_t dig[4][UP_G]; uint8_t sb8[UP_G / 8]; memset(sb8, 0, sizeof sb8);
      for (int kk = 0; kk < n; kk++) { unsigned c = ud_get(bits_, gp, kk);
          for (int pl = 0; pl < NP_; pl++) dig[pl][kk] = ldg_[(size_t)c * NP_ + pl];
          if (lsg_[c] < 0) sb8[kk >> 3] |= (uint8_t)(1u << (kk & 7)); }
      for (int kk = 0; kk < n; kk++) { size_t k = (size_t)g * UP_G + kk; float s = 0;
          for (int pl = 0; pl < NP_; pl++) s += TP[(k * NP_ + pl) * 10 + dig[pl][kk]];
          sb += bit_sgn(sb8, kk) * s; } }
    TAIL }
static void apply_hybg(const float *BS, int R) { HEAD
    { uint8_t dig[4][UP_G]; uint8_t sb8[UP_G / 8]; memset(sb8, 0, sizeof sb8);
      for (int kk = 0; kk < n; kk++) { unsigned c = ud_get(bits_, gp, kk);
          for (int pl = 0; pl < NP_; pl++) dig[pl][kk] = ldg_[(size_t)c * NP_ + pl];
          if (lsg_[c] < 0) sb8[kk >> 3] |= (uint8_t)(1u << (kk & 7)); }
      for (int kk = 0; kk < n; kk++) { size_t k = (size_t)g * UP_G + kk; float s = 0;
          for (int pl = 0; pl < NP_; pl++) s += BS[k * NP_ + pl] * (float)dig[pl][kk];
          sb += bit_sgn(sb8, kk) * s; } }
    TAIL }
static void apply_dense(int R) {
    int GB = GB_();
    for (int r = 0; r < R; r++) { ud_decode_row(codes_ + (size_t)r * NG_ * GB, scales_ + (size_t)r * NG_, C, bits_, codes_f);
        float acc = 0;
        for (int k0 = 0; k0 < C; k0 += UP_G) { float s = 0; for (int k = k0; k < C && k < k0 + UP_G; k++) s += codes_f[k] * x_[k]; acc += s; }
        Y_[r] = acc; }
}
static void apply_fx(int R) {
    int GB = GB_();
    for (int r = 0; r < R; r++) { double acc = 0; const uint8_t *rowc = codes_ + (size_t)r * NG_ * GB;
        for (int g = 0; g < NG_; g++) { const uint8_t *gp = rowc + (size_t)g * GB;
            int n = g * UP_G + UP_G <= C ? UP_G : C - g * UP_G; int64_t ga = 0;
            for (int kk = 0; kk < n; kk++) { unsigned c = ud_get(bits_, gp, kk); size_t k = (size_t)g * UP_G + kk;
                ga += (int64_t)xq_[k] * (int)((int)c - hmax_); }
            acc += (double)ga * (double)gm_[(size_t)r * NG_ + g] * (1.0 / 16777216.0); }
        Y_[r] = (float)acc; }
}

/* ---------- driver ---------- */
enum { L_V0, L_V5, L_V10P, L_V10C, L_V10T, L_V10G, L_HYB, L_HYBT, L_HYBG, L_DENSE, L_FX, NL };
static const char *lname[NL] = {"V0", "V5", "V10P", "V10C", "V10T", "V10G", "HYB", "HYBT", "HYBG", "DENSE", "FX"};
static const float *g_T0, *g_T5;
static void run_lane(int lane, int R) {
    switch (lane) {
        case L_V0: apply_v0(g_T0, R); break; case L_V5: apply_v5(g_T5, R); break;
        case L_V10P: apply_v10p(g_T0, R); break; case L_V10C: apply_v10c(g_T0, R); break;
        case L_V10T: apply_v10t(g_T0, R); break; case L_V10G: apply_v10g(g_T0, R); break;
        case L_HYB: apply_hyb(g_T5, R); break; case L_HYBT: apply_hybt(g_T5, R); break;
        case L_HYBG: apply_hybg(g_T5, R); break; case L_DENSE: apply_dense(R); break;
        case L_FX: apply_fx(R); break;
    }
    sink_ += Y_[0]; for (int r = 1; r < R; r++) sink_ += Y_[r];
}

static void run_width(int bits) {
    bits_ = bits; NP_ = ud_nplaces(bits); hmax_ = ud_hmax(bits); step_ = ud_step(bits); NC_ = 2 * hmax_ + 1; NG_ = (C + UP_G - 1) / UP_G;
    for (int pl = 0, pw = 1; pl < NP_; pl++) places_[NP_ - 1 - pl] = pw, pw *= 10;
    int GB = GB_();
    x_ = xm((size_t)C * 4); g_rs = 0x5eed1234ull; for (int k = 0; k < C; k++) x_[k] = frand();
    codes_ = xm((size_t)RMAX * NG_ * GB); scales_ = xm((size_t)RMAX * NG_ * 2);
    float *wrow = xm((size_t)C * 4); g_lcg = 12345;
    for (int r = 0; r < RMAX; r++) { for (int k = 0; k < C; k++) wrow[k] = lrand();
        ud_quant_row(wrow, C, bits, codes_ + (size_t)r * NG_ * GB, scales_ + (size_t)r * NG_); }
    free(wrow);
    gm_ = xm((size_t)RMAX * NG_ * 4);
    for (int i = 0; i < RMAX * NG_; i++) gm_[i] = up_h2f(scales_[i]) / (float)step_;
    /* per-code lookups: timed, this is the preprocessing every gather lane amortizes over the pack */
    uint64_t a = rdtsc();
    lsg_ = xm((size_t)NC_ * 4); ldg_ = xm((size_t)NC_ * NP_);
    for (int c = 0; c < NC_; c++) { int h = c - hmax_, ah = h < 0 ? -h : h; lsg_[c] = h < 0 ? -1.f : 1.f;
        for (int pl = 0; pl < NP_; pl++) ldg_[(size_t)c * NP_ + pl] = (uint8_t)((ah / places_[pl]) % 10); }
    double lut_ticks = (double)(rdtsc() - a);
    dplane_ = xm((size_t)NP_ * RMAX * C); sgnplane_f_ = xm((size_t)RMAX * C * 4); sgnbits_ = xm((size_t)RMAX * C / 8);
    memset(sgnbits_, 0, (size_t)RMAX * C / 8);
    double prep_f = (double)gen_planes_perm(RMAX, 0) / ((double)RMAX * C);   /* float-sign planes */
    memset(sgnbits_, 0, (size_t)RMAX * C / 8);
    double prep_c = (double)gen_planes_perm(RMAX, 1) / ((double)RMAX * C);   /* compact planes */
    xq_ = xm((size_t)C * 4); for (int k = 0; k < C; k++) xq_[k] = (int32_t)llrint((double)x_[k] * 16777216.0);
    codes_f = xm((size_t)C * 4);
    y64_ = xm((size_t)RMAX * 8); Yref_ = xm((size_t)RMAX * 4); Y_ = xm((size_t)RMAX * 4);
    { float *wb = xm((size_t)C * 4);
      for (int r = 0; r < RMAX; r++) { ud_decode_row(codes_ + (size_t)r * NG_ * GB, scales_ + (size_t)r * NG_, C, bits, wb);
          double acc = 0; for (int k = 0; k < C; k++) acc += (double)wb[k] * (double)x_[k]; y64_[r] = acc; }
      free(wb); }
    g_T0 = build_v0(x_); g_T5 = build_v5(x_);

    printf("== UDEC%d (NP=%d, NC=%d) ==\n", bits, NP_, NC_);
    /* correctness at R = 64 */
    run_lane(L_V0, RMAX); memcpy(Yref_, Y_, (size_t)RMAX * 4);
    double d0 = 0; for (int r = 0; r < RMAX; r++) d0 += y64_[r] * y64_[r];
    printf("CORRECT (vs V0 bit-identity; relL2 vs fp64):\n");
    for (int lane = 0; lane < NL; lane++) { if (lane == L_V0) continue; run_lane(lane, RMAX);
        int nd = 0; double e = 0; for (int r = 0; r < RMAX; r++) { if (memcmp(&Y_[r], &Yref_[r], 4)) nd++; double t = Y_[r] - y64_[r]; e += t * t; }
        printf("  %-5s ndiff %3d/%d  relL2-fp64 %.3e\n", lname[lane], nd, RMAX, sqrt(e / d0)); }
    /* interleaved build timing, V0 vs V5 */
    { uint64_t bv[2][ROUNDS]; for (int rd = 0; rd < ROUNDS; rd++) for (int s = 0; s < 2; s++) { int which = (rd + s) % 2;
          uint64_t t0 = rdtsc(); float *t = which == 0 ? build_v0(x_) : build_v5(x_); uint64_t t1 = rdtsc(); free(t); bv[which][rd] = t1 - t0; }
      printf("BUILD ticks/act (interleaved, median of %d): V0 %.2f  V5 %.2f\n", ROUNDS, med_of(bv[0], ROUNDS) / C, med_of(bv[1], ROUNDS) / C); }
    /* interleaved apply timing */
    static const int Rs[3] = {1, 8, 64};
    for (int ri = 0; ri < 3; ri++) { int R = Rs[ri];
        uint64_t smp[NL][ROUNDS];
        for (int rd = 0; rd < ROUNDS; rd++) for (int s = 0; s < NL; s++) { int lane = (rd + s) % NL;
            uint64_t t0 = rdtsc(); run_lane(lane, R); uint64_t t1 = rdtsc(); smp[lane][rd] = t1 - t0; }
        printf("APPLY R=%d ticks/weight (interleaved medians, spread min-max):\n", R);
        for (int lane = 0; lane < NL; lane++) { uint64_t v[ROUNDS]; memcpy(v, smp[lane], sizeof v); qsort(v, ROUNDS, 8, cmp_u64);
            printf("  %-5s %7.2f  (%5.2f .. %5.2f)\n", lname[lane], (double)v[ROUNDS / 2] / ((double)R * C), (double)v[0] / ((double)R * C), (double)v[ROUNDS - 1] / ((double)R * C)); } }
    /* preprocessing + amortization at R = 64 */
    double lut_pw = lut_ticks / ((double)RMAX * C);
    printf("PREPROCESS: per-code LUT %d bytes, %.0f ticks once per pack (%.4f ticks/weight over one %dx%d tensor); planes: float-sign %.3f ticks/weight, compact %.3f ticks/weight (one full generation, R=%d)\n",
           NC_ * NP_ + NC_ * 4, lut_ticks, lut_pw, RMAX, C, prep_f, prep_c, RMAX);
    printf("AMORTIZED total ticks/weight at R=64 (apply + plane generation / reuse U; T lanes pay generation every use, included in their apply):\n");
    { /* recompute R=64 medians quickly for the table */
      uint64_t smp[NL][ROUNDS];
      for (int rd = 0; rd < ROUNDS; rd++) for (int s = 0; s < NL; s++) { int lane = (rd + s) % NL;
          uint64_t t0 = rdtsc(); run_lane(lane, RMAX); uint64_t t1 = rdtsc(); smp[lane][rd] = t1 - t0; }
      static const int U[4] = {1, 8, 64, 512};
      printf("  lane    apply    U=1     U=8     U=64    U=512\n");
      for (int lane = 0; lane < NL; lane++) { double ap = med_of(smp[lane], ROUNDS) / ((double)RMAX * C);
          double prep = lane == L_V10P ? prep_f : (lane == L_V10C || lane == L_HYB) ? prep_c : 0.0;
          printf("  %-5s %7.2f", lname[lane], ap);
          for (int ui = 0; ui < 4; ui++) printf("  %7.2f", ap + prep / U[ui]);
          printf("\n"); } }
    /* memory accounting (section 14) */
    double code_bpw = (double)GB / UP_G;
    printf("MEMORY: packed codes %.3f B/weight. Per-activation tables: V0 %zu B, V5 %zu B (C=%d).\n", code_bpw, (size_t)C * NP_ * 10 * 4, (size_t)C * NP_ * 4, C);
    printf("  permanent planes per weight: float-sign %.3f B (digits %d + sign 4), compact %.3f B (digits %d + sign 0.125) -> expansion vs packed codes: float-sign %.2fx, compact %.2fx\n",
           NP_ + 4.0, NP_, NP_ + 0.125, NP_, (NP_ + 4.0) / code_bpw, (NP_ + 0.125) / code_bpw);
    printf("  tile-transient peak (TR=%d rows): %zu B digits + %zu B sign bits = %zu B, independent of tensor size; persistent expansion 0\n",
           TR, (size_t)NP_ * TR * C, (size_t)TR * C / 8, (size_t)NP_ * TR * C + (size_t)TR * C / 8);
    free((void *)g_T0); free((void *)g_T5);
    free(x_); free(codes_); free(scales_); free(gm_); free(lsg_); free(ldg_); free(dplane_); free(sgnplane_f_); free(sgnbits_); free(xq_); free(codes_f); free(y64_); free(Yref_); free(Y_);
}

int main(void) {
    printf("u_dtc_exp: C=%d RMAX=%d groups of %d, tile TR=%d, interleaved rounds=%d (TSC ticks; shared bench, medians are the evidence)\n", C, RMAX, UP_G, TR, ROUNDS);
    run_width(8); run_width(12); run_width(16);
    printf("sink %.9f\n", (double)sink_);
    return 0;
}
