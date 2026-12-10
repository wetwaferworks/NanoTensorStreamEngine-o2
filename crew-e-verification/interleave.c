/* interleave.c - Crew E interleaved A/B benchmark harness (directive SS23) and its
 * demonstration: re-measuring the Grand Report's V5-vs-V0 Split DTC claim
 * (directive SS7.1: build 7.6x cheaper, apply 1.35x faster at R=64, bit-identical
 * outputs) under (a) the old sequential method and (b) interleaved ABBA pairs.
 *
 * The radix investigation (supplemental SS3) showed sequential sweeps on this shared
 * bench can land in a bimodal ~2x slow state and reverse conclusions; SS23 therefore
 * makes interleaving the standard. This harness is the infrastructure Crews B and C's
 * claims will be re-measured under.
 *
 * Lanes are implemented from the directive's own formulas (SS7):
 *   V0: T[p][q] = fl32(fl32(x * P[p]) * q)   (materialized 30-entry table, UDEC12)
 *   V5: B[p]    = fl32(x * P[p]); contribution = fl32(B[p] * q)
 * Geometry matches the research: C = 4096 activations, R = 64 rows, groups folded
 * into P (sd = 1). Digits/signs are pre-extracted once and shared by both lanes,
 * matching production's per-code LUT precompute decision.
 *
 * Build: gcc -O2 -std=gnu11 -o interleave interleave.c -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <x86intrin.h>

#define C 4096
#define R 64
#define NP 3
static const float P[NP] = {0.01f, 0.1f, 1.0f};   /* place values x step at sd=1 */

static float X[C];
static int8_t DIG[R][C][NP];
static int8_t SGN[R][C];
static float T0[C][NP][10];
static float B5[C][NP];
static float Y0[R], Y5[R];

static uint64_t lcg_s;
static double lcg_u(void) { lcg_s = lcg_s * 6364136223846793005ull + 1442695040888963407ull; return (double)(lcg_s >> 11) * (1.0 / 9007199254740992.0); }

static void build_v0(void) { for (int k = 0; k < C; k++) for (int p = 0; p < NP; p++) { float b = X[k] * P[p]; for (int q = 0; q < 10; q++) T0[k][p][q] = b * (float)q; } }
static void build_v5(void) { for (int k = 0; k < C; k++) for (int p = 0; p < NP; p++) B5[k][p] = X[k] * P[p]; }
static void apply_v0(void) { for (int r = 0; r < R; r++) { float a = 0; for (int k = 0; k < C; k++) { float s = 0; for (int p = 0; p < NP; p++) s += T0[k][p][DIG[r][k][p]]; a += SGN[r][k] * s; } Y0[r] = a; } }
static void apply_v5(void) { for (int r = 0; r < R; r++) { float a = 0; for (int k = 0; k < C; k++) { float s = 0; for (int p = 0; p < NP; p++) s += B5[k][p] * (float)DIG[r][k][p]; a += SGN[r][k] * s; } Y5[r] = a; } }

static double med(double *v, int n) { for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) if (v[j] < v[i]) { double t = v[i]; v[i] = v[j]; v[j] = t; } return v[n / 2]; }

int main(void) {
    printf("Crew E interleaved A/B harness - demonstration claim: V5 vs V0 (directive SS7.1)\n");
    printf("bench: shared VM, 4 cores, gcc -O2; TSC ticks (not core cycles); medians reported\n");
    lcg_s = 0x1A2B3C;
    for (int k = 0; k < C; k++) X[k] = (float)(lcg_u() * 2.0 - 1.0);
    for (int r = 0; r < R; r++) for (int k = 0; k < C; k++) { int h = (int)(lcg_u() * 1999.0) - 999; SGN[r][k] = h < 0 ? -1 : 1; int a = h < 0 ? -h : h; for (int p = 0; p < NP; p++) { DIG[r][k][p] = (int8_t)(a % 10); a /= 10; } }
    build_v0(); build_v5(); apply_v0(); apply_v5();
    int bitident = memcmp(Y0, Y5, sizeof Y0) == 0;
    printf("correctness gate: V5 outputs bit-identical to V0 over %d rows: %s\n", R, bitident ? "YES" : "NO");
    if (!bitident) { double e = 0, d = 0; for (int r = 0; r < R; r++) { double t = Y0[r] - Y5[r]; e += t * t; d += (double)Y0[r] * Y0[r]; } printf("  rel L2 V5 vs V0: %.4g\n", sqrt(e / d)); }

    /* warmup */
    for (int i = 0; i < 3; i++) { build_v0(); build_v5(); apply_v0(); apply_v5(); }

    /* (a) SEQUENTIAL: all V0 trials, then all V5 trials (the artifact-prone method) */
    enum { NT = 9 };
    double sb0[NT], sb5[NT], sa0[NT], sa5[NT];
    for (int i = 0; i < NT; i++) { unsigned a; uint64_t t = __rdtscp(&a); build_v0(); sb0[i] = (double)(__rdtscp(&a) - t) / C; }
    for (int i = 0; i < NT; i++) { unsigned a; uint64_t t = __rdtscp(&a); build_v5(); sb5[i] = (double)(__rdtscp(&a) - t) / C; }
    for (int i = 0; i < NT; i++) { unsigned a; uint64_t t = __rdtscp(&a); apply_v0(); sa0[i] = (double)(__rdtscp(&a) - t) / (R * C); }
    for (int i = 0; i < NT; i++) { unsigned a; uint64_t t = __rdtscp(&a); apply_v5(); sa5[i] = (double)(__rdtscp(&a) - t) / (R * C); }
    double seq_b = med(sb0, NT) / med(sb5, NT), seq_a = med(sa0, NT) / med(sa5, NT);
    printf("SEQUENTIAL  medians: build V0 %.2f V5 %.2f ticks/act -> ratio %.2fx | apply V0 %.2f V5 %.2f ticks/w -> ratio %.2fx\n",
           med(sb0, NT), med(sb5, NT), seq_b, med(sa0, NT), med(sa5, NT), seq_a);

    /* (b) INTERLEAVED ABBA: adjacent pairs, ratio per pair, median of ratios */
    enum { NP_PAIR = 15 };
    double rb[NP_PAIR], ra[NP_PAIR];
    for (int i = 0; i < NP_PAIR; i++) {
        unsigned a; uint64_t t0, t1, t2, t3;
        if (i % 2 == 0) {
            t0 = __rdtscp(&a); build_v0(); t1 = __rdtscp(&a); build_v5(); t2 = __rdtscp(&a);
            rb[i] = (double)(t1 - t0) / (double)(t2 - t1);
            t0 = __rdtscp(&a); apply_v0(); t1 = __rdtscp(&a); apply_v5(); t2 = __rdtscp(&a);
            ra[i] = (double)(t1 - t0) / (double)(t2 - t1); (void)t3;
        } else {
            t0 = __rdtscp(&a); build_v5(); t1 = __rdtscp(&a); build_v0(); t2 = __rdtscp(&a);
            rb[i] = (double)(t2 - t1) / (double)(t1 - t0);
            t0 = __rdtscp(&a); apply_v5(); t1 = __rdtscp(&a); apply_v0(); t2 = __rdtscp(&a);
            ra[i] = (double)(t2 - t1) / (double)(t1 - t0);
        }
    }
    double ib = med(rb, NP_PAIR), ia = med(ra, NP_PAIR);
    double rmin = rb[0], rmax = rb[0]; for (int i = 0; i < NP_PAIR; i++) { if (rb[i] < rmin) rmin = rb[i]; if (rb[i] > rmax) rmax = rb[i]; }
    double amin = ra[0], amax = ra[0]; for (int i = 0; i < NP_PAIR; i++) { if (ra[i] < amin) amin = ra[i]; if (ra[i] > amax) amax = ra[i]; }
    printf("INTERLEAVED median-of-pair-ratios: build %.2fx (pair range %.2f..%.2f) | apply %.2fx (pair range %.2f..%.2f)\n", ib, rmin, rmax, ia, amin, amax);
    printf("CLAIM (SS7.1, research bench): build 7.6x, apply 1.35x at R=64, bit-identical outputs\n");
    printf("VERDICT: bit-identity %s; build ratio interleaved %.2fx (%s); apply ratio interleaved %.2fx (%s)\n",
           bitident ? "CONFIRMED" : "REFUTED",
           ib, (ib > 5.0 && ib < 12.0) ? "claim survives interleaving" : "claim does not reproduce as stated",
           ia, (ia > 1.1 && ia < 1.7) ? "claim survives interleaving" : "claim does not reproduce as stated");
    return bitident ? 0 : 1;
}
