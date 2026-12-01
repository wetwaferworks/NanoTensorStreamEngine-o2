/* u_conv_test.c - unit tests for u_conv.h (the U4 / U6 / U8 conversion candidates) and u_crt.h (the exact residue
 * reference). Synthetic data only; no model files.
 * Checks:
 *   1. every option off writes exactly the bytes of u_pack.h's up_quant_row (random rows, short groups, zero groups,
 *      scales that underflow f16, subnormal weights);
 *   2. every pool member decodes through up_decode_row unchanged, and its error is never above the baseline's, group by group;
 *   3. a group sitting on a lattice no finer than absmax / qmax packs with zero error once the lattice member is on;
 *   4. code 0 (level -(qmax + 1)) appears only with neg, and neg is refused at U8;
 *   5. the converted tensor hashes the same at 1, 2, 4, 8 and 12 threads;
 *   6. the CRT reference equals an independent 128-bit integer sum wherever that sum fits, and rounds correctly.
 *   7. the clip bound: search clips at most 1 weight per group (its largest), by at most 1/4 step, and only for >= 10% gain.
 * Build: gcc -O2 -std=gnu11 -o u_conv_test u_conv_test.c -lm -pthread   (the plus-one build makes it)
 * Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "u_conv.h"
#include "u_crt.h"
#include "pk_thr.h"
static int fails = 0, checks = 0, crt_cmp = 0;
#define CHECK(c, ...) do { checks++; if (!(c)) { fails++; if (fails < 30) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)
static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static double unif(void) { return (rnd() >> 11) * (1.0 / 9007199254740992.0); }
static float gauss(void) { double u = unif() + 1e-12, v = unif(); return (float)(sqrt(-2 * log(u)) * cos(6.283185307179586 * v)); }
static float bf16(float x) { uint32_t u; memcpy(&u, &x, 4); uint32_t r = 0x7fffu + ((u >> 16) & 1u); u = (u + r) & 0xffff0000u; memcpy(&x, &u, 4); return x; }
/* a row like trained weights: gaussian, per-group scale spread, a few outliers, optionally a coarse lattice */
static void make_row(float *w, int cols, int kind) {
    for (int k = 0; k < cols; k++) {
        float s = kind == 3 ? 1e-9f : 0.02f * (float)(1 + (k / 128) % 5);
        float v = gauss() * s; if ((rnd() & 255) == 0) v *= 6.f;
        if (kind == 1) { uint32_t u; v = bf16(v); memcpy(&u, &v, 4); u &= 0xfff80000u; memcpy(&v, &u, 4); }   /* low 3 mantissa bits zero */
        if (kind == 2 && (k / 128) == 1) v = 0.f;                                                              /* an all-zero group */
        w[k] = bf16(v);
    }
}
static double grp_sse(const float *w, const float *d, int n) { double e = 0; for (int k = 0; k < n; k++) { double x = (double)w[k] - d[k]; e += x * x; } return e; }

typedef struct { const uc_opts *o; const float *w; int R, C, NG; uint8_t *cd; uint16_t *sc; } tj;
static void tjob(void *p, long lo, long hi) { tj *J = p; int GB = up_gbytes(J->o->bits);
    for (long r = lo; r < hi; r++) uc_quant_row(J->o, J->w + (size_t)r * J->C, J->C, J->cd + (size_t)r * J->NG * GB, J->sc + (size_t)r * J->NG, NULL); }

int main(void) {
    const int colsv[4] = {128, 300, 1000, 15680 % 1000 + 64};
    const int bitsv[3] = {4, 6, 8};
    char why[256];
    /* 0. the vectorisable rounding equals clamp(rintf) everywhere, ties and huge values included */
    { long bad = 0; for (long i = 0; i < 4000000; i++) { float x; uint32_t u = (uint32_t)rnd(); memcpy(&x, &u, 4); if (!isfinite(x)) continue; if (i & 1) x = (float)((int)(rnd() % 600) - 300) * 0.5f;
        for (int lim = 0; lim < 3; lim++) { float hi = (float)up_qmax(4 + 2 * lim), lo = -hi - (float)(i & 2 ? 1 : 0); float r = rintf(x); r = r > hi ? hi : r; r = r < lo ? lo : r; if (uc_rclamp(x, lo, hi) != r) bad++; } }
      CHECK(bad == 0, "uc_rclamp differs from clamp(rintf) %ld times", bad); }
    /* 1. off = up_quant_row, byte for byte */
    for (int bi = 0; bi < 3; bi++) for (int ci = 0; ci < 4; ci++) for (int kind = 0; kind < 4; kind++) {
        int b = bitsv[bi], C = colsv[ci], NG = (C + 127) / 128, GB = up_gbytes(b); float *w = malloc(C * 4); make_row(w, C, kind);
        uint8_t *c1 = malloc(NG * GB), *c2 = malloc(NG * GB); uint16_t *s1 = malloc(NG * 2), *s2 = malloc(NG * 2);
        uc_opts o; uc_defaults(&o, b); up_quant_row(w, C, b, c1, s1); uc_quant_row(&o, w, C, c2, s2, NULL);
        CHECK(!memcmp(c1, c2, NG * GB) && !memcmp(s1, s2, NG * 2), "options off differ from up_quant_row at U%d cols %d kind %d", b, C, kind);
        /* 2. every member: decodes with up_decode_row, never worse than baseline per group */
        const char *rec[] = {"search", "lattice", "search+lattice", "neg", "search+lattice+neg", "noclip", "noclip+lattice"};
        float *d1 = malloc(C * 4), *d2 = malloc(C * 4); up_decode_row(c1, s1, C, b, d1);
        for (int r = 0; r < 7; r++) {
            if (uc_parse(&o, b, rec[r], why, sizeof why)) { CHECK(b == 8 && strstr(rec[r], "neg"), "parse %s at U%d: %s", rec[r], b, why); continue; }
            uc_stats st = {0}; uc_quant_row(&o, w, C, c2, s2, &st); up_decode_row(c2, s2, C, b, d2);
            for (int g = 0; g < NG; g++) { int n = g * 128 + 128 <= C ? 128 : C - g * 128; double eb = grp_sse(w + g * 128, d1 + g * 128, n), ec = grp_sse(w + g * 128, d2 + g * 128, n);
                CHECK(ec <= eb, "%s U%d cols %d kind %d group %d: %.9g > baseline %.9g", rec[r], b, C, kind, g, ec, eb); }
            double es = grp_sse(w, d2, C); CHECK(fabs(es - st.sse) <= 1e-9 * (es + 1e-30) + 1e-300, "%s U%d: reported sse %.12g, decoded %.12g", rec[r], b, st.sse, es);
            if (!strncmp(rec[r], "noclip", 6)) for (int g = 0; g < NG; g++) { int n = g * 128 + 128 <= C ? 128 : C - g * 128; float sd = up_h2f(s2[g]); for (int k = 0; k < n; k++) CHECK(fabsf(w[g * 128 + k] - d2[g * 128 + k]) <= 0.5f * sd * 1.0001f || !(sd > 0.f), "noclip clipped a weight at U%d", b); }
            int has0 = 0; for (int g = 0; g < NG; g++) for (int k = 0; k < 128; k++) if (up_get(b, c2 + g * GB, k) == 0u) has0 = 1;
            CHECK(o.neg || !has0, "%s U%d wrote code 0 without neg", rec[r], b);
            /* padding of a short last group stays the zero level */
            if (C % 128) { int n = C % 128; for (int k = n; k < 128; k++) CHECK(up_get(b, c2 + (NG - 1) * GB, k) == (unsigned)up_off(b), "%s U%d: padding code changed", rec[r], b); }
        }
        free(w); free(c1); free(c2); free(s1); free(s2); free(d1); free(d2);
    }
    /* 3. lattice: values k * 2^-9 with |k| <= qmax pack exactly at every width when the lattice member is on */
    for (int bi = 0; bi < 3; bi++) {
        int b = bitsv[bi], qm = up_qmax(b); float w[128]; for (int k = 0; k < 128; k++) w[k] = (float)((int)(rnd() % (2 * qm + 1)) - qm) * ldexpf(1.f, -9);
        w[5] = (float)qm * ldexpf(1.f, -9) * 0.75f; w[5] = rintf(w[5] * 512.f) / 512.f;  /* the max is not on the absmax grid */
        w[7] = (float)(qm - 1) * ldexpf(1.f, -9);
        uint8_t c[128]; uint16_t s[1]; float d[128]; uc_opts o; uc_parse(&o, b, "lattice", why, sizeof why); uc_stats st = {0};
        uc_quant_row(&o, w, 128, c, s, &st); up_decode_row(c, s, 128, b, d);
        CHECK(grp_sse(w, d, 128) == 0.0, "lattice group not exact at U%d (sse %.3g, scale %g)", b, grp_sse(w, d, 128), up_h2f(s[0]));
    }
    /* 4. neg refused at U8, uses code 0 at U4 when the negative side is the larger one */
    { uc_opts o; CHECK(uc_parse(&o, 8, "neg", why, sizeof why) != 0, "neg accepted at U8");
      float w[128]; for (int k = 0; k < 128; k++) w[k] = bf16(0.01f * (float)(k % 7) - 0.03f); w[3] = -0.08f; w[4] = 0.07f;
      uint8_t c[64]; uint16_t s[1]; uc_parse(&o, 4, "neg", why, sizeof why); uc_stats st = {0}; uc_quant_row(&o, w, 128, c, s, &st);
      CHECK(st.neg_groups == 1, "neg at U4 did not use level -8 (groups %llu)", (unsigned long long)st.neg_groups); }
    /* 5. thread-count identity on a synthetic tensor */
    { int R = 97, C = 1000, NG = (C + 127) / 128; float *w = malloc((size_t)R * C * 4); for (int r = 0; r < R; r++) make_row(w + (size_t)r * C, C, r % 3);
      for (int bi = 0; bi < 3; bi++) { int b = bitsv[bi], GB = up_gbytes(b); uc_opts o; uc_parse(&o, b, b == 8 ? "search+lattice" : "search+lattice+neg", why, sizeof why);
        uint64_t h1 = 0; const int tv[5] = {1, 2, 4, 8, 12};
        for (int t = 0; t < 5; t++) { uint8_t *cd = malloc((size_t)R * NG * GB); uint16_t *sc = malloc((size_t)R * NG * 2); tj J = {&o, w, R, C, NG, cd, sc}; pk_parallel(tv[t], R, tjob, &J);
            uint64_t h = up_fnv(up_fnv(UP_FNV0, cd, (size_t)R * NG * GB), sc, (size_t)R * NG * 2); if (t == 0) h1 = h; CHECK(h == h1, "U%d hash differs at %d threads", b, tv[t]); free(cd); free(sc); }
        printf("U%d %s hash %016llx at 1, 2, 4, 8 and 12 threads\n", b, b == 8 ? "search+lattice" : "search+lattice+neg", (unsigned long long)h1); }
      free(w); }
    /* 7. the clip bound: in every group search clips at most 1 weight (the largest), by at most 1/4 step beyond its end
     *    level, and only when that lowers the group's error by at least 10% against the best scale that clips
     *    nothing (which is exactly what the noclip recipe picks) */
    { const char *pr[3][2] = {{"search", "noclip"}, {"search+lattice", "noclip+lattice"}, {"search+lattice+neg", "noclip+lattice+neg"}};
      long gclip = 0, gall = 0, wclip = 0; float mxs = 0.f;
      for (int bi = 0; bi < 3; bi++) for (int ci = 0; ci < 4; ci++) for (int kind = 0; kind < 3; kind++) for (int rep = 0; rep < 4; rep++) for (int pi = 0; pi < 3; pi++) {
          int b = bitsv[bi], C = colsv[ci], NG = (C + 127) / 128, GB = up_gbytes(b), qm = up_qmax(b); if (pi == 2 && b == 8) continue;
          float *w = malloc(C * 4), *ds = malloc(C * 4), *dn = malloc(C * 4); make_row(w, C, kind);
          if (rep == 3) for (int g = 0; g < NG; g++) { int k = g * 128 + (int)(rnd() % 64); if (k < C) w[k] = bf16(w[k] * 3.f); }   /* one strong outlier per group */
          uint8_t *cs = malloc(NG * GB), *cn = malloc(NG * GB); uint16_t *ss = malloc(NG * 2), *sn = malloc(NG * 2); uc_opts os, on; uc_stats st = {0};
          uc_parse(&os, b, pr[pi][0], why, sizeof why); uc_parse(&on, b, pr[pi][1], why, sizeof why);
          CHECK(os.clip_max_count == 1 && os.clip_max_steps == 0.25f && os.clip_min_gain == 0.10f && on.clip_max_count == 0, "clip bound defaults");
          uc_quant_row(&os, w, C, cs, ss, &st); uc_quant_row(&on, w, C, cn, sn, NULL); up_decode_row(cs, ss, C, b, ds); up_decode_row(cn, sn, C, b, dn);
          long gc = 0;
          for (int g = 0; g < NG; g++) {
              int n = g * 128 + 128 <= C ? 128 : C - g * 128; float sd = up_h2f(ss[g]); double es = grp_sse(w + g * 128, ds + g * 128, n), en = grp_sse(w + g * 128, dn + g * 128, n);
              int c = 0; float mx = 0.f;
              if (sd > 0.f) for (int k = 0; k < n; k++) { float x = fabsf(w[g * 128 + k] - ds[g * 128 + k]) / sd; if (x > 0.5f * 1.0001f) { c++; if (x - 0.5f > mx) mx = x - 0.5f; } }
              CHECK(c <= os.clip_max_count, "%s U%d: %d weights clipped in a group (bound %d)", pr[pi][0], b, c, os.clip_max_count);
              CHECK(mx <= os.clip_max_steps + 1e-3f, "%s U%d: a weight clipped by %.4f steps (bound %.2f)", pr[pi][0], b, mx, os.clip_max_steps);
              CHECK(es == en || es <= (1.0 - os.clip_min_gain) * en * (1 + 1e-12), "%s U%d group %d: clipped for %.4f%% (needs %.0f%%)", pr[pi][0], b, g, 100.0 * (1 - es / en), 100.0 * os.clip_min_gain);
              if (c) { int kp = 0, kn = 0; for (int k = 0; k < n; k++) { if (w[g * 128 + k] > w[g * 128 + kp]) kp = k; if (w[g * 128 + k] < w[g * 128 + kn]) kn = k; }
                  float xp = fabsf(w[g * 128 + kp] - ds[g * 128 + kp]) / sd, xn = fabsf(w[g * 128 + kn] - ds[g * 128 + kn]) / sd;
                  CHECK(xp > 0.5f * 1.0001f || xn > 0.5f * 1.0001f, "%s U%d: clipped a weight that is not the group's largest on its side", pr[pi][0], b); }
              if (c) { gc++; wclip += c; if (mx > mxs) mxs = mx; } gall++;
              (void)qm;
          }
          CHECK((uint64_t)gc == st.clip_groups, "%s U%d: clip_groups %llu, decoded %ld", pr[pi][0], b, (unsigned long long)st.clip_groups, gc);
          CHECK(st.clip_steps_max <= os.clip_max_steps, "%s U%d: reported clip %.4f over the bound", pr[pi][0], b, st.clip_steps_max);
          gclip += gc; free(w); free(ds); free(dn); free(cs); free(cn); free(ss); free(sn);
      }
      CHECK(gclip > 0, "the clip bound was never exercised");
      printf("clip bound: %ld of %ld groups clipped (%ld weights), largest clip %.3f steps (bound: 1 per group, 1/4 step, 10%% gain)\n", gclip, gall, wclip, mxs); }
    /* 6. CRT exact reference */
    { int bad = 0;
      for (int it = 0; it < 3000; it++) {
        int b = bitsv[it % 3], n = 1 + (int)(rnd() % 400), NG = (n + 127) / 128, GB = up_gbytes(b), spread = it % 2 ? 6 : 30;
        float *w = malloc(n * 4), *x = malloc(n * 4); make_row(w, n, it % 3);
        for (int k = 0; k < n; k++) x[k] = ldexpf(gauss(), (int)(rnd() % (unsigned)spread) - spread / 2);
        uint8_t *cd = calloc(NG, GB); uint16_t *sc = malloc(NG * 2); up_quant_row(w, n, b, cd, sc);
        ucrt_val v; if (ucrt_dot(cd, sc, n, b, x, &v)) { bad++; free(w); free(x); free(cd); free(sc); continue; }
        /* independent: same terms as 128-bit integers on a common exponent (fits for small spreads) */
        if (spread == 6) { __int128 S = 0; int e0 = 1 << 30, ok = 1;
            for (int pass = 0; pass < 2 && ok; pass++)
            for (int g = 0; g < NG && ok; g++) { float sd = up_h2f(sc[g]); if (!(sd > 0.f)) continue;
                for (int k = g * 128; k < n && k < g * 128 + 128; k++) { int q = (int)up_get(b, cd + g * GB, k - g * 128) - up_off(b); if (!q || x[k] == 0.f) continue;
                    int es, ex; double ms = frexp(sd, &es), mx = frexp(x[k], &ex); int e = (es - 11) + (ex - 24);
                    if (pass == 0) { if (e < e0) e0 = e; continue; }
                    long long Si = (long long)ldexp(ms, 11), Xi = (long long)ldexp(mx, 24); int sh = e - e0; if (sh > 75) { ok = 0; break; }
                    S += (__int128)Si * Xi * q * ((__int128)1 << sh); } }
            if (ok && e0 < (1 << 29)) { double ref = ldexp((double)S, e0);
                crt_cmp++; CHECK(ref == v.d, "CRT %.17g vs int128 %.17g (n %d U%d)", v.d, ref, n, b); }
        }
        free(w); free(x); free(cd); free(sc);
      }
      CHECK(bad == 0, "CRT refused %d cases", bad);
      /* rounding: a sum that is exactly halfway between two doubles must round to even */
      { uint8_t cd[128] = {0}; uint16_t sc[1] = {up_f2h(1.f)}; float x[2] = {1.f, ldexpf(1.f, -53)}; up_put(8, cd, 0, 128 + 1); up_put(8, cd, 1, 128 + 1); for (int k = 2; k < 128; k++) up_put(8, cd, k, 128);
        float xx[128] = {0}; xx[0] = x[0]; xx[1] = x[1]; ucrt_val v; ucrt_dot(cd, sc, 128, 8, xx, &v); CHECK(v.d == 1.0 && v.exact_is_tie, "tie case: got %.17g tie %d", v.d, v.exact_is_tie); }
    }
    printf("CRT compared against 128-bit integer sums: %d cases\n", crt_cmp);
    printf("u_conv_test: %d checks, %d failed\n", checks, fails);
    return fails ? 1 : 0;
}
