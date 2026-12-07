/* u12_test.c - U12 (uniform 12-bit) tests (2026-12-07).
 * 1) Stream: every code 0 .. 4095 round-trips through up_put / up_get at 12 bits, and the byte
 *    layout agrees with UDEC12's stream (ud_get) on the same bytes.
 * 2) Quantizer: every level -2047 .. +2047 round-trips exactly on a power-of-two group scale;
 *    saturation lands on codes 1 and 4095 (never 0, never above 4095), and the absmax recipe
 *    never writes the neg-only level -2048; an all-zero row carries the zero code everywhere
 *    and decodes to zero, an underflow row stores scale 0; a short last group pads with the
 *    zero code; up_row_ok refuses a NaN row. Fidelity on a seeded gaussian row: U12's relative
 *    L2 is printed next to UDEC12's on the same row and must not exceed it.
 * 3) Container: a synthetic U12 pack written by this test is reopened with up_open and fully
 *    verified with up_deep_check (payload legality + the NQ2U generation hash); a copy with
 *    one payload byte flipped must be refused by up_deep_check.
 * usage: u12_test [pack-prefix]
 *   pack-prefix: when given, PREFIX.u12.nq2 (and a corrupt copy, PREFIX.u12-corrupt.nq2) are
 *   written and verified. The Makefile check passes a prefix inside its scratch dir.
 * Build: gcc -O2 -std=gnu11 -I. u12_test.c -o /tmp/u12_test -lm
 * Direction by JD. Implementation by Elfie (Muse Wonder). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "u_dec.h"   /* u_pack.h plus ud_get, for the stream cross-check */

static int fails = 0;
#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); fails++; } } while (0)

static uint64_t lcg_s;
static float frand1(void) { lcg_s = lcg_s * 6364136223846793005ull + 1442695040888963407ull; return (float)((lcg_s >> 40) & 0xffffff) / 16777216.f; }
static float gauss1(void) { float u1 = frand1(); if (u1 < 1e-9f) u1 = 1e-9f; float u2 = frand1(); return sqrtf(-2.f * logf(u1)) * cosf(6.283185307179586f * u2); }

/* ---- synthetic container pack: two tensors, one with an all-zero row ---- */
static uint64_t up_hdr_size(uint32_t n, const up_tensor *T) {
    uint64_t h = 4 + 4 * 3 + 8 * 2 + 4 + 8ull * n + 8 + 4 + 4 * 6 + 8;
    for (uint32_t i = 0; i < n; i++) h += 2 + strlen(T[i].name) + 4 * 3 + 8 * 4;
    return h;
}
static uint64_t up_al(uint64_t x) { return (x + UP_ALIGN - 1) & ~(uint64_t)(UP_ALIGN - 1); }
static int write_test_pack(const char *prefix, int corrupt) {
    char path[1024]; snprintf(path, sizeof path, "%s.u12%s.nq2", prefix, corrupt ? "-corrupt" : "");
    static const struct { const char *name; int rows, cols; } TS[2] = { { "test.alpha", 16, 256 }, { "test.beta", 8, 6656 } };
    up_tensor T[2]; uint8_t *cd[2]; uint16_t *sc[2]; const int GB = 192;
    uint64_t tw = 0, tg = 0;
    for (int i = 0; i < 2; i++) {
        memset(&T[i], 0, sizeof T[i]); snprintf(T[i].name, sizeof T[i].name, "%s", TS[i].name);
        T[i].rows = (uint32_t)TS[i].rows; T[i].cols = (uint32_t)TS[i].cols; T[i].ngr = (uint32_t)((TS[i].cols + UP_G - 1) / UP_G);
        cd[i] = (uint8_t *)malloc((size_t)T[i].rows * T[i].ngr * (size_t)GB); sc[i] = (uint16_t *)malloc((size_t)T[i].rows * T[i].ngr * 2);
        float *w = (float *)malloc((size_t)TS[i].rows * TS[i].cols * 4);
        lcg_s = 0x9e3779b97f4a7c15ull ^ up_fnv(UP_FNV0, TS[i].name, strlen(T[i].name));
        for (int r = 0; r < TS[i].rows; r++) for (int k = 0; k < TS[i].cols; k++)
            w[(size_t)r * TS[i].cols + k] = (i == 0 && r == 2) ? 0.f : (frand1() - 0.5f) * (1.f + (r % 3) * 0.25f);
        for (int r = 0; r < TS[i].rows; r++)
            up_quant_row(w + (size_t)r * TS[i].cols, TS[i].cols, 12, cd[i] + (size_t)r * T[i].ngr * (size_t)GB, sc[i] + (size_t)r * T[i].ngr);
        free(w);
        tw += (uint64_t)T[i].rows * T[i].cols; tg += (uint64_t)T[i].rows * T[i].ngr;
    }
    uint64_t hdr = up_hdr_size(2, T), body = up_al(hdr), pos = body;
    for (int i = 0; i < 2; i++) {
        T[i].coff = pos; T[i].cbytes = (uint64_t)T[i].rows * T[i].ngr * (uint64_t)GB; pos = up_al(pos + T[i].cbytes);
        T[i].soff = pos; T[i].sbytes = (uint64_t)T[i].rows * T[i].ngr * 2; pos = up_al(pos + T[i].sbytes);
    }
    /* the writers' generation recipe (nq2_uconv.c): FNV0, tag, bits, count, table, payloads.
     * For the corrupt copy the hash is computed over the CLEAN payloads, so the flipped byte
     * is exactly the tamper the deep check must catch. */
    uint64_t gen = UP_FNV0; gen = up_fnv(gen, "NQ2U", 4); uint32_t bb = 12, nn = 2; gen = up_fnv(gen, &bb, 4); gen = up_fnv(gen, &nn, 4);
    for (int i = 0; i < 2; i++) { gen = up_fnv(gen, T[i].name, strlen(T[i].name)); gen = up_fnv(gen, &T[i].rows, 4); gen = up_fnv(gen, &T[i].cols, 4); }
    for (int i = 0; i < 2; i++) { gen = up_fnv(gen, cd[i], (size_t)T[i].cbytes); gen = up_fnv(gen, sc[i], (size_t)T[i].sbytes); }
    if (corrupt) cd[0][100] ^= 0x40u;   /* the file carries the tampered payload under the clean hash */
    FILE *f = fopen(path, "wb"); if (!f) { printf("FAIL: cannot write %s\n", path); fails++; return -1; }
    uint32_t u32; uint64_t u64;
    fwrite("NQ2\0", 4, 1, f);
    u32 = 3; fwrite(&u32, 4, 1, f); u32 = UP_G; fwrite(&u32, 4, 1, f); u32 = 4096; fwrite(&u32, 4, 1, f);
    fwrite(&tw, 8, 1, f); fwrite(&tg, 8, 1, f); u32 = 2; fwrite(&u32, 4, 1, f);
    for (int i = 0; i < 2; i++) { u64 = (uint64_t)T[i].rows * T[i].ngr; fwrite(&u64, 8, 1, f); }
    fwrite(&gen, 8, 1, f);
    u32 = UP_FLAG_UNIFORM; fwrite(&u32, 4, 1, f);
    u32 = 12; fwrite(&u32, 4, 1, f); u32 = 2047; fwrite(&u32, 4, 1, f); u32 = 2048; fwrite(&u32, 4, 1, f);
    u32 = 1; fwrite(&u32, 4, 1, f); u32 = UP_ALIGN; fwrite(&u32, 4, 1, f); u32 = 0; fwrite(&u32, 4, 1, f);
    fwrite(&body, 8, 1, f);
    for (int i = 0; i < 2; i++) {
        uint16_t L = (uint16_t)strlen(T[i].name); fwrite(&L, 2, 1, f); fwrite(T[i].name, L, 1, f);
        fwrite(&T[i].rows, 4, 1, f); fwrite(&T[i].cols, 4, 1, f); fwrite(&T[i].ngr, 4, 1, f);
        fwrite(&T[i].coff, 8, 1, f); fwrite(&T[i].cbytes, 8, 1, f); fwrite(&T[i].soff, 8, 1, f); fwrite(&T[i].sbytes, 8, 1, f);
    }
    static const uint8_t Z[256] = { 0 };
    uint64_t at = hdr;
    for (int i = 0; i < 2; i++) {
        while (at < T[i].coff) { uint64_t chunk = T[i].coff - at < 256 ? T[i].coff - at : 256; fwrite(Z, 1, (size_t)chunk, f); at += chunk; }
        fwrite(cd[i], 1, (size_t)T[i].cbytes, f); at += T[i].cbytes;
        while (at < T[i].soff) { uint64_t chunk = T[i].soff - at < 256 ? T[i].soff - at : 256; fwrite(Z, 1, (size_t)chunk, f); at += chunk; }
        fwrite(sc[i], 1, (size_t)T[i].sbytes, f); at += T[i].sbytes;
        free(cd[i]); free(sc[i]);
    }
    fclose(f);
    up_pack P; char why[512];
    if (up_open(&P, path, why, sizeof why)) { printf("FAIL: up_open %s: %s\n", path, why); fails++; return -1; }
    int bad = up_deep_check(&P, why, sizeof why);
    if (corrupt) {
        CHECK(bad != 0, "up_deep_check accepted the corrupt pack %s", path);
        if (bad) printf("container (U12, corrupt): %s refused as required (%s)\n", path, why);
    } else {
        CHECK(bad == 0, "up_deep_check %s: %s", path, why);
        if (!bad) printf("container (U12): %s written, up_open + up_deep_check OK, generation %016llx\n", path, (unsigned long long)P.gen);
    }
    free(P.t); return 0;
}

int main(int argc, char **argv) {
    /* ---- 1) stream: every code round-trips; layout agrees with UDEC12's ---- */
    { static uint8_t grp[192];
      for (unsigned c = 0; c < 4096; c++) {
          int k = (int)(c % UP_G); memset(grp, 0, sizeof grp);
          up_put(12, grp, k, c);
          if (up_get(12, grp, k) != c) { printf("FAIL U12 stream round-trip c=%u\n", c); fails++; }
          if (ud_get(12, grp, k) != c) { printf("FAIL U12 stream disagrees with UDEC12 layout c=%u\n", c); fails++; }
      }
      /* all 4096 codes packed back to back across 32 groups */
      static uint8_t all[32 * 192]; memset(all, 0, sizeof all);
      for (unsigned c = 0; c < 4096; c++) up_put(12, all + (c / UP_G) * 192, (int)(c % UP_G), c);
      for (unsigned c = 0; c < 4096; c++) if (up_get(12, all + (c / UP_G) * 192, (int)(c % UP_G)) != c) { printf("FAIL U12 packed stream c=%u\n", c); fails++; break; }
      printf("stream (U12): %s\n", fails ? "FAILURES" : "all 4096 codes round-trip, layout = UDEC12 stream"); }
    /* ---- 2) quantizer: every level exact on a power-of-two scale ---- */
    { const float SD = 0x1p-6f; const int GROUPS = 33, COLS = GROUPS * UP_G;
      float *w = (float *)malloc((size_t)COLS * 4), *d = (float *)malloc((size_t)COLS * 4);
      uint8_t *cd = (uint8_t *)malloc((size_t)GROUPS * 192); uint16_t *sc = (uint16_t *)malloc((size_t)GROUPS * 2);
      int lvl = -2047;
      for (int g = 0; g < GROUPS; g++) { w[g * UP_G] = 2047 * SD;   /* the group max pins the scale at SD */
          for (int k = 1; k < UP_G; k++) { w[g * UP_G + k] = (lvl <= 2047 ? lvl : 0) * SD; if (lvl <= 2047) lvl++; } }
      up_quant_row(w, COLS, 12, cd, sc);
      up_decode_row(cd, sc, COLS, 12, d);
      int bad = 0; for (int i = 0; i < COLS; i++) if (d[i] != w[i]) bad++;
      CHECK(bad == 0, "U12 exact-level round-trip: %d of %d weights differ", bad, COLS);
      lvl = -2047; int badc = 0;
      for (int g = 0; g < GROUPS; g++) { if (up_get(12, cd + (size_t)g * 192, 0) != 4095u) badc++;
          for (int k = 1; k < UP_G; k++) { int want = lvl <= 2047 ? lvl + 2048 : 2048; if ((int)up_get(12, cd + (size_t)g * 192, k) != want) badc++; if (lvl <= 2047) lvl++; } }
      CHECK(badc == 0, "U12 exact-level codes: %d wrong", badc);
      printf("levels (U12): %s (all 4095 levels exact at scale 2^-6)\n", (bad || badc) ? "FAILURES" : "all pass");
      /* saturation, group A: huge outliers set the scale; their own codes clamp to the ends */
      float big[UP_G]; uint8_t bc[192]; uint16_t bs[1];
      for (int k = 0; k < UP_G; k++) big[k] = 0.f; big[1] = 1e30f; big[2] = -1e30f;
      up_quant_row(big, UP_G, 12, bc, bs);
      CHECK(up_get(12, bc, 1) == 4095u, "U12 +1e30 saturates to 4095, got %u", up_get(12, bc, 1));
      CHECK(up_get(12, bc, 2) == 1u, "U12 -1e30 saturates to 1, got %u", up_get(12, bc, 2));
      /* saturation, group B: both extreme levels in one group on the exact scale: the codes
       * are exactly 4095 and 1. (The neg-only level -2048 is never written under absmax; that
       * is the sweep below, since a -2048-step weight would itself set the group scale.) */
      for (int k = 0; k < UP_G; k++) big[k] = 0.f; big[0] = 2047 * SD; big[1] = -2047 * SD;
      up_quant_row(big, UP_G, 12, bc, bs);
      CHECK(up_get(12, bc, 0) == 4095u && up_get(12, bc, 1) == 1u, "U12 extreme levels: codes %u and %u, want 4095 and 1", up_get(12, bc, 0), up_get(12, bc, 1));
      /* saturation, property sweep: no input magnitude ever writes a code outside 1 .. 4095 */
      { int out = 0; float rw[UP_G]; uint8_t rc[192]; uint16_t rs_[1];
        for (int t = 0; t < 200 && !out; t++) { float mag = ldexpf(1.f, (int)(frand1() * 120) - 60);
            for (int k = 0; k < UP_G; k++) rw[k] = gauss1() * mag;
            up_quant_row(rw, UP_G, 12, rc, rs_);
            for (int k = 0; k < UP_G; k++) { unsigned c = up_get(12, rc, k); if (c < 1u || c > 4095u) out = 1; } }
        CHECK(out == 0, "U12 saturation sweep wrote a code outside 1..4095"); }
      /* zero row: the recipe stores scale f16(1.0) (m == 0 takes s = 1), the zero code
       * everywhere, and the decode is exactly zero */
      float z[UP_G] = {0}; uint8_t zc[192]; uint16_t zs[1]; float zd[UP_G];
      up_quant_row(z, UP_G, 12, zc, zs); up_decode_row(zc, zs, UP_G, 12, zd);
      int zbad = zs[0] != up_f2h(1.f); for (int k = 0; k < UP_G; k++) if (up_get(12, zc, k) != 2048u || zd[k] != 0.f) zbad = 1;
      CHECK(!zbad, "U12 zero row: scale f16(1.0), zero codes, zero decode");
      /* underflow row: weights so small the f16 scale underflows to zero; the guard stores
       * scale 0 with the zero code everywhere (never a division by it) */
      float u[UP_G]; uint8_t uc[192]; uint16_t us[1]; float ud[UP_G];
      for (int k = 0; k < UP_G; k++) u[k] = 1e-12f;
      up_quant_row(u, UP_G, 12, uc, us); up_decode_row(uc, us, UP_G, 12, ud);
      int ubad = us[0] != 0; for (int k = 0; k < UP_G; k++) if (up_get(12, uc, k) != 2048u || ud[k] != 0.f) ubad = 1;
      CHECK(!ubad, "U12 underflow row: scale 0, zero codes, zero decode");
      /* short group padding */
      float sh[300]; for (int k = 0; k < 300; k++) sh[k] = (k % 7 - 3) * SD * 100;
      uint8_t shc[3 * 192]; uint16_t shs[3]; up_quant_row(sh, 300, 12, shc, shs);
      int pbad = 0; for (int k = 44; k < UP_G; k++) if (up_get(12, shc + 2 * 192, k) != 2048u) pbad++;
      CHECK(pbad == 0, "U12 short group padding: %d pad codes not the zero code", pbad);
      /* NaN refusal */
      float nw[4] = {1.f, NAN, 2.f, 3.f};
      CHECK(up_row_ok(nw, 4) == 0 && up_row_ok(sh, 300) == 1, "U12 up_row_ok NaN handling");
      printf("quantizer (U12): %s\n", fails ? "FAILURES (see above)" : "saturation, zero row, padding, NaN all pass");
      free(w); free(d); free(cd); free(sc); }
    /* ---- 2b) fidelity relation on a seeded gaussian row ---- */
    { const int COLS = 4096; float *w = (float *)malloc((size_t)COLS * 4), *d = (float *)malloc((size_t)COLS * 4);
      uint8_t *cd = (uint8_t *)malloc((size_t)(COLS / UP_G) * 192); uint16_t *sc = (uint16_t *)malloc((size_t)(COLS / UP_G) * 2);
      lcg_s = 0x243f6a8885a308d3ull;
      for (int k = 0; k < COLS; k++) w[k] = gauss1() * 0.05f;
      up_quant_row(w, COLS, 12, cd, sc); up_decode_row(cd, sc, COLS, 12, d);
      double e12 = 0, ref = 0; for (int k = 0; k < COLS; k++) { double t = (double)d[k] - w[k]; e12 += t * t; ref += (double)w[k] * w[k]; }
      udec12_quant_row(w, COLS, cd, sc); udec12_decode_row(cd, sc, COLS, d);
      double eD = 0; for (int k = 0; k < COLS; k++) { double t = (double)d[k] - w[k]; eD += t * t; }
      double r12 = sqrt(e12 / ref), rD = sqrt(eD / ref);
      printf("fidelity (one seeded row): U12 rel L2 %.6f, UDEC12 rel L2 %.6f\n", r12, rD);
      CHECK(r12 <= rD, "U12 fidelity worse than UDEC12 on the same row (%.6f > %.6f)", r12, rD);
      CHECK(r12 < 0.001, "U12 fidelity out of class (%.6f)", r12);
      free(w); free(d); free(cd); free(sc); }
    /* ---- 3) container ---- */
    if (argc > 1) { write_test_pack(argv[1], 0); write_test_pack(argv[1], 1); }
    else printf("container: skipped (no pack prefix argument)\n");
    printf("u12_test: %s\n", fails ? "FAILURES" : "all pass");
    return fails ? 1 : 0;
}
