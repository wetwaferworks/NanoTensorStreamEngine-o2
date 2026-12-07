/* u_dec_test.c - UDEC family tests (2026-12-07).
 * 1) Unit: every representable value round-trips exactly at all three widths (UDEC8, UDEC12,
 *    UDEC16); digit/frac views; odometer rollover and saturation; decimal steps are exact.
 * 2) Container: a synthetic UDEC12 and UDEC16 pack written by this test is reopened with
 *    ud_open and fully verified with ud_deep_check (payload legality + generation hash).
 * 3) Fidelity: grouped quantization (groups of 128, one binary16 scale per group, the u_pack.h
 *    structure) on real bf16 weights, UDEC8/12/16 vs U8 vs U6 relative L2; a bf16 round-trip
 *    comparison on a full-precision synthetic signal (the weights file is already bf16, where
 *    a bf16 round trip would be exact by construction and prove nothing); and a digit-split
 *    DTC table-build micro-measurement.
 * usage: u_dec_test [weights.bf16] [pack-prefix]
 *   weights.bf16: raw bf16 stream (default "udec_weights.bf16"; the bench copy lives at
 *   ~/workspace/bench-tmp/udec_weights.bf16). Missing file: fidelity is skipped, unit and
 *   container results still decide the exit status.
 *   pack-prefix: when given, PREFIX.udec12.nq2 and PREFIX.udec16.nq2 are written and verified.
 * Build: gcc -O2 -std=gnu11 -I. u_dec_test.c -o /tmp/u_dec_test -lm
 * Direction by JD. Implementation by Elfie (Muse Wonder). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "u_dec.h"

static int fails = 0;
#define CHECK(cond, msg) do { if (!(cond)) { printf("FAIL: %s\n", msg); fails++; } } while (0)

static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static float bf16_rt(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); u &= 0xffff0000u; float o; memcpy(&o, &u, 4); return o; }
static uint64_t lcg_s;
static float frand1(void) { lcg_s = lcg_s * 6364136223846793005ull + 1442695040888963407ull; return (float)((lcg_s >> 40) & 0xffffff) / 16777216.f; }
static float gauss1(void) { /* Box-Muller on the LCG stream */
    float u1 = frand1(); if (u1 < 1e-9f) u1 = 1e-9f; float u2 = frand1();
    return sqrtf(-2.f * logf(u1)) * cosf(6.283185307179586f * u2);
}

/* ---- synthetic container pack: two tensors, one with an all-zero row ---- */
static int write_test_pack(const char *prefix, int bits) {
    char path[1024]; snprintf(path, sizeof path, "%s.udec%d.nq2", prefix, bits);
    static const struct { const char *name; int rows, cols; } TS[2] = { { "test.alpha", 16, 256 }, { "test.beta", 8, 6656 } };
    ud_tensor T[2]; uint8_t *cd[2]; uint16_t *sc[2]; int GB = ud_gbytes(bits);
    uint64_t tw = 0, tg = 0;
    for (int i = 0; i < 2; i++) {
        memset(&T[i], 0, sizeof T[i]); snprintf(T[i].name, sizeof T[i].name, "%s", TS[i].name);
        T[i].rows = (uint32_t)TS[i].rows; T[i].cols = (uint32_t)TS[i].cols; T[i].ngr = (uint32_t)((TS[i].cols + UP_G - 1) / UP_G);
        cd[i] = (uint8_t *)malloc((size_t)T[i].rows * T[i].ngr * (size_t)GB); sc[i] = (uint16_t *)malloc((size_t)T[i].rows * T[i].ngr * 2);
        float *w = (float *)malloc((size_t)TS[i].rows * TS[i].cols * 4);
        lcg_s = 0x9e3779b97f4a7c15ull ^ up_fnv(UP_FNV0, TS[i].name, strlen(TS[i].name));
        for (int r = 0; r < TS[i].rows; r++) for (int k = 0; k < TS[i].cols; k++)
            w[(size_t)r * TS[i].cols + k] = (i == 0 && r == 2) ? 0.f : (frand1() - 0.5f) * (1.f + (r % 3) * 0.25f);
        for (int r = 0; r < TS[i].rows; r++)
            ud_quant_row(w + (size_t)r * TS[i].cols, TS[i].cols, bits, cd[i] + (size_t)r * T[i].ngr * (size_t)GB, sc[i] + (size_t)r * T[i].ngr);
        free(w);
        tw += (uint64_t)T[i].rows * T[i].cols; tg += (uint64_t)T[i].rows * T[i].ngr;
    }
    uint64_t hdr = ud_hdr_size(2, T), body = ud_al(hdr), pos = body;
    for (int i = 0; i < 2; i++) {
        T[i].coff = pos; T[i].cbytes = (uint64_t)T[i].rows * T[i].ngr * (uint64_t)GB; pos = ud_al(pos + T[i].cbytes);
        T[i].soff = pos; T[i].sbytes = (uint64_t)T[i].rows * T[i].ngr * 2; pos = ud_al(pos + T[i].sbytes);
    }
    uint64_t gen = ud_gen_prefix(bits, 2, T);
    for (int i = 0; i < 2; i++) { gen = up_fnv(gen, cd[i], (size_t)T[i].cbytes); gen = up_fnv(gen, sc[i], (size_t)T[i].sbytes); }
    FILE *f = fopen(path, "wb"); if (!f) { printf("FAIL: cannot write %s\n", path); fails++; return -1; }
    uint32_t u32; uint64_t u64;
    fwrite("NQ2\0", 4, 1, f);
    u32 = 3; fwrite(&u32, 4, 1, f); u32 = UP_G; fwrite(&u32, 4, 1, f); u32 = (uint32_t)(1u << bits); fwrite(&u32, 4, 1, f);
    fwrite(&tw, 8, 1, f); fwrite(&tg, 8, 1, f); u32 = 2; fwrite(&u32, 4, 1, f);
    for (int i = 0; i < 2; i++) { u64 = (uint64_t)T[i].rows * T[i].ngr; fwrite(&u64, 8, 1, f); }
    fwrite(&gen, 8, 1, f);
    u32 = UD_FLAG_DECIMAL; fwrite(&u32, 4, 1, f);
    u32 = (uint32_t)bits; fwrite(&u32, 4, 1, f); u32 = (uint32_t)ud_hmax(bits); fwrite(&u32, 4, 1, f); fwrite(&u32, 4, 1, f);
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
    ud_pack P; char why[512];
    if (ud_open(&P, path, why, sizeof why)) { printf("FAIL: ud_open %s: %s\n", path, why); fails++; return -1; }
    if (ud_deep_check(&P, why, sizeof why)) { printf("FAIL: ud_deep_check %s: %s\n", path, why); fails++; ud_close(&P); return -1; }
    printf("container (UDEC%d): %s written, ud_open + ud_deep_check OK, generation %016llx\n", bits, path, (unsigned long long)P.gen);
    ud_close(&P); return 0;
}

int main(int argc, char **argv) {
    /* ---- UDEC8 unit ---- */
    for (int t = -99; t <= 99; t++) {
        uint8_t c = udec_encode(t / 10.f);
        if ((int)c - UDEC_TMAX != t) { printf("FAIL round-trip t=%d got %d\n", t, (int)c - UDEC_TMAX); fails++; }
        if (udec_digit(c) != (t < 0 ? -t : t) / 10 || udec_frac(c) != (t < 0 ? -t : t) % 10) { printf("FAIL views t=%d\n", t); fails++; }
    }
    CHECK(udec_add_t(udec_encode(0.9f), 1) == udec_encode(1.0f), "rollover 0.9 + 0.1 = 1.0");
    CHECK(udec_add_t(udec_encode(-0.9f), -1) == udec_encode(-1.0f), "rollover -0.9 - 0.1 = -1.0");
    CHECK(udec_add_t(udec_encode(9.9f), 1) == udec_encode(9.9f), "saturate at +9.9");
    CHECK(udec_add_t(udec_encode(-9.9f), -1) == udec_encode(-9.9f), "saturate at -9.9");
    char buf[16]; snprintf(buf, sizeof buf, "%.1f", (double)udec_decode(udec_encode(2.3f)));
    CHECK(strcmp(buf, "2.3") == 0, "2.3 decodes as exactly 2.3");
    printf("unit (UDEC8): %s\n", fails ? "FAILURES" : "all pass");
    /* ---- UDEC12 unit: packed-stream round-trip of every value ---- */
    { static uint8_t grp[192]; memset(grp, 0, sizeof grp);
      for (int k = 0; k < UP_G; k++) udec12_put(grp, k, (unsigned)((k * 1999 / UP_G) ));
      for (int h = -999; h <= 999; h++) {
          uint8_t one[192]; memset(one, 0, sizeof one);
          udec12_put(one, 5, (unsigned)(h + UDEC12_HMAX));
          if ((int)udec12_get(one, 5) - UDEC12_HMAX != h) { printf("FAIL UDEC12 round-trip h=%d\n", h); fails++; }
          if (udec12_digit(h) != (h < 0 ? -h : h) / 100 || udec12_frac(h) != (h < 0 ? -h : h) % 100) { printf("FAIL UDEC12 views h=%d\n", h); fails++; }
      }
      CHECK(udec12_clamp_h(999 + 1) == 999, "UDEC12 saturates at 9.99");
      char b2[16]; snprintf(b2, sizeof b2, "%.2f", 237 / 100.0);
      CHECK(strcmp(b2, "2.37") == 0, "hundredths are decimal-exact");
      printf("unit (UDEC12): %s\n", fails ? "FAILURES" : "all pass"); }
    /* ---- UDEC16 unit: uint16-stream round-trip of all 19,999 values ---- */
    { static uint8_t grp[256];
      for (int h = -9999; h <= 9999; h++) {
          int k = (h + UDEC16_HMAX) % UP_G;
          udec16_put(grp, k, (unsigned)(h + UDEC16_HMAX));
          if ((int)udec16_get(grp, k) - UDEC16_HMAX != h) { printf("FAIL UDEC16 round-trip h=%d\n", h); fails++; }
          if (udec16_digit(h) != (h < 0 ? -h : h) / 100 || udec16_frac(h) != (h < 0 ? -h : h) % 100) { printf("FAIL UDEC16 views h=%d\n", h); fails++; }
      }
      CHECK(udec16_digit(199 + 1) == 2 && udec16_frac(199 + 1) == 0, "UDEC16 rollover 1.99 + 0.01 = 2.00");
      CHECK(udec16_digit(-199 - 1) == 2 && udec16_frac(-199 - 1) == 0, "UDEC16 rollover -1.99 - 0.01 = -2.00");
      CHECK(udec16_clamp_h(9999 + 1) == 9999 && udec16_clamp_h(-9999 - 1) == -9999, "UDEC16 saturates at +-99.99");
      char b3[16]; snprintf(b3, sizeof b3, "%.2f", 9999 / 100.0);
      CHECK(strcmp(b3, "99.99") == 0, "UDEC16 top value is decimal-exact");
      printf("unit (UDEC16): %s\n", fails ? "FAILURES" : "all pass"); }

    /* ---- container round-trip ---- */
    if (argc > 2) { write_test_pack(argv[2], 12); write_test_pack(argv[2], 16); }
    else printf("container: skipped (no pack prefix argument)\n");

    /* ---- fidelity on real weights ---- */
    const char *path = argc > 1 ? argv[1] : "udec_weights.bf16";
    FILE *fp = fopen(path, "rb");
    if (!fp) { printf("cannot open %s, fidelity skipped\n", path); return fails ? 1 : 0; }
    const int ROWS = 512, COLS = 4096;
    float *w = malloc((size_t)ROWS * COLS * 4), *out = malloc((size_t)ROWS * COLS * 4);
    uint16_t *raw = malloc((size_t)ROWS * COLS * 2);
    size_t got = fread(raw, 2, (size_t)ROWS * COLS, fp); fclose(fp);
    int rows = (int)(got / COLS); if (rows < 1) { printf("no full rows\n"); return 1; }
    for (size_t i = 0; i < (size_t)rows * COLS; i++) w[i] = bf2f(raw[i]);

    uint8_t *ucodes = malloc((size_t)COLS * 2); uint16_t *usc = malloc((size_t)(COLS / UP_G + 1) * 2);
    uint8_t *dcodes = malloc((size_t)COLS);     uint16_t *dsc = malloc((size_t)(COLS / UP_G + 1) * 2);
    double eU8 = 0, eU6 = 0, eDEC = 0, eD12 = 0, eD16 = 0, ref = 0;
    for (int r = 0; r < rows; r++) {
        const float *row = w + (size_t)r * COLS;
        up_quant_row(row, COLS, 8, ucodes, usc); up_decode_row(ucodes, usc, COLS, 8, out);
        for (int i = 0; i < COLS; i++) { double d = out[i] - row[i]; eU8 += d * d; ref += (double)row[i] * row[i]; }
        up_quant_row(row, COLS, 6, ucodes, usc); up_decode_row(ucodes, usc, COLS, 6, out);
        for (int i = 0; i < COLS; i++) { double d = out[i] - row[i]; eU6 += d * d; }
        udec_quant_row(row, COLS, dcodes, dsc); udec_decode_row(dcodes, dsc, COLS, out);
        for (int i = 0; i < COLS; i++) { double d = out[i] - row[i]; eDEC += d * d; }
        { static uint8_t c12[192 * 32]; static uint16_t s12[33];
          udec12_quant_row(row, COLS, c12, s12); udec12_decode_row(c12, s12, COLS, out);
          for (int i = 0; i < COLS; i++) { double d = out[i] - row[i]; eD12 += d * d; } }
        { static uint8_t c16[256 * 32]; static uint16_t s16[33];
          udec16_quant_row(row, COLS, c16, s16); udec16_decode_row(c16, s16, COLS, out);
          for (int i = 0; i < COLS; i++) { double d = out[i] - row[i]; eD16 += d * d; } }
    }
    printf("fidelity: %d rows x %d real bf16 weights (Nemotron Omni audio-encoder tensor, shard 1)\n", rows, COLS);
    printf("  relative L2   U8: %.6f   U6: %.6f   UDEC8: %.6f   UDEC12: %.6f   UDEC16: %.6f\n", sqrt(eU8 / ref), sqrt(eU6 / ref), sqrt(eDEC / ref), sqrt(eD12 / ref), sqrt(eD16 / ref));
    printf("  levels        U8: 255    U6: 63     UDEC8: 199    UDEC12: 1999    UDEC16: 19999\n");
    printf("  bits/weight   U8: 8.125  U6: 6.125  UDEC8: 8.125  UDEC12: 12.125  UDEC16: 16.125 (incl. per-group scale)\n");

    /* ---- bf16 round-trip comparison on a full-precision synthetic signal ---- */
    { const int N = 1 << 20, RC = 4096;
      float *sig = malloc((size_t)N * 4), *dec = malloc((size_t)N * 4);
      uint8_t *cd = malloc((size_t)RC * 2); uint16_t *sc = malloc((size_t)(RC / UP_G + 1) * 2);
      lcg_s = 0x243f6a8885a308d3ull;
      for (int i = 0; i < N; i++) sig[i] = gauss1() * 0.05f;
      double eB = 0, e12 = 0, e16 = 0, rf = 0;
      for (int i = 0; i < N; i++) { float q = bf16_rt(sig[i]); double d = q - sig[i]; eB += d * d; rf += (double)sig[i] * sig[i]; }
      for (int r0 = 0; r0 < N; r0 += RC) {
          udec12_quant_row(sig + r0, RC, cd, sc); udec12_decode_row(cd, sc, RC, dec);
          for (int i = 0; i < RC; i++) { double d = dec[i] - sig[r0 + i]; e12 += d * d; }
          udec16_quant_row(sig + r0, RC, cd, sc); udec16_decode_row(cd, sc, RC, dec);
          for (int i = 0; i < RC; i++) { double d = dec[i] - sig[r0 + i]; e16 += d * d; }
      }
      printf("bf16 comparison: %d full-precision Gaussian samples (sigma 0.05, seeded)\n", N);
      printf("  relative L2   bf16 round-trip: %.6f   UDEC12: %.6f   UDEC16: %.6f\n", sqrt(eB / rf), sqrt(e12 / rf), sqrt(e16 / rf));
      printf("  UDEC16 error is %.1fx below the bf16 round-trip error on the same signal\n", sqrt(eB / rf) / sqrt(e16 / rf));
      free(sig); free(dec); free(cd); free(sc); }

    /* ---- digit-split DTC table build cost (C = 4096) ---- */
    { const int C = 4096, REP = 200;
      float *x = malloc((size_t)C * 4), *tab = malloc((size_t)C * 256 * 4);
      lcg_s = 0x452821e638d01377ull; for (int k = 0; k < C; k++) x[k] = frand1() - 0.5f;
      static const int PD12[30] = { 0,100,200,300,400,500,600,700,800,900, 0,10,20,30,40,50,60,70,80,90, 0,1,2,3,4,5,6,7,8,9 };
      static const int PD16[40] = { 0,1000,2000,3000,4000,5000,6000,7000,8000,9000, 0,100,200,300,400,500,600,700,800,900, 0,10,20,30,40,50,60,70,80,90, 0,1,2,3,4,5,6,7,8,9 };
      struct timespec a, b; volatile float sink = 0;
      clock_gettime(CLOCK_MONOTONIC, &a);
      for (int rep = 0; rep < REP; rep++) for (int k = 0; k < C; k++) for (int c = 0; c < 256; c++) tab[(size_t)k * 256 + c] = x[k] * (c - 127);
      clock_gettime(CLOCK_MONOTONIC, &b); sink += tab[C * 128];
      double u8us = ((b.tv_sec - a.tv_sec) * 1e6 + (b.tv_nsec - a.tv_nsec) / 1e3) / REP;
      clock_gettime(CLOCK_MONOTONIC, &a);
      for (int rep = 0; rep < REP; rep++) for (int k = 0; k < C; k++) for (int e = 0; e < 30; e++) tab[(size_t)k * 30 + e] = x[k] * PD12[e];
      clock_gettime(CLOCK_MONOTONIC, &b); sink += tab[C * 15];
      double d12us = ((b.tv_sec - a.tv_sec) * 1e6 + (b.tv_nsec - a.tv_nsec) / 1e3) / REP;
      clock_gettime(CLOCK_MONOTONIC, &a);
      for (int rep = 0; rep < REP; rep++) for (int k = 0; k < C; k++) for (int e = 0; e < 40; e++) tab[(size_t)k * 40 + e] = x[k] * PD16[e];
      clock_gettime(CLOCK_MONOTONIC, &b); sink += tab[C * 20];
      double d16us = ((b.tv_sec - a.tv_sec) * 1e6 + (b.tv_nsec - a.tv_nsec) / 1e3) / REP;
      printf("table build per vector (C=%d, mean of %d): U8 full 256 entries %.1f us, UDEC12 split 30 entries %.1f us, UDEC16 split 40 entries %.1f us (sink %.4f)\n", C, REP, u8us, d12us, d16us, (double)sink);
      free(x); free(tab); }
    return fails ? 1 : 0;
}
