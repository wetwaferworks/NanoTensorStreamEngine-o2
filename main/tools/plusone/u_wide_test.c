/* u_wide_test.c - U12 verification and U16 format tests (Crew M, 2026-12-10).
 *
 * U12 already existed end to end in u_pack.h (see u12_test.c for its stream and
 * quantizer battery); this battery exercises the U12 stack through the container
 * and the admission gate (nt_pack_admit / nt_pack_verify_strict), measures its
 * empirical bpw, and cross-checks its fidelity on real Qwen3 tensors against the
 * fidelity crew's published figures. U16 is new in the same commit: aligned
 * little-endian 2-byte codes in up_put / up_get, admitted by up_open.
 *
 * Sections:
 *  1) Stream (U16): every code 0..65535 round-trips; the byte layout is exactly a
 *     little-endian uint16 array; unsupported widths (10) write nothing and read 0
 *     (the pre-U16 fall-through to the 6-bit stream is closed).
 *  2) Quantizer (U16): every level -32767..+32767 exact on a power-of-two scale;
 *     saturation lands on codes 1 and 65535; no input writes a code outside
 *     1..65535; zero row and underflow row store the zero code; short groups pad
 *     with the zero code; up_row_ok refuses NaN and Inf rows (the writers' gate).
 *  3) Requantization convergence (U12 and U16): quantize -> decode -> requantize
 *     is NOT an exact fixed point on the first pass (the stored f16 scale is
 *     re-derived from the decoded maximum, and when it rounds down the group
 *     maximum clamps), but the iteration converges: by the third pass the codes
 *     and scales are exactly stable. Asserted on gauss / uniform / sparse /
 *     outlier / near-zero data; first-pass movement is printed, not hidden.
 *  4) Near-zero (sigma 1e-5): U12 decodes to exactly zero (rel L2 1.000, every
 *     scale 0), reproducing the fidelity crew's published death; U16 measured
 *     alongside (same mechanism, coarser divisor: also dead).
 *  5) Container (U12 and U16): synthetic packs written with the writers' recipe
 *     pass up_open + up_deep_check, nt_pack_admit and nt_pack_verify_strict; a
 *     payload-flipped copy is refused; a code-0 payload is refused by
 *     up_check_tensor by name; hand-laid headers claiming bits 10 or 24 are
 *     refused by up_open, as is a bits-16 header with a wrong qmax; empirical
 *     bpw from the written packs (payload bits per weight).
 *  6) Fidelity cross-check (optional, needs the fidelity crew's data dir):
 *     Qwen3-1.7B k_proj and gate_proj bf16 extracts quantized at U12, U16 and
 *     UDEC16 (control). U12 and the UDEC16 control must match the published
 *     rel L2 figures within 1%. No grouped U16 figure was ever published (the
 *     format did not exist); the naive levels-ratio prediction (3.277x better
 *     than UDEC16) is REFUTED by measurement: U16's group scales (max/32767)
 *     land in the binary16 subnormal range at ordinary weight magnitudes, and
 *     when the stored scale rounds down the group maximum clamps at qmax,
 *     so one weight per affected group carries the scale's ~0.5% rounding
 *     error. U16 measures ~5x WORSE than UDEC16 on these tensors; the battery
 *     asserts that measured fact and prints the scale statistics behind it.
 *
 * usage: u_wide_test [pack-prefix] [fidelity-data-dir]
 *   pack-prefix: PREFIX.u12.nq2 / PREFIX.u16.nq2 (and -corrupt copies) are
 *   written and verified, as in u12_test. fidelity-data-dir: the directory
 *   holding qwen3_kproj.bf16 and qwen3_gateproj.bf16; section 6 is skipped
 *   when absent or unreadable.
 * Build: gcc -O2 -std=gnu11 -I. u_wide_test.c -o /tmp/u_wide_test -lm
 * Direction by JD. Implementation by Elfie (Muse Wonder), Crew M. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "u_dec.h"          /* u_pack.h plus the UDEC16 control quantizer */
#include "nt_pack_verify.h" /* the admission gate */

static int fails = 0;
#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); fails++; } } while (0)

static uint64_t lcg_s;
static float frand1(void) { lcg_s = lcg_s * 6364136223846793005ull + 1442695040888963407ull; return (float)((lcg_s >> 40) & 0xffffff) / 16777216.f; }
static float gauss1(void) { float u1 = frand1(); if (u1 < 1e-9f) u1 = 1e-9f; float u2 = frand1(); return sqrtf(-2.f * logf(u1)) * cosf(6.283185307179586f * u2); }

static double rel_l2(const float *w, const float *d, size_t n) {
    double e = 0, r = 0;
    for (size_t i = 0; i < n; i++) { double t = (double)d[i] - (double)w[i]; e += t * t; r += (double)w[i] * (double)w[i]; }
    return r > 0 ? sqrt(e / r) : (e > 0 ? 1.0 : 0.0);
}

/* ---- synthetic container pack at a given width (writers' recipe) ---- */
static uint64_t up_hdr_size(uint32_t n, const up_tensor *T) {
    uint64_t h = 4 + 4 * 3 + 8 * 2 + 4 + 8ull * n + 8 + 4 + 4 * 6 + 8;
    for (uint32_t i = 0; i < n; i++) h += 2 + strlen(T[i].name) + 4 * 3 + 8 * 4;
    return h;
}
static uint64_t up_al(uint64_t x) { return (x + UP_ALIGN - 1) & ~(uint64_t)(UP_ALIGN - 1); }

static int write_test_pack(const char *prefix, int bits, int corrupt, int hdr_bits_override, double *bpw_out) {
    char path[1024]; snprintf(path, sizeof path, "%s.u%d%s.nq2", prefix, bits, corrupt ? "-corrupt" : "");
    static const struct { const char *name; int rows, cols; } TS[2] = { { "test.alpha", 16, 256 }, { "test.beta", 8, 6656 } };
    up_tensor T[2]; uint8_t *cd[2]; uint16_t *sc[2]; const int GB = up_gbytes(bits);
    uint64_t tw = 0, tg = 0;
    for (int i = 0; i < 2; i++) {
        memset(&T[i], 0, sizeof T[i]); snprintf(T[i].name, sizeof T[i].name, "%s", TS[i].name);
        T[i].rows = (uint32_t)TS[i].rows; T[i].cols = (uint32_t)TS[i].cols; T[i].ngr = (uint32_t)((TS[i].cols + UP_G - 1) / UP_G);
        cd[i] = (uint8_t *)malloc((size_t)T[i].rows * T[i].ngr * (size_t)GB); sc[i] = (uint16_t *)malloc((size_t)T[i].rows * T[i].ngr * 2);
        float *w = (float *)malloc((size_t)TS[i].rows * TS[i].cols * 4);
        lcg_s = 0x9e3779b97f4a7c15ull ^ up_fnv(UP_FNV0, TS[i].name, strlen(T[i].name)) ^ (uint64_t)bits;
        for (int r = 0; r < TS[i].rows; r++) for (int k = 0; k < TS[i].cols; k++)
            w[(size_t)r * TS[i].cols + k] = (i == 0 && r == 2) ? 0.f : (frand1() - 0.5f) * (1.f + (r % 3) * 0.25f);
        for (int r = 0; r < TS[i].rows; r++)
            up_quant_row(w + (size_t)r * TS[i].cols, TS[i].cols, bits, cd[i] + (size_t)r * T[i].ngr * (size_t)GB, sc[i] + (size_t)r * T[i].ngr);
        free(w);
        tw += (uint64_t)T[i].rows * T[i].cols; tg += (uint64_t)T[i].rows * T[i].ngr;
    }
    uint64_t hdr = up_hdr_size(2, T), body = up_al(hdr), pos = body;
    for (int i = 0; i < 2; i++) {
        T[i].coff = pos; T[i].cbytes = (uint64_t)T[i].rows * T[i].ngr * (uint64_t)GB; pos = up_al(pos + T[i].cbytes);
        T[i].soff = pos; T[i].sbytes = (uint64_t)T[i].rows * T[i].ngr * 2; pos = up_al(pos + T[i].sbytes);
    }
    int hb = hdr_bits_override > 0 ? hdr_bits_override : bits;
    uint64_t gen = UP_FNV0; gen = up_fnv(gen, "NQ2U", 4); uint32_t bb = (uint32_t)hb, nn = 2; gen = up_fnv(gen, &bb, 4); gen = up_fnv(gen, &nn, 4);
    for (int i = 0; i < 2; i++) { gen = up_fnv(gen, T[i].name, strlen(T[i].name)); gen = up_fnv(gen, &T[i].rows, 4); gen = up_fnv(gen, &T[i].cols, 4); }
    for (int i = 0; i < 2; i++) { gen = up_fnv(gen, cd[i], (size_t)T[i].cbytes); gen = up_fnv(gen, sc[i], (size_t)T[i].sbytes); }
    if (corrupt) cd[0][100] ^= 0x40u;
    FILE *f = fopen(path, "wb"); if (!f) { printf("FAIL: cannot write %s\n", path); fails++; return -1; }
    uint32_t u32; uint64_t u64;
    fwrite("NQ2\0", 4, 1, f);
    u32 = 3; fwrite(&u32, 4, 1, f); u32 = UP_G; fwrite(&u32, 4, 1, f); u32 = 1u << hb; fwrite(&u32, 4, 1, f);
    fwrite(&tw, 8, 1, f); fwrite(&tg, 8, 1, f); u32 = 2; fwrite(&u32, 4, 1, f);
    for (int i = 0; i < 2; i++) { u64 = (uint64_t)T[i].rows * T[i].ngr; fwrite(&u64, 8, 1, f); }
    fwrite(&gen, 8, 1, f);
    u32 = UP_FLAG_UNIFORM; fwrite(&u32, 4, 1, f);
    u32 = (uint32_t)hb; fwrite(&u32, 4, 1, f); u32 = (uint32_t)up_qmax(hb); fwrite(&u32, 4, 1, f); u32 = (uint32_t)up_off(hb); fwrite(&u32, 4, 1, f);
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
    if (bpw_out) { /* payload bits per weight from the tensor table (codes + scales) */
        double bitsum = 0; for (int i = 0; i < 2; i++) bitsum += (double)(T[i].cbytes + T[i].sbytes) * 8.0;
        *bpw_out = bitsum / (double)tw;
    }
    return 0;
}

static void check_pack(const char *prefix, int bits, int corrupt) {
    char path[1024]; snprintf(path, sizeof path, "%s.u%d%s.nq2", prefix, bits, corrupt ? "-corrupt" : "");
    up_pack P; char why[512];
    if (up_open(&P, path, why, sizeof why)) { printf("FAIL: up_open %s: %s\n", path, why); fails++; return; }
    int bad = up_deep_check(&P, why, sizeof why);
    if (corrupt) {
        CHECK(bad != 0, "up_deep_check accepted the corrupt U%d pack %s", bits, path);
        char why2[512];
        int arc = nt_pack_admit(path, NT_FAM_UNIFORM, why2, sizeof why2);
        CHECK(arc != 0, "nt_pack_admit accepted the corrupt U%d pack %s", bits, path);
        if (bad) printf("container (U%d, corrupt): refused as required (%s); admission gate refuses too\n", bits, why);
    } else {
        CHECK(bad == 0, "up_deep_check %s: %s", path, why);
        char why2[512]; nt_strict_report rep;
        int arc = nt_pack_admit(path, NT_FAM_UNIFORM, why2, sizeof why2);
        CHECK(arc == 0, "nt_pack_admit %s: %s", path, why2);
        int src = nt_pack_verify_strict(path, NT_FAM_UNIFORM, &rep, why2, sizeof why2);
        CHECK(src == 0, "nt_pack_verify_strict %s: rc %d (%s)", path, src, why2);
        if (!bad && !arc && !src) printf("container (U%d): %s written, up_open + up_deep_check + nt_pack_admit + strict OK, generation %016llx\n", bits, path, (unsigned long long)P.gen);
    }
    free(P.t);
}

int main(int argc, char **argv) {
    /* ---- 1) stream (U16) ---- */
    { static uint8_t grp[256];
      int bad = 0;
      for (unsigned c = 0; c < 65536 && !bad; c++) {
          int k = (int)(c % UP_G); memset(grp, 0, sizeof grp);
          up_put(16, grp, k, c);
          if (up_get(16, grp, k) != c) bad = 1;
          uint16_t le = (uint16_t)c; uint8_t want[256]; memset(want, 0, sizeof want); memcpy(want + 2 * k, &le, 2);
          if (memcmp(grp, want, sizeof grp)) bad = 1;   /* the layout IS a little-endian uint16 array */
      }
      CHECK(bad == 0, "U16 stream: a code failed round-trip or the layout is not LE uint16");
      static uint8_t all[512 * 256]; memset(all, 0, sizeof all);
      for (unsigned c = 0; c < 65536; c++) up_put(16, all + (c / UP_G) * 256, (int)(c % UP_G), c);
      for (unsigned c = 0; c < 65536; c++) if (up_get(16, all + (c / UP_G) * 256, (int)(c % UP_G)) != c) { bad = 1; break; }
      CHECK(bad == 0, "U16 packed stream: a code failed round-trip");
      /* the closed fall-through: an unsupported width writes nothing and reads 0 */
      uint8_t g10[256]; memset(g10, 0, sizeof g10); up_put(10, g10, 3, 777u);
      int nz = 0; for (int i = 0; i < 256; i++) nz += g10[i] != 0;
      CHECK(nz == 0 && up_get(10, g10, 3) == 0, "width 10 must not reach the 6-bit stream (wrote %d nonzero bytes)", nz);
      printf("stream (U16): %s\n", fails ? "FAILURES (see above)" : "all 65536 codes round-trip as LE uint16; width 10 writes nothing"); }
    /* ---- 2) quantizer (U16) ---- */
    { const float SD = 0x1p-6f; const int GROUPS = 517, COLS = GROUPS * UP_G;
      float *w = (float *)malloc((size_t)COLS * 4), *d = (float *)malloc((size_t)COLS * 4);
      uint8_t *cd = (uint8_t *)malloc((size_t)GROUPS * 256); uint16_t *sc = (uint16_t *)malloc((size_t)GROUPS * 2);
      int lvl = -32767;
      for (int g = 0; g < GROUPS; g++) { w[g * UP_G] = 32767 * SD;
          for (int k = 1; k < UP_G; k++) { w[g * UP_G + k] = (lvl <= 32767 ? lvl : 0) * SD; if (lvl <= 32767) lvl++; } }
      up_quant_row(w, COLS, 16, cd, sc);
      up_decode_row(cd, sc, COLS, 16, d);
      int bad = 0; for (int i = 0; i < COLS; i++) if (d[i] != w[i]) bad++;
      CHECK(bad == 0, "U16 exact-level round-trip: %d of %d weights differ", bad, COLS);
      lvl = -32767; int badc = 0;
      for (int g = 0; g < GROUPS; g++) { if (up_get(16, cd + (size_t)g * 256, 0) != 65535u) badc++;
          for (int k = 1; k < UP_G; k++) { int want = lvl <= 32767 ? lvl + 32768 : 32768; if ((int)up_get(16, cd + (size_t)g * 256, k) != want) badc++; if (lvl <= 32767) lvl++; } }
      CHECK(badc == 0, "U16 exact-level codes: %d wrong", badc);
      printf("levels (U16): %s (all 65535 levels exact at scale 2^-6)\n", (bad || badc) ? "FAILURES" : "all pass");
      float big[UP_G]; uint8_t bc[256]; uint16_t bs[1];
      for (int k = 0; k < UP_G; k++) big[k] = 0.f; big[1] = 1e30f; big[2] = -1e30f;
      up_quant_row(big, UP_G, 16, bc, bs);
      CHECK(up_get(16, bc, 1) == 65535u, "U16 +1e30 saturates to 65535, got %u", up_get(16, bc, 1));
      CHECK(up_get(16, bc, 2) == 1u, "U16 -1e30 saturates to 1, got %u", up_get(16, bc, 2));
      { int out = 0; float rw[UP_G]; uint8_t rc[256]; uint16_t rs_[1];
        lcg_s = 0xdeadbeefcafe1234ull;
        for (int t = 0; t < 200 && !out; t++) { float mag = ldexpf(1.f, (int)(frand1() * 120) - 60);
            for (int k = 0; k < UP_G; k++) rw[k] = gauss1() * mag;
            up_quant_row(rw, UP_G, 16, rc, rs_);
            for (int k = 0; k < UP_G; k++) { unsigned c = up_get(16, rc, k); if (c < 1u || c > 65535u) out = 1; } }
        CHECK(out == 0, "U16 saturation sweep wrote a code outside 1..65535"); }
      float z[UP_G] = {0}; uint8_t zc[256]; uint16_t zs[1]; float zd[UP_G];
      up_quant_row(z, UP_G, 16, zc, zs); up_decode_row(zc, zs, UP_G, 16, zd);
      int zbad = zs[0] != up_f2h(1.f); for (int k = 0; k < UP_G; k++) if (up_get(16, zc, k) != 32768u || zd[k] != 0.f) zbad = 1;
      CHECK(!zbad, "U16 zero row: scale f16(1.0), zero codes, zero decode");
      float u[UP_G]; uint8_t uc[256]; uint16_t us[1]; float ud[UP_G];
      for (int k = 0; k < UP_G; k++) u[k] = 1e-12f;
      up_quant_row(u, UP_G, 16, uc, us); up_decode_row(uc, us, UP_G, 16, ud);
      int ubad = us[0] != 0; for (int k = 0; k < UP_G; k++) if (up_get(16, uc, k) != 32768u || ud[k] != 0.f) ubad = 1;
      CHECK(!ubad, "U16 underflow row: scale 0, zero codes, zero decode");
      float sh[300]; for (int k = 0; k < 300; k++) sh[k] = (k % 7 - 3) * SD * 100;
      uint8_t shc[3 * 256]; uint16_t shs[3]; up_quant_row(sh, 300, 16, shc, shs);
      int pbad = 0; for (int k = 44; k < UP_G; k++) if (up_get(16, shc + 2 * 256, k) != 32768u) pbad++;
      CHECK(pbad == 0, "U16 short group padding: %d pad codes not the zero code", pbad);
      float nw[4] = {1.f, NAN, 2.f, 3.f}; float iw[4] = {1.f, INFINITY, 2.f, 3.f};
      CHECK(up_row_ok(nw, 4) == 0 && up_row_ok(iw, 4) == 0 && up_row_ok(sh, 300) == 1, "U16 up_row_ok NaN/Inf handling");
      printf("quantizer (U16): %s\n", fails ? "FAILURES (see above)" : "saturation, zero row, underflow, padding, NaN/Inf gate all pass");
      free(w); free(d); free(cd); free(sc); }
    /* ---- 3) requantization convergence, and 4) near-zero death ---- */
    { const int ROWS = 64, COLS = 4096, NG = COLS / UP_G;
      float *w = (float *)malloc((size_t)ROWS * COLS * 4), *d = (float *)malloc((size_t)ROWS * COLS * 4);
      const int widths[2] = {12, 16};
      const char *dnames[5] = {"gauss", "uniform", "sparse90", "outlier", "nearzero"};
      for (int wi = 0; wi < 2; wi++) { int b = widths[wi], GB = up_gbytes(b);
          uint8_t *cp[4]; uint16_t *sp[4];
          for (int p = 0; p < 4; p++) { cp[p] = (uint8_t *)malloc((size_t)ROWS * NG * GB); sp[p] = (uint16_t *)malloc((size_t)ROWS * NG * 2); }
          for (int dist = 0; dist < 5; dist++) {
              lcg_s = 0x243f6a8885a308d3ull ^ (uint64_t)(b * 131 + dist);
              for (int i = 0; i < ROWS * COLS; i++) {
                  float v;
                  switch (dist) {
                      case 0: v = gauss1() * 0.05f; break;
                      case 1: v = (frand1() * 2.f - 1.f) * 0.09f; break;
                      case 2: v = frand1() < 0.9f ? 0.f : gauss1() * 0.05f; break;
                      case 3: v = gauss1(); if (frand1() < 0.001f) v = (frand1() < 0.5f ? -1.f : 1.f) * (50.f + frand1() * 100.f); break;
                      default: v = gauss1() * 1e-5f; break;
                  }
                  w[i] = v;
              }
              float *cur = w;
              double rl1 = 0;
              long diffs[3] = {0, 0, 0};
              for (int p = 0; p < 4; p++) {
                  for (int r = 0; r < ROWS; r++) {
                      up_quant_row(cur + (size_t)r * COLS, COLS, b, cp[p] + (size_t)r * NG * GB, sp[p] + (size_t)r * NG);
                      up_decode_row(cp[p] + (size_t)r * NG * GB, sp[p] + (size_t)r * NG, COLS, b, d + (size_t)r * COLS);
                  }
                  if (p == 0) rl1 = rel_l2(w, d, (size_t)ROWS * COLS);
                  if (p) { long dc = 0;
                      for (int g = 0; g < ROWS * NG; g++) for (int k = 0; k < UP_G; k++)
                          dc += up_get(b, cp[p] + (size_t)g * GB, k) != up_get(b, cp[p - 1] + (size_t)g * GB, k);
                      diffs[p - 1] = dc; }
                  cur = d;
              }
              int stable = memcmp(cp[2], cp[3], (size_t)ROWS * NG * GB) == 0 && memcmp(sp[2], sp[3], (size_t)ROWS * NG * 2) == 0;
              printf("convergence (U%d, %-8s): rel L2 %.6g; code diffs pass 1->2: %ld, 2->3: %ld, 3->4: %ld; %s\n",
                     b, dnames[dist], rl1, diffs[0], diffs[1], diffs[2], stable ? "exactly stable by pass 3" : "NOT STABLE by pass 3");
              CHECK(stable, "U%d %s: quantize-decode iteration not exactly stable by pass 3", b, dnames[dist]);
              if (dist == 4) {   /* near-zero: the published U12 death, and U16 measured */
                  int nz = 0; for (int g = 0; g < ROWS * NG; g++) nz += sp[0][g] == 0;
                  printf("near-zero (U%d): %d of %d group scales are 0; rel L2 %.6f\n", b, nz, ROWS * NG, rl1);
                  CHECK(rl1 == 1.0, "U%d near-zero: expected total scale-underflow death (rel L2 1.000), got %.6f", b, rl1);
                  CHECK(nz == ROWS * NG, "U%d near-zero: %d groups kept a nonzero scale", b, ROWS * NG - nz);
              }
          }
          for (int p = 0; p < 4; p++) { free(cp[p]); free(sp[p]); } }
      free(w); free(d); }
    /* ---- 5) container, admission, invalid widths, bpw ---- */
    if (argc > 1) {
        const int widths[2] = {12, 16};
        for (int wi = 0; wi < 2; wi++) { int b = widths[wi]; double bpw = 0;
            write_test_pack(argv[1], b, 0, 0, &bpw);
            write_test_pack(argv[1], b, 1, 0, NULL);
            check_pack(argv[1], b, 0);
            check_pack(argv[1], b, 1);
            double want = b + 0.125;
            printf("storage (U%d): measured payload %.4f bpw (codes %.3f + scales 0.125), expected %.3f\n", b, bpw, (double)b, want);
            CHECK(fabs(bpw - want) < 1e-9, "U%d empirical bpw %.6f != %.3f", b, bpw, want);
        }
        /* invalid widths must be refused by up_open, never silently accepted */
        const int badw[2] = {10, 24};
        for (int i = 0; i < 2; i++) {
            char pfx[1100]; snprintf(pfx, sizeof pfx, "%s-badw%d", argv[1], badw[i]);
            write_test_pack(pfx, 16, 0, badw[i], NULL);
            char path[1200]; snprintf(path, sizeof path, "%s.u16.nq2", pfx);
            up_pack P; char why[512];
            int rc = up_open(&P, path, why, sizeof why);
            CHECK(rc != 0, "up_open accepted a header claiming bits %d", badw[i]);
            if (rc) printf("invalid width %d: up_open refuses (%s)\n", badw[i], why);
            if (!rc) free(P.t);
            remove(path);
        }
        /* a bits-16 header with a wrong qmax must refuse too */
        { char pfx[1100]; snprintf(pfx, sizeof pfx, "%s-badq", argv[1]);
          write_test_pack(pfx, 16, 0, 0, NULL);
          char path[1200]; snprintf(path, sizeof path, "%s.u16.nq2", pfx);
          FILE *f = fopen(path, "r+b");
          /* header layout: magic 4 + ver/blk/ent 12 + totals 16 + n 4 + group table 16 + gen 8 + flags 4
           * = 64, then bits(4) qmax(4): qmax sits at offset 68. Corrupt it to U12's 2047. */
          uint32_t wrong = 2047; fseek(f, 68, SEEK_SET); fwrite(&wrong, 4, 1, f); fclose(f);
          up_pack P; char why[512];
          int rc = up_open(&P, path, why, sizeof why);
          CHECK(rc != 0, "up_open accepted a bits-16 header with qmax 2047");
          if (rc) printf("bad qmax: up_open refuses (%s)\n", why);
          if (!rc) free(P.t);
          remove(path); }
        /* code 0 in a payload is refused by up_check_tensor, by name, at both widths */
        for (int wi = 0; wi < 2; wi++) { int b = widths[wi], GB = up_gbytes(b);
            up_tensor T; memset(&T, 0, sizeof T); snprintf(T.name, sizeof T.name, "test.zero");
            T.rows = 1; T.cols = UP_G; T.ngr = 1; T.cbytes = (uint64_t)GB; T.sbytes = 2;
            uint8_t *zc = (uint8_t *)calloc((size_t)GB, 1); uint16_t zs[1] = { up_f2h(1.f) };
            char why[512];
            int rc = up_check_tensor(b, &T, zc, zs, why, sizeof why);
            CHECK(rc != 0 && strstr(why, "code 0") != NULL, "U%d code-0 payload not refused by name (rc %d, %s)", b, rc, why);
            if (rc) printf("code 0 (U%d): up_check_tensor refuses (%s)\n", b, why);
            free(zc); }
    } else printf("container: skipped (no pack prefix argument)\n");
    /* ---- 6) fidelity cross-check on the fidelity crew's Qwen3 extracts ---- */
    if (argc > 2) {
        static const struct { const char *file; double u12_pub, ud16_pub; } FX[2] = {
            { "qwen3_kproj.bf16", 4.335e-4, 9.499e-5 },
            { "qwen3_gateproj.bf16", 4.312e-4, 9.436e-5 }
        };
        const int ROWS = 1024, COLS = 2048, NG = COLS / UP_G, N = ROWS * COLS;
        float *w = (float *)malloc((size_t)N * 4), *d = (float *)malloc((size_t)N * 4);
        uint16_t *raw = (uint16_t *)malloc((size_t)N * 2);
        for (int fi = 0; fi < 2; fi++) {
            char path[1200]; snprintf(path, sizeof path, "%s/%s", argv[2], FX[fi].file);
            FILE *f = fopen(path, "rb");
            if (!f) { printf("fidelity: %s not readable, cross-check skipped for this tensor\n", path); continue; }
            size_t got = fread(raw, 2, (size_t)N, f); fclose(f);
            CHECK(got == (size_t)N, "fidelity %s: read %zu of %d values", FX[fi].file, got, N);
            if (got != (size_t)N) continue;
            for (int i = 0; i < N; i++) { uint32_t u = (uint32_t)raw[i] << 16; memcpy(w + i, &u, 4); }
            double meas[3]; const int ws[3] = {12, 16, -16};   /* -16 marks the UDEC16 control */
            double u16_relerr = 0; long u16_down = 0, u16_groups = 0;
            for (int wi = 0; wi < 3; wi++) {
                if (ws[wi] > 0) { int b = ws[wi], GB = up_gbytes(b);
                    uint8_t *cd = (uint8_t *)malloc((size_t)ROWS * NG * GB); uint16_t *sc = (uint16_t *)malloc((size_t)ROWS * NG * 2);
                    for (int r = 0; r < ROWS; r++) {
                        up_quant_row(w + (size_t)r * COLS, COLS, b, cd + (size_t)r * NG * GB, sc + (size_t)r * NG);
                        up_decode_row(cd + (size_t)r * NG * GB, sc + (size_t)r * NG, COLS, b, d + (size_t)r * COLS);
                    }
                    if (b == 16) {   /* scale statistics behind the U16 finding */
                        for (int r = 0; r < ROWS; r++) for (int g = 0; g < NG; g++) {
                            const float *s0 = w + (size_t)r * COLS + g * UP_G; float m = 0;
                            for (int k = 0; k < UP_G; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
                            if (!m) continue;
                            float s = m / 32767.f, sd = up_h2f(sc[(size_t)r * NG + g]);
                            u16_relerr += fabs((double)sd - s) / s; u16_down += sd < s; u16_groups++;
                        }
                    }
                    free(cd); free(sc);
                } else {
                    int GB = ud_gbytes(16);
                    uint8_t *cd = (uint8_t *)malloc((size_t)ROWS * NG * GB); uint16_t *sc = (uint16_t *)malloc((size_t)ROWS * NG * 2);
                    for (int r = 0; r < ROWS; r++) {
                        ud_quant_row(w + (size_t)r * COLS, COLS, 16, cd + (size_t)r * NG * GB, sc + (size_t)r * NG);
                        ud_decode_row(cd + (size_t)r * NG * GB, sc + (size_t)r * NG, COLS, 16, d + (size_t)r * COLS);
                    }
                    free(cd); free(sc);
                }
                meas[wi] = rel_l2(w, d, (size_t)N);
            }
            double dev12 = fabs(meas[0] - FX[fi].u12_pub) / FX[fi].u12_pub;
            double devD = fabs(meas[2] - FX[fi].ud16_pub) / FX[fi].ud16_pub;
            printf("fidelity (%s): U12 %.6g (published %.6g, dev %.3f%%), UDEC16 %.6g (published %.6g, dev %.3f%%), U16 %.6g (%.2fx WORSE than UDEC16; naive levels-ratio prediction was %.6g)\n",
                   FX[fi].file, meas[0], FX[fi].u12_pub, dev12 * 100, meas[2], FX[fi].ud16_pub, devD * 100, meas[1], meas[1] / meas[2], FX[fi].ud16_pub / (65535.0 / 19999.0));
            printf("fidelity (%s): U16 group scales: mean |sd/s - 1| %.4g over %ld groups, %ld (%.1f%%) stored below the ideal scale (group maximum clamps at qmax in those)\n",
                   FX[fi].file, u16_groups ? u16_relerr / (double)u16_groups : 0.0, u16_groups, u16_down, u16_groups ? 100.0 * (double)u16_down / (double)u16_groups : 0.0);
            CHECK(dev12 < 0.01, "U12 %s deviates %.3f%% from the published figure", FX[fi].file, dev12 * 100);
            CHECK(devD < 0.01, "UDEC16 control %s deviates %.3f%% from the published figure (harness mismatch?)", FX[fi].file, devD * 100);
            CHECK(meas[1] > 3.0 * FX[fi].ud16_pub, "U16 %s: expected the measured subnormal-scale penalty (>3x UDEC16's %.6g), got %.6g", FX[fi].file, FX[fi].ud16_pub, meas[1]);
            CHECK(meas[1] < 2e-3, "U16 %s: rel L2 %.6g outside the measured band", FX[fi].file, meas[1]);
        }
        free(w); free(d); free(raw);
    } else printf("fidelity: skipped (no data dir argument)\n");
    printf("u_wide_test: %s\n", fails ? "FAILURES" : "all pass");
    return fails ? 1 : 0;
}
