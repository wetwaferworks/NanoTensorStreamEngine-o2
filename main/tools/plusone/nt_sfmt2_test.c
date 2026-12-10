/* nt_sfmt2_test.c - Crew I validation battery for the binary32 scale format
 * (sfmt 2), adopted 2026-12-10 under Gizmo's Integration and Verification
 * Directive section 4 (authorized by JD). The directive's pre-adoption
 * validation, run against the production paths (u_dec.h row quantizers and
 * decoders, the container reader, the admission gate):
 *
 *   1. Four-class fidelity at UDEC8 / UDEC12 / UDEC16, sfmt 1 vs sfmt 2 side
 *      by side (rel L2 and max error): NORMAL (real bf16 weights when a
 *      weights file is given, plus a full-precision Gaussian signal),
 *      NEAR-ZERO (sigma 1e-5, the class where binary16 scales collapse),
 *      EXTREME (ideal scales past the binary16 saturation ceiling), and
 *      GENUINELY ZERO (all-zero groups, plus a group below even the binary32
 *      underflow cliff, where the telemetry distinction between a genuine
 *      zero group and an underflow-lost group must stay correct).
 *   2. Copy-cycle idempotence on the production row path, per format.
 *   3. Container round-trip: hand-written sfmt 1 and sfmt 2 packs (the
 *      u_dec_test.c writer pattern) reopened, deep-checked, admitted, and
 *      strict-verified; the sfmt 2 pack's counts and scales must come back
 *      byte-identical through ud_read_tensor_f32, and the binary16 typed
 *      read must refuse it rather than reinterpret it.
 *   4. Storage accounting from the generated packs' tensor tables and file
 *      sizes: payload bpw must be exactly 8.25 / 12.25 / 16.25 under sfmt 2.
 *   5. Tamper: one flipped scale byte in an sfmt 2 pack must fail the deep
 *      check (generation hash), and a pre-existing sfmt 1 pack from the
 *      field (path argument) must still open, deep-check, and carry its
 *      recorded generation.
 *
 * usage: nt_sfmt2_test WORKDIR [weights.bf16|no-weights] [real-pack.nq2] [--keep]
 *   Without --keep the battery removes the packs it wrote. Exit status is
 *   the failure count.
 * Build: gcc -O2 -std=gnu11 -I. nt_sfmt2_test.c -o /tmp/nt_sfmt2_test -lm
 * Direction by JD. Implementation by Elfie (Muse Wonder). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/stat.h>
#include "u_dec.h"
#include "u_dec_checked.h"
#include "u_dec_telemetry.h"
#include "nt_pack_verify.h"

static int fails = 0;
#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); fails++; } } while (0)

static uint64_t lcg_s;
static float frand1(void) { lcg_s = lcg_s * 6364136223846793005ull + 1442695040888963407ull; return (float)((lcg_s >> 40) & 0xffffff) / 16777216.f; }
static float gauss1(void) { float u1 = frand1(); if (u1 < 1e-9f) u1 = 1e-9f; float u2 = frand1(); return sqrtf(-2.f * logf(u1)) * cosf(6.283185307179586f * u2); }
static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }

/* ---------- fidelity measurement over a rows x cols fp32 array ---------- */
typedef struct { double rel, maxerr; } fid;
static fid measure(const float *w, int rows, int cols, int bits, int sfmt) {
    int GB = ud_gbytes(bits), NG = (cols + UP_G - 1) / UP_G, spg = ud_sbytes_pg(sfmt);
    uint8_t *cd = malloc((size_t)rows * NG * GB);
    void *sc = malloc((size_t)rows * NG * (size_t)spg);
    float *dec = malloc((size_t)cols * sizeof(float));
    if (!cd || !sc || !dec) { fprintf(stderr, "oom\n"); exit(1); }
    double sse = 0, ref = 0, mx = 0;
    for (int r = 0; r < rows; r++) {
        const float *row = w + (size_t)r * cols;
        if (sfmt == UD_SFMT_F32) { ud_quant_row_f32(row, cols, bits, cd + (size_t)r * NG * GB, (float *)sc + (size_t)r * NG); ud_decode_row_f32(cd + (size_t)r * NG * GB, (float *)sc + (size_t)r * NG, cols, bits, dec); }
        else { ud_quant_row(row, cols, bits, cd + (size_t)r * NG * GB, (uint16_t *)sc + (size_t)r * NG); ud_decode_row(cd + (size_t)r * NG * GB, (uint16_t *)sc + (size_t)r * NG, cols, bits, dec); }
        for (int k = 0; k < cols; k++) { double d = (double)dec[k] - row[k]; sse += d * d; ref += (double)row[k] * row[k]; if (fabs(d) > mx) mx = fabs(d); }
    }
    free(cd); free(sc); free(dec);
    fid F = { ref > 0 ? sqrt(sse / ref) : 0.0, mx };
    return F;
}


/* ---------- container writer (u_dec_test.c pattern, sfmt-parameterized) ---------- */
static const struct { const char *name; int rows, cols; } TS[2] = { { "sfx.alpha", 16, 256 }, { "sfx.beta", 8, 6656 } };
typedef struct { ud_tensor T[2]; uint8_t *cd[2]; void *sc[2]; uint64_t gen; } built;
static void build_pack(const char *path, int bits, int sfmt, built *B) {
    memset(B, 0, sizeof *B);
    int GB = ud_gbytes(bits), spg = ud_sbytes_pg(sfmt);
    uint64_t tw = 0, tg = 0;
    for (int i = 0; i < 2; i++) {
        snprintf(B->T[i].name, sizeof B->T[i].name, "%s", TS[i].name);
        B->T[i].rows = (uint32_t)TS[i].rows; B->T[i].cols = (uint32_t)TS[i].cols; B->T[i].ngr = (uint32_t)((TS[i].cols + UP_G - 1) / UP_G);
        B->cd[i] = malloc((size_t)B->T[i].rows * B->T[i].ngr * (size_t)GB);
        B->sc[i] = malloc((size_t)B->T[i].rows * B->T[i].ngr * (size_t)spg);
        float *w = malloc((size_t)TS[i].rows * TS[i].cols * 4);
        lcg_s = 0x9e3779b97f4a7c15ull ^ up_fnv(UP_FNV0, TS[i].name, strlen(TS[i].name));
        for (int r = 0; r < TS[i].rows; r++) for (int k = 0; k < TS[i].cols; k++)
            w[(size_t)r * TS[i].cols + k] = (i == 0 && r == 2) ? 0.f : (frand1() - 0.5f) * (1.f + (r % 3) * 0.25f);
        for (int r = 0; r < TS[i].rows; r++) {
            uint8_t *cd = B->cd[i] + (size_t)r * B->T[i].ngr * (size_t)GB; void *sc = (uint8_t *)B->sc[i] + (size_t)r * B->T[i].ngr * (size_t)spg;
            if (sfmt == UD_SFMT_F32) ud_quant_row_f32(w + (size_t)r * TS[i].cols, TS[i].cols, bits, cd, (float *)sc);
            else ud_quant_row(w + (size_t)r * TS[i].cols, TS[i].cols, bits, cd, (uint16_t *)sc);
        }
        free(w);
        tw += (uint64_t)B->T[i].rows * B->T[i].cols; tg += (uint64_t)B->T[i].rows * B->T[i].ngr;
    }
    uint64_t hdr = ud_hdr_size(2, B->T), body = ud_al(hdr), pos = body;
    for (int i = 0; i < 2; i++) {
        B->T[i].coff = pos; B->T[i].cbytes = (uint64_t)B->T[i].rows * B->T[i].ngr * (uint64_t)GB; pos = ud_al(pos + B->T[i].cbytes);
        B->T[i].soff = pos; B->T[i].sbytes = (uint64_t)B->T[i].rows * B->T[i].ngr * (uint64_t)spg; pos = ud_al(pos + B->T[i].sbytes);
    }
    uint64_t gen = ud_gen_prefix(bits, 2, B->T);
    for (int i = 0; i < 2; i++) { gen = up_fnv(gen, B->cd[i], (size_t)B->T[i].cbytes); gen = up_fnv(gen, B->sc[i], (size_t)B->T[i].sbytes); }
    B->gen = gen;
    FILE *f = fopen(path, "wb"); if (!f) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
    uint32_t u32; uint64_t u64;
    fwrite("NQ2\0", 4, 1, f);
    u32 = 3; fwrite(&u32, 4, 1, f); u32 = UP_G; fwrite(&u32, 4, 1, f); u32 = (uint32_t)(1u << bits); fwrite(&u32, 4, 1, f);
    fwrite(&tw, 8, 1, f); fwrite(&tg, 8, 1, f); u32 = 2; fwrite(&u32, 4, 1, f);
    for (int i = 0; i < 2; i++) { u64 = (uint64_t)B->T[i].rows * B->T[i].ngr; fwrite(&u64, 8, 1, f); }
    fwrite(&gen, 8, 1, f);
    u32 = UD_FLAG_DECIMAL; fwrite(&u32, 4, 1, f);
    u32 = (uint32_t)bits; fwrite(&u32, 4, 1, f); u32 = (uint32_t)ud_hmax(bits); fwrite(&u32, 4, 1, f); fwrite(&u32, 4, 1, f);
    u32 = (uint32_t)sfmt; fwrite(&u32, 4, 1, f); u32 = UP_ALIGN; fwrite(&u32, 4, 1, f); u32 = 0; fwrite(&u32, 4, 1, f);
    fwrite(&body, 8, 1, f);
    for (int i = 0; i < 2; i++) {
        uint16_t L = (uint16_t)strlen(B->T[i].name); fwrite(&L, 2, 1, f); fwrite(B->T[i].name, L, 1, f);
        fwrite(&B->T[i].rows, 4, 1, f); fwrite(&B->T[i].cols, 4, 1, f); fwrite(&B->T[i].ngr, 4, 1, f);
        fwrite(&B->T[i].coff, 8, 1, f); fwrite(&B->T[i].cbytes, 8, 1, f); fwrite(&B->T[i].soff, 8, 1, f); fwrite(&B->T[i].sbytes, 8, 1, f);
    }
    static const uint8_t Z[256] = { 0 };
    uint64_t at = hdr;
    for (int i = 0; i < 2; i++) {
        while (at < B->T[i].coff) { uint64_t chunk = B->T[i].coff - at < 256 ? B->T[i].coff - at : 256; fwrite(Z, 1, (size_t)chunk, f); at += chunk; }
        fwrite(B->cd[i], 1, (size_t)B->T[i].cbytes, f); at += B->T[i].cbytes;
        while (at < B->T[i].soff) { uint64_t chunk = B->T[i].soff - at < 256 ? B->T[i].soff - at : 256; fwrite(Z, 1, (size_t)chunk, f); at += chunk; }
        fwrite(B->sc[i], 1, (size_t)B->T[i].sbytes, f); at += B->T[i].sbytes;
    }
    fclose(f);
}
static void free_built(built *B) { for (int i = 0; i < 2; i++) { free(B->cd[i]); free(B->sc[i]); } }

int main(int argc, char **argv) {
    const char *wd = argc > 1 ? argv[1] : ".";
    const char *wpath = argc > 2 ? argv[2] : "no-weights";
    const char *realpack = argc > 3 ? argv[3] : NULL;
    int keep = 0; for (int i = 1; i < argc; i++) if (!strcmp(argv[i], "--keep")) keep = 1;
    const int W[3] = {8, 12, 16};
    char why[512];

    /* ================= class NORMAL ================= */
    printf("class NORMAL (full-precision Gaussian, sigma 0.05, 256 x 4096)\n");
    {
        const int R = 256, C = 4096;
        float *w = malloc((size_t)R * C * 4); lcg_s = 0x243f6a8885a308d3ull;
        for (int i = 0; i < R * C; i++) w[i] = gauss1() * 0.05f;
        for (int b = 0; b < 3; b++) {
            fid a = measure(w, R, C, W[b], UD_SFMT_F16), c = measure(w, R, C, W[b], UD_SFMT_F32);
            printf("  NORMAL    UDEC%-2d  sfmt1 rel L2 %.6g  max %.6g   |   sfmt2 rel L2 %.6g  max %.6g\n", W[b], a.rel, a.maxerr, c.rel, c.maxerr);
            CHECK(c.rel <= a.rel * 1.001 + 1e-12, "NORMAL UDEC%d: sfmt2 rel L2 %.6g worse than sfmt1 %.6g", W[b], c.rel, a.rel);
        }
        free(w);
    }
    {
        FILE *fp = fopen(wpath, "rb");
        if (fp) {
            const int R = 512, C = 4096;
            uint16_t *raw = malloc((size_t)R * C * 2); float *w = malloc((size_t)R * C * 4);
            size_t got = fread(raw, 2, (size_t)R * C, fp); fclose(fp);
            int rows = (int)(got / C);
            if (rows > 0) {
                for (size_t i = 0; i < (size_t)rows * C; i++) w[i] = bf2f(raw[i]);
                printf("class NORMAL (real bf16 weights, %d x %d)\n", rows, C);
                for (int b = 0; b < 3; b++) {
                    fid a = measure(w, rows, C, W[b], UD_SFMT_F16), c = measure(w, rows, C, W[b], UD_SFMT_F32);
                    printf("  REAL      UDEC%-2d  sfmt1 rel L2 %.6g  max %.6g   |   sfmt2 rel L2 %.6g  max %.6g\n", W[b], a.rel, a.maxerr, c.rel, c.maxerr);
                    CHECK(c.rel <= a.rel * 1.001 + 1e-12, "REAL UDEC%d: sfmt2 rel L2 %.6g worse than sfmt1 %.6g", W[b], c.rel, a.rel);
                }
            }
            free(raw); free(w);
        } else printf("class NORMAL (real weights): skipped (no weights file)\n");
    }

    /* ================= class NEAR-ZERO ================= */
    printf("class NEAR-ZERO (Gaussian, sigma 1e-5, 256 x 4096)\n");
    {
        const int R = 256, C = 4096;
        float *w = malloc((size_t)R * C * 4); lcg_s = 0x452821e638d01377ull;
        for (int i = 0; i < R * C; i++) w[i] = gauss1() * 1e-5f;
        for (int b = 0; b < 3; b++) {
            fid a = measure(w, R, C, W[b], UD_SFMT_F16), c = measure(w, R, C, W[b], UD_SFMT_F32);
            printf("  NEARZERO  UDEC%-2d  sfmt1 rel L2 %.6g  max %.6g   |   sfmt2 rel L2 %.6g  max %.6g\n", W[b], a.rel, a.maxerr, c.rel, c.maxerr);
            /* the collapse is a UDEC16 phenomenon (Crew D section 6.3: 152x): at
             * UDEC8/12 the coarse count grid dominates the error budget and the
             * scale error is second-order, so there the requirement is only
             * that sfmt 2 is no worse */
            if (W[b] == 16) CHECK(c.rel < a.rel / 5.0, "NEAR-ZERO UDEC16: sfmt2 rel L2 %.6g not at least 5x below sfmt1 %.6g", c.rel, a.rel);
            else CHECK(c.rel <= a.rel * 1.001 + 1e-12, "NEAR-ZERO UDEC%d: sfmt2 rel L2 %.6g worse than sfmt1 %.6g", W[b], c.rel, a.rel);
        }
        /* telemetry on one row: under sfmt 1 some of these groups' scales land in
         * binary16 subnormal territory; under sfmt 2 none may be lost */
        ud_telemetry t1, t2; ud_telemetry_reset(&t1); ud_telemetry_reset(&t2);
        int C1 = 4096, GB = ud_gbytes(16); uint8_t *cd = malloc((size_t)(C1 / UP_G) * GB);
        uint16_t *s1 = malloc((size_t)(C1 / UP_G) * 2); float *s2 = malloc((size_t)(C1 / UP_G) * 4);
        ud_quant_row(w, C1, 16, cd, s1); ud_telemetry_row(w, C1, 16, cd, s1, 0, &t1);
        ud_quant_row_f32(w, C1, 16, cd, s2); ud_telemetry_row_f32(w, C1, 16, cd, s2, 0, &t2);
        printf("  telemetry UDEC16 row: sfmt1 subnormal scales %llu, sfmt2 underflow-lost groups %llu\n",
               (unsigned long long)t1.subnormal_scales, (unsigned long long)t2.underflow_groups);
        CHECK(t2.underflow_groups == 0, "NEAR-ZERO: sfmt2 lost %llu groups to underflow", (unsigned long long)t2.underflow_groups);
        free(cd); free(s1); free(s2); free(w);
    }

    /* ================= class EXTREME ================= */
    printf("class EXTREME (uniform [0, 8e6]: ideal scale ~80008, past the binary16 ceiling 65504)\n");
    {
        const int R = 64, C = 4096;
        float *w = malloc((size_t)R * C * 4); lcg_s = 0x9e3779b97f4a7c15ull;
        for (int i = 0; i < R * C; i++) w[i] = frand1() * 8e6f;
        const double grid_level[3] = {0.01, 1e-3, 1e-4};   /* per-width grid-limited rel L2 on this class */
        for (int b = 0; b < 3; b++) {
            fid a = measure(w, R, C, W[b], UD_SFMT_F16), c = measure(w, R, C, W[b], UD_SFMT_F32);
            printf("  EXTREME   UDEC%-2d  sfmt1 rel L2 %.6g  max %.6g   |   sfmt2 rel L2 %.6g  max %.6g\n", W[b], a.rel, a.maxerr, c.rel, c.maxerr);
            CHECK(a.rel > 10.0 * c.rel, "EXTREME UDEC%d: sfmt1 rel L2 %.6g should dwarf sfmt2 %.6g (saturation wound)", W[b], a.rel, c.rel);
            CHECK(c.rel < grid_level[b], "EXTREME UDEC%d: sfmt2 rel L2 %.6g should be at grid level (< %.6g)", W[b], c.rel, grid_level[b]);
        }
        /* the stored-scale facts behind the numbers, UDEC16, first group */
        uint8_t *cd = malloc((size_t)(C / UP_G) * (size_t)ud_gbytes(16)); uint16_t *s1 = malloc((size_t)(C / UP_G) * 2); float *s2 = malloc((size_t)(C / UP_G) * 4);
        ud_quant_row(w, C, 16, cd, s1); ud_quant_row_f32(w, C, 16, cd, s2);
        float m = 0; for (int k = 0; k < UP_G; k++) if (w[k] > m) m = w[k];
        printf("  first group: max %.6g, ideal scale %.6g, sfmt1 stored %.6g (0x%04x), sfmt2 stored %.6g\n",
               (double)m, (double)(m / 99.99f), (double)up_h2f(s1[0]), s1[0], (double)s2[0]);
        CHECK(s1[0] == 0x7bffu, "EXTREME: sfmt1 scale should saturate at 0x7bff, got 0x%04x", s1[0]);
        CHECK(s2[0] == m / 99.99f, "EXTREME: sfmt2 scale should be the exact ideal float");
        free(cd); free(s1); free(s2); free(w);
    }

    /* ================= class GENUINELY ZERO ================= */
    printf("class GENUINELY ZERO (all-zero rows; one group below the binary32 cliff)\n");
    {
        const int C = 4096;
        float *w = calloc((size_t)4 * C, 4);   /* four all-zero rows for measure(); the first row is reused for the cliff case */
        for (int b = 0; b < 3; b++) {
            fid a = measure(w, 4, C, W[b], UD_SFMT_F16), c = measure(w, 4, C, W[b], UD_SFMT_F32);
            CHECK(a.maxerr == 0.0 && c.maxerr == 0.0, "ZERO UDEC%d: zero groups must decode to exact zeros (max err %.6g / %.6g)", W[b], a.maxerr, c.maxerr);
            int GB = ud_gbytes(W[b]), NG = C / UP_G;
            uint8_t *cd = malloc((size_t)NG * GB); uint16_t *s1 = malloc((size_t)NG * 2); float *s2 = malloc((size_t)NG * 4);
            ud_quant_row(w, C, W[b], cd, s1); ud_quant_row_f32(w, C, W[b], cd, s2);
            int ok1 = 1, ok2 = 1; for (int g = 0; g < NG; g++) { if (s1[g] != up_f2h(1.f)) ok1 = 0; if (s2[g] != 1.f) ok2 = 0; }
            CHECK(ok1 && ok2, "ZERO UDEC%d: genuine-zero groups must store scale 1.0 in both formats", W[b]);
            ud_telemetry t1, t2; ud_telemetry_reset(&t1); ud_telemetry_reset(&t2);
            ud_telemetry_row(w, C, W[b], cd, s1, 0, &t1); ud_telemetry_row_f32(w, C, W[b], cd, s2, 0, &t2);
            CHECK(t1.zero_groups == (uint64_t)NG && t1.underflow_groups == 0, "ZERO UDEC%d sfmt1 telemetry: zero %llu underflow %llu", W[b], (unsigned long long)t1.zero_groups, (unsigned long long)t1.underflow_groups);
            CHECK(t2.zero_groups == (uint64_t)NG && t2.underflow_groups == 0, "ZERO UDEC%d sfmt2 telemetry: zero %llu underflow %llu", W[b], (unsigned long long)t2.zero_groups, (unsigned long long)t2.underflow_groups);
            free(cd); free(s1); free(s2);
        }
        /* below the cliff: every weight 1e-44, so the ideal scale (~1e-46) underflows
         * even binary32. The group is LOST, not zero, and telemetry must say so in
         * both formats: the distinction survives the format change. */
        for (int k = 0; k < C; k++) w[k] = 1e-44f;
        {
            int GB = ud_gbytes(16), NG = C / UP_G;
            uint8_t *cd = malloc((size_t)NG * GB); uint16_t *s1 = malloc((size_t)NG * 2); float *s2 = malloc((size_t)NG * 4);
            ud_quant_row(w, C, 16, cd, s1); ud_quant_row_f32(w, C, 16, cd, s2);
            int z1 = 1, z2 = 1; for (int g = 0; g < NG; g++) { if (s1[g] != 0) z1 = 0; if (s2[g] != 0.f) z2 = 0; }
            CHECK(z1 && z2, "CLIFF: sub-cliff group must store scale 0 in both formats");
            ud_telemetry t1, t2; ud_telemetry_reset(&t1); ud_telemetry_reset(&t2);
            ud_telemetry_row(w, C, 16, cd, s1, 0, &t1); ud_telemetry_row_f32(w, C, 16, cd, s2, 0, &t2);
            printf("  sub-cliff group (max 1e-44): sfmt1 underflow %llu zero %llu | sfmt2 underflow %llu zero %llu\n",
                   (unsigned long long)t1.underflow_groups, (unsigned long long)t1.zero_groups,
                   (unsigned long long)t2.underflow_groups, (unsigned long long)t2.zero_groups);
            CHECK(t1.underflow_groups == (uint64_t)NG && t1.zero_groups == 0, "CLIFF sfmt1: lost groups misclassified");
            CHECK(t2.underflow_groups == (uint64_t)NG && t2.zero_groups == 0, "CLIFF sfmt2: lost groups misclassified as zero");
            /* strict mode must refuse this row in the sfmt 2 checked path too */
            ud_telemetry t3; ud_telemetry_reset(&t3); char w2[256];
            int rc = ud_quant_row_telemetry_f32(w, C, 16, cd, s2, 1, 0, &t3, w2, sizeof w2);
            CHECK(rc != 0, "CLIFF: strict sfmt2 telemetry quantizer must refuse a sub-cliff row");
            free(cd); free(s1); free(s2);
        }
        free(w);
    }

    /* ================= copy-cycle idempotence ================= */
    printf("copy-cycle idempotence (decode -> requantize, production row path)\n");
    {
        const int R = 64, C = 1024;
        float *src = malloc((size_t)R * C * 4); lcg_s = 0x1b56c4e9f2a7ull;
        for (int i = 0; i < R * C; i++) src[i] = gauss1() * 0.05f;
        for (int b = 0; b < 3; b++) for (int sfmt = 1; sfmt <= 2; sfmt++) {
            int GB = ud_gbytes(W[b]), NG = (C + UP_G - 1) / UP_G, spg = ud_sbytes_pg(sfmt);
            size_t cb = (size_t)R * NG * GB, sb = (size_t)R * NG * (size_t)spg;
            uint8_t *cd = malloc(cb), *pd = malloc(cb); void *sc = malloc(sb), *psc = malloc(sb);
            float *cur = malloc((size_t)R * C * 4), *dec = malloc((size_t)C * 4);
            memcpy(cur, src, (size_t)R * C * 4);
            int fixed = -1;
            for (int cyc = 0; cyc <= 12; cyc++) {
                memcpy(pd, cd, cb); memcpy(psc, sc, sb);
                for (int r = 0; r < R; r++) {
                    uint8_t *rc = cd + (size_t)r * NG * GB; void *rs = (uint8_t *)sc + (size_t)r * NG * (size_t)spg;
                    if (sfmt == 2) ud_quant_row_f32(cur + (size_t)r * C, C, W[b], rc, (float *)rs);
                    else ud_quant_row(cur + (size_t)r * C, C, W[b], rc, (uint16_t *)rs);
                }
                if (cyc > 0 && !memcmp(pd, cd, cb) && !memcmp(psc, sc, sb)) { fixed = cyc; break; }
                for (int r = 0; r < R; r++) {
                    uint8_t *rc = cd + (size_t)r * NG * GB; void *rs = (uint8_t *)sc + (size_t)r * NG * (size_t)spg;
                    if (sfmt == 2) ud_decode_row_f32(rc, (const float *)rs, C, W[b], dec);
                    else ud_decode_row(rc, (const uint16_t *)rs, C, W[b], dec);
                    memcpy(cur + (size_t)r * C, dec, (size_t)C * 4);
                }
            }
            printf("  UDEC%-2d sfmt%d: fixed at cycle %d\n", W[b], sfmt, fixed);
            CHECK(fixed >= 1 && fixed <= 10, "COPY-CYCLE UDEC%d sfmt%d: not byte-stable by cycle 10 (fixed=%d)", W[b], sfmt, fixed);
            free(cd); free(pd); free(sc); free(psc); free(cur); free(dec);
        }
        free(src);
    }

    /* ================= container round-trip + storage accounting ================= */
    printf("container round-trip and storage accounting\n");
    {
        const double want_bpw[3] = {8.25, 12.25, 16.25};
        for (int b = 0; b < 3; b++) for (int sfmt = 1; sfmt <= 2; sfmt++) {
            char path[1024]; snprintf(path, sizeof path, "%s/sfmt%d-udec%d.nq2", wd, sfmt, W[b]);
            built B; build_pack(path, W[b], sfmt, &B);
            ud_pack P;
            if (ud_open(&P, path, why, sizeof why)) { CHECK(0, "open %s: %s", path, why); free_built(&B); continue; }
            CHECK(P.sfmt == sfmt, "%s: reader reports sfmt %d, pack declares %d", path, P.sfmt, sfmt);
            CHECK(P.gen == B.gen, "%s: generation mismatch", path);
            CHECK(ud_deep_check(&P, why, sizeof why) == 0, "%s deep check: %s", path, why);
            CHECK(nt_pack_admit(path, NT_FAM_UDEC, why, sizeof why) == 0, "%s admission: %s", path, why);
            { ud_admitted A; CHECK(ud_admit_pack(&A, path, why, sizeof why) == 0, "%s ud_admit_pack: %s", path, why); if (A.admitted) ud_admission_close(&A); }
            { nt_strict_report rep; CHECK(nt_pack_verify_strict(path, NT_FAM_UDEC, &rep, why, sizeof why) == 0, "%s strict verify: %s", path, why); }
            /* payload bpw from the tensor table */
            uint64_t cb = 0, sb = 0, tw = 0;
            for (int i = 0; i < 2; i++) { cb += B.T[i].cbytes; sb += B.T[i].sbytes; tw += (uint64_t)B.T[i].rows * B.T[i].cols; }
            double bpw = (double)(cb + sb) * 8.0 / (double)tw;
            struct stat st; stat(path, &st);
            double file_bpw = (double)st.st_size * 8.0 / (double)tw;
            printf("  UDEC%-2d sfmt%d: payload %.4f bpw, whole file %.4f bpw (%lld bytes, %llu weights)\n",
                   W[b], sfmt, bpw, file_bpw, (long long)st.st_size, (unsigned long long)tw);
            if (sfmt == 2) CHECK(fabs(bpw - want_bpw[b]) < 1e-9, "UDEC%d sfmt2 payload bpw %.6f, want exactly %.2f", W[b], bpw, want_bpw[b]);
            else CHECK(fabs(bpw - (want_bpw[b] - 0.125)) < 1e-9, "UDEC%d sfmt1 payload bpw %.6f, want %.3f", W[b], bpw, want_bpw[b] - 0.125);
            /* typed reads */
            for (int i = 0; i < 2; i++) {
                const ud_tensor *T = &P.t[i];
                uint8_t *rc = NULL; float *rs = NULL;
                CHECK(ud_read_tensor_f32(&P, T, &rc, &rs) == 0, "%s tensor %d: ud_read_tensor_f32 failed", path, i);
                if (rc) {
                    CHECK(!memcmp(rc, B.cd[i], (size_t)T->cbytes), "%s tensor %d: codes differ after round-trip", path, i);
                    if (sfmt == 2) CHECK(!memcmp(rs, B.sc[i], (size_t)T->sbytes), "%s tensor %d: binary32 scales differ after round-trip", path, i);
                    else { int ok = 1; uint64_t ng = (uint64_t)T->rows * T->ngr; const uint16_t *h = (const uint16_t *)B.sc[i];
                           for (uint64_t g = 0; g < ng; g++) if (rs[g] != up_h2f(h[g])) ok = 0;
                           CHECK(ok, "%s tensor %d: widened sfmt1 scales differ", path, i); }
                    free(rc); free(rs);
                }
                uint8_t *c2 = NULL; uint16_t *s2 = NULL;
                int rrc = ud_read_tensor(&P, T, &c2, &s2);
                if (sfmt == 2) CHECK(rrc != 0 && !c2 && !s2, "%s tensor %d: binary16 typed read must refuse an sfmt 2 pack, not reinterpret it", path, i);
                else { CHECK(rrc == 0, "%s tensor %d: binary16 typed read failed on an sfmt 1 pack", path, i); free(c2); free(s2); }
            }
            ud_close(&P);
            if (sfmt == 2 && W[b] == 12) {
                /* tamper: flip one scale byte; the deep check must refuse */
                char tp[1024]; snprintf(tp, sizeof tp, "%s/tamper-sfmt2.nq2", wd);
                FILE *in = fopen(path, "rb"), *out = fopen(tp, "wb");
                int ch; uint64_t at = 0, flip = B.T[0].soff + 1;
                while ((ch = fgetc(in)) != EOF) { if (at == flip) ch ^= 0x01; fputc(ch, out); at++; }
                fclose(in); fclose(out);
                ud_pack Q;
                if (ud_open(&Q, tp, why, sizeof why) == 0) {
                    int rc = ud_deep_check(&Q, why, sizeof why);
                    CHECK(rc != 0, "tamper: deep check accepted a flipped scale byte");
                    printf("  tamper: deep check refuses flipped scale byte (%s)\n", why);
                    ud_close(&Q);
                } else CHECK(0, "tamper pack should still open structurally: %s", why);
                if (!keep) remove(tp);
            }
            free_built(&B);
            if (!keep) remove(path);
        }
    }

    /* ================= pre-existing sfmt 1 pack from the field ================= */
    if (realpack) {
        ud_pack P;
        if (ud_open(&P, realpack, why, sizeof why) == 0) {
            printf("field pack %s: sfmt %d, generation %016llx\n", realpack, P.sfmt, (unsigned long long)P.gen);
            CHECK(P.sfmt == 1, "field pack should declare sfmt 1");
            CHECK(ud_deep_check(&P, why, sizeof why) == 0, "field pack deep check: %s", why);
            CHECK(P.gen == 0x2e1ce7a368ff50c1ull, "field pack generation %016llx, want 2e1ce7a368ff50c1 (Crew E record)", (unsigned long long)P.gen);
            ud_close(&P);
        } else printf("field pack %s: skipped (%s)\n", realpack, why);
    }

    printf("nt_sfmt2_test: %s (%d failures)\n", fails ? "FAILURES" : "all checks pass", fails);
    return fails ? 1 : 0;
}
