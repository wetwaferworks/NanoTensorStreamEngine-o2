/* u_uscale_test.c - Uniform binary32 scales (sfmt 2) investigation battery (Crew P, 2026-12-10).
 *
 * Gizmo's Release Candidate Directive section 4 asks one question: does binary32 group-scale
 * storage remove the uniform U16 fidelity deficit Crew M measured (5.881e-4 / 4.946e-4 rel L2 on
 * Qwen3 extracts, ~5-6x worse than UDEC16, mechanism proven: U16 group scales ~5e-6 sit in the
 * binary16 subnormal range, and groups whose stored scale rounds down clamp their maximum)?
 * This battery implements the research variant in u_pack.h (uniform sfmt 2, mirroring the UDEC
 * family's sfmt discipline) and measures it under matched conditions. It promotes nothing.
 *
 * Sections:
 *  1) Container discipline: sfmt 2 packs at U12 / U16 (writers' recipe) pass up_open +
 *     up_deep_check + nt_pack_admit + nt_pack_verify_strict; codes and binary32 scales read back
 *     memcmp-identical through up_read_tensor_f32; the binary16 reader refuses an sfmt 2 pack
 *     rather than reinterpret it; an sfmt 2 header over a binary16-layout payload is refused on
 *     byte counts; sfmt 3 is refused by name; a flipped scale byte fails the deep check on the
 *     generation hash; payload bpw measured (expect bits + 0.250). The sfmt 1 twins of the same
 *     packs must carry Crew M's recorded generations (U12 414094ef2c3d162b, U16 0902b8a7aeb699d7):
 *     the production format is byte-identical to before this variant existed.
 *  2) Matched fidelity: uniform U12 / U16 and UDEC12 / UDEC16, each under binary16 scales,
 *     binary32 scales, and (uniform only) an IDEAL control that quantizes against the unrounded
 *     fp32 scale through an independent in-harness path. Because the ideal scale is itself an
 *     fp32 value, binary32 storage should be exactly the ideal control: the battery proves it by
 *     comparing the f32 arm's codes against the ideal arm's codes byte for byte on every dataset.
 *     Datasets: the Qwen3-1.7B k_proj / gate_proj extracts (Crew M's method; their published
 *     binary16 figures must reproduce within 1% or the harness is wrong), the fidelity crew's
 *     five standard distributions (gauss / uniform / sparse90 / outlier / near-zero), and Crew N's
 *     sigma sweep (sigma 1 .. 0.002, their exact RNG stream; their published binary16 rows must
 *     reproduce) so the subnormal mechanism's disappearance is a curve, not a point.
 *
 * usage: u_uscale_test [pack-prefix] [fidelity-data-dir] [csv-path]
 * Build: gcc -O2 -std=gnu11 -I. u_uscale_test.c -o /tmp/u_uscale_test -lm
 * Direction by JD. Implementation by Elfie (Muse Wonder), Crew P. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "u_dec.h"          /* u_pack.h plus the UDEC quantizers (binary16 and binary32 scales) */
#include "nt_pack_verify.h" /* the admission gate */

static int fails = 0;
#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); fails++; } } while (0)

static FILE *csv = NULL;
static void csv_row(const char *dataset, const char *fmt, const char *mode, double rel, long dead, long groups, double subfrac) {
    if (csv) fprintf(csv, "%s,%s,%s,%.6e,%ld,%ld,%.4f\n", dataset, fmt, mode, rel, dead, groups, subfrac);
}

static uint64_t lcg_s;
static float frand1(void) { lcg_s = lcg_s * 6364136223846793005ull + 1442695040888963407ull; return (float)((lcg_s >> 40) & 0xffffff) / 16777216.f; }
static float gauss1(void) { float u1 = frand1(); if (u1 < 1e-9f) u1 = 1e-9f; float u2 = frand1(); return sqrtf(-2.f * logf(u1)) * cosf(6.283185307179586f * u2); }

/* Crew N's probe RNG, verbatim, so the sigma sweep reproduces their published rows. */
static uint64_t rs_;
static uint64_t rnd64(void) { uint64_t z = (rs_ += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
static double rnd01(void) { return (double)(rnd64() >> 11) * (1.0 / 9007199254740992.0); }
static double gaussd(void) { double u1 = rnd01() + 1e-12, u2 = rnd01(); return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2); }

static double rel_l2(const float *w, const float *d, size_t n) {
    double e = 0, r = 0;
    for (size_t i = 0; i < n; i++) { double t = (double)d[i] - (double)w[i]; e += t * t; r += (double)w[i] * (double)w[i]; }
    return r > 0 ? sqrt(e / r) : (e > 0 ? 1.0 : 0.0);
}

/* ================= section 1: container discipline ================= */
static uint64_t up_hdr_size(uint32_t n, const up_tensor *T) {
    uint64_t h = 4 + 4 * 3 + 8 * 2 + 4 + 8ull * n + 8 + 4 + 4 * 6 + 8;
    for (uint32_t i = 0; i < n; i++) h += 2 + strlen(T[i].name) + 4 * 3 + 8 * 4;
    return h;
}
static uint64_t up_al(uint64_t x) { return (x + UP_ALIGN - 1) & ~(uint64_t)(UP_ALIGN - 1); }

/* Write the u_wide_test synthetic pack (same tensors, same seeds, so the sfmt 1 generations are
 * Crew M's recorded ones) at a given width and scale format. layout_sfmt selects the payload
 * layout actually written; hdr_sfmt is what the header claims (they differ for the mismatch case).
 * Returns the pack's generation; bpw_out gets the payload bits per weight from the tensor table. */
static uint64_t write_pack(const char *path, int bits, int hdr_sfmt, int layout_sfmt, double *bpw_out,
                           uint8_t **keep_cd, float **keep_scf, uint16_t **keep_sch) {
    static const struct { const char *name; int rows, cols; } TS[2] = { { "test.alpha", 16, 256 }, { "test.beta", 8, 6656 } };
    up_tensor T[2]; uint8_t *cd[2]; void *sc[2]; const int GB = up_gbytes(bits), SPG = up_sbytes_pg(layout_sfmt);
    uint64_t tw = 0, tg = 0;
    for (int i = 0; i < 2; i++) {
        memset(&T[i], 0, sizeof T[i]); snprintf(T[i].name, sizeof T[i].name, "%s", TS[i].name);
        T[i].rows = (uint32_t)TS[i].rows; T[i].cols = (uint32_t)TS[i].cols; T[i].ngr = (uint32_t)((TS[i].cols + UP_G - 1) / UP_G);
        cd[i] = (uint8_t *)malloc((size_t)T[i].rows * T[i].ngr * (size_t)GB); sc[i] = malloc((size_t)T[i].rows * T[i].ngr * (size_t)SPG);
        float *w = (float *)malloc((size_t)TS[i].rows * TS[i].cols * 4);
        lcg_s = 0x9e3779b97f4a7c15ull ^ up_fnv(UP_FNV0, TS[i].name, strlen(T[i].name)) ^ (uint64_t)bits;
        for (int r = 0; r < TS[i].rows; r++) for (int k = 0; k < TS[i].cols; k++)
            w[(size_t)r * TS[i].cols + k] = (i == 0 && r == 2) ? 0.f : (frand1() - 0.5f) * (1.f + (r % 3) * 0.25f);
        for (int r = 0; r < TS[i].rows; r++) {
            if (layout_sfmt == UP_SFMT_F32)
                up_quant_row_f32(w + (size_t)r * TS[i].cols, TS[i].cols, bits, cd[i] + (size_t)r * T[i].ngr * (size_t)GB, (float *)sc[i] + (size_t)r * T[i].ngr);
            else
                up_quant_row(w + (size_t)r * TS[i].cols, TS[i].cols, bits, cd[i] + (size_t)r * T[i].ngr * (size_t)GB, (uint16_t *)sc[i] + (size_t)r * T[i].ngr);
        }
        if (i == 0) { if (keep_cd) *keep_cd = cd[0]; if (keep_scf) { *keep_scf = layout_sfmt == UP_SFMT_F32 ? (float *)sc[0] : NULL; } if (keep_sch) { *keep_sch = layout_sfmt == UP_SFMT_F16 ? (uint16_t *)sc[0] : NULL; } }
        free(w);
        tw += (uint64_t)T[i].rows * T[i].cols; tg += (uint64_t)T[i].rows * T[i].ngr;
    }
    uint64_t hdr = up_hdr_size(2, T), body = up_al(hdr), pos = body;
    for (int i = 0; i < 2; i++) {
        T[i].coff = pos; T[i].cbytes = (uint64_t)T[i].rows * T[i].ngr * (uint64_t)GB; pos = up_al(pos + T[i].cbytes);
        T[i].soff = pos; T[i].sbytes = (uint64_t)T[i].rows * T[i].ngr * (uint64_t)SPG; pos = up_al(pos + T[i].sbytes);
    }
    uint64_t gen = UP_FNV0; gen = up_fnv(gen, "NQ2U", 4); uint32_t bb = (uint32_t)bits, nn = 2; gen = up_fnv(gen, &bb, 4); gen = up_fnv(gen, &nn, 4);
    for (int i = 0; i < 2; i++) { gen = up_fnv(gen, T[i].name, strlen(T[i].name)); gen = up_fnv(gen, &T[i].rows, 4); gen = up_fnv(gen, &T[i].cols, 4); }
    for (int i = 0; i < 2; i++) { gen = up_fnv(gen, cd[i], (size_t)T[i].cbytes); gen = up_fnv(gen, sc[i], (size_t)T[i].sbytes); }
    FILE *f = fopen(path, "wb"); if (!f) { printf("FAIL: cannot write %s\n", path); fails++; return 0; }
    uint32_t u32; uint64_t u64;
    fwrite("NQ2\0", 4, 1, f);
    u32 = 3; fwrite(&u32, 4, 1, f); u32 = UP_G; fwrite(&u32, 4, 1, f); u32 = 1u << bits; fwrite(&u32, 4, 1, f);
    fwrite(&tw, 8, 1, f); fwrite(&tg, 8, 1, f); u32 = 2; fwrite(&u32, 4, 1, f);
    for (int i = 0; i < 2; i++) { u64 = (uint64_t)T[i].rows * T[i].ngr; fwrite(&u64, 8, 1, f); }
    fwrite(&gen, 8, 1, f);
    u32 = UP_FLAG_UNIFORM; fwrite(&u32, 4, 1, f);
    u32 = (uint32_t)bits; fwrite(&u32, 4, 1, f); u32 = (uint32_t)up_qmax(bits); fwrite(&u32, 4, 1, f); u32 = (uint32_t)up_off(bits); fwrite(&u32, 4, 1, f);
    u32 = (uint32_t)hdr_sfmt; fwrite(&u32, 4, 1, f); u32 = UP_ALIGN; fwrite(&u32, 4, 1, f); u32 = 0; fwrite(&u32, 4, 1, f);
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
        if (!(keep_cd && i == 0)) free(cd[i]);
        if (!((keep_scf || keep_sch) && i == 0)) free(sc[i]);
    }
    fclose(f);
    if (bpw_out) { double bitsum = 0; for (int i = 0; i < 2; i++) bitsum += (double)(T[i].cbytes + T[i].sbytes) * 8.0; *bpw_out = bitsum / (double)tw; }
    return gen;
}

static void section_container(const char *prefix) {
    const int widths[2] = {12, 16};
    const uint64_t gen1_pub[2] = { 0x414094ef2c3d162bull, 0x0902b8a7aeb699d7ull };   /* Crew M's recorded sfmt 1 generations */
    for (int wi = 0; wi < 2; wi++) { int b = widths[wi]; char path[1200]; double bpw = 0;
        /* sfmt 1 twin: production format untouched, generation is Crew M's recorded value */
        snprintf(path, sizeof path, "%s.u%d-sfmt1.nq2", prefix, b);
        uint64_t g1 = write_pack(path, b, 1, 1, NULL, NULL, NULL, NULL);
        CHECK(g1 == gen1_pub[wi], "U%d sfmt 1 generation %016llx != Crew M's recorded %016llx (production format changed!)", b, (unsigned long long)g1, (unsigned long long)gen1_pub[wi]);
        { up_pack P; char why[512];
          CHECK(up_open(&P, path, why, sizeof why) == 0 && P.sfmt == 1, "U%d sfmt 1 pack: up_open (%s)", b, why);
          CHECK(up_deep_check(&P, why, sizeof why) == 0, "U%d sfmt 1 pack: up_deep_check (%s)", b, why);
          /* the f32 typed read on an sfmt 1 pack widens exactly: decode through it is bit-identical */
          uint8_t *cd; float *sf;
          CHECK(up_read_tensor_f32(&P, &P.t[0], &cd, &sf) == 0, "U%d sfmt 1 pack: up_read_tensor_f32", b);
          if (cd) { int ng = (int)(P.t[0].rows * P.t[0].ngr), GB = up_gbytes(b);
              uint16_t *sh; uint8_t *cd2;
              CHECK(up_read_tensor(&P, &P.t[0], &cd2, &sh) == 0, "U%d sfmt 1 pack: up_read_tensor", b);
              int bad = 0; for (int g = 0; g < ng; g++) if (sf[g] != up_h2f(sh[g])) bad = 1;
              CHECK(!bad, "U%d sfmt 1 widened scales differ from up_h2f of the stored halves", b);
              free(cd); free(sf); free(cd2); free(sh); (void)GB; }
          free(P.t); }
        /* sfmt 2: the research variant end to end */
        snprintf(path, sizeof path, "%s.u%d-sfmt2.nq2", prefix, b);
        uint8_t *kcd = NULL; float *kscf = NULL;
        write_pack(path, b, 2, 2, &bpw, &kcd, &kscf, NULL);
        double want = b + 0.25;
        printf("storage (U%d, sfmt 2): measured payload %.4f bpw (codes %.3f + scales 0.250), expected %.3f\n", b, bpw, (double)b, want);
        CHECK(fabs(bpw - want) < 1e-9, "U%d sfmt 2 empirical bpw %.6f != %.3f", b, bpw, want);
        { up_pack P; char why[512];
          CHECK(up_open(&P, path, why, sizeof why) == 0 && P.sfmt == 2, "U%d sfmt 2 pack: up_open (%s)", b, why);
          CHECK(up_deep_check(&P, why, sizeof why) == 0, "U%d sfmt 2 pack: up_deep_check (%s)", b, why);
          char why2[512]; nt_strict_report rep;
          CHECK(nt_pack_admit(path, NT_FAM_UNIFORM, why2, sizeof why2) == 0, "U%d sfmt 2 pack: nt_pack_admit (%s)", b, why2);
          CHECK(nt_pack_verify_strict(path, NT_FAM_UNIFORM, &rep, why2, sizeof why2) == 0, "U%d sfmt 2 pack: strict (%s)", b, why2);
          uint8_t *cd; float *sf;
          CHECK(up_read_tensor_f32(&P, &P.t[0], &cd, &sf) == 0, "U%d sfmt 2 pack: up_read_tensor_f32", b);
          if (cd && kcd && kscf) {
              CHECK(memcmp(cd, kcd, (size_t)P.t[0].cbytes) == 0, "U%d sfmt 2 round-trip: codes differ", b);
              CHECK(memcmp(sf, kscf, (size_t)P.t[0].rows * P.t[0].ngr * 4) == 0, "U%d sfmt 2 round-trip: binary32 scales differ", b);
          }
          free(cd); free(sf);
          uint8_t *cdh; uint16_t *sh;
          CHECK(up_read_tensor(&P, &P.t[0], &cdh, &sh) != 0, "U%d sfmt 2 pack: the binary16 reader must refuse, not reinterpret", b);
          free(P.t); }
        free(kcd); free(kscf);
        /* sfmt 2 header over a binary16-layout payload: refused on byte counts */
        snprintf(path, sizeof path, "%s.u%d-sfmt2bad.nq2", prefix, b);
        write_pack(path, b, 2, 1, NULL, NULL, NULL, NULL);
        { up_pack P; char why[512];
          int rc = up_open(&P, path, why, sizeof why);
          CHECK(rc != 0 && strstr(why, "byte counts do not match") != NULL, "U%d sfmt 2 header over f16 layout not refused on byte counts (rc %d, %s)", b, rc, why);
          if (rc) printf("mismatch (U%d): up_open refuses (%s)\n", b, why);
          if (!rc) free(P.t); }
        remove(path);
        /* sfmt 3: refused by name */
        snprintf(path, sizeof path, "%s.u%d-sfmt3.nq2", prefix, b);
        write_pack(path, b, 3, 1, NULL, NULL, NULL, NULL);
        { up_pack P; char why[512];
          int rc = up_open(&P, path, why, sizeof why);
          CHECK(rc != 0 && strstr(why, "scale format 3 unsupported") != NULL, "U%d sfmt 3 not refused by name (rc %d, %s)", b, rc, why);
          if (rc) printf("sfmt 3 (U%d): up_open refuses (%s)\n", b, why);
          if (!rc) free(P.t); }
        remove(path);
        /* tamper: one flipped scale byte in a valid sfmt 2 pack fails the deep check */
        snprintf(path, sizeof path, "%s.u%d-sfmt2.nq2", prefix, b);
        { up_pack P; char why[512];
          CHECK(up_open(&P, path, why, sizeof why) == 0, "tamper setup: up_open (%s)", why);
          uint64_t soff = P.t[0].soff; free(P.t);
          char cpath[1300]; snprintf(cpath, sizeof cpath, "%s-tampered", path);
          FILE *in = fopen(path, "rb"), *out = fopen(cpath, "wb");
          int ch; uint64_t at = 0;
          while ((ch = fgetc(in)) != EOF) { if (at == soff) ch ^= 0x01; fputc(ch, out); at++; }
          fclose(in); fclose(out);
          up_pack Q; char why3[512];
          CHECK(up_open(&Q, cpath, why3, sizeof why3) == 0, "tamper: up_open on the flipped copy (%s)", why3);
          int bad = up_deep_check(&Q, why3, sizeof why3);
          CHECK(bad != 0 && strstr(why3, "generation hash mismatch") != NULL, "tamper: flipped scale byte not caught by the deep check (%s)", why3);
          if (bad) printf("tamper (U%d): deep check refuses the flipped-scale copy (%s)\n", b, why3);
          free(Q.t); remove(cpath); }
    }
    printf("container: %s\n", fails ? "FAILURES (see above)" : "sfmt 2 discipline holds at U12 and U16; sfmt 1 generations are Crew M's");
}

/* ================= section 2: matched fidelity ================= */
/* One uniform measurement. mode: 0 = binary16 scales, 1 = binary32 scales, 2 = IDEAL control
 * (independent path: codes computed against the unrounded fp32 scale s itself). codes_out, when
 * given, receives the packed code stream (for the f32-vs-ideal byte comparison). */
static double meas_uniform(const float *w, int rows, int cols, int b, int mode, uint8_t *codes_out, long *dead_out, double *relerr_out) {
    int NG = (cols + UP_G - 1) / UP_G, GB = up_gbytes(b), qmax = up_qmax(b), off = up_off(b);
    uint8_t *cd = (uint8_t *)malloc((size_t)rows * NG * GB);
    uint16_t *sch = (uint16_t *)malloc((size_t)rows * NG * 2);
    float *scf = (float *)malloc((size_t)rows * NG * 4);
    float *d = (float *)malloc((size_t)rows * cols * 4);
    long dead = 0; double relerr = 0; long reln = 0;
    for (int r = 0; r < rows; r++) {
        const float *wr = w + (size_t)r * cols;
        uint8_t *cdr = cd + (size_t)r * NG * GB;
        if (mode == 0) { up_quant_row(wr, cols, b, cdr, sch + (size_t)r * NG); up_decode_row(cdr, sch + (size_t)r * NG, cols, b, d + (size_t)r * cols); }
        else if (mode == 1) { up_quant_row_f32(wr, cols, b, cdr, scf + (size_t)r * NG); up_decode_row_f32(cdr, scf + (size_t)r * NG, cols, b, d + (size_t)r * cols); }
        else { /* IDEAL: separate code, same mathematics, no storage step anywhere */
            memset(cdr, 0, (size_t)NG * GB);
            for (int gi = 0; gi < NG; gi++) {
                const float *s0 = wr + (size_t)gi * UP_G; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G; float m = 0.f;
                for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
                float s = m > 0.f ? m / (float)qmax : 1.f;
                scf[(size_t)r * NG + gi] = s;
                uint8_t *gp = cdr + (size_t)gi * GB;
                for (int k = 0; k < UP_G; k++) { int qi = 0;
                    if (k < n && s > 0.f) { float q = rintf(s0[k] / s); if (q > qmax) q = (float)qmax; if (q < -qmax) q = (float)-qmax; qi = (int)q; }
                    up_put(b, gp, k, (unsigned)(qi + off)); }
            }
            up_decode_row_f32(cdr, scf + (size_t)r * NG, cols, b, d + (size_t)r * cols);
        }
        if (mode == 0) for (int g = 0; g < NG; g++) if (sch[(size_t)r * NG + g] == 0) dead++;
        if (mode == 1) for (int g = 0; g < NG; g++) if (scf[(size_t)r * NG + g] == 0.f) dead++;
        if (mode == 2) for (int g = 0; g < NG; g++) if (scf[(size_t)r * NG + g] == 0.f) dead++;
        if (relerr_out) { /* mean |sd/s - 1| over nonzero groups, sd = the stored scale as decoded */
            for (int g = 0; g < NG; g++) {
                const float *s0 = wr + (size_t)g * UP_G; float m = 0;
                for (int k = 0; k < UP_G; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
                if (!m) continue;
                float s = m / (float)qmax;
                float sd = mode == 0 ? up_h2f(sch[(size_t)r * NG + g]) : scf[(size_t)r * NG + g];
                relerr += fabs((double)sd - s) / s; reln++;
            }
        }
    }
    if (codes_out) memcpy(codes_out, cd, (size_t)rows * NG * GB);
    if (dead_out) *dead_out = dead;
    if (relerr_out) *relerr_out = reln ? relerr / (double)reln : 0.0;
    double rl = rel_l2(w, d, (size_t)rows * cols);
    free(cd); free(sch); free(scf); free(d);
    return rl;
}

static double meas_udec(const float *w, int rows, int cols, int b, int mode, long *dead_out) {
    int NG = (cols + UP_G - 1) / UP_G, GB = ud_gbytes(b);
    uint8_t *cd = (uint8_t *)malloc((size_t)rows * NG * GB);
    uint16_t *sch = (uint16_t *)malloc((size_t)rows * NG * 2);
    float *scf = (float *)malloc((size_t)rows * NG * 4);
    float *d = (float *)malloc((size_t)rows * cols * 4);
    long dead = 0;
    for (int r = 0; r < rows; r++) {
        const float *wr = w + (size_t)r * cols;
        if (mode == 0) { ud_quant_row(wr, cols, b, cd + (size_t)r * NG * GB, sch + (size_t)r * NG); ud_decode_row(cd + (size_t)r * NG * GB, sch + (size_t)r * NG, cols, b, d + (size_t)r * cols); }
        else { ud_quant_row_f32(wr, cols, b, cd + (size_t)r * NG * GB, scf + (size_t)r * NG); ud_decode_row_f32(cd + (size_t)r * NG * GB, scf + (size_t)r * NG, cols, b, d + (size_t)r * cols); }
        if (mode == 0) for (int g = 0; g < NG; g++) if (sch[(size_t)r * NG + g] == 0) dead++;
    }
    if (dead_out) *dead_out = dead;
    double rl = rel_l2(w, d, (size_t)rows * cols);
    free(cd); free(sch); free(scf); free(d);
    return rl;
}

/* Run every arm over one dataset and print the matched table. */
static void run_dataset(const char *name, const float *w, int rows, int cols) {
    int NG = (cols + UP_G - 1) / UP_G;
    printf("--- %s (%d x %d) ---\n", name, rows, cols);
    const int uw[2] = {12, 16};
    for (int wi = 0; wi < 2; wi++) { int b = uw[wi], GB = up_gbytes(b);
        uint8_t *c32 = (uint8_t *)malloc((size_t)rows * NG * GB), *cid = (uint8_t *)malloc((size_t)rows * NG * GB);
        long dead = 0; double re = 0;
        double r16 = meas_uniform(w, rows, cols, b, 0, NULL, &dead, &re);
        printf("U%-3d binary16 scales : rel L2 %.6e  (dead groups %ld/%d, mean |sd/s-1| %.4g)\n", b, r16, dead, rows * NG, re);
        csv_row(name, b == 12 ? "U12" : "U16", "binary16", r16, dead, rows * NG, 0);
        double r32 = meas_uniform(w, rows, cols, b, 1, c32, &dead, &re);
        printf("U%-3d binary32 scales : rel L2 %.6e  (dead groups %ld/%d, mean |sd/s-1| %.4g)\n", b, r32, dead, rows * NG, re);
        csv_row(name, b == 12 ? "U12" : "U16", "binary32", r32, dead, rows * NG, 0);
        double rid = meas_uniform(w, rows, cols, b, 2, cid, NULL, NULL);
        long diff = 0; for (size_t i = 0; i < (size_t)rows * NG * GB; i++) diff += c32[i] != cid[i];
        printf("U%-3d IDEAL scales    : rel L2 %.6e  (code bytes differing from the binary32 arm: %ld of %zu)\n", b, rid, diff, (size_t)rows * NG * GB);
        csv_row(name, b == 12 ? "U12" : "U16", "ideal", rid, 0, rows * NG, 0);
        CHECK(diff == 0, "%s U%d: binary32 arm codes differ from the IDEAL control in %ld bytes (binary32 storage is not the ideal control here)", name, b, diff);
        free(c32); free(cid);
    }
    const int dw[2] = {12, 16};
    for (int wi = 0; wi < 2; wi++) { int b = dw[wi]; long dead = 0;
        double r16 = meas_udec(w, rows, cols, b, 0, &dead);
        printf("UDEC%-3d binary16 scales : rel L2 %.6e  (dead groups %ld/%d)\n", b, r16, dead, rows * NG);
        csv_row(name, b == 12 ? "UDEC12" : "UDEC16", "binary16", r16, dead, rows * NG, 0);
        double r32 = meas_udec(w, rows, cols, b, 1, &dead);
        printf("UDEC%-3d binary32 scales : rel L2 %.6e\n", b, r32);
        csv_row(name, b == 12 ? "UDEC12" : "UDEC16", "binary32", r32, 0, rows * NG, 0);
    }
}

int main(int argc, char **argv) {
    if (argc > 3) { csv = fopen(argv[3], "w"); if (csv) fprintf(csv, "dataset,format,scale_mode,rel_l2,dead_groups,total_groups,frac_scales_f16_subnormal_or_zero\n"); }
    if (argc > 1) section_container(argv[1]);
    else printf("container: skipped (no pack prefix argument)\n");

    /* ---- the fidelity crew's five standard distributions (one matched tensor per distribution) ---- */
    { const int ROWS = 64, COLS = 4096;
      float *w = (float *)malloc((size_t)ROWS * COLS * 4);
      const char *dnames[5] = {"gauss", "uniform", "sparse90", "outlier", "nearzero"};
      for (int dist = 0; dist < 5; dist++) {
          lcg_s = 0x243f6a8885a308d3ull ^ (uint64_t)(dist * 131 + 17);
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
          char nm[64]; snprintf(nm, sizeof nm, "dist-%s", dnames[dist]);
          run_dataset(nm, w, ROWS, COLS);
      }
      free(w); }

    /* ---- Crew N's sigma sweep, their exact stream: the subnormal curve ---- */
    { const int ROWS = 512, COLS = 4096, NG = COLS / UP_G;
      const double sigmas[4] = { 1.0, 0.1, 0.01, 0.002 };
      const double n_pub[4][3] = {   /* Crew N's published binary16 rows: UDEC12, U12, U16 */
          { 8.233169e-04, 4.036891e-04, 4.343945e-05 },
          { 8.228109e-04, 4.041046e-04, 3.588557e-04 },
          { 8.227359e-04, 4.583285e-04, 3.696854e-03 },
          { 8.231896e-04, 1.186158e-03, 2.158101e-02 } };
      float *w = (float *)malloc((size_t)ROWS * COLS * 4);
      printf("--- sigma sweep (Crew N's stream, 512 x 4096 gaussians) ---\n");
      for (int si = 0; si < 4; si++) {
          rs_ = 999331;
          for (int i = 0; i < ROWS * COLS; i++) w[i] = (float)(gaussd() * sigmas[si]);
          /* subnormal-or-zero fraction of the binary16 scales, Crew N's counting */
          uint8_t *cd = (uint8_t *)malloc((size_t)NG * 256); uint16_t *sc = (uint16_t *)malloc((size_t)NG * 2);
          long sub = 0, tot = 0;
          for (int r = 0; r < ROWS; r++) { up_quant_row(w + (size_t)r * COLS, COLS, 16, cd, sc);
              for (int g = 0; g < NG; g++) { tot++; if ((sc[g] & 0x7c00u) == 0) sub++; } }
          free(cd); free(sc);
          double subfrac = (double)sub / (double)tot;
          long dead = 0;
          double u12_16 = meas_uniform(w, ROWS, COLS, 12, 0, NULL, NULL, NULL);
          double u12_32 = meas_uniform(w, ROWS, COLS, 12, 1, NULL, NULL, NULL);
          double u16_16 = meas_uniform(w, ROWS, COLS, 16, 0, NULL, &dead, NULL);
          double u16_32 = meas_uniform(w, ROWS, COLS, 16, 1, NULL, NULL, NULL);
          double d12_16 = meas_udec(w, ROWS, COLS, 12, 0, NULL);
          double d16_32 = meas_udec(w, ROWS, COLS, 16, 1, NULL);
          printf("sigma %.3g: f16-subnormal-or-zero fraction %.4f | U12 f16 %.6e -> f32 %.6e | U16 f16 %.6e -> f32 %.6e | UDEC12 f16 %.6e | UDEC16 f32 %.6e\n",
                 sigmas[si], subfrac, u12_16, u12_32, u16_16, u16_32, d12_16, d16_32);
          csv_row("sigma-sweep", "U12", "binary16", u12_16, 0, ROWS * NG, subfrac);
          csv_row("sigma-sweep", "U12", "binary32", u12_32, 0, ROWS * NG, subfrac);
          csv_row("sigma-sweep", "U16", "binary16", u16_16, dead, ROWS * NG, subfrac);
          csv_row("sigma-sweep", "U16", "binary32", u16_32, 0, ROWS * NG, subfrac);
          csv_row("sigma-sweep", "UDEC12", "binary16", d12_16, 0, ROWS * NG, subfrac);
          csv_row("sigma-sweep", "UDEC16", "binary32", d16_32, 0, ROWS * NG, subfrac);
          CHECK(fabs(u12_16 - n_pub[si][1]) / n_pub[si][1] < 0.005, "sigma %.3g: U12 binary16 %.6e deviates from Crew N's published %.6e (stream mismatch?)", sigmas[si], u12_16, n_pub[si][1]);
          CHECK(fabs(u16_16 - n_pub[si][2]) / n_pub[si][2] < 0.005, "sigma %.3g: U16 binary16 %.6e deviates from Crew N's published %.6e (stream mismatch?)", sigmas[si], u16_16, n_pub[si][2]);
          CHECK(fabs(d12_16 - n_pub[si][0]) / n_pub[si][0] < 0.005, "sigma %.3g: UDEC12 binary16 %.6e deviates from Crew N's published %.6e (stream mismatch?)", sigmas[si], d12_16, n_pub[si][0]);
      }
      free(w); }

    /* ---- Qwen3 extracts: Crew M's tensors, Crew M's method ---- */
    if (argc > 2) {
        static const struct { const char *file; double u12_pub, u16_pub, ud16_pub; } FX[2] = {
            { "qwen3_kproj.bf16", 4.335e-4, 5.881e-4, 9.499e-5 },
            { "qwen3_gateproj.bf16", 4.312e-4, 4.946e-4, 9.436e-5 }
        };
        const int ROWS = 1024, COLS = 2048, N = ROWS * COLS;
        float *w = (float *)malloc((size_t)N * 4);
        uint16_t *raw = (uint16_t *)malloc((size_t)N * 2);
        for (int fi = 0; fi < 2; fi++) {
            char path[1200]; snprintf(path, sizeof path, "%s/%s", argv[2], FX[fi].file);
            FILE *f = fopen(path, "rb");
            if (!f) { printf("fidelity: %s not readable, Qwen3 section skipped for this tensor\n", path); continue; }
            size_t got = fread(raw, 2, (size_t)N, f); fclose(f);
            CHECK(got == (size_t)N, "fidelity %s: read %zu of %d values", FX[fi].file, got, N);
            if (got != (size_t)N) continue;
            for (int i = 0; i < N; i++) { uint32_t u = (uint32_t)raw[i] << 16; memcpy(w + i, &u, 4); }
            char nm[80]; snprintf(nm, sizeof nm, "qwen3-%s", fi == 0 ? "kproj" : "gateproj");
            /* harness validation against Crew M's published binary16 figures, before any f32 arm is believed */
            double u12 = meas_uniform(w, ROWS, COLS, 12, 0, NULL, NULL, NULL);
            double u16 = meas_uniform(w, ROWS, COLS, 16, 0, NULL, NULL, NULL);
            double d16 = meas_udec(w, ROWS, COLS, 16, 0, NULL);
            printf("harness check (%s): U12 f16 %.6e (Crew M %.6e), U16 f16 %.6e (Crew M %.6e), UDEC16 f16 %.6e (Crew M %.6e)\n",
                   FX[fi].file, u12, FX[fi].u12_pub, u16, FX[fi].u16_pub, d16, FX[fi].ud16_pub);
            CHECK(fabs(u12 - FX[fi].u12_pub) / FX[fi].u12_pub < 0.01, "Qwen3 %s: U12 binary16 deviates >1%% from Crew M", FX[fi].file);
            CHECK(fabs(u16 - FX[fi].u16_pub) / FX[fi].u16_pub < 0.01, "Qwen3 %s: U16 binary16 deviates >1%% from Crew M", FX[fi].file);
            CHECK(fabs(d16 - FX[fi].ud16_pub) / FX[fi].ud16_pub < 0.01, "Qwen3 %s: UDEC16 binary16 deviates >1%% from Crew M", FX[fi].file);
            run_dataset(nm, w, ROWS, COLS);
        }
        free(w); free(raw);
    } else printf("fidelity: Qwen3 section skipped (no data dir argument)\n");

    if (csv) fclose(csv);
    printf("u_uscale_test: %s\n", fails ? "FAILURES" : "all pass");
    return fails ? 1 : 0;
}
