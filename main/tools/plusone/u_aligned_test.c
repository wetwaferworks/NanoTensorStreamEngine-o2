/* u_aligned_test.c - Crew O battery for the persistent aligned-count
 * representation (u_aligned.h; Release Candidate Directive section 2).
 *
 * Sections:
 *   A. In-memory conversion and execution identity: every width x both
 *      scale formats x geometries (full groups, short last group,
 *      sub-group rows) x weight classes (normal, near-zero, extreme,
 *      zero-group). Counts are compared slot for slot against the
 *      per-code reference (ud_get), scales byte for byte, and the
 *      aligned lane's GEMV output is memcmp-compared against the packed
 *      fixed-point lane's (cb_fixp_gemv_auto / _f32) on identical
 *      quantized activations - bit-identity is the representation's
 *      defining claim, so it is proven, not sampled.
 *   B. Determinism: scalar vs dispatched aligned forms; row-partition
 *      invariance (the thread axis, structurally).
 *   C. Accounting and lifetime: exact byte figures per width, measured
 *      conversion time present, digest seal and mutation detection,
 *      structural refusal of truncated / corrupted descriptors at use
 *      (y sentinel-verified untouched).
 *   D. Explicit selection: ua_gemv_repr routes (packed == the packed
 *      lane, aligned == ua_gemv), refusal of a nonexistent
 *      representation, refusal of an aligned object against a different
 *      tensor's identity, sfmt confusion refused by name.
 *   E. Pack-level conversion (files in the argv tmpdir): valid controls
 *      at sfmt 1 and sfmt 2 with provenance and identity; hostile twins -
 *      payload byte flip (generation hash), NaN binary32 scale,
 *      out-of-range code, unsupported sfmt field - each refused at
 *      admission with the output object left zeroed; a missing tensor
 *      refused by name.
 *   F. Conversion timing attribution (Disposition A5, 2026-12-11):
 *      the ua_conv_timing phase breakdown - every phase present, the
 *      phases plus the named residual summing to the full-call total,
 *      conv_seconds proven equal to its widen-scope definition (widen
 *      + scales copy) and strictly contained in the total, admission
 *      zero in-memory and accounted in the pack form, and the report
 *      lines naming both scopes.
 *
 * Usage: u_aligned_test [tmpdir]   (default ".")
 * Prints a check count and fails loudly on the first class of error. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "u_aligned.h"

static int checks = 0, fails = 0;
static void expect(int ok, const char *what) {
    checks++;
    if (!ok) { printf("FAIL: %s\n", what); fails++; }
}

/* deterministic PRNG (splitmix64) + gaussian, house style */
static uint64_t rng_s;
static uint64_t rng_u(void) { rng_s += 0x9e3779b97f4a7c15ull; uint64_t z = rng_s; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
static float frand(void) { return (float)(rng_u() >> 40) / 16777216.f; }
static float gauss(void) { float u1 = frand(); if (u1 < 1e-9f) u1 = 1e-9f; float u2 = frand(); return sqrtf(-2.f * logf(u1)) * cosf(6.283185307179586f * u2); }

/* weight classes for section A */
enum { CLS_NORMAL, CLS_NEARZERO, CLS_EXTREME, CLS_ZEROGROUP, NCLS };
static const char *cls_names[NCLS] = { "normal", "near-zero", "extreme", "zero-group" };
static void fill_weights(float *w, int rows, int cols, int cls, uint64_t seed) {
    rng_s = seed;
    for (int r = 0; r < rows; r++) for (int k = 0; k < cols; k++) {
        float v = gauss();
        if (cls == CLS_NEARZERO) v *= 1e-5f;
        else if (cls == CLS_EXTREME) v *= 1e30f;
        else if (cls == CLS_ZEROGROUP && k >= UP_G && k < 2 * UP_G) v = 0.f;
        w[(size_t)r * cols + k] = v;
    }
}

/* one width x sfmt x geometry x class case: quantize, convert, verify
 * counts and scales exactly, verify GEMV bit-identity against the packed
 * lane at Q24 and Q16 over three activation vectors. */
static void case_inmemory(int bits, int sfmt, int rows, int cols, int cls) {
    char tag[256];
    snprintf(tag, sizeof tag, "A bits=%d sfmt=%d %dx%d %s", bits, sfmt, rows, cols, cls_names[cls]);
    int NG = (cols + UP_G - 1) / UP_G, GB = ud_gbytes(bits), spg = ud_sbytes_pg(sfmt);
    float *w = (float *)malloc((size_t)rows * cols * 4);
    uint8_t *codes = (uint8_t *)malloc((size_t)rows * NG * GB);
    void *scales = malloc((size_t)rows * NG * spg);
    fill_weights(w, rows, cols, cls, 0xC0FFEEull ^ (uint64_t)(bits * 131 + sfmt * 17 + rows * 7 + cols + cls));
    for (int r = 0; r < rows; r++) {
        if (sfmt == UD_SFMT_F32) ud_quant_row_f32(w + (size_t)r * cols, cols, bits, codes + (size_t)r * NG * GB, (float *)scales + (size_t)r * NG);
        else ud_quant_row(w + (size_t)r * cols, cols, bits, codes + (size_t)r * NG * GB, (uint16_t *)scales + (size_t)r * NG);
    }
    ud_tensor T; memset(&T, 0, sizeof T);
    snprintf(T.name, sizeof T.name, "case.tensor");
    T.rows = (uint32_t)rows; T.cols = (uint32_t)cols; T.ngr = (uint32_t)NG;
    T.cbytes = (uint64_t)rows * NG * GB; T.sbytes = (uint64_t)rows * NG * spg;
    ua_tensor A; char why[512];
    int rc = ua_convert(codes, scales, bits, sfmt, &T, &A, why, sizeof why);
    expect(rc == UA_OK, tag);
    if (rc != UA_OK) { printf("  (%s)\n", why); free(w); free(codes); free(scales); return; }
    /* counts, slot for slot against the per-code reference (padding slots
     * included: an admitted payload pads with the zero code, count 0) */
    int hmax = ud_hmax(bits), counts_ok = 1;
    for (int r = 0; r < rows && counts_ok; r++) for (int g = 0; g < NG && counts_ok; g++) {
        const uint8_t *gp = codes + ((size_t)r * NG + g) * GB;
        const int16_t *cg = A.counts + ((size_t)r * NG + g) * UP_G;
        for (int k = 0; k < UP_G; k++) if (cg[k] != (int16_t)((int)ud_get(bits, gp, k) - hmax)) counts_ok = 0;
    }
    expect(counts_ok, tag);
    expect(memcmp(A.scales, scales, (size_t)rows * NG * spg) == 0, tag);
    expect(A.counts_bytes == (uint64_t)rows * NG * 256 && A.scales_bytes == (uint64_t)rows * NG * spg &&
           A.packed_bytes == (uint64_t)rows * NG * (GB + spg) && ua_total_bytes(&A) == A.counts_bytes + A.scales_bytes, tag);
    expect(A.conv_seconds > 0.0 && ua_intact(&A), tag);
    /* GEMV bit-identity against the packed lane, same quantized x */
    float *x = (float *)malloc((size_t)cols * 4), *y1 = (float *)malloc((size_t)rows * 4), *y2 = (float *)malloc((size_t)rows * 4);
    int32_t *xq = (int32_t *)malloc((size_t)cols * 4);
    static const int shifts[2] = { 24, 16 };
    for (int si = 0; si < 2; si++) {
        for (int xv = 0; xv < 3; xv++) {
            rng_s = 0xBEEFull + (uint64_t)(si * 31 + xv);
            for (int k = 0; k < cols; k++) x[k] = xv == 0 ? gauss() : xv == 1 ? gauss() * 100.f : 0.f;
            cb_fixp_quantize(x, cols, shifts[si], xq, NULL);
            int64_t xqmax = 0;
            for (int k = 0; k < cols; k++) { int64_t v = xq[k] < 0 ? -(int64_t)xq[k] : (int64_t)xq[k]; if (v > xqmax) xqmax = v; }
            int r1, r2;
            if (sfmt == UD_SFMT_F32) {
                r1 = cb_fixp_gemv_auto_f32(codes, (const float *)scales, rows, cols, bits, xq, shifts[si], xqmax, y1);
                r2 = ua_fixp_gemv_auto_f32(A.counts, (const float *)A.scales, rows, cols, bits, xq, shifts[si], xqmax, y2);
            } else {
                r1 = cb_fixp_gemv_auto(codes, (const uint16_t *)scales, rows, cols, bits, xq, shifts[si], xqmax, y1);
                r2 = ua_fixp_gemv_auto(A.counts, (const uint16_t *)A.scales, rows, cols, bits, xq, shifts[si], xqmax, y2);
            }
            expect(r1 == CB_OK && r2 == CB_OK && memcmp(y1, y2, (size_t)rows * 4) == 0, tag);
            /* object-level entry, same activations */
            memset(y2, 0, (size_t)rows * 4);
            expect(ua_gemv(&A, x, shifts[si], y2, NULL, why, sizeof why) == UA_OK && memcmp(y1, y2, (size_t)rows * 4) == 0, tag);
        }
    }
    /* B: scalar vs dispatched, and row-partition invariance */
    {
        rng_s = 0xD15EA5Eull;
        for (int k = 0; k < cols; k++) x[k] = gauss();
        cb_fixp_quantize(x, cols, 24, xq, NULL);
        int64_t xqmax = 0;
        for (int k = 0; k < cols; k++) { int64_t v = xq[k] < 0 ? -(int64_t)xq[k] : (int64_t)xq[k]; if (v > xqmax) xqmax = v; }
        float *y3 = (float *)malloc((size_t)rows * 4);
        int ok;
        if (sfmt == UD_SFMT_F32) {
            ok = ua_fixp_gemv_f32(A.counts, (const float *)A.scales, rows, cols, bits, xq, 24, xqmax, y1) == CB_OK &&
                 ua_fixp_gemv_auto_f32(A.counts, (const float *)A.scales, rows, cols, bits, xq, 24, xqmax, y2) == CB_OK;
            if (rows > 1) { ua_fixp_gemv_raw_f32(A.counts, (const float *)A.scales, 1, cols, bits, xq, 24, y3); ua_fixp_gemv_raw_f32(A.counts + (size_t)NG * UP_G, (const float *)A.scales + NG, rows - 1, cols, bits, xq, 24, y3 + 1); }
        } else {
            ok = ua_fixp_gemv(A.counts, (const uint16_t *)A.scales, rows, cols, bits, xq, 24, xqmax, y1) == CB_OK &&
                 ua_fixp_gemv_auto(A.counts, (const uint16_t *)A.scales, rows, cols, bits, xq, 24, xqmax, y2) == CB_OK;
            if (rows > 1) { ua_fixp_gemv_raw(A.counts, (const uint16_t *)A.scales, 1, cols, bits, xq, 24, y3); ua_fixp_gemv_raw(A.counts + (size_t)NG * UP_G, (const uint16_t *)A.scales + NG, rows - 1, cols, bits, xq, 24, y3 + 1); }
        }
        expect(ok && memcmp(y1, y2, (size_t)rows * 4) == 0, tag);
        expect(rows <= 1 || memcmp(y2, y3, (size_t)rows * 4) == 0, tag);
        free(y3);
    }
    ua_free(&A);
    expect(A.counts == NULL && A.magic == 0, tag);
    free(w); free(codes); free(scales); free(x); free(y1); free(y2); free(xq);
}

/* ---- section C: accounting ratios, seal, structural refusals ---- */
static void section_c(void) {
    /* exact per-width byte ratios on one geometry */
    static const struct { int bits; double ratio; } R[3] = { { 8, 2.0 }, { 12, 4.0 / 3.0 }, { 16, 1.0 } };
    for (int i = 0; i < 3; i++) {
        int bits = R[i].bits, rows = 2, cols = 256, NG = 2, GB = ud_gbytes(bits);
        float *w = (float *)malloc((size_t)rows * cols * 4);
        uint8_t *codes = (uint8_t *)malloc((size_t)rows * NG * GB);
        uint16_t *scales = (uint16_t *)malloc((size_t)rows * NG * 2);
        fill_weights(w, rows, cols, CLS_NORMAL, 0xACC0ull + (uint64_t)bits);
        for (int r = 0; r < rows; r++) ud_quant_row(w + (size_t)r * cols, cols, bits, codes + (size_t)r * NG * GB, scales + (size_t)r * NG);
        ud_tensor T; memset(&T, 0, sizeof T); snprintf(T.name, sizeof T.name, "acct");
        T.rows = (uint32_t)rows; T.cols = (uint32_t)cols; T.ngr = (uint32_t)NG;
        T.cbytes = (uint64_t)rows * NG * GB; T.sbytes = (uint64_t)rows * NG * 2;
        ua_tensor A; char why[512];
        expect(ua_convert(codes, scales, bits, UD_SFMT_F16, &T, &A, why, sizeof why) == UA_OK, "C: convert for accounting");
        double got = (double)A.counts_bytes / (double)((uint64_t)rows * NG * GB);
        expect(fabs(got - R[i].ratio) < 1e-12, "C: counts byte ratio per width (2x / 4/3x / 1x)");
        expect(A.scales_bytes == (uint64_t)rows * NG * 2 && A.packed_bytes == (uint64_t)rows * NG * (GB + 2), "C: scales and packed byte accounting");
        /* seal: intact after conversion; a one-byte mutation in either
         * buffer breaks it; restoring the byte restores it */
        expect(ua_intact(&A), "C: digest seal intact after conversion");
        A.counts[5] ^= 1;
        expect(!ua_intact(&A), "C: counts mutation detected by the seal");
        A.counts[5] ^= 1;
        ((uint8_t *)A.scales)[0] ^= 1;
        expect(!ua_intact(&A), "C: scales mutation detected by the seal");
        ((uint8_t *)A.scales)[0] ^= 1;
        expect(ua_intact(&A), "C: seal intact again after restoration");
        /* structural refusals at use: truncated descriptor, dead magic,
         * sfmt confusion - each refused, y untouched (sentinel) */
        float x[256], y[2];
        rng_s = 0x57A7ull; for (int k = 0; k < cols; k++) x[k] = gauss();
        ua_tensor B = A;   /* shallow copy: same buffers, edited descriptor */
        B.ncounts -= UP_G;
        y[0] = y[1] = -777.f;
        expect(ua_gemv(&B, x, 0, y, NULL, why, sizeof why) == UA_ERR_STRUCT && y[0] == -777.f && y[1] == -777.f, "C: truncated counts descriptor refused at use, y untouched");
        expect(strstr(why, "truncated") != NULL, "C: truncation refusal names the cause");
        B = A; B.magic = 0;
        expect(ua_gemv(&B, x, 0, y, NULL, why, sizeof why) == UA_ERR_STRUCT, "C: dead-magic descriptor refused at use");
        B = A; B.sfmt = 3;
        expect(ua_gemv(&B, x, 0, y, NULL, why, sizeof why) == UA_ERR_STRUCT && strstr(why, "scale format 3") != NULL, "C: sfmt confusion refused by name at use");
        ua_free(&A);
        free(w); free(codes); free(scales);
    }
    /* converter refusals: width and sfmt named, output zeroed */
    {
        ud_tensor T; memset(&T, 0, sizeof T); snprintf(T.name, sizeof T.name, "x");
        T.rows = 1; T.cols = 128; T.ngr = 1; T.cbytes = 192; T.sbytes = 2;
        uint8_t codes[192] = { 0 }; uint16_t scales[1] = { 0x3c00 };
        ua_tensor A; char why[512];
        memset(&A, 0xAA, sizeof A);
        expect(ua_convert(codes, scales, 7, UD_SFMT_F16, &T, &A, why, sizeof why) == UA_ERR_WIDTH && A.counts == NULL, "C: converter refuses width 7 by name, no object");
        memset(&A, 0xAA, sizeof A);
        expect(ua_convert(codes, scales, 12, 9, &T, &A, why, sizeof why) == UA_ERR_SFMT && A.counts == NULL && strstr(why, "scale format 9") != NULL, "C: converter refuses sfmt 9 by name, no object");
    }
}

/* ---- section D: explicit selection ---- */
static void section_d(void) {
    int bits = 12, rows = 3, cols = 640, NG = (cols + UP_G - 1) / UP_G, GB = ud_gbytes(bits);
    float *w = (float *)malloc((size_t)rows * cols * 4);
    uint8_t *codes = (uint8_t *)malloc((size_t)rows * NG * GB);
    uint16_t *scales = (uint16_t *)malloc((size_t)rows * NG * 2);
    fill_weights(w, rows, cols, CLS_NORMAL, 0x5EED12ull);
    for (int r = 0; r < rows; r++) ud_quant_row(w + (size_t)r * cols, cols, bits, codes + (size_t)r * NG * GB, scales + (size_t)r * NG);
    ud_tensor T; memset(&T, 0, sizeof T); snprintf(T.name, sizeof T.name, "sel.tensor");
    T.rows = (uint32_t)rows; T.cols = (uint32_t)cols; T.ngr = (uint32_t)NG;
    T.cbytes = (uint64_t)rows * NG * GB; T.sbytes = (uint64_t)rows * NG * 2;
    ua_tensor A; char why[512];
    expect(ua_convert(codes, scales, bits, UD_SFMT_F16, &T, &A, why, sizeof why) == UA_OK, "D: convert for selection");
    float *x = (float *)malloc((size_t)cols * 4), *yp = (float *)malloc((size_t)rows * 4),
          *ya = (float *)malloc((size_t)rows * 4), *yr = (float *)malloc((size_t)rows * 4);
    rng_s = 0xD00Dull; for (int k = 0; k < cols; k++) x[k] = gauss();
    int32_t *xq = (int32_t *)malloc((size_t)cols * 4);
    cb_fixp_quantize(x, cols, 24, xq, NULL);
    int64_t xqmax = 0;
    for (int k = 0; k < cols; k++) { int64_t v = xq[k] < 0 ? -(int64_t)xq[k] : (int64_t)xq[k]; if (v > xqmax) xqmax = v; }
    expect(cb_fixp_gemv_auto(codes, scales, rows, cols, bits, xq, 24, xqmax, yr) == CB_OK, "D: packed lane reference");
    expect(ua_gemv_repr(UA_REPR_PACKED, NULL, codes, scales, bits, UD_SFMT_F16, rows, cols, x, 0, yp, NULL, why, sizeof why) == UA_OK &&
           memcmp(yp, yr, (size_t)rows * 4) == 0, "D: PACKED selection == the packed lane");
    expect(ua_gemv_repr(UA_REPR_ALIGNED, &A, codes, scales, bits, UD_SFMT_F16, rows, cols, x, 0, ya, NULL, why, sizeof why) == UA_OK &&
           memcmp(ya, yr, (size_t)rows * 4) == 0, "D: ALIGNED selection == the packed lane's output bits");
    expect(ua_gemv_repr(99, &A, codes, scales, bits, UD_SFMT_F16, rows, cols, x, 0, ya, NULL, why, sizeof why) == UA_ERR_ARG, "D: nonexistent representation refused, none substituted");
    expect(ua_gemv_repr(UA_REPR_ALIGNED, &A, codes, scales, 16, UD_SFMT_F16, rows, cols, x, 0, ya, NULL, why, sizeof why) == UA_ERR_ARG &&
           strstr(why, "its own tensor") != NULL, "D: aligned object refused against a different width's identity");
    expect(ua_gemv_repr(UA_REPR_ALIGNED, &A, codes, scales, bits, UD_SFMT_F32, rows, cols, x, 0, ya, NULL, why, sizeof why) == UA_ERR_ARG, "D: aligned object refused under the other sfmt's identity");
    ua_free(&A);
    free(w); free(codes); free(scales); free(x); free(yp); free(ya); free(yr); free(xq);
}

/* ---- section E: pack fixtures (writer mirrors u_dec_test.c) ---- */
static int write_pack(const char *path, int bits, int sfmt, int sabotage) {
    /* sabotage: 0 none, 1 flip one payload byte after gen, 2 NaN f32 scale,
     * 3 out-of-range code (gen recomputed: only the range check can catch) */
    static const struct { const char *name; int rows, cols; } TS[2] = { { "test.alpha", 4, 256 }, { "test.beta", 3, 640 } };
    ud_tensor T[2]; uint8_t *cd[2]; void *sc[2];
    int GB = ud_gbytes(bits), spg = ud_sbytes_pg(sfmt);
    if (spg < 0) spg = 2;   /* the sfmt-9 fixture: payload laid out as binary16; the header's declared format is what ud_open refuses */
    uint64_t tw = 0, tg = 0;
    for (int i = 0; i < 2; i++) {
        memset(&T[i], 0, sizeof T[i]); snprintf(T[i].name, sizeof T[i].name, "%s", TS[i].name);
        T[i].rows = (uint32_t)TS[i].rows; T[i].cols = (uint32_t)TS[i].cols; T[i].ngr = (uint32_t)((TS[i].cols + UP_G - 1) / UP_G);
        cd[i] = (uint8_t *)malloc((size_t)T[i].rows * T[i].ngr * (size_t)GB);
        sc[i] = malloc((size_t)T[i].rows * T[i].ngr * (size_t)spg);
        float *w = (float *)malloc((size_t)TS[i].rows * TS[i].cols * 4);
        fill_weights(w, TS[i].rows, TS[i].cols, CLS_NORMAL, 0xF17Eull + (uint64_t)(bits * 7 + sfmt + i));
        for (int r = 0; r < TS[i].rows; r++) {
            if (sfmt == UD_SFMT_F32) ud_quant_row_f32(w + (size_t)r * TS[i].cols, TS[i].cols, bits, cd[i] + (size_t)r * T[i].ngr * GB, (float *)sc[i] + (size_t)r * T[i].ngr);
            else ud_quant_row(w + (size_t)r * TS[i].cols, TS[i].cols, bits, cd[i] + (size_t)r * T[i].ngr * GB, (uint16_t *)sc[i] + (size_t)r * T[i].ngr);
        }
        free(w);
        tw += (uint64_t)T[i].rows * T[i].cols; tg += (uint64_t)T[i].rows * T[i].ngr;
    }
    if (sabotage == 2 && sfmt == UD_SFMT_F32) { float nanv = NAN; memcpy(sc[0], &nanv, 4); }
    if (sabotage == 3) { /* code 2*hmax+5 in tensor 0, group 0, slot 0 (range check only) */
        if (bits == 8) cd[0][0] = (uint8_t)(2 * ud_hmax(bits) + 5);
        else if (bits == 12) udec12_put(cd[0], 0, (unsigned)(2 * ud_hmax(bits) + 5));
        else udec16_put(cd[0], 0, (unsigned)(2 * ud_hmax(bits) + 5));
    }
    uint64_t hdr = ud_hdr_size(2, T), body = ud_al(hdr), pos = body;
    for (int i = 0; i < 2; i++) {
        T[i].coff = pos; T[i].cbytes = (uint64_t)T[i].rows * T[i].ngr * (uint64_t)GB; pos = ud_al(pos + T[i].cbytes);
        T[i].soff = pos; T[i].sbytes = (uint64_t)T[i].rows * T[i].ngr * (uint64_t)spg; pos = ud_al(pos + T[i].sbytes);
    }
    uint64_t gen = ud_gen_prefix(bits, 2, T);
    for (int i = 0; i < 2; i++) { gen = up_fnv(gen, cd[i], (size_t)T[i].cbytes); gen = up_fnv(gen, sc[i], (size_t)T[i].sbytes); }
    if (sabotage == 1) cd[1][10] ^= 0x01;   /* after gen: only the hash can catch it */
    FILE *f = fopen(path, "wb"); if (!f) { for (int i = 0; i < 2; i++) { free(cd[i]); free(sc[i]); } return -1; }
    uint32_t u32; uint64_t u64;
    fwrite("NQ2\0", 4, 1, f);
    u32 = 3; fwrite(&u32, 4, 1, f); u32 = UP_G; fwrite(&u32, 4, 1, f); u32 = (uint32_t)(1u << bits); fwrite(&u32, 4, 1, f);
    fwrite(&tw, 8, 1, f); fwrite(&tg, 8, 1, f); u32 = 2; fwrite(&u32, 4, 1, f);
    for (int i = 0; i < 2; i++) { u64 = (uint64_t)T[i].rows * T[i].ngr; fwrite(&u64, 8, 1, f); }
    fwrite(&gen, 8, 1, f);
    u32 = UD_FLAG_DECIMAL; fwrite(&u32, 4, 1, f);
    u32 = (uint32_t)bits; fwrite(&u32, 4, 1, f); u32 = (uint32_t)ud_hmax(bits); fwrite(&u32, 4, 1, f); fwrite(&u32, 4, 1, f);
    u32 = (uint32_t)sfmt; fwrite(&u32, 4, 1, f); u32 = UP_ALIGN; fwrite(&u32, 4, 1, f); u32 = 0; fwrite(&u32, 4, 1, f);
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
    return 0;
}

static void case_pack(const char *dir, int bits, int sfmt) {
    char path[1024], tag[256];
    snprintf(path, sizeof path, "%s/ua-pack-%d-%d.nq2", dir, bits, sfmt);
    snprintf(tag, sizeof tag, "E valid pack bits=%d sfmt=%d", bits, sfmt);
    expect(write_pack(path, bits, sfmt, 0) == 0, tag);
    ud_pack P; char why[512];
    expect(ud_open(&P, path, why, sizeof why) == 0, tag);
    uint64_t gen = P.gen; ud_close(&P);
    ua_tensor A;
    expect(ua_convert_pack(path, "test.beta", &A, why, sizeof why) == UA_OK, tag);
    expect(A.src_gen == gen && A.bits == bits && A.sfmt == sfmt && strcmp(A.src_name, "test.beta") == 0 &&
           strcmp(A.src_path, path) == 0 && ua_intact(&A), tag);
    /* identity on the pack's own payload, through the admitted read */
    expect(ud_open(&P, path, why, sizeof why) == 0, tag);
    const ud_tensor *T = ud_find(&P, "test.beta");
    uint8_t *codes = NULL; void *scales = NULL;
    { uint8_t *raw_s = NULL; expect(ud_read_tensor_raw(&P, T, &codes, &raw_s) == 0, tag); scales = raw_s; }
    float *x = (float *)malloc((size_t)T->cols * 4), *y1 = (float *)malloc((size_t)T->rows * 4), *y2 = (float *)malloc((size_t)T->rows * 4);
    rng_s = 0x9AC0ull ^ (uint64_t)(bits * 3 + sfmt);
    memset(x, 0, (size_t)T->cols * 4);
    for (uint32_t k = 0; k < T->cols; k++) x[k] = gauss();
    int32_t *xq = (int32_t *)malloc((size_t)T->cols * 4);
    cb_fixp_quantize(x, (int)T->cols, 24, xq, NULL);
    int64_t xqmax = 0;
    for (uint32_t k = 0; k < T->cols; k++) { int64_t v = xq[k] < 0 ? -(int64_t)xq[k] : (int64_t)xq[k]; if (v > xqmax) xqmax = v; }
    int r1, r2;
    if (sfmt == UD_SFMT_F32) {
        /* the stored scales ARE binary32 here */
        r1 = cb_fixp_gemv_auto_f32(codes, (const float *)scales, (int)T->rows, (int)T->cols, bits, xq, 24, xqmax, y1);
        r2 = ua_fixp_gemv_auto_f32(A.counts, (const float *)A.scales, (int)T->rows, (int)T->cols, bits, xq, 24, xqmax, y2);
    } else {
        r1 = cb_fixp_gemv_auto(codes, (const uint16_t *)scales, (int)T->rows, (int)T->cols, bits, xq, 24, xqmax, y1);
        r2 = ua_fixp_gemv_auto(A.counts, (const uint16_t *)A.scales, (int)T->rows, (int)T->cols, bits, xq, 24, xqmax, y2);
    }
    expect(r1 == CB_OK && r2 == CB_OK && memcmp(y1, y2, (size_t)T->rows * 4) == 0, tag);
    free(codes); free(scales); free(x); free(y1); free(y2); free(xq);
    ud_close(&P);
    ua_free(&A);
    /* missing tensor refused by name */
    expect(ua_convert_pack(path, "test.gamma", &A, why, sizeof why) == UA_ERR_ARG && A.counts == NULL &&
           strstr(why, "test.gamma") != NULL, "E: missing tensor refused by name, no object");
    remove(path);
}

static void case_pack_hostile(const char *dir) {
    char path[1024]; char why[512]; ua_tensor A;
    /* payload byte flip: generation hash refuses at admission */
    snprintf(path, sizeof path, "%s/ua-pack-flip.nq2", dir);
    expect(write_pack(path, 12, UD_SFMT_F16, 1) == 0, "E hostile: write flipped pack");
    memset(&A, 0xAA, sizeof A);
    expect(ua_convert_pack(path, "test.alpha", &A, why, sizeof why) == UA_ERR_ADMIT && A.counts == NULL &&
           strstr(why, "generation hash") != NULL, "E hostile: flipped payload refused at admission, no object");
    remove(path);
    /* NaN binary32 scale */
    snprintf(path, sizeof path, "%s/ua-pack-nan.nq2", dir);
    expect(write_pack(path, 16, UD_SFMT_F32, 2) == 0, "E hostile: write NaN-scale pack");
    memset(&A, 0xAA, sizeof A);
    expect(ua_convert_pack(path, "test.alpha", &A, why, sizeof why) == UA_ERR_ADMIT && A.counts == NULL &&
           strstr(why, "not finite") != NULL, "E hostile: NaN scale refused at admission, no object");
    remove(path);
    /* out-of-range code, gen recomputed: the range check refuses */
    snprintf(path, sizeof path, "%s/ua-pack-range.nq2", dir);
    expect(write_pack(path, 12, UD_SFMT_F16, 3) == 0, "E hostile: write out-of-range pack");
    memset(&A, 0xAA, sizeof A);
    expect(ua_convert_pack(path, "test.alpha", &A, why, sizeof why) == UA_ERR_ADMIT && A.counts == NULL &&
           strstr(why, "outside the UDEC12 range") != NULL, "E hostile: out-of-range code refused at admission, no object");
    remove(path);
    /* unsupported sfmt field: refused by name at open */
    snprintf(path, sizeof path, "%s/ua-pack-sfmt9.nq2", dir);
    expect(write_pack(path, 12, 9, 0) == 0, "E hostile: write sfmt-9 pack");
    memset(&A, 0xAA, sizeof A);
    expect(ua_convert_pack(path, "test.alpha", &A, why, sizeof why) == UA_ERR_ADMIT && A.counts == NULL &&
           strstr(why, "scale format 9") != NULL, "E hostile: sfmt 9 refused by name at admission, no object");
    remove(path);
}

/* ---- section F: conversion timing attribution (Disposition A5) ---- */
static void check_timing(const ua_tensor *A, int pack_form, const char *tag) {
    const ua_conv_timing *T = &A->timing;
    double named = T->admission_seconds + T->alloc_seconds + T->widen_seconds +
                   T->scales_copy_seconds + T->digest_seconds;
    expect(T->total_seconds > 0, tag);
    expect(T->widen_seconds > 0 && T->digest_seconds > 0, tag);
    expect(T->alloc_seconds >= 0 && T->scales_copy_seconds >= 0 && T->residual_seconds >= 0, tag);
    if (pack_form) expect(T->admission_seconds >= 0, tag);
    else expect(T->admission_seconds == 0, tag);
    /* the phases plus the named residual ARE the total */
    expect(fabs(named + T->residual_seconds - T->total_seconds) <= 1e-9 * (T->total_seconds + 1), tag);
    /* conv_seconds is exactly its widen-scope definition */
    expect(fabs(A->conv_seconds - (T->widen_seconds + T->scales_copy_seconds)) <=
           1e-12 * (A->conv_seconds + 1), tag);
    /* and the widen scope is strictly contained in the full call */
    expect(T->total_seconds >= A->conv_seconds && T->digest_seconds > 0, tag);
    char buf[2048];
    expect(ua_timing_report(A, buf, sizeof buf) > 0 &&
           strstr(buf, "TOTAL (full call)") != NULL &&
           strstr(buf, "widen-scope subtotal") != NULL &&
           strstr(buf, "NOT the full conversion price") != NULL, tag);
}
static void section_f(const char *dir) {
    /* in-memory form */
    const int rows = 64, cols = 4096, bits = 12, sfmt = UD_SFMT_F16;
    int NG = (cols + UP_G - 1) / UP_G, GB = ud_gbytes(bits), spg = ud_sbytes_pg(sfmt);
    float *w = (float *)malloc((size_t)rows * cols * 4);
    uint8_t *codes = (uint8_t *)malloc((size_t)rows * NG * GB);
    uint16_t *scales = (uint16_t *)malloc((size_t)rows * NG * 2);
    fill_weights(w, rows, cols, CLS_NORMAL, 0x71E5ull);
    for (int r = 0; r < rows; r++)
        ud_quant_row(w + (size_t)r * cols, cols, bits, codes + (size_t)r * NG * GB, scales + (size_t)r * NG);
    ud_tensor T; memset(&T, 0, sizeof T);
    snprintf(T.name, sizeof T.name, "timing.tensor");
    T.rows = (uint32_t)rows; T.cols = (uint32_t)cols; T.ngr = (uint32_t)NG;
    T.cbytes = (uint64_t)rows * NG * GB; T.sbytes = (uint64_t)rows * NG * spg;
    ua_tensor A; char why[512];
    expect(ua_convert(codes, scales, bits, sfmt, &T, &A, why, sizeof why) == UA_OK, "F in-memory convert");
    check_timing(&A, 0, "F in-memory timing attribution");
    ua_free(&A);
    free(w); free(codes); free(scales);
    /* pack form */
    char path[1024];
    snprintf(path, sizeof path, "%s/ua-pack-timing.nq2", dir);
    expect(write_pack(path, 12, UD_SFMT_F16, 0) == 0, "F pack: write fixture");
    expect(ua_convert_pack(path, "test.beta", &A, why, sizeof why) == UA_OK, "F pack convert");
    check_timing(&A, 1, "F pack timing attribution");
    ua_free(&A);
    remove(path);
}

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : ".";
    static const int geoms[][2] = { { 3, 4096 }, { 2, 1000 }, { 1, 128 }, { 4, 37 }, { 5, 6656 } };
    for (int bits_i = 0; bits_i < 3; bits_i++) {
        int bits = bits_i == 0 ? 8 : bits_i == 1 ? 12 : 16;
        for (int sfmt = 1; sfmt <= 2; sfmt++)
            for (unsigned gi = 0; gi < sizeof geoms / sizeof geoms[0]; gi++)
                for (int cls = 0; cls < NCLS; cls++)
                    case_inmemory(bits, sfmt, geoms[gi][0], geoms[gi][1], cls);
    }
    section_c();
    section_d();
    case_pack(dir, 12, UD_SFMT_F16);
    case_pack(dir, 16, UD_SFMT_F32);
    case_pack(dir, 8, UD_SFMT_F16);
    case_pack_hostile(dir);
    section_f(dir);
    printf("u_aligned_test: %d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
