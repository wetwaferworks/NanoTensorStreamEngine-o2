/* u_admit_test.c - Crew A2 battery for the admit-once verified-pack
 * handle and batch conversion (u_aligned.h; Morning Technical
 * Disposition items A3 and A4, 2026-12-11).
 *
 * Sections:
 *   A. Admit-once, proven by call counting: ua_admission_count() moves
 *      by exactly one for a handle's admission and not at all across
 *      per-tensor handle conversions and a full batch conversion; the
 *      legacy ua_convert_pack wrapper pays one admission per call, as
 *      documented. Provenance fields are pinned against an independent
 *      open of the same pack.
 *   B. Byte identity: batch conversion output == the handle's
 *      per-tensor output == the legacy per-tensor path's output ==
 *      the in-memory converter over the admitted read (counts and
 *      scales by memcmp, seals and accounting equal), at sfmt 1 and
 *      sfmt 2; one batch output also executes bit-identically to the
 *      packed lane.
 *   C. Immutability and forge resistance: post-issue edits to the
 *      handle's provenance, to the embedded descriptor, and to the
 *      issue serial are refused at use by name; a hand-assembled
 *      handle over a genuinely opened (but never deep-checked)
 *      descriptor is refused; zeroed, closed and null handles are
 *      refused; the genuine handle is unaffected by tampered copies.
 *   D. Refusal paths: a payload-flipped pack and a NaN-scale pack are
 *      refused at admission with the handle left zeroed and the
 *      admission count unmoved; a missing file is refused; a missing
 *      tensor is refused by name through a live handle.
 *   E. Modification after verification: the admitted file is rewritten
 *      (payload byte flipped, same size); conversions through the
 *      handle and the batch are refused UA_ERR_CHANGED, outputs
 *      zeroed; re-admitting the rewritten file refuses it at
 *      admission on the generation hash - the remedy is a fresh
 *      admission, and it does not rescue tampered bytes.
 *   F. Batch accounting: the report's counts, byte totals and phase
 *      times reconcile with the per-tensor outputs and the handle.
 *
 * Usage: u_admit_test [tmpdir]   (default ".")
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
static void fill_weights(float *w, int rows, int cols, uint64_t seed) {
    rng_s = seed;
    for (int r = 0; r < rows; r++) for (int k = 0; k < cols; k++) w[(size_t)r * cols + k] = gauss();
}

/* ---- pack fixtures: three tensors, writer mirrors u_aligned_test.c ---- */
static const struct { const char *name; int rows, cols; } TS[3] = {
    { "test.alpha", 4, 256 }, { "test.beta", 3, 640 }, { "test.gamma", 2, 128 }
};
#define NTEN 3
static int write_pack3(const char *path, int bits, int sfmt, int sabotage) {
    /* sabotage: 0 none, 1 flip one payload byte after gen, 2 NaN f32 scale */
    ud_tensor T[NTEN]; uint8_t *cd[NTEN]; void *sc[NTEN];
    int GB = ud_gbytes(bits), spg = ud_sbytes_pg(sfmt);
    uint64_t tw = 0, tg = 0;
    for (int i = 0; i < NTEN; i++) {
        memset(&T[i], 0, sizeof T[i]); snprintf(T[i].name, sizeof T[i].name, "%s", TS[i].name);
        T[i].rows = (uint32_t)TS[i].rows; T[i].cols = (uint32_t)TS[i].cols; T[i].ngr = (uint32_t)((TS[i].cols + UP_G - 1) / UP_G);
        cd[i] = (uint8_t *)malloc((size_t)T[i].rows * T[i].ngr * (size_t)GB);
        sc[i] = malloc((size_t)T[i].rows * T[i].ngr * (size_t)spg);
        float *w = (float *)malloc((size_t)TS[i].rows * TS[i].cols * 4);
        fill_weights(w, TS[i].rows, TS[i].cols, 0xAD017ull + (uint64_t)(bits * 7 + sfmt + i));
        for (int r = 0; r < TS[i].rows; r++) {
            if (sfmt == UD_SFMT_F32) ud_quant_row_f32(w + (size_t)r * TS[i].cols, TS[i].cols, bits, cd[i] + (size_t)r * T[i].ngr * GB, (float *)sc[i] + (size_t)r * T[i].ngr);
            else ud_quant_row(w + (size_t)r * TS[i].cols, TS[i].cols, bits, cd[i] + (size_t)r * T[i].ngr * GB, (uint16_t *)sc[i] + (size_t)r * T[i].ngr);
        }
        free(w);
        tw += (uint64_t)T[i].rows * T[i].cols; tg += (uint64_t)T[i].rows * T[i].ngr;
    }
    if (sabotage == 2 && sfmt == UD_SFMT_F32) { float nanv = NAN; memcpy(sc[0], &nanv, 4); }
    uint64_t hdr = ud_hdr_size(NTEN, T), body = ud_al(hdr), pos = body;
    for (int i = 0; i < NTEN; i++) {
        T[i].coff = pos; T[i].cbytes = (uint64_t)T[i].rows * T[i].ngr * (uint64_t)GB; pos = ud_al(pos + T[i].cbytes);
        T[i].soff = pos; T[i].sbytes = (uint64_t)T[i].rows * T[i].ngr * (uint64_t)spg; pos = ud_al(pos + T[i].sbytes);
    }
    uint64_t gen = ud_gen_prefix(bits, NTEN, T);
    for (int i = 0; i < NTEN; i++) { gen = up_fnv(gen, cd[i], (size_t)T[i].cbytes); gen = up_fnv(gen, sc[i], (size_t)T[i].sbytes); }
    if (sabotage == 1) cd[1][10] ^= 0x01;   /* after gen: only the hash can catch it */
    FILE *f = fopen(path, "wb"); if (!f) { for (int i = 0; i < NTEN; i++) { free(cd[i]); free(sc[i]); } return -1; }
    uint32_t u32; uint64_t u64;
    fwrite("NQ2\0", 4, 1, f);
    u32 = 3; fwrite(&u32, 4, 1, f); u32 = UP_G; fwrite(&u32, 4, 1, f); u32 = (uint32_t)(1u << bits); fwrite(&u32, 4, 1, f);
    fwrite(&tw, 8, 1, f); fwrite(&tg, 8, 1, f); u32 = NTEN; fwrite(&u32, 4, 1, f);
    for (int i = 0; i < NTEN; i++) { u64 = (uint64_t)T[i].rows * T[i].ngr; fwrite(&u64, 8, 1, f); }
    fwrite(&gen, 8, 1, f);
    u32 = UD_FLAG_DECIMAL; fwrite(&u32, 4, 1, f);
    u32 = (uint32_t)bits; fwrite(&u32, 4, 1, f); u32 = (uint32_t)ud_hmax(bits); fwrite(&u32, 4, 1, f); fwrite(&u32, 4, 1, f);
    u32 = (uint32_t)sfmt; fwrite(&u32, 4, 1, f); u32 = UP_ALIGN; fwrite(&u32, 4, 1, f); u32 = 0; fwrite(&u32, 4, 1, f);
    fwrite(&body, 8, 1, f);
    for (int i = 0; i < NTEN; i++) {
        uint16_t L = (uint16_t)strlen(T[i].name); fwrite(&L, 2, 1, f); fwrite(T[i].name, L, 1, f);
        fwrite(&T[i].rows, 4, 1, f); fwrite(&T[i].cols, 4, 1, f); fwrite(&T[i].ngr, 4, 1, f);
        fwrite(&T[i].coff, 8, 1, f); fwrite(&T[i].cbytes, 8, 1, f); fwrite(&T[i].soff, 8, 1, f); fwrite(&T[i].sbytes, 8, 1, f);
    }
    static const uint8_t Z[256] = { 0 };
    uint64_t at = hdr;
    for (int i = 0; i < NTEN; i++) {
        while (at < T[i].coff) { uint64_t chunk = T[i].coff - at < 256 ? T[i].coff - at : 256; fwrite(Z, 1, (size_t)chunk, f); at += chunk; }
        fwrite(cd[i], 1, (size_t)T[i].cbytes, f); at += T[i].cbytes;
        while (at < T[i].soff) { uint64_t chunk = T[i].soff - at < 256 ? T[i].soff - at : 256; fwrite(Z, 1, (size_t)chunk, f); at += chunk; }
        fwrite(sc[i], 1, (size_t)T[i].sbytes, f); at += T[i].sbytes;
        free(cd[i]); free(sc[i]);
    }
    fclose(f);
    return 0;
}

/* two sealed aligned tensors are the same widening of the same source */
static int same_tensor(const ua_tensor *a, const ua_tensor *b) {
    return a->bits == b->bits && a->sfmt == b->sfmt && a->rows == b->rows && a->cols == b->cols &&
           a->ncounts == b->ncounts && a->nscales == b->nscales && a->digest == b->digest &&
           a->src_gen == b->src_gen && a->counts_bytes == b->counts_bytes &&
           a->scales_bytes == b->scales_bytes && a->packed_bytes == b->packed_bytes &&
           strcmp(a->src_name, b->src_name) == 0 && strcmp(a->src_path, b->src_path) == 0 &&
           memcmp(a->counts, b->counts, (size_t)a->ncounts * sizeof(int16_t)) == 0 &&
           memcmp(a->scales, b->scales, (size_t)a->nscales * (size_t)ud_sbytes_pg(a->sfmt)) == 0;
}

/* ---- sections A + B + F on one fixture ---- */
static void flow_abf(const char *dir, int bits, int sfmt) {
    char path[1024], tag[256], why[512];
    snprintf(path, sizeof path, "%s/vp-flow-%d-%d.nq2", dir, bits, sfmt);
    snprintf(tag, sizeof tag, "A/B/F bits=%d sfmt=%d", bits, sfmt);
    expect(write_pack3(path, bits, sfmt, 0) == 0, tag);

    /* provenance reference: an independent open of the same pack */
    ud_pack P;
    expect(ud_open(&P, path, why, sizeof why) == 0, tag);
    uint64_t gen = P.gen, fsize = P.fsize;
    ud_close(&P);

    /* A: one admission for the handle; conversions pay none */
    uint64_t c0 = ua_admission_count();
    ua_vpack H;
    expect(ua_vp_admit(path, &H, why, sizeof why) == UA_OK, tag);
    expect(ua_admission_count() == c0 + 1, "A: handle admission counted exactly once");
    expect(H.gen == gen && H.fsize == fsize && H.serial > 0 && H.admit_seconds > 0.0 &&
           strcmp(H.path, path) == 0 && ua_vp_count(&H) == NTEN &&
           ua_vp_pack(&H) == &H.P && ua_vp_pack(&H)->gen == gen, "A: handle provenance matches the pack");
    ua_tensor V[NTEN];
    for (int i = 0; i < NTEN; i++)
        expect(ua_vp_convert(&H, TS[i].name, &V[i], NULL, why, sizeof why) == UA_OK, tag);
    expect(ua_admission_count() == c0 + 1, "A: per-tensor handle conversions run no admission");

    /* F: batch through the same handle, accounting reconciles */
    ua_tensor B[NTEN]; ua_batch_report rep;
    expect(ua_convert_batch(&H, B, &rep, why, sizeof why) == UA_OK, tag);
    expect(ua_admission_count() == c0 + 1, "A: batch conversion runs no admission");
    expect(rep.ntensors == NTEN && rep.converted == NTEN && rep.refused == 0, "F: batch counts");
    expect(rep.admit_seconds == H.admit_seconds && rep.read_seconds > 0.0 && rep.total_seconds > 0.0,
           "F: batch phase times present, admission is the handle's");
    {
        double widen = 0.0; uint64_t cb = 0, sb = 0, pb = 0;
        for (int i = 0; i < NTEN; i++) { widen += B[i].conv_seconds; cb += B[i].counts_bytes; sb += B[i].scales_bytes; pb += B[i].packed_bytes; }
        expect(fabs(rep.widen_seconds - widen) < 1e-9 && rep.counts_bytes == cb &&
               rep.scales_bytes == sb && rep.packed_bytes == pb, "F: batch accounting reconciles with the per-tensor outputs");
    }

    /* B: byte identity - batch == handle per-tensor == legacy == in-memory */
    for (int i = 0; i < NTEN; i++) {
        expect(same_tensor(&B[i], &V[i]), "B: batch output == handle per-tensor output");
        ua_tensor L;
        expect(ua_convert_pack(path, TS[i].name, &L, why, sizeof why) == UA_OK, tag);
        expect(same_tensor(&B[i], &L), "B: batch output == legacy per-tensor path output");
        ua_free(&L);
        /* in-memory converter over the admitted read (the pre-handle split) */
        expect(ud_open(&P, path, why, sizeof why) == 0, tag);
        const ud_tensor *T = ud_find(&P, TS[i].name);
        uint8_t *codes = NULL, *raw_s = NULL;
        expect(ud_read_tensor_raw(&P, T, &codes, &raw_s) == 0, tag);
        ua_tensor M;
        expect(ua_convert(codes, raw_s, bits, sfmt, T, &M, why, sizeof why) == UA_OK, tag);
        expect(M.digest == B[i].digest && memcmp(M.counts, B[i].counts, (size_t)M.ncounts * sizeof(int16_t)) == 0 &&
               memcmp(M.scales, B[i].scales, (size_t)M.nscales * (size_t)ud_sbytes_pg(sfmt)) == 0,
               "B: batch output == in-memory widening of the admitted payload");
        ua_free(&M);
        free(codes); free(raw_s);
        ud_close(&P);
    }
    expect(ua_admission_count() == c0 + 1 + NTEN, "A: the legacy wrapper paid one admission per call, as documented");

    /* B (execution leg): one batch output executes bit-identically to
     * the packed lane over the pack's own payload */
    {
        expect(ud_open(&P, path, why, sizeof why) == 0, tag);
        const ud_tensor *T = ud_find(&P, "test.beta");
        uint8_t *codes = NULL, *raw_s = NULL;
        expect(ud_read_tensor_raw(&P, T, &codes, &raw_s) == 0, tag);
        int rows = (int)T->rows, cols = (int)T->cols;
        float *x = (float *)malloc((size_t)cols * 4), *y1 = (float *)malloc((size_t)rows * 4), *y2 = (float *)malloc((size_t)rows * 4);
        rng_s = 0xB17Eull ^ (uint64_t)(bits * 3 + sfmt);
        for (int k = 0; k < cols; k++) x[k] = gauss();
        int32_t *xq = (int32_t *)malloc((size_t)cols * 4);
        cb_fixp_quantize(x, cols, 24, xq, NULL);
        int64_t xqmax = 0;
        for (int k = 0; k < cols; k++) { int64_t v = xq[k] < 0 ? -(int64_t)xq[k] : (int64_t)xq[k]; if (v > xqmax) xqmax = v; }
        int r1, r2;
        if (sfmt == UD_SFMT_F32) {
            r1 = cb_fixp_gemv_auto_f32(codes, (const float *)raw_s, rows, cols, bits, xq, 24, xqmax, y1);
            r2 = ua_fixp_gemv_auto_f32(B[1].counts, (const float *)B[1].scales, rows, cols, bits, xq, 24, xqmax, y2);
        } else {
            r1 = cb_fixp_gemv_auto(codes, (const uint16_t *)raw_s, rows, cols, bits, xq, 24, xqmax, y1);
            r2 = ua_fixp_gemv_auto(B[1].counts, (const uint16_t *)B[1].scales, rows, cols, bits, xq, 24, xqmax, y2);
        }
        expect(r1 == CB_OK && r2 == CB_OK && memcmp(y1, y2, (size_t)rows * 4) == 0, "B: batch output executes bit-identically to the packed lane");
        free(codes); free(raw_s); free(x); free(y1); free(y2); free(xq);
        ud_close(&P);
    }

    for (int i = 0; i < NTEN; i++) { ua_free(&V[i]); ua_free(&B[i]); }
    ua_vp_close(&H);
    expect(H.magic == 0 && ua_vp_pack(&H) == NULL, "A: closed handle is not live");
    remove(path);
}

/* ---- section C: immutability and forge resistance ---- */
static void section_c(const char *dir) {
    char path[1024], why[512];
    snprintf(path, sizeof path, "%s/vp-forge.nq2", dir);
    expect(write_pack3(path, 12, UD_SFMT_F16, 0) == 0, "C: write fixture");
    ua_vpack H;
    expect(ua_vp_admit(path, &H, why, sizeof why) == UA_OK, "C: admit genuine handle");
    ua_tensor A;
    /* tampered copies (never closed: they share the genuine table) */
    ua_vpack T1 = H; T1.gen ^= 1;
    expect(ua_vp_convert(&T1, "test.alpha", &A, NULL, why, sizeof why) == UA_ERR_STRUCT &&
           A.counts == NULL && strstr(why, "seal") != NULL, "C: edited provenance refused at use, by name");
    ua_vpack T2 = H; T2.P.gen ^= 1;
    expect(ua_vp_convert(&T2, "test.alpha", &A, NULL, why, sizeof why) == UA_ERR_STRUCT, "C: edited descriptor refused at use");
    ua_vpack T3 = H; T3.serial ^= 1;
    expect(ua_vp_convert(&T3, "test.alpha", &A, NULL, why, sizeof why) == UA_ERR_STRUCT, "C: edited issue serial refused at use");
    ua_vpack T4 = H; T4.P.bits = 16;
    expect(ua_vp_convert(&T4, "test.alpha", &A, NULL, why, sizeof why) == UA_ERR_STRUCT, "C: edited descriptor width refused at use");
    /* a hand-assembled handle: a genuinely opened descriptor that was
     * never deep-checked, provenance filled in, no valid seal */
    ua_vpack F; memset(&F, 0, sizeof F);
    expect(ud_open(&F.P, path, why, sizeof why) == 0, "C: open descriptor for the forged handle");
    F.magic = UA_VP_MAGIC; F.gen = F.P.gen; F.fsize = F.P.fsize;
    snprintf(F.path, sizeof F.path, "%s", path);
    expect(ua_vp_convert(&F, "test.alpha", &A, NULL, why, sizeof why) == UA_ERR_STRUCT &&
           strstr(why, "seal") != NULL, "C: hand-assembled handle over unadmitted bytes refused, by name");
    ud_close(&F.P);
    /* zeroed and null handles */
    ua_vpack Z; memset(&Z, 0, sizeof Z);
    expect(ua_vp_convert(&Z, "test.alpha", &A, NULL, why, sizeof why) == UA_ERR_STRUCT &&
           strstr(why, "not live") != NULL, "C: zeroed handle refused as not live");
    expect(ua_vp_convert(NULL, "test.alpha", &A, NULL, why, sizeof why) == UA_ERR_ARG, "C: null handle refused");
    expect(ua_convert_batch(&Z, &A, &(ua_batch_report){ 0 }, why, sizeof why) == UA_ERR_STRUCT, "C: batch over a dead handle refused");
    /* the genuine handle is unaffected by the tampered copies */
    expect(ua_vp_convert(&H, "test.alpha", &A, NULL, why, sizeof why) == UA_OK && ua_intact(&A),
           "C: genuine handle converts after the tamper attempts");
    ua_free(&A);
    ua_vp_close(&H);
    /* a closed handle refuses */
    expect(ua_vp_convert(&H, "test.alpha", &A, NULL, why, sizeof why) == UA_ERR_STRUCT, "C: closed handle refused at use");
    remove(path);
}

/* ---- section D: refusal paths ---- */
static void section_d(const char *dir) {
    char path[1024], why[512];
    ua_vpack H; ua_tensor A;
    uint64_t c0 = ua_admission_count();
    /* payload byte flip: generation hash refuses at admission */
    snprintf(path, sizeof path, "%s/vp-flip.nq2", dir);
    expect(write_pack3(path, 12, UD_SFMT_F16, 1) == 0, "D: write flipped pack");
    memset(&H, 0xAA, sizeof H);
    expect(ua_vp_admit(path, &H, why, sizeof why) == UA_ERR_ADMIT && H.magic == 0 &&
           strstr(why, "generation hash") != NULL, "D: flipped payload refused at admission, no handle");
    expect(ua_admission_count() == c0, "D: a refused admission is not counted");
    remove(path);
    /* NaN binary32 scale */
    snprintf(path, sizeof path, "%s/vp-nan.nq2", dir);
    expect(write_pack3(path, 16, UD_SFMT_F32, 2) == 0, "D: write NaN-scale pack");
    memset(&H, 0xAA, sizeof H);
    expect(ua_vp_admit(path, &H, why, sizeof why) == UA_ERR_ADMIT && H.magic == 0 &&
           strstr(why, "not finite") != NULL, "D: NaN scale refused at admission, no handle");
    remove(path);
    /* missing file */
    snprintf(path, sizeof path, "%s/vp-absent.nq2", dir);
    memset(&H, 0xAA, sizeof H);
    expect(ua_vp_admit(path, &H, why, sizeof why) == UA_ERR_ADMIT && H.magic == 0, "D: missing file refused, no handle");
    /* missing tensor through a live handle, refused by name */
    snprintf(path, sizeof path, "%s/vp-valid.nq2", dir);
    expect(write_pack3(path, 12, UD_SFMT_F16, 0) == 0, "D: write valid pack");
    expect(ua_vp_admit(path, &H, why, sizeof why) == UA_OK, "D: admit valid pack");
    memset(&A, 0xAA, sizeof A);
    expect(ua_vp_convert(&H, "test.delta", &A, NULL, why, sizeof why) == UA_ERR_ARG && A.counts == NULL &&
           strstr(why, "test.delta") != NULL, "D: missing tensor refused by name through the handle, no object");
    ua_vp_close(&H);
    remove(path);
}

/* ---- section E: modification after verification ---- */
static void section_e(const char *dir) {
    char path[1024], why[512];
    snprintf(path, sizeof path, "%s/vp-changed.nq2", dir);
    expect(write_pack3(path, 12, UD_SFMT_F16, 0) == 0, "E: write valid pack");
    ua_vpack H;
    expect(ua_vp_admit(path, &H, why, sizeof why) == UA_OK, "E: admit valid pack");
    ua_tensor A;
    expect(ua_vp_convert(&H, "test.alpha", &A, NULL, why, sizeof why) == UA_OK, "E: control - conversion before the change");
    ua_free(&A);
    /* rewrite the same path with a flipped payload byte (same size) */
    expect(write_pack3(path, 12, UD_SFMT_F16, 1) == 0, "E: rewrite the admitted file");
    memset(&A, 0xAA, sizeof A);
    expect(ua_vp_convert(&H, "test.alpha", &A, NULL, why, sizeof why) == UA_ERR_CHANGED && A.counts == NULL &&
           strstr(why, "changed after admission") != NULL, "E: conversion after modification refused UA_ERR_CHANGED, no object");
    ua_tensor B[NTEN]; ua_batch_report rep;
    expect(ua_convert_batch(&H, B, &rep, why, sizeof why) == UA_ERR_CHANGED && rep.converted == 0,
           "E: batch after modification refused UA_ERR_CHANGED, nothing converted");
    ua_vp_close(&H);
    /* the remedy is a fresh admission - and it refuses the tampered bytes */
    memset(&H, 0xAA, sizeof H);
    expect(ua_vp_admit(path, &H, why, sizeof why) == UA_ERR_ADMIT && H.magic == 0 &&
           strstr(why, "generation hash") != NULL, "E: re-admission refuses the tampered file on its hash");
    remove(path);
}

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : ".";
    flow_abf(dir, 12, UD_SFMT_F16);
    flow_abf(dir, 16, UD_SFMT_F32);
    section_c(dir);
    section_d(dir);
    section_e(dir);
    printf("u_admit_test: %d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
