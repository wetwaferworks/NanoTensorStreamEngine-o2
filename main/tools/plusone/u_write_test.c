/* u_write_test.c - battery for the production pack writer (u_write.h, Crew A3,
 * 2026-12-11, Disposition A6). Pins, for both families at both scale formats:
 *   - a written pack is admitted by the production reader + deep check (the writer
 *     self-checks too; this battery re-verifies from the outside);
 *   - round-trip fidelity: decoding the written pack reproduces, bit for bit, the
 *     decode of the same source rows quantized in memory by the production row
 *     quantizers (the writer adds no numeric path of its own);
 *   - determinism: the same manifest written twice gives byte-identical files;
 *   - refusal parity: bad widths, bad scale formats, malformed manifests (field
 *     count, junk numerics, duplicate names, byte-count mismatch, unknown dtype,
 *     zero shape, empty manifest), a truncated source, and a non-finite weight row
 *     are all refused with a named reason and leave NO file at the output path;
 *   - the research writer's fixed ceilings are gone: a 300,000-wide row and a
 *     600-tensor manifest both write and admit (the research instrument's static
 *     limits were 200,000 floats per row and 512 tensors);
 *   - 1-D tensors (norms, biases) pack as rows=1.
 * usage: u_write_test DIR   (scratch directory; created files are left there)
 * Prints "<n> checks, <m> failures"; exit status is the failure count clamped to 1.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "u_write.h"

static int checks = 0, fails = 0;
static void expect(int ok, const char *msg) {
    checks++;
    if (!ok) { fails++; printf("FAIL: %s\n", msg); }
}
static uint64_t rng_state = 0x9e3779b97f4a7c15ull;
static float frand(void) {   /* deterministic, in [-1, 1) with a few large values */
    rng_state = rng_state * 6364136223846793005ull + 1442695040888963407ull;
    uint32_t u = (uint32_t)(rng_state >> 33);
    float v = (float)(u % 200000u) / 100000.f - 1.f;
    if (u % 97u == 0) v *= 30.f;
    return v;
}
static uint16_t f2h_bits(float f) { return up_f2h(f); }
static void join(char *dst, size_t cap, const char *dir, const char *name) { snprintf(dst, cap, "%s/%s", dir, name); }
static int file_exists(const char *p) { FILE *f = fopen(p, "rb"); if (f) { fclose(f); return 1; } return 0; }
static int files_equal(const char *a, const char *b) {
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
    if (!fa || !fb) { if (fa) fclose(fa); if (fb) fclose(fb); return 0; }
    int eq = 1;
    for (;;) { int ca = fgetc(fa), cb = fgetc(fb); if (ca != cb) { eq = 0; break; } if (ca == EOF) break; }
    fclose(fa); fclose(fb); return eq;
}

/* a small synthetic checkpoint: one blob file + one manifest */
typedef struct { char name[64]; uint32_t rows, cols; } shape_t;
static int build_case(const char *dir, const char *tag, const shape_t *shapes, int ns,
                      const char *dtype, char *manifest_out, size_t cap) {
    char blob[1200], man[1200];
    join(blob, sizeof blob, dir, tag); strncat(blob, ".blob", sizeof blob - strlen(blob) - 1);
    join(man, sizeof man, dir, tag); strncat(man, ".tsv", sizeof man - strlen(man) - 1);
    FILE *bf = fopen(blob, "wb"), *mf = fopen(man, "w");
    if (!bf || !mf) { if (bf) fclose(bf); if (mf) fclose(mf); return -1; }
    int esize = !strcmp(dtype, "F32") ? 4 : 2;
    uint64_t off = 0;
    for (int i = 0; i < ns; i++) {
        uint64_t nb = (uint64_t)shapes[i].rows * shapes[i].cols * (uint64_t)esize;
        for (uint64_t k = 0; k < (uint64_t)shapes[i].rows * shapes[i].cols; k++) {
            float v = frand();
            if (esize == 4) { if (fwrite(&v, 4, 1, bf) != 1) { fclose(bf); fclose(mf); return -1; } }
            else if (!strcmp(dtype, "F16")) { uint16_t h = f2h_bits(v); if (fwrite(&h, 2, 1, bf) != 1) { fclose(bf); fclose(mf); return -1; } }
            else { uint32_t u; memcpy(&u, &v, 4); uint16_t h = (uint16_t)(u >> 16); if (fwrite(&h, 2, 1, bf) != 1) { fclose(bf); fclose(mf); return -1; } }
        }
        fprintf(mf, "%s\t%u\t%u\t%s\t%s\t%llu\t%llu\n", shapes[i].name, shapes[i].rows, shapes[i].cols,
                dtype, blob, (unsigned long long)off, (unsigned long long)nb);
        off += nb;
    }
    fclose(bf); fclose(mf);
    snprintf(manifest_out, cap, "%s", man);
    return 0;
}
static float src_val(const char *blob, uint64_t off, int esize, const char *dtype, uint64_t idx) {
    FILE *f = fopen(blob, "rb"); float v = 0;
    if (!f) return 0;
    if (fseeko(f, (off_t)(off + idx * (uint64_t)esize), SEEK_SET)) { fclose(f); return 0; }
    if (esize == 4) { if (fread(&v, 4, 1, f) != 1) v = 0; }
    else { uint16_t h = 0; if (fread(&h, 2, 1, f) != 1) h = 0; if (!strcmp(dtype, "F16")) v = up_h2f(h); else { uint32_t u = (uint32_t)h << 16; memcpy(&v, &u, 4); } }
    fclose(f); return v;
}

/* decode the whole pack through the production readers and compare, bit for bit,
 * against in-memory quantize+decode of the manifest's source rows */
static int roundtrip_ok(const char *manifest, const char *pack, int family, int bits, int sfmt) {
    /* re-read the manifest minimally (name/rows/cols/dtype/path/off) */
    FILE *mf = fopen(manifest, "r"); if (!mf) return 0;
    char line[4352]; int ok = 1;
    up_pack UP; ud_pack UD; char why[512];
    if (family) { if (ud_open(&UD, pack, why, sizeof why) || ud_deep_check(&UD, why, sizeof why)) { fclose(mf); return 0; } }
    else { if (up_open(&UP, pack, why, sizeof why) || up_deep_check(&UP, why, sizeof why)) { fclose(mf); return 0; } }
    while (ok && fgets(line, sizeof line, mf)) {
        char name[160], dtype[16], path[1024]; unsigned long long rows, cols, off, nb;
        if (sscanf(line, "%159[^\t]\t%llu\t%llu\t%15[^\t]\t%1023[^\t]\t%llu\t%llu", name, &rows, &cols, dtype, path, &off, &nb) != 7) { ok = 0; break; }
        int esize = !strcmp(dtype, "F32") ? 4 : 2;
        float *w = (float *)malloc((size_t)cols * 4), *ref = (float *)malloc((size_t)cols * 4), *got = (float *)malloc((size_t)cols * 4);
        uint8_t *codes = NULL; float *scales = NULL;
        const up_tensor *UT = NULL; const ud_tensor *DT = NULL;
        if (family) { DT = ud_find(&UD, name); if (!DT || ud_read_tensor_f32(&UD, DT, &codes, &scales)) ok = 0; }
        else { UT = up_find(&UP, name); if (!UT || up_read_tensor_f32(&UP, UT, &codes, &scales)) ok = 0; }
        int GB = family ? ud_gbytes(bits) : up_gbytes(bits);
        int ngr = (int)((cols + 127) / 128);
        uint8_t *rc = (uint8_t *)malloc((size_t)ngr * (size_t)GB);
        float *rs = (float *)malloc((size_t)ngr * 4);
        uint16_t *rs16 = (uint16_t *)malloc((size_t)ngr * 2);
        for (unsigned long long r = 0; ok && r < rows; r++) {
            for (unsigned long long k = 0; k < cols; k++) w[k] = src_val(path, off, esize, dtype, r * cols + k);
            if (family) {
                if (sfmt == 1) { ud_quant_row(w, (int)cols, bits, rc, rs16); for (int g = 0; g < ngr; g++) rs[g] = up_h2f(rs16[g]); ud_decode_row_f32(rc, rs, (int)cols, bits, ref); }
                else { ud_quant_row_f32(w, (int)cols, bits, rc, rs); ud_decode_row_f32(rc, rs, (int)cols, bits, ref); }
                ud_decode_row_f32(codes + (size_t)r * ngr * (size_t)GB, scales + (size_t)r * ngr, (int)cols, bits, got);
            } else {
                if (sfmt == 1) { up_quant_row(w, (int)cols, bits, rc, rs16); for (int g = 0; g < ngr; g++) rs[g] = up_h2f(rs16[g]); up_decode_row_f32(rc, rs, (int)cols, bits, ref); }
                else { up_quant_row_f32(w, (int)cols, bits, rc, rs); up_decode_row_f32(rc, rs, (int)cols, bits, ref); }
                up_decode_row_f32(codes + (size_t)r * ngr * (size_t)GB, scales + (size_t)r * ngr, (int)cols, bits, got);
            }
            if (memcmp(ref, got, (size_t)cols * 4)) ok = 0;
        }
        free(w); free(ref); free(got); free(codes); free(scales); free(rc); free(rs); free(rs16);
    }
    fclose(mf);
    if (family) ud_close(&UD); else free(UP.t);
    return ok;
}

static void refuse_case(const char *dir, const char *tag, const char *manifest_text,
                        int family, int bits, int sfmt, const char *msg) {
    char man[1200], out[1200];
    join(man, sizeof man, dir, tag); join(out, sizeof out, dir, tag); strncat(out, ".nq2", sizeof out - strlen(out) - 1);
    FILE *f = fopen(man, "w"); if (f) { fputs(manifest_text, f); fclose(f); }
    char why[512]; uw_result res;
    remove(out);
    expect(uw_write_pack(man, out, family, bits, sfmt, &res, why, sizeof why) != 0 && why[0] && !file_exists(out), msg);
}

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : ".";
    char man[1200], out1[1200], out2[1200], why[512];
    uw_result res;

    const shape_t shapes[] = {
        {"model.embed_tokens.weight", 64, 384}, {"model.layers.0.mlp.down_proj.weight", 32, 640},
        {"model.layers.0.self_attn.q_proj.weight", 48, 384}, {"model.norm.weight", 1, 384},
        {"model.layers.0.self_attn.k_proj.bias", 1, 128}, {"odd.width", 3, 200},
    };
    const int nshapes = (int)(sizeof shapes / sizeof shapes[0]);
    expect(build_case(dir, "case-bf16", shapes, nshapes, "BF16", man, sizeof man) == 0, "build BF16 case");

    const struct { int family, bits; const char *nm; } arms[] = {
        {0, 8, "U8"}, {0, 12, "U12"}, {0, 4, "U4"}, {1, 8, "UDEC8"}, {1, 12, "UDEC12"}, {1, 16, "UDEC16"},
    };
    for (unsigned a = 0; a < sizeof arms / sizeof arms[0]; a++) {
        for (int sfmt = 1; sfmt <= 2; sfmt++) {
            char tag[64], msg[160];
            snprintf(tag, sizeof tag, "w-%s-s%d.nq2", arms[a].nm, sfmt); join(out1, sizeof out1, dir, tag);
            snprintf(tag, sizeof tag, "w2-%s-s%d.nq2", arms[a].nm, sfmt); join(out2, sizeof out2, dir, tag);
            snprintf(msg, sizeof msg, "%s sfmt %d: write admitted by writer self-check", arms[a].nm, sfmt);
            expect(uw_write_pack(man, out1, arms[a].family, arms[a].bits, sfmt, &res, why, sizeof why) == 0, msg);
            snprintf(msg, sizeof msg, "%s sfmt %d: round-trip decode bit-identical to in-memory quantizers", arms[a].nm, sfmt);
            expect(roundtrip_ok(man, out1, arms[a].family, arms[a].bits, sfmt), msg);
            snprintf(msg, sizeof msg, "%s sfmt %d: rewrite is byte-identical (determinism)", arms[a].nm, sfmt);
            expect(uw_write_pack(man, out2, arms[a].family, arms[a].bits, sfmt, &res, why, sizeof why) == 0 && files_equal(out1, out2), msg);
        }
    }

    /* F32 and F16 sources */
    expect(build_case(dir, "case-f32", shapes, nshapes, "F32", man, sizeof man) == 0, "build F32 case");
    join(out1, sizeof out1, dir, "w-f32.nq2");
    expect(uw_write_pack(man, out1, 0, 8, 2, &res, why, sizeof why) == 0 && roundtrip_ok(man, out1, 0, 8, 2), "F32 source: U8 sfmt 2 round-trip");
    expect(build_case(dir, "case-f16", shapes, nshapes, "F16", man, sizeof man) == 0, "build F16 case");
    join(out1, sizeof out1, dir, "w-f16.nq2");
    expect(uw_write_pack(man, out1, 1, 12, 2, &res, why, sizeof why) == 0 && roundtrip_ok(man, out1, 1, 12, 2), "F16 source: UDEC12 sfmt 2 round-trip");

    /* the research writer's ceilings are gone */
    const shape_t wide[] = {{"wide.row", 1, 300000}};
    expect(build_case(dir, "case-wide", wide, 1, "BF16", man, sizeof man) == 0, "build wide-row case");
    join(out1, sizeof out1, dir, "w-wide.nq2");
    expect(uw_write_pack(man, out1, 0, 8, 2, &res, why, sizeof why) == 0 && roundtrip_ok(man, out1, 0, 8, 2), "300000-wide row writes and round-trips");
    {
        char man2[1200], blob[1200];
        join(blob, sizeof blob, dir, "many.blob"); join(man2, sizeof man2, dir, "many.tsv");
        FILE *bf = fopen(blob, "wb"), *mf = fopen(man2, "w");
        expect(bf && mf, "build 600-tensor case files");
        if (bf && mf) {
            uint64_t off = 0;
            for (int i = 0; i < 600; i++) {
                for (int k = 0; k < 128; k++) { float v = frand(); uint32_t u; memcpy(&u, &v, 4); uint16_t h = (uint16_t)(u >> 16); fwrite(&h, 2, 1, bf); }
                fprintf(mf, "t%03d\t1\t128\tBF16\t%s\t%llu\t256\n", i, blob, (unsigned long long)off);
                off += 256;
            }
            fclose(bf); fclose(mf);
            join(out1, sizeof out1, dir, "w-many.nq2");
            expect(uw_write_pack(man2, out1, 1, 12, 2, &res, why, sizeof why) == 0 && res.n == 600, "600-tensor manifest writes and admits");
        }
    }

    /* refusal parity */
    expect(build_case(dir, "case-ref", shapes, nshapes, "BF16", man, sizeof man) == 0, "build refusal case");
    {
        char why2[512]; uw_result r2; char outx[1200]; join(outx, sizeof outx, dir, "rx.nq2"); remove(outx);
        expect(uw_write_pack(man, outx, 0, 8, 3, &r2, why2, sizeof why2) != 0 && !file_exists(outx), "refuse sfmt 3 by name, no file left");
        expect(uw_write_pack(man, outx, 0, 5, 2, &r2, why2, sizeof why2) != 0 && !file_exists(outx), "refuse uniform bits 5, no file left");
        expect(uw_write_pack(man, outx, 1, 4, 2, &r2, why2, sizeof why2) != 0 && !file_exists(outx), "refuse UDEC bits 4, no file left");
        expect(uw_write_pack(man, outx, 2, 8, 2, &r2, why2, sizeof why2) != 0 && !file_exists(outx), "refuse family 2, no file left");
        expect(uw_write_pack("/nonexistent/manifest.tsv", outx, 0, 8, 2, &r2, why2, sizeof why2) != 0 && !file_exists(outx), "refuse missing manifest, no file left");
    }
    refuse_case(dir, "r-fields.tsv", "a.weight\t2\t128\tBF16\t/x\t0\n", 0, 8, 2, "refuse a 6-field manifest line");
    refuse_case(dir, "r-junk.tsv", "a.weight\t2x\t128\tBF16\t/x\t0\t512\n", 0, 8, 2, "refuse a junk numeric field");
    refuse_case(dir, "r-dtype.tsv", "a.weight\t2\t128\tF64\t/x\t0\t1024\n", 0, 8, 2, "refuse dtype F64");
    refuse_case(dir, "r-zero.tsv", "a.weight\t0\t128\tBF16\t/x\t0\t0\n", 0, 8, 2, "refuse a zero-row shape");
    refuse_case(dir, "r-empty.tsv", "", 0, 8, 2, "refuse an empty manifest");
    {
        /* duplicate names and a byte-count mismatch, against a real blob */
        char blob[1200]; join(blob, sizeof blob, dir, "case-ref.blob");
        char txt[2400];
        snprintf(txt, sizeof txt, "a.weight\t2\t128\tBF16\t%s\t0\t512\na.weight\t2\t128\tBF16\t%s\t512\t512\n", blob, blob);
        refuse_case(dir, "r-dup.tsv", txt, 0, 8, 2, "refuse duplicate tensor names");
        snprintf(txt, sizeof txt, "a.weight\t2\t128\tBF16\t%s\t0\t999\n", blob);
        refuse_case(dir, "r-nb.tsv", txt, 0, 8, 2, "refuse a byte count that disagrees with the shape");
        snprintf(txt, sizeof txt, "a.weight\t2000\t128\tBF16\t%s\t0\t512000\n", blob);
        refuse_case(dir, "r-trunc.tsv", txt, 0, 8, 2, "refuse a source shorter than offset+bytes");
    }
    {
        /* a non-finite weight row is refused (writers refuse NaN / Inf) */
        char blob[1200], man3[1200], out3[1200];
        join(blob, sizeof blob, dir, "inf.blob"); join(man3, sizeof man3, dir, "inf.tsv"); join(out3, sizeof out3, dir, "inf.nq2");
        FILE *bf = fopen(blob, "wb");
        expect(bf != NULL, "build non-finite case");
        if (bf) {
            for (int k = 0; k < 128; k++) { float v = (k == 5) ? INFINITY : 0.25f; fwrite(&v, 4, 1, bf); }
            fclose(bf);
            FILE *mf = fopen(man3, "w"); fprintf(mf, "a.weight\t1\t128\tF32\t%s\t0\t512\n", blob); fclose(mf);
            remove(out3);
            expect(uw_write_pack(man3, out3, 0, 8, 2, &res, why, sizeof why) != 0 && strstr(why, "non-finite") && !file_exists(out3),
                   "refuse a non-finite weight row by name, no file left");
        }
    }

    printf("u_write_test: %d checks, %d failures\n", checks, fails);
    return fails != 0;
}
