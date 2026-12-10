/* nt_container_test.c - Crew D adversarial container battery (hardening directive
 * section 5.3, regression battery section 24). Builds valid .nq2 packs for the
 * uniform (flags 8) and UDEC (flags 32) families byte by byte, then mutates one
 * field or payload byte class at a time and requires the family reader
 * (up_open / ud_open), the family deep check, the admission gate
 * (nt_pack_admit), or the strict verifier (nt_pack_verify_strict) to respond
 * as specified. Every mutation class in the directive's audit list has a case:
 * integer overflow in totals, truncated files, invalid alignment, overlapping
 * tensor regions, malformed headers, invalid padding, incorrect scale counts,
 * generation identifier mismatches, invalid encoded values.
 *
 * Build: cc -O2 -std=gnu11 -ffp-contract=off -o nt_container_test nt_container_test.c -lm
 * Pure C. Prints one line per check; exit status is the failure count. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "u_pack.h"
#include "u_dec.h"
#include "nt_pack_verify.h"

static int checks = 0, failures = 0;
static void expect(int ok, const char *label, const char *detail) {
    checks++;
    if (!ok) { failures++; printf("FAIL %s: %s\n", label, detail ? detail : ""); }
    else printf("ok   %s%s%s\n", label, detail ? "  -- " : "", detail ? detail : "");
}

/* ---------- in-memory pack builder (mirrors the writers' layout exactly) ---------- */
typedef struct { uint8_t *b; size_t len, cap; } buf;
static void bput(buf *B, const void *p, size_t n) {
    if (B->len + n > B->cap) { B->cap = (B->len + n) * 2 + 1024; B->b = realloc(B->b, B->cap); if (!B->b) { fprintf(stderr, "oom\n"); exit(1); } }
    memcpy(B->b + B->len, p, n); B->len += n;
}
static void bu16(buf *B, uint16_t v) { bput(B, &v, 2); }
static void bu32(buf *B, uint32_t v) { bput(B, &v, 4); }
static void bu64(buf *B, uint64_t v) { bput(B, &v, 8); }
static void bzeros(buf *B, size_t n) { static const uint8_t z[512] = {0}; while (n) { size_t w = n < sizeof z ? n : sizeof z; bput(B, z, w); n -= w; } }
static void p32(uint8_t *b, size_t off, uint32_t v) { memcpy(b + off, &v, 4); }
static void p64(uint8_t *b, size_t off, uint64_t v) { memcpy(b + off, &v, 8); }

#define NT_NT 2
typedef struct {
    buf img;
    int family, bits;
    size_t gen_off, flags_off, bits_off, qmax_off, off_off, sfmt_off, aln_off, rsv_off, body_off;
    size_t entry_off[NT_NT], name_off[NT_NT];
    uint64_t coff[NT_NT], cbytes[NT_NT], soff[NT_NT], sbytes[NT_NT], hdr_size, body;
    uint32_t rows[NT_NT], cols[NT_NT], ngr[NT_NT];
} pack_img;

static const char *TNAMES[NT_NT] = {"t.one", "t.two"};
static const uint32_t TROWS[NT_NT] = {3, 2}, TCOLS[NT_NT] = {200, 128};

/* Scale format the UDEC builder writes (1 = binary16, 2 = binary32). sfmt 2 became
 * a production format on 2026-12-10 (Crew I, Gizmo's Integration and Verification
 * Directive section 4, authorized by JD): the case that used to require the reader
 * to refuse slot 2 is replaced below by a valid sfmt 2 control plus the two refusal
 * shapes that remain (slot 2 over a binary16 layout, and slot 3). This is a
 * deliberate contract change, recorded here per the wave's section 24 discipline. */
static int build_sfmt = 1;

/* Build a valid pack. Payload: every group scale = f16(0.01); codes are the
 * zero code except a few real positions carrying small valid counts; padding
 * positions carry the zero code, as the writers leave them. */
static void build_pack(pack_img *P, int family, int bits) {
    memset(P, 0, sizeof *P); P->family = family; P->bits = bits;
    int GB = family == NT_FAM_UDEC ? ud_gbytes(bits) : up_gbytes(bits);
    int zcode = family == NT_FAM_UDEC ? ud_hmax(bits) : up_off(bits);
    uint64_t tw = 0, tg = 0;
    for (int i = 0; i < NT_NT; i++) {
        P->rows[i] = TROWS[i]; P->cols[i] = TCOLS[i]; P->ngr[i] = (TCOLS[i] + UP_G - 1) / UP_G;
        P->cbytes[i] = (uint64_t)P->rows[i] * P->ngr[i] * (uint64_t)GB;
        P->sbytes[i] = (uint64_t)P->rows[i] * P->ngr[i] * (uint64_t)(family == NT_FAM_UDEC ? ud_sbytes_pg(build_sfmt) : 2);
        tw += (uint64_t)P->rows[i] * P->cols[i]; tg += (uint64_t)P->rows[i] * P->ngr[i];
    }
    /* header size first (offsets depend on it), using the family's own formula */
    {
        ud_tensor T[NT_NT]; memset(T, 0, sizeof T);
        for (int i = 0; i < NT_NT; i++) { snprintf(T[i].name, sizeof T[i].name, "%s", TNAMES[i]); T[i].rows = P->rows[i]; T[i].cols = P->cols[i]; }
        P->hdr_size = family == NT_FAM_UDEC ? ud_hdr_size(NT_NT, (const ud_tensor *)T) : up_header_size(NT_NT, (const up_tensor *)T);
    }
    P->body = (P->hdr_size + UP_ALIGN - 1) / UP_ALIGN * UP_ALIGN;
    uint64_t pos = P->body;
    for (int i = 0; i < NT_NT; i++) { P->coff[i] = pos; pos = (pos + P->cbytes[i] + UP_ALIGN - 1) / UP_ALIGN * UP_ALIGN; P->soff[i] = pos; pos = (pos + P->sbytes[i] + UP_ALIGN - 1) / UP_ALIGN * UP_ALIGN; }
    uint64_t total = P->soff[NT_NT - 1] + P->sbytes[NT_NT - 1];

    /* payload first, because the generation chain folds it */
    uint8_t *codes[NT_NT], *scales[NT_NT];
    for (int i = 0; i < NT_NT; i++) {
        uint64_t ng = (uint64_t)P->rows[i] * P->ngr[i];
        codes[i] = calloc(1, (size_t)P->cbytes[i]); scales[i] = calloc(1, (size_t)P->sbytes[i]);
        if (!codes[i] || !scales[i]) { fprintf(stderr, "oom\n"); exit(1); }
        uint16_t *sc = (uint16_t *)scales[i]; float *scf = (float *)scales[i];
        for (uint64_t g = 0; g < ng; g++) {
            if (family == NT_FAM_UDEC && build_sfmt == 2) scf[g] = 0.01f; else sc[g] = up_f2h(0.01f);
            int gi = (int)(g % P->ngr[i]); int nreal = gi * UP_G + UP_G <= (int)P->cols[i] ? UP_G : (int)P->cols[i] - gi * UP_G;
            for (int k = 0; k < UP_G; k++) {
                unsigned c = (unsigned)zcode;
                if (k < nreal) { int d = (int)(k % 7) - 3; int v = zcode + d; if (v < (family == NT_FAM_UDEC ? 0 : 1)) v = zcode; c = (unsigned)v; }
                if (family == NT_FAM_UDEC) ud_put(bits, codes[i] + g * (uint64_t)GB, k, c);
                else up_put(bits, codes[i] + g * (uint64_t)GB, k, c);
            }
        }
    }
    /* generation chain, the writers' recipe */
    uint64_t gen;
    if (family == NT_FAM_UDEC) {
        ud_tensor T[NT_NT]; memset(T, 0, sizeof T);
        for (int i = 0; i < NT_NT; i++) { snprintf(T[i].name, sizeof T[i].name, "%s", TNAMES[i]); T[i].rows = P->rows[i]; T[i].cols = P->cols[i]; }
        gen = ud_gen_prefix(bits, NT_NT, T);
    } else {
        gen = UP_FNV0; gen = up_fnv(gen, "NQ2U", 4); uint32_t bb = (uint32_t)bits, nn = NT_NT;
        gen = up_fnv(gen, &bb, 4); gen = up_fnv(gen, &nn, 4);
        for (int i = 0; i < NT_NT; i++) { gen = up_fnv(gen, TNAMES[i], strlen(TNAMES[i])); gen = up_fnv(gen, &P->rows[i], 4); gen = up_fnv(gen, &P->cols[i], 4); }
    }
    for (int i = 0; i < NT_NT; i++) { gen = up_fnv(gen, codes[i], (size_t)P->cbytes[i]); gen = up_fnv(gen, scales[i], (size_t)P->sbytes[i]); }

    buf *B = &P->img;
    bput(B, "NQ2\0", 4); bu32(B, 3); bu32(B, UP_G); bu32(B, (uint32_t)(1u << bits)); bu64(B, tw); bu64(B, tg); bu32(B, NT_NT);
    for (int i = 0; i < NT_NT; i++) bu64(B, (uint64_t)P->rows[i] * P->ngr[i]);
    P->gen_off = B->len; bu64(B, gen);
    P->flags_off = B->len; bu32(B, (uint32_t)family);
    P->bits_off = B->len; bu32(B, (uint32_t)bits);
    P->qmax_off = B->len; bu32(B, (uint32_t)(family == NT_FAM_UDEC ? ud_hmax(bits) : up_qmax(bits)));
    P->off_off = B->len; bu32(B, (uint32_t)(family == NT_FAM_UDEC ? ud_hmax(bits) : up_off(bits)));
    P->sfmt_off = B->len; bu32(B, family == NT_FAM_UDEC ? (uint32_t)build_sfmt : 1u);
    P->aln_off = B->len; bu32(B, UP_ALIGN);
    P->rsv_off = B->len; bu32(B, 0);
    P->body_off = B->len; bu64(B, P->body);
    for (int i = 0; i < NT_NT; i++) {
        P->entry_off[i] = B->len;
        uint16_t L = (uint16_t)strlen(TNAMES[i]); bu16(B, L);
        P->name_off[i] = B->len; bput(B, TNAMES[i], L);
        bu32(B, P->rows[i]); bu32(B, P->cols[i]); bu32(B, P->ngr[i]);
        bu64(B, P->coff[i]); bu64(B, P->cbytes[i]); bu64(B, P->soff[i]); bu64(B, P->sbytes[i]);
    }
    if (B->len != P->hdr_size) { fprintf(stderr, "builder bug: header %zu != formula %llu\n", B->len, (unsigned long long)P->hdr_size); exit(1); }
    bzeros(B, (size_t)(total - B->len));
    for (int i = 0; i < NT_NT; i++) {
        memcpy(B->b + P->coff[i], codes[i], (size_t)P->cbytes[i]);
        memcpy(B->b + P->soff[i], scales[i], (size_t)P->sbytes[i]);
        free(codes[i]); free(scales[i]);
    }
}

static const char *TPATH = "nt_container_test_pack.nq2";
static int write_img(const pack_img *P, size_t len) {
    FILE *f = fopen(TPATH, "wb"); if (!f) return -1;
    int ok = fwrite(P->img.b, 1, len, f) == len; fclose(f); return ok ? 0 : -1;
}
/* family open on the current temp file; 0 = accepted */
static int fam_open(int family, char *why, size_t wl) {
    if (family == NT_FAM_UDEC) { ud_pack P; int rc = ud_open(&P, TPATH, why, wl); if (!rc) ud_close(&P); return rc; }
    up_pack P; int rc = up_open(&P, TPATH, why, wl); if (!rc) free(P.t); return rc;
}
static int fam_deep(int family, char *why, size_t wl) {
    if (family == NT_FAM_UDEC) { ud_pack P; if (ud_open(&P, TPATH, why, wl)) return -2; int rc = ud_deep_check(&P, why, wl); ud_close(&P); return rc; }
    up_pack P; if (up_open(&P, TPATH, why, wl)) return -2; int rc = up_deep_check(&P, why, wl); free(P.t); return rc;
}

static pack_img base;   /* the working image, rebuilt per case group */
static void fresh(int family, int bits) { free(base.img.b); memset(&base, 0, sizeof base); build_pack(&base, family, bits); write_img(&base, base.img.len); }
static void reject_open(const char *label, const char *want_sub) {
    char why[512] = "";
    write_img(&base, base.img.len);
    int rc = fam_open(base.family, why, sizeof why);
    expect(rc != 0 && (!want_sub || strstr(why, want_sub)), label, why);
}
static void reject_deep(const char *label, const char *want_sub) {
    char why[512] = "";
    write_img(&base, base.img.len);
    int rc = fam_deep(base.family, why, sizeof why);
    expect(rc != 0 && (!want_sub || strstr(why, want_sub)), label, why);
}

int main(void) {
    char why[512];
    /* ---- valid controls: every width of both families opens, deep-checks,
     * admits, and passes the strict verifier ---- */
    const int ud_bits[3] = {8, 12, 16}, up_bits[3] = {4, 8, 12};
    for (int w = 0; w < 3; w++) {
        char lbl[96];
        fresh(NT_FAM_UDEC, ud_bits[w]);
        snprintf(lbl, sizeof lbl, "valid UDEC%d control: open+deep+admit+strict", ud_bits[w]);
        nt_strict_report rep; char w2[512] = "";
        int ok = fam_open(NT_FAM_UDEC, why, sizeof why) == 0 && fam_deep(NT_FAM_UDEC, why, sizeof why) == 0
              && nt_pack_admit(TPATH, NT_FAM_UDEC, why, sizeof why) == 0
              && nt_pack_verify_strict(TPATH, NT_FAM_UDEC, &rep, w2, sizeof w2) == 0;
        expect(ok, lbl, ok ? "" : why[0] ? why : w2);
        fresh(NT_FAM_UNIFORM, up_bits[w]);
        snprintf(lbl, sizeof lbl, "valid U%d control: open+deep+admit+strict", up_bits[w]);
        ok = fam_open(NT_FAM_UNIFORM, why, sizeof why) == 0 && fam_deep(NT_FAM_UNIFORM, why, sizeof why) == 0
          && nt_pack_admit(TPATH, NT_FAM_UNIFORM, why, sizeof why) == 0
          && nt_pack_verify_strict(TPATH, NT_FAM_UNIFORM, &rep, w2, sizeof w2) == 0;
        expect(ok, lbl, ok ? "" : why[0] ? why : w2);
    }

    /* ---- sfmt 2 valid controls: a binary32-scale UDEC pack opens, deep-checks,
     * admits, and passes the strict verifier, at two widths ---- */
    build_sfmt = 2;
    for (int w = 0; w < 2; w++) {
        char lbl[96];
        fresh(NT_FAM_UDEC, w ? 16 : 12);
        snprintf(lbl, sizeof lbl, "valid UDEC%d sfmt 2 (binary32 scales) control: open+deep+admit+strict", w ? 16 : 12);
        nt_strict_report rep; char w2[512] = "";
        int ok = fam_open(NT_FAM_UDEC, why, sizeof why) == 0 && fam_deep(NT_FAM_UDEC, why, sizeof why) == 0
              && nt_pack_admit(TPATH, NT_FAM_UDEC, why, sizeof why) == 0
              && nt_pack_verify_strict(TPATH, NT_FAM_UDEC, &rep, w2, sizeof w2) == 0;
        expect(ok, lbl, ok ? "" : why[0] ? why : w2);
    }
    build_sfmt = 1;

    /* ---- header mutations on a UDEC12 image: the reader must refuse ---- */
    fresh(NT_FAM_UDEC, 12);
    base.img.b[0] = 'X'; reject_open("magic byte wrong", "not an NQ2 stream"); fresh(NT_FAM_UDEC, 12);
    p32(base.img.b, 4, 2); reject_open("version 2", "version 3"); fresh(NT_FAM_UDEC, 12);
    p32(base.img.b, 8, 64); reject_open("block 64", "block 128"); fresh(NT_FAM_UDEC, 12);
    p32(base.img.b, 12, 999); reject_open("entries field wrong", "inconsistent UDEC header"); fresh(NT_FAM_UDEC, 12);
    p32(base.img.b, base.flags_off, 8); reject_open("UDEC image carrying uniform flags", "not a UDEC family"); fresh(NT_FAM_UDEC, 12);
    p32(base.img.b, base.bits_off, 7); reject_open("bits 7", "not 8, 12 or 16"); fresh(NT_FAM_UDEC, 12);
    p32(base.img.b, base.qmax_off, 998); reject_open("qmax slot 998 for UDEC12", "inconsistent UDEC header"); fresh(NT_FAM_UDEC, 12);
    p32(base.img.b, base.off_off, 998); reject_open("offset slot != qmax slot", "inconsistent UDEC header"); fresh(NT_FAM_UDEC, 12);
    p32(base.img.b, base.sfmt_off, 2); reject_open("scale format slot 2 over a binary16-layout image: refused on byte counts in the declared format, never reinterpreted", "byte counts do not match"); fresh(NT_FAM_UDEC, 12);
    p32(base.img.b, base.sfmt_off, 3); reject_open("scale format slot 3 (binary64, still experimental) refused by name", "scale format 3 unsupported"); fresh(NT_FAM_UDEC, 12);
    p32(base.img.b, base.aln_off, 128); reject_open("alignment slot 128", "inconsistent UDEC header"); fresh(NT_FAM_UDEC, 12);
    p32(base.img.b, base.rsv_off, 1); reject_open("reserved slot nonzero", "inconsistent UDEC header"); fresh(NT_FAM_UDEC, 12);
    p32(base.img.b, 32, 0); reject_open("tensor count 0", "out of range"); fresh(NT_FAM_UDEC, 12);
    p32(base.img.b, 32, 100001); reject_open("tensor count 100001", NULL); fresh(NT_FAM_UDEC, 12);
    { uint64_t tw; memcpy(&tw, base.img.b + 16, 8); p64(base.img.b, 16, tw + 1); reject_open("total weights off by one", "total weight or group count disagrees"); fresh(NT_FAM_UDEC, 12); }
    p64(base.img.b, base.body_off, base.body + 256); reject_open("body offset not the aligned header size (caught when tensor offsets fall before the claimed body)", "outside the body"); fresh(NT_FAM_UDEC, 12);
    { size_t gc0 = 36; uint64_t g; memcpy(&g, base.img.b + gc0, 8); p64(base.img.b, gc0, g + 128); reject_open("group table entry disagrees with shape", "group count disagrees"); fresh(NT_FAM_UDEC, 12); }
    p64(base.img.b, base.body_off, base.hdr_size); reject_open("body offset equal to the unaligned header size", "header size or body offset"); fresh(NT_FAM_UDEC, 12);

    /* ---- tensor table mutations ---- */
    fresh(NT_FAM_UDEC, 12);
    { size_t e = base.entry_off[0]; p32(base.img.b, e + 2 + 5, 0); reject_open("tensor rows 0", "bad shape"); fresh(NT_FAM_UDEC, 12); }
    { size_t e = base.entry_off[0]; p32(base.img.b, e + 2 + 5 + 8, base.ngr[0] + 1); reject_open("group count per row wrong", NULL); fresh(NT_FAM_UDEC, 12); }
    { size_t e = base.entry_off[0]; p64(base.img.b, e + 2 + 5 + 12 + 8, base.cbytes[0] + 256); reject_open("code byte count inflated", "byte counts do not match"); fresh(NT_FAM_UDEC, 12); }
    { size_t e = base.entry_off[0]; p64(base.img.b, e + 2 + 5 + 12 + 24, base.sbytes[0] - 2); reject_open("scale byte count short (incorrect scale count)", "byte counts do not match"); fresh(NT_FAM_UDEC, 12); }
    { size_t e = base.entry_off[0]; p64(base.img.b, e + 2 + 5 + 12, base.coff[0] + 1); reject_open("code offset misaligned by one byte", "not 256-byte aligned"); fresh(NT_FAM_UDEC, 12); }
    { size_t e = base.entry_off[0]; p64(base.img.b, e + 2 + 5 + 12, base.body - 256); reject_open("code offset before the body", "outside the body"); fresh(NT_FAM_UDEC, 12); }
    { size_t e = base.entry_off[0]; p64(base.img.b, e + 2 + 5 + 12 + 16, base.coff[0] + 512); reject_open("scales overlapping the codes", "outside the body"); fresh(NT_FAM_UDEC, 12); }
    { size_t e = base.entry_off[1]; p64(base.img.b, e + 2 + 5 + 12, base.soff[0]); reject_open("second tensor overlapping the first", "overlaps the previous tensor"); fresh(NT_FAM_UDEC, 12); }
    memcpy(base.img.b + base.name_off[1], "t.one", 5); reject_open("duplicate tensor name", "appears twice"); fresh(NT_FAM_UDEC, 12);
    base.img.b[base.name_off[0] + 2] = 0; reject_open("tensor name with an embedded zero byte", "zero byte"); fresh(NT_FAM_UDEC, 12);
    { size_t e = base.entry_off[0]; base.img.b[e] = 0; base.img.b[e + 1] = 0; reject_open("tensor name length 0", "name length"); fresh(NT_FAM_UDEC, 12); }

    /* ---- file size mutations ---- */
    fresh(NT_FAM_UDEC, 12);
    write_img(&base, 40); { char w3[512] = ""; int rc = fam_open(NT_FAM_UDEC, w3, sizeof w3); expect(rc != 0, "file truncated inside the header", w3); }
    write_img(&base, base.img.len - 100); { char w3[512] = ""; int rc = fam_open(NT_FAM_UDEC, w3, sizeof w3); expect(rc != 0, "file truncated inside the last tensor", w3); }
    { write_img(&base, base.img.len); FILE *f = fopen(TPATH, "ab"); uint8_t z = 0xAA; fwrite(&z, 1, 1, f); fclose(f);
      char w3[512] = ""; int rc = fam_open(NT_FAM_UDEC, w3, sizeof w3); expect(rc != 0, "one trailing byte after the last tensor", w3); }
    { FILE *f = fopen(TPATH, "wb"); fclose(f); char w3[512] = ""; int rc = fam_open(NT_FAM_UDEC, w3, sizeof w3); expect(rc != 0, "empty file", w3); }

    /* ---- payload mutations: structure stays valid, the deep check must refuse ---- */
    fresh(NT_FAM_UDEC, 12);
    { uint8_t save = base.img.b[base.gen_off]; base.img.b[base.gen_off] = (uint8_t)(save ^ 1);
      write_img(&base, base.img.len); char w3[512] = "";
      int orc = fam_open(NT_FAM_UDEC, w3, sizeof w3);
      expect(orc == 0, "generation field altered: structure still opens (the hash is the deep check's job)", w3);
      reject_deep("generation identifier mismatch caught by the deep check", "generation hash mismatch"); fresh(NT_FAM_UDEC, 12); }
    ud_put(12, base.img.b + base.coff[0], 0, 2000); reject_deep("UDEC12 code 2000 above the 0..1998 range", "outside the UDEC12 range"); fresh(NT_FAM_UDEC, 12);
    { uint16_t *sc = (uint16_t *)(base.img.b + base.soff[0]); sc[0] = 0x7e00; reject_deep("NaN group scale", "not finite"); fresh(NT_FAM_UDEC, 12); }
    { uint16_t *sc = (uint16_t *)(base.img.b + base.soff[0]); sc[0] = 0xbc00; reject_deep("negative group scale", "negative scale"); fresh(NT_FAM_UDEC, 12); }
    { uint16_t *sc = (uint16_t *)(base.img.b + base.soff[1]); sc[0] = 0; ud_put(12, base.img.b + base.coff[1], 0, 999 + 5);
      reject_deep("zero-scale group carrying a nonzero count", "zero-scale group"); fresh(NT_FAM_UDEC, 12); }
    ud_put(12, base.img.b + base.coff[0] + 192, 100, 999 + 4); reject_deep("padding position carrying a nonzero count", "zero code"); fresh(NT_FAM_UDEC, 12);   /* group 1 of tensor 0: 72 real weights, position 100 is padding */

    /* ---- sfmt 2 payload mutations: the deep check applies the same scale rules
     * to binary32 scales (finiteness, sign, zero-scale discipline) ---- */
    build_sfmt = 2; fresh(NT_FAM_UDEC, 12);
    { float *sf = (float *)(base.img.b + base.soff[0]); uint32_t nanbits = 0x7fc00000u; memcpy(&sf[0], &nanbits, 4);
      reject_deep("sfmt 2 NaN group scale", "not finite"); fresh(NT_FAM_UDEC, 12); }
    { float *sf = (float *)(base.img.b + base.soff[0]); sf[0] = -0.01f;
      reject_deep("sfmt 2 negative group scale", "negative scale"); fresh(NT_FAM_UDEC, 12); }
    { float *sf = (float *)(base.img.b + base.soff[1]); sf[0] = 0.f; ud_put(12, base.img.b + base.coff[1], 0, 999 + 5);
      reject_deep("sfmt 2 zero-scale group carrying a nonzero count", "zero-scale group"); fresh(NT_FAM_UDEC, 12); }
    build_sfmt = 1;

    /* ---- uniform family: the code-0 payload case (Crew D fix regression) ---- */
    fresh(NT_FAM_UNIFORM, 8);
    base.img.b[base.coff[0]] = 0; reject_deep("uniform U8 payload code 0 (no uniform writer produces it)", "code 0"); fresh(NT_FAM_UNIFORM, 8);
    p32(base.img.b, base.flags_off, 32); reject_open("uniform image carrying UDEC flags", "not a uniform"); fresh(NT_FAM_UNIFORM, 8);

    /* ---- strict padding audit: production readers accept, strict flags ---- */
    fresh(NT_FAM_UDEC, 12);
    base.img.b[base.hdr_size] = 0xFF;   /* first header padding byte */
    write_img(&base, base.img.len);
    { char w3[512] = ""; int arc = nt_pack_admit(TPATH, NT_FAM_UDEC, w3, sizeof w3);
      expect(arc == 0, "nonzero header padding: admission gate still passes (padding is not hashed)", w3);
      nt_strict_report rep; char w4[512] = ""; int src = nt_pack_verify_strict(TPATH, NT_FAM_UDEC, &rep, w4, sizeof w4);
      expect(src == 2 && rep.hdr_pad_nonzero == 1, "nonzero header padding: strict verifier flags exactly it", w4); }
    fresh(NT_FAM_UDEC, 12);
    base.img.b[base.soff[0] - 1] = 0xFF;   /* last byte of the codes-to-scales alignment gap */
    write_img(&base, base.img.len);
    { nt_strict_report rep; char w4[512] = ""; int src = nt_pack_verify_strict(TPATH, NT_FAM_UDEC, &rep, w4, sizeof w4);
      expect(src == 2 && rep.gap_nonzero == 1, "nonzero alignment-gap byte: strict verifier flags exactly it", w4); }

    remove(TPATH);
    free(base.img.b);
    printf("nt_container_test: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
