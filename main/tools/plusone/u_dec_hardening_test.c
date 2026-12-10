/* u_dec_hardening_test.c - regression battery for the 2026-12-10 numerical-integrity
 * hardening (Crew A; Gizmo's Implementation Hardening Directive sections 4.1, 4.2, 4.3,
 * 5.1, 5.2, 6.1, 6.2 and the section-24 battery items belonging to those contracts).
 *
 * Every part pins a contract the validation program's spec (UDEC-FORMAL-SPEC.md, findings
 * F2/F3/F4/F6/F7/F8) found implicit or unsafe at baseline 3d95ad6:
 *   1  udec12_put overwrites; udec12_put_or keeps the old OR semantics under its own name
 *   2  width-generic helpers refuse unsupported widths explicitly (no UDEC16 fallback)
 *   3  neutral-buffer initialization (a memset buffer is NOT a zero payload)
 *   4  checked quantization: NaN / Inf / bad width refused, outputs untouched on failure
 *   5  checked decode and the validated-payload token (in-memory boundary)
 *   6  whole-pack admission: ud_admit_pack / ud_admission_intact on real pack files
 *   7  quantization telemetry counters and the strict no-group-loss mode
 *   8  upward-rounded scale experiment units (ud_f2h_ceil; RNE mode byte-identity)
 *   9  randomized encode/decode properties across widths, shapes and distributions
 *
 * usage: u_dec_hardening_test [workdir]   (pack files for part 6 are written there)
 * Build: gcc -O2 -std=gnu11 -ffp-contract=off -Wall -Wextra -I. u_dec_hardening_test.c -o u_dec_hardening_test -lm
 * Direction by JD. Implementation by Elfie (Muse Wonder). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "u_dec.h"
#include "u_dec_checked.h"
#include "u_dec_telemetry.h"

static int checks = 0, fails = 0;
#define CHECK(cond, ...) do { checks++; if (!(cond)) { printf("FAIL [%s:%d]: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); fails++; } } while (0)
#define NOTE(...) do { printf("  note: "); printf(__VA_ARGS__); printf("\n"); } while (0)

static uint64_t lcg_s;
static void lcg_seed(uint64_t s) { lcg_s = s; }
static float frand1(void) { lcg_s = lcg_s * 6364136223846793005ull + 1442695040888963407ull; return (float)((lcg_s >> 40) & 0xffffff) / 16777216.f; }
static float gauss1(void) { float u1 = frand1(); if (u1 < 1e-9f) u1 = 1e-9f; float u2 = frand1(); return sqrtf(-2.f * logf(u1)) * cosf(6.283185307179586f * u2); }
static const int WIDTHS[3] = { 8, 12, 16 };

/* ================= part 1: section 4.1, overwrite-safe udec12_put ================= */
static void part1(void) {
    printf("== part 1: udec12_put overwrite safety ==\n");
    uint8_t gp[192];
    /* the documented baseline defect: put(0xabc) then put(0x123) read back 0xbbf */
    memset(gp, 0, sizeof gp); udec12_put(gp, 5, 0xabcu); udec12_put(gp, 5, 0x123u);
    CHECK(udec12_get(gp, 5) == 0x123u, "put(0xabc) then put(0x123) read back 0x%03x, want 0x123", udec12_get(gp, 5));
    /* every slot, on a fully dirty (0xFF) buffer: the field must land exactly, neighbors intact */
    for (int k = 0; k < UP_G; k++) {
        uint8_t ref[192], buf[192];
        memset(ref, 0, sizeof ref);
        for (int j = 0; j < UP_G; j++) udec12_put(ref, j, (unsigned)((j * 37 + 11) & 4095));
        memcpy(buf, ref, sizeof buf);
        udec12_put(buf, k, 0x5a5u);
        int ok = udec12_get(buf, k) == 0x5a5u;
        for (int j = 0; j < UP_G; j++) if (j != k && udec12_get(buf, j) != udec12_get(ref, j)) ok = 0;
        CHECK(ok, "dirty-buffer put at k=%d disturbed a neighbor or missed its field", k);
        /* codes are taken modulo the field width: no bleed into adjacent fields */
        memcpy(buf, ref, sizeof buf); udec12_put(buf, k, 0x1abcu);
        CHECK(udec12_get(buf, k) == 0xabcu, "put of 0x1abc at k=%d not masked to the field", k);
    }
    /* no reads or writes outside the 192-byte group: canary guards on both sides */
    { uint8_t big[32 + 192 + 32]; memset(big, 0xa5, sizeof big); uint8_t *g = big + 32;
      for (int k = 0; k < UP_G; k++) { udec12_put(g, k, 0xfffu); udec12_put(g, k, 0u); udec12_put(g, k, (unsigned)(k * 31 & 4095)); }
      int ok = 1; for (int i = 0; i < 32; i++) if (big[i] != 0xa5 || big[32 + 192 + i] != 0xa5) ok = 0;
      CHECK(ok, "udec12_put touched memory outside the group buffer"); }
    NOTE("for 12-bit fields the byte offset sh = (12k mod 8) is only ever 0 or 4, so the sh > 4 third-byte branch of the stream accessors is unreachable; the canary run pins that no slot reaches it");
    /* the OR fast path keeps its own name and its own pinned semantics */
    memset(gp, 0, sizeof gp); udec12_put_or(gp, 5, 0xabcu);
    CHECK(udec12_get(gp, 5) == 0xabcu, "udec12_put_or on a cleared field differs from udec12_put");
    udec12_put_or(gp, 5, 0x123u);
    CHECK(udec12_get(gp, 5) == (0xabcu | 0x123u), "udec12_put_or on a dirty field must OR (its documented contract), got 0x%03x", udec12_get(gp, 5));
    /* udec16_put was already assign; both widths now share the overwrite contract */
    { uint8_t g16[256]; memset(g16, 0xff, sizeof g16); udec16_put(g16, 7, 0x1111u); udec16_put(g16, 7, 0x2222u);
      CHECK(udec16_get(g16, 7) == 0x2222u, "udec16_put overwrite regressed"); }
}

/* ================= part 2: section 4.2, invalid-width dispatch ================= */
static void part2(void) {
    printf("== part 2: invalid-width dispatch ==\n");
    static const int BAD[6] = { 0, 4, 6, 24, 32, -8 };
    for (int i = 0; i < 3; i++) CHECK(ud_width_ok(WIDTHS[i]), "ud_width_ok(%d) is false", WIDTHS[i]);
    for (int i = 0; i < 6; i++) {
        int b = BAD[i];
        CHECK(!ud_width_ok(b), "ud_width_ok(%d) is true", b);
        CHECK(ud_gbytes(b) == -1, "ud_gbytes(%d) = %d, want -1", b, ud_gbytes(b));
        CHECK(ud_hmax(b) == -1 && ud_step(b) == -1 && ud_vmax(b) == 0.f && ud_nplaces(b) == 0,
              "sentinel set changed at bits=%d", b);
        uint8_t gp[256]; memset(gp, 0x77, sizeof gp);
        CHECK(ud_get(b, gp, 0) == UD_INVALID_CODE, "ud_get(%d) did not return UD_INVALID_CODE", b);
        ud_put(b, gp, 0, 0x55u);
        int ok = 1; for (int j = 0; j < 256; j++) if (gp[j] != 0x77) ok = 0;
        CHECK(ok, "ud_put(%d) wrote into the buffer", b);
        /* row dispatchers: outputs must be byte-identical after the call */
        float w[128], out[128]; uint8_t codes[256]; uint16_t sc[1];
        for (int k = 0; k < 128; k++) { w[k] = 0.5f; out[k] = -12345.f; }
        memset(codes, 0x77, sizeof codes); sc[0] = 0x7777;
        ud_quant_row(w, 128, b, codes, sc);
        ok = sc[0] == 0x7777; for (int j = 0; j < 256; j++) if (codes[j] != 0x77) ok = 0;
        CHECK(ok, "ud_quant_row(bits=%d) wrote output (silent UDEC16 fallback survived)", b);
        ud_decode_row(codes, sc, 128, b, out);
        ok = 1; for (int k = 0; k < 128; k++) if (out[k] != -12345.f) ok = 0;
        CHECK(ok, "ud_decode_row(bits=%d) wrote output (silent UDEC16 fallback survived)", b);
        /* the tensor checker refuses explicitly, with a reason */
        ud_tensor T; memset(&T, 0, sizeof T); snprintf(T.name, sizeof T.name, "t"); T.rows = 1; T.cols = 128; T.ngr = 1;
        uint8_t cd[128] = { 0 }; uint16_t s1[1] = { 0x3c00 }; char why[256] = { 0 };
        CHECK(ud_check_tensor(b, &T, cd, s1, why, sizeof why) == -1 && why[0], "ud_check_tensor(bits=%d) did not refuse with a reason", b);
    }
    CHECK(ud_gbytes(8) == 128 && ud_gbytes(12) == 192 && ud_gbytes(16) == 256, "valid-width group sizes changed");
}

/* ================= part 3: section 4.3, neutral initialization ================= */
static void part3(void) {
    printf("== part 3: neutral buffer initialization ==\n");
    for (int bi = 0; bi < 3; bi++) {
        int bits = WIDTHS[bi], GB = ud_gbytes(bits), hmax = ud_hmax(bits);
        uint8_t codes[4 * 256]; uint16_t sc[4];
        CHECK(ud_zero_code(bits) == hmax, "ud_zero_code(%d)", bits);
        CHECK(ud_codes_fill_neutral(bits, codes, 4) == 0, "ud_codes_fill_neutral(%d) failed", bits);
        int ok = 1; for (int g = 0; g < 4; g++) for (int k = 0; k < UP_G; k++) if ((int)ud_get(bits, codes + (size_t)g * GB, k) != hmax) ok = 0;
        CHECK(ok, "neutral fill at %d bits does not read back as the zero code everywhere", bits);
        /* a neutral row with scale f16(1.0) decodes to exact zeros */
        float out[512]; for (int g = 0; g < 4; g++) sc[g] = 0x3c00;
        ud_decode_row(codes, sc, 512, bits, out);
        ok = 1; for (int k = 0; k < 512; k++) if (out[k] != 0.f) ok = 0;
        CHECK(ok, "neutral row at %d bits does not decode to zeros", bits);
        /* the trap it replaces: a memset buffer decodes to -vmax, not zero */
        memset(codes, 0, (size_t)4 * GB);
        ud_decode_row(codes, sc, 512, bits, out);
        CHECK(out[0] != 0.f && fabsf(out[0] + ud_vmax(bits)) < 1e-4f, "memset buffer at %d bits: expected the -vmax trap value, got %g", bits, (double)out[0]);
        /* checker interplay: neutral codes + zero scale is a well-formed all-zero payload;
         * memset codes + zero scale is refused (padding/zero-scale groups need the zero code) */
        ud_tensor T; memset(&T, 0, sizeof T); snprintf(T.name, sizeof T.name, "t"); T.rows = 1; T.cols = 128; T.ngr = 1;
        T.cbytes = (uint64_t)GB; T.sbytes = 2;   /* integration fix: describe the one-group payload below in the fields Crew D's ud_check_tensor shape self-check (directive 5.3 F2) now validates; at baseline those fields were ignored by the checker */
        uint8_t one[256]; uint16_t zsc[1] = { 0 }; char why[256];
        ud_codes_fill_neutral(bits, one, 1);
        CHECK(ud_check_tensor(bits, &T, one, zsc, why, sizeof why) == 0, "neutral payload with zero scale refused at %d bits: %s", bits, why);
        memset(one, 0, (size_t)GB);
        CHECK(ud_check_tensor(bits, &T, one, zsc, why, sizeof why) == -1, "memset payload with zero scale accepted at %d bits", bits);
    }
    uint8_t buf[64]; memset(buf, 0x77, sizeof buf);
    CHECK(ud_codes_fill_neutral(4, buf, 1) == -1 && buf[0] == 0x77, "neutral fill accepted an invalid width or wrote anyway");
    /* audit result, pinned: the production quantizers write every slot of every group, so
     * quantizing into a dirty buffer now yields byte-identical output to a clean buffer at
     * every width (at 12 bits this is the F4 regression test for the quantizer path) */
    lcg_seed(0xabcdef0123456789ull);
    for (int bi = 0; bi < 3; bi++) {
        int bits = WIDTHS[bi], GB = ud_gbytes(bits), cols = 300, NG = (cols + UP_G - 1) / UP_G;
        float w[300]; for (int k = 0; k < cols; k++) w[k] = gauss1() * 0.05f;
        uint8_t c1[3 * 256], c2[3 * 256]; uint16_t s1[3], s2[3];
        memset(c1, 0, (size_t)NG * GB); memset(c2, 0xff, (size_t)NG * GB);
        ud_quant_row(w, cols, bits, c1, s1); ud_quant_row(w, cols, bits, c2, s2);
        CHECK(memcmp(c1, c2, (size_t)NG * GB) == 0 && memcmp(s1, s2, (size_t)NG * 2) == 0,
              "quantize into a dirty buffer differs from a clean buffer at %d bits", bits);
    }
}

/* ================= part 4: section 5.1, checked quantization ================= */
static void part4(void) {
    printf("== part 4: checked quantization interface ==\n");
    char why[256];
    lcg_seed(0x1111222233334444ull);
    for (int bi = 0; bi < 3; bi++) {
        int bits = WIDTHS[bi], GB = ud_gbytes(bits), cols = 256, NG = 2;
        float w[256]; for (int k = 0; k < cols; k++) w[k] = gauss1() * 0.05f;
        uint8_t c1[2 * 256], c2[2 * 256]; uint16_t s1[2], s2[2];
        CHECK(ud_quant_row_checked(w, cols, bits, c1, s1, why, sizeof why) == 0, "checked quant refused a valid row at %d bits: %s", bits, why);
        ud_quant_row(w, cols, bits, c2, s2);
        CHECK(memcmp(c1, c2, (size_t)NG * GB) == 0 && memcmp(s1, s2, 4) == 0, "checked quant output differs from the unchecked path at %d bits", bits);
        /* every refusal leaves the outputs byte-identical to their pre-call state */
        static const float BADV[3] = { NAN, INFINITY, -INFINITY };
        for (int t = 0; t < 3; t++) {
            float bw[256]; memcpy(bw, w, sizeof bw); bw[37] = BADV[t];
            memset(c1, 0x77, (size_t)NG * GB); s1[0] = s1[1] = 0x7777;
            CHECK(ud_quant_row_checked(bw, cols, bits, c1, s1, why, sizeof why) == -1 && why[0],
                  "checked quant accepted a non-finite weight at %d bits (case %d)", bits, t);
            int ok = s1[0] == 0x7777 && s1[1] == 0x7777; for (int j = 0; j < NG * GB; j++) if (c1[j] != 0x77) ok = 0;
            CHECK(ok, "checked quant wrote output on a refused row at %d bits (case %d)", bits, t);
        }
        memset(c1, 0x77, (size_t)NG * GB);
        CHECK(ud_quant_row_checked(w, cols, 4, c1, s1, why, sizeof why) == -1, "checked quant accepted bits=4");
        CHECK(ud_quant_row_checked(NULL, cols, bits, c1, s1, why, sizeof why) == -1, "checked quant accepted a NULL row");
        CHECK(ud_quant_row_checked(w, 0, bits, c1, s1, why, sizeof why) == -1, "checked quant accepted cols=0");
    }
    /* scalar checked encoder: refusal vs saturation are distinct, documented outcomes */
    uint8_t out = 0xa5; int sat = -1;
    CHECK(udec_encode_checked(2.35f, &out, &sat, why, sizeof why) == 0 && sat == 0 && out == udec_encode(2.35f), "scalar checked encode, in range");
    CHECK(udec_encode_checked(10.5f, &out, &sat, why, sizeof why) == 0 && sat == 1 && out == 198, "scalar checked encode, +saturation");
    CHECK(udec_encode_checked(-1e30f, &out, &sat, why, sizeof why) == 0 && sat == 1 && out == 0, "scalar checked encode, -saturation");
    out = 0xa5;
    CHECK(udec_encode_checked(NAN, &out, &sat, why, sizeof why) == -1 && out == 0xa5, "scalar checked encode accepted NaN or wrote on refusal");
    CHECK(udec_encode_checked(INFINITY, &out, &sat, why, sizeof why) == -1 && out == 0xa5, "scalar checked encode accepted +Inf");
    CHECK(udec_encode_checked(-INFINITY, &out, &sat, why, sizeof why) == -1 && out == 0xa5, "scalar checked encode accepted -Inf");
    NOTE("the unchecked udec_encode saturates NaN/Inf by design of its float-domain clamp; the checked boundary refuses them. The difference is deliberate and documented in u_dec_checked.h");
}

/* ================= part 5: section 5.2, checked decode + payload token ================= */
static void part5(void) {
    printf("== part 5: checked decode and validated payload token ==\n");
    char why[256];
    lcg_seed(0x0fedcba987654321ull);
    for (int bi = 0; bi < 3; bi++) {
        int bits = WIDTHS[bi], GB = ud_gbytes(bits), cols = 200, NG = 2, hmax = ud_hmax(bits);
        float w[200], o1[200], o2[200]; for (int k = 0; k < cols; k++) w[k] = gauss1() * 0.05f;
        uint8_t codes[2 * 256]; uint16_t sc[2];
        ud_quant_row(w, cols, bits, codes, sc);
        CHECK(ud_decode_row_checked(codes, sc, cols, bits, o1, why, sizeof why) == 0, "checked decode refused a valid payload at %d bits: %s", bits, why);
        ud_decode_row(codes, sc, cols, bits, o2);
        CHECK(memcmp(o1, o2, sizeof o1) == 0, "checked decode values differ from the unchecked path at %d bits", bits);
        /* out-of-range code refused */
        uint8_t bad[2 * 256]; memcpy(bad, codes, (size_t)NG * GB); ud_put(bits, bad, 3, (unsigned)(2 * hmax + 1));
        CHECK(ud_decode_row_checked(bad, sc, cols, bits, o1, why, sizeof why) == -1, "checked decode accepted an out-of-range code at %d bits", bits);
        /* illegal scales refused */
        uint16_t bsc[2]; memcpy(bsc, sc, sizeof bsc); bsc[0] = 0x8001;
        CHECK(ud_decode_row_checked(codes, bsc, cols, bits, o1, why, sizeof why) == -1, "checked decode accepted a negative scale at %d bits", bits);
        bsc[0] = 0x7e00;
        CHECK(ud_decode_row_checked(codes, bsc, cols, bits, o1, why, sizeof why) == -1, "checked decode accepted a NaN scale at %d bits", bits);
        /* zero scale over non-neutral codes refused */
        bsc[0] = 0;
        CHECK(ud_decode_row_checked(codes, bsc, cols, bits, o1, why, sizeof why) == -1, "checked decode accepted a zero scale over real codes at %d bits", bits);
        /* payload token: validate, intact, mutate, stale */
        ud_tensor T; memset(&T, 0, sizeof T); snprintf(T.name, sizeof T.name, "t"); T.rows = 2; T.cols = cols; T.ngr = NG;
        T.cbytes = (uint64_t)2 * NG * GB; T.sbytes = (uint64_t)2 * NG * 2;
        uint8_t tc[2 * 2 * 256]; uint16_t ts[4];
        for (int r = 0; r < 2; r++) ud_quant_row(w, cols, bits, tc + (size_t)r * NG * GB, ts + (size_t)r * NG);
        ud_payload_token tok;
        CHECK(ud_validate_payload(bits, &T, tc, ts, &tok, why, sizeof why) == 0, "payload validation refused a valid payload at %d bits: %s", bits, why);
        CHECK(ud_payload_token_intact(&tok, bits, &T, tc, ts) == 1, "fresh token not intact at %d bits", bits);
        tc[5] ^= 0x01;
        CHECK(ud_payload_token_intact(&tok, bits, &T, tc, ts) == 0, "token still intact after a code byte changed at %d bits", bits);
        tc[5] ^= 0x01; ts[1] ^= 0x01;
        CHECK(ud_payload_token_intact(&tok, bits, &T, tc, ts) == 0, "token still intact after a scale byte changed at %d bits", bits);
        ts[1] ^= 0x01;
        ud_tensor T2 = T; T2.cbytes -= 1;
        CHECK(ud_validate_payload(bits, &T2, tc, ts, &tok, why, sizeof why) == -1, "validation accepted wrong cbytes at %d bits", bits);
        T2 = T; T2.ngr = 1;
        CHECK(ud_validate_payload(bits, &T2, tc, ts, &tok, why, sizeof why) == -1, "validation accepted wrong ngr at %d bits", bits);
        /* an out-of-range code inside the payload is refused by validation */
        ud_put(bits, tc, 0, (unsigned)(2 * hmax + 5));
        CHECK(ud_validate_payload(bits, &T, tc, ts, &tok, why, sizeof why) == -1, "validation accepted an out-of-range code at %d bits", bits);
    }
}

/* ================= part 6: section 5.2, whole-pack admission ================= */
/* Minimal pack writer, adapted from u_dec_test.c's write_test_pack (same on-disk recipe:
 * ud_hdr_size / ud_al / ud_gen_prefix), so the admission boundary is exercised against real
 * pack files produced exactly the way production packs are written. */
static int write_pack(const char *prefix, int bits) {
    char path[1024]; snprintf(path, sizeof path, "%s.udec%d.nq2", prefix, bits);
    static const struct { const char *name; int rows, cols; } TS[2] = { { "test.alpha", 16, 256 }, { "test.beta", 8, 6656 } };
    ud_tensor T[2]; uint8_t *cd[2]; uint16_t *sc[2]; int GB = ud_gbytes(bits);
    uint64_t tw = 0, tg = 0;
    for (int i = 0; i < 2; i++) {
        memset(&T[i], 0, sizeof T[i]); snprintf(T[i].name, sizeof T[i].name, "%s", TS[i].name);
        T[i].rows = (uint32_t)TS[i].rows; T[i].cols = (uint32_t)TS[i].cols; T[i].ngr = (uint32_t)((TS[i].cols + UP_G - 1) / UP_G);
        cd[i] = (uint8_t *)malloc((size_t)T[i].rows * T[i].ngr * (size_t)GB); sc[i] = (uint16_t *)malloc((size_t)T[i].rows * T[i].ngr * 2);
        float *w = (float *)malloc((size_t)TS[i].rows * TS[i].cols * 4);
        lcg_seed(0x9e3779b97f4a7c15ull ^ up_fnv(UP_FNV0, TS[i].name, strlen(T[i].name)));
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
    FILE *f = fopen(path, "wb"); if (!f) return -1;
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
    return 0;
}
static void flip_byte(const char *path, uint64_t off, int xormask) {
    FILE *f = fopen(path, "r+b"); if (!f) return;
    fseeko(f, (off_t)off, SEEK_SET); int c = fgetc(f);
    fseeko(f, (off_t)off, SEEK_SET); fputc(c ^ xormask, f); fclose(f);
}
static void part6(const char *dir) {
    printf("== part 6: whole-pack admission boundary ==\n");
    char why[512], prefix[1024];
    snprintf(prefix, sizeof prefix, "%s/hardening-test", dir);
    for (int bi = 0; bi < 2; bi++) {
        int bits = bi == 0 ? 12 : 16;
        char path[1100]; snprintf(path, sizeof path, "%s.udec%d.nq2", prefix, bits);
        CHECK(write_pack(prefix, bits) == 0, "could not write the test pack at %d bits", bits);
        ud_admitted A;
        CHECK(ud_admit_pack(&A, path, why, sizeof why) == 0, "admission refused a valid pack at %d bits: %s", bits, why);
        if (!A.admitted) continue;
        CHECK(A.payload_fnv == A.P.gen, "admission fingerprint is not the verified generation hash at %d bits", bits);
        CHECK(ud_admission_intact(&A, why, sizeof why) == 0, "fresh admission not intact at %d bits: %s", bits, why);
        /* mutate one payload byte (a scale byte: stays finite and non-negative, so only the
         * content hash can catch it) -> the admission must go stale */
        flip_byte(path, A.P.t[0].soff, 0x01);
        int rc = ud_admission_intact(&A, why, sizeof why);
        CHECK(rc == -1, "admission still intact after a payload byte changed at %d bits", bits);
        NOTE("stale-admission reason at %d bits: %s", bits, why);
        flip_byte(path, A.P.t[0].soff, 0x01);   /* restore */
        CHECK(ud_admission_intact(&A, why, sizeof why) == 0, "admission did not recover after restoring the byte at %d bits", bits);
        ud_admission_close(&A);
        /* an out-of-range code in the payload is refused at admission time */
        ud_pack P; CHECK(ud_open(&P, path, why, sizeof why) == 0, "reopen for corruption failed: %s", why);
        uint64_t coff = P.t[0].coff; ud_close(&P);
        FILE *f = fopen(path, "r+b"); fseeko(f, (off_t)coff, SEEK_SET); fputc(0xff, f); fputc(0xff, f); fclose(f);
        ud_admitted B;
        CHECK(ud_admit_pack(&B, path, why, sizeof why) == -1 && !B.admitted, "admission accepted a pack with an out-of-range code at %d bits", bits);
        NOTE("corrupt-pack refusal at %d bits: %s", bits, why);
    }
    ud_admitted A;
    CHECK(ud_admit_pack(&A, "/nonexistent/nope.nq2", why, sizeof why) == -1, "admission accepted a missing file");
    CHECK(ud_admission_intact(&A, why, sizeof why) == -1, "intactness claimed for a never-admitted pack");
}

/* ================= part 7: section 6.1, telemetry + strict mode ================= */
static void part7(void) {
    printf("== part 7: quantization telemetry and strict mode ==\n");
    char why[256];
    ud_telemetry tm;
    /* genuinely zero groups */
    { float w[256] = { 0 }; uint8_t codes[2 * 256]; uint16_t sc[2];
      for (int bi = 0; bi < 3; bi++) { int bits = WIDTHS[bi];
          ud_telemetry_reset(&tm);
          CHECK(ud_quant_row_telemetry(w, 256, bits, codes, sc, 0, 0, &tm, why, sizeof why) == 0, "telemetry quant refused a zero row: %s", why);
          CHECK(tm.groups == 2 && tm.zero_groups == 2 && tm.underflow_groups == 0 && tm.weights == 256,
                "zero-row telemetry wrong at %d bits: groups %llu zero %llu underflow %llu", bits,
                (unsigned long long)tm.groups, (unsigned long long)tm.zero_groups, (unsigned long long)tm.underflow_groups);
          CHECK(sc[0] == 0x3c00, "zero group stored scale is not f16(1.0) at %d bits", bits); } }
    /* groups lost to underflow: distinguished from genuine zeros; strict mode refuses */
    { float w[256]; for (int k = 0; k < 256; k++) w[k] = 1e-7f;
      uint8_t codes[2 * 256]; uint16_t sc[2];
      ud_telemetry_reset(&tm);
      CHECK(ud_quant_row_telemetry(w, 256, 8, codes, sc, 0, 0, &tm, why, sizeof why) == 0, "telemetry quant refused a tiny row: %s", why);
      CHECK(tm.underflow_groups == 2 && tm.zero_groups == 0, "underflow groups misclassified: underflow %llu zero %llu",
            (unsigned long long)tm.underflow_groups, (unsigned long long)tm.zero_groups);
      CHECK(sc[0] == 0 && sc[1] == 0, "underflowed groups did not store scale 0");
      memset(codes, 0x77, sizeof codes); sc[0] = sc[1] = 0x7777;
      CHECK(ud_quant_row_telemetry(w, 256, 8, codes, sc, 1, 0, &tm, why, sizeof why) == -1 && why[0],
            "strict mode accepted a row with total group loss");
      CHECK(sc[0] == 0x7777 && codes[0] == 0x77, "strict-mode refusal wrote output");
      NOTE("strict refusal reason: %s", why);
      float ok[256]; for (int k = 0; k < 256; k++) ok[k] = 0.01f * (k % 7 - 3);
      CHECK(ud_quant_row_telemetry(ok, 256, 8, codes, sc, 1, 0, &tm, why, sizeof why) == 0, "strict mode refused a healthy row: %s", why); }
    /* subnormal and saturated scale counters */
    { float w[128]; uint8_t codes[256]; uint16_t sc[1];
      for (int k = 0; k < 128; k++) w[k] = 1e-4f * (k % 5 - 2); w[0] = 1e-3f;   /* UDEC16: s ~ 1e-5, binary16 subnormal */
      ud_telemetry_reset(&tm);
      CHECK(ud_quant_row_telemetry(w, 128, 16, codes, sc, 0, 0, &tm, why, sizeof why) == 0, "subnormal case refused: %s", why);
      CHECK(tm.subnormal_scales == 1, "subnormal scale not counted (h = 0x%04x)", sc[0]);
      for (int k = 0; k < 128; k++) w[k] = 1e33f * (k % 5 - 2); w[0] = 1e36f;   /* UDEC8: s ~ 1e35, saturates binary16 */
      ud_telemetry_reset(&tm);
      CHECK(ud_quant_row_telemetry(w, 128, 8, codes, sc, 0, 0, &tm, why, sizeof why) == 0, "saturated case refused: %s", why);
      CHECK(tm.saturated_scales == 1 && sc[0] == 0x7bff, "saturated scale not counted (h = 0x%04x)", sc[0]);
      /* the 1e36 weight itself: its unclamped count (~1.5e32) is beyond int range; the
       * float-domain clamp must land it definedly on the +hmax code, not in UB */
      CHECK(ud_get(8, codes, 0) == 198, "extreme finite weight did not clamp definedly to the top code (got %u)", ud_get(8, codes, 0)); }
    /* clamped-weight counter, cross-checked against a direct recount with the quantizer's
     * own formula over a deterministic maxima sweep (the F8 regime) */
    { lcg_seed(0x9e3779b97f4a7c15ull);
      for (int bi = 0; bi < 3; bi++) { int bits = WIDTHS[bi], hmax = ud_hmax(bits), step = ud_step(bits);
          uint8_t codes[256]; uint16_t sc[1]; ud_telemetry_reset(&tm);
          uint64_t recount = 0;
          for (int t = 0; t < 2000; t++) {
              float w[128]; float m = 0.05f + frand1() * 2.f;
              for (int k = 0; k < 128; k++) w[k] = (frand1() - 0.5f) * m * 0.5f;
              w[0] = m;
              ud_quant_row_telemetry(w, 128, bits, codes, sc, 0, 0, &tm, why, sizeof why);
              float sd = up_h2f(sc[0]);
              for (int k = 0; k < 128; k++) { float q = rintf((w[k] / sd) * (float)step); if (q > (float)hmax || q < -(float)hmax) recount++; }
          }
          CHECK(tm.clamped_weights == recount, "clamped counter disagrees with the direct recount at %d bits: %llu vs %llu",
                bits, (unsigned long long)tm.clamped_weights, (unsigned long long)recount);
          NOTE("maxima sweep at %d bits: %llu clamped weights over %llu groups", bits,
               (unsigned long long)tm.clamped_weights, (unsigned long long)tm.groups); } }
    /* diagnostic mode: error statistics are populated; and an independent per-group decode
     * respects the spec section-10 bound in each group's own step units */
    { lcg_seed(0x452821e638d01377ull);
      for (int bi = 0; bi < 3; bi++) { int bits = WIDTHS[bi], hmax = ud_hmax(bits), step = ud_step(bits), GB = ud_gbytes(bits);
          float w[4096]; for (int k = 0; k < 4096; k++) w[k] = gauss1() * 0.05f;
          uint8_t codes[32 * 256]; uint16_t sc[32]; ud_telemetry_reset(&tm);
          CHECK(ud_quant_row_telemetry(w, 4096, bits, codes, sc, 0, 1, &tm, why, sizeof why) == 0, "diagnostic quant refused: %s", why);
          CHECK(tm.max_err > 0 && tm.sse > 0 && tm.weights == 4096, "diagnostic statistics not populated at %d bits", bits);
          double bound_steps = 0.5 + hmax * 4.8852e-4 + 0.01, worst = 0;
          for (int g = 0; g < 32; g++) { float sd = up_h2f(sc[g]); if (!(sd > 0.f)) continue; double stp = sd / step;
              for (int k = 0; k < UP_G; k++) { double e = fabs((double)((int)ud_get(bits, codes + (size_t)g * GB, k) - hmax) * stp - w[g * UP_G + k]) / stp; if (e > worst) worst = e; } }
          CHECK(worst <= bound_steps, "per-group decode error %g steps exceeds the spec bound %g at %d bits", worst, bound_steps, bits); } }
}

/* ================= part 8: section 6.2, upward-rounded scale units ================= */
static void part8(void) {
    printf("== part 8: upward-rounded scale (experiment units) ==\n");
    /* ud_f2h_ceil: the result is the smallest binary16 not below s (or the saturation ceiling) */
    lcg_seed(0x243f6a8885a308d3ull);
    int bad = 0;
    for (int t = 0; t < 200000; t++) {
        float s = powf(10.f, -7.f + 12.f * frand1());
        uint16_t h = ud_f2h_ceil(s), hr = up_f2h(s);
        if (!(up_h2f(h) >= s || h == 0x7bffu)) bad++;
        if (h != hr && h != (uint16_t)(hr + 1)) bad++;
        if (h > 0 && up_h2f(h) >= s && up_h2f((uint16_t)(h - 1)) >= s) bad++;   /* not minimal */
    }
    CHECK(bad == 0, "ud_f2h_ceil violated its contract on %d of 200000 samples", bad);
    /* mode 0 of the experiment quantizer reproduces the production quantizer byte-for-byte:
     * the comparison vehicle is faithful before any conclusion is drawn from it */
    for (int bi = 0; bi < 3; bi++) { int bits = WIDTHS[bi], GB = ud_gbytes(bits);
        static const int COLS[4] = { 128, 200, 1000, 4096 };
        for (int ci = 0; ci < 4; ci++) { int cols = COLS[ci], NG = (cols + UP_G - 1) / UP_G;
            float *w = malloc((size_t)cols * 4); uint8_t *c1 = malloc((size_t)NG * GB), *c2 = malloc((size_t)NG * GB);
            uint16_t *s1 = malloc((size_t)NG * 2), *s2 = malloc((size_t)NG * 2);
            lcg_seed(0x1000 + (uint64_t)(bits * 100 + cols));
            for (int k = 0; k < cols; k++) w[k] = gauss1() * (ci == 3 ? 0.5f : 0.05f);
            ud_quant_row(w, cols, bits, c1, s1);
            ud_quant_row_scale_mode(w, cols, bits, 0, c2, s2);
            CHECK(memcmp(c1, c2, (size_t)NG * GB) == 0 && memcmp(s1, s2, (size_t)NG * 2) == 0,
                  "scale-mode RNE differs from production at %d bits, cols %d", bits, cols);
            free(w); free(c1); free(c2); free(s1); free(s2); } }
    /* the upward rule eliminates the F8 clamp wherever the clamp can engage at all:
     * with sd >= ideal, the group maximum's ideal count cannot exceed hmax (fp32 slack in
     * the division chain is orders below the half-step that would be needed).
     * Two regimes, because they differ: with NORMAL binary16 scales the clamp can only move
     * the rounded count when the downward-rounding excess hmax * 4.8852e-4 exceeds half a
     * step: 0.048 steps at UDEC8 and 0.488 at UDEC12 (never), 4.88 steps at UDEC16 (routine).
     * At 8/12 bits the clamp engages in the SUBNORMAL-scale regime, where the scale's
     * relative rounding error grows toward 1. Both regimes are swept. */
    { lcg_seed(0x9e3779b97f4a7c15ull);
      for (int bi = 0; bi < 3; bi++) { int bits = WIDTHS[bi];
          uint8_t codes[256]; uint16_t sc[1]; ud_telemetry tmR, tmC; ud_telemetry_reset(&tmR); ud_telemetry_reset(&tmC);
          for (int t = 0; t < 2000; t++) {
              float w[128]; float m = 0.05f + frand1() * 2.f;
              for (int k = 0; k < 128; k++) w[k] = (frand1() - 0.5f) * m * 0.5f;
              w[0] = m;
              ud_quant_row_scale_mode(w, 128, bits, 0, codes, sc); ud_telemetry_row(w, 128, bits, codes, sc, 0, &tmR);
              ud_quant_row_scale_mode(w, 128, bits, 1, codes, sc); ud_telemetry_row(w, 128, bits, codes, sc, 0, &tmC);
          }
          NOTE("normal-scale maxima sweep at %d bits: clamped weights RNE %llu, upward %llu (2000 groups each)",
               bits, (unsigned long long)tmR.clamped_weights, (unsigned long long)tmC.clamped_weights);
          CHECK(tmC.clamped_weights == 0, "upward-rounded scale still clamped %llu weights at %d bits (normal scales)",
                (unsigned long long)tmC.clamped_weights, bits);
          if (bits == 16) CHECK(tmR.clamped_weights > 0, "normal-scale sweep produced no RNE clamping at 16 bits; the comparison is vacuous");
          else NOTE("at %d bits the normal-scale excess bound (%.3f steps) is below half a step, so RNE clamping cannot engage here; the subnormal sweep below is the operative one", bits, ud_hmax(bits) * 4.8852e-4); }
      for (int bi = 0; bi < 3; bi++) { int bits = WIDTHS[bi]; float vmax = ud_vmax(bits);
          uint8_t codes[256]; uint16_t sc[1]; ud_telemetry tmR, tmC; ud_telemetry_reset(&tmR); ud_telemetry_reset(&tmC);
          for (int t = 0; t < 4000; t++) {
              float w[128]; float m = vmax * powf(2.f, -24.f + 8.f * frand1());   /* s in [2^-24, 2^-16]: subnormal scales */
              for (int k = 0; k < 128; k++) w[k] = (frand1() - 0.5f) * m * 0.5f;
              w[0] = m;
              ud_quant_row_scale_mode(w, 128, bits, 0, codes, sc); ud_telemetry_row(w, 128, bits, codes, sc, 0, &tmR);
              ud_quant_row_scale_mode(w, 128, bits, 1, codes, sc); ud_telemetry_row(w, 128, bits, codes, sc, 0, &tmC);
          }
          NOTE("subnormal-scale maxima sweep at %d bits: clamped weights RNE %llu, upward %llu (4000 groups each)",
               bits, (unsigned long long)tmR.clamped_weights, (unsigned long long)tmC.clamped_weights);
          CHECK(tmR.clamped_weights > 0, "subnormal-scale sweep produced no RNE clamping at %d bits; the comparison is vacuous", bits);
          CHECK(tmC.clamped_weights == 0, "upward-rounded scale still clamped %llu weights at %d bits (subnormal scales)",
                (unsigned long long)tmC.clamped_weights, bits); } }
}

/* ================= part 9: randomized properties ================= */
static void part9(void) {
    printf("== part 9: randomized encode/decode properties ==\n");
    char why[256];
    static const int COLS[5] = { 1, 127, 128, 129, 1000 };
    for (int bi = 0; bi < 3; bi++) { int bits = WIDTHS[bi], GB = ud_gbytes(bits), hmax = ud_hmax(bits), step = ud_step(bits);
        for (int ci = 0; ci < 5; ci++) { int cols = COLS[ci], NG = (cols + UP_G - 1) / UP_G;
            for (int dist = 0; dist < 3; dist++) {
                float *w = malloc((size_t)cols * 4), *out = malloc((size_t)cols * 4);
                uint8_t *c1 = malloc((size_t)NG * GB), *c2 = malloc((size_t)NG * GB);
                uint16_t *s1 = malloc((size_t)NG * 2), *s2 = malloc((size_t)NG * 2);
                lcg_seed(0x777000 + (uint64_t)(bits * 10000 + cols * 10 + dist));
                for (int k = 0; k < cols; k++) {
                    float v = gauss1();
                    if (dist == 1) v = (frand1() - 0.5f) * 4.f;                    /* uniform */
                    if (dist == 2) v = gauss1() / (0.05f + frand1());              /* heavy tail */
                    w[k] = v * 0.05f;
                }
                CHECK(ud_quant_row_checked(w, cols, bits, c1, s1, why, sizeof why) == 0, "property quant refused at %d bits cols %d dist %d: %s", bits, cols, dist, why);
                ud_quant_row(w, cols, bits, c2, s2);
                CHECK(memcmp(c1, c2, (size_t)NG * GB) == 0 && memcmp(s1, s2, (size_t)NG * 2) == 0,
                      "checked/unchecked divergence at %d bits cols %d dist %d", bits, cols, dist);
                ud_decode_row(c1, s1, cols, bits, out);
                double bound_steps = 0.5 + hmax * 4.8852e-4 + 0.01;
                int ok = 1;
                for (int g = 0; g < NG && ok; g++) {
                    float sd = up_h2f(s1[g]); if (!(sd > 0.f)) continue;
                    int n = g * UP_G + UP_G <= cols ? UP_G : cols - g * UP_G;
                    for (int k = 0; k < n; k++) { double e = fabs((double)out[g * UP_G + k] - w[g * UP_G + k]) / (sd / step); if (e > bound_steps) { ok = 0; break; } }
                }
                CHECK(ok, "decode error exceeds the spec section-10 bound at %d bits cols %d dist %d", bits, cols, dist);
                /* padding of a short last group always carries the zero code */
                if (cols % UP_G) { int g = NG - 1, n = cols - g * UP_G; ok = 1;
                    for (int k = n; k < UP_G; k++) if ((int)ud_get(bits, c1 + (size_t)g * GB, k) != hmax) ok = 0;
                    CHECK(ok, "short-group padding is not the zero code at %d bits cols %d", bits, cols); }
                free(w); free(out); free(c1); free(c2); free(s1); free(s2);
            } } }
}

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : ".";
    part1(); part2(); part3(); part4(); part5(); part6(dir); part7(); part8(); part9();
    printf("u_dec_hardening_test: %d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
