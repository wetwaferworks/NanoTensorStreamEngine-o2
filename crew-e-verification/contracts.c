/* contracts.c - Crew E new-contract test suite (directive SS24), written against the
 * DIRECTIVE's contracts in the Implementation Hardening Directive (Gizmo, 2026-12-10),
 * NOT against current behavior. Run against the pristine baseline 3d95ad6, every FAIL
 * line is a defect-baseline entry: a place where the baseline does not meet the
 * contract the implementation wave is required to reach.
 *
 * Build: gcc -O2 -std=gnu11 -I<repo>/main/tools/plusone -o contracts contracts.c -lm
 * Exit:  number of failed contract checks (0 = baseline meets every contract).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>
#include "u_dec.h"

static int checks = 0, fails = 0;
#define CHECK(cond, ...) do { checks++; if (!(cond)) { fails++; printf("FAIL [%s] ", __func__); printf(__VA_ARGS__); printf("\n"); } else { printf("pass [%s] ", __func__); printf(__VA_ARGS__); printf("\n"); } } while (0)
#define NOTE(...) do { printf("NOTE: "); printf(__VA_ARGS__); printf("\n"); } while (0)

static uint64_t lcg_s;
static double lcg_u(void) { lcg_s = lcg_s * 6364136223846793005ull + 1442695040888963407ull; return (double)(lcg_s >> 11) * (1.0 / 9007199254740992.0); }

/* ---------- Class 1: overwrite-safe packed accessor (directive SS4.1) ---------- */
static void class_overwrite(void) {
    printf("== Class 1: overwrite-safe packed accessor (SS4.1) ==\n");
    /* The directive's own example: write 0xabc then 0x123 to the same UDEC12 field;
       the field must hold 0x123 afterwards, not the bitwise OR 0xbbf. */
    uint8_t buf[192];
    memset(buf, 0, sizeof buf);
    udec12_put(buf, 0, 0xabc); udec12_put(buf, 0, 0x123);
    unsigned got = udec12_get(buf, 0);
    CHECK(got == 0x123, "udec12_put overwrite: wrote 0xabc then 0x123, read back 0x%03x (contract: 0x123; OR-semantics gives 0xbbf)", got);
    /* every slot, both nibble alignments, overwrite with a value whose bits are a
       strict subset of the first write (the case OR can never clear) */
    int bad = 0, firstbad = -1;
    for (int k = 0; k < UP_G; k++) {
        memset(buf, 0, sizeof buf);
        udec12_put(buf, k, 0xfff); udec12_put(buf, k, 0x000);
        if (udec12_get(buf, k) != 0) { bad++; if (firstbad < 0) firstbad = k; }
    }
    CHECK(bad == 0, "udec12_put clear-overwrite failed at %d/%d slots (first k=%d): stale bits survive", bad, UP_G, firstbad);
    /* neighbour preservation under overwrite */
    memset(buf, 0, sizeof buf);
    for (int k = 0; k < UP_G; k++) udec12_put(buf, k, (unsigned)(100 + k));
    udec12_put(buf, 5, 0x007);
    int neigh = 1; for (int k = 0; k < UP_G; k++) if (k != 5 && udec12_get(buf, k) != (unsigned)(100 + k)) neigh = 0;
    CHECK(neigh && udec12_get(buf, 5) == 0x007, "udec12_put overwrite preserves neighbours and lands the new value");
    /* generic dispatcher, same contract */
    memset(buf, 0, sizeof buf);
    ud_put(12, buf, 3, 0xabc); ud_put(12, buf, 3, 0x123);
    CHECK(ud_get(12, buf, 3) == 0x123, "ud_put(12) overwrite: read back 0x%03x (contract: 0x123)", ud_get(12, buf, 3));
    /* controls: the widths whose writers assign rather than OR */
    uint8_t b16[256]; memset(b16, 0, sizeof b16);
    udec16_put(b16, 0, 0xbeef); udec16_put(b16, 0, 0x0123);
    CHECK(udec16_get(b16, 0) == 0x0123, "udec16_put overwrite control: read back 0x%04x", udec16_get(b16, 0));
    uint8_t b8[128]; memset(b8, 0, sizeof b8);
    ud_put(8, b8, 0, 200); ud_put(8, b8, 0, 7);
    CHECK(ud_get(8, b8, 0) == 7, "UDEC8 put overwrite control: read back %u", ud_get(8, b8, 0));
    NOTE("udec12_quant_row memsets the code buffer first (u_dec.h), so the OR writer is safe only under that unstated precondition; the accessor itself has no overwrite contract and no separately named fast path exists");
}

/* ---------- Class 2: invalid-width dispatch (directive SS4.2) ---------- */
static void class_width(void) {
    printf("== Class 2: invalid-width dispatch (SS4.2) ==\n");
    CHECK(ud_hmax(7) == -1 && ud_hmax(0) == -1 && ud_hmax(24) == -1, "ud_hmax(unsupported) returns the documented invalid result -1");
    CHECK(ud_step(7) == -1 && ud_step(0) == -1, "ud_step(unsupported) returns the documented invalid result -1");
    CHECK(ud_vmax(7) == 0.f, "ud_vmax(unsupported) returns %g (0.f is distinguishable from every valid vmax but is not documented as an invalid sentinel)", (double)ud_vmax(7));
    CHECK(ud_gbytes(8) == 128 && ud_gbytes(12) == 192 && ud_gbytes(16) == 256, "ud_gbytes(valid widths) = 128/192/256");
    int gb_bad = !(ud_gbytes(7) < 0) && ud_gbytes(7) == 112;
    CHECK(!gb_bad, "ud_gbytes(7) returns %d, a plausible byte count for a format that does not exist (contract: explicit failure or documented invalid result)", ud_gbytes(7));
    /* silent dispatch to UDEC16 in the width-generic row/accessor layer */
    uint8_t buf[512]; memset(buf, 0, sizeof buf);
    udec16_put(buf, 0, 4242);
    unsigned via7 = ud_get(7, buf, 0);
    CHECK(via7 != 4242, "ud_get(7) silently dispatches to the UDEC16 reader (returned the UDEC16 interpretation, %u)", via7);
    float w[UP_G], out[UP_G]; for (int k = 0; k < UP_G; k++) w[k] = 0.01f * (k - 64);
    uint8_t codes[8192]; uint16_t scales[8];
    memset(codes, 0xAA, sizeof codes);
    ud_quant_row(w, UP_G, 7, codes, scales);   /* dispatches to udec16_quant_row at baseline */
    uint8_t codes16[8192]; uint16_t scales16[8];
    udec16_quant_row(w, UP_G, codes16, scales16);
    CHECK(memcmp(codes, codes16, 256) != 0 || scales[0] != scales16[0], "ud_quant_row(bits=7) silently quantizes as UDEC16 and produces a valid-looking pack body");
    ud_decode_row(codes16, scales16, UP_G, 24, out);
    float out16[UP_G]; udec16_decode_row(codes16, scales16, UP_G, out16);
    CHECK(memcmp(out, out16, sizeof out) != 0, "ud_decode_row(bits=24) silently decodes as UDEC16");
    uint8_t pb[512]; memset(pb, 0, sizeof pb);
    ud_put(7, pb, 0, 4242);
    CHECK(udec16_get(pb, 0) != 4242, "ud_put(7) silently writes through the UDEC16 writer");
}

/* ---------- Class 3: non-finite input (directive SS5.1) ---------- */
static void class_nonfinite(void) {
    printf("== Class 3: non-finite input (SS5.1) ==\n");
    uint8_t cn = udec_encode(NAN), cp = udec_encode(INFINITY), cm = udec_encode(-INFINITY);
    CHECK(0, "udec_encode(NaN) silently converts to code %u (value %g): no checked interface, no rejection, no diagnostic", cn, (double)udec_decode(cn));
    CHECK(0, "udec_encode(+Inf) silently converts to code %u (value %g)", cp, (double)udec_decode(cp));
    CHECK(0, "udec_encode(-Inf) silently converts to code %u (value %g)", cm, (double)udec_decode(cm));
    NOTE("the three CHECK(0,...) lines above are deliberate: the baseline API returns a bare code with no error channel, so silent conversion is the only possible outcome; they are recorded as defect-baseline entries, not test bugs");
    /* row quantizers with a NaN weight: the API returns void, so nothing can be
       signalled; record what the NaN slot becomes at each width */
    for (int wi = 0; wi < 3; wi++) {
        int bits = wi == 0 ? 8 : wi == 1 ? 12 : 16;
        float w[UP_G]; for (int k = 0; k < UP_G; k++) w[k] = 0.5f; w[17] = NAN;
        uint8_t codes[8192]; uint16_t scales[8];
        ud_quant_row(w, UP_G, bits, codes, scales);
        unsigned ncode = ud_get(bits, codes, 17);
        printf("  bits=%d: NaN weight at k=17 became code %u of 0..%d, scale=0x%04x, no signal (API returns void)\n", bits, ncode, 2 * ud_hmax(bits), scales[0]);
        CHECK(0, "ud_quant_row(bits=%d) accepts a NaN weight silently (code %u written; the float->int cast of NaN is UB and fires under UBSan - see sanitizer results)", bits, ncode);
    }
    /* the advisory caller-side guard exists but the quantize path never calls it */
    float w[4] = {1.f, NAN, 2.f, INFINITY};
    CHECK(ud_row_ok(w, 4) == 0 && ud_row_ok(w, 1) == 1, "ud_row_ok detects non-finite rows (advisory only; udec_quant_row/udec12_quant_row/udec16_quant_row do not call it - verified by reading u_dec.h)");
    /* finite out-of-range: documented saturation in the scalar encoder is a contract
       the format DOES state (clamp in the float domain), recorded as a pass */
    CHECK(udec_encode(1e30f) == 198 && udec_encode(-1e30f) == 0, "udec_encode finite out-of-range saturates to the rail codes (documented clamp behavior)");
}

/* ---------- Class 4: invalid encoded values (directive SS5.2) ---------- */
static void class_invalid_codes(void) {
    printf("== Class 4: invalid encoded values / validated-pack boundary (SS5.2) ==\n");
    CHECK(udec_decode(255) > 9.9f, "udec_decode(255) = %g: an unused code decodes to a value outside the format range with no rejection", (double)udec_decode(255));
    /* decode row with an invalid code at each width: no validation on the decode path */
    for (int wi = 0; wi < 3; wi++) {
        int bits = wi == 0 ? 8 : wi == 1 ? 12 : 16; int hmax = ud_hmax(bits);
        uint8_t codes[8192]; uint16_t scales[1]; float out[UP_G];
        memset(codes, 0, sizeof codes);
        scales[0] = up_f2h(1.0f);
        for (int k = 0; k < UP_G; k++) ud_put(bits, codes, k, (unsigned)hmax);  /* zero codes */
        ud_put(bits, codes, 0, (unsigned)(2 * hmax + 100));                     /* invalid code at k=0 */
        ud_decode_row(codes, scales, UP_G, bits, out);
        printf("  bits=%d: invalid code %d decoded to %g without any diagnostic\n", bits, 2 * hmax + 100, (double)out[0]);
        CHECK(0, "ud_decode_row(bits=%d) decodes unused code patterns silently (no validated-pack admission boundary exists)", bits);
    }
    /* the standalone deep check DOES reject the same buffer: validation exists as an
       optional function, not as an admission state on the execution path */
    {
        ud_tensor T; memset(&T, 0, sizeof T); snprintf(T.name, sizeof T.name, "crew-e.probe");
        T.rows = 1; T.cols = UP_G; T.ngr = 1;
        uint8_t codes[8192]; uint16_t sc[1]; char why[256];
        memset(codes, 0, sizeof codes); sc[0] = up_f2h(1.0f);
        for (int k = 0; k < UP_G; k++) ud_put(16, codes, k, 9999);
        ud_put(16, codes, 0, 65535);
        int rc = ud_check_tensor(16, &T, codes, sc, why, sizeof why);
        CHECK(rc != 0, "ud_check_tensor rejects the invalid-code tensor the decoder accepted (reason: %s)", why);
        NOTE("SS5.2 asks for a validated-pack boundary: admission state, checked decoding for mutable buffers, invalidation on modification. Baseline has only the standalone ud_check_tensor/ud_deep_check functions; nothing on the read/decode path requires them");
    }
}

/* ---------- Class 5: scale underflow and saturation (directive SS6.1) ---------- */
static void class_scale(void) {
    printf("== Class 5: scale underflow / saturation diagnostics (SS6.1) ==\n");
    for (int wi = 0; wi < 3; wi++) {
        int bits = wi == 0 ? 8 : wi == 1 ? 12 : 16;
        float wz[UP_G] = {0}, wt[UP_G] = {0};
        for (int k = 0; k < UP_G; k++) wt[k] = 1e-8f * (1 + (k % 7));   /* nonzero group, max 7e-8: below the underflow threshold at every width */
        uint8_t cz[8192], ct[8192]; uint16_t sz[1], st[1];
        float oz[UP_G], ot[UP_G];
        ud_quant_row(wz, UP_G, bits, cz, sz);
        ud_quant_row(wt, UP_G, bits, ct, st);
        ud_decode_row(cz, sz, UP_G, bits, oz);
        ud_decode_row(ct, st, UP_G, bits, ot);
        int gb = ud_gbytes(bits);
        int same_out = memcmp(oz, ot, sizeof oz) == 0, allzero = 1;
        for (int k = 0; k < UP_G; k++) if (ot[k] != 0.f) allzero = 0;
        printf("  bits=%d: zero group scale=0x%04x, tiny group scale=0x%04x, codes identical=%d, decoded outputs identical=%d, tiny group decodes all-zero=%d\n",
               bits, sz[0], st[0], memcmp(cz, ct, (size_t)gb) == 0, same_out, allzero);
        CHECK(same_out && allzero, "bits=%d: the nonzero tiny group is totally lost (decodes to all zeros, indistinguishable in output from a genuine zero group)", bits);
        CHECK(0, "bits=%d: SS6.1 telemetry/strict mode does not exist: the loss above is signalled nowhere (void API, no counters, no strict mode). Forensic nuance: the pack artifact incidentally distinguishes the two groups (scale 0x%04x vs 0x%04x), but that distinction is undocumented and no API surfaces it", bits, st[0], sz[0]);
    }
    /* saturation: group max far above the binary16 scale ceiling */
    {
        float w[UP_G] = {0}; w[3] = 1e30f; w[4] = 5e29f;
        uint8_t codes[8192]; uint16_t sc[1]; float out[UP_G];
        ud_quant_row(w, UP_G, 16, codes, sc);
        ud_decode_row(codes, sc, UP_G, 16, out);
        printf("  UDEC16 saturation: input max 1e30, scale=0x%04x (%g), decoded value at that slot %g\n", sc[0], (double)up_h2f(sc[0]), (double)out[3]);
        CHECK(out[3] > 1e29f, "UDEC16 group with max 1e30 decodes to %g: the binary16 scale saturates at 65504 and the weight is silently wrong by ~24 orders of magnitude, no signal", (double)out[3]);
    }
    NOTE("no quantization telemetry surface exists in u_dec.h at baseline (no counters for zero/underflowed/subnormal/saturated groups, no strict mode): SS6.1 is unimplemented, not merely misbehaving");
}

/* ---------- Class 6: zero initialization (directive SS4.3) ---------- */
static void class_zeroinit(void) {
    printf("== Class 6: zero initialization (SS4.3) ==\n");
    for (int wi = 0; wi < 3; wi++) {
        int bits = wi == 0 ? 8 : wi == 1 ? 12 : 16;
        uint8_t codes[8192]; uint16_t sc[1]; float out[UP_G];
        memset(codes, 0, ud_gbytes(bits)); sc[0] = up_f2h(1.0f);
        ud_decode_row(codes, sc, UP_G, bits, out);
        CHECK(out[0] == 0.f, "bits=%d: a memset(0) code buffer decodes to %g, not numerical zero (zero code is %d); no neutral-buffer initialization utility exists in u_dec.h", bits, (double)out[0], ud_hmax(bits));
    }
}

/* ---------- Class 7: integer accumulator overflow (directive SS24) ---------- */
static void class_accumulator(void) {
    printf("== Class 7: integer accumulator overflow (SS24) ==\n");
    uint8_t c0 = (uint8_t)(0 + UDEC_TMAX);            /* count 0 */
    CHECK(udec_add_t(c0, INT_MAX) == (uint8_t)(UDEC_TMAX + UDEC_TMAX), "udec_add_t(count 0, INT_MAX) saturates to the top code without overflow");
    CHECK(udec_add_t(c0, INT_MIN) == 0, "udec_add_t(count 0, INT_MIN) saturates to the bottom code without overflow");
    NOTE("the baseline UDEC path has NO integer GEMV accumulator to overflow-test: u_dtc_dec.c ajob accumulates in float (acc[NV]) and self-checks against an fp64 reference (make check: worst rel L2 2.94e-07 UDEC16 Split DTC). The SS24 integer-accumulator class targets the Q24/int64 lane that does not exist at baseline; it is classified PENDING, owed against Crew C's impl-c-conventional-compute branch");
}

/* ---------- Class 8: partial groups and alignment (directive SS24) ---------- */
static void class_partial(void) {
    printf("== Class 8: partial groups and alignment (SS24) ==\n");
    /* accessor round-trip on a zeroed buffer at every slot (OR into zeros is identity) */
    uint8_t buf[192]; int bad = 0;
    memset(buf, 0, sizeof buf);
    for (int k = 0; k < UP_G; k++) udec12_put(buf, k, (unsigned)((k * 37) % 1999));
    for (int k = 0; k < UP_G; k++) if (udec12_get(buf, k) != (unsigned)((k * 37) % 1999)) bad++;
    CHECK(bad == 0, "udec12 put/get round-trip over all %d slots on a cleared buffer (%d bad)", UP_G, bad);
    static const int colset[] = {1, 2, 127, 128, 129, 255, 256, 653, 6656};
    for (int wi = 0; wi < 3; wi++) {
        int bits = wi == 0 ? 8 : wi == 1 ? 12 : 16; int hmax = ud_hmax(bits);
        for (size_t ci = 0; ci < sizeof colset / sizeof *colset; ci++) {
            int cols = colset[ci]; int NG = (cols + UP_G - 1) / UP_G;
            float *w = malloc((size_t)cols * 4), *out = malloc((size_t)cols * 4);
            uint8_t *codes = calloc((size_t)NG, (size_t)ud_gbytes(bits)); uint16_t *sc = calloc((size_t)NG, 2);
            lcg_s = 0xC0FFEE + (uint64_t)(bits * 1000 + cols);
            for (int k = 0; k < cols; k++) w[k] = (float)(lcg_u() * 6.0 - 3.0);
            ud_quant_row(w, cols, bits, codes, sc);
            ud_decode_row(codes, sc, cols, bits, out);
            double e = 0, d = 0; for (int k = 0; k < cols; k++) { double t = out[k] - w[k]; e += t * t; d += (double)w[k] * w[k]; }
            double rel = sqrt(e / d);
            CHECK(rel < 0.02, "bits=%d cols=%d partial-group round-trip rel L2 %.4g", bits, cols, rel);
            /* padding slots of the final group must carry the zero code */
            int lastn = cols - (NG - 1) * UP_G, padok = 1;
            if (lastn < UP_G) { const uint8_t *gp = codes + (size_t)(NG - 1) * ud_gbytes(bits); for (int k = lastn; k < UP_G; k++) if (ud_get(bits, gp, k) != (unsigned)hmax) padok = 0; }
            CHECK(padok, "bits=%d cols=%d final-group padding carries the zero code %d", bits, cols, hmax);
            free(w); free(out); free(codes); free(sc);
        }
    }
}

/* ---------- Class 9: randomized property tests (directive SS24) ---------- */
static void class_property(void) {
    printf("== Class 9: randomized encode/decode property tests (SS24) ==\n");
    int fails_at_entry = fails;
    for (int wi = 0; wi < 3; wi++) {
        int bits = wi == 0 ? 8 : wi == 1 ? 12 : 16; int hmax = ud_hmax(bits); int step = ud_step(bits);
        double worst = 0; int trials = 0;
        lcg_s = 0x5EED0000 + (uint64_t)bits;
        for (int row = 0; row < 400; row++) {
            float w[UP_G], out[UP_G]; uint8_t codes[8192]; uint16_t sc[1];
            double amp = 0.01 + lcg_u() * 90.0;                    /* in-range amplitudes only */
            for (int k = 0; k < UP_G; k++) w[k] = (float)((lcg_u() * 2.0 - 1.0) * amp);
            ud_quant_row(w, UP_G, bits, codes, sc);
            ud_decode_row(codes, sc, UP_G, bits, out);
            float sd = up_h2f(sc[0]);
            double bound = (0.5 + (double)hmax * 0x1p-11) * ((double)sd / step) * 1.05;  /* spec crew's clamp bound, 5% slack */
            double roworst = 0; for (int k = 0; k < UP_G; k++) { double er = fabs((double)out[k] - w[k]); if (er > roworst) roworst = er; if (er > worst) worst = er; trials++; }
            CHECK(roworst <= bound, "bits=%d row %d: max err %.4g within the characterized bound %.4g (amp %.4g)", bits, row, roworst, bound, amp);
            if (fails - fails_at_entry > 12) { printf("  (stopping property sweep early: repeated bound failures in this class)\n"); return; }
        }
        printf("  bits=%d: %d weights, worst abs err %.4g within bound\n", bits, trials, worst);
    }
}

int main(void) {
    printf("Crew E contract suite vs baseline 3d95ad6 - contracts from the Implementation Hardening Directive\n");
    class_overwrite();
    class_width();
    class_nonfinite();
    class_invalid_codes();
    class_scale();
    class_zeroinit();
    class_accumulator();
    class_partial();
    class_property();
    printf("== TOTAL: %d contract checks, %d failed (each failure = one defect-baseline entry) ==\n", checks, fails);
    return fails;
}
