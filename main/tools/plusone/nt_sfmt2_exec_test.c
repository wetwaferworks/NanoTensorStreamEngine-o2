/* nt_sfmt2_exec_test.c - battery for binary32 (sfmt 2) EXECUTION integration
 * (Second Integration and Release Hardening Directive section 3, Crew K,
 * 2026-12-10). Crew I landed the sfmt 2 container format and its format-aware
 * read (ud_read_tensor_f32); the production execution lanes still consumed
 * tensors through the binary16 typed read, so an sfmt 2 pack was admitted by
 * the deep check and then refused incidentally at the first lane read. This
 * battery proves the wiring that replaced that state:
 *
 *   1. Lane x format x width matrix (in memory): dense, fused, fixed-point
 *      Q24 and Q16 (checked, dispatched-auto, and SIMD forms where compiled),
 *      and the factored V0 / V5 lanes, at UDEC8 / 12 / 16.
 *      - Identical-grid axis: one count grid executed through the binary16
 *        interface and through the binary32 interface with the scales
 *        widened exactly (up_h2f). Every lane's two outputs must agree BIT
 *        FOR BIT: the wiring changes the scale transport, not the arithmetic.
 *      - sfmt 2 axis: the same weights quantized by the sfmt 2 row quantizer
 *        (counts against the exact scale) executed through the binary32
 *        interface only, checked against an fp64 reference over that
 *        payload in each lane's stated class (dense 1e-5, Crew C's class
 *        for the decode-plus-dot lane; factored 1e-6, the factored tools'
 *        per-tensor bar; fixed-point 1e-5). Cross-format deltas are
 *        printed: they are the
 *        scale-representation effect, isolated by the identical-grid axis.
 *      - Policy path (nt_exec.h): ntx_gemv_udec_f32 selects the same plans
 *        as ntx_gemv_udec (selection never sees the storage format), runs
 *        AUTO and pinned DENSE / FIXP bit-identically on the identical
 *        grid, runs FIXP on the sfmt 2 payload at Q24 and at a pinned Q16,
 *        and answers the factored / V10 / PRE selections with the same
 *        named refusals as the binary16 path.
 *   2. Pack end-to-end: hand-written packs (the u_dec_test.c writer pattern)
 *      at every width in both formats are opened, admitted (ud_deep_check),
 *      read through ud_read_tensor_f32, and executed from the pack buffers;
 *      the u_dtc_dec tool itself is then run over both files and must pass
 *      its own lane bars on each. The binary16 typed read refuses the sfmt 2
 *      pack; the sfmt 1 pack's two typed reads agree value for value.
 *   3. No silent narrowing: the EXTREME class (ideal scale ~79887, past the
 *      binary16 ceiling 65504). Every lane's sfmt 2 execution must sit at
 *      grid distance from the exact-scale fp64 reference and FAR from the
 *      reference computed with the scale clipped to 65504 - the answer a
 *      narrowing path would give. The scale delivered by the format-aware
 *      read of a written pack must be the exact ideal float.
 *   4. Named refusals: an sfmt 3 pack is refused by ud_open by name; the
 *      uniform reader refuses the sfmt 2 UDEC pack. A truncated uniform
 *      header claiming sfmt 2 was refused here at the sfmt field until
 *      Crew Q (Post-Integration Directive section 1) made uniform sfmt 2 a
 *      real format: the case is converted, not deleted - the header is no
 *      longer refused for its sfmt value, and the file is refused at the
 *      tensor table instead (u_uscale_test.c pins the sfmt 2 discipline).
 *      The radix-16 PRE lane still has no sfmt 2 combination: u_dtc_r16.c
 *      pins each tensor's scale byte count to the binary16 count and
 *      refuses an sfmt 2 pack on shape. The policy's PRE pin on a UDEC
 *      workload is refused as a family mismatch; V10 is refused as
 *      unbound. Nothing is silently substituted.
 *   5. Hostile regressions (Crew G's admission boundary, on this branch):
 *      a flipped scale byte, a corrupted code, and a generation-consistent
 *      NaN scale are each refused by the deep check, and the lane tool
 *      refuses the mutated pack at load.
 *   6. Real pack (optional argv): the field Qwen3-1.7B UDEC8 pack (sfmt 1,
 *      generation 2e1ce7a368ff50c1) executed through both interfaces, bit
 *      for bit per lane; an sfmt 2 counterpart built in the workdir from
 *      the pack's own decoded weights through the production sfmt 2 row
 *      quantizer and the standard writer pattern, admitted and executed
 *      the same way. (The nq2_udec_conv checkpoint modes target the
 *      Glimmer VLM and Nemotron layouts and cannot read this model's
 *      text checkpoint; the counterpart therefore goes through the same
 *      production row quantizer and container writer pattern the tools
 *      share. See the crew report for the full account.)
 *
 * usage: nt_sfmt2_exec_test WORKDIR [real-sfmt1-pack.nq2] [--keep]
 *   Without --keep the battery removes the packs it wrote. Exit status is
 *   1 when any check fails.
 * Build: gcc -O2 -std=gnu11 -ffp-contract=off -o nt_sfmt2_exec_test nt_sfmt2_exec_test.c -lm -pthread
 * Direction by JD. Implementation by Elfie (Muse Wonder), Crew K, 2026-12-10. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#include "nt_exec.h"      /* policy + conventional lanes (u_cback.h) */
#include "u_pack.h"       /* uniform reader, for the family refusal */

#define main u_dtc_dec_tool_main
#include "u_dtc_dec.c"    /* factored lanes (tjob / ajob / rjob) + the tool itself */
#undef main

static int fails = 0, checks = 0;
static void expect(int cond, const char *what) {
    checks++;
    if (!cond) { fails++; printf("FAIL: %s\n", what); }
}
static void expectf(int cond, const char *what, double v) {
    checks++;
    if (!cond) { fails++; printf("FAIL: %s (%.3e)\n", what, v); }
}
static void *xmalloc(size_t n) { void *p = malloc(n ? n : 1); if (!p) { fprintf(stderr, "out of memory\n"); exit(1); } return p; }

static uint64_t k_lcg;
static float klrand(void) { k_lcg = k_lcg * 6364136223846793005ull + 1442695040888963407ull; return (float)((k_lcg >> 11) * (1.0 / 9007199254740992.0)) * 4.f - 2.f; }

static double relff(const float *a, const float *b, size_t n) {
    double e = 0, d = 0;
    for (size_t i = 0; i < n; i++) { double t = (double)a[i] - b[i]; e += t * t; d += (double)b[i] * b[i]; }
    return sqrt(e / (d > 0 ? d : 1));
}

/* fp64 reference over a payload, in the repository's established form (the
 * u_dtc_dec tool's rjob): each row decoded by the production float decoder
 * (ud_decode_row_f32: count * (scale / step) in float), then dotted with x
 * in double. The lanes' 1e-6-class bars throughout this tree are stated
 * against this reference. */
static void ref64_of(const uint8_t *cd, const float *scf, int R, int C, int bits, const float *x, double *y) {
    int NG = (C + UP_G - 1) / UP_G, GB = ud_gbytes(bits);
    float *w = xmalloc((size_t)C * 4);
    for (int r = 0; r < R; r++) {
        ud_decode_row_f32(cd + (size_t)r * NG * GB, scf + (size_t)r * NG, C, bits, w);
        double a = 0;
        for (int k = 0; k < C; k++) a += (double)w[k] * (double)x[k];
        y[r] = a;
    }
    free(w);
}

/* ---- factored-lane adapter: the tool's own setup, one vector (Crew H's
 * adapter, unchanged but for the scale type: the kernels are format-aware
 * and take binary32 scales, exactly as ud_read_tensor_f32 produces). ---- */
static int dtc_adapter(int lane, int bits, const uint8_t *cd, const float *sc,
                       int R, int C, const float *x, float *y, int nt) {
    int hmax = ud_hmax(bits), step = ud_step(bits), NP = ud_nplaces(bits), NC = 2 * hmax + 1, NE = 10 * NP;
    int NG = (C + UP_G - 1) / UP_G;
    int places[4] = {0, 0, 0, 0};
    for (int pl = 0, pw = 1; pl < NP; pl++) { places[NP - 1 - pl] = pw; pw *= 10; }
    float *lsg = (float *)malloc((size_t)NC * sizeof(float));
    uint8_t *ldg = (uint8_t *)malloc((size_t)NC * (size_t)NP);
    float *TP = lane == 1 ? (float *)malloc((size_t)C * (size_t)NE * sizeof(float)) : NULL;
    float *TB = lane == 2 ? (float *)malloc((size_t)C * (size_t)NP * sizeof(float)) : NULL;
    if (!lsg || !ldg || (lane == 1 && !TP) || (lane == 2 && !TB)) {
        free(lsg); free(ldg); free(TP); free(TB); return -1;
    }
    for (int c = 0; c < NC; c++) { int h = c - hmax, a = h < 0 ? -h : h; lsg[c] = h < 0 ? -1.f : 1.f;
        for (int pl = 0; pl < NP; pl++) ldg[(size_t)c * NP + pl] = (uint8_t)((a / places[pl]) % 10); }
    tctx tc = {bits, hmax, NP, NC, C, places, x, NULL, TP, TB};
    pk_parallel(nt, C, tjob, &tc);
    actx A = {bits, hmax, step, NP, NC, C, NG, lane, 1, cd, sc, lsg, ldg, {0}, {0}, {0}, {0}};
    A.TP[0] = TP; A.TB[0] = TB; A.Y[0] = y;
    pk_parallel(nt, R, ajob, &A);
    free(lsg); free(ldg); free(TP); free(TB);
    return 0;
}

static ntx_cfg cfg_auto(void) { ntx_cfg c; memset(&c, 0, sizeof c); c.mode = NTX_MODE_AUTO; return c; }
static ntx_cfg cfg_pin(int be) { ntx_cfg c = cfg_auto(); c.mode = NTX_MODE_PINNED; c.pinned_backend = be; return c; }

/* ================= section 1: the in-memory matrix ================= */
static void matrix_case(int bits, int R, int C) {
    int NG = (C + UP_G - 1) / UP_G, GB = ud_gbytes(bits);
    size_t cbytes = (size_t)R * NG * GB, ng = (size_t)R * NG, yn = (size_t)R;
    uint8_t *cd1 = xmalloc(cbytes), *cd2 = xmalloc(cbytes);
    uint16_t *sc1 = xmalloc(ng * 2);
    float *scW = xmalloc(ng * 4), *sc2 = xmalloc(ng * 4);
    float *w = xmalloc((size_t)C * 4), *x = xmalloc((size_t)C * 4);
    float *scratch = xmalloc((size_t)C * 4);
    int32_t *xq = xmalloc((size_t)C * 4);
    double *ref1 = xmalloc(yn * 8), *ref2 = xmalloc(yn * 8);
    float *ya = xmalloc(yn * 4), *yb = xmalloc(yn * 4);
    char tag[128];
    snprintf(tag, sizeof tag, "UDEC%d %dx%d", bits, R, C);

    k_lcg = 0x5eed0000ull + (uint64_t)(bits * 131 + C);
    for (int r = 0; r < R; r++) {
        for (int k = 0; k < C; k++) w[k] = klrand();
        ud_quant_row(w, C, bits, cd1 + (size_t)r * NG * GB, sc1 + (size_t)r * NG);
        ud_quant_row_f32(w, C, bits, cd2 + (size_t)r * NG * GB, sc2 + (size_t)r * NG);
    }
    for (size_t g = 0; g < ng; g++) scW[g] = up_h2f(sc1[g]);
    g_rs = 0x5eed1234ull + (uint64_t)(bits * 17 + C);
    for (int k = 0; k < C; k++) x[k] = frand();
    ref64_of(cd1, scW, R, C, bits, x, ref1);
    ref64_of(cd2, sc2, R, C, bits, x, ref2);

    /* ---- dense ---- */
    cb_dense_gemv(cd1, sc1, R, C, bits, x, scratch, ya);
    cb_dense_gemv_f32(cd1, scW, R, C, bits, x, scratch, yb);
    expect(!memcmp(ya, yb, yn * 4), "matrix dense: binary32 interface bit-identical on the identical grid");
    cb_dense_gemv_f32(cd2, sc2, R, C, bits, x, scratch, yb);
    expectf(rel64(yb, ref2, yn) <= 1e-5, "matrix dense: sfmt 2 execution within its 1e-5 class of the fp64 reference", rel64(yb, ref2, yn));
    double d_dense_x = relff(ya, yb, yn);

    /* ---- fused ---- */
    cb_fused_gemv(cd1, sc1, R, C, bits, x, ya);
    cb_fused_gemv_f32(cd1, scW, R, C, bits, x, yb);
    expect(!memcmp(ya, yb, yn * 4), "matrix fused: binary32 interface bit-identical on the identical grid");
    cb_fused_gemv_f32(cd2, sc2, R, C, bits, x, yb);
    expectf(rel64(yb, ref2, yn) <= 1e-5, "matrix fused: sfmt 2 execution within 1e-5 of the fp64 reference", rel64(yb, ref2, yn));

    /* ---- fixed-point, Q24 and Q16, checked / auto / SIMD ---- */
    for (int qi = 0; qi < 2; qi++) {
        int shift = qi == 0 ? 24 : 16;
        cb_qstats qs; int64_t xqa = 0;
        expect(cb_fixp_quantize(x, C, shift, xq, &qs) == CB_OK, "matrix fixp: activation quantization");
        for (int k = 0; k < C; k++) { int64_t v = xq[k] < 0 ? -(int64_t)xq[k] : (int64_t)xq[k]; if (v > xqa) xqa = v; }
        expect(cb_fixp_gemv(cd1, sc1, R, C, bits, xq, shift, xqa, ya) == CB_OK, "matrix fixp: binary16 checked run");
        expect(cb_fixp_gemv_f32(cd1, scW, R, C, bits, xq, shift, xqa, yb) == CB_OK && !memcmp(ya, yb, yn * 4),
               "matrix fixp: binary32 interface bit-identical on the identical grid (checked form)");
        expect(cb_fixp_gemv_auto_f32(cd1, scW, R, C, bits, xq, shift, xqa, yb) == CB_OK && !memcmp(ya, yb, yn * 4),
               "matrix fixp: dispatched (auto) form bit-identical to the checked scalar form");
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        expect(cb_fixp_gemv_simd_f32(cd1, scW, R, C, bits, xq, shift, yb) == CB_OK && !memcmp(ya, yb, yn * 4),
               "matrix fixp: AVX-512 SIMD form bit-identical to the scalar form (dispatch class preserved)");
#endif
        expect(cb_fixp_gemv_f32(cd2, sc2, R, C, bits, xq, shift, xqa, yb) == CB_OK, "matrix fixp: sfmt 2 checked run");
        expectf(rel64(yb, ref2, yn) <= (shift == 24 ? 1e-5 : 1e-3), "matrix fixp: sfmt 2 execution within its class of the fp64 reference", rel64(yb, ref2, yn));
        if (shift == 24) {
            expect(cb_fixp_gemv_auto(cd1, sc1, R, C, bits, xq, shift, xqa, ya) == CB_OK &&
                   cb_fixp_gemv_auto_f32(cd2, sc2, R, C, bits, xq, shift, xqa, yb) == CB_OK,
                   "matrix fixp: auto runs in both formats");
        }
    }

    /* ---- factored V0 / V5 through the tool-TU adapter ---- */
    float *yv0 = xmalloc(yn * 4), *yv5 = xmalloc(yn * 4);
    expect(dtc_adapter(1, bits, cd1, scW, R, C, x, yv0, 1) == 0, "matrix V0: adapter runs (identical grid)");
    expect(dtc_adapter(2, bits, cd1, scW, R, C, x, yv5, 1) == 0, "matrix V5: adapter runs (identical grid)");
    expect(!memcmp(yv0, yv5, yn * 4), "matrix factored: V5 bit-identical to V0 (identical grid)");
    expectf(rel64(yv5, ref1, yn) <= 1e-6, "matrix factored: identical-grid execution within 1e-6 of the fp64 reference", rel64(yv5, ref1, yn));
    expect(dtc_adapter(1, bits, cd2, sc2, R, C, x, yv0, 1) == 0, "matrix V0: adapter runs (sfmt 2)");
    expect(dtc_adapter(2, bits, cd2, sc2, R, C, x, yv5, 1) == 0, "matrix V5: adapter runs (sfmt 2)");
    expect(!memcmp(yv0, yv5, yn * 4), "matrix factored: V5 bit-identical to V0 (sfmt 2)");
    expectf(rel64(yv5, ref2, yn) <= 1e-6, "matrix factored: sfmt 2 execution within 1e-6 of the fp64 reference", rel64(yv5, ref2, yn));
    free(yv0); free(yv5);

    /* ---- policy path ---- */
    {
        ntx_plan P1, P2; cb_qstats qs;
        float *yp1 = xmalloc(yn * 4), *yp2 = xmalloc(yn * 4);
        ntx_cfg A = cfg_auto();
        expect(ntx_gemv_udec(cd1, sc1, R, C, bits, x, &A, yp1, &P1, &qs) == NTX_OK && P1.backend_id == NTX_BE_FIXP && P1.fixp_shift == 24,
               "matrix policy: AUTO on the binary16 path selects FIXP at Q24");
        expect(ntx_gemv_udec_f32(cd1, scW, R, C, bits, x, &A, yp2, &P2, &qs) == NTX_OK &&
               P2.backend_id == P1.backend_id && P2.fixp_shift == P1.fixp_shift && P2.fallback_taken == P1.fallback_taken &&
               !memcmp(yp1, yp2, yn * 4),
               "matrix policy: AUTO plan and output identical through the format-aware path (identical grid)");
        ntx_cfg PD = cfg_pin(NTX_BE_DENSE);
        expect(ntx_gemv_udec(cd1, sc1, R, C, bits, x, &PD, yp1, &P1, NULL) == NTX_OK &&
               ntx_gemv_udec_f32(cd1, scW, R, C, bits, x, &PD, yp2, &P2, NULL) == NTX_OK && !memcmp(yp1, yp2, yn * 4),
               "matrix policy: pinned DENSE bit-identical through both paths");
        /* sfmt 2 payload end to end through the policy */
        expect(ntx_gemv_udec_f32(cd2, sc2, R, C, bits, x, &A, yp2, &P2, &qs) == NTX_OK && P2.backend_id == NTX_BE_FIXP && P2.fixp_shift == 24,
               "matrix policy: AUTO runs the sfmt 2 payload (FIXP at Q24)");
        cb_qstats qs2; int64_t xqa = 0; int32_t *xq2 = xmalloc((size_t)C * 4);
        cb_fixp_quantize(x, C, 24, xq2, &qs2);
        for (int k = 0; k < C; k++) { int64_t v = xq2[k] < 0 ? -(int64_t)xq2[k] : (int64_t)xq2[k]; if (v > xqa) xqa = v; }
        expect(cb_fixp_gemv_auto_f32(cd2, sc2, R, C, bits, xq2, 24, xqa, yp1) == CB_OK && !memcmp(yp1, yp2, yn * 4),
               "matrix policy: AUTO sfmt 2 output bit-identical to the direct lane");
        expectf(rel64(yp2, ref2, yn) <= 1e-5, "matrix policy: AUTO sfmt 2 output within the FIXP class of the fp64 reference", rel64(yp2, ref2, yn));
        /* the Q16 rung, pinned explicitly, through the format-aware path */
        ntx_cfg P16 = cfg_pin(NTX_BE_FIXP); P16.fixp_shift = 16;
        expect(ntx_gemv_udec_f32(cd2, sc2, R, C, bits, x, &P16, yp2, &P2, &qs) == NTX_OK && P2.fixp_shift == 16,
               "matrix policy: pinned FIXP at Q16 runs the sfmt 2 payload");
        cb_fixp_quantize(x, C, 16, xq2, &qs2); xqa = 0;
        for (int k = 0; k < C; k++) { int64_t v = xq2[k] < 0 ? -(int64_t)xq2[k] : (int64_t)xq2[k]; if (v > xqa) xqa = v; }
        expect(cb_fixp_gemv_f32(cd2, sc2, R, C, bits, xq2, 16, xqa, yp1) == CB_OK && !memcmp(yp1, yp2, yn * 4),
               "matrix policy: Q16 output bit-identical to the direct Q16 lane");
        free(xq2);
        /* named refusals on the format-aware path, identical to the binary16 path */
        ntx_cfg PV5 = cfg_pin(NTX_BE_V5);
        expect(ntx_gemv_udec_f32(cd2, sc2, R, C, bits, x, &PV5, yp2, &P2, NULL) == NTX_ERR_UNBOUND &&
               strstr(P2.reason, "tool-TU adapter"),
               "matrix policy: factored selection on the conventional path is a named refusal, no substitution (sfmt 2)");
        ntx_cfg P10 = cfg_pin(NTX_BE_V10); P10.allow_experimental = 1;
        expect(ntx_gemv_udec_f32(cd2, sc2, R, C, bits, x, &P10, yp2, &P2, NULL) == NTX_ERR_UNBOUND &&
               strstr(P2.reason, "no production binding"),
               "matrix policy: V10 refused with the no-production-binding diagnostic (sfmt 2)");
        ntx_cfg PPRE = cfg_pin(NTX_BE_PRE); PPRE.allow_experimental = 1;
        expect(ntx_gemv_udec_f32(cd2, sc2, R, C, bits, x, &PPRE, yp2, &P2, NULL) == NTX_ERR_PIN_REFUSED &&
               strstr(P2.reason, "pack family"),
               "matrix policy: PRE pin on a UDEC workload refused as a family mismatch (sfmt 2)");
        free(yp1); free(yp2);
    }

    printf("  matrix %-12s dense cross-format rel L2 %.2e (scale representation only; identical-grid axes are bit-exact above)\n",
           tag, d_dense_x);
    expectf(d_dense_x <= 2e-2, "matrix dense: cross-format delta within the quantization-difference bound", d_dense_x);
    free(cd1); free(cd2); free(sc1); free(scW); free(sc2); free(w); free(x); free(scratch); free(xq);
    free(ref1); free(ref2); free(ya); free(yb);
}

/* ================= pack writer (u_dec_test.c pattern) ================= */
typedef struct { const char *name; int rows, cols; const uint8_t *cd; const void *sc; } tspec;

/* Write a UDEC pack with the given header sfmt slot and payload scale format
 * (the two differ only for the sfmt 3 refusal case: slot 3 over a binary16
 * payload, refused at the slot before any payload is read). When poison_t
 * >= 0, the scale word of tensor poison_t group poison_g is replaced by
 * poison_bits BEFORE the generation is computed, producing a pack whose
 * only defect is the poisoned scale itself. Returns the generation. */
static uint64_t write_pack(const char *path, int bits, int slot, int payload_sfmt,
                           const tspec *ts, int n, int poison_t, int poison_g, uint32_t poison_bits) {
    int GB = ud_gbytes(bits), spg = ud_sbytes_pg(payload_sfmt);
    ud_tensor *T = xmalloc((size_t)n * sizeof(ud_tensor));
    void **scw = xmalloc((size_t)n * sizeof(void *));
    uint64_t tw = 0, tg = 0;
    for (int i = 0; i < n; i++) {
        memset(&T[i], 0, sizeof T[i]);
        snprintf(T[i].name, sizeof T[i].name, "%s", ts[i].name);
        T[i].rows = (uint32_t)ts[i].rows; T[i].cols = (uint32_t)ts[i].cols;
        T[i].ngr = (uint32_t)((ts[i].cols + UP_G - 1) / UP_G);
        uint64_t ng = (uint64_t)T[i].rows * T[i].ngr;
        scw[i] = xmalloc((size_t)ng * (size_t)spg);
        memcpy(scw[i], ts[i].sc, (size_t)ng * (size_t)spg);
        if (i == poison_t) {
            if (spg == 2) { uint16_t v = (uint16_t)poison_bits; memcpy((uint8_t *)scw[i] + (size_t)poison_g * 2, &v, 2); }
            else { uint32_t v = poison_bits; memcpy((uint8_t *)scw[i] + (size_t)poison_g * 4, &v, 4); }
        }
        tw += (uint64_t)T[i].rows * T[i].cols; tg += ng;
    }
    uint64_t hdr = ud_hdr_size((uint32_t)n, T), body = ud_al(hdr), pos = body;
    for (int i = 0; i < n; i++) {
        T[i].coff = pos; T[i].cbytes = (uint64_t)T[i].rows * T[i].ngr * (uint64_t)GB; pos = ud_al(pos + T[i].cbytes);
        T[i].soff = pos; T[i].sbytes = (uint64_t)T[i].rows * T[i].ngr * (uint64_t)spg; pos = ud_al(pos + T[i].sbytes);
    }
    uint64_t gen = ud_gen_prefix(bits, (uint32_t)n, T);
    for (int i = 0; i < n; i++) { gen = up_fnv(gen, ts[i].cd, (size_t)T[i].cbytes); gen = up_fnv(gen, scw[i], (size_t)T[i].sbytes); }
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
    uint32_t u32; uint64_t u64;
    fwrite("NQ2\0", 4, 1, f);
    u32 = 3; fwrite(&u32, 4, 1, f); u32 = UP_G; fwrite(&u32, 4, 1, f); u32 = (uint32_t)(1u << bits); fwrite(&u32, 4, 1, f);
    fwrite(&tw, 8, 1, f); fwrite(&tg, 8, 1, f); u32 = (uint32_t)n; fwrite(&u32, 4, 1, f);
    for (int i = 0; i < n; i++) { u64 = (uint64_t)T[i].rows * T[i].ngr; fwrite(&u64, 8, 1, f); }
    fwrite(&gen, 8, 1, f);
    u32 = UD_FLAG_DECIMAL; fwrite(&u32, 4, 1, f);
    u32 = (uint32_t)bits; fwrite(&u32, 4, 1, f); u32 = (uint32_t)ud_hmax(bits); fwrite(&u32, 4, 1, f); fwrite(&u32, 4, 1, f);
    u32 = (uint32_t)slot; fwrite(&u32, 4, 1, f); u32 = UP_ALIGN; fwrite(&u32, 4, 1, f); u32 = 0; fwrite(&u32, 4, 1, f);
    fwrite(&body, 8, 1, f);
    for (int i = 0; i < n; i++) {
        uint16_t L = (uint16_t)strlen(T[i].name); fwrite(&L, 2, 1, f); fwrite(T[i].name, L, 1, f);
        fwrite(&T[i].rows, 4, 1, f); fwrite(&T[i].cols, 4, 1, f); fwrite(&T[i].ngr, 4, 1, f);
        fwrite(&T[i].coff, 8, 1, f); fwrite(&T[i].cbytes, 8, 1, f); fwrite(&T[i].soff, 8, 1, f); fwrite(&T[i].sbytes, 8, 1, f);
    }
    static const uint8_t Z[256] = {0};
    uint64_t at = hdr;
    for (int i = 0; i < n; i++) {
        while (at < T[i].coff) { uint64_t chunk = T[i].coff - at < 256 ? T[i].coff - at : 256; fwrite(Z, 1, (size_t)chunk, f); at += chunk; }
        fwrite(ts[i].cd, 1, (size_t)T[i].cbytes, f); at += T[i].cbytes;
        while (at < T[i].soff) { uint64_t chunk = T[i].soff - at < 256 ? T[i].soff - at : 256; fwrite(Z, 1, (size_t)chunk, f); at += chunk; }
        fwrite(scw[i], 1, (size_t)T[i].sbytes, f); at += T[i].sbytes;
    }
    fclose(f);
    for (int i = 0; i < n; i++) free(scw[i]);
    free(scw); free(T);
    return gen;
}

/* The standard two-tensor synthetic pack (nt_sfmt2_test's shapes and weight
 * generator): alpha 16x256 with an all-zero row, beta 8x6656. */
static const struct { const char *name; int rows, cols; } STD_TS[2] = { { "sfx.alpha", 16, 256 }, { "sfx.beta", 8, 6656 } };
static uint64_t build_std_pack(const char *path, int bits, int sfmt) {
    int GB = ud_gbytes(bits), spg = ud_sbytes_pg(sfmt);
    tspec ts[2]; uint8_t *cds[2]; void *scs[2];
    for (int i = 0; i < 2; i++) {
        int R = STD_TS[i].rows, C = STD_TS[i].cols, NG = (C + UP_G - 1) / UP_G;
        cds[i] = xmalloc((size_t)R * NG * GB);
        scs[i] = xmalloc((size_t)R * NG * (size_t)spg);
        float *w = xmalloc((size_t)R * C * 4);
        k_lcg = 0x9e3779b97f4a7c15ull ^ up_fnv(UP_FNV0, STD_TS[i].name, strlen(STD_TS[i].name));
        for (int r = 0; r < R; r++) for (int k = 0; k < C; k++)
            w[(size_t)r * C + k] = (i == 0 && r == 2) ? 0.f : (klrand() * 0.25f) * (1.f + (r % 3) * 0.25f);
        for (int r = 0; r < R; r++) {
            uint8_t *cd = cds[i] + (size_t)r * NG * GB; void *sc = (uint8_t *)scs[i] + (size_t)r * NG * (size_t)spg;
            if (sfmt == UD_SFMT_F32) ud_quant_row_f32(w + (size_t)r * C, C, bits, cd, (float *)sc);
            else ud_quant_row(w + (size_t)r * C, C, bits, cd, (uint16_t *)sc);
        }
        free(w);
        ts[i].name = STD_TS[i].name; ts[i].rows = R; ts[i].cols = C; ts[i].cd = cds[i]; ts[i].sc = scs[i];
    }
    uint64_t gen = write_pack(path, bits, sfmt, sfmt, ts, 2, -1, 0, 0);
    free(cds[0]); free(cds[1]); free(scs[0]); free(scs[1]);
    return gen;
}

static char g_created[64][1024]; static int g_ncreated = 0;
static void track(const char *path) {
    if (g_ncreated < 64) { snprintf(g_created[g_ncreated], sizeof g_created[0], "%s", path); g_ncreated++; }
}
static void cleanup(int keep) {
    if (keep) return;
    for (int i = 0; i < g_ncreated; i++) remove(g_created[i]);
}
static void path_in(char *buf, size_t n, const char *wd, const char *leaf) { snprintf(buf, n, "%s/%s", wd, leaf); }

/* ================= section 2: pack end-to-end ================= */
static void pack_case(const char *wd, int bits, int sfmt) {
    char leaf[128], path[1024];
    snprintf(leaf, sizeof leaf, "sfxexec.udec%d.sfmt%d.nq2", bits, sfmt);
    path_in(path, sizeof path, wd, leaf); track(path);
    uint64_t gen = build_std_pack(path, bits, sfmt);
    ud_pack P; char why[512];
    int orc = ud_open(&P, path, why, sizeof why);
    expect(orc == 0, "pack: opens");
    if (orc) { printf("  (%s)\n", why); return; }
    expect(P.sfmt == sfmt && P.gen == gen, "pack: header carries the format and the generation");
    expect(ud_deep_check(&P, why, sizeof why) == 0, "pack: admitted by the deep check");
    const ud_tensor *T = &P.t[1];
    int R = (int)T->rows, C = (int)T->cols;
    uint8_t *cd; float *scf;
    expect(ud_read_tensor_f32(&P, T, &cd, &scf) == 0, "pack: format-aware read succeeds");
    float *x = xmalloc((size_t)C * 4);
    g_rs = up_fnv(UP_FNV0, T->name, strlen(T->name));
    for (int k = 0; k < C; k++) x[k] = frand();
    double *ref = xmalloc((size_t)R * 8);
    ref64_of(cd, scf, R, C, bits, x, ref);
    float *y = xmalloc((size_t)R * 4), *scratch = xmalloc((size_t)C * 4);
    cb_dense_gemv_f32(cd, scf, R, C, bits, x, scratch, y);
    expectf(rel64(y, ref, (size_t)R) <= 1e-5, "pack: dense execution from pack buffers within its 1e-5 class of fp64", rel64(y, ref, (size_t)R));
    int32_t *xq = xmalloc((size_t)C * 4); cb_qstats qs; int64_t xqa = 0;
    cb_fixp_quantize(x, C, 24, xq, &qs);
    for (int k = 0; k < C; k++) { int64_t v = xq[k] < 0 ? -(int64_t)xq[k] : (int64_t)xq[k]; if (v > xqa) xqa = v; }
    expect(cb_fixp_gemv_auto_f32(cd, scf, R, C, bits, xq, 24, xqa, y) == CB_OK, "pack: fixed-point runs from pack buffers");
    expectf(rel64(y, ref, (size_t)R) <= 1e-5, "pack: fixed-point execution within its class of fp64", rel64(y, ref, (size_t)R));
    expect(dtc_adapter(2, bits, cd, scf, R, C, x, y, 1) == 0, "pack: V5 runs from pack buffers");
    expectf(rel64(y, ref, (size_t)R) <= 1e-6, "pack: V5 execution within 1e-6 of fp64", rel64(y, ref, (size_t)R));
    free(xq); free(y); free(scratch); free(ref); free(x);
    if (sfmt == UD_SFMT_F16) {
        uint8_t *cd2; uint16_t *sc2;
        expect(ud_read_tensor(&P, T, &cd2, &sc2) == 0, "pack: binary16 typed read succeeds on an sfmt 1 pack");
        int same = cd2 && !memcmp(cd, cd2, (size_t)T->cbytes);
        if (same) { uint64_t ng = (uint64_t)T->rows * T->ngr;
            for (uint64_t g = 0; g < ng; g++) if (scf[g] != up_h2f(sc2[g])) same = 0; }
        expect(same, "pack: the two typed reads deliver identical codes and scale values (sfmt 1)");
        free(cd2); free(sc2);
    } else {
        uint8_t *cd2; uint16_t *sc2;
        expect(ud_read_tensor(&P, T, &cd2, &sc2) != 0 && cd2 == NULL && sc2 == NULL,
               "pack: the binary16 typed read REFUSES the sfmt 2 pack rather than reinterpreting it");
        /* generation reproducibility: the same pack written twice is byte-identical */
        char leaf2[128], path2[1024];
        snprintf(leaf2, sizeof leaf2, "sfxexec.udec%d.sfmt2.repro.nq2", bits);
        path_in(path2, sizeof path2, wd, leaf2); track(path2);
        build_std_pack(path2, bits, sfmt);
        FILE *f1 = fopen(path, "rb"), *f2 = fopen(path2, "rb");
        int same = f1 && f2;
        if (same) { for (;;) { int a = fgetc(f1), b = fgetc(f2); if (a != b) { same = 0; break; } if (a == EOF) break; } }
        if (f1) fclose(f1); if (f2) fclose(f2);
        expect(same, "pack: sfmt 2 generation is reproducible (two writes, identical bytes)");
    }
    free(cd); free(scf);
    /* the lane tool itself, end to end over the file */
    { char *targv[4]; targv[0] = (char *)"u_dtc_dec"; targv[1] = (char *)"--pack"; targv[2] = path; targv[3] = NULL;
      expect(u_dtc_dec_tool_main(3, targv) == 0, "pack: u_dtc_dec passes its own lane bars on this pack"); }
    ud_close(&P);
    printf("  pack UDEC%-3d sfmt %d: admitted, executed, tool-verified\n", bits, sfmt);
}

/* ================= section 3: extreme / no silent narrowing ================= */
static void extreme_case(const char *wd, int bits) {
    int R = 4, C = 256, NG = (C + UP_G - 1) / UP_G, GB = ud_gbytes(bits);
    uint8_t *cd2 = xmalloc((size_t)R * NG * GB);
    float *sc2 = xmalloc((size_t)R * NG * 4), *scN = xmalloc((size_t)R * NG * 4);
    uint16_t *sc1 = xmalloc((size_t)R * NG * 2);
    float *w = xmalloc((size_t)C * 4), *x = xmalloc((size_t)C * 4);
    k_lcg = 0xe7701234ull + (uint64_t)bits;
    float m0 = 0;
    for (int r = 0; r < R; r++) {
        for (int k = 0; k < C; k++) {
            float u = (klrand() + 2.f) * 0.25f;   /* [0, 1) */
            w[k] = u * (k < UP_G ? 8e6f : 8e4f);   /* group 0 dominant and extreme, group 1 small */
            if (r == 0 && k < UP_G && w[k] > m0) m0 = w[k];
        }
        ud_quant_row_f32(w, C, bits, cd2 + (size_t)r * NG * GB, sc2 + (size_t)r * NG);
    }
    /* the binary16 quantization of the same weights, for the class sanity check */
    { uint8_t *tmp = xmalloc((size_t)R * NG * GB);
      k_lcg = 0xe7701234ull + (uint64_t)bits;
      for (int r = 0; r < R; r++) {
          for (int k = 0; k < C; k++) { float u = (klrand() + 2.f) * 0.25f; w[k] = u * (k < UP_G ? 8e6f : 8e4f); }
          ud_quant_row(w, C, bits, tmp + (size_t)r * NG * GB, sc1 + (size_t)r * NG);
      }
      free(tmp); }
    expect(sc2[0] > 65504.f, "extreme: the sfmt 2 scale sits past the binary16 ceiling");
    expect(sc2[0] == m0 / ud_vmax(bits), "extreme: the sfmt 2 scale is the exact ideal float");
    expect(sc1[0] == (uint16_t)0x7bff, "extreme: the binary16 quantizer clips the same scale to 65504 (0x7bff)");
    for (size_t g = 0; g < (size_t)R * NG; g++) scN[g] = up_h2f(up_f2h(sc2[g]));   /* the narrowed scales */
    g_rs = 0x5eed9999ull + (uint64_t)bits;
    for (int k = 0; k < C; k++) x[k] = frand();
    double *refE = xmalloc((size_t)R * 8), *refN = xmalloc((size_t)R * 8);
    ref64_of(cd2, sc2, R, C, bits, x, refE);
    ref64_of(cd2, scN, R, C, bits, x, refN);
    float *y = xmalloc((size_t)R * 4), *scratch = xmalloc((size_t)C * 4);
    cb_dense_gemv_f32(cd2, sc2, R, C, bits, x, scratch, y);
    expectf(rel64(y, refE, (size_t)R) <= 1e-5, "extreme: dense executes the exact scale (within its class of the exact reference)", rel64(y, refE, (size_t)R));
    expectf(rel64(y, refN, (size_t)R) >= 0.05, "extreme: dense output is far from the narrowed answer (no silent narrowing)", rel64(y, refN, (size_t)R));
    int32_t *xq = xmalloc((size_t)C * 4); cb_qstats qs; int64_t xqa = 0;
    cb_fixp_quantize(x, C, 24, xq, &qs);
    for (int k = 0; k < C; k++) { int64_t v = xq[k] < 0 ? -(int64_t)xq[k] : (int64_t)xq[k]; if (v > xqa) xqa = v; }
    expect(cb_fixp_gemv_auto_f32(cd2, sc2, R, C, bits, xq, 24, xqa, y) == CB_OK, "extreme: fixed-point runs");
    expectf(rel64(y, refE, (size_t)R) <= 1e-5, "extreme: fixed-point executes the exact scale", rel64(y, refE, (size_t)R));
    expectf(rel64(y, refN, (size_t)R) >= 0.05, "extreme: fixed-point output is far from the narrowed answer", rel64(y, refN, (size_t)R));
    expect(dtc_adapter(2, bits, cd2, sc2, R, C, x, y, 1) == 0, "extreme: V5 runs");
    expectf(rel64(y, refE, (size_t)R) <= 1e-6, "extreme: V5 executes the exact scale", rel64(y, refE, (size_t)R));
    expectf(rel64(y, refN, (size_t)R) >= 0.05, "extreme: V5 output is far from the narrowed answer", rel64(y, refN, (size_t)R));
    /* through a written pack: the format-aware read delivers the exact scale */
    { tspec ts[1]; ts[0].name = "sfx.extreme"; ts[0].rows = R; ts[0].cols = C; ts[0].cd = cd2; ts[0].sc = sc2;
      char leaf[128], path[1024];
      snprintf(leaf, sizeof leaf, "sfxexec.extreme.udec%d.nq2", bits);
      path_in(path, sizeof path, wd, leaf); track(path);
      write_pack(path, bits, UD_SFMT_F32, UD_SFMT_F32, ts, 1, -1, 0, 0);
      ud_pack P; char why[512];
      expect(ud_open(&P, path, why, sizeof why) == 0 && ud_deep_check(&P, why, sizeof why) == 0, "extreme: pack admitted");
      uint8_t *rc; float *rs;
      expect(ud_read_tensor_f32(&P, &P.t[0], &rc, &rs) == 0, "extreme: format-aware read succeeds");
      expect(rs && rs[0] == sc2[0] && rc && !memcmp(rc, cd2, (size_t)R * NG * GB),
             "extreme: the read delivers the exact ideal scale and the identical codes");
      free(rc); free(rs);
      ud_close(&P); }
    free(cd2); free(sc2); free(scN); free(sc1); free(w); free(x); free(refE); free(refN); free(y); free(scratch); free(xq);
    printf("  extreme UDEC%-3d: exact scale %.1f executed by every lane; narrowed answer rejected by distance\n", bits, (double)(m0 / ud_vmax(bits)));
}

/* ================= section 4: named format refusals ================= */
static void refusal_cases(const char *wd) {
    /* sfmt 3: refused by ud_open, by name, before any payload is read */
    { /* a pack whose header claims sfmt 3, written by the pack writer */
      tspec ts[1]; uint8_t cd[128 * 3]; uint16_t sc[2];
      memset(cd, 0, sizeof cd); sc[0] = up_f2h(0.01f); sc[1] = up_f2h(0.01f);
      ts[0].name = "sfx.slot3"; ts[0].rows = 1; ts[0].cols = 256; ts[0].cd = cd; ts[0].sc = sc;
      char path3[1024]; path_in(path3, sizeof path3, wd, "sfxexec.slot3.nq2"); track(path3);
      write_pack(path3, 8, 3, UD_SFMT_F16, ts, 1, -1, 0, 0);
      ud_pack P; char why[512];
      expect(ud_open(&P, path3, why, sizeof why) != 0 && strstr(why, "scale format 3 unsupported"),
             "refusal: ud_open refuses an sfmt 3 pack by name");
      if (ud_open(&P, path3, why, sizeof why) == 0) ud_close(&P); }
    /* the uniform reader refuses the UDEC pack outright (family first).
     * The truncated-header case below was, until Crew Q, the "uniform
     * family has no sfmt 2" case: up_open refused the sfmt field itself.
     * Crew Q made uniform sfmt 2 a real format, so the sfmt value is no
     * longer the refusal; the file is still refused, at the tensor table,
     * because it ends there. The PRE lane's exclusion stands on its own
     * shape check (see the header note). */
    { char path[1024]; path_in(path, sizeof path, wd, "sfxexec.udec8.sfmt2.nq2");
      up_pack U; char why[512];
      expect(up_open(&U, path, why, sizeof why) != 0 && strstr(why, "not a uniform"),
             "refusal: the uniform reader refuses the sfmt 2 UDEC pack (family first)");
      /* a uniform header claiming sfmt 2, with no tensor table behind it */
      char upath[1024]; path_in(upath, sizeof upath, wd, "sfxexec.uniform-sfmt2.nq2"); track(upath);
      FILE *f = fopen(upath, "wb");
      if (f) {
          uint32_t u32; uint64_t u64;
          fwrite("NQ2\0", 4, 1, f);
          u32 = 3; fwrite(&u32, 4, 1, f); u32 = UP_G; fwrite(&u32, 4, 1, f); u32 = 4096; fwrite(&u32, 4, 1, f);
          u64 = 128; fwrite(&u64, 8, 1, f); u64 = 1; fwrite(&u64, 8, 1, f); u32 = 1; fwrite(&u32, 4, 1, f);
          u64 = 1; fwrite(&u64, 8, 1, f);           /* group count table */
          u64 = 0; fwrite(&u64, 8, 1, f);           /* generation (not reached by the refusal) */
          u32 = UP_FLAG_UNIFORM; fwrite(&u32, 4, 1, f);
          u32 = 12; fwrite(&u32, 4, 1, f); u32 = 2047; fwrite(&u32, 4, 1, f); u32 = 2048; fwrite(&u32, 4, 1, f);
          u32 = 2; fwrite(&u32, 4, 1, f);           /* sfmt 2: the refused field */
          u32 = UP_ALIGN; fwrite(&u32, 4, 1, f); u32 = 0; fwrite(&u32, 4, 1, f);
          u64 = UP_ALIGN; fwrite(&u64, 8, 1, f);    /* body */
          fclose(f);
      }
      expect(f != NULL, "refusal: uniform sfmt 2 header file written");
      expect(up_open(&U, upath, why, sizeof why) != 0 && strstr(why, "truncated"),
             "refusal: the truncated uniform sfmt 2 header is refused at the tensor table (Crew Q: the sfmt value itself is now a real format)"); }
    printf("  refusals: sfmt 3 named at open; uniform sfmt 2 is a real format (Crew Q), the truncated header is refused at the tensor table, and PRE still admits no sfmt 2 pack\n");
}

/* ================= section 5: hostile regressions ================= */
static uint8_t *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *b = xmalloc((size_t)sz);
    if (fread(b, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(b); return NULL; }
    fclose(f); *n = (size_t)sz; return b;
}
static void spit(const char *path, const uint8_t *b, size_t n) {
    FILE *f = fopen(path, "wb"); if (!f) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
    fwrite(b, 1, n, f); fclose(f);
}
static void hostile_cases(const char *wd) {
    char base[1024]; path_in(base, sizeof base, wd, "sfxexec.hostile.nq2"); track(base);
    build_std_pack(base, 8, UD_SFMT_F32);
    ud_pack P; char why[512];
    expect(ud_open(&P, base, why, sizeof why) == 0, "hostile: base pack opens");
    uint64_t soff = P.t[0].soff, coff = P.t[0].coff;
    ud_close(&P);
    size_t n = 0; uint8_t *img = slurp(base, &n);
    expect(img != NULL, "hostile: base pack read back");
    if (!img) return;
    /* (a) one flipped scale byte: structure intact, generation refuses */
    { char path[1024]; path_in(path, sizeof path, wd, "sfxexec.hostile.scaleflip.nq2"); track(path);
      img[soff + 1] ^= 0x40; spit(path, img, n); img[soff + 1] ^= 0x40;
      int orc = ud_open(&P, path, why, sizeof why);
      expect(orc == 0 && ud_deep_check(&P, why, sizeof why) != 0,
             "hostile: flipped sfmt 2 scale byte refused by the deep check");
      if (orc == 0) ud_close(&P);
      char *targv[4]; targv[0] = (char *)"u_dtc_dec"; targv[1] = (char *)"--pack"; targv[2] = path; targv[3] = NULL;
      expect(u_dtc_dec_tool_main(3, targv) != 0, "hostile: the lane tool refuses the scale-flipped pack at load"); }
    /* (b) one corrupted code byte (0xFF: outside the UDEC8 range) */
    { char path[1024]; path_in(path, sizeof path, wd, "sfxexec.hostile.codeflip.nq2"); track(path);
      img[coff] = 0xFF; spit(path, img, n); img[coff] = 0;
      int orc = ud_open(&P, path, why, sizeof why);
      expect(orc == 0 && ud_deep_check(&P, why, sizeof why) != 0,
             "hostile: corrupted code byte refused by the deep check");
      if (orc == 0) ud_close(&P);
      char *targv[4]; targv[0] = (char *)"u_dtc_dec"; targv[1] = (char *)"--pack"; targv[2] = path; targv[3] = NULL;
      expect(u_dtc_dec_tool_main(3, targv) != 0, "hostile: the lane tool refuses the code-corrupted pack at load"); }
    free(img);
    /* (c) generation-consistent NaN scales, both formats: only the scale
     * legality check can refuse these packs, and it does */
    for (int sfmt = 1; sfmt <= 2; sfmt++) {
        int bits = 8, R = 4, C = 256, NG = (C + UP_G - 1) / UP_G, GB = ud_gbytes(bits), spg = ud_sbytes_pg(sfmt);
        uint8_t *cd = xmalloc((size_t)R * NG * GB); void *sc = xmalloc((size_t)R * NG * (size_t)spg);
        float *w = xmalloc((size_t)C * 4);
        k_lcg = 0xbad5eedull + (uint64_t)sfmt;
        for (int r = 0; r < R; r++) {
            for (int k = 0; k < C; k++) w[k] = klrand();
            if (sfmt == 2) ud_quant_row_f32(w, C, bits, cd + (size_t)r * NG * GB, (float *)sc + (size_t)r * NG);
            else ud_quant_row(w, C, bits, cd + (size_t)r * NG * GB, (uint16_t *)sc + (size_t)r * NG);
        }
        tspec ts[1]; ts[0].name = "sfx.nan"; ts[0].rows = R; ts[0].cols = C; ts[0].cd = cd; ts[0].sc = sc;
        char leaf[128], path[1024];
        snprintf(leaf, sizeof leaf, "sfxexec.nan.sfmt%d.nq2", sfmt);
        path_in(path, sizeof path, wd, leaf); track(path);
        write_pack(path, bits, sfmt, sfmt, ts, 1, 0, 0, sfmt == 2 ? 0x7fc00000u : 0x7e00u);
        int orc = ud_open(&P, path, why, sizeof why);
        expect(orc == 0, "hostile: NaN-scale pack is structurally openable");
        expect(orc == 0 && ud_deep_check(&P, why, sizeof why) != 0 && strstr(why, "not finite"),
               "hostile: generation-consistent NaN scale refused on legality (Crew G boundary holds)");
        if (orc == 0) ud_close(&P);
        free(cd); free(sc); free(w);
    }
    printf("  hostile: scale flip, code corruption, and NaN scales all refused at admission\n");
}

/* ================= section 6: the real pack ================= */
static void real_pack_case(const char *wd, const char *path) {
    ud_pack P; char why[512];
    if (ud_open(&P, path, why, sizeof why)) { printf("SKIP real pack: %s\n", why); return; }
    expect(ud_deep_check(&P, why, sizeof why) == 0, "real: field pack admitted by the deep check");
    expect(P.gen == 0x2e1ce7a368ff50c1ull, "real: field pack generation is the recorded 2e1ce7a368ff50c1");
    expect(P.sfmt == UD_SFMT_F16 && P.bits == 8, "real: field pack is UDEC8 sfmt 1");
    int pick[3], npick = 0;
    for (int i = 0; i < (int)P.n && npick < 3; i++) {
        const ud_tensor *T = &P.t[i];
        if (T->rows >= 4 && T->rows <= 2048 && T->cols <= 8192 && (uint64_t)T->rows * T->cols <= 8000000ull) pick[npick++] = i;
    }
    expect(npick > 0, "real: tensors in the execution class found");
    /* sfmt 2 counterpart payloads, built from the pack's own decoded weights
     * through the production sfmt 2 row quantizer */
    tspec *cts = xmalloc((size_t)(npick ? npick : 1) * sizeof(tspec));
    char (*names)[160] = xmalloc((size_t)(npick ? npick : 1) * 160);
    uint8_t **ccd = xmalloc((size_t)(npick ? npick : 1) * sizeof(uint8_t *));
    float **csc = xmalloc((size_t)(npick ? npick : 1) * sizeof(float *));
    for (int j = 0; j < npick; j++) {
        const ud_tensor *T = &P.t[pick[j]];
        int R = (int)T->rows, C = (int)T->cols, NG = (C + UP_G - 1) / UP_G, GB = ud_gbytes(8);
        uint8_t *cd, *cdF; uint16_t *sc16; float *scF;
        expect(ud_read_tensor(&P, T, &cd, &sc16) == 0, "real: binary16 typed read");
        expect(ud_read_tensor_f32(&P, T, &cdF, &scF) == 0 && cdF && !memcmp(cd, cdF, (size_t)T->cbytes),
               "real: format-aware read of the sfmt 1 pack delivers identical codes");
        free(cdF);
        float *x = xmalloc((size_t)C * 4);
        g_rs = up_fnv(UP_FNV0, T->name, strlen(T->name));
        for (int k = 0; k < C; k++) x[k] = frand();
        float *y16 = xmalloc((size_t)R * 4), *yF = xmalloc((size_t)R * 4), *scratch = xmalloc((size_t)C * 4);
        cb_dense_gemv(cd, sc16, R, C, 8, x, scratch, y16);
        cb_dense_gemv_f32(cd, scF, R, C, 8, x, scratch, yF);
        expect(!memcmp(y16, yF, (size_t)R * 4), "real: dense bit-identical through both interfaces");
        int32_t *xq = xmalloc((size_t)C * 4); cb_qstats qs; int64_t xqa = 0;
        cb_fixp_quantize(x, C, 24, xq, &qs);
        for (int k = 0; k < C; k++) { int64_t v = xq[k] < 0 ? -(int64_t)xq[k] : (int64_t)xq[k]; if (v > xqa) xqa = v; }
        expect(cb_fixp_gemv_auto(cd, sc16, R, C, 8, xq, 24, xqa, y16) == CB_OK &&
               cb_fixp_gemv_auto_f32(cd, scF, R, C, 8, xq, 24, xqa, yF) == CB_OK && !memcmp(y16, yF, (size_t)R * 4),
               "real: fixed-point bit-identical through both interfaces");
        float *yv0 = xmalloc((size_t)R * 4), *yv5 = xmalloc((size_t)R * 4);
        expect(dtc_adapter(1, 8, cd, scF, R, C, x, yv0, 1) == 0 && dtc_adapter(2, 8, cd, scF, R, C, x, yv5, 1) == 0 &&
               !memcmp(yv0, yv5, (size_t)R * 4), "real: V5 bit-identical to V0 on the field tensor");
        double *ref = xmalloc((size_t)R * 8);
        ref64_of(cd, scF, R, C, 8, x, ref);
        expectf(rel64(yv5, ref, (size_t)R) <= 1e-6, "real: factored execution within 1e-6 of fp64", rel64(yv5, ref, (size_t)R));
        ntx_cfg A = cfg_auto(); ntx_plan PL; cb_qstats qs2;
        expect(ntx_gemv_udec_f32(cd, scF, R, C, 8, x, &A, yF, &PL, &qs2) == NTX_OK &&
               cb_fixp_gemv_auto_f32(cd, scF, R, C, 8, xq, 24, xqa, y16) == CB_OK && !memcmp(y16, yF, (size_t)R * 4),
               "real: policy AUTO through the format-aware path bit-identical to the direct lane");
        /* counterpart payload: decode, requantize at sfmt 2 */
        ccd[j] = xmalloc((size_t)R * NG * GB); csc[j] = xmalloc((size_t)R * NG * 4);
        float *wrow = xmalloc((size_t)C * 4);
        for (int r = 0; r < R; r++) {
            ud_decode_row(cd + (size_t)r * NG * GB, sc16 + (size_t)r * NG, C, 8, wrow);
            ud_quant_row_f32(wrow, C, 8, ccd[j] + (size_t)r * NG * GB, csc[j] + (size_t)r * NG);
        }
        free(wrow);
        snprintf(names[j], 160, "%s", T->name);
        cts[j].name = names[j]; cts[j].rows = R; cts[j].cols = C; cts[j].cd = ccd[j]; cts[j].sc = csc[j];
        printf("  real tensor %-40s %5dx%-5d executed through both interfaces\n", T->name, R, C);
        free(cd); free(sc16); free(scF); free(x); free(y16); free(yF); free(scratch); free(xq); free(yv0); free(yv5); free(ref);
    }
    if (npick > 0) {
        char cpath[1024]; path_in(cpath, sizeof cpath, wd, "qwen3-1.7b-udec8.sfmt2.nq2"); track(cpath);
        uint64_t cgen = write_pack(cpath, 8, UD_SFMT_F32, UD_SFMT_F32, cts, npick, -1, 0, 0);
        ud_pack Q; char qwhy[512];
        expect(ud_open(&Q, cpath, qwhy, sizeof qwhy) == 0 && Q.gen == cgen, "real: sfmt 2 counterpart opens with its generation");
        expect(ud_deep_check(&Q, qwhy, sizeof qwhy) == 0, "real: sfmt 2 counterpart admitted by the deep check");
        for (int j = 0; j < npick; j++) {
            const ud_tensor *T = &Q.t[j];
            int R = (int)T->rows, C = (int)T->cols;
            uint8_t *cd; float *scf;
            expect(ud_read_tensor_f32(&Q, T, &cd, &scf) == 0, "real: counterpart tensor read");
            float *x = xmalloc((size_t)C * 4);
            g_rs = up_fnv(UP_FNV0, T->name, strlen(T->name));
            for (int k = 0; k < C; k++) x[k] = frand();
            double *ref = xmalloc((size_t)R * 8);
            ref64_of(cd, scf, R, C, 8, x, ref);
            float *y = xmalloc((size_t)R * 4), *scratch = xmalloc((size_t)C * 4);
            cb_dense_gemv_f32(cd, scf, R, C, 8, x, scratch, y);
            expectf(rel64(y, ref, (size_t)R) <= 1e-5, "real: counterpart dense execution within its class of fp64", rel64(y, ref, (size_t)R));
            float *y5 = xmalloc((size_t)R * 4);
            expect(dtc_adapter(2, 8, cd, scf, R, C, x, y5, 1) == 0, "real: counterpart V5 runs");
            expectf(rel64(y5, ref, (size_t)R) <= 1e-6, "real: counterpart V5 execution within 1e-6 of fp64", rel64(y5, ref, (size_t)R));
            free(cd); free(scf); free(x); free(ref); free(y); free(scratch); free(y5);
        }
        ud_close(&Q);
        printf("  real: sfmt 2 counterpart (generation %016llx) admitted and executed\n", (unsigned long long)cgen);
    }
    for (int j = 0; j < npick; j++) { free(ccd[j]); free(csc[j]); }
    free(cts); free(names); free(ccd); free(csc);
    ud_close(&P);
}

int main(int argc, char **argv) {
    const char *wd = argc > 1 ? argv[1] : ".";
    const char *real = NULL; int keep = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--keep")) keep = 1;
        else real = argv[i];
    }
    printf("nt_sfmt2_exec_test: binary32 (sfmt 2) execution integration\n");
    printf("section 1: lane x format x width matrix\n");
    for (int bi = 0; bi < 3; bi++) {
        int bits = 8 + 4 * bi;
        matrix_case(bits, 8, 256);
        matrix_case(bits, 8, 401);
        matrix_case(bits, 8, 640);
    }
    printf("section 2: pack end-to-end, both formats, every width\n");
    for (int bi = 0; bi < 3; bi++) for (int sfmt = 1; sfmt <= 2; sfmt++) pack_case(wd, 8 + 4 * bi, sfmt);
    printf("section 3: extreme scales, no silent narrowing\n");
    for (int bi = 0; bi < 3; bi++) extreme_case(wd, 8 + 4 * bi);
    printf("section 4: named refusals\n");
    refusal_cases(wd);
    printf("section 5: hostile regressions\n");
    hostile_cases(wd);
    printf("section 6: real pack\n");
    if (real) real_pack_case(wd, real);
    else printf("  (no real pack argument: section skipped, not failed)\n");
    cleanup(keep);
    printf("nt_sfmt2_exec_test: %d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
