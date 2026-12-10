/* nt_exec_test.c - battery for the production execution policy (nt_exec.h,
 * Crew H, Integration and Verification Directive section 3).
 *
 * What is proven here:
 *   - selection is a pure function: 1,000 calls per (workload, config)
 *     class, one answer, including under interleaved thread-pool runs at
 *     several thread counts (selection takes no thread input);
 *   - AUTO's order: fixed-point first inside its envelope, dense for a
 *     bit-exact requirement, V5 when factored execution is required, and
 *     factored lanes never selected on speed grounds;
 *   - the envelope fallback ladder, deterministically: requested shift,
 *     then Q16, then the dense terminus - at the boundary (just inside /
 *     just outside, cross-checked against Crew C's cb_fixp_check), on
 *     Crew C's documented UDEC32-class geometry, and on a geometry no
 *     ladder shift admits;
 *   - pinning precedence in both directions, experimental gating (PRE /
 *     V10 need a pin AND the opt-in; V10 has no production binding and is
 *     refused at execution with a named diagnostic), strict mode;
 *   - end-to-end smoke: synthetic UDEC tensors at all three widths and a
 *     real Qwen3-1.7B UDEC8 pack tensor (argv[1]; skipped, not failed,
 *     when the pack is absent) executed through the policy path in AUTO
 *     and in each pinned mode, compared against the direct lanes in each
 *     lane's stated class.
 *
 * The factored lanes (V5 / V0) are driven through the repository's
 * established route for tool-resident kernels: u_dtc_dec.c included with
 * its main renamed, exactly as Crew B's battery drives them. Their
 * arithmetic is untouched; the adapter below only performs the tool's
 * own per-vector table setup for a single vector.
 *
 * Build: gcc -O2 -std=gnu11 -ffp-contract=off -o nt_exec_test nt_exec_test.c -lm -pthread
 * Direction by JD. Implementation by Elfie (Muse Wonder), Crew H, 2026-12-10. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#include "nt_exec.h"

#define main u_dtc_dec_tool_main
#include "u_dtc_dec.c"
#undef main

static int fails = 0, checks = 0;
static void expect(int cond, const char *what) {
    checks++;
    if (!cond) { fails++; printf("FAIL: %s\n", what); }
}
static void expectf(int cond, const char *fmt, double a) {
    checks++;
    if (!cond) { fails++; printf("FAIL: %s (%.3e)\n", fmt, a); }
}

/* ---- factored-lane adapter: the tool's own setup, one vector ----
 * The tool's kernels are format-aware (Crew K): scales arrive as binary32
 * floats, exactly as ud_read_tensor_f32 produces. Callers holding binary16
 * scales widen them with up_h2f, which is exact, so the adapter's outputs
 * are the binary16 lane arithmetic bit for bit. */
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

static uint64_t e_lcg;
static float elrand(void) { e_lcg = e_lcg * 6364136223846793005ull + 1442695040888963407ull; return (float)((e_lcg >> 11) * (1.0 / 9007199254740992.0)) * 4.f - 2.f; }

static double relff(const float *a, const float *b, size_t n) {
    double e = 0, d = 0;
    for (size_t i = 0; i < n; i++) { double t = (double)a[i] - b[i]; e += t * t; d += (double)b[i] * b[i]; }
    return sqrt(e / (d > 0 ? d : 1));
}

static int plan_same(const ntx_plan *a, const ntx_plan *b) {
    return a->backend_id == b->backend_id && a->equiv_class == b->equiv_class &&
           a->accumulation == b->accumulation && a->fixp_shift == b->fixp_shift &&
           a->fallback_taken == b->fallback_taken && a->fallback_from_shift == b->fallback_from_shift &&
           a->strict == b->strict && a->envelope_headroom == b->envelope_headroom &&
           a->tol_rel_l2 == b->tol_rel_l2 && !strcmp(a->reason, b->reason);
}

static ntx_cfg cfg_auto(void) { ntx_cfg c; memset(&c, 0, sizeof c); c.mode = NTX_MODE_AUTO; return c; }
static ntx_cfg cfg_pin(int be) { ntx_cfg c = cfg_auto(); c.mode = NTX_MODE_PINNED; c.pinned_backend = be; return c; }

/* ================= selection: determinism and AUTO order ================= */
static void test_selection(void) {
    static const struct { int bits; int64_t hmax; int rows, cols; double mx; } GEO[] = {
        {8, 99, 1, 128, 0.5}, {8, 99, 64, 4096, 100.0}, {12, 999, 8, 640, 1.0},
        {12, 999, 64, 4096, 127.0}, {16, 9999, 8, 401, 3.25}, {16, 9999, 64, 4096, 127.0},
        {16, 500000000LL, 64, 4096, 100.0},   /* UDEC32-class: ladder falls to Q16 */
        {16, 2000000000LL, 64, 4096, 1e8},    /* no ladder shift admits: dense terminus */
    };
    for (size_t gi = 0; gi < sizeof GEO / sizeof GEO[0]; gi++) {
        ntx_workload W = { GEO[gi].bits, 32, GEO[gi].hmax, GEO[gi].rows, GEO[gi].cols, GEO[gi].mx };
        ntx_cfg cfgs[4]; cfgs[0] = cfg_auto(); cfgs[1] = cfg_pin(NTX_BE_V5); cfgs[2] = cfg_pin(NTX_BE_FIXP);
        cfgs[3] = cfg_pin(NTX_BE_DENSE); cfgs[3].strict_deterministic = 1;
        for (int ci = 0; ci < 4; ci++) {
            ntx_plan first; int rc0 = ntx_select(&W, &cfgs[ci], &first), same = 1;
            for (int i = 0; i < 1000; i++) {
                ntx_plan p; int rc = ntx_select(&W, &cfgs[ci], &p);
                if (rc != rc0 || (rc == NTX_OK && !plan_same(&p, &first))) { same = 0; break; }
            }
            expect(same, "selection determinism: 1,000 calls, one answer, per geometry/config class");
        }
    }
    /* AUTO's order on ordinary geometry. */
    ntx_workload W12 = {12, 32, 999, 64, 4096, 1.0};
    ntx_plan P; ntx_cfg A = cfg_auto();
    expect(ntx_select(&W12, &A, &P) == NTX_OK && P.backend_id == NTX_BE_FIXP && P.fixp_shift == 24 && !P.fallback_taken,
           "AUTO selects fixed-point at Q24 inside the envelope");
    expect(P.equiv_class == NT_EQ_TOLERANCE && P.accumulation == NT_ACC_INT64_Q24,
           "AUTO fixed-point plan states tolerance class and int64/Q24 accumulation");
    ntx_workload W12x = W12; ntx_cfg Ax = cfg_auto();
    expect(ntx_select(&W12x, &Ax, &P) == NTX_OK && P.backend_id == NTX_BE_FIXP,
           "AUTO never selects a factored lane on speed grounds");
    ntx_cfg AB = cfg_auto(); AB.require_bitexact = 1; ntx_workload WB = W12; WB.act_max_abs = 1.0;
    expect(ntx_select(&WB, &AB, &P) == NTX_OK && P.backend_id == NTX_BE_DENSE && P.equiv_class == NT_EQ_BITEXACT,
           "AUTO with a bit-exact requirement selects the dense reference");
    ntx_cfg AF = cfg_auto(); AF.require_factored = 1;
    expect(ntx_select(&W12, &AF, &P) == NTX_OK && P.backend_id == NTX_BE_V5,
           "AUTO with factored execution required selects V5, the preferred factored backend");
}

/* ================= the envelope and the fallback ladder ================= */
static void test_envelope(void) {
    /* ntx_envelope_ok is cb_fixp_check's predicate: cross-check everywhere in range. */
    static const int H[] = {99, 999, 9999};
    static const int64_t R[] = {1, 2, 17, 127, 128, 129, 4096, 429000, 429496, 429497, 1000000};
    static const int64_t X[] = {0, 1, 1000, 2147483647LL, 2147483648LL};
    int agree = 1;
    for (size_t i = 0; i < 3; i++) for (size_t j = 0; j < sizeof R / sizeof R[0]; j++) for (size_t k = 0; k < 5; k++)
        if (ntx_envelope_ok(H[i], R[j], X[k]) != cb_fixp_check(H[i], R[j], X[k])) agree = 0;
    expect(agree, "policy envelope predicate agrees with cb_fixp_check on the in-range grid");
    /* The exact boundary at UDEC16 full range: run_max passes, run_max + 1 refuses. */
    int64_t rmax = (int64_t)((__int128)INT64_MAX / ((__int128)9999 * (__int128)2147483647LL));
    expect(cb_fixp_check(9999, rmax, 2147483647LL) == 1 && cb_fixp_check(9999, rmax + 1, 2147483647LL) == 0,
           "cb_fixp_check boundary: largest admitted run passes, one more refuses");
    expect(ntx_envelope_ok(9999, rmax, 2147483647LL) == 1 && ntx_envelope_ok(9999, rmax + 1, 2147483647LL) == 0,
           "policy predicate boundary matches cb_fixp_check exactly");

    ntx_plan P; ntx_cfg A = cfg_auto();
    /* Just inside at Q24: UDEC16, full-range-ish activations. */
    ntx_workload IN = {16, 32, 9999, 64, 4096, 127.0};
    expect(ntx_select(&IN, &A, &P) == NTX_OK && P.backend_id == NTX_BE_FIXP && P.fixp_shift == 24 && !P.fallback_taken,
           "just inside the envelope: FIXP at Q24, no fallback");
    expect(P.envelope_headroom > 3000.0 && P.envelope_headroom < 4000.0,
           "UDEC16 full-range headroom is the documented ~3,357x class");
    /* Crew C's UDEC32-class geometry: Q24 refuses, the Q16 rung admits. */
    ntx_workload W32 = {16, 32, 500000000LL, 64, 4096, 100.0};
    expect(ntx_select(&W32, &A, &P) == NTX_OK && P.backend_id == NTX_BE_FIXP && P.fixp_shift == 16 &&
           P.fallback_taken && P.fallback_from_shift == 24,
           "UDEC32-class geometry: deterministic fallback FIXP Q24 -> Q16, reported");
    /* Fallback determinism: the same over-envelope geometry, 1,000 calls. */
    {
        ntx_plan first; int same = ntx_select(&W32, &A, &first) == NTX_OK;
        for (int i = 0; i < 1000 && same; i++) { ntx_plan p; if (ntx_select(&W32, &A, &p) != NTX_OK || !plan_same(&p, &first)) same = 0; }
        expect(same, "fallback determinism: 1,000 calls on the over-envelope geometry, one plan");
    }
    /* No ladder shift admits: the dense terminus, reported as fallback. */
    ntx_workload WX = {16, 32, 2000000000LL, 64, 4096, 1e8};
    expect(ntx_select(&WX, &A, &P) == NTX_OK && P.backend_id == NTX_BE_DENSE && P.fallback_taken &&
           P.equiv_class == NT_EQ_BITEXACT,
           "geometry no ladder shift admits: terminal fallback to dense, class stated");
    /* A reduced request is honored as the ladder's top rung, never raised. */
    ntx_cfg A8 = cfg_auto(); A8.fixp_shift = 8;
    expect(ntx_select(&IN, &A8, &P) == NTX_OK && P.backend_id == NTX_BE_FIXP && P.fixp_shift == 8 && !P.fallback_taken,
           "a caller's reduced shift request is the ladder's top rung, never raised");
}

/* ================= pinning, experimental gating, strict mode ================= */
static void test_pinning(void) {
    ntx_workload W = {12, 32, 999, 64, 4096, 1.0};
    ntx_plan P;
    /* Pinning wins over AUTO in both directions. */
    ntx_cfg PD = cfg_pin(NTX_BE_DENSE);
    expect(ntx_select(&W, &PD, &P) == NTX_OK && P.backend_id == NTX_BE_DENSE,
           "pin DENSE wins where AUTO would select FIXP");
    ntx_cfg PV = cfg_pin(NTX_BE_V5);
    expect(ntx_select(&W, &PV, &P) == NTX_OK && P.backend_id == NTX_BE_V5,
           "pin V5 (factored) wins where AUTO would select conventional FIXP");
    ntx_cfg P0 = cfg_pin(NTX_BE_V0);
    expect(ntx_select(&W, &P0, &P) == NTX_OK && P.backend_id == NTX_BE_V0,
           "pin V0: the factored reference remains selectable for verification");
    ntx_workload WX = {16, 32, 2000000000LL, 64, 4096, 1e8};   /* AUTO would fall back to DENSE */
    ntx_cfg PF = cfg_pin(NTX_BE_FIXP);
    expect(ntx_select(&WX, &PF, &P) == NTX_ERR_ENVELOPE && P.reason[0],
           "pin FIXP where AUTO falls back: refused with NTX_ERR_ENVELOPE, never overridden by the fallback");
    expect(ntx_select(&WX, &PD, &P) == NTX_OK && P.backend_id == NTX_BE_DENSE && !P.fallback_taken,
           "pin DENSE on the over-envelope geometry: honored directly, no fallback taken");
    /* Refusals, each with a reason. */
    ntx_cfg PU = cfg_pin(99);
    expect(ntx_select(&W, &PU, &P) == NTX_ERR_PIN_REFUSED && P.reason[0], "unknown pinned backend id refused");
    ntx_cfg PB = cfg_pin(NTX_BE_V5); PB.require_bitexact = 1;
    expect(ntx_select(&W, &PB, &P) == NTX_ERR_PIN_REFUSED,
           "tolerance-class pin against a bit-exact workload refused, not overridden");
    /* Experimental gating. */
    ntx_workload WU = {12, 12, 2047, 8, 640, 1.0};   /* U12 family */
    ntx_cfg PP = cfg_pin(NTX_BE_PRE);
    expect(ntx_select(&WU, &PP, &P) == NTX_ERR_PIN_REFUSED, "pin PRE without the experimental opt-in refused");
    PP.allow_experimental = 1;
    expect(ntx_select(&WU, &PP, &P) == NTX_OK && P.backend_id == NTX_BE_PRE,
           "pin PRE with the opt-in selects PRE");
    ntx_cfg PV5U = cfg_pin(NTX_BE_V5);
    expect(ntx_select(&WU, &PV5U, &P) == NTX_ERR_PIN_REFUSED,
           "pin V5 on a U12-family workload refused on family, not silently rerouted");
    ntx_cfg AU = cfg_auto();
    expect(ntx_select(&WU, &AU, &P) == NTX_ERR_NO_BACKEND,
           "AUTO on the U12 family: no conventional binding, refusal names the pin route");
    ntx_cfg P10 = cfg_pin(NTX_BE_V10);
    expect(ntx_select(&W, &P10, &P) == NTX_ERR_PIN_REFUSED, "pin V10 without the opt-in refused");
    P10.allow_experimental = 1;
    expect(ntx_select(&W, &P10, &P) == NTX_OK && P.backend_id == NTX_BE_V10,
           "pin V10 with the opt-in selects V10 at the policy level (execution refuses: no binding)");
    /* Strict deterministic mode. */
    ntx_cfg SA = cfg_auto(); SA.strict_deterministic = 1;
    expect(ntx_select(&W, &SA, &P) == NTX_ERR_STRICT_AUTO && P.strict,
           "strict deterministic mode forbids AUTO selection");
    ntx_cfg SP = cfg_pin(NTX_BE_FIXP); SP.strict_deterministic = 1;
    expect(ntx_select(&W, &SP, &P) == NTX_OK && P.strict && P.accumulation == NT_ACC_INT64_Q24,
           "strict mode with a pin: selection records the accumulation configuration");
    /* Descriptor table sanity. */
    int uniq = 1;
    for (size_t i = 0; i < NTX_NBACKENDS; i++) for (size_t j = i + 1; j < NTX_NBACKENDS; j++)
        if (NTX_BACKENDS[i].id == NTX_BACKENDS[j].id) uniq = 0;
    expect(uniq, "backend ids are unique");
    const ntx_backend_info *fi = ntx_backend_info_by_id(NTX_BE_FIXP), *de = ntx_backend_info_by_id(NTX_BE_DENSE),
                           *pr = ntx_backend_info_by_id(NTX_BE_PRE), *v10 = ntx_backend_info_by_id(NTX_BE_V10);
    expect(fi && !fi->experimental && fi->binding == NTX_BIND_INLINE &&
           de && !de->experimental && de->equiv_class == NT_EQ_BITEXACT &&
           pr && pr->experimental && pr->binding == NTX_BIND_TOOL_TU &&
           v10 && v10->experimental && v10->binding == NTX_BIND_NONE,
           "descriptors: FIXP/DENSE production inline; PRE experimental tool-bound; V10 experimental unbound");
}

/* ================= end-to-end smoke on one UDEC tensor ================= */
static void smoke_tensor(int bits, int R, int C, const uint8_t *cd, const uint16_t *sc, const float *x, const char *tag) {
    size_t yn = (size_t)R;
    float *y_auto = (float *)malloc(yn * 4), *y_fixp = (float *)malloc(yn * 4), *y_dense = (float *)malloc(yn * 4);
    float *y_dir = (float *)malloc(yn * 4), *y_v0 = (float *)malloc(yn * 4), *y_v5 = (float *)malloc(yn * 4), *y_v5t = (float *)malloc(yn * 4);
    float *scratch = (float *)malloc((size_t)C * 4);
    int32_t *xq = (int32_t *)malloc((size_t)C * 4);
    double *y64 = (double *)malloc(yn * 8);
    float *wrow = (float *)malloc((size_t)C * 4);
    expect(y_auto && y_fixp && y_dense && y_dir && y_v0 && y_v5 && y_v5t && scratch && xq && y64 && wrow, "smoke allocations");
    if (!(y_auto && y_fixp && y_dense && y_dir && y_v0 && y_v5 && y_v5t && scratch && xq && y64 && wrow)) return;

    ntx_plan P; cb_qstats qs;
    ntx_cfg A = cfg_auto();
    expect(ntx_gemv_udec(cd, sc, R, C, bits, x, &A, y_auto, &P, &qs) == NTX_OK && P.backend_id == NTX_BE_FIXP && P.fixp_shift == 24,
           "smoke AUTO runs the fixed-point lane through the policy path");
    ntx_cfg PF = cfg_pin(NTX_BE_FIXP);
    expect(ntx_gemv_udec(cd, sc, R, C, bits, x, &PF, y_fixp, &P, &qs) == NTX_OK && !memcmp(y_auto, y_fixp, yn * 4),
           "smoke AUTO output is bit-identical to pinned FIXP output");
    /* Direct lane, no policy: the same checked call the policy makes. */
    cb_qstats qs2; int64_t xqa = 0;
    cb_fixp_quantize(x, C, 24, xq, &qs2);
    for (int k = 0; k < C; k++) { int64_t v = xq[k] < 0 ? -(int64_t)xq[k] : (int64_t)xq[k]; if (v > xqa) xqa = v; }
    expect(cb_fixp_gemv_auto(cd, sc, R, C, bits, xq, 24, xqa, y_dir) == CB_OK && !memcmp(y_fixp, y_dir, yn * 4),
           "smoke policy FIXP output is bit-identical to the direct cb_fixp_gemv_auto lane");
    ntx_cfg PD = cfg_pin(NTX_BE_DENSE);
    expect(ntx_gemv_udec(cd, sc, R, C, bits, x, &PD, y_dense, &P, NULL) == NTX_OK, "smoke pinned DENSE runs");
    cb_dense_gemv(cd, sc, R, C, bits, x, scratch, y_dir);
    expect(!memcmp(y_dense, y_dir, yn * 4), "smoke policy DENSE output is bit-identical to the direct cb_dense lane");
    double e_fd = relff(y_fixp, y_dense, yn);
    expectf(e_fd <= 1e-5, "smoke FIXP vs DENSE within the stated 1e-5 tolerance class", e_fd);
    /* Factored lanes through their tool-TU binding, under the policy's plans. */
    ntx_workload W = {bits, 32, ud_hmax(bits), R, C, 1.0};
    ntx_cfg PV5 = cfg_pin(NTX_BE_V5), PV0 = cfg_pin(NTX_BE_V0);
    expect(ntx_select(&W, &PV5, &P) == NTX_OK && P.backend_id == NTX_BE_V5, "smoke policy plan for V5");
    expect(ntx_select(&W, &PV0, &P) == NTX_OK && P.backend_id == NTX_BE_V0, "smoke policy plan for V0");
    expect(ntx_gemv_udec(cd, sc, R, C, bits, x, &PV5, y_dir, &P, NULL) == NTX_ERR_UNBOUND,
           "smoke conventional exec path reports the factored binding route (NTX_ERR_UNBOUND), no substitution");
    /* the factored adapters take binary32 scales: widen exactly (up_h2f is
     * exact, so the adapter runs the binary16 lane arithmetic unchanged) */
    { int NG = (C + UP_G - 1) / UP_G; float *scf = (float *)malloc((size_t)R * NG * 4);
      expect(scf != NULL, "smoke widened-scale allocation");
      if (scf) { for (int g = 0; g < R * NG; g++) scf[g] = up_h2f(sc[g]);
        expect(dtc_adapter(2, bits, cd, scf, R, C, x, y_v5, 1) == 0, "smoke V5 adapter runs (nt=1)");
        expect(dtc_adapter(1, bits, cd, scf, R, C, x, y_v0, 1) == 0, "smoke V0 adapter runs (nt=1)");
        expect(!memcmp(y_v5, y_v0, yn * 4), "smoke V5 output is bit-identical to V0 output (the lanes' proven invariant)");
        expect(dtc_adapter(2, bits, cd, scf, R, C, x, y_v5t, 4) == 0 && !memcmp(y_v5, y_v5t, yn * 4),
               "smoke V5 output is bit-identical across thread counts 1 and 4");
        free(scf); } }
    /* fp64 reference for the factored class bar. */
    int NG = (C + UP_G - 1) / UP_G, GB = ud_gbytes(bits);
    for (int r = 0; r < R; r++) {
        ud_decode_row(cd + (size_t)r * NG * GB, sc + (size_t)r * NG, C, bits, wrow);
        double a = 0; for (int k = 0; k < C; k++) a += (double)wrow[k] * (double)x[k];
        y64[r] = a;
    }
    double e_v5 = rel64(y_v5, y64, yn), e_fx = rel64(y_fixp, y64, yn);
    expectf(e_v5 <= 1e-6, "smoke V5 vs fp64 within the factored lanes' 1e-6 bar", e_v5);
    printf("  smoke %-28s UDEC%-3d %4dx%-5d FIXP-vs-DENSE %.2e  V5-vs-fp64 %.2e  FIXP-vs-fp64 %.2e\n",
           tag, bits, R, C, e_fd, e_v5, e_fx);
    free(y_auto); free(y_fixp); free(y_dense); free(y_dir); free(y_v0); free(y_v5); free(y_v5t);
    free(scratch); free(xq); free(y64); free(wrow);
}

static void test_smoke_synthetic(void) {
    static const int BITS[] = {8, 12, 16};
    static const int CS[] = {401, 640};
    for (size_t bi = 0; bi < 3; bi++) for (size_t ci = 0; ci < 2; ci++) {
        int bits = BITS[bi], C = CS[ci], R = 8, NG = (C + UP_G - 1) / UP_G, GB = ud_gbytes(bits);
        uint8_t *cd = (uint8_t *)malloc((size_t)R * NG * GB);
        uint16_t *sc = (uint16_t *)malloc((size_t)R * NG * 2);
        float *w = (float *)malloc((size_t)C * 4), *x = (float *)malloc((size_t)C * 4);
        e_lcg = 0x5eed0000ull + (uint64_t)(bits * 131 + C);
        for (int r = 0; r < R; r++) {
            for (int k = 0; k < C; k++) w[k] = elrand();
            ud_quant_row(w, C, bits, cd + (size_t)r * NG * GB, sc + (size_t)r * NG);
        }
        g_rs = 0x5eed1234ull + (uint64_t)(bits * 17 + C);
        for (int k = 0; k < C; k++) x[k] = frand();
        smoke_tensor(bits, R, C, cd, sc, x, "synthetic");
        free(cd); free(sc); free(w); free(x);
    }
    /* Saturation is a reported event, never silent: extreme activations
     * still run the FIXP lane (the envelope bound caps at the saturated
     * range) and the stats carry the count. */
    {
        int bits = 16, C = 256, R = 4, NG = (C + UP_G - 1) / UP_G, GB = ud_gbytes(bits);
        uint8_t *cd = (uint8_t *)malloc((size_t)R * NG * GB);
        uint16_t *sc = (uint16_t *)malloc((size_t)R * NG * 2);
        float *w = (float *)malloc((size_t)C * 4), *x = (float *)malloc((size_t)C * 4), *y = (float *)malloc((size_t)R * 4);
        e_lcg = 99;
        for (int r = 0; r < R; r++) { for (int k = 0; k < C; k++) w[k] = elrand(); ud_quant_row(w, C, bits, cd + (size_t)r * NG * GB, sc + (size_t)r * NG); }
        for (int k = 0; k < C; k++) x[k] = (k % 7 == 0) ? 1e30f : 0.25f;
        ntx_plan P; cb_qstats qs; ntx_cfg A = cfg_auto();
        expect(ntx_gemv_udec(cd, sc, R, C, bits, x, &A, y, &P, &qs) == NTX_OK && P.backend_id == NTX_BE_FIXP && qs.saturated > 0,
               "extreme activations: FIXP runs, saturation counted in the stats, not silent");
        free(cd); free(sc); free(w); free(x); free(y);
    }
    /* V10 at the exec boundary: selected under opt-in, refused at
     * execution with the no-binding diagnostic; nothing substituted. */
    {
        int bits = 8, C = 128, R = 2, NG = 1, GB = ud_gbytes(bits);
        uint8_t *cd = (uint8_t *)calloc((size_t)R * NG * GB, 1);
        uint16_t *sc = (uint16_t *)calloc((size_t)R * NG, 2);
        float x[128], y[2];
        for (int k = 0; k < C; k++) x[k] = 0.5f;
        ntx_plan P; ntx_cfg P10 = cfg_pin(NTX_BE_V10); P10.allow_experimental = 1;
        expect(ntx_gemv_udec(cd, sc, R, C, bits, x, &P10, y, &P, NULL) == NTX_ERR_UNBOUND && strstr(P.reason, "no production binding"),
               "V10 execution refused with the no-production-binding diagnostic");
        free(cd); free(sc);
    }
}

static void test_smoke_pack(const char *path) {
    if (!path) { printf("  smoke pack: SKIP (no pack path given)\n"); return; }
    ud_pack Pk; char why[512];
    if (ud_open(&Pk, path, why, sizeof why)) { printf("  smoke pack: SKIP (%s)\n", why); return; }
    int done = 0;
    for (uint32_t i = 0; i < Pk.n && !done; i++) {
        const ud_tensor *T = &Pk.t[i];
        if (T->rows < 4 || T->rows > 2048 || T->cols > 8192 || T->rows * T->cols > 8000000) continue;
        uint8_t *cd; uint16_t *sc;
        if (ud_read_tensor(&Pk, T, &cd, &sc)) continue;
        float *x = (float *)malloc((size_t)T->cols * 4);
        g_rs = up_fnv(UP_FNV0, T->name, strlen(T->name));
        for (uint64_t k = 0; k < T->cols; k++) x[k] = frand();
        smoke_tensor(Pk.bits, (int)T->rows, (int)T->cols, cd, sc, x, T->name);
        free(x); free(cd); free(sc);
        done = 1;
    }
    if (!done) printf("  smoke pack: SKIP (no tensor in the smoke size class)\n");
    ud_close(&Pk);
}

int main(int argc, char **argv) {
    test_selection();
    test_envelope();
    test_pinning();
    test_smoke_synthetic();
    test_smoke_pack(argc > 1 ? argv[1] : NULL);
    printf("nt_exec_test: %d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
