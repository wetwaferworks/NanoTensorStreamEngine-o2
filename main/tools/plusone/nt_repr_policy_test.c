/* nt_repr_policy_test.c - Crew R battery for the representation policy
 * research prototype (nt_repr_policy.h): selection determinism, pin
 * absoluteness, named-refusal correctness, decision-print
 * inspectability, break-even boundary behavior, and the memory
 * accounting cross-checked against a real ua_convert object.
 * Pure logic: synthetic calibrations, no timing. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "nt_repr_policy.h"

static int checks = 0, failures = 0;
#define CHECK(cond, ...) do { checks++; if (!(cond)) { failures++; \
    printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)
#define CHECKF(a, b, tol, ...) do { checks++; if (!(fabs((a) - (b)) <= (tol))) { failures++; \
    printf("FAIL %s:%d: %.17g vs %.17g: ", __FILE__, __LINE__, (double)(a), (double)(b)); \
    printf(__VA_ARGS__); printf("\n"); } } while (0)

/* The worked-example calibration: per-weight rates chosen so every
 * figure below is hand-computable. */
static rp_costs worked_costs(void) {
    rp_costs C; memset(&C, 0, sizeof C);
    C.c_packed_dec = 1.0; C.c_packed_batch = 1.0;
    C.c_tile_dec = 0.8;   C.c_tile_batch = 0.8;
    C.c_aligned_dec = 0.3; C.c_aligned_batch = 0.4;
    C.c_conv = 2.0;
    return C;
}
static rp_workload worked_wl(void) {
    rp_workload W; memset(&W, 0, sizeof W);
    W.bits = 12; W.sfmt = UD_SFMT_F16; W.rows = 10; W.cols = 128;
    W.expected_tokens = 100; W.prefill_passes = 1;
    W.memory_ceiling = UINT64_MAX; W.reserved_headroom = 0;
    W.pack_remains_resident = 1; W.nthreads = 1; W.mode = RP_MODE_RECOMMEND;
    return W;
}

static void test_worked_example(void) {
    rp_costs C = worked_costs(); rp_workload W = worked_wl(); rp_plan P;
    CHECK(rp_select(&W, &C, &P) == RP_OK, "worked example selects");
    /* geometry accounting: ngr = 1; pack = 10 * (192 + 2); aligned = 10 * (256 + 2) */
    CHECK(P.pack_bytes == 1940, "pack bytes %llu", (unsigned long long)P.pack_bytes);
    CHECK(P.aligned_bytes == 2580, "aligned bytes %llu", (unsigned long long)P.aligned_bytes);
    /* session costs at T = 100, P = 1, W = 1280 */
    CHECKF(P.cost[RP_PACKED], 1280.0 * 101.0, 1e-6, "packed session cost");
    CHECKF(P.cost[RP_TRANSIENT], 1280.0 * 80.8, 1e-6, "transient session cost");
    CHECKF(P.cost[RP_ALIGNED], 1280.0 * 32.4, 1e-6, "aligned session cost");
    CHECK(P.repr == RP_ALIGNED && P.recommended_repr == RP_ALIGNED, "aligned recommended");
    /* T*: vs PACKED (2.0 - 0.6) / 0.7 = 2.0; vs TRANSIENT (2.0 - 0.4) / 0.5 = 3.2; binding = 3.2 */
    CHECKF(P.t_star, 3.2, 1e-9, "binding break-even");
    CHECK(P.feasible == 7, "all forms feasible under no ceiling");
}

static void test_tstar_boundary(void) {
    rp_costs C = worked_costs(); rp_workload W = worked_wl(); rp_plan P;
    W.prefill_passes = 0;
    /* T* vs PACKED = 2.0/0.7 = 2.857; vs TRANSIENT = 2.0/0.5 = 4.0; binding 4.0 */
    W.expected_tokens = 3;
    CHECK(rp_select(&W, &C, &P) == RP_OK && P.repr == RP_TRANSIENT,
          "T=3 below binding T*: transient, got %s", rp_repr_name(P.repr));
    CHECKF(P.t_star, 4.0, 1e-9, "T* at P=0");
    W.expected_tokens = 4;   /* exact tie ALIGNED vs TRANSIENT: tie-break to non-converting */
    CHECK(rp_select(&W, &C, &P) == RP_OK && P.repr == RP_TRANSIENT,
          "T=4 exact tie: transient by tie-break, got %s", rp_repr_name(P.repr));
    W.expected_tokens = 5;
    CHECK(rp_select(&W, &C, &P) == RP_OK && P.repr == RP_ALIGNED,
          "T=5 above T*: aligned, got %s", rp_repr_name(P.repr));
}

static void test_determinism(void) {
    rp_costs C = worked_costs(); rp_workload W = worked_wl(); rp_plan P0, P;
    W.expected_tokens = 37; W.prefill_passes = 2; W.reserved_headroom = 12345;
    W.memory_ceiling = 100000;
    CHECK(rp_select(&W, &C, &P0) == RP_OK, "determinism base selection");
    int same = 1;
    for (int i = 0; i < 10000; i++) {
        if (rp_select(&W, &C, &P) != RP_OK || memcmp(&P, &P0, sizeof P) != 0) { same = 0; break; }
    }
    CHECK(same, "10,000 identical selections, byte-identical plans");
}

static void test_pins(void) {
    rp_costs C = worked_costs(); rp_workload W = worked_wl(); rp_plan P;
    /* (i) pin ALIGNED where recommendation is TRANSIENT (T = 1, P = 0) */
    W.expected_tokens = 1; W.prefill_passes = 0; W.mode = RP_MODE_PINNED; W.pinned_repr = RP_ALIGNED;
    CHECK(rp_select(&W, &C, &P) == RP_OK && P.repr == RP_ALIGNED && P.pinned == 1,
          "pin aligned honored against the recommendation");
    CHECK(P.recommended_repr == RP_TRANSIENT, "plan still prints the recommendation (transient), got %s",
          rp_repr_name(P.recommended_repr));
    /* (ii) pin PACKED where ALIGNED pays (T = 2048) */
    W.expected_tokens = 2048; W.pinned_repr = RP_PACKED;
    CHECK(rp_select(&W, &C, &P) == RP_OK && P.repr == RP_PACKED && P.recommended_repr == RP_ALIGNED,
          "pin packed honored against the economics");
    /* (iii) pin TRANSIENT */
    W.pinned_repr = RP_TRANSIENT;
    CHECK(rp_select(&W, &C, &P) == RP_OK && P.repr == RP_TRANSIENT, "pin transient honored");
    /* (iv) pinned ALIGNED under a ceiling that fits the pack but not the widening */
    W.expected_tokens = 100; W.pinned_repr = RP_ALIGNED;
    W.memory_ceiling = 1940 + 2580 - 1;   /* pack + aligned - 1 (headroom 0) */
    CHECK(rp_select(&W, &C, &P) == RP_ERR_PIN_MEMORY, "pin aligned refused by name on memory, rc %d", P.repr);
    CHECK(strstr(P.reason, "pinned ALIGNED refused") != NULL, "pin-memory reason names the refusal");
    /* (v) pins that do not exist */
    W.memory_ceiling = UINT64_MAX; W.pinned_repr = 99;
    CHECK(rp_select(&W, &C, &P) == RP_ERR_PIN_UNAVAILABLE, "pin 99 unavailable");
    W.pinned_repr = -1;
    CHECK(rp_select(&W, &C, &P) == RP_ERR_PIN_UNAVAILABLE, "pin -1 unavailable");
}

static void test_refusals(void) {
    rp_costs C = worked_costs(); rp_workload W = worked_wl(); rp_plan P;
    W.bits = 10;
    CHECK(rp_select(&W, &C, &P) == RP_ERR_FORMAT, "width 10 refused by format");
    W.bits = 12; W.sfmt = 9;
    CHECK(rp_select(&W, &C, &P) == RP_ERR_FORMAT, "sfmt 9 refused by format");
    W.sfmt = UD_SFMT_F16; W.rows = 0;
    CHECK(rp_select(&W, &C, &P) == RP_ERR_ARG, "rows 0 refused as argument");
    W.rows = 10; W.expected_tokens = -1;
    CHECK(rp_select(&W, &C, &P) == RP_ERR_ARG, "negative tokens refused as argument");
    W.expected_tokens = 100; W.mode = 7;
    CHECK(rp_select(&W, &C, &P) == RP_ERR_ARG, "mode 7 refused as argument");
    W.mode = RP_MODE_RECOMMEND;
    rp_costs bad = C; bad.c_tile_dec = NAN;
    CHECK(rp_select(&W, &bad, &P) == RP_ERR_ARG, "NaN calibration refused as argument");
    CHECK(rp_select(&W, NULL, &P) == RP_ERR_ARG, "null calibration refused");
    CHECK(rp_select(NULL, &C, &P) == RP_ERR_ARG, "null workload refused");
    CHECK(rp_select(&W, &C, NULL) == RP_ERR_ARG, "null plan refused");
    /* recommend mode, ceiling below even the packed residency */
    W.memory_ceiling = 1940 - 1;
    CHECK(rp_select(&W, &C, &P) == RP_ERR_MEMORY, "impossible ceiling refused by name (memory)");
    CHECK(P.feasible == 0, "no form feasible under the impossible ceiling");
}

static void test_residency_flag(void) {
    rp_costs C = worked_costs(); rp_workload W = worked_wl(); rp_plan P;
    /* ceiling fits aligned + headroom but not pack + aligned + headroom */
    W.memory_ceiling = 2580 + 100; W.reserved_headroom = 100;
    W.pack_remains_resident = 0;
    CHECK(rp_select(&W, &C, &P) == RP_OK && (P.feasible & (1 << RP_ALIGNED)),
          "aligned feasible when the pack is dropped after conversion");
    W.pack_remains_resident = 1;
    CHECK(rp_select(&W, &C, &P) == RP_OK && !(P.feasible & (1 << RP_ALIGNED)),
          "aligned infeasible when the pack remains resident");
    CHECK(P.cost[RP_ALIGNED] == -1, "infeasible form carries no cost");
}

static void test_tiebreak(void) {
    rp_costs C = worked_costs(); rp_workload W = worked_wl(); rp_plan P;
    C.c_conv = 0; C.c_aligned_dec = C.c_tile_dec; C.c_aligned_batch = C.c_tile_batch;
    CHECK(rp_select(&W, &C, &P) == RP_OK && P.repr == RP_TRANSIENT,
          "exact tie aligned/transient breaks to transient, got %s", rp_repr_name(P.repr));
    C.c_packed_dec = C.c_tile_dec; C.c_packed_batch = C.c_tile_batch;
    CHECK(rp_select(&W, &C, &P) == RP_OK && P.repr == RP_PACKED,
          "three-way tie breaks to packed, got %s", rp_repr_name(P.repr));
}

static void test_inspectability(void) {
    rp_costs C = worked_costs(); rp_workload W = worked_wl(); rp_plan P;
    W.memory_ceiling = 1000000;
    CHECK(rp_select(&W, &C, &P) == RP_OK, "inspectability selection");
    CHECK(strstr(P.reason, "recommend ALIGNED") != NULL, "reason names the recommendation");
    CHECK(strstr(P.reason, "T* = 3.20") != NULL, "reason prints the break-even: %s", P.reason);
    CHECK(strstr(P.reason, "ceiling 1000000") != NULL, "reason prints the ceiling");
    CHECK(strstr(P.reason, "T = 100") != NULL, "reason prints the session shape");
}

static uint64_t rng_s;
static uint64_t rng_u(void) { rng_s += 0x9e3779b97f4a7c15ull; uint64_t z = rng_s; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
static float frand(void) { return (float)(rng_u() >> 40) / 16777216.f; }
static float gauss(void) { float u1 = frand(); if (u1 < 1e-9f) u1 = 1e-9f; float u2 = frand(); return sqrtf(-2.f * logf(u1)) * cosf(6.283185307179586f * u2); }

/* The policy's byte accounting must equal the converter's own record,
 * at both scale formats and a short-last-group geometry. */
static void test_accounting_vs_converter(void) {
    const int rows = 37, cols = 1000, bits = 12, NG = (cols + UP_G - 1) / UP_G;
    float *w = (float *)malloc((size_t)rows * cols * 4);
    rng_s = 0x9A11CEull;
    for (size_t i = 0; i < (size_t)rows * cols; i++) w[i] = gauss();
    ud_tensor T; memset(&T, 0, sizeof T); snprintf(T.name, sizeof T.name, "acct");
    T.rows = (uint32_t)rows; T.cols = (uint32_t)cols; T.ngr = (uint32_t)NG;
    char why[256]; ua_tensor A;
    /* sfmt 1 */
    {
        uint8_t *codes = (uint8_t *)malloc((size_t)rows * NG * (size_t)ud_gbytes(bits));
        uint16_t *scales = (uint16_t *)malloc((size_t)rows * NG * 2);
        for (int r = 0; r < rows; r++) ud_quant_row(w + (size_t)r * cols, cols, bits, codes + (size_t)r * NG * (size_t)ud_gbytes(bits), scales + (size_t)r * NG);
        T.cbytes = (uint64_t)rows * NG * (uint64_t)ud_gbytes(bits); T.sbytes = (uint64_t)rows * NG * 2;
        CHECK(ua_convert(codes, scales, bits, UD_SFMT_F16, &T, &A, why, sizeof why) == UA_OK, "convert sfmt1: %s", why);
        CHECK(A.packed_bytes == rp_pack_bytes(bits, UD_SFMT_F16, rows, cols), "policy pack bytes == converter record (sfmt 1)");
        CHECK(A.counts_bytes + A.scales_bytes == rp_aligned_bytes(UD_SFMT_F16, rows, cols), "policy aligned bytes == converter record (sfmt 1)");
        ua_free(&A); free(codes); free(scales);
    }
    /* sfmt 2 */
    {
        uint8_t *codes = (uint8_t *)malloc((size_t)rows * NG * (size_t)ud_gbytes(bits));
        float *scales = (float *)malloc((size_t)rows * NG * 4);
        for (int r = 0; r < rows; r++) ud_quant_row_f32(w + (size_t)r * cols, cols, bits, codes + (size_t)r * NG * (size_t)ud_gbytes(bits), scales + (size_t)r * NG);
        T.cbytes = (uint64_t)rows * NG * (uint64_t)ud_gbytes(bits); T.sbytes = (uint64_t)rows * NG * 4;
        CHECK(ua_convert(codes, scales, bits, UD_SFMT_F32, &T, &A, why, sizeof why) == UA_OK, "convert sfmt2: %s", why);
        CHECK(A.packed_bytes == rp_pack_bytes(bits, UD_SFMT_F32, rows, cols), "policy pack bytes == converter record (sfmt 2)");
        CHECK(A.counts_bytes + A.scales_bytes == rp_aligned_bytes(UD_SFMT_F32, rows, cols), "policy aligned bytes == converter record (sfmt 2)");
        ua_free(&A); free(codes); free(scales);
    }
    free(w);
}

/* The bench preset's headline, as recalibrated (Crew A1, Disposition
 * A1, 2026-12-11): the preset's c_conv now prices the FULL ua_convert
 * call (Crew V's medians), so the M-L break-even rises from the
 * widen-scope lower bound of 5.87 to 20.96 - beside Crew V's directly
 * measured session crossing at L of ~23.7 tokens, and Crew N's ~16
 * (a full-call-class research converter) as historical evidence. The
 * widen-scope figure itself is preserved under its differentiated
 * name and pinned here so it can never be re-substituted silently. */
static void test_preset_breakeven(void) {
    /* the historical widen-scope figure, preserved and named */
    CHECKF(RP_CONV_WIDEN_SCOPE_NSPW, 1.55, 1e-12, "widen-scope figure preserved (ns/w)");
    CHECKF(RP_CONV_WIDEN_SCOPE_CYCW, 2.32, 1e-12, "widen-scope figure preserved (cyc/w)");
    /* every preset class prices the full call, strictly above widen scope */
    for (int g = 0; g < 3; g++) {
        rp_costs Cg = rp_costs_bench_2026_12_10(g);
        CHECK(Cg.c_conv > RP_CONV_WIDEN_SCOPE_CYCW, "preset class %d c_conv is full-call scope", g);
    }
    rp_costs C = rp_costs_bench_2026_12_10(RP_GEOM_L);
    CHECKF(C.c_conv, 8.28, 1e-12, "preset L c_conv is Crew V's full-call median (5.53 ns/w)");
    rp_workload W; memset(&W, 0, sizeof W);
    W.bits = 12; W.sfmt = UD_SFMT_F16; W.rows = 16384; W.cols = 4096;
    W.prefill_passes = 0; W.memory_ceiling = UINT64_MAX; W.pack_remains_resident = 1; W.nthreads = 1;
    rp_plan P;
    W.expected_tokens = 64;
    CHECK(rp_select(&W, &C, &P) == RP_OK, "preset selection");
    /* T* = max(8.28/(0.714-0.319), 8.28/(0.740-0.319)) = max(20.96, 19.67) = 20.96 */
    CHECKF(P.t_star, 8.28 / (0.714 - 0.319), 0.01, "preset M-L break-even, full-call scope");
    W.expected_tokens = 20;
    CHECK(rp_select(&W, &C, &P) == RP_OK && P.repr == RP_PACKED, "T=20 below preset T*: packed");
    W.expected_tokens = 21;
    CHECK(rp_select(&W, &C, &P) == RP_OK && P.repr == RP_ALIGNED, "T=21 above preset T*: aligned");
}

int main(void) {
    test_worked_example();
    test_tstar_boundary();
    test_determinism();
    test_pins();
    test_refusals();
    test_residency_flag();
    test_tiebreak();
    test_inspectability();
    test_accounting_vs_converter();
    test_preset_breakeven();
    printf("nt_repr_policy_test: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
