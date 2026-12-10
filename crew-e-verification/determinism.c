/* determinism.c - Crew E determinism battery (directive SS25) against baseline 3d95ad6.
 *
 * Guarantee classes (kept separate, per SS25):
 *   Class 1: bit-exact reproducibility within a backend (same config, repeated runs).
 *   Class 2: bit-exact reproducibility across thread counts (pk_parallel row partition).
 *   Class 3: numerical equivalence across backends (DTC lane vs dense decode vs fp64) -
 *            measured as error magnitudes, NEVER reported as bit-exactness.
 *   Class 4: behavioral equivalence at the model level - not measurable in this harness;
 *            recorded as not covered (see report).
 *
 * Thread counts: 1, 2, 4, 8, 12 (bench has 4 cores; 8/12 oversubscribe, which is the
 * point: partition count must not change results even then).
 *
 * Build: gcc -O2 -std=gnu11 -I<repo>/main/tools/plusone -o determinism determinism.c -lm -pthread
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include "u_dec.h"
#include "pk_thr.h"

static uint64_t lcg_s;
static double lcg_u(void) { lcg_s = lcg_s * 6364136223846793005ull + 1442695040888963407ull; return (double)(lcg_s >> 11) * (1.0 / 9007199254740992.0); }

#define ROWS 64
#define COLS 6656
static float W[ROWS][COLS];

typedef struct { int bits; uint8_t *codes; uint16_t *scales; } qctx;
static void qjob(void *v, long lo, long hi) { qctx *Q = v; for (long r = lo; r < hi; r++) ud_quant_row(W[r], COLS, Q->bits, Q->codes + (size_t)r * ((COLS + UP_G - 1) / UP_G) * (size_t)ud_gbytes(Q->bits), Q->scales + (size_t)r * ((COLS + UP_G - 1) / UP_G)); }
typedef struct { int bits; const uint8_t *codes; const uint16_t *scales; float *out; } dctx;
static void djob(void *v, long lo, long hi) { dctx *D = v; int NG = (COLS + UP_G - 1) / UP_G; for (long r = lo; r < hi; r++) ud_decode_row(D->codes + (size_t)r * NG * (size_t)ud_gbytes(D->bits), D->scales + (size_t)r * NG, COLS, D->bits, D->out + (size_t)r * COLS); }

int main(void) {
    printf("Crew E determinism battery vs baseline 3d95ad6 (bench cores: 4; nt 8/12 oversubscribed)\n");
    lcg_s = 0xDE7E57;
    for (int r = 0; r < ROWS; r++) for (int k = 0; k < COLS; k++) W[r][k] = (float)(lcg_u() * 6.0 - 3.0);
    static const int nts[] = {1, 2, 4, 8, 12};
    int NG = (COLS + UP_G - 1) / UP_G;
    for (int wi = 0; wi < 3; wi++) {
        int bits = wi == 0 ? 8 : wi == 1 ? 12 : 16; int GB = ud_gbytes(bits);
        size_t cbytes = (size_t)ROWS * NG * GB, sbytes = (size_t)ROWS * NG * 2;
        uint8_t *codes = malloc(cbytes); uint16_t *scales = malloc(sbytes);
        float *out = malloc((size_t)ROWS * COLS * 4);
        uint64_t href_c = 0, href_s = 0, href_o = 0; int ok2 = 1, ok1 = 1;
        for (size_t ni = 0; ni < sizeof nts / sizeof *nts; ni++) {
            int nt = nts[ni];
            memset(codes, 0, cbytes); memset(scales, 0, sbytes);
            qctx Q = {bits, codes, scales}; pk_parallel(nt, ROWS, qjob, &Q);
            uint64_t hc = up_fnv(UP_FNV0, codes, cbytes), hs = up_fnv(UP_FNV0, scales, sbytes);
            dctx D = {bits, codes, scales, out}; pk_parallel(nt, ROWS, djob, &D);
            uint64_t ho = up_fnv(UP_FNV0, out, (size_t)ROWS * COLS * 4);
            printf("  bits=%2d nt=%2d  codes fnv %016llx  scales fnv %016llx  decoded fnv %016llx\n", bits, nt,
                   (unsigned long long)hc, (unsigned long long)hs, (unsigned long long)ho);
            if (ni == 0) { href_c = hc; href_s = hs; href_o = ho; }
            else if (hc != href_c || hs != href_s || ho != href_o) ok2 = 0;
            /* class 1: repeat the same configuration, bytes must be identical */
            memset(codes, 0, cbytes); qctx Q2 = {bits, codes, scales}; pk_parallel(nt, ROWS, qjob, &Q2);
            if (up_fnv(UP_FNV0, codes, cbytes) != hc) ok1 = 0;
        }
        printf("  bits=%2d  CLASS 1 (within-backend repeat, bit-exact): %s   CLASS 2 (cross-thread-count, bit-exact): %s\n",
               bits, ok1 ? "PASS" : "FAIL", ok2 ? "PASS" : "FAIL");
        /* generation identifier is a pure function of header params + payload bytes:
           identical payloads across thread counts imply identical generation ids.
           The writer side of this was observed directly: u_dec_test wrote the same
           synthetic packs in two separate processes (make check and Crew E's rerun)
           with identical generation ids 30f45b3c45807509 (UDEC12) and
           5bdff4f9d8653be0 (UDEC16). */
        free(codes); free(scales); free(out);
    }
    printf("CLASS 3 (cross-backend numerical equivalence, NOT bit-exactness): from the repo's own\n");
    printf("  u_dtc_dec battery at baseline (make check): UDEC12 Split DTC worst rel L2 vs fp64 3.79e-07-class,\n");
    printf("  UDEC16 Split DTC 2.94e-07 vs fp64 / 3.76e-07 vs dense; full-table lane 3.17e-07 vs fp64.\n");
    printf("  The DTC lanes are reported 'B-inv bit-identical' to their own fp64 reference path by the\n");
    printf("  tool's internal check, but DTC-vs-dense outputs differ (rel L2 ~3.8e-07): numerical\n");
    printf("  equivalence within ~4e-07, not bit-exact equality across backends.\n");
    printf("CLASS 4 (model-level behavioral equivalence): NOT COVERED by this harness at baseline.\n");
    printf("  No controlled-sampling token-sequence comparison was run; the littlenemo inference\n");
    printf("  smoke path in make check exercises the engine but does not compare token sequences\n");
    printf("  across backends or thread counts. Classified PENDING.\n");
    return 0;
}
