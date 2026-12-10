/* pk_diag.c - where the weight error of two formats comes from, on one checkpoint tensor (diagnostic).
 * Splits squared error by |w| / group absmax and counts exact zeros. usage: pk_diag CKPT TENSOR FMT_A FMT_B */
#include <stdio.h>
#include "loader.h"
#include "pk1.h"
int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: pk_diag CKPT TENSOR FMT_A FMT_B\n"); return 2; }
    nemo_checkpoint cp; if (nemo_checkpoint_open(&cp, argv[1])) return 1;
    const nemo_tensor_info *ti = nemo_find(&cp, argv[2]); if (!ti) return 1;
    if (ti->ndim < 1 || ti->shape[ti->ndim - 1] < 1 || ti->shape[ti->ndim - 1] > 2147483647ull || ti->count % ti->shape[ti->ndim - 1] || ti->count / ti->shape[ti->ndim - 1] > 2147483647ull) { fprintf(stderr, "%s has an unusable shape\n", argv[2]); return 1; }
    float *w = nemo_load_f32(&cp, ti);
    int C = (int)ti->shape[ti->ndim - 1], R = (int)(ti->count / (uint64_t)C), NG = (C + 127) / 128;
    pk_fmt F[2]; char why[256]; for (int f = 0; f < 2; f++) if (pk_fmt_parse(&F[f], argv[3 + f], why, sizeof why)) { fprintf(stderr, "%s\n", why); return 2; }
    enum { NB = 12 }; double e[2][NB] = {{0}}, nrm = 0; long cnt[NB] = {0}, zeros = 0, zgroups = 0; double ez[2] = {0, 0};
    uint8_t *cd = malloc((size_t)NG * 144); uint16_t *sc = malloc(NG * 2); float *d = malloc((size_t)C * 4);
    if (!w || !cd || !sc || !d) { fprintf(stderr, "out of memory\n"); return 1; }
    for (int r = 0; r < R; r++) { const float *wr = w + (size_t)r * C;
        /* pk_quant_row's contract (pk1.h): the caller refuses non-finite rows. Every sibling writer
         * gates with pk_row_ok; this diagnostic now does too (Crew G audit, 2026-12-10). */
        if (!pk_row_ok(wr, C)) { fprintf(stderr, "%s row %d holds a non-finite weight; refusing\n", argv[2], r); return 1; }
        for (int f = 0; f < 2; f++) { pk_quant_row(&F[f], wr, C, cd, sc); pk_decode_row(&F[f], cd, sc, C, d);
            for (int g = 0; g < NG; g++) { float m = 0; int n = g * 128 + 128 <= C ? 128 : C - g * 128; for (int k = 0; k < n; k++) if (fabsf(wr[g * 128 + k]) > m) m = fabsf(wr[g * 128 + k]);
                if (f == 0 && m == 0) zgroups++;
                for (int k = 0; k < n; k++) { int i = g * 128 + k; double t = (double)wr[i] - d[i]; double q = m > 0 ? fabs(wr[i]) / m : 0; int b = q <= 0 ? 0 : (int)(-log2(q)); if (b >= NB) b = NB - 1; if (q <= 0) b = NB - 1;
                    e[f][b] += t * t; if (wr[i] == 0.f) ez[f] += t * t; if (f == 0) { cnt[b]++; nrm += (double)wr[i] * wr[i]; if (wr[i] == 0.f) zeros++; } } } } }
    { long h[8] = {0}; for (size_t k = 0; k < (size_t)R * C; k++) { uint32_t u; memcpy(&u, &w[k], 4); h[(u >> 16) & 7]++; }
      printf("bf16 low 3 mantissa bits histogram:"); for (int i = 0; i < 8; i++) printf(" %d:%.2f%%", i, 100.0 * h[i] / ((double)R * C)); printf("\n"); }
    printf("%s %dx%d  exact-zero weights %ld (%.4f%%)  all-zero groups %ld\n", argv[2], R, C, zeros, 100.0 * zeros / ((double)R * C), zgroups);
    double ta = 0, tb = 0; for (int b = 0; b < NB; b++) { ta += e[0][b]; tb += e[1][b]; }
    printf("rel L2: %s %.5f  %s %.5f ; error on exact zeros: %s %.3e  %s %.3e (share of total %.2f%% / %.2f%%)\n", argv[3], sqrt(ta / nrm), argv[4], sqrt(tb / nrm), argv[3], ez[0], argv[4], ez[1], 100 * ez[0] / ta, 100 * ez[1] / tb);
    printf("|w|/absmax bin   weights      %s err^2     %s err^2   ratio\n", argv[3], argv[4]);
    for (int b = 0; b < NB; b++) printf("  2^-%-2d..2^-%-2d %11ld   %.4e   %.4e   %.3f\n", b + 1, b, cnt[b], e[0][b], e[1][b], e[1][b] > 0 ? e[0][b] / e[1][b] : 0);
    /* exit-path cleanup (code review 2026-12-10): the loaded weights, the row
     * buffers and the checkpoint index were never released */
    free(w); free(cd); free(sc); free(d); nemo_checkpoint_close(&cp);
    return 0;
}
