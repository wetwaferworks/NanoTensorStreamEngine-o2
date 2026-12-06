/* pk_zero.c - lane D (scratch, Seven): what the missing zero level costs the midpoint grids.
 * For every weight of every Little Nemo projection: the U recipe (u_pack rule: s = absmax / qmax, f16,
 * round to nearest, clamp; an all-zero group keeps scale 1 and code 0) against the midpoint grid of the
 * same width (U4M / U6M from mid/pk1.h: 2^b levels at odd half-steps, no zero). Weights are binned as
 * exact zeros (bf16 +-0), the U zero bin (0 < |w| < half a U step, which U stores as 0), and the rest;
 * squared error per bin and grid, per tensor class, so the exact-zero cost is a number.
 * Rows split over threads, row-owned accumulators, row-order sums: output identical at any thread count.
 * usage: pk_zero --ckpt DIR [--threads 4]
 * Direction by JD. Lane D by Seven, built with Grok Bot by SpaceX. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "loader.h"
#include "forward.h"
#include "pk1.h"
#include "pk_thr.h"
enum { NB = 3, NW = 2 };   /* bins: exact zero, U zero bin, rest; widths 4 and 6 */
typedef struct { double e[NW][2][NB]; double n2; long cnt[NW][NB]; } racc;   /* e[width][grid 0 = U, 1 = M][bin] */
typedef struct { const float *w; long R; int C; racc *A; const pk_fmt *FM[NW]; } job;
static void rows_fn(void *p, long lo, long hi) {
    job *J = p; int C = J->C, NG = (C + PK_G - 1) / PK_G; uint8_t *cd = malloc((size_t)NG * 16 * 9); uint16_t *sc = malloc((size_t)NG * 2); float *dm = malloc((size_t)C * 4);
    for (long r = lo; r < hi; r++) {
        const float *x = J->w + (size_t)r * C; racc *A = &J->A[r]; memset(A, 0, sizeof *A);
        for (int k = 0; k < C; k++) A->n2 += (double)x[k] * x[k];
        for (int wi = 0; wi < NW; wi++) {
            int bits = wi ? 6 : 4, qmax = (1 << (bits - 1)) - 1;
            pk_quant_row(J->FM[wi], x, C, cd, sc); pk_decode_row(J->FM[wi], cd, sc, C, dm);
            for (int g0 = 0; g0 < C; g0 += PK_G) {
                int n = C - g0 < PK_G ? C - g0 : PK_G; float m = 0.f;
                for (int k = 0; k < n; k++) { float a = fabsf(x[g0 + k]); if (a > m) m = a; }
                float sd = pk_h2f(pk_f2h(m > 0.f ? m / (float)qmax : 1.f));
                for (int k = 0; k < n; k++) {
                    float w = x[g0 + k], du; if (sd > 0.f) { float q = rintf(w / sd); if (q > qmax) q = (float)qmax; if (q < -qmax) q = (float)-qmax; du = q * sd; } else du = 0.f;
                    int b = w == 0.f ? 0 : fabsf(w) < 0.5f * sd ? 1 : 2;
                    double eu = (double)w - du, em = (double)w - dm[g0 + k];
                    A->e[wi][0][b] += eu * eu; A->e[wi][1][b] += em * em; A->cnt[wi][b]++;
                }
            }
        }
    }
    free(cd); free(sc); free(dm);
}
static const char *leaf_of(char t, int j) {
    if (t == 'M') return j == 0 ? "in_proj" : j == 1 ? "out_proj" : NULL;
    if (t == '-') return j == 0 ? "up_proj" : j == 1 ? "down_proj" : NULL;
    static const char *a[4] = {"q_proj", "k_proj", "v_proj", "o_proj"}; return j < 4 ? a[j] : NULL;
}
static int cls_of(const char *l) { if (!strcmp(l, "in_proj")) return 0; if (!strcmp(l, "out_proj")) return 1; if (!strcmp(l, "up_proj")) return 2; if (!strcmp(l, "down_proj")) return 3; return 4; }
static const char *cname[6] = {"mamba in_proj", "mamba out_proj", "mlp up_proj", "mlp down_proj", "attention q/k/v/o", "all"};
int main(int argc, char **argv) {
    const char *ckpt = NULL; int nt = 4;
    for (int i = 1; i + 1 < argc; i += 2) { if (!strcmp(argv[i], "--ckpt")) ckpt = argv[i + 1]; else if (!strcmp(argv[i], "--threads")) nt = atoi(argv[i + 1]); else { fprintf(stderr, "pk_zero: unknown option %s\n", argv[i]); return 2; } }
    if (!ckpt) { fprintf(stderr, "usage: pk_zero --ckpt DIR [--threads 4]\n"); return 2; }
    pk_fmt F4, F6; char why[256]; if (pk_fmt_parse(&F4, "U4M", why, sizeof why) || pk_fmt_parse(&F6, "U6M", why, sizeof why)) { fprintf(stderr, "%s\n", why); return 2; }
    nemo_checkpoint cp; if (nemo_checkpoint_open(&cp, ckpt)) { fprintf(stderr, "checkpoint open failed\n"); return 1; }
    static racc T[6]; uint64_t H = PK_FNV0;
    printf("#\ttensor\tclass\twidth\tU_rel_l2\tM_rel_l2\tzero_frac\tzbin_frac\tU_err_share_zero+zbin\tM_err_share_zero+zbin\n");
    for (int L = 0; L < NEMO_LAYERS; L++) { char t = nemo_layer_type(L);
        for (int j = 0; leaf_of(t, j); j++) {
            char nm[160]; snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.%s.weight", L, leaf_of(t, j));
            const nemo_tensor_info *ti = nemo_find(&cp, nm); if (!ti) { fprintf(stderr, "missing %s\n", nm); return 1; }
            float *w = nemo_load_f32(&cp, ti); if (!w) return 1;
            int C = (int)ti->shape[ti->ndim - 1]; long R = (long)(ti->count / (uint64_t)C);
            job J = {w, R, C, calloc(R, sizeof(racc)), {&F4, &F6}}; pk_parallel(nt, R, rows_fn, &J);
            racc S; memset(&S, 0, sizeof S); int c = cls_of(leaf_of(t, j));
            for (long r = 0; r < R; r++) { racc *A = &J.A[r]; S.n2 += A->n2;
                for (int a = 0; a < NW; a++) for (int b = 0; b < NB; b++) { S.cnt[a][b] += A->cnt[a][b]; for (int g = 0; g < 2; g++) S.e[a][g][b] += A->e[a][g][b]; } }
            H = pk_fnv(H, &S, sizeof S);
            for (int k = 0; k < 2; k++) { racc *D = &T[k ? 5 : c]; D->n2 += S.n2; for (int a = 0; a < NW; a++) for (int b = 0; b < NB; b++) { D->cnt[a][b] += S.cnt[a][b]; for (int g = 0; g < 2; g++) D->e[a][g][b] += S.e[a][g][b]; } }
            for (int a = 0; a < NW; a++) { double eu = S.e[a][0][0] + S.e[a][0][1] + S.e[a][0][2], em = S.e[a][1][0] + S.e[a][1][1] + S.e[a][1][2]; double n = (double)R * C;
                printf("tensor\t%s\t%s\t%d\t%.6f\t%.6f\t%.6f\t%.6f\t%.4f\t%.4f\n", nm, cname[c], a ? 6 : 4, sqrt(eu / S.n2), sqrt(em / S.n2), S.cnt[a][0] / n, S.cnt[a][1] / n,
                       (S.e[a][0][0] + S.e[a][0][1]) / eu, (S.e[a][1][0] + S.e[a][1][1]) / em); }
            free(J.A); free(w); fprintf(stderr, "  %s\n", nm);
        } }
    printf("#\tclass\twidth\tU_rel_l2\tM_rel_l2\tM/U\texact_zeros\tzero_frac\tzbin_weights\tzbin_frac\tU_err_zero\tM_err_zero\tU_err_zbin\tM_err_zbin\tM_err_zero+zbin_share\tM_rel_l2_if_zero+zbin_cost_like_U\n");
    for (int c = 0; c < 6; c++) for (int a = 0; a < NW; a++) { racc *D = &T[c]; double eu = D->e[a][0][0] + D->e[a][0][1] + D->e[a][0][2], em = D->e[a][1][0] + D->e[a][1][1] + D->e[a][1][2];
        double n = (double)(D->cnt[a][0] + D->cnt[a][1] + D->cnt[a][2]); double mfix = em - D->e[a][1][0] - D->e[a][1][1] + D->e[a][0][0] + D->e[a][0][1];
        printf("class\t%s\t%d\t%.6f\t%.6f\t%.4f\t%ld\t%.6f\t%ld\t%.6f\t%.4e\t%.4e\t%.4e\t%.4e\t%.4f\t%.6f\n", cname[c], a ? 6 : 4, sqrt(eu / D->n2), sqrt(em / D->n2), sqrt(em / eu),
               D->cnt[a][0], D->cnt[a][0] / n, D->cnt[a][1], D->cnt[a][1] / n, D->e[a][0][0], D->e[a][1][0], D->e[a][0][1], D->e[a][1][1], (D->e[a][1][0] + D->e[a][1][1]) / em, sqrt(mfix / D->n2)); }
    printf("# result hash %016llx (threads %d)\n", (unsigned long long)H, nt);
    fprintf(stderr, "pk_zero: result hash %016llx threads %d\n", (unsigned long long)H, nt);
    nemo_checkpoint_close(&cp); return 0;
}
