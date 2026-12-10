/* n_fid_probe.c - Crew N supplementary fidelity probe: does the uniform
 * family's binary16 scale storage wound (Crew M: U16 rel L2 5.9e-4 on real
 * Qwen tensors, from group scales landing in the f16 subnormal range) appear
 * on synthetic weights as the weight scale shrinks? Format rel L2 only,
 * 2048 x 4096 gaussian tensors at several sigma. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "u_pack.h"
#include "u_dec.h"

static uint64_t rs_;
static uint64_t rnd64(void) { uint64_t z = (rs_ += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
static double rnd01(void) { return (double)(rnd64() >> 11) * (1.0 / 9007199254740992.0); }
static double gauss(void) { double u1 = rnd01() + 1e-12, u2 = rnd01(); return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2); }

int main(void) {
    const int rows = 512, cols = 4096, NG = (cols + UP_G - 1) / UP_G;
    const double sigmas[4] = { 1.0, 0.1, 0.01, 0.002 };
    float *w = (float *)malloc((size_t)rows * cols * sizeof(float));
    float *dec = (float *)malloc((size_t)cols * sizeof(float));
    uint8_t *cd = (uint8_t *)malloc((size_t)NG * 256);
    uint16_t *sc = (uint16_t *)malloc((size_t)NG * 2);
    printf("sigma,fmt,rel_l2,frac_scales_subnormal_or_zero\n");
    for (int si = 0; si < 4; si++) {
        rs_ = 999331;
        for (int i = 0; i < rows * cols; i++) w[i] = (float)(gauss() * sigmas[si]);
        for (int fmt = 0; fmt < 3; fmt++) {   /* 0=UDEC12 1=U12 2=U16 */
            double num = 0, den = 0; long sub = 0, tot = 0;
            for (int r = 0; r < rows; r++) {
                const float *wr = w + (size_t)r * cols;
                if (fmt == 0) { ud_quant_row(wr, cols, 12, cd, sc); ud_decode_row(cd, sc, cols, 12, dec); }
                else { int b = fmt == 1 ? 12 : 16; up_quant_row(wr, cols, b, cd, sc); up_decode_row(cd, sc, cols, b, dec); }
                for (int g = 0; g < NG; g++) { tot++; if ((sc[g] & 0x7c00u) == 0) sub++; }  /* exponent 0: subnormal or zero */
                for (int k = 0; k < cols; k++) { double d = (double)dec[k] - wr[k]; num += d * d; den += (double)wr[k] * wr[k]; }
            }
            printf("%.3g,%s,%.6e,%.4f\n", sigmas[si], fmt == 0 ? "UDEC12" : fmt == 1 ? "U12" : "U16", sqrt(num / den), (double)sub / (double)tot);
            fflush(stdout);
        }
    }
    free(w); free(dec); free(cd); free(sc);
    return 0;
}
