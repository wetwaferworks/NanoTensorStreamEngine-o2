/* test_glimmer_resident.c - the GPU-resident U8 lane gives the same bits as
 * the engine's C kernel (plusone/u_fused.h, AVX2 and portable C), on real
 * rows of the Glimmer U8 pack.
 *   test_glimmer_resident PACK.nq2 [rows]
 * Also checks the Lane 1 kernel (gr_set_dtc(g, 1)) against u8_dtc_free.h, AVX2 and portable C.
 * Reads only the first rows of three tensors. Exit 0 = every output equal. */
#define _FILE_OFFSET_BITS 64
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include "win_pread.h"
#include "plusone/u_fused.h"
#include "glimmer_resident.h"
#include "u8_dtc_free.h"   /* DTC Lane 1, table-free: the reference for the Lane 1 kernel */

static uint32_t rng = 12345u;
static float frand(void) { rng = rng * 1664525u + 1013904223u; return ((int)(rng >> 8) - (1 << 23)) / (float)(1 << 23) * 3.0f; }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_glimmer_resident PACK.nq2 [rows]\n"); return 2; }
    int want = argc > 2 ? atoi(argv[2]) : 2048;
    char why[480]; up_pack pk;
    if (up_open(&pk, argv[1], why, sizeof why)) { fprintf(stderr, "%s\n", why); return 1; }
    if (pk.bits != 8) { fprintf(stderr, "needs a U8 pack\n"); return 1; }
    int fd = open(argv[1], O_RDONLY);
    gr_ctx *g = NULL;
    if (gr_open(&g, why, sizeof why)) { printf("SKIP: no GPU lane (%s)\n", why); return 0; }
    printf("device: %s\n", gr_device(g));
    const char *names[3] = { "lm_head.weight", "model.language_model.layers.51.mlp.down_proj.weight", "model.language_model.layers.0.self_attn.k_proj.weight" };
    int avx2 = uf_have_avx2(), fails = 0; long long checked = 0;
    for (int t = 0; t < 3; t++) {
        const up_tensor *ut = up_find(&pk, names[t]);
        if (!ut) { printf("missing %s\n", names[t]); fails++; continue; }
        int rows = (int)ut->rows < want ? (int)ut->rows : want, cols = (int)ut->cols, ng = cols / UP_G;
        uint8_t *cb = malloc((size_t)rows * cols); uint16_t *sb = malloc((size_t)rows * ng * 2); float *sf = malloc((size_t)rows * ng * 4);
        if (pread(fd, cb, (size_t)rows * cols, (off_t)ut->coff) != (ssize_t)((size_t)rows * cols) ||
            pread(fd, sb, (size_t)rows * ng * 2, (off_t)ut->soff) != (ssize_t)((size_t)rows * ng * 2)) { printf("read failed\n"); return 1; }
        for (size_t i = 0; i < (size_t)rows * ng; i++) sf[i] = up_h2f(sb[i]);
        int h = gr_alloc(g, rows, cols);
        if (h < 0 || gr_upload(g, h, 0, rows, cb, sf)) { printf("upload failed\n"); return 1; }
        int nvs[4] = { 1, 3, 5, 9 };
        for (int vi = 0; vi < 4; vi++) {
            int nv = nvs[vi];
            float *x[9], *yg[9], *yc[9], *ya[9];
            for (int v = 0; v < nv; v++) {
                x[v] = malloc((size_t)cols * 4); yg[v] = malloc((size_t)rows * 4); yc[v] = malloc((size_t)rows * 4); ya[v] = malloc((size_t)rows * 4);
                for (int k = 0; k < cols; k++) x[v][k] = frand();
            }
            if (gr_gemv(g, h, (const float *const *)x, nv, yg)) { printf("gemv failed\n"); return 1; }
            int8_t *q = malloc(cols); float *sd = malloc(ng * 4), out[9];
            for (int r = 0; r < rows; r++) {
                uf_unpack_row(cb + (size_t)r * cols, sb + (size_t)r * ng, cols, 8, q, sd);
                uf_dot(0, q, sd, cols, (const float *const *)x, nv, out); for (int v = 0; v < nv; v++) yc[v][r] = out[v];
                uf_dot(avx2, q, sd, cols, (const float *const *)x, nv, out); for (int v = 0; v < nv; v++) ya[v][r] = out[v];
            }
            int bad = 0;
            for (int v = 0; v < nv; v++) {
                if (memcmp(yg[v], yc[v], (size_t)rows * 4)) bad++;
                if (memcmp(yg[v], ya[v], (size_t)rows * 4)) bad++;
                checked += rows;
            }
            {   /* Lane 1: the same rows through k_u8dot_t against the table-free CPU Lane 1 */
                float *y1[9]; for (int v = 0; v < nv; v++) y1[v] = malloc((size_t)rows * 4);
                gr_set_dtc(g, 1);
                int rc = gr_gemv(g, h, (const float *const *)x, nv, y1); gr_set_dtc(g, 0);
                if (rc) { printf("lane 1 gemv failed\n"); return 1; }
                int bad1 = 0; float o1[9], o2[9];
                for (int r = 0; r < rows; r++) {
                    u8f_dot(avx2, cb + (size_t)r * cols, sb + (size_t)r * ng, cols, (const float *const *)x, nv, o1);
                    u8f_dot(0, cb + (size_t)r * cols, sb + (size_t)r * ng, cols, (const float *const *)x, nv, o2);
                    for (int v = 0; v < nv; v++) { if (memcmp(&y1[v][r], &o1[v], 4) && !(y1[v][r] != y1[v][r] && o1[v] != o1[v])) bad1++; if (memcmp(&y1[v][r], &o2[v], 4) && !(y1[v][r] != y1[v][r] && o2[v] != o2[v])) bad1++; }
                }
                checked += (long long)rows * nv; fails += bad1;
                printf("%-55s rows %5d cols %5d nv %d: Lane 1 %s\n", names[t], rows, cols, nv, bad1 ? "DIFFERENT" : "same bits (GPU = table-free C = AVX2)");
                for (int v = 0; v < nv; v++) free(y1[v]);
            }
            printf("%-55s rows %5d cols %5d nv %d: %s\n", names[t], rows, cols, nv, bad ? "DIFFERENT" : "same bits (GPU = C = AVX2)");
            fails += bad;
            for (int v = 0; v < nv; v++) { free(x[v]); free(yg[v]); free(yc[v]); free(ya[v]); }
            free(q); free(sd);
        }
        free(cb); free(sb); free(sf);
    }
    gr_close(g);
    printf("%lld outputs compared, %d mismatching sets\n", checked, fails);
    return fails ? 1 : 0;
}
