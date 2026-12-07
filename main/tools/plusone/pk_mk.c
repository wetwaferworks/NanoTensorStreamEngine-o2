/* pk_mk.c - make a small synthetic pack for smoke tests of pk_dtc (test helper, not part of the runtime) */
#include "pk1.h"
static uint64_t s = 7; static float fr(void) { s = s * 6364136223846793005ull + 1442695040888963407ull; return (float)((s >> 40) * (1.0 / 16777216.0)) * 2.f - 1.f; }
int main(int argc, char **argv) {
    pk_fmt F; char why[256]; if (argc < 3 || pk_fmt_parse(&F, argv[2], why, sizeof why)) { fprintf(stderr, "usage: pk_mk OUT FORMAT\n"); return 2; }
    const char *names[2] = {"x.in_proj.weight", "x.down_proj.weight"}; uint32_t rows[2] = {300, 64}, cols[2] = {448, 1568};
    pk_writer W; if (pk_writer_begin(&W, argv[1], &F, 2, names, rows, cols, why, sizeof why)) { fprintf(stderr, "%s\n", why); return 1; }
    for (int i = 0; i < 2; i++) { int NG = (cols[i] + 127) / 128; uint8_t *cd = calloc((size_t)rows[i] * NG, F.gbytes); uint16_t *sc = calloc((size_t)rows[i] * NG, 2); float *w = malloc(cols[i] * 4);
        if (!cd || !sc || !w) { fprintf(stderr, "out of memory\n"); free(cd); free(sc); free(w); pk_writer_abort(&W); return 1; }
        for (uint32_t r = 0; r < rows[i]; r++) { for (uint32_t k = 0; k < cols[i]; k++) w[k] = fr() * 0.03f; pk_quant_row(&F, w, (int)cols[i], cd + (size_t)r * NG * F.gbytes, sc + (size_t)r * NG); }
        if (pk_writer_add(&W, (uint32_t)i, cd, sc)) { fprintf(stderr, "write failed\n"); free(cd); free(sc); free(w); pk_writer_abort(&W); return 1; } free(cd); free(sc); free(w); }
    uint64_t fs; if (pk_writer_end(&W, &fs, why, sizeof why)) { fprintf(stderr, "%s\n", why); return 1; } return 0;
}
