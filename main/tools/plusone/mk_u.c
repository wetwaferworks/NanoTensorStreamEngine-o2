/* mk_u.c - tiny synthetic U4/U6/U8/U12/U16 pack for smoke tests of u_dtc_sgn (test helper; header laid out as up_open reads it).
 * usage: mk_u OUT BITS [SFMT] - SFMT is the scale format written into the container's sfmt slot:
 * 1 (binary16 scales, the default; output byte-identical to before the option existed) or
 * 2 (binary32 scales, Crew Q 2026-12-10; opt-in only, like every uniform sfmt 2 writer). */
#include <stdio.h>
#include <stdlib.h>
#include "u_pack.h"
static uint64_t s = 7; static float fr(void) { s = s * 6364136223846793005ull + 1442695040888963407ull; return (float)((s >> 40) * (1.0 / 16777216.0)) * 2.f - 1.f; }
int main(int argc, char **argv) {
    if (argc < 3) return 2; int b = atoi(argv[2]); if (b != 4 && b != 6 && b != 8 && b != 12 && b != 16) { fprintf(stderr, "bits must be 4, 6, 8, 12 or 16\n"); return 2; }
    int sfmt = argc > 3 ? atoi(argv[3]) : UP_SFMT_F16; if (!up_sfmt_ok(sfmt)) { fprintf(stderr, "sfmt must be 1 (binary16 scales) or 2 (binary32 scales)\n"); return 2; }
    const char *nm[2] = {"x.in_proj.weight", "x.down_proj.weight"}; uint32_t rows[2] = {300, 64}, cols[2] = {452, 1570};
    FILE *f = fopen(argv[1], "wb"); if (!f) { fprintf(stderr, "cannot write %s\n", argv[1]); return 1; } uint32_t v; uint64_t q; uint64_t hdr = 4 + 4 + 4 + 4 + 8 + 8 + 4 + 16 + 8 + 4 + 24 + 8; for (int i = 0; i < 2; i++) hdr += 2 + strlen(nm[i]) + 4 * 3 + 8 * 4;
    uint64_t off = (hdr + 255) & ~255ull, co[2], so[2], cb[2], sb[2], ng[2];
    for (int i = 0; i < 2; i++) { ng[i] = (cols[i] + 127) / 128; cb[i] = rows[i] * ng[i] * up_gbytes(b); sb[i] = rows[i] * ng[i] * (uint64_t)up_sbytes_pg(sfmt); co[i] = off; off += cb[i]; so[i] = off; off += sb[i]; }
    fwrite("NQ2\0", 4, 1, f); v = 3; fwrite(&v, 4, 1, f); v = 128; fwrite(&v, 4, 1, f); v = 1u << b; fwrite(&v, 4, 1, f); q = 0; fwrite(&q, 8, 1, f); fwrite(&q, 8, 1, f); v = 2; fwrite(&v, 4, 1, f);
    fwrite(&q, 8, 1, f); fwrite(&q, 8, 1, f); q = 1234; fwrite(&q, 8, 1, f); v = 8; fwrite(&v, 4, 1, f);
    uint32_t h6[6] = {(uint32_t)b, (uint32_t)up_qmax(b), (uint32_t)up_off(b), (uint32_t)sfmt, 256, 0}; fwrite(h6, 4, 6, f); q = hdr; fwrite(&q, 8, 1, f);
    for (int i = 0; i < 2; i++) { uint16_t L = (uint16_t)strlen(nm[i]); fwrite(&L, 2, 1, f); fwrite(nm[i], L, 1, f); fwrite(&rows[i], 4, 1, f); fwrite(&cols[i], 4, 1, f); v = (uint32_t)ng[i]; fwrite(&v, 4, 1, f);
        fwrite(&co[i], 8, 1, f); fwrite(&cb[i], 8, 1, f); fwrite(&so[i], 8, 1, f); fwrite(&sb[i], 8, 1, f); }
    for (int i = 0; i < 2; i++) { uint8_t *cd = calloc(cb[i], 1); void *sc = calloc(sb[i], 1); float *w = malloc(cols[i] * 4);
        for (uint32_t r = 0; r < rows[i]; r++) { for (uint32_t k = 0; k < cols[i]; k++) w[k] = fr() * 0.03f;
            if (sfmt == UP_SFMT_F32) up_quant_row_f32(w, (int)cols[i], b, cd + (size_t)r * ng[i] * up_gbytes(b), (float *)sc + (size_t)r * ng[i]);
            else up_quant_row(w, (int)cols[i], b, cd + (size_t)r * ng[i] * up_gbytes(b), (uint16_t *)sc + (size_t)r * ng[i]); }
        fseek(f, (long)co[i], SEEK_SET); fwrite(cd, 1, cb[i], f); fwrite(sc, 1, sb[i], f); }
    fclose(f); return 0;
}
