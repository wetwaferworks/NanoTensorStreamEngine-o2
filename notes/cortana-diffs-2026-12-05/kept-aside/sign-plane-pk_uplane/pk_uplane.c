/* pk_uplane.c - lane B: re-lay an existing U4 / U6 / U8 pack in the sign-plane layout (U4p / U6p / U8p): the same codes
 * and the same f16 scales, with each code's low bit moved to one plane byte per 8 weights (plus-one style) and the
 * remaining bits packed after it. No re-quantization: codes are transcoded, so the weights cannot drift.
 * The U pack is opened read-only; the new pack is a new file (the writer refuses to overwrite).
 * Verification (always run after writing, or alone with --verify): both packs decoded row by row by their own
 * decoders (up_decode_row, pk_decode_row); per tensor an FNV-1a hash of the decoded fp32 weights from each, and a
 * bitwise compare. Pass = 120 / 120 identical.
 * usage: pk_uplane --upack IN.nq2 --out OUT.nq2      |   pk_uplane --upack IN.nq2 --verify OUT.nq2
 * Pure C. Direction by JD. Lane B implementation by Douglas, built with Grok Bot. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "pk1.h"
#include "u_pack.h"
static double now_s(void) { struct timespec t; timespec_get(&t, TIME_UTC); return t.tv_sec + 1e-9 * t.tv_nsec; }
static int read_at(const char *path, uint64_t off, void *buf, uint64_t n) {
    FILE *f = fopen(path, "rb"); if (!f) return -1;
    int bad = pk_seek(f, (long long)off, SEEK_SET) || fread(buf, 1, (size_t)n, f) != (size_t)n; fclose(f); return bad ? -1 : 0;
}
static int load_u(const up_pack *U, const up_tensor *T, uint8_t **cd, uint16_t **sc) {
    *cd = malloc((size_t)T->cbytes); *sc = malloc((size_t)T->sbytes);
    return (!*cd || !*sc || read_at(U->path, T->coff, *cd, T->cbytes) || read_at(U->path, T->soff, *sc, T->sbytes)) ? -1 : 0;
}
static int verify(const up_pack *U, const char *pp) {
    pk_pack P; char why[512]; if (pk_open(&P, pp, why, sizeof why)) { fprintf(stderr, "%s\n", why); return 1; }
    char fn[16]; pk_fmt_name(&P.F, fn, sizeof fn);
    if (P.F.kind != PK_Z || P.F.bits != U->bits || P.n != U->n) { fprintf(stderr, "%s is not the sign-plane twin of U%d\n", pp, U->bits); return 1; }
    int same = 0; uint64_t HU = PK_FNV0, HP = PK_FNV0; double t0 = now_s();
    for (uint32_t i = 0; i < U->n; i++) {
        const up_tensor *T = &U->t[i]; const pk_tensor *Q = pk_find(&P, T->name);
        if (!Q || Q->rows != T->rows || Q->cols != T->cols) { printf("%s MISSING or wrong shape\n", T->name); continue; }
        uint8_t *uc, *pc; uint16_t *us, *ps; if (load_u(U, T, &uc, &us) || pk_read_tensor(&P, Q, &pc, &ps)) { fprintf(stderr, "%s: read failed\n", T->name); return 1; }
        float *a = malloc((size_t)T->cols * 4), *b = malloc((size_t)T->cols * 4); uint64_t ha = PK_FNV0, hb = PK_FNV0; int eq = 1;
        for (uint32_t r = 0; r < T->rows; r++) {
            up_decode_row(uc + (size_t)r * T->ngr * up_gbytes(U->bits), us + (size_t)r * T->ngr, (int)T->cols, U->bits, a);
            pk_decode_row(&P.F, pc + (size_t)r * Q->ngr * P.F.gbytes, ps + (size_t)r * Q->ngr, (int)Q->cols, b);
            ha = pk_fnv(ha, a, (size_t)T->cols * 4); hb = pk_fnv(hb, b, (size_t)T->cols * 4); if (memcmp(a, b, (size_t)T->cols * 4)) eq = 0;
        }
        same += eq && ha == hb; HU = pk_fnv(HU, &ha, 8); HP = pk_fnv(HP, &hb, 8);
        printf("%3u %-44s U%d %016llx  %s %016llx  %s\n", i, T->name, U->bits, (unsigned long long)ha, fn, (unsigned long long)hb, eq && ha == hb ? "IDENTICAL" : "DIFFERS");
        free(a); free(b); free(uc); free(us); free(pc); free(ps);
    }
    printf("verify U%d vs %s: %d / %u tensors bit-identical weights; all-tensor hash U %016llx, %s %016llx; %.0f s\n", U->bits, fn, same, U->n, (unsigned long long)HU, fn, (unsigned long long)HP, now_s() - t0);
    pk_close(&P); return same == (int)U->n ? 0 : 1;
}
int main(int argc, char **argv) {
    const char *in = NULL, *out = NULL, *ver = NULL; char why[512];
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--upack") && i + 1 < argc) in = argv[++i]; else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--verify") && i + 1 < argc) ver = argv[++i];
        else { fprintf(stderr, "usage: pk_uplane --upack IN.nq2 (--out OUT.nq2 | --verify OUT.nq2)\n"); return 2; } }
    if (!in || (!out && !ver)) { fprintf(stderr, "need --upack and --out or --verify\n"); return 2; }
    static up_pack U; if (up_open(&U, in, why, sizeof why)) { fprintf(stderr, "%s\n", why); return 1; }
    if (ver) return verify(&U, ver);
    pk_fmt F; char tg[8]; snprintf(tg, sizeof tg, "U%dp", U.bits); if (pk_fmt_parse(&F, tg, why, sizeof why)) { fprintf(stderr, "%s\n", why); return 1; }
    const char **names = malloc(U.n * sizeof *names); uint32_t *rows = malloc(U.n * 4), *cols = malloc(U.n * 4);
    for (uint32_t i = 0; i < U.n; i++) { names[i] = U.t[i].name; rows[i] = U.t[i].rows; cols[i] = U.t[i].cols; }
    static pk_writer W; if (pk_writer_begin(&W, out, &F, U.n, names, rows, cols, why, sizeof why)) { fprintf(stderr, "refusing: %s\n", why); return 1; }
    double t0 = now_s(); uint64_t zfix = 0;
    for (uint32_t i = 0; i < U.n; i++) {
        const up_tensor *T = &U.t[i]; uint8_t *uc; uint16_t *us; if (load_u(&U, T, &uc, &us)) { fprintf(stderr, "%s: read failed\n", T->name); pk_writer_abort(&W); return 1; }
        uint64_t ng = (uint64_t)T->rows * T->ngr; uint8_t *pc = malloc((size_t)(ng * F.gbytes)); int c[PK_G];
        for (uint64_t g = 0; g < ng; g++) {
            const uint8_t *gp = uc + g * up_gbytes(U.bits); for (int k = 0; k < PK_G; k++) c[k] = (int)up_get(U.bits, gp, k);
            for (int b = 0; b < 16; b++) pk_put_block(&F, pc + g * F.gbytes + b * F.bbytes, c + 8 * b);
        }
        if (pk_check_tensor(&F, &(pk_tensor){.rows = T->rows, .cols = T->cols, .ngr = T->ngr}, pc, us, why, sizeof why)) { fprintf(stderr, "%s: transcoded tensor refused: %s\n", T->name, why); pk_writer_abort(&W); return 1; }
        if (pk_writer_add(&W, i, pc, us)) { fprintf(stderr, "write failed\n"); pk_writer_abort(&W); return 1; }
        free(uc); free(us); free(pc);
        fprintf(stderr, "[%5.0f s] %3u/%u %s\n", now_s() - t0, i + 1, U.n, T->name);
    }
    uint64_t fs; if (pk_writer_end(&W, &fs, why, sizeof why)) { fprintf(stderr, "%s\n", why); return 1; }
    printf("%s pack %s from U%d %s (generation %016llx): generation %016llx, file %llu B, %.0f s%s\n", F.tag, out, U.bits, in, (unsigned long long)U.gen, (unsigned long long)W.gen, (unsigned long long)fs, now_s() - t0, zfix ? "" : "");
    return verify(&U, out);
}