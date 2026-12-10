/* nn_u8.c - see nn_u8.h. MIT License, (c) 2026 Jaydee Wetwork / Wet Wafer Works. */
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64   /* 64-bit off_t on Windows too: pack offsets pass 2 GiB, whatever the build script says */
#endif
#define _POSIX_C_SOURCE 200809L
#include "nn_u8.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../tools/plusone/u_pack.h"
#include "../../tools/u8_dtc_free.h"

struct nemo_u8pack { up_pack P; };

int nemo_u8_padded_cols(int cols) { return (cols + NEMO_U8_GROUP - 1) / NEMO_U8_GROUP * NEMO_U8_GROUP; }

int nemo_u8_have_avx2(void) { return uf_have_avx2(); }

void nemo_linear_u8_rows(int use_avx2, const uint8_t *codes, const uint16_t *scales, int cols_padded,
                         const float *x, float *y, int r0, int r1) {
    if (cols_padded <= 0 || cols_padded % NEMO_U8_GROUP) {   /* never a silently short sum */
        for (int r = r0; r < r1; r++) y[r] = (float)NAN;
        return;
    }
    const size_t ng = (size_t)cols_padded / NEMO_U8_GROUP;
    const float *xs[1] = { x };
    int r = r0;
#ifdef UF_X86
    if (use_avx2)
        for (; r + 4 <= r1; r += 4)   /* four rows at once: independent chains, same operations per row */
            u8f_dot4r(1, codes + (size_t)r * cols_padded, (size_t)cols_padded, scales + (size_t)r * ng, ng, cols_padded, x, y + r);
#endif
    for (; r < r1; r++)
        u8f_dot(use_avx2, codes + (size_t)r * cols_padded, scales + (size_t)r * ng, cols_padded, xs, 1, y + r);
}

nemo_u8pack *nemo_u8pack_open(const char *path, char *why, size_t whyn) {
    nemo_u8pack *p = (nemo_u8pack *)calloc(1, sizeof *p);
    if (!p) { snprintf(why, whyn, "out of memory"); return NULL; }
    if (up_open(&p->P, path, why, whyn)) { free(p); return NULL; }
    if (p->P.bits != 8) {
        snprintf(why, whyn, "%s: a %d-bit pack; the U8 kernel needs 8 bits", path, p->P.bits);
        free(p->P.t); free(p); return NULL;
    }
    /* Admission (Crew G audit, 2026-12-10): the payload is admitted (up_deep_check: code ranges,
     * finite scales, generation hash) before the engine fetches or dots any of it. */
    if (up_deep_check(&p->P, why, whyn)) { free(p->P.t); free(p); return NULL; }
    /* Every tensor must lie inside the file, so a truncated or half-copied pack fails here with a name,
     * not as a short read in the middle of a token. */
    FILE *f = fopen(path, "rb");
    long long sz = -1;
    if (f) { if (fseeko(f, 0, SEEK_END) == 0) sz = (long long)ftello(f); fclose(f); }
    if (sz < 0) { snprintf(why, whyn, "%s: cannot size the pack", path); free(p->P.t); free(p); return NULL; }
    for (uint32_t i = 0; i < p->P.n; i++) {
        const up_tensor *t = &p->P.t[i];
        if (t->coff > (uint64_t)sz || t->cbytes > (uint64_t)sz - t->coff || t->soff > (uint64_t)sz || t->sbytes > (uint64_t)sz - t->soff) {
            snprintf(why, whyn, "%s: tensor %s lies outside the file (truncated pack?)", path, t->name);
            free(p->P.t); free(p); return NULL;
        }
    }
    return p;
}

void nemo_u8pack_close(nemo_u8pack *p) {
    if (!p) return;
    free(p->P.t);
    free(p);
}

uint64_t nemo_u8pack_gen(const nemo_u8pack *p) { return p->P.gen; }
int nemo_u8pack_tensors(const nemo_u8pack *p) { return (int)p->P.n; }

int nemo_u8pack_find(const nemo_u8pack *p, const char *name, nemo_u8mat *out) {
    const up_tensor *t = up_find(&p->P, name);
    if (!t) return -1;
    /* the stored layout must be exactly rows x (groups x 128) codes and rows x groups scales */
    const uint64_t ng = ((uint64_t)t->cols + UP_G - 1) / UP_G;
    if (t->ngr != ng || t->cbytes != (uint64_t)t->rows * ng * UP_G || t->sbytes != (uint64_t)t->rows * ng * 2) return -2;   /* in the pack, but malformed */
    out->rows = (int)t->rows; out->cols = (int)t->cols; out->cols_p = (int)(ng * UP_G);
    out->coff = t->coff; out->soff = t->soff;
    return 0;
}

int nemo_u8pack_fetch(const nemo_u8pack *p, const nemo_u8mat *m, uint8_t **codes, uint16_t **scales) {
    const size_t cb = (size_t)m->rows * (size_t)m->cols_p, sb = (size_t)m->rows * (size_t)(m->cols_p / NEMO_U8_GROUP) * 2;
    uint8_t *c = (uint8_t *)malloc(cb);
    uint16_t *s = (uint16_t *)malloc(sb);
    FILE *f = fopen(p->P.path, "rb");
    int ok = c && s && f && fseeko(f, (off_t)m->coff, SEEK_SET) == 0 && fread(c, 1, cb, f) == cb &&
             fseeko(f, (off_t)m->soff, SEEK_SET) == 0 && fread(s, 1, sb, f) == sb;
    if (f) fclose(f);
    if (!ok) { free(c); free(s); return -1; }
    *codes = c; *scales = s;
    return 0;
}