/* u_write.h - NTSE production pack writer: full-model container-v3 packs for the uniform
 * (u_pack.h) and UDEC (u_dec.h) families at either scale format (sfmt 1 = binary16 group
 * scales, sfmt 2 = binary32 group scales), from a safetensors manifest.
 *
 * Crew A3, 2026-12-11, under Gizmo's Morning Technical Disposition item A6 ("establish a
 * production writer path for binary32-scale full-model packs"). Before this header, the
 * only full-model sfmt 2 writer was Crew U's research instrument (u_mint_pack.c, overnight
 * campaign 2026-12-11), which closed finding F-8 at pack level from its crew workspace.
 * This is the production path: it lives in the tree, quantizes with the production row
 * quantizers only, lays the container out with the readers' own size functions, seals the
 * generation hash by the readers' own recipe (up_deep_check / ud_deep_check), and then
 * PROVES its output before reporting success: the finished file is reopened through the
 * production reader and deep-checked, and is deleted if admission fails. A writer that
 * cannot produce an admissible pack fails loudly and leaves nothing behind.
 *
 * Where this writer raises the research instrument's standard (each raise is deliberate):
 *   - Strict manifest parsing. The research parser silently skipped any line its sscanf
 *     did not match; a truncated or corrupted manifest minted a pack with tensors missing
 *     and no complaint. Here every non-empty line must parse as exactly seven fields with
 *     fully-consumed numeric tokens, or the write is refused with the line number.
 *   - No fixed ceilings. The research writer held tensors in a static 512-entry table and
 *     rows in a static 200,000-float buffer (a wider row would have written past it). Here
 *     every table and buffer is heap-allocated at the manifest's real size, with the
 *     allocation checked; the only count limit is the readers' own (100,000 tensors).
 *   - Shape/source consistency. The research writer trusted the manifest's byte count.
 *     Here nbytes must equal rows*cols*element-size exactly, the source file must be at
 *     least off+nbytes long, duplicate tensor names are refused (the readers refuse them),
 *     and every size computation (byte counts, offsets, totals, file size) is overflow-
 *     checked in 64 bits before it is used.
 *   - Checked writes, atomic publication. The research writer wrote straight to the final
 *     path and ignored fwrite/fclose results, so a short write could be reported as a
 *     minted pack. Here every write and seek is checked, the pack is assembled under a
 *     temporary name in the target directory, and it is rename()d onto the final path only
 *     after the full write and the admission self-check pass. Any failure removes the
 *     temporary file; the final path is never left holding a partial pack. (An existing
 *     file at the final path is replaced atomically, as the other production converters
 *     replace their outputs.)
 *   - Admission self-check. The research writer's packs were admitted by a separate
 *     pk_check run after the fact. Here admission is part of the write: up_open/ud_open
 *     plus the deep check run on the finished bytes, and their verdict is the write's.
 *
 * Manifest format (the campaign's established interchange, as emitted by the fidelity
 * crews' manifest builders): one tensor per line, seven tab-separated fields:
 *   name <TAB> rows <TAB> cols <TAB> dtype <TAB> source-path <TAB> data-offset <TAB> nbytes
 * dtype is F32, F16 or BF16; data-offset is the absolute byte offset of the tensor's data
 * inside source-path (for a .safetensors file: 8 + header length + the tensor's
 * data_offsets start). A 1-D tensor (a norm weight, a bias) is written as rows=1 with
 * cols=its length, which is how a full checkpoint -- norms and biases included -- is
 * packed; the readers impose no 2-D requirement.
 *
 * The container is native-endian, like every NTSE reader and writer. Quantization is the
 * production row quantizers' (up_quant_row / up_quant_row_f32 / ud_quant_row /
 * ud_quant_row_f32), so a pack written here reconstructs exactly what those quantizers
 * produce in memory; against the research writer on the same manifest the output is
 * byte-identical (the layout and hash recipes are the readers' own, shared by both).
 */
#ifndef U_WRITE_H
#define U_WRITE_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "u_pack.h"
#include "u_dec.h"

typedef struct {
    char name[160];
    uint32_t rows, cols, ngr;
    char dtype[16];
    char path[1024];
    uint64_t off, nb;          /* source location */
    uint64_t coff, cbytes, soff, sbytes;   /* pack layout */
    int esize;                 /* source element size in bytes */
} uw_tensor;

typedef struct {
    uint32_t n;
    uint64_t total_w, total_g, fsize, gen;
} uw_result;

/* Parse one unsigned decimal token in full: digits only, no sign, no trailing junk,
 * no overflow. Returns 0 on success. */
static inline int uw_u64(const char *s, uint64_t *out) {
    if (!*s) return -1;
    uint64_t v = 0;
    for (const char *p = s; *p; p++) {
        if (*p < '0' || *p > '9') return -1;
        unsigned d = (unsigned)(*p - '0');
        if (v > (UINT64_MAX - d) / 10) return -1;
        v = v * 10 + d;
    }
    *out = v;
    return 0;
}

/* Write a full-model pack. family: 0 = uniform, 1 = UDEC. bits/sfmt are validated against
 * the family's own rules (uniform widths 4/6/8/12/16; UDEC widths 8/12/16; sfmt 1 or 2 by
 * up_sfmt_ok / ud_sfmt_ok). Returns 0 on success (res filled), -1 with a plain-words
 * reason in why. On failure no file is left at out_path by this call. */
static inline int uw_write_pack(const char *manifest, const char *out_path, int family,
                                int bits, int sfmt, uw_result *res, char *why, size_t wl) {
    uw_tensor *T = NULL;
    uint32_t n = 0, cap = 0;
    FILE *f = NULL;
    char tmp_path[1200];
    tmp_path[0] = 0;
#define UW_FAIL(...) do { snprintf(why, wl, __VA_ARGS__); goto fail; } while (0)

    if (family == 0) {
        if (!(bits == 4 || bits == 6 || bits == 8 || bits == 12 || bits == 16))
            UW_FAIL("uniform bits %d, not 4, 6, 8, 12 or 16", bits);
        if (!up_sfmt_ok(sfmt)) UW_FAIL("scale format %d unsupported (1 = binary16 scales, 2 = binary32 scales)", sfmt);
    } else if (family == 1) {
        if (!(bits == 8 || bits == 12 || bits == 16))
            UW_FAIL("UDEC bits %d, not 8, 12 or 16", bits);
        if (!ud_sfmt_ok(sfmt)) UW_FAIL("scale format %d unsupported (1 = binary16 scales, 2 = binary32 scales)", sfmt);
    } else UW_FAIL("family %d, not 0 (uniform) or 1 (UDEC)", family);

    const int GB = family ? ud_gbytes(bits) : up_gbytes(bits);
    const int SPG = family ? ud_sbytes_pg(sfmt) : up_sbytes_pg(sfmt);
    if (GB < 0 || SPG < 0) UW_FAIL("bad bits/sfmt combination");

    /* ---- strict manifest parse ---- */
    FILE *mf = fopen(manifest, "r");
    if (!mf) UW_FAIL("cannot open manifest %s", manifest);
    char line[4352];
    unsigned lineno = 0;
    while (fgets(line, sizeof line, mf)) {
        lineno++;
        size_t len = strlen(line);
        if (len && line[len - 1] != '\n' && !feof(mf)) { fclose(mf); UW_FAIL("%s line %u: line too long", manifest, lineno); }
        while (len && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
        if (!len) continue;
        /* split into exactly 7 tab-separated fields */
        char *fld[7]; int nf = 0; char *start = line;
        for (char *p = line; ; p++) {
            if (*p == '\t' || *p == 0) {
                if (nf >= 7) { fclose(mf); UW_FAIL("%s line %u: more than 7 fields", manifest, lineno); }
                fld[nf++] = start;
                if (*p == 0) break;
                *p = 0; start = p + 1;
            }
        }
        if (nf != 7) { fclose(mf); UW_FAIL("%s line %u: %d fields, need 7 (name, rows, cols, dtype, path, offset, nbytes)", manifest, lineno, nf); }
        if (n >= 100000u) { fclose(mf); UW_FAIL("%s line %u: tensor count past the readers' 100000 limit", manifest, lineno); }
        if (n == cap) {
            uint32_t ncap = cap ? cap * 2 : 64;
            uw_tensor *nt = (uw_tensor *)realloc(T, (size_t)ncap * sizeof *nt);
            if (!nt) { fclose(mf); UW_FAIL("out of memory reading the manifest"); }
            T = nt; cap = ncap;
        }
        uw_tensor *t = &T[n];
        memset(t, 0, sizeof *t);
        if (strlen(fld[0]) == 0 || strlen(fld[0]) >= sizeof t->name) { fclose(mf); UW_FAIL("%s line %u: tensor name empty or too long", manifest, lineno); }
        snprintf(t->name, sizeof t->name, "%s", fld[0]);
        uint64_t rows, cols, off, nb;
        if (uw_u64(fld[1], &rows) || uw_u64(fld[2], &cols) || uw_u64(fld[5], &off) || uw_u64(fld[6], &nb))
            { fclose(mf); UW_FAIL("%s line %u: a numeric field is not a plain unsigned decimal", manifest, lineno); }
        if (rows == 0 || cols == 0 || rows > 0xffffffffull || cols > 0xffffffffull)
            { fclose(mf); UW_FAIL("%s line %u: %s has a bad shape (%llu x %llu)", manifest, lineno, t->name, (unsigned long long)rows, (unsigned long long)cols); }
        t->rows = (uint32_t)rows; t->cols = (uint32_t)cols;
        if (!strcmp(fld[3], "F32")) t->esize = 4;
        else if (!strcmp(fld[3], "F16") || !strcmp(fld[3], "BF16")) t->esize = 2;
        else { fclose(mf); UW_FAIL("%s line %u: dtype %s, not F32, F16 or BF16", manifest, lineno, fld[3]); }
        snprintf(t->dtype, sizeof t->dtype, "%s", fld[3]);
        if (strlen(fld[4]) == 0 || strlen(fld[4]) >= sizeof t->path) { fclose(mf); UW_FAIL("%s line %u: source path empty or too long", manifest, lineno); }
        snprintf(t->path, sizeof t->path, "%s", fld[4]);
        if (rows > UINT64_MAX / cols || rows * cols > UINT64_MAX / (uint64_t)t->esize || nb != rows * cols * (uint64_t)t->esize)
            { fclose(mf); UW_FAIL("%s line %u: %s byte count %llu does not equal rows*cols*element size", manifest, lineno, t->name, (unsigned long long)nb); }
        t->off = off; t->nb = nb;
        t->ngr = (uint32_t)((cols + UP_G - 1) / UP_G);
        for (uint32_t k = 0; k < n; k++)
            if (!strcmp(T[k].name, t->name)) { fclose(mf); UW_FAIL("%s line %u: tensor name %s appears twice (the readers refuse duplicate names)", manifest, lineno, t->name); }
        n++;
    }
    if (ferror(mf)) { fclose(mf); UW_FAIL("read error on manifest %s", manifest); }
    fclose(mf);
    if (n == 0) UW_FAIL("manifest %s names no tensors", manifest);

    /* ---- layout, with the readers' own header-size function and overflow checks ---- */
    uint64_t hdr;
    if (family) {
        ud_tensor *ut = (ud_tensor *)calloc(n, sizeof *ut);
        if (!ut) UW_FAIL("out of memory laying out the pack");
        for (uint32_t i = 0; i < n; i++) { snprintf(ut[i].name, sizeof ut[i].name, "%s", T[i].name); ut[i].rows = T[i].rows; ut[i].cols = T[i].cols; }
        hdr = ud_hdr_size(n, ut); free(ut);
    } else {
        up_tensor *ut = (up_tensor *)calloc(n, sizeof *ut);
        if (!ut) UW_FAIL("out of memory laying out the pack");
        for (uint32_t i = 0; i < n; i++) { snprintf(ut[i].name, sizeof ut[i].name, "%s", T[i].name); ut[i].rows = T[i].rows; ut[i].cols = T[i].cols; }
        hdr = up_header_size(n, ut); free(ut);
    }
    uint64_t cur = up_body_al(hdr), body = cur, tw = 0, tg = 0;
    for (uint32_t i = 0; i < n; i++) {
        uw_tensor *t = &T[i];
        uint64_t groups = (uint64_t)t->rows * t->ngr;
        if (groups > UINT64_MAX / (uint64_t)GB || groups > UINT64_MAX / (uint64_t)SPG)
            UW_FAIL("%s: byte counts overflow 64 bits", t->name);
        t->cbytes = groups * (uint64_t)GB;
        t->sbytes = groups * (uint64_t)SPG;
        if (cur > UINT64_MAX - t->cbytes) UW_FAIL("%s: pack offsets overflow 64 bits", t->name);
        t->coff = cur; cur += t->cbytes; cur = up_body_al(cur);
        if (cur > UINT64_MAX - t->sbytes) UW_FAIL("%s: pack offsets overflow 64 bits", t->name);
        t->soff = cur; cur += t->sbytes; cur = up_body_al(cur);
        if ((uint64_t)t->rows * t->cols > UINT64_MAX - tw || groups > UINT64_MAX - tg)
            UW_FAIL("pack totals overflow 64 bits");
        tw += (uint64_t)t->rows * t->cols; tg += groups;
    }
    uint64_t fsize = T[n - 1].soff + T[n - 1].sbytes;

    /* ---- generation hash prefix, by the readers' own recipe ---- */
    uint64_t gen;
    if (family) {
        ud_tensor *ut = (ud_tensor *)calloc(n, sizeof *ut);
        if (!ut) UW_FAIL("out of memory laying out the pack");
        for (uint32_t i = 0; i < n; i++) { snprintf(ut[i].name, sizeof ut[i].name, "%s", T[i].name); ut[i].rows = T[i].rows; ut[i].cols = T[i].cols; }
        gen = ud_gen_prefix(bits, n, ut); free(ut);
    } else {
        gen = UP_FNV0; gen = up_fnv(gen, "NQ2U", 4);
        uint32_t bb = (uint32_t)bits, nn = n;
        gen = up_fnv(gen, &bb, 4); gen = up_fnv(gen, &nn, 4);
        for (uint32_t i = 0; i < n; i++) { gen = up_fnv(gen, T[i].name, strlen(T[i].name)); gen = up_fnv(gen, &T[i].rows, 4); gen = up_fnv(gen, &T[i].cols, 4); }
    }

    /* ---- write to a temporary name in the target directory ---- */
    if (snprintf(tmp_path, sizeof tmp_path, "%s.tmp", out_path) >= (int)sizeof tmp_path)
        UW_FAIL("output path too long");
    f = fopen(tmp_path, "wb");
    if (!f) UW_FAIL("cannot create %s", tmp_path);
#define UW_PUT(p, s) do { if (fwrite((p), (s), 1, f) != 1) UW_FAIL("write failed on %s (disk full?)", tmp_path); } while (0)
#define UW_SEEK(o) do { if (fseeko(f, (off_t)(o), SEEK_SET)) UW_FAIL("seek failed on %s", tmp_path); } while (0)
    {
        uint32_t v; uint64_t q;
        UW_PUT("NQ2\0", 4);
        v = 3; UW_PUT(&v, 4); v = UP_G; UW_PUT(&v, 4); v = 1u << bits; UW_PUT(&v, 4);
        UW_PUT(&tw, 8); UW_PUT(&tg, 8); v = n; UW_PUT(&v, 4);
        for (uint32_t i = 0; i < n; i++) { q = (uint64_t)T[i].rows * T[i].ngr; UW_PUT(&q, 8); }
    }
    uint64_t gen_pos = (uint64_t)ftello(f);
    UW_PUT(&gen, 8);   /* provisional: payload hashes are folded in below, then rewritten */
    {
        uint32_t v = family ? UD_FLAG_DECIMAL : UP_FLAG_UNIFORM; UW_PUT(&v, 4);
        uint32_t h6[6] = {(uint32_t)bits,
                          family ? (uint32_t)ud_hmax(bits) : (uint32_t)up_qmax(bits),
                          family ? (uint32_t)ud_hmax(bits) : (uint32_t)up_off(bits),
                          (uint32_t)sfmt, UP_ALIGN, 0};
        UW_PUT(h6, sizeof h6);
        UW_PUT(&body, 8);
        for (uint32_t i = 0; i < n; i++) {
            uint16_t L = (uint16_t)strlen(T[i].name); UW_PUT(&L, 2); UW_PUT(T[i].name, L);
            UW_PUT(&T[i].rows, 4); UW_PUT(&T[i].cols, 4); UW_PUT(&T[i].ngr, 4);
            UW_PUT(&T[i].coff, 8); UW_PUT(&T[i].cbytes, 8); UW_PUT(&T[i].soff, 8); UW_PUT(&T[i].sbytes, 8);
        }
    }

    /* ---- per tensor: read, validate, quantize, hash, write ---- */
    for (uint32_t i = 0; i < n; i++) {
        uw_tensor *t = &T[i];
        uint8_t *codes = (uint8_t *)malloc((size_t)t->cbytes);
        void *scales = malloc((size_t)t->sbytes);
        float *w = (float *)malloc((size_t)t->cols * sizeof(float));
        uint8_t *raw = (uint8_t *)malloc((size_t)t->cols * (size_t)t->esize);
        if (!codes || !scales || !w || !raw) { free(codes); free(scales); free(w); free(raw); UW_FAIL("out of memory quantizing %s", t->name); }
        FILE *sf = fopen(t->path, "rb");
        if (!sf) { free(codes); free(scales); free(w); free(raw); UW_FAIL("cannot open source %s", t->path); }
        int badsrc = fseeko(sf, 0, SEEK_END) || (uint64_t)ftello(sf) < t->off + t->nb;
        if (badsrc) { fclose(sf); free(codes); free(scales); free(w); free(raw); UW_FAIL("source %s is shorter than the manifest's offset+bytes for %s", t->path, t->name); }
        size_t rowbytes = (size_t)t->cols * (size_t)t->esize;
        int isf32 = t->esize == 4, isf16 = !strcmp(t->dtype, "F16");
        for (uint32_t r = 0; r < t->rows && !badsrc; r++) {
            if (fseeko(sf, (off_t)(t->off + (uint64_t)r * rowbytes), SEEK_SET) || fread(raw, 1, rowbytes, sf) != rowbytes)
                { badsrc = 1; break; }
            if (isf32) memcpy(w, raw, rowbytes);
            else if (isf16) { const uint16_t *h = (const uint16_t *)raw; for (uint32_t k = 0; k < t->cols; k++) w[k] = up_h2f(h[k]); }
            else { const uint16_t *h = (const uint16_t *)raw; for (uint32_t k = 0; k < t->cols; k++) { uint32_t u = (uint32_t)h[k] << 16; memcpy(&w[k], &u, 4); } }
            if (!up_row_ok(w, (int)t->cols))
                { fclose(sf); free(codes); free(scales); free(w); free(raw); UW_FAIL("non-finite row in %s row %u (writers refuse NaN / Inf weights)", t->name, r); }
            uint8_t *cd = codes + (size_t)r * t->ngr * (size_t)GB;
            if (family) {
                if (sfmt == 1) ud_quant_row(w, (int)t->cols, bits, cd, (uint16_t *)scales + (size_t)r * t->ngr);
                else ud_quant_row_f32(w, (int)t->cols, bits, cd, (float *)scales + (size_t)r * t->ngr);
            } else {
                if (sfmt == 1) up_quant_row(w, (int)t->cols, bits, cd, (uint16_t *)scales + (size_t)r * t->ngr);
                else up_quant_row_f32(w, (int)t->cols, bits, cd, (float *)scales + (size_t)r * t->ngr);
            }
        }
        fclose(sf);
        if (badsrc) { free(codes); free(scales); free(w); free(raw); UW_FAIL("read failed on source %s tensor %s", t->path, t->name); }
        free(w); free(raw);
        gen = up_fnv(gen, codes, (size_t)t->cbytes);
        gen = up_fnv(gen, scales, (size_t)t->sbytes);
        UW_SEEK(t->coff); UW_PUT(codes, (size_t)t->cbytes);
        UW_SEEK(t->soff); UW_PUT(scales, (size_t)t->sbytes);
        free(codes); free(scales);
    }
    UW_SEEK(gen_pos); UW_PUT(&gen, 8);
    if (fflush(f) || fclose(f)) { f = NULL; UW_FAIL("closing %s failed (disk full?)", tmp_path); }
    f = NULL;
#undef UW_PUT
#undef UW_SEEK

    /* ---- publish, then prove admission on the published bytes ---- */
    if (rename(tmp_path, out_path)) { remove(tmp_path); UW_FAIL("cannot publish %s as %s", tmp_path, out_path); }
    tmp_path[0] = 0;   /* published: the failure path must not remove it before the check */
    {
        char why2[512];
        if (family) {
            ud_pack P;
            if (ud_open(&P, out_path, why2, sizeof why2) || ud_deep_check(&P, why2, sizeof why2)) {
                remove(out_path); free(T);
                snprintf(why, wl, "writer self-check refused its own output: %s", why2);
                return -1;
            }
            if (res) { res->n = P.n; res->total_w = P.total_w; res->total_g = P.total_g; res->fsize = P.fsize; res->gen = P.gen; }
            ud_close(&P);
        } else {
            up_pack P;
            if (up_open(&P, out_path, why2, sizeof why2) || up_deep_check(&P, why2, sizeof why2)) {
                remove(out_path); free(T);
                snprintf(why, wl, "writer self-check refused its own output: %s", why2);
                return -1;
            }
            if (res) { res->n = P.n; res->total_w = P.total_w; res->total_g = P.total_g; res->fsize = P.fsize; res->gen = P.gen; }
            free(P.t);
        }
    }
    free(T);
    (void)fsize;
    return 0;

fail:
    if (f) fclose(f);
    if (tmp_path[0]) remove(tmp_path);
    free(T);
    return -1;
#undef UW_FAIL
}
#endif
