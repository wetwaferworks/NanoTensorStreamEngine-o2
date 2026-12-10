/* u_dec.h - UDEC: JD's decimal pack family (UDEC8 / UDEC12 / UDEC16) inside the .nq2 container
 * (design session 2026-12-07; full specification: research/docs/UDEC-FORMAT.md).
 *
 * The number: a signed decimal value written the way a person writes it: an integer part and
 * decimal places, every step an exact decimal step.
 *   UDEC8 : +-D.F    one integer digit, one decimal place,  steps of 0.1,  tenths count
 *           t in [-99, +99], 199 values, one byte per code.
 *   UDEC12: +-D.DD   one integer digit, two decimal places, steps of 0.01, hundredths count
 *           h in [-999, +999], 1999 values, 12-bit codes.
 *   UDEC16: +-DD.DD  two integer digits, two decimal places, steps of 0.01, hundredths count
 *           h in [-9999, +9999], 19999 values, 16-bit codes (a plain uint16 stream).
 * The fraction counts .01..09 in JD's notation and .10 rolls over: the fraction resets and the
 * digit counts up (or borrows, counting down). Odometer arithmetic.
 *
 * Why: 0.1 and 0.01 are exact here. A binary float approximates 0.1 and its step size grows with
 * magnitude (fp8 e4m3 steps by 0.5 at 8.0); a UDEC value steps by exactly its decimal step
 * everywhere in its range. The trade is range: no tiny end, no huge end, and the decimal digits
 * use fewer codes than the field holds (199 of 256, 1999 of 4096, 19999 of 65536), so at equal
 * bit width an integer format carries more levels (about 1.28x / 2.05x / 3.28x). What the
 * unused codes buy is exact decimal steps, and (see the DTC note below) digit factoring.
 *
 * Encoding note (the one compromise, flagged to JD 2026-12-07): a signed digit -9..+9 is 19
 * states and a nibble holds 16, so the digits cannot sit in literal BCD nibbles with the sign
 * on the digit. The stored code is instead the signed count (t or h) in offset binary:
 * code = count + hmax, range 0..2*hmax; the zero code is hmax. The digit and fraction views
 * below recover JD's digits exactly.
 *
 * Grouped quantization mirrors u_pack.h: per group of UP_G (128) weights along a row, one
 * binary16 scale sd = max|w| / vmax (vmax = 9.9 / 9.99 / 99.99), stored RNE; a group whose
 * scale underflows to f16 zero is stored with scale 0 and every code = the zero code.
 *   code_k = rint((w_k / sd) * step) clamped to [-hmax, +hmax], step = 10 (UDEC8) or 100.
 *   decode w'_k = (code_k - hmax) / step * sd.
 * Byte packing within a group (16 * bits bytes: 128 / 192 / 256):
 *   UDEC8 : byte k = code k.
 *   UDEC12: little-endian 12-bit stream, code k at bits 12k..12k+11 (the u_pack.h U6 style).
 *   UDEC16: uint16 little-endian stream, code k in bytes 2k..2k+1.
 * A short last group's missing weights are padded with the zero code.
 *
 * Container: .nq2 version 3, block 128, flags 32 (the UDEC family; the uniform reader requires
 * flags 8 and the plus-one reader flags 16, and both refuse these files). The header layout is
 * the uniform family's, field for field: after the common prefix (magic, version, block,
 * entries = 1 << bits, totals, tensor count, per-tensor group counts, generation, flags) come
 * six u32 slots: bits, qmax slot = hmax, offset slot = hmax, scale format 1, alignment 256,
 * reserved 0; then the body offset and the tensor table (name, rows, cols, groups, code
 * offset/bytes, scale offset/bytes). Generation chain: FNV-1a from UP_FNV0 over the tag "NQ2D",
 * bits, tensor count, then per tensor (name, rows, cols), then per tensor its codes and scales.
 *
 * DTC: a UDEC code is a count of decimal digits, h = sum over places of digit * place, so Split
 * Dense Tensor Compute (Split DTC, u_dtc_dec.c) factors the table by digit place: 2 / 3 / 4
 * tables of 10 entries per activation (20 / 30 / 40 entries) instead of one table of
 * 199 / 1999 / 19999.
 * Direction by JD. Implementation by Elfie (Muse Wonder). */
#ifndef U_DEC_H
#define U_DEC_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "u_pack.h"   /* UP_G, UP_ALIGN, UP_FNV0, up_f2h, up_h2f, up_fnv */

#define UD_FLAG_DECIMAL 32u

/* ---- the number, per width ---- */
static inline int ud_hmax(int bits) { return bits == 8 ? 99 : bits == 12 ? 999 : bits == 16 ? 9999 : -1; }
static inline int ud_step(int bits) { return bits == 8 ? 10 : (bits == 12 || bits == 16) ? 100 : -1; }
static inline float ud_vmax(int bits) { return bits == 8 ? 9.9f : bits == 12 ? 9.99f : bits == 16 ? 99.99f : 0.f; }
static inline int ud_gbytes(int bits) { return 16 * bits; }   /* 128 / 192 / 256, the U-series formula */
static inline int ud_nplaces(int bits) { return bits == 8 ? 2 : bits == 12 ? 3 : bits == 16 ? 4 : 0; }

/* ---- UDEC8: the decimal byte ---- */
#define UDEC_TMAX 99
static inline int udec_clamp_t(int t) { return t > UDEC_TMAX ? UDEC_TMAX : (t < -UDEC_TMAX ? -UDEC_TMAX : t); }
/* value <-> byte */
static inline uint8_t udec_encode(float v) { if (!(v >= -9.9f)) v = -9.9f; if (v > 9.9f) v = 9.9f; return (uint8_t)(udec_clamp_t((int)rintf(v * 10.f)) + UDEC_TMAX); }   /* clamp in the float domain first: the cast of an out-of-range or non-finite rintf result would be UB */
static inline float   udec_decode(uint8_t c) { return ((int)c - UDEC_TMAX) / 10.f; }
/* digit views: sign of the value, digit 0..9, fraction 0..9 */
static inline int udec_sign(uint8_t c)  { return (int)c - UDEC_TMAX < 0 ? -1 : 1; }
static inline int udec_digit(uint8_t c) { int t = (int)c - UDEC_TMAX; return (t < 0 ? -t : t) / 10; }
static inline int udec_frac(uint8_t c)  { int t = (int)c - UDEC_TMAX; return (t < 0 ? -t : t) % 10; }
/* odometer add: add a tenths count, saturating at +-9.9. The .10 rollover is
 * inherent: t is the tenths count, so 0.9 + 0.1 lands on t = 10 = 1.0. */
static inline uint8_t udec_add_t(uint8_t c, int dt) { long long t = (long long)((int)c - UDEC_TMAX) + dt; if (t > UDEC_TMAX) t = UDEC_TMAX; if (t < -UDEC_TMAX) t = -UDEC_TMAX; return (uint8_t)((int)t + UDEC_TMAX); }   /* widened: a dt near INT_MAX would overflow int before the clamp */
/* Quantize one row into UDEC bytes (one per weight) + one binary16 scale per
 * group of UP_G, mirroring up_quant_row's structure. */
static inline void udec_quant_row(const float *w, int cols, uint8_t *codes, uint16_t *scales) {
    int NG = (cols + UP_G - 1) / UP_G;
    for (int gi = 0; gi < NG; gi++) {
        const float *s0 = w + (size_t)gi * UP_G; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G; float m = 0.f;
        for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
        float s = m > 0.f ? m / 9.9f : 1.f; uint16_t h = up_f2h(s); float sd = up_h2f(h);
        int zs = !(sd > 0.f);
        scales[gi] = zs ? (uint16_t)0 : h;
        uint8_t *gp = codes + (size_t)gi * UP_G;
        for (int k = 0; k < UP_G; k++) {
            int t = 0;
            if (k < n && !zs) t = udec_clamp_t((int)rintf((s0[k] / sd) * 10.f));
            gp[k] = (uint8_t)(t + UDEC_TMAX);
        }
    }
}
static inline void udec_decode_row(const uint8_t *codes, const uint16_t *scales, int cols, float *out) {
    int NG = (cols + UP_G - 1) / UP_G;
    for (int gi = 0; gi < NG; gi++) {
        float sd = scales[gi] ? up_h2f(scales[gi]) : 0.f;
        float gm = sd / 10.f;   /* the step folds into the group multiplier: one divide per group, not per weight */
        const uint8_t *gp = codes + (size_t)gi * UP_G;
        int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G;
        for (int k = 0; k < n; k++) out[(size_t)gi * UP_G + k] = ((int)gp[k] - UDEC_TMAX) * gm;
    }
}

/* ---- UDEC12 ---- */
#define UDEC12_HMAX 999
static inline int udec12_clamp_h(int h) { return h > UDEC12_HMAX ? UDEC12_HMAX : (h < -UDEC12_HMAX ? -UDEC12_HMAX : h); }
static inline int udec12_digit(int h) { return (h < 0 ? -h : h) / 100; }
static inline int udec12_frac(int h)  { return (h < 0 ? -h : h) % 100; }
static inline void udec12_put(uint8_t *gp, int k, unsigned c) { int bit = 12 * k, by = bit >> 3, sh = bit & 7; gp[by] |= (uint8_t)(c << sh); gp[by + 1] |= (uint8_t)(c >> (8 - sh)); if (sh > 4) gp[by + 2] |= (uint8_t)(c >> (16 - sh)); }
static inline unsigned udec12_get(const uint8_t *gp, int k) { int bit = 12 * k, by = bit >> 3, sh = bit & 7; unsigned v = gp[by] >> sh; v |= (unsigned)gp[by + 1] << (8 - sh); if (sh > 4) v |= (unsigned)gp[by + 2] << (16 - sh); return v & 4095u; }
static inline void udec12_quant_row(const float *w, int cols, uint8_t *codes, uint16_t *scales) {
    int NG = (cols + UP_G - 1) / UP_G;
    memset(codes, 0, (size_t)NG * 192);
    for (int gi = 0; gi < NG; gi++) {
        const float *s0 = w + (size_t)gi * UP_G; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G; float m = 0.f;
        for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
        float s = m > 0.f ? m / 9.99f : 1.f; uint16_t h16 = up_f2h(s); float sd = up_h2f(h16);
        int zs = !(sd > 0.f);
        scales[gi] = zs ? (uint16_t)0 : h16;
        uint8_t *gp = codes + (size_t)gi * 192;
        for (int k = 0; k < UP_G; k++) {
            int hv = 0;
            if (k < n && !zs) hv = udec12_clamp_h((int)rintf((s0[k] / sd) * 100.f));
            udec12_put(gp, k, (unsigned)(hv + UDEC12_HMAX));
        }
    }
}
static inline void udec12_decode_row(const uint8_t *codes, const uint16_t *scales, int cols, float *out) {
    int NG = (cols + UP_G - 1) / UP_G;
    for (int gi = 0; gi < NG; gi++) {
        float sd = scales[gi] ? up_h2f(scales[gi]) : 0.f;
        float gm = sd / 100.f;   /* the step folds into the group multiplier: one divide per group, not per weight */
        const uint8_t *gp = codes + (size_t)gi * 192;
        int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G;
        for (int k = 0; k < n; k++) out[(size_t)gi * UP_G + k] = ((int)udec12_get(gp, k) - UDEC12_HMAX) * gm;
    }
}

/* ---- UDEC16 ---- */
#define UDEC16_HMAX 9999
static inline int udec16_clamp_h(int h) { return h > UDEC16_HMAX ? UDEC16_HMAX : (h < -UDEC16_HMAX ? -UDEC16_HMAX : h); }
static inline int udec16_digit(int h) { return (h < 0 ? -h : h) / 100; }        /* the two integer digits, 0..99 */
static inline int udec16_frac(int h)  { return (h < 0 ? -h : h) % 100; }        /* the two decimal digits, 0..99 */
static inline void udec16_put(uint8_t *gp, int k, unsigned c) { gp[2 * k] = (uint8_t)(c & 0xffu); gp[2 * k + 1] = (uint8_t)(c >> 8); }
static inline unsigned udec16_get(const uint8_t *gp, int k) { return (unsigned)gp[2 * k] | ((unsigned)gp[2 * k + 1] << 8); }
static inline void udec16_quant_row(const float *w, int cols, uint8_t *codes, uint16_t *scales) {
    int NG = (cols + UP_G - 1) / UP_G;
    for (int gi = 0; gi < NG; gi++) {
        const float *s0 = w + (size_t)gi * UP_G; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G; float m = 0.f;
        for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
        float s = m > 0.f ? m / 99.99f : 1.f; uint16_t h16 = up_f2h(s); float sd = up_h2f(h16);
        int zs = !(sd > 0.f);
        scales[gi] = zs ? (uint16_t)0 : h16;
        uint8_t *gp = codes + (size_t)gi * 256;
        for (int k = 0; k < UP_G; k++) {
            int hv = 0;
            if (k < n && !zs) hv = udec16_clamp_h((int)rintf((s0[k] / sd) * 100.f));
            udec16_put(gp, k, (unsigned)(hv + UDEC16_HMAX));
        }
    }
}
static inline void udec16_decode_row(const uint8_t *codes, const uint16_t *scales, int cols, float *out) {
    int NG = (cols + UP_G - 1) / UP_G;
    for (int gi = 0; gi < NG; gi++) {
        float sd = scales[gi] ? up_h2f(scales[gi]) : 0.f;
        float gm = sd / 100.f;   /* the step folds into the group multiplier: one divide per group, not per weight */
        const uint8_t *gp = codes + (size_t)gi * 256;
        int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G;
        for (int k = 0; k < n; k++) out[(size_t)gi * UP_G + k] = ((int)udec16_get(gp, k) - UDEC16_HMAX) * gm;
    }
}

/* ---- width-generic row access ---- */
static inline void ud_put(int bits, uint8_t *gp, int k, unsigned c) {
    if (bits == 8) gp[k] = (uint8_t)c;
    else if (bits == 12) udec12_put(gp, k, c);
    else udec16_put(gp, k, c);
}
static inline unsigned ud_get(int bits, const uint8_t *gp, int k) {
    if (bits == 8) return gp[k];
    if (bits == 12) return udec12_get(gp, k);
    return udec16_get(gp, k);
}
static inline void ud_quant_row(const float *w, int cols, int bits, uint8_t *codes, uint16_t *scales) {
    if (bits == 8) udec_quant_row(w, cols, codes, scales);
    else if (bits == 12) udec12_quant_row(w, cols, codes, scales);
    else udec16_quant_row(w, cols, codes, scales);
}
static inline void ud_decode_row(const uint8_t *codes, const uint16_t *scales, int cols, int bits, float *out) {
    if (bits == 8) udec_decode_row(codes, scales, cols, out);
    else if (bits == 12) udec12_decode_row(codes, scales, cols, out);
    else udec16_decode_row(codes, scales, cols, out);
}
/* 1 if every value in the row is finite (writers refuse NaN / Inf weights) */
static inline int ud_row_ok(const float *w, int cols) { for (int k = 0; k < cols; k++) if (!isfinite(w[k])) return 0; return 1; }

/* ---- container reader ---- */
typedef struct { char name[160]; uint32_t rows, cols, ngr; uint64_t coff, cbytes, soff, sbytes; } ud_tensor;
typedef struct { int bits, hmax; uint32_t n; uint64_t gen, total_w, total_g, body, fsize; ud_tensor *t; char path[1024]; } ud_pack;
static inline uint64_t ud_al(uint64_t x) { return (x + UP_ALIGN - 1) / UP_ALIGN * UP_ALIGN; }
static inline uint64_t ud_gen_prefix(int bits, uint32_t n, const ud_tensor *T) {
    uint64_t g = up_fnv(UP_FNV0, "NQ2D", 4); uint32_t bb = (uint32_t)bits;
    g = up_fnv(g, &bb, 4); g = up_fnv(g, &n, 4);
    for (uint32_t i = 0; i < n; i++) { g = up_fnv(g, T[i].name, strlen(T[i].name)); g = up_fnv(g, &T[i].rows, 4); g = up_fnv(g, &T[i].cols, 4); }
    return g;
}
static inline uint64_t ud_hdr_size(uint32_t n, const ud_tensor *T) {
    uint64_t h = 4 + 4 * 3 + 8 * 2 + 4 + 8ull * n + 8 + 4 + 4 * 6 + 8;
    for (uint32_t i = 0; i < n; i++) h += 2 + strlen(T[i].name) + 4 * 3 + 8 * 4;
    return h;
}
#ifdef _WIN32
#define ud_seek _fseeki64
#define ud_tell _ftelli64
#else
#define ud_seek fseeko
#define ud_tell ftello
#endif
static inline void ud_close(ud_pack *P) { free(P->t); P->t = NULL; }
/* Open and validate a UDEC pack's header and tensor table. 0 on success, -1 with a plain-words reason. */
static inline int ud_open(ud_pack *P, const char *path, char *why, size_t wl) {
    memset(P, 0, sizeof *P); snprintf(P->path, sizeof P->path, "%s", path);
    FILE *f = fopen(path, "rb"); if (!f) { snprintf(why, wl, "cannot open %s", path); return -1; }
    ud_seek(f, 0, SEEK_END); P->fsize = (uint64_t)ud_tell(f); ud_seek(f, 0, SEEK_SET);
    char mg[4]; uint32_t ver, blk, ent, n, flags, bits, qmax, off, sfmt, aln, rsv; uint64_t tw, tg; uint64_t *gc = NULL;
#define UD_RD(p, s) if (fread(p, s, 1, f) != 1) { fclose(f); free(gc); ud_close(P); snprintf(why, wl, "%s: header truncated", path); return -1; }
#define UD_BAD(...) do { snprintf(why, wl, __VA_ARGS__); fclose(f); ud_close(P); return -1; } while (0)
    UD_RD(mg, 4); if (memcmp(mg, "NQ2\0", 4)) UD_BAD("%s: not an NQ2 stream", path);
    UD_RD(&ver, 4); UD_RD(&blk, 4); UD_RD(&ent, 4); UD_RD(&tw, 8); UD_RD(&tg, 8); UD_RD(&n, 4);
    if (ver != 3 || blk != UP_G) UD_BAD("%s: need version 3, block 128 (got %u, %u)", path, ver, blk);
    if (n == 0 || n > 100000) UD_BAD("%s: tensor count %u out of range", path, n);
    if ((uint64_t)n * 8 > P->fsize) UD_BAD("%s: tensor count %u larger than the file", path, n);
    P->n = n; P->total_w = tw; P->total_g = tg; P->t = (ud_tensor *)calloc(n, sizeof(ud_tensor));
    gc = (uint64_t *)calloc(n, 8); if (!P->t || !gc) { free(gc); gc = NULL; UD_BAD("%s: out of memory", path); }
    for (uint32_t i = 0; i < n; i++) if (fread(&gc[i], 8, 1, f) != 1) { free(gc); UD_BAD("%s: header truncated", path); }
    UD_RD(&P->gen, 8); UD_RD(&flags, 4);
    if (flags != UD_FLAG_DECIMAL) { free(gc); UD_BAD("%s: flags %u, not a UDEC family (flag 32) pack", path, flags); }
    UD_RD(&bits, 4); UD_RD(&qmax, 4); UD_RD(&off, 4); UD_RD(&sfmt, 4); UD_RD(&aln, 4); UD_RD(&rsv, 4); UD_RD(&P->body, 8);
    if (!(bits == 8 || bits == 12 || bits == 16)) { free(gc); UD_BAD("%s: UDEC bits %u, not 8, 12 or 16", path, bits); }
    if ((int)qmax != ud_hmax((int)bits) || off != qmax || sfmt != 1 || aln != UP_ALIGN || rsv != 0 || ent != (1u << bits))
        { free(gc); UD_BAD("%s: inconsistent UDEC header", path); }
    P->bits = (int)bits; P->hmax = (int)qmax;
    uint64_t sw = 0, sg = 0;
    for (uint32_t i = 0; i < n; i++) {
        ud_tensor *T = &P->t[i]; uint16_t L; if (fread(&L, 2, 1, f) != 1) { free(gc); UD_BAD("%s: header truncated", path); }
        if (L == 0 || L >= sizeof T->name) { free(gc); UD_BAD("%s: tensor %u name length %u out of range", path, i, L); }
        if (fread(T->name, L, 1, f) != 1) { free(gc); UD_BAD("%s: header truncated", path); } T->name[L] = 0;
        if (strlen(T->name) != L) { free(gc); UD_BAD("%s: tensor %u name holds a zero byte", path, i); }
        if (fread(&T->rows, 4, 1, f) != 1 || fread(&T->cols, 4, 1, f) != 1 || fread(&T->ngr, 4, 1, f) != 1 || fread(&T->coff, 8, 1, f) != 1 || fread(&T->cbytes, 8, 1, f) != 1 || fread(&T->soff, 8, 1, f) != 1 || fread(&T->sbytes, 8, 1, f) != 1)
            { free(gc); UD_BAD("%s: header truncated", path); }
        if (T->rows == 0 || T->cols == 0 || T->ngr != (T->cols + UP_G - 1) / UP_G) { free(gc); UD_BAD("%s: %s has a bad shape or group count", path, T->name); }
        if ((uint64_t)T->rows * T->ngr != gc[i]) { free(gc); UD_BAD("%s: %s group count disagrees with the group table", path, T->name); }
        if (T->cbytes != (uint64_t)T->rows * T->ngr * (uint64_t)ud_gbytes((int)bits) || T->sbytes != (uint64_t)T->rows * T->ngr * 2) { free(gc); UD_BAD("%s: %s byte counts do not match its shape", path, T->name); }
        if (T->coff % UP_ALIGN || T->soff % UP_ALIGN) { free(gc); UD_BAD("%s: %s offset not 256-byte aligned", path, T->name); }
        if (T->coff < P->body || T->cbytes > (uint64_t)-1 - T->coff || T->soff < T->coff + T->cbytes || T->sbytes > (uint64_t)-1 - T->soff || T->soff + T->sbytes > P->fsize) { free(gc); UD_BAD("%s: %s data lies outside the body or past the end of the file", path, T->name); }
        if (i > 0 && T->coff < P->t[i - 1].soff + P->t[i - 1].sbytes) { free(gc); UD_BAD("%s: %s overlaps the previous tensor", path, T->name); }
        for (uint32_t k = 0; k < i; k++) if (!strcmp(P->t[k].name, T->name)) { free(gc); UD_BAD("%s: tensor name %s appears twice", path, T->name); }
        { uint64_t term = (uint64_t)T->rows * T->cols;
          if (term > (uint64_t)-1 - sw || gc[i] > (uint64_t)-1 - sg) { free(gc); UD_BAD("%s: header totals overflow 64 bits", path); }
          sw += term; sg += gc[i]; }
    }
    free(gc);
    if (P->t[n - 1].soff + P->t[n - 1].sbytes != P->fsize) UD_BAD("%s: file size %llu does not end at the last tensor (%llu): truncated or trailing bytes", path, (unsigned long long)P->fsize, (unsigned long long)(P->t[n - 1].soff + P->t[n - 1].sbytes));
    if (sw != tw || sg != tg) UD_BAD("%s: total weight or group count disagrees with the tensor table", path);
    if ((uint64_t)ud_tell(f) != ud_hdr_size(n, P->t) || P->body != ud_al(ud_hdr_size(n, P->t))) UD_BAD("%s: header size or body offset is wrong", path);
#undef UD_RD
#undef UD_BAD
    fclose(f); return 0;
}
static inline const ud_tensor *ud_find(const ud_pack *P, const char *name) { for (uint32_t i = 0; i < P->n; i++) if (!strcmp(P->t[i].name, name)) return &P->t[i]; return NULL; }
/* read one tensor's codes and scales (caller frees) */
static inline int ud_read_tensor(const ud_pack *P, const ud_tensor *T, uint8_t **codes, uint16_t **scales) {
    *codes = NULL; *scales = NULL;
    if ((uint64_t)(size_t)T->cbytes != T->cbytes || (uint64_t)(size_t)T->sbytes != T->sbytes) return -1;   /* 32-bit size_t guard */
    uint8_t *cd = (uint8_t *)malloc((size_t)T->cbytes); uint16_t *sc = (uint16_t *)malloc((size_t)T->sbytes);
    if (!cd || !sc) { free(cd); free(sc); return -1; }
    FILE *f = fopen(P->path, "rb"); if (!f) { free(cd); free(sc); return -1; }
    int bad = ud_seek(f, (long long)T->coff, SEEK_SET) || fread(cd, 1, (size_t)T->cbytes, f) != (size_t)T->cbytes || ud_seek(f, (long long)T->soff, SEEK_SET) || fread(sc, 1, (size_t)T->sbytes, f) != (size_t)T->sbytes;
    fclose(f);
    if (bad) { free(cd); free(sc); return -1; }
    *codes = cd; *scales = sc; return 0;
}
/* Deep check of one tensor's payload: scales finite and non-negative; every code in
 * [0, 2*hmax]; padding and zero-scale groups all zero code. 0 or -1 with a reason. */
static inline int ud_check_tensor(int bits, const ud_tensor *T, const uint8_t *codes, const uint16_t *sc, char *why, size_t wl) {
    int hmax = ud_hmax(bits), GB = ud_gbytes(bits);
    if (hmax < 0 || T->ngr != (T->cols + UP_G - 1) / UP_G || T->cbytes != (uint64_t)T->rows * T->ngr * (uint64_t)GB || T->sbytes != (uint64_t)T->rows * T->ngr * 2)
        { snprintf(why, wl, "%s: byte counts do not match its shape", T->name); return -1; }
    for (uint64_t g = 0; g < (uint64_t)T->rows * T->ngr; g++) {
        uint16_t h = sc[g]; int gi = (int)(g % T->ngr); int n = gi * UP_G + UP_G <= (int)T->cols ? UP_G : (int)T->cols - gi * UP_G;
        if ((h & 0x7c00u) == 0x7c00u) { snprintf(why, wl, "%s group %llu: scale is not finite", T->name, (unsigned long long)g); return -1; }
        if (h & 0x8000u) { snprintf(why, wl, "%s group %llu: negative scale", T->name, (unsigned long long)g); return -1; }
        const uint8_t *gp = codes + g * (uint64_t)GB;
        for (int k = 0; k < UP_G; k++) { unsigned c = ud_get(bits, gp, k);
            if (c > (unsigned)(2 * hmax)) { snprintf(why, wl, "%s group %llu weight %d: code %u outside the UDEC%d range 0..%d", T->name, (unsigned long long)g, k, c, bits, 2 * hmax); return -1; }
            if ((k >= n || h == 0) && c != (unsigned)hmax) { snprintf(why, wl, "%s group %llu weight %d: padding or zero-scale group without the zero code", T->name, (unsigned long long)g, k); return -1; } }
    }
    return 0;
}
/* Deep check of the whole pack: every payload as above, and the generation hash recomputed over
 * the header parameters, tensor table, codes and scales. */
static inline int ud_deep_check(const ud_pack *P, char *why, size_t wl) {
    uint64_t g = ud_gen_prefix(P->bits, P->n, P->t);
    for (uint32_t i = 0; i < P->n; i++) {
        uint8_t *cd; uint16_t *sc; if (ud_read_tensor(P, &P->t[i], &cd, &sc)) { snprintf(why, wl, "%s: read failed", P->t[i].name); return -1; }
        if (ud_check_tensor(P->bits, &P->t[i], cd, sc, why, wl)) { free(cd); free(sc); return -1; }
        g = up_fnv(g, cd, (size_t)P->t[i].cbytes); g = up_fnv(g, sc, (size_t)P->t[i].sbytes); free(cd); free(sc);
    }
    if (g != P->gen) { snprintf(why, wl, "generation hash mismatch: header %016llx, content %016llx (the pack was changed after it was written)", (unsigned long long)P->gen, (unsigned long long)g); return -1; }
    return 0;
}
#endif
