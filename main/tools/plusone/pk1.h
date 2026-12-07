/* pk1.h - NTSE plus-one signed-correction packs (S5 = 4+1, S7 = 6+1, S9c = 8+1), their uniform
 * controls (U5, U7, U9), and the U4M / U6M midpoint grids, inside the .nq2 container. Pure C, no allocation in the numeric core.
 *
 * Plus-one weight (design handoff, sections 1-2; see docs/PLUS-ONE-FORMATS.md):
 *     value = scale x (base_level + sign x r)
 *   base levels: the symmetric midpoint grid of the design, N = 2^b levels at odd multiples of 1/N:
 *     L_j = (2j + 1 - N) / N,  j = 0..N-1   (4+1: +-1/16, 3/16, ..., 15/16)  base step D = 2/N
 *   r = (rnum/rden) x D, a pack-header parameter; the sweep uses 1/4, 3/8 and 1/2 of the base step.
 *   Every value is an integer number of units u = 1/(4N):  v(j, s) = 4(2j + 1 - N) + (s ? +R : -R),
 *   R = 8 rnum / rden (2, 3, 4 for the three ratios).  vmax = 4(N - 1) + R.
 *   scale: s = m / (vmax / 4N) in fp32 (m = group absmax), stored as IEEE binary16 (RNE), so the largest
 *   value of the shape lands on the group absmax, the same convention as the U series (s = m / qmax).
 *   decode: w' = (float)v x (float(scale) x 2^-log2(4N))   (the second factor is exact)
 *   rounding: every weight takes the representable decoded value nearest to it, searched over all
 *   base + sign combinations; ties go to the smaller |value|, then to the positive one. Values that two
 *   codes share (r = 1/2: (j,+) and (j+1,-)) are always written with the LOWER code number (canonical).
 *   group m == 0, or a scale that underflows to f16 zero: stored scale 0 and every code = the zero code.
 *   Logical code c = (j << 1) | s, s = 1 means +r.
 * Uniform control U<b> (b = 5, 7, 9): the U-series recipe extended to b bits, bit for bit the
 *   u_pack.h numerics: qmax = 2^(b-1)-1, s = m / qmax, q = rintf(w / float(scale)) clamped, code = q + 2^(b-1),
 *   m == 0 -> scale 1.0 and q = 0, scale underflow -> scale 0 and q = 0.
 * Midpoint grids U4M / U6M (kind PK_M = 8): the same 2^b midpoint levels as the plus-one base grid,
 *   with no correction bit and no zero level. bits = 4 or 6, base = bits, no ratio. Values are
 *   2*c + 1 - N in units of 1/N (every code is a level; code 0 is -(N-1)). Scale s = m / vtop.
 *
 * Byte-clean packing, blocks of 8 consecutive weights (no padding anywhere inside a group):
 *   S<b+1>: byte 0 = the 8 sign bits (bit t = weight t), then b bytes holding the 8 base codes as a
 *           little-endian bit stream (code t at bits b*t .. b*t+b-1). 5 / 7 / 9 bytes per block.
 *   U<b>:   b bytes, the 8 codes as a little-endian bit stream. 5 / 7 / 9 bytes per block.
 *   U4M / U6M: 4 / 6 bytes, the 8 codes as a little-endian bit stream. Every code is a level (code 0 is used).
 *   A 128-weight group is 16 blocks (16 x bits bytes). Short last groups are padded with the zero code.
 *
 * Container: .nq2 version 3, block 128, flags 16 (plus-one family; U-series readers require flags 8 and
 * refuse these files). See pk_open for the exact header.  Direction by JD. Co-implementation by Cortana,
 * built with Grok Bot by SpaceX. */
#ifndef PK1_H
#define PK1_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define PK_G 128
#define PK_FLAG_PLUSONE 16u
#define PK_ALIGN 256
#define PK_FNV0 1469598103934665603ull
enum { PK_S = 1, PK_U = 2, PK_M = 8 };   /* PK_M = U4M / U6M midpoint grids; 8 keeps clear of kinds reserved by other work */

typedef struct {
    int kind, base, bits, rnum, rden;   /* header parameters */
    char tag[4];
    int N, R, unit, vmax, qmax, nval, bbytes, gbytes, zcode, ncodes;
    float inv_unit;                     /* 2^-log2(unit), exact */
    float vtop;                         /* vmax / unit, exact */
    int val[512];                       /* code -> value in units */
    unsigned char canon[512];           /* 1 if the code is the canonical code of its value */
    int sv[512], sc[512];               /* sorted distinct values, their canonical codes */
} pk_fmt;

static inline uint64_t pk_fnv(uint64_t h, const void *p, size_t n) { const uint8_t *b = (const uint8_t *)p; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } return h; }

/* IEEE binary16 <-> fp32, identical to u_pack.h up_f2h / up_h2f */
static inline uint16_t pk_f2h(float f) {
    uint32_t x; memcpy(&x, &f, 4); uint32_t s = (x >> 16) & 0x8000u; int e = (int)((x >> 23) & 255) - 127 + 15; uint32_t m = x & 0x7fffffu;
    if (((x >> 23) & 255) == 255) return (uint16_t)(s | 0x7c00u | (m ? 0x200u : 0));
    if (e <= 0) { if (e < -10) return (uint16_t)s; m |= 0x800000u; int sh = 14 - e; uint32_t hm = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1); if (rem > half || (rem == half && (hm & 1))) hm++; return (uint16_t)(s | hm); }
    if (e >= 31) return (uint16_t)(s | 0x7bffu);   /* saturate overflow of a finite value; Inf/NaN inputs stay above */
    uint32_t hm = m >> 13, rem = m & 0x1fffu; uint32_t h = s | ((uint32_t)e << 10) | hm;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1))) h++;
    return (uint16_t)h;
}
static inline float pk_h2f(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u; float v;
    if (e == 0) v = ldexpf((float)m, -24); else if (e == 31) { uint32_t u = s | 0x7f800000u | (m << 13); memcpy(&v, &u, 4); return v; } else v = ldexpf((float)(m | 1024u), (int)e - 25);
    uint32_t u; memcpy(&u, &v, 4); u |= s; memcpy(&v, &u, 4); return v;
}

/* Build a format. Returns 0, or -1 with a reason when the combination is not part of the family. */
static inline int pk_fmt_init(pk_fmt *F, int kind, int base, int bits, int rnum, int rden, char *why, size_t wl) {
    memset(F, 0, sizeof *F); F->kind = kind; F->base = base; F->bits = bits; F->rnum = rnum; F->rden = rden;
    if (kind == PK_S) {
        if (!((base == 4 || base == 6 || base == 8) && bits == base + 1)) { snprintf(why, wl, "plus-one needs base 4, 6 or 8 and bits = base + 1 (got %d, %d)", base, bits); return -1; }
        if (!((rnum == 1 && rden == 4) || (rnum == 3 && rden == 8) || (rnum == 1 && rden == 2))) { snprintf(why, wl, "correction ratio %d/%d is not one of 1/4, 3/8, 1/2", rnum, rden); return -1; }
        F->N = 1 << base; F->R = 8 * rnum / rden; F->unit = 4 * F->N; F->vmax = 4 * (F->N - 1) + F->R; F->ncodes = 2 * F->N;
        memcpy(F->tag, base == 4 ? "S5\0\0" : base == 6 ? "S7\0\0" : "S9c\0", 4);
        for (int c = 0; c < F->ncodes; c++) { int j = c >> 1, s = c & 1; F->val[c] = 4 * (2 * j + 1 - F->N) + (s ? F->R : -F->R); }
    } else if (kind == PK_U) {
        if (!((bits == 5 || bits == 7 || bits == 9) && base == 0 && rnum == 0 && rden == 0)) { snprintf(why, wl, "uniform control needs bits 5, 7 or 9 and no ratio (got bits %d)", bits); return -1; }
        F->qmax = (1 << (bits - 1)) - 1; F->unit = 1; F->vmax = F->qmax; F->ncodes = 1 << bits;
        memcpy(F->tag, bits == 5 ? "U5\0\0" : bits == 7 ? "U7\0\0" : "U9\0\0", 4);
        for (int c = 0; c < F->ncodes; c++) F->val[c] = c - (1 << (bits - 1));   /* code 0 (-2^(b-1)) is never written */
    } else if (kind == PK_M) {   /* the U recipe on the midpoint grid, 2^b levels at odd multiples of half a step, no zero level */
        if (!((bits == 4 || bits == 6) && base == bits && rnum == 0 && rden == 0)) { snprintf(why, wl, "midpoint grid needs bits 4 or 6, base = bits and no ratio (got %d, %d, %d/%d)", base, bits, rnum, rden); return -1; }
        F->N = 1 << bits; F->unit = F->N; F->vmax = F->N - 1; F->ncodes = F->N;
        memcpy(F->tag, bits == 4 ? "U4M\0" : "U6M\0", 4);
        for (int c = 0; c < F->ncodes; c++) F->val[c] = 2 * c + 1 - F->N;   /* every code is a level; code 0 is -(N-1) */
    } else { snprintf(why, wl, "unknown kind %d", kind); return -1; }
    F->bbytes = bits; F->gbytes = 16 * bits;
    { int sh = 0; while ((1 << sh) < F->unit) sh++; F->inv_unit = ldexpf(1.f, -sh); }
    F->vtop = (float)F->vmax * F->inv_unit;
    /* canonical codes: the lowest code of each value; sorted distinct value list */
    int first = (kind == PK_U) ? 1 : 0;
    for (int c = first; c < F->ncodes; c++) { int dup = 0; for (int d = first; d < c; d++) if (F->val[d] == F->val[c]) { dup = 1; break; } F->canon[c] = (unsigned char)!dup; }
    int nv = 0; for (int c = first; c < F->ncodes; c++) if (F->canon[c]) { int v = F->val[c], i = nv++; while (i > 0 && F->sv[i - 1] > v) { F->sv[i] = F->sv[i - 1]; F->sc[i] = F->sc[i - 1]; i--; } F->sv[i] = v; F->sc[i] = c; }
    F->nval = nv;
    if (kind == PK_U) F->zcode = 1 << (bits - 1);
    else { int best = -1; for (int i = 0; i < nv; i++) { int a = abs(F->sv[i]); if (best < 0 || a < abs(F->sv[best]) || (a == abs(F->sv[best]) && F->sv[i] > F->sv[best])) best = i; } F->zcode = F->sc[best]; }
    return 0;
}
/* parse "S5:1/4", "S7:3/8", "S9c:1/2", "U5", "U7", "U9", "U4M", "U6M" */
static inline int pk_fmt_parse(pk_fmt *F, const char *s, char *why, size_t wl) {
    int rn = 0, rd = 0; const char *c = strchr(s, ':');
    if (c && sscanf(c + 1, "%d/%d", &rn, &rd) != 2) { snprintf(why, wl, "bad ratio in %s", s); return -1; }
    size_t L = c ? (size_t)(c - s) : strlen(s);
    if (L == 2 && !strncmp(s, "S5", 2)) return pk_fmt_init(F, PK_S, 4, 5, rn, rd, why, wl);
    if (L == 2 && !strncmp(s, "S7", 2)) return pk_fmt_init(F, PK_S, 6, 7, rn, rd, why, wl);
    if (L == 3 && !strncmp(s, "S9c", 3)) return pk_fmt_init(F, PK_S, 8, 9, rn, rd, why, wl);
    if (!c && L == 3 && !strncmp(s, "U4M", 3)) return pk_fmt_init(F, PK_M, 4, 4, 0, 0, why, wl);
    if (!c && L == 3 && !strncmp(s, "U6M", 3)) return pk_fmt_init(F, PK_M, 6, 6, 0, 0, why, wl);
    if (!c && L == 2 && s[0] == 'U') return pk_fmt_init(F, PK_U, 0, s[1] - '0', 0, 0, why, wl);
    snprintf(why, wl, "unknown format %s (want S5:r, S7:r, S9c:r with r 1/4, 3/8, 1/2; or U5, U7, U9, U4M, U6M)", s); return -1;
}
static inline void pk_fmt_name(const pk_fmt *F, char *o, size_t ol) {
    if (F->kind == PK_S) snprintf(o, ol, "%s:%d/%d", F->tag, F->rnum, F->rden); else snprintf(o, ol, "%s", F->tag);
}
/* file-name suffix: s5-r14, s7-r38, s9c-r12, u5, u4m */
static inline void pk_fmt_file(const pk_fmt *F, char *o, size_t ol) {
    char t[8]; int i = 0; for (; i < 4 && F->tag[i]; i++) t[i] = (char)(F->tag[i] | 0x20); t[i] = 0;
    if (F->kind == PK_S) snprintf(o, ol, "%s-r%d%d", t, F->rnum, F->rden); else snprintf(o, ol, "%s", t);
}

/* ---- block packing ---- */
typedef unsigned __int128 pk_u128;
static inline pk_u128 pk_ld(const uint8_t *p, int n) { pk_u128 v = 0; for (int i = n - 1; i >= 0; i--) v = (v << 8) | p[i]; return v; }
static inline void pk_st(uint8_t *p, int n, pk_u128 v) { for (int i = 0; i < n; i++) { p[i] = (uint8_t)v; v >>= 8; } }
/* write the 8 logical codes of one block */
static inline void pk_put_block(const pk_fmt *F, uint8_t *blk, const int *c8) {
    if (F->kind == PK_S) {
        uint8_t sg = 0; pk_u128 v = 0;
        for (int t = 7; t >= 0; t--) { sg = (uint8_t)((sg << 1) | (c8[t] & 1)); v = (v << F->base) | (pk_u128)(unsigned)(c8[t] >> 1); }
        blk[0] = sg; pk_st(blk + 1, F->base, v);
    } else { pk_u128 v = 0; for (int t = 7; t >= 0; t--) v = (v << F->bits) | (pk_u128)(unsigned)c8[t]; pk_st(blk, F->bits, v); }
}
/* read the 8 logical codes of one block; for S also the base codes and signs separately */
static inline void pk_get_block(const pk_fmt *F, const uint8_t *blk, int *c8) {
    if (F->kind == PK_S) {
        unsigned sg = blk[0]; pk_u128 v = pk_ld(blk + 1, F->base); unsigned mk = (1u << F->base) - 1;
        for (int t = 0; t < 8; t++) { c8[t] = (int)((((unsigned)v & mk) << 1) | ((sg >> t) & 1)); v >>= F->base; }
    } else { pk_u128 v = pk_ld(blk, F->bits); unsigned mk = (1u << F->bits) - 1; for (int t = 0; t < 8; t++) { c8[t] = (int)((unsigned)v & mk); v >>= F->bits; } }
}

/* ---- quantization ---- */
static inline int pk_row_ok(const float *w, int cols) { for (int k = 0; k < cols; k++) if (!isfinite(w[k])) return 0; return 1; }
/* nearest canonical code to w for decode step qf (S formats) */
static inline int pk_nearest(const pk_fmt *F, float w, float qf) {
    double x = (double)w / (double)qf; int lo = 0, hi = F->nval;           /* first index with sv > x */
    while (lo < hi) { int mid = (lo + hi) >> 1; if ((double)F->sv[mid] > x) hi = mid; else lo = mid + 1; }
    int a = lo - 2 < 0 ? 0 : lo - 2, b = lo + 1 >= F->nval ? F->nval - 1 : lo + 1, best = -1; double bd = 0;
    for (int i = a; i <= b; i++) {
        double d = fabs((double)w - (double)((float)F->sv[i] * qf));
        if (best < 0 || d < bd || (d == bd && (abs(F->sv[i]) < abs(F->sv[best]) || (abs(F->sv[i]) == abs(F->sv[best]) && F->sv[i] > F->sv[best])))) { best = i; bd = d; }
    }
    return F->sc[best];
}
/* Quantize one row (cols weights). codes: NG * gbytes, scales: NG halves. Returns the number of
 * groups stored with scale 0 (zero group or f16 underflow). The caller refuses non-finite rows. */
static inline int pk_quant_row(const pk_fmt *F, const float *w, int cols, uint8_t *codes, uint16_t *scales) {
    int NG = (cols + PK_G - 1) / PK_G, nz = 0, c[PK_G];
    for (int gi = 0; gi < NG; gi++) {
        const float *s0 = w + (size_t)gi * PK_G; int n = gi * PK_G + PK_G <= cols ? PK_G : cols - gi * PK_G; float m = 0.f;
        for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
        uint16_t h; float sd;
        if (F->kind == PK_U) { float s = m > 0.f ? m / (float)F->qmax : 1.f; h = pk_f2h(s); sd = pk_h2f(h); }
        else { float s = m > 0.f ? m / F->vtop : 0.f; h = pk_f2h(s); sd = pk_h2f(h); }
        int zs = !(sd > 0.f); if (zs) { h = 0; nz++; }
        scales[gi] = h;
        float qf = sd * F->inv_unit;
        for (int k = 0; k < PK_G; k++) {
            if (k >= n || zs) { c[k] = F->zcode; continue; }
            if (F->kind == PK_U) { float q = rintf(s0[k] / sd); if (q > F->qmax) q = (float)F->qmax; if (q < -F->qmax) q = (float)-F->qmax; c[k] = (int)q + (1 << (F->bits - 1)); }
            else c[k] = pk_nearest(F, s0[k], qf);
        }
        uint8_t *gp = codes + (size_t)gi * F->gbytes;
        for (int b = 0; b < 16; b++) pk_put_block(F, gp + b * F->bbytes, c + 8 * b);
    }
    return nz;
}
/* Decode one row: w'_k = (float)val[code] * (float(scale) * inv_unit) */
static inline void pk_decode_row(const pk_fmt *F, const uint8_t *codes, const uint16_t *scales, int cols, float *w) {
    int NG = (cols + PK_G - 1) / PK_G, c[8];
    for (int gi = 0; gi < NG; gi++) {
        float qf = pk_h2f(scales[gi]) * F->inv_unit; const uint8_t *gp = codes + (size_t)gi * F->gbytes; int n = gi * PK_G + PK_G <= cols ? PK_G : cols - gi * PK_G;
        for (int b = 0; b * 8 < n; b++) { pk_get_block(F, gp + b * F->bbytes, c); for (int t = 0; t < 8 && b * 8 + t < n; t++) w[(size_t)gi * PK_G + b * 8 + t] = (float)F->val[c[t]] * qf; }
    }
}

/* ---- container ---- */
typedef struct { char name[160]; uint32_t rows, cols, ngr; uint64_t coff, cbytes, soff, sbytes; } pk_tensor;
typedef struct { pk_fmt F; uint32_t n; uint64_t gen, total_w, total_g, body, fsize; pk_tensor *t; char path[1024]; } pk_pack;
static inline uint64_t pk_al(uint64_t x) { return (x + PK_ALIGN - 1) / PK_ALIGN * PK_ALIGN; }
static inline uint64_t pk_gen_prefix(const pk_fmt *F, uint32_t n, const pk_tensor *T) {
    uint64_t g = pk_fnv(PK_FNV0, "NQ2P", 4); uint32_t p[5] = {(uint32_t)F->kind, (uint32_t)F->base, (uint32_t)F->bits, (uint32_t)F->rnum, (uint32_t)F->rden};
    g = pk_fnv(g, F->tag, 4); g = pk_fnv(g, p, sizeof p); g = pk_fnv(g, &n, 4);
    for (uint32_t i = 0; i < n; i++) { g = pk_fnv(g, T[i].name, strlen(T[i].name)); g = pk_fnv(g, &T[i].rows, 4); g = pk_fnv(g, &T[i].cols, 4); }
    return g;
}
static inline uint64_t pk_hdr_size(uint32_t n, const pk_tensor *T) {
    uint64_t h = 4 + 4 * 3 + 8 * 2 + 4 + 8ull * n + 8 + 4 + 4 + 4 * 11 + 8;
    for (uint32_t i = 0; i < n; i++) h += 2 + strlen(T[i].name) + 4 * 3 + 8 * 4;
    return h;
}
#ifdef _WIN32
#define pk_seek _fseeki64
#define pk_tell _ftelli64
#else
#define pk_seek fseeko
#define pk_tell ftello
#endif
static inline void pk_close(pk_pack *P) { free(P->t); P->t = NULL; }
/* Open and validate a pack's header and tensor table. 0 on success, -1 with a plain-words reason. */
static inline int pk_open(pk_pack *P, const char *path, char *why, size_t wl) {
    memset(P, 0, sizeof *P); snprintf(P->path, sizeof P->path, "%s", path);
    FILE *f = fopen(path, "rb"); if (!f) { snprintf(why, wl, "cannot open %s", path); return -1; }
    pk_seek(f, 0, SEEK_END); P->fsize = (uint64_t)pk_tell(f); pk_seek(f, 0, SEEK_SET);
    char mg[4], tag[4]; uint32_t ver, blk, ent, n, flags, kind, base, bits, rnum, rden, bb, gb, sfmt, aln, zc, rsv; uint64_t tw, tg; uint64_t *gc = NULL;
#define PK_RD(p, s) if (fread(p, s, 1, f) != 1) { fclose(f); free(gc); gc = NULL; pk_close(P); snprintf(why, wl, "%s: header truncated", path); return -1; }
#define PK_BAD(...) do { snprintf(why, wl, __VA_ARGS__); fclose(f); pk_close(P); return -1; } while (0)   /* reason first: it may name a tensor */
    PK_RD(mg, 4); if (memcmp(mg, "NQ2\0", 4)) PK_BAD("%s: not an NQ2 stream", path);
    PK_RD(&ver, 4); PK_RD(&blk, 4); PK_RD(&ent, 4); PK_RD(&tw, 8); PK_RD(&tg, 8); PK_RD(&n, 4);
    if (ver != 3 || blk != PK_G) PK_BAD("%s: need version 3, block 128 (got %u, %u)", path, ver, blk);
    if (n == 0 || n > 100000) PK_BAD("%s: tensor count %u out of range", path, n);
    if ((uint64_t)n * 8 > P->fsize) PK_BAD("%s: tensor count %u larger than the file", path, n);
    P->n = n; P->total_w = tw; P->total_g = tg; P->t = (pk_tensor *)calloc(n, sizeof(pk_tensor));
    gc = (uint64_t *)calloc(n, 8); if (!P->t || !gc) { free(gc); gc = NULL; PK_BAD("%s: out of memory", path); }
    for (uint32_t i = 0; i < n; i++) if (fread(&gc[i], 8, 1, f) != 1) { free(gc); PK_BAD("%s: header truncated", path); }
    PK_RD(&P->gen, 8); PK_RD(&flags, 4);
    if (flags != PK_FLAG_PLUSONE) { free(gc); PK_BAD("%s: flags %u, not a plus-one family (flag 16) pack", path, flags); }
    PK_RD(tag, 4); PK_RD(&kind, 4); PK_RD(&base, 4); PK_RD(&bits, 4); PK_RD(&rnum, 4); PK_RD(&rden, 4); PK_RD(&bb, 4); PK_RD(&gb, 4); PK_RD(&sfmt, 4); PK_RD(&aln, 4); PK_RD(&zc, 4); PK_RD(&rsv, 4); PK_RD(&P->body, 8);
    char w2[256]; if (pk_fmt_init(&P->F, (int)kind, (int)base, (int)bits, (int)rnum, (int)rden, w2, sizeof w2)) { free(gc); PK_BAD("%s: %s", path, w2); }
    if (memcmp(tag, P->F.tag, 4)) { free(gc); PK_BAD("%s: format tag does not match its parameters", path); }
    if (ent != (1u << bits) || bb != (uint32_t)P->F.bbytes || gb != (uint32_t)P->F.gbytes || sfmt != 1 || aln != PK_ALIGN || zc != (uint32_t)P->F.zcode || rsv != 0)
        { free(gc); PK_BAD("%s: inconsistent plus-one header", path); }
    uint64_t sw = 0, sg = 0;
    for (uint32_t i = 0; i < n; i++) {
        pk_tensor *T = &P->t[i]; uint16_t L; if (fread(&L, 2, 1, f) != 1) { free(gc); PK_BAD("%s: header truncated", path); }
        if (L == 0 || L >= sizeof T->name) { free(gc); PK_BAD("%s: tensor %u name length %u out of range", path, i, L); }
        if (fread(T->name, L, 1, f) != 1) { free(gc); PK_BAD("%s: header truncated", path); } T->name[L] = 0;
        if (strlen(T->name) != L) { free(gc); PK_BAD("%s: tensor %u name holds a zero byte", path, i); }
        if (fread(&T->rows, 4, 1, f) != 1 || fread(&T->cols, 4, 1, f) != 1 || fread(&T->ngr, 4, 1, f) != 1 || fread(&T->coff, 8, 1, f) != 1 || fread(&T->cbytes, 8, 1, f) != 1 || fread(&T->soff, 8, 1, f) != 1 || fread(&T->sbytes, 8, 1, f) != 1)
            { free(gc); PK_BAD("%s: header truncated", path); }
        if (T->rows == 0 || T->cols == 0 || T->ngr != (T->cols + PK_G - 1) / PK_G) { free(gc); PK_BAD("%s: %s has a bad shape or group count", path, T->name); }
        if ((uint64_t)T->rows * T->ngr != gc[i]) { free(gc); PK_BAD("%s: %s group count disagrees with the group table", path, T->name); }
        if (T->cbytes != (uint64_t)T->rows * T->ngr * P->F.gbytes || T->sbytes != (uint64_t)T->rows * T->ngr * 2) { free(gc); PK_BAD("%s: %s byte counts do not match its shape", path, T->name); }
        if (T->coff % PK_ALIGN || T->soff % PK_ALIGN) { free(gc); PK_BAD("%s: %s offset not 256-byte aligned", path, T->name); }
        if (T->coff < P->body || T->cbytes > (uint64_t)-1 - T->coff || T->soff < T->coff + T->cbytes || T->sbytes > (uint64_t)-1 - T->soff || T->soff + T->sbytes > P->fsize) { free(gc); PK_BAD("%s: %s data lies outside the body or past the end of the file", path, T->name); }
        if (i > 0 && T->coff < P->t[i - 1].soff + P->t[i - 1].sbytes) { free(gc); PK_BAD("%s: %s overlaps the previous tensor", path, T->name); }
        for (uint32_t k = 0; k < i; k++) if (!strcmp(P->t[k].name, T->name)) { free(gc); PK_BAD("%s: tensor name %s appears twice", path, T->name); }
        sw += (uint64_t)T->rows * T->cols; sg += gc[i];
    }
    free(gc);
    if (P->t[n - 1].soff + P->t[n - 1].sbytes != P->fsize) PK_BAD("%s: file size %llu does not end at the last tensor (%llu): truncated or trailing bytes", path, (unsigned long long)P->fsize, (unsigned long long)(P->t[n - 1].soff + P->t[n - 1].sbytes));
    if (sw != tw || sg != tg) PK_BAD("%s: total weight or group count disagrees with the tensor table", path);
    if ((uint64_t)pk_tell(f) != pk_hdr_size(n, P->t) || P->body != pk_al(pk_hdr_size(n, P->t))) PK_BAD("%s: header size or body offset is wrong", path);
#undef PK_RD
#undef PK_BAD
    fclose(f); return 0;
}
static inline const pk_tensor *pk_find(const pk_pack *P, const char *name) { for (uint32_t i = 0; i < P->n; i++) if (!strcmp(P->t[i].name, name)) return &P->t[i]; return NULL; }
/* read one tensor's codes and scales (caller frees) */
static inline int pk_read_tensor(const pk_pack *P, const pk_tensor *T, uint8_t **codes, uint16_t **scales) {
    *codes = NULL; *scales = NULL;
    if ((uint64_t)(size_t)T->cbytes != T->cbytes || (uint64_t)(size_t)T->sbytes != T->sbytes) return -1;   /* 32-bit size_t guard */
    uint8_t *cd = (uint8_t *)malloc((size_t)T->cbytes); uint16_t *sc = (uint16_t *)malloc((size_t)T->sbytes);
    if (!cd || !sc) { free(cd); free(sc); return -1; }
    FILE *f = fopen(P->path, "rb"); if (!f) { free(cd); free(sc); return -1; }
    int bad = pk_seek(f, (long long)T->coff, SEEK_SET) || fread(cd, 1, (size_t)T->cbytes, f) != (size_t)T->cbytes || pk_seek(f, (long long)T->soff, SEEK_SET) || fread(sc, 1, (size_t)T->sbytes, f) != (size_t)T->sbytes;
    fclose(f);
    if (bad) { free(cd); free(sc); return -1; }
    *codes = cd; *scales = sc; return 0;
}
/* Deep check of one tensor's payload: scales finite and non-negative, codes legal and canonical,
 * zero-scale groups and padding all zero code. 0 or -1 with a reason. */
static inline int pk_check_tensor(const pk_fmt *F, const pk_tensor *T, const uint8_t *codes, const uint16_t *sc, char *why, size_t wl) {
    int c[8];
    for (uint64_t g = 0; g < (uint64_t)T->rows * T->ngr; g++) {
        uint16_t h = sc[g]; int gi = (int)(g % T->ngr); int n = gi * PK_G + PK_G <= (int)T->cols ? PK_G : (int)T->cols - gi * PK_G;
        if ((h & 0x7c00u) == 0x7c00u) { snprintf(why, wl, "%s group %llu: scale is not finite", T->name, (unsigned long long)g); return -1; }
        if (h & 0x8000u) { snprintf(why, wl, "%s group %llu: negative scale", T->name, (unsigned long long)g); return -1; }
        const uint8_t *gp = codes + g * F->gbytes;
        for (int b = 0; b < 16; b++) { pk_get_block(F, gp + b * F->bbytes, c); for (int t = 0; t < 8; t++) { int k = 8 * b + t, cc = c[t];
            if (k >= n || h == 0) { if (cc != F->zcode) { snprintf(why, wl, "%s group %llu weight %d: padding or zero-scale group without the zero code", T->name, (unsigned long long)g, k); return -1; } continue; }
            if (F->kind == PK_U && cc == 0) { snprintf(why, wl, "%s group %llu weight %d: code 0 is never written by a uniform writer", T->name, (unsigned long long)g, k); return -1; }
            if (!F->canon[cc]) { snprintf(why, wl, "%s group %llu weight %d: code %d is not the canonical code of its value", T->name, (unsigned long long)g, k, cc); return -1; } } }
    }
    return 0;
}
/* Deep check of the whole pack: every payload as above, and the generation hash recomputed over the
 * header parameters, tensor table, codes and scales. */
static inline int pk_deep_check(const pk_pack *P, char *why, size_t wl) {
    uint64_t g = pk_gen_prefix(&P->F, P->n, P->t);
    for (uint32_t i = 0; i < P->n; i++) {
        uint8_t *cd; uint16_t *sc; if (pk_read_tensor(P, &P->t[i], &cd, &sc)) { snprintf(why, wl, "%s: read failed", P->t[i].name); return -1; }
        if (pk_check_tensor(&P->F, &P->t[i], cd, sc, why, wl)) { free(cd); free(sc); return -1; }
        g = pk_fnv(g, cd, (size_t)P->t[i].cbytes); g = pk_fnv(g, sc, (size_t)P->t[i].sbytes); free(cd); free(sc);
    }
    if (g != P->gen) { snprintf(why, wl, "generation hash mismatch: header %016llx, content %016llx (the pack was changed after it was written)", (unsigned long long)P->gen, (unsigned long long)g); return -1; }
    return 0;
}

/* ---- streaming writer: never overwrites; writes NAME.tmp and renames it into place at the end ---- */
typedef struct { pk_fmt F; uint32_t n; pk_tensor *t; FILE *f; uint64_t pos, body, gen; uint32_t next; char path[1024], tmp[1100]; uint64_t *cfnv, *sfnv; } pk_writer;
static inline int pk_exists(const char *p) { FILE *f = fopen(p, "rb"); if (f) { fclose(f); return 1; } return 0; }
static inline int pk_writer_begin(pk_writer *W, const char *path, const pk_fmt *F, uint32_t n, const char *const *names, const uint32_t *rows, const uint32_t *cols, char *why, size_t wl) {
    memset(W, 0, sizeof *W); W->F = *F; W->n = n; snprintf(W->path, sizeof W->path, "%s", path); snprintf(W->tmp, sizeof W->tmp, "%s.tmp", path);
    if (pk_exists(path)) { snprintf(why, wl, "%s already exists; the writer never overwrites a pack", path); return -1; }
    if (pk_exists(W->tmp)) { snprintf(why, wl, "%s exists (an earlier write was interrupted); remove it by hand first", W->tmp); return -1; }
    W->t = (pk_tensor *)calloc(n, sizeof(pk_tensor)); W->cfnv = (uint64_t *)calloc(n, 8); W->sfnv = (uint64_t *)calloc(n, 8);
    if (!W->t || !W->cfnv || !W->sfnv) { snprintf(why, wl, "out of memory"); free(W->t); free(W->cfnv); free(W->sfnv); W->t = NULL; W->cfnv = NULL; W->sfnv = NULL; return -1; }
    for (uint32_t i = 0; i < n; i++) { if (!names[i] || strlen(names[i]) >= sizeof W->t[i].name || !names[i][0]) { snprintf(why, wl, "tensor name length out of range"); free(W->t); free(W->cfnv); free(W->sfnv); W->t = NULL; W->cfnv = NULL; W->sfnv = NULL; return -1; }
        snprintf(W->t[i].name, sizeof W->t[i].name, "%s", names[i]); W->t[i].rows = rows[i]; W->t[i].cols = cols[i]; W->t[i].ngr = (cols[i] + PK_G - 1) / PK_G; }
    W->body = pk_al(pk_hdr_size(n, W->t)); W->pos = W->body; W->gen = pk_gen_prefix(F, n, W->t);
    W->f = fopen(W->tmp, "wb+"); if (!W->f) { snprintf(why, wl, "cannot write %s", W->tmp); free(W->t); free(W->cfnv); free(W->sfnv); W->t = NULL; W->cfnv = NULL; W->sfnv = NULL; return -1; }
    return 0;
}
static inline int pk_writer_add(pk_writer *W, uint32_t i, const uint8_t *codes, const uint16_t *sc) {
    static const uint8_t zero[PK_ALIGN];
    if (i != W->next || i >= W->n) return -1;
    pk_tensor *T = &W->t[i]; W->next++;
    T->cbytes = (uint64_t)T->rows * T->ngr * W->F.gbytes; T->sbytes = (uint64_t)T->rows * T->ngr * 2;
    T->coff = W->pos; T->soff = pk_al(T->coff + T->cbytes); W->pos = pk_al(T->soff + T->sbytes);
    if (pk_seek(W->f, (long long)T->coff, SEEK_SET) || fwrite(codes, 1, (size_t)T->cbytes, W->f) != (size_t)T->cbytes) return -1;
    if (T->soff > T->coff + T->cbytes && fwrite(zero, 1, (size_t)(T->soff - T->coff - T->cbytes), W->f) != (size_t)(T->soff - T->coff - T->cbytes)) return -1;
    if (fwrite(sc, 1, (size_t)T->sbytes, W->f) != (size_t)T->sbytes) return -1;
    if (i + 1 == W->n) W->pos = T->soff + T->sbytes;   /* the file ends exactly at the last scale */
    if (W->pos > T->soff + T->sbytes && fwrite(zero, 1, (size_t)(W->pos - T->soff - T->sbytes), W->f) != (size_t)(W->pos - T->soff - T->sbytes)) return -1;
    W->cfnv[i] = pk_fnv(PK_FNV0, codes, (size_t)T->cbytes); W->sfnv[i] = pk_fnv(PK_FNV0, sc, (size_t)T->sbytes);
    W->gen = pk_fnv(W->gen, codes, (size_t)T->cbytes); W->gen = pk_fnv(W->gen, sc, (size_t)T->sbytes);
    return 0;
}
/* writes the header (and NAME.nq2manifest), closes, renames into place. fsize gets the file size. */
static inline int pk_writer_end(pk_writer *W, uint64_t *fsize, char *why, size_t wl) {
    if (W->next != W->n) { snprintf(why, wl, "only %u of %u tensors written", W->next, W->n); return -1; }
    FILE *f = W->f; pk_seek(f, 0, SEEK_SET); const pk_fmt *F = &W->F;
    uint64_t tw = 0, tg = 0; for (uint32_t i = 0; i < W->n; i++) { tw += (uint64_t)W->t[i].rows * W->t[i].cols; tg += (uint64_t)W->t[i].rows * W->t[i].ngr; }
    uint32_t ver = 3, blk = PK_G, ent = 1u << F->bits, nn = W->n, flags = PK_FLAG_PLUSONE;
    uint32_t p[11] = {(uint32_t)F->kind, (uint32_t)F->base, (uint32_t)F->bits, (uint32_t)F->rnum, (uint32_t)F->rden, (uint32_t)F->bbytes, (uint32_t)F->gbytes, 1u, PK_ALIGN, (uint32_t)F->zcode, 0u};
#define PK_WR(ptr, sz, cnt) do { if (fwrite((ptr), (sz), (cnt), f) != (size_t)(cnt)) { snprintf(why, wl, "header write failed on %s", W->tmp); fclose(f); W->f = NULL; return -1; } } while (0)
    PK_WR("NQ2\0", 1, 4); PK_WR(&ver, 4, 1); PK_WR(&blk, 4, 1); PK_WR(&ent, 4, 1); PK_WR(&tw, 8, 1); PK_WR(&tg, 8, 1); PK_WR(&nn, 4, 1);
    for (uint32_t i = 0; i < W->n; i++) { uint64_t g = (uint64_t)W->t[i].rows * W->t[i].ngr; PK_WR(&g, 8, 1); }
    PK_WR(&W->gen, 8, 1); PK_WR(&flags, 4, 1); PK_WR(F->tag, 1, 4); PK_WR(p, 4, 11); PK_WR(&W->body, 8, 1);
    for (uint32_t i = 0; i < W->n; i++) { const pk_tensor *T = &W->t[i]; uint16_t L = (uint16_t)strlen(T->name);
        PK_WR(&L, 2, 1); PK_WR(T->name, 1, L); PK_WR(&T->rows, 4, 1); PK_WR(&T->cols, 4, 1); PK_WR(&T->ngr, 4, 1);
        PK_WR(&T->coff, 8, 1); PK_WR(&T->cbytes, 8, 1); PK_WR(&T->soff, 8, 1); PK_WR(&T->sbytes, 8, 1); }
#undef PK_WR
    if ((uint64_t)pk_tell(f) != pk_hdr_size(W->n, W->t)) { snprintf(why, wl, "header size mismatch"); fclose(f); W->f = NULL; return -1; }
    pk_seek(f, 0, SEEK_END); *fsize = (uint64_t)pk_tell(f);
    if (fflush(f)) { snprintf(why, wl, "close failed on %s", W->tmp); fclose(f); W->f = NULL; return -1; }
    if (fclose(f)) { W->f = NULL; snprintf(why, wl, "close failed on %s", W->tmp); return -1; }
    W->f = NULL;
    if (pk_exists(W->path)) { snprintf(why, wl, "%s appeared while writing; left the new pack as %s", W->path, W->tmp); return -1; }
    if (rename(W->tmp, W->path)) { snprintf(why, wl, "rename %s -> %s failed", W->tmp, W->path); return -1; }
    char mp[1200]; snprintf(mp, sizeof mp, "%smanifest", W->path); FILE *M = fopen(mp, "wx");
    if (M) { char nm[32]; pk_fmt_name(F, nm, sizeof nm);
        fprintf(M, "nq2-plusone-manifest 1\nformat %s\ngeneration %016llx\nbits %d\ngroup 128\ntensors %u\n", nm, (unsigned long long)W->gen, F->bits, W->n);
        for (uint32_t i = 0; i < W->n; i++) fprintf(M, "tensor %u %s %u %u codes_fnv=%016llx scales_fnv=%016llx\n", i, W->t[i].name, W->t[i].rows, W->t[i].cols, (unsigned long long)W->cfnv[i], (unsigned long long)W->sfnv[i]);
        fprintf(M, "end\n"); fclose(M); }
    free(W->t); free(W->cfnv); free(W->sfnv); W->t = NULL; W->cfnv = NULL; W->sfnv = NULL; return 0;
}
static inline void pk_writer_abort(pk_writer *W) { if (W->f) { fclose(W->f); remove(W->tmp); } W->f = NULL; free(W->t); free(W->cfnv); free(W->sfnv); W->t = NULL; W->cfnv = NULL; W->sfnv = NULL; }
#endif
