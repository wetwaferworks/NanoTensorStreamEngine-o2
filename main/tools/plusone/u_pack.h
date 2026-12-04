/* u_pack.h - NTSE uniform packs U4 / U6 / U8 inside the .nq2 container (format and results: docs/U-PACK-4-6-8-BIT.md).
 *
 * Numeric recipe = ln_retain's q<b>g128h (the retention emulation, littlenemo/tests/retention/ln_retain.c), bit for bit:
 *   qmax  = 2^(b-1) - 1            (7, 31, 127: symmetric levels -qmax..+qmax, so 15 / 63 / 255 levels; -2^(b-1) is never produced)
 *   per group of 128 consecutive weights along a row (the input dimension), starting at column 0; the last group of a row
 *   may be short (Little Nemo down_proj: 15680 = 122*128 + 64):
 *     m     = max |w| over the group's real weights (fp32, weights are exact bf16 -> fp32)
 *     s     = m / (float)qmax  (one fp32 division)           ; m == 0 -> scale 1.0
 *     h     = binary16(s), round to nearest even             ; stored scale
 *     sd    = float(h)                                       ; ln_retain uses f16r(s); identical whenever s is a normal f16
 *     q_k   = rintf(w_k / sd) (fp32 division, ties to even), clamped to [-qmax, +qmax]
 *     w'_k  = (float)q_k * sd                                 (the decode; the retention emulation computes exactly this)
 * Stored code c_k = q_k + 2^(b-1)  (offset binary: 1..2^b-1; code 0 is never written; a short group's missing
 * weights are padded with the code 2^(b-1), i.e. value 0).
 * Byte packing within a 128-weight group (16*b bytes: 64 / 96 / 128):
 *   U8: byte k = c_k.
 *   U4: byte k/2, low nibble = even k, high nibble = odd k.
 *   U6: little-endian bit stream: code k occupies bits 6k..6k+5; every 3 bytes hold 4 codes:
 *       b0 = c0 | c1<<6, b1 = c1>>2 | c2<<4, b2 = c2>>4 | c3<<2.
 */
#ifndef U_PACK_H
#define U_PACK_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define UP_G 128
#define UP_FLAG_UNIFORM 8u
#define UP_ALIGN 256
static inline int up_qmax(int b) { return (1 << (b - 1)) - 1; }
static inline int up_off(int b) { return 1 << (b - 1); }
static inline int up_gbytes(int b) { return 16 * b; }

/* IEEE binary16 from fp32, round to nearest even, subnormals and overflow handled */
static inline uint16_t up_f2h(float f) {
    uint32_t x; memcpy(&x, &f, 4); uint32_t s = (x >> 16) & 0x8000u; int e = (int)((x >> 23) & 255) - 127 + 15; uint32_t m = x & 0x7fffffu;
    if (((x >> 23) & 255) == 255) return (uint16_t)(s | 0x7c00u | (m ? 0x200u : 0));
    if (e <= 0) { if (e < -10) return (uint16_t)s; m |= 0x800000u; int sh = 14 - e; uint32_t hm = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1); if (rem > half || (rem == half && (hm & 1))) hm++; return (uint16_t)(s | hm); }
    if (e >= 31) return (uint16_t)(s | 0x7bffu);   /* saturate overflow of a finite value; Inf/NaN inputs stay above */
    uint32_t hm = m >> 13, rem = m & 0x1fffu; uint32_t h = s | ((uint32_t)e << 10) | hm;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1))) h++;
    return (uint16_t)h;
}
static inline float up_h2f(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u; float v;
    if (e == 0) v = ldexpf((float)m, -24); else if (e == 31) { uint32_t u = s | 0x7f800000u | (m << 13); memcpy(&v, &u, 4); return v; } else v = ldexpf((float)(m | 1024u), (int)e - 25);
    uint32_t u; memcpy(&u, &v, 4); u |= s; memcpy(&v, &u, 4); return v;
}
/* ln_retain's f16r (kept here only to count where the stored f16 differs from the emulation) */
static inline float up_f16r(float x) { if (x == 0.f) return 0.f; int e; float m = frexpf(x, &e); m = rintf(m * 2048.f) / 2048.f; return ldexpf(m, e); }

static inline void up_put(int b, uint8_t *gp, int k, unsigned c) {
    if (b == 8) gp[k] = (uint8_t)c;
    else if (b == 4) gp[k >> 1] |= (uint8_t)(c << (4 * (k & 1)));
    else { int bit = 6 * k, by = bit >> 3, sh = bit & 7; gp[by] |= (uint8_t)(c << sh); if (sh > 2) gp[by + 1] |= (uint8_t)(c >> (8 - sh)); }
}
static inline unsigned up_get(int b, const uint8_t *gp, int k) {
    if (b == 8) return gp[k];
    if (b == 4) return (gp[k >> 1] >> (4 * (k & 1))) & 15u;
    int bit = 6 * k, by = bit >> 3, sh = bit & 7; unsigned v = gp[by] >> sh; if (sh > 2) v |= (unsigned)gp[by + 1] << (8 - sh); return v & 63u;
}
/* Quantize one row. codes: NG*16b bytes, scales: NG halves. Returns the number of groups whose stored f16 scale
 * differs from ln_retain's f16r (0 means the pack decodes to exactly the retention emulation). */
static inline int up_quant_row(const float *w, int cols, int b, uint8_t *codes, uint16_t *scales) {
    int NG = (cols + UP_G - 1) / UP_G, qmax = up_qmax(b), off = up_off(b), GB = up_gbytes(b), mism = 0;
    memset(codes, 0, (size_t)NG * GB);
    for (int gi = 0; gi < NG; gi++) {
        const float *s0 = w + (size_t)gi * UP_G; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G; float m = 0.f;
        for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
        float s = m > 0.f ? m / (float)qmax : 1.f; uint16_t h = up_f2h(s); float sd = up_h2f(h);
        if (m > 0.f && sd != up_f16r(s)) mism++;
        /* Guard: a scale that underflows to f16 zero (m > 0 but s < 2^-25) gets scale 0 and every code = q 0
         * (stored 2^(b-1)); never divide by it. Non-finite input is refused by the caller (up_row_ok). */
        int zs = !(sd > 0.f);
        scales[gi] = zs ? (uint16_t)0 : h; uint8_t *gp = codes + (size_t)gi * GB;
        for (int k = 0; k < UP_G; k++) {
            int qi = 0;
            if (k < n && !zs) { float q = rintf(s0[k] / sd); if (q > qmax) q = (float)qmax; if (q < -qmax) q = (float)-qmax; qi = (int)q; }
            up_put(b, gp, k, (unsigned)(qi + off));
        }
    }
    return mism;
}
/* 1 if every value in the row is finite (the writer refuses NaN / Inf weights) */
static inline int up_row_ok(const float *w, int cols) { for (int k = 0; k < cols; k++) if (!isfinite(w[k])) return 0; return 1; }
/* Decode one row back to fp32: w'_k = (code - 2^(b-1)) * float(scale). */
static inline void up_decode_row(const uint8_t *codes, const uint16_t *scales, int cols, int b, float *w) {
    int NG = (cols + UP_G - 1) / UP_G, off = up_off(b), GB = up_gbytes(b);
    for (int gi = 0; gi < NG; gi++) {
        float sd = up_h2f(scales[gi]); const uint8_t *gp = codes + (size_t)gi * GB; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G;
        for (int k = 0; k < n; k++) w[(size_t)gi * UP_G + k] = (float)((int)up_get(b, gp, k) - off) * sd;
    }
}

/* ---- container reader ---- */
typedef struct { char name[160]; uint32_t rows, cols, ngr; uint64_t coff, cbytes, soff, sbytes; } up_tensor;
typedef struct { int bits, qmax, off; uint32_t n; uint64_t gen, total_w, total_g, body; up_tensor *t; char path[1024]; } up_pack;
static inline uint64_t up_fnv(uint64_t h, const void *p, size_t n) { const uint8_t *b = (const uint8_t *)p; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } return h; }
#define UP_FNV0 1469598103934665603ull
/* returns 0 on success; why gets a plain-words reason */
static inline int up_open(up_pack *P, const char *path, char *why, size_t wl) {
    memset(P, 0, sizeof *P); snprintf(P->path, sizeof P->path, "%s", path);
    FILE *f = fopen(path, "rb"); if (!f) { snprintf(why, wl, "cannot open %s", path); return -1; }
    char mg[4]; uint32_t ver, blk, ent, n, flags; uint64_t tw, tg;
#define UP_FAIL(...) do { snprintf(why, wl, __VA_ARGS__); fclose(f); free(P->t); P->t = NULL; P->n = 0; return -1; } while (0)
#define RD(p, s) if (fread(p, s, 1, f) != 1) UP_FAIL("%s: header truncated", path)
    RD(mg, 4); if (memcmp(mg, "NQ2\0", 4)) UP_FAIL("%s: not an NQ2 stream", path);
    RD(&ver, 4); RD(&blk, 4); RD(&ent, 4); RD(&tw, 8); RD(&tg, 8); RD(&n, 4);
    if (ver != 3 || blk != UP_G) UP_FAIL("%s: need version 3, block 128 (got %u, %u)", path, ver, blk);
    if (n == 0 || n > 100000u) UP_FAIL("%s: tensor count %u out of range", path, n);
    P->n = n; P->total_w = tw; P->total_g = tg; P->t = (up_tensor *)calloc(n, sizeof(up_tensor));
    if (!P->t) UP_FAIL("%s: out of memory", path);
    for (uint32_t i = 0; i < n; i++) { uint64_t g; RD(&g, 8); }
    RD(&P->gen, 8); RD(&flags, 4);
    if (flags != UP_FLAG_UNIFORM) UP_FAIL("%s: flags %u, not a uniform (flag 8) pack", path, flags);
    uint32_t bits, qmax, off, sfmt, al, rsv; RD(&bits, 4); RD(&qmax, 4); RD(&off, 4); RD(&sfmt, 4); RD(&al, 4); RD(&rsv, 4); RD(&P->body, 8);
    if (!(bits == 4 || bits == 6 || bits == 8) || (int)qmax != up_qmax((int)bits) || (int)off != up_off((int)bits) || sfmt != 1 || ent != (1u << bits)) UP_FAIL("%s: inconsistent uniform header", path);
    P->bits = (int)bits; P->qmax = (int)qmax; P->off = (int)off;
    for (uint32_t i = 0; i < n; i++) {
        uint16_t L; RD(&L, 2); if (L >= sizeof P->t[i].name) UP_FAIL("%s: tensor name too long", path);
        RD(P->t[i].name, L); P->t[i].name[L] = 0;
        RD(&P->t[i].rows, 4); RD(&P->t[i].cols, 4); RD(&P->t[i].ngr, 4); RD(&P->t[i].coff, 8); RD(&P->t[i].cbytes, 8); RD(&P->t[i].soff, 8); RD(&P->t[i].sbytes, 8);
    }
#undef RD
#undef UP_FAIL
    fclose(f); return 0;
}
static inline const up_tensor *up_find(const up_pack *P, const char *name) { for (uint32_t i = 0; i < P->n; i++) if (!strcmp(P->t[i].name, name)) return &P->t[i]; return NULL; }
#endif
