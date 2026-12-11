/* u_pack.h - NTSE uniform packs U4 / U6 / U8 / U12 / U16 inside the .nq2 container (format and results for the 4 / 6 / 8 ladder:
 * docs/U-PACK-4-6-8-BIT.md; the 12-bit width and its Radix-16 Split DTC lane: docs/UDEC-FORMAT.md section 8).
 * U16 was added 2026-12-10 (Crew M): the width-generic stack admitted it once up_put / up_get gained an
 * explicit aligned path and up_open's width set grew; before that, width 16 fell through to the 6-bit
 * stream in up_put / up_get and would have silently mis-packed (up_open's width set was the only guard).
 *
 * sfmt 2 (binary32 group scales) was added 2026-12-10 (Crew Q, under Gizmo's Post-Integration
 * Performance and Platform Expansion Directive section 1; the research investigation was Crew P's,
 * branch research-p-uscale): the container's scale-format slot now also admits sfmt 2 = binary32
 * group scales, mirroring the UDEC family's sfmt discipline (u_dec.h) exactly. sfmt 1 (binary16,
 * 2 bytes/group) is unchanged in every byte and behavior, and stays the writer default; sfmt 2 is
 * written only on explicit opt-in. sfmt 2 stores the ideal scale s = m / qmax exactly (an fp32
 * value in an fp32 slot, so the stored scale carries no storage rounding), at 4 bytes/group
 * (+0.125 bpw: 12.250 at U12, 16.250 at U16, measured from written packs). up_open dispatches on
 * the slot, refuses any other value by name, and requires each tensor's scale byte count to match
 * the declared format, so a header/payload format mismatch is refused on byte counts, never
 * reinterpreted. The binary16 reader (up_read_tensor) refuses sfmt 2 packs rather than reinterpret
 * their payload; up_read_tensor_f32 serves either format (sfmt 1 scales widened exactly through
 * up_h2f). Crew P measured, and Crew Q's production battery (u_uscale_test) reproduces through
 * this implementation: binary32 scales remove the U16 fidelity deficit Crew M recorded (the binary32
 * arm is bit-identical to an ideal-scale control; U16 binary32 measures 2.62e-05 rel L2 on the
 * Qwen3 extracts against UDEC16 binary32's 8.61e-05). Those are fidelity figures for the storage
 * format, nothing more.
 *
 * Numeric recipe = ln_retain's q<b>g128h (the retention emulation, littlenemo/tests/retention/ln_retain.c), bit for bit:
 *   qmax  = 2^(b-1) - 1            (7, 31, 127, 2047, 32767: symmetric levels -qmax..+qmax, so 15 / 63 / 255 / 4095 / 65535 levels; -2^(b-1) is never produced)
 *   per group of 128 consecutive weights along a row (the input dimension), starting at column 0; the last group of a row
 *   may be short (Little Nemo down_proj: 15680 = 122*128 + 64):
 *     m     = max |w| over the group's real weights (fp32, weights are exact bf16 -> fp32)
 *     s     = m / (float)qmax  (one fp32 division)           ; m == 0 -> scale 1.0
 *     h     = binary16(s), round to nearest even             ; stored scale (sfmt 1; sfmt 2 stores s itself in binary32,
 *                                                              and its row paths below compute codes against s directly)
 *     sd    = float(h)                                       ; ln_retain uses f16r(s); identical whenever s is a normal f16
 *     q_k   = rintf(w_k / sd) (fp32 division, ties to even), clamped to [-qmax, +qmax]
 *     w'_k  = (float)q_k * sd                                 (the decode; the retention emulation computes exactly this)
 * Stored code c_k = q_k + 2^(b-1)  (offset binary: 1..2^b-1; code 0 is never written; a short group's missing
 * weights are padded with the code 2^(b-1), i.e. value 0).
 * Byte packing within a 128-weight group (16*b bytes: 64 / 96 / 128 / 192 / 256):
 *   U8: byte k = c_k.
 *   U4: byte k/2, low nibble = even k, high nibble = odd k.
 *   U6: little-endian bit stream: code k occupies bits 6k..6k+5; every 3 bytes hold 4 codes:
 *       b0 = c0 | c1<<6, b1 = c1>>2 | c2<<4, b2 = c2>>4 | c3<<2.
 *   U12: little-endian bit stream at 12 bits: code k occupies bits 12k..12k+11; every 2 bytes hold
 *       4/3 codes (192 bytes per group). The stream layout is byte-identical to UDEC12's (u_dec.h);
 *       only the meaning of the codes differs (integer levels -2047..+2047 here, decimal hundredths
 *       counts there).
 *   U16: aligned little-endian 2-byte codes: bytes 2k, 2k+1 = c_k low, high (256 bytes per group).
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
/* Scale formats (the container's sfmt slot, uniform family): 1 = binary16 scales (the original
 * format, and the writer default), 2 = binary32 scales (Crew Q, 2026-12-10). Mirrors u_dec.h's
 * UD_SFMT_F16 / UD_SFMT_F32 discipline. */
#define UP_SFMT_F16 1
#define UP_SFMT_F32 2
static inline int up_sfmt_ok(int sfmt) { return sfmt == UP_SFMT_F16 || sfmt == UP_SFMT_F32; }
static inline int up_sbytes_pg(int sfmt) { return sfmt == UP_SFMT_F16 ? 2 : sfmt == UP_SFMT_F32 ? 4 : -1; }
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

/* up_put CONTRACT (made explicit 2026-12-10, Crew A): for the packed widths (4, 6, 12) this
 * writer OR-s bits into the destination field; it does NOT clear the field first. The
 * destination field must already hold zero (up_quant_row's memset establishes this for its
 * own writes). Re-writing a nonzero field yields the bitwise OR of old and new codes. The
 * aligned widths (8, 16) assign their bytes outright, like U8 always did. This
 * differs from u_dec.h's udec12_put, which is overwrite-safe since the 2026-12-10 hardening;
 * the UDEC12 stream layout is shared between the two families, so callers must not confuse
 * the two writers' contracts.
 * WIDTH GUARD (Crew M, 2026-12-10): every supported width has an explicit branch below.
 * Before U16 landed, the final else WAS the 6-bit stream, so any other width (16 included)
 * silently packed as 6-bit. Now an unsupported width writes nothing (up_put) and reads 0
 * (up_get); the refusals proper live at up_open and at the tools' --bits validation. */
static inline void up_put(int b, uint8_t *gp, int k, unsigned c) {
    if (b == 8) gp[k] = (uint8_t)c;
    else if (b == 16) { gp[2 * k] = (uint8_t)c; gp[2 * k + 1] = (uint8_t)(c >> 8); }
    else if (b == 4) gp[k >> 1] |= (uint8_t)(c << (4 * (k & 1)));
    else if (b == 12) { int bit = 12 * k, by = bit >> 3, sh = bit & 7; gp[by] |= (uint8_t)(c << sh); gp[by + 1] |= (uint8_t)(c >> (8 - sh)); if (sh > 4) gp[by + 2] |= (uint8_t)(c >> (16 - sh)); }
    else if (b == 6) { int bit = 6 * k, by = bit >> 3, sh = bit & 7; gp[by] |= (uint8_t)(c << sh); if (sh > 2) gp[by + 1] |= (uint8_t)(c >> (8 - sh)); }
}
static inline unsigned up_get(int b, const uint8_t *gp, int k) {
    if (b == 8) return gp[k];
    if (b == 16) return (unsigned)gp[2 * k] | ((unsigned)gp[2 * k + 1] << 8);
    if (b == 4) return (gp[k >> 1] >> (4 * (k & 1))) & 15u;
    if (b == 12) { int bit = 12 * k, by = bit >> 3, sh = bit & 7; unsigned v = gp[by] >> sh; v |= (unsigned)gp[by + 1] << (8 - sh); if (sh > 4) v |= (unsigned)gp[by + 2] << (16 - sh); return v & 4095u; }
    if (b == 6) { int bit = 6 * k, by = bit >> 3, sh = bit & 7; unsigned v = gp[by] >> sh; if (sh > 2) v |= (unsigned)gp[by + 1] << (8 - sh); return v & 63u; }
    return 0;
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
/* Binary32-scale row quantizer (sfmt 2): the same recipe as up_quant_row, but the ideal scale
 * s = m / qmax is itself an fp32 value and is stored exactly, so codes are computed against s
 * with no storage rounding (sd == s by construction). The zero-group rule is unchanged
 * (m == 0 stores scale 1.0 and zero codes). The one loss path left is the fp32 cliff itself:
 * m > 0 with s underflowing to 0 stores scale 0 and zero codes, and is never divided by.
 * Precondition, as up_quant_row: the caller refuses non-finite rows first (up_row_ok). */
static inline void up_quant_row_f32(const float *w, int cols, int b, uint8_t *codes, float *scales) {
    int NG = (cols + UP_G - 1) / UP_G, qmax = up_qmax(b), off = up_off(b), GB = up_gbytes(b);
    memset(codes, 0, (size_t)NG * GB);
    for (int gi = 0; gi < NG; gi++) {
        const float *s0 = w + (size_t)gi * UP_G; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G; float m = 0.f;
        for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
        float s = m > 0.f ? m / (float)qmax : 1.f;
        int zs = !(s > 0.f);
        scales[gi] = zs ? 0.f : s; uint8_t *gp = codes + (size_t)gi * GB;
        for (int k = 0; k < UP_G; k++) {
            int qi = 0;
            if (k < n && !zs) { float q = rintf(s0[k] / s); if (q > qmax) q = (float)qmax; if (q < -qmax) q = (float)-qmax; qi = (int)q; }
            up_put(b, gp, k, (unsigned)(qi + off));
        }
    }
}
/* Decode one row written by up_quant_row_f32: w'_k = (code - 2^(b-1)) * scale. */
static inline void up_decode_row_f32(const uint8_t *codes, const float *scales, int cols, int b, float *w) {
    int NG = (cols + UP_G - 1) / UP_G, off = up_off(b), GB = up_gbytes(b);
    for (int gi = 0; gi < NG; gi++) {
        float sd = scales[gi]; const uint8_t *gp = codes + (size_t)gi * GB; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G;
        for (int k = 0; k < n; k++) w[(size_t)gi * UP_G + k] = (float)((int)up_get(b, gp, k) - off) * sd;
    }
}

/* ---- container reader ---- */
typedef struct { char name[160]; uint32_t rows, cols, ngr; uint64_t coff, cbytes, soff, sbytes; } up_tensor;
typedef struct { int bits, qmax, off, sfmt; uint32_t n; uint64_t gen, total_w, total_g, body, fsize; up_tensor *t; char path[1024]; } up_pack;
static inline uint64_t up_fnv(uint64_t h, const void *p, size_t n) { const uint8_t *b = (const uint8_t *)p; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } return h; }
#define UP_FNV0 1469598103934665603ull
static inline uint64_t up_body_al(uint64_t x) { return (x + UP_ALIGN - 1) / UP_ALIGN * UP_ALIGN; }
static inline uint64_t up_header_size(uint32_t n, const up_tensor *T) {
    uint64_t h = 4 + 4 * 3 + 8 * 2 + 4 + 8ull * n + 8 + 4 + 4 * 6 + 8;
    for (uint32_t i = 0; i < n; i++) h += 2 + strlen(T[i].name) + 4 * 3 + 8 * 4;
    return h;
}
#ifdef _WIN32
#define up_seek0 _fseeki64
#define up_tell0 _ftelli64
#else
#define up_seek0 fseeko
#define up_tell0 ftello
#endif
/* returns 0 on success; why gets a plain-words reason. The tensor table is validated with the
 * same discipline as ud_open / pk_open: shapes, group counts, byte counts, alignment, bounds
 * against the real file size, ordering, duplicate names, and totals must all agree, because
 * consumers size buffers and seek from these fields. */
static inline int up_open(up_pack *P, const char *path, char *why, size_t wl) {
    memset(P, 0, sizeof *P); snprintf(P->path, sizeof P->path, "%s", path);
    FILE *f = fopen(path, "rb"); if (!f) { snprintf(why, wl, "cannot open %s", path); return -1; }
    up_seek0(f, 0, SEEK_END); P->fsize = (uint64_t)up_tell0(f); up_seek0(f, 0, SEEK_SET);
    char mg[4]; uint32_t ver, blk, ent, n, flags; uint64_t tw, tg; uint64_t *gc = NULL;
#define UP_FAIL(...) do { snprintf(why, wl, __VA_ARGS__); fclose(f); free(gc); free(P->t); P->t = NULL; P->n = 0; return -1; } while (0)
#define RD(p, s) if (fread(p, s, 1, f) != 1) UP_FAIL("%s: header truncated", path)
    RD(mg, 4); if (memcmp(mg, "NQ2\0", 4)) UP_FAIL("%s: not an NQ2 stream", path);
    RD(&ver, 4); RD(&blk, 4); RD(&ent, 4); RD(&tw, 8); RD(&tg, 8); RD(&n, 4);
    if (ver != 3 || blk != UP_G) UP_FAIL("%s: need version 3, block 128 (got %u, %u)", path, ver, blk);
    if (n == 0 || n > 100000u) UP_FAIL("%s: tensor count %u out of range", path, n);
    if ((uint64_t)n * 8 > P->fsize) UP_FAIL("%s: tensor count %u larger than the file", path, n);
    P->n = n; P->total_w = tw; P->total_g = tg; P->t = (up_tensor *)calloc(n, sizeof(up_tensor));
    gc = (uint64_t *)calloc(n, 8); if (!P->t || !gc) UP_FAIL("%s: out of memory", path);
    for (uint32_t i = 0; i < n; i++) RD(&gc[i], 8);
    RD(&P->gen, 8); RD(&flags, 4);
    if (flags != UP_FLAG_UNIFORM) UP_FAIL("%s: flags %u, not a uniform (flag 8) pack", path, flags);
    uint32_t bits, qmax, off, sfmt, al, rsv; RD(&bits, 4); RD(&qmax, 4); RD(&off, 4); RD(&sfmt, 4); RD(&al, 4); RD(&rsv, 4); RD(&P->body, 8);
    if (!(bits == 4 || bits == 6 || bits == 8 || bits == 12 || bits == 16) || (int)qmax != up_qmax((int)bits) || (int)off != up_off((int)bits) || al != UP_ALIGN || rsv != 0 || ent != (1u << bits)) UP_FAIL("%s: inconsistent uniform header", path);
    if (!up_sfmt_ok((int)sfmt)) UP_FAIL("%s: scale format %u unsupported (this reader accepts 1 = binary16 scales and 2 = binary32 scales; the scale payload is never reinterpreted under another format)", path, sfmt);
    P->bits = (int)bits; P->qmax = (int)qmax; P->off = (int)off; P->sfmt = (int)sfmt;
    uint64_t sw = 0, sg = 0;
    for (uint32_t i = 0; i < n; i++) {
        up_tensor *T = &P->t[i];
        uint16_t L; RD(&L, 2);
        if (L == 0 || L >= sizeof T->name) UP_FAIL("%s: tensor %u name length %u out of range", path, i, L);
        RD(T->name, L); T->name[L] = 0;
        if (strlen(T->name) != L) UP_FAIL("%s: tensor %u name holds a zero byte", path, i);
        RD(&T->rows, 4); RD(&T->cols, 4); RD(&T->ngr, 4); RD(&T->coff, 8); RD(&T->cbytes, 8); RD(&T->soff, 8); RD(&T->sbytes, 8);
        if (T->rows == 0 || T->cols == 0 || T->ngr != (T->cols + UP_G - 1) / UP_G) UP_FAIL("%s: %s has a bad shape or group count", path, T->name);
        if ((uint64_t)T->rows * T->ngr != gc[i]) UP_FAIL("%s: %s group count disagrees with the group table", path, T->name);
        if (T->cbytes != (uint64_t)T->rows * T->ngr * (uint64_t)up_gbytes((int)bits) || T->sbytes != (uint64_t)T->rows * T->ngr * (uint64_t)up_sbytes_pg((int)sfmt)) UP_FAIL("%s: %s byte counts do not match its shape", path, T->name);
        if (T->coff % UP_ALIGN || T->soff % UP_ALIGN) UP_FAIL("%s: %s offset not 256-byte aligned", path, T->name);
        if (T->coff < P->body || T->cbytes > (uint64_t)-1 - T->coff || T->soff < T->coff + T->cbytes || T->sbytes > (uint64_t)-1 - T->soff || T->soff + T->sbytes > P->fsize) UP_FAIL("%s: %s data lies outside the body or past the end of the file", path, T->name);
        if (i > 0 && T->coff < P->t[i - 1].soff + P->t[i - 1].sbytes) UP_FAIL("%s: %s overlaps the previous tensor", path, T->name);
        for (uint32_t k = 0; k < i; k++) if (!strcmp(P->t[k].name, T->name)) UP_FAIL("%s: tensor name %s appears twice", path, T->name);
        { uint64_t term = (uint64_t)T->rows * T->cols;
          if (term > (uint64_t)-1 - sw || gc[i] > (uint64_t)-1 - sg) UP_FAIL("%s: header totals overflow 64 bits", path);
          sw += term; sg += gc[i]; }
    }
    free(gc); gc = NULL;
    if (P->t[n - 1].soff + P->t[n - 1].sbytes != P->fsize) UP_FAIL("%s: file size %llu does not end at the last tensor (%llu): truncated or trailing bytes", path, (unsigned long long)P->fsize, (unsigned long long)(P->t[n - 1].soff + P->t[n - 1].sbytes));
    if (sw != tw || sg != tg) UP_FAIL("%s: total weight or group count disagrees with the tensor table", path);
    if ((uint64_t)up_tell0(f) != up_header_size(n, P->t) || P->body != up_body_al(up_header_size(n, P->t))) UP_FAIL("%s: header size or body offset is wrong", path);
#undef RD
#undef UP_FAIL
    fclose(f); return 0;
}
static inline const up_tensor *up_find(const up_pack *P, const char *name) { for (uint32_t i = 0; i < P->n; i++) if (!strcmp(P->t[i].name, name)) return &P->t[i]; return NULL; }

/* ---- deep check (the uniform parallel of u_dec.h's ud_deep_check; used by pk_check) ---- */
#ifdef _WIN32
#define up_seek _fseeki64
#else
#define up_seek fseeko
#endif
/* read one tensor's codes and raw scale bytes, in whichever scale format the pack declares
 * (caller frees). The raw form is what the deep check hashes and validates. */
static inline int up_read_tensor_raw(const up_pack *P, const up_tensor *T, uint8_t **codes, uint8_t **scales) {
    *codes = NULL; *scales = NULL;
    if ((uint64_t)(size_t)T->cbytes != T->cbytes || (uint64_t)(size_t)T->sbytes != T->sbytes) return -1;   /* 32-bit size_t guard */
    uint8_t *cd = (uint8_t *)malloc((size_t)T->cbytes); uint8_t *sc = (uint8_t *)malloc((size_t)T->sbytes);
    if (!cd || !sc) { free(cd); free(sc); return -1; }
    FILE *f = fopen(P->path, "rb"); if (!f) { free(cd); free(sc); return -1; }
    int bad = up_seek(f, (long long)T->coff, SEEK_SET) || fread(cd, 1, (size_t)T->cbytes, f) != (size_t)T->cbytes || up_seek(f, (long long)T->soff, SEEK_SET) || fread(sc, 1, (size_t)T->sbytes, f) != (size_t)T->sbytes;
    fclose(f);
    if (bad) { free(cd); free(sc); return -1; }
    *codes = cd; *scales = sc; return 0;
}
/* read one tensor's codes and binary16 scales (caller frees). This is the sfmt 1 typed read: it
 * REFUSES an sfmt 2 pack (-1) rather than hand back binary32 bytes typed as binary16. */
static inline int up_read_tensor(const up_pack *P, const up_tensor *T, uint8_t **codes, uint16_t **scales) {
    *codes = NULL; *scales = NULL;
    if (P->sfmt != UP_SFMT_F16) return -1;
    uint8_t *raw = NULL;
    if (up_read_tensor_raw(P, T, codes, &raw)) return -1;
    *scales = (uint16_t *)raw; return 0;
}
/* read one tensor's codes and binary32 scales (caller frees), for either scale format: an sfmt 2
 * payload is returned as stored; an sfmt 1 payload is widened through up_h2f, which is exact. */
static inline int up_read_tensor_f32(const up_pack *P, const up_tensor *T, uint8_t **codes, float **scales) {
    *codes = NULL; *scales = NULL;
    uint8_t *raw = NULL;
    if (up_read_tensor_raw(P, T, codes, &raw)) return -1;
    if (P->sfmt == UP_SFMT_F32) { *scales = (float *)raw; return 0; }
    uint64_t ng = (uint64_t)T->rows * T->ngr;
    float *sf = (float *)malloc((size_t)ng * 4);
    if (!sf) { free(*codes); *codes = NULL; free(raw); return -1; }
    for (uint64_t g = 0; g < ng; g++) sf[g] = up_h2f(((const uint16_t *)raw)[g]);
    free(raw); *scales = sf; return 0;
}
/* Deep check of one tensor's payload under a declared scale format: byte counts match the shape
 * and the format; scales finite and non-negative (the sign bit decides, so a negative zero counts
 * as negative, as in the binary16 bit rule); padding and zero-scale groups all carry the zero code
 * (off). sc points at the raw scale payload (2 or 4 bytes per group per the format).
 * 0 or -1 with a reason. */
static inline int up_check_tensor_sfmt(int bits, int sfmt, const up_tensor *T, const uint8_t *codes, const void *sc, char *why, size_t wl) {
    int GB = up_gbytes(bits), off = up_off(bits), SPG = up_sbytes_pg(sfmt);
    if (SPG < 0 || T->ngr != (T->cols + UP_G - 1) / UP_G || T->cbytes != (uint64_t)T->rows * T->ngr * (uint64_t)GB || T->sbytes != (uint64_t)T->rows * T->ngr * (uint64_t)SPG)
        { snprintf(why, wl, "%s: byte counts do not match its shape", T->name); return -1; }
    for (uint64_t g = 0; g < (uint64_t)T->rows * T->ngr; g++) {
        int notfinite, negative, iszero;
        if (sfmt == UP_SFMT_F16) { uint16_t h = ((const uint16_t *)sc)[g]; notfinite = (h & 0x7c00u) == 0x7c00u; negative = (h & 0x8000u) != 0; iszero = h == 0; }
        else { uint32_t u; memcpy(&u, (const uint8_t *)sc + g * 4, 4); notfinite = (u & 0x7f800000u) == 0x7f800000u; negative = (u & 0x80000000u) != 0; iszero = (u & 0x7fffffffu) == 0; }
        int gi = (int)(g % T->ngr); int n = gi * UP_G + UP_G <= (int)T->cols ? UP_G : (int)T->cols - gi * UP_G;
        if (notfinite) { snprintf(why, wl, "%s group %llu: scale is not finite", T->name, (unsigned long long)g); return -1; }
        if (negative) { snprintf(why, wl, "%s group %llu: negative scale", T->name, (unsigned long long)g); return -1; }
        const uint8_t *gp = codes + g * (uint64_t)GB;
        for (int k = 0; k < UP_G; k++) { unsigned c = up_get(bits, gp, k);
            if (c == 0) { snprintf(why, wl, "%s group %llu weight %d: code 0, which no uniform writer produces (codes run 1..%d, padding is %d)", T->name, (unsigned long long)g, k, 2 * up_qmax(bits) + 1, off); return -1; }
            if ((k >= n || iszero) && c != (unsigned)off) { snprintf(why, wl, "%s group %llu weight %d: padding or zero-scale group without the zero code", T->name, (unsigned long long)g, k); return -1; } }
    }
    return 0;
}
/* The sfmt 1 (binary16) form of the payload check, as before. */
static inline int up_check_tensor(int bits, const up_tensor *T, const uint8_t *codes, const uint16_t *sc, char *why, size_t wl) {
    return up_check_tensor_sfmt(bits, UP_SFMT_F16, T, codes, sc, why, wl);
}
/* Deep check of the whole pack: every payload as above, and the generation hash recomputed over
 * the header parameters, tensor table, codes and scales (the writers' recipe: FNV from UP_FNV0
 * over the "NQ2U" tag, bits, tensor count, per-tensor name/rows/cols, then codes and scales). */
static inline int up_deep_check(const up_pack *P, char *why, size_t wl) {
    uint64_t g = UP_FNV0; g = up_fnv(g, "NQ2U", 4); uint32_t bb = (uint32_t)P->bits, nn = P->n;
    g = up_fnv(g, &bb, 4); g = up_fnv(g, &nn, 4);
    for (uint32_t i = 0; i < P->n; i++) { g = up_fnv(g, P->t[i].name, strlen(P->t[i].name)); g = up_fnv(g, &P->t[i].rows, 4); g = up_fnv(g, &P->t[i].cols, 4); }
    for (uint32_t i = 0; i < P->n; i++) {
        uint8_t *cd; uint8_t *sc; if (up_read_tensor_raw(P, &P->t[i], &cd, &sc)) { snprintf(why, wl, "%s: read failed", P->t[i].name); return -1; }
        if (up_check_tensor_sfmt(P->bits, P->sfmt, &P->t[i], cd, sc, why, wl)) { free(cd); free(sc); return -1; }
        g = up_fnv(g, cd, (size_t)P->t[i].cbytes); g = up_fnv(g, sc, (size_t)P->t[i].sbytes); free(cd); free(sc);
    }
    if (g != P->gen) { snprintf(why, wl, "generation hash mismatch: header %016llx, content %016llx (the pack was changed after it was written)", (unsigned long long)P->gen, (unsigned long long)g); return -1; }
    return 0;
}
#endif
