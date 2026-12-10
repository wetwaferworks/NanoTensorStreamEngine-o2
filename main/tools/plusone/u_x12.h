/* u_x12.h - UDEC12 (and uniform U12) packed 12-bit extraction, optimized.
 * Crew C, NanoTensor Implementation Hardening wave (Gizmo's directive of 2026-12-10, section 11).
 *
 * The packed layout is u_dec.h's / u_pack.h's: code k occupies bits 12k..12k+11 of the group
 * byte stream (192 bytes per group of UP_G=128). The repository accessor udec12_get extracts
 * one code per call with two or three byte loads and a variable shift; inside a GEMV inner
 * loop that shape blocks automatic vectorization (UDEC Validation Program, Section 3 and the
 * generalized radix investigation both measured the cost). This header provides the
 * alternatives the directive asks for, all producing identical codes:
 *
 *   x12_get_ref     the repository accessor, verbatim (control).
 *   x12_pair        two codes from one 3-byte unit, explicitly (the stream's natural quantum).
 *   x12_unpack64    block unpack: 8 codes per 12 bytes via two exact-width memcpy loads.
 *   x12_unpack      unpack n codes into an int16 count tile (h = code - hmax), tile-local:
 *                   the caller sizes the tile to a cache-resident block; the packed form is
 *                   never permanently expanded (directive section 11).
 *   x12_unpack_avx2 the same unpack, AVX2 byte-shuffle form (32-bit lanes hold one 3-byte
 *                   unit each; even code = low 12 bits, odd code = next 12 bits).
 *   x12_dot_tile    direct integer accumulation from an unpacked tile (counts x Q-format
 *                   activations into an int64 accumulator): extraction paid once per tile,
 *                   the dot then runs on a plain int16 stream.
 *
 * All unpackers take a SIGNED offset (hmax) and write counts h in [-hmax, +hmax] as int16
 * (hmax <= 999 here, and <= 32767 for any 12-bit family member, so int16 is exact).
 * n need not be a multiple of anything; tails are handled. Buffers: the unpackers read
 * exactly the ceil(12n/8) stream bytes the codes occupy, never beyond.
 *
 * Pure C99 + u_dec.h; the AVX2 form is compiled only when __AVX2__ is defined and is
 * dispatched at runtime by x12_unpack_auto (__builtin_cpu_supports). The scalar forms are
 * the portable contract; the AVX2 form is bit-identical to them (integer ops only).
 * Direction by JD. Implementation by Elfie (Muse Wonder), Crew C. */
#ifndef U_X12_H
#define U_X12_H
#include <stdint.h>
#include <string.h>
#include "u_dec.h"

/* ---- control: the repository accessor, verbatim semantics ---- */
static inline unsigned x12_get_ref(const uint8_t *gp, int k) { return udec12_get(gp, k); }

/* ---- two codes from one 3-byte unit ----
 * Unit j covers codes 2j (low 12 bits) and 2j+1 (high 12 bits) of the 24-bit little-endian
 * word p[3j] | p[3j+1]<<8 | p[3j+2]<<16. One aligned-width load, two masks, no branches,
 * no data-dependent shift amounts (the shifts are the constants 0 and 12). */
static inline void x12_pair(const uint8_t *gp, int j, unsigned *c0, unsigned *c1) {
    uint32_t u;
    memcpy(&u, gp + 3 * j, 3);            /* exact-width load: reads only the unit's 3 bytes */
    u &= 0xffffffu;
    *c0 = u & 4095u;
    *c1 = (u >> 12) & 4095u;
}

/* ---- block unpack: 8 codes per 12 bytes, wide-load form ----
 * Three-byte memcpy loads (the first form of this code) measured SLOWER than the
 * per-code accessor on this bench: small exact-width copies do not fuse into wide
 * loads. The shipped scalar form therefore loads whole words: one uint64 (bytes
 * 0..7) plus one uint32 (bytes 8..11), exact-width memcpys that cannot overread,
 * and every code falls out with constant shifts. Codes 0..4 sit inside the uint64
 * at shifts 0/12/24/36/48; code 5 straddles (uint64 bits 60..63 + byte 8); codes
 * 6..7 sit in the uint32 at shifts 8/20. */
static inline void x12_unpack64(const uint8_t *p, int16_t *tile, int hmax) {
    uint64_t a; uint32_t b;
    memcpy(&a, p, 8);
    memcpy(&b, p + 8, 4);
    tile[0] = (int16_t)((int)(a & 4095u) - hmax);
    tile[1] = (int16_t)((int)((a >> 12) & 4095u) - hmax);
    tile[2] = (int16_t)((int)((a >> 24) & 4095u) - hmax);
    tile[3] = (int16_t)((int)((a >> 36) & 4095u) - hmax);
    tile[4] = (int16_t)((int)((a >> 48) & 4095u) - hmax);
    tile[5] = (int16_t)((int)(((a >> 60) | ((uint64_t)(b & 0xffu) << 4)) & 4095u) - hmax);
    tile[6] = (int16_t)((int)((b >> 8) & 4095u) - hmax);
    tile[7] = (int16_t)((int)((b >> 20) & 4095u) - hmax);
}

/* ---- block unpack: 16 codes per 24 bytes, three uint64 loads ----
 * Codes 0..4 in a (shifts 0/12/24/36/48), code 5 straddles a/b, codes 6..9 in b
 * (shifts 8/20/32/44), code 10 straddles b/c, codes 11..14 in c (shifts
 * 4/16/28/40), code 15 at c shift 52. All shifts are compile-time constants. */
static inline void x12_unpack128(const uint8_t *p, int16_t *tile, int hmax) {
    uint64_t a, b, c;
    memcpy(&a, p, 8);
    memcpy(&b, p + 8, 8);
    memcpy(&c, p + 16, 8);
    tile[0]  = (int16_t)((int)(a & 4095u) - hmax);
    tile[1]  = (int16_t)((int)((a >> 12) & 4095u) - hmax);
    tile[2]  = (int16_t)((int)((a >> 24) & 4095u) - hmax);
    tile[3]  = (int16_t)((int)((a >> 36) & 4095u) - hmax);
    tile[4]  = (int16_t)((int)((a >> 48) & 4095u) - hmax);
    tile[5]  = (int16_t)((int)(((a >> 60) | ((b & 0xffu) << 4)) & 4095u) - hmax);
    tile[6]  = (int16_t)((int)((b >> 8) & 4095u) - hmax);
    tile[7]  = (int16_t)((int)((b >> 20) & 4095u) - hmax);
    tile[8]  = (int16_t)((int)((b >> 32) & 4095u) - hmax);
    tile[9]  = (int16_t)((int)((b >> 44) & 4095u) - hmax);
    tile[10] = (int16_t)((int)(((b >> 56) | ((c & 0xffu) << 8)) & 4095u) - hmax);
    tile[11] = (int16_t)((int)((c >> 4) & 4095u) - hmax);
    tile[12] = (int16_t)((int)((c >> 16) & 4095u) - hmax);
    tile[13] = (int16_t)((int)((c >> 28) & 4095u) - hmax);
    tile[14] = (int16_t)((int)((c >> 40) & 4095u) - hmax);
    tile[15] = (int16_t)((int)((c >> 52) & 4095u) - hmax);
}

/* ---- tile unpack, scalar: n codes from the packed stream into counts ----
 * Processes 16-code blocks, then an 8-code block, then a 2-code pair, then a
 * single-code tail. */
static inline void x12_unpack(const uint8_t *gp, int n, int16_t *tile, int hmax) {
    int k = 0;
    for (; k + 16 <= n; k += 16) x12_unpack128(gp + (12 * k) / 8, tile + k, hmax);
    if (k + 8 <= n) { x12_unpack64(gp + (12 * k) / 8, tile + k, hmax); k += 8; }
    for (; k + 2 <= n; k += 2) {
        unsigned c0, c1;
        x12_pair(gp, k / 2, &c0, &c1);
        tile[k] = (int16_t)((int)c0 - hmax);
        tile[k + 1] = (int16_t)((int)c1 - hmax);
    }
    if (k < n) tile[k] = (int16_t)((int)udec12_get(gp, k) - hmax);
}

#if defined(__AVX2__) || defined(__AVX512VBMI__)
#include <immintrin.h>
#endif

#ifdef __AVX2__
/* ---- tile unpack, AVX2 byte-shuffle form ----
 * Per iteration: 16 codes = 8 three-byte units = 24 stream bytes. Units do not align with
 * 32-bit lanes in a contiguous load (3-byte units in 4-byte lanes), so two overlapping
 * 128-bit loads plus SSSE3 shuffles gather each unit into its own lane: load A covers
 * stream bytes 0..15 and yields units 0..3 (bytes 0..11), load B covers bytes 12..27 and
 * yields units 4..7 (its bytes 0..11). B therefore reads 4 bytes past the 24 this block
 * owns; the loop only runs while at least 20 codes remain (>= 30 stream bytes), so those
 * bytes are always inside the caller's stream. The tail goes to the scalar unpacker.
 * Even code = lane & 0xFFF, odd code = (lane >> 12) & 0xFFF. packs_epi32(a, a) puts each
 * 128-bit half's four values in its low 64 bits; unpacklo_epi16 interleaves the halves'
 * low 64s into stream order e0 o0 e1 o1 ... All integer ops: bit-identical to scalar. */
static inline void x12_unpack_avx2(const uint8_t *gp, int n, int16_t *tile, int hmax) {
    const __m128i shuf = _mm_setr_epi8(0, 1, 2, 0, 3, 4, 5, 0, 6, 7, 8, 0, 9, 10, 11, 0);
    const __m256i mask = _mm256_set1_epi32(0xfff);
    const __m256i off = _mm256_set1_epi32(hmax);
    int k = 0;
    for (; k + 20 <= n; k += 16) {
        const uint8_t *p = gp + (12 * k) / 8;
        __m128i ua = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)p), shuf);
        __m128i ub = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(p + 12)), shuf);
        __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(ua), ub, 1);
        __m256i ev = _mm256_sub_epi32(_mm256_and_si256(v, mask), off);
        __m256i od = _mm256_sub_epi32(_mm256_and_si256(_mm256_srli_epi32(v, 12), mask), off);
        __m256i e16 = _mm256_packs_epi32(ev, ev);
        __m256i o16 = _mm256_packs_epi32(od, od);
        _mm256_storeu_si256((__m256i *)(tile + k), _mm256_unpacklo_epi16(e16, o16));
    }
    if (k < n) x12_unpack(gp + (12 * k) / 8, n - k, tile + k, hmax);
}
#endif /* __AVX2__ */

#ifdef __AVX512VBMI__
/* ---- tile unpack, AVX-512 VBMI form ----
 * Per iteration: 32 codes = 48 stream bytes. A masked load brings exactly the 48 bytes
 * into the low three quarters of a zmm; one vpermb (permutexvar_epi8) then places each
 * unit's 3 bytes into its own 32-bit lane (lane j <- bytes 3j, 3j+1, 3j+2, 0). The
 * and/shift/subtract/pack/interleave sequence is the AVX2 one at 512-bit width; packs
 * and unpacklo work per 128-bit quarter, and the quarters are in stream order. */
static inline void x12_unpack_avx512(const uint8_t *gp, int n, int16_t *tile, int hmax) {
    uint8_t idxb[64];
    for (int j = 0; j < 16; j++) { idxb[4 * j] = (uint8_t)(3 * j); idxb[4 * j + 1] = (uint8_t)(3 * j + 1); idxb[4 * j + 2] = (uint8_t)(3 * j + 2); idxb[4 * j + 3] = 0; }
    const __m512i idx = _mm512_loadu_si512(idxb);
    const __m512i mask = _mm512_set1_epi32(0xfff);
    const __m512i off = _mm512_set1_epi32(hmax);
    int k = 0;
    for (; k + 32 <= n; k += 32) {
        const uint8_t *p = gp + (12 * k) / 8;
        __m512i raw = _mm512_maskz_loadu_epi8((__mmask64)(0xffffffffffffULL), p);
        __m512i v = _mm512_permutexvar_epi8(idx, raw);
        __m512i ev = _mm512_sub_epi32(_mm512_and_si512(v, mask), off);
        __m512i od = _mm512_sub_epi32(_mm512_and_si512(_mm512_srli_epi32(v, 12), mask), off);
        __m512i e16 = _mm512_packs_epi32(ev, ev);
        __m512i o16 = _mm512_packs_epi32(od, od);
        _mm512_storeu_si512(tile + k, _mm512_unpacklo_epi16(e16, o16));
    }
    if (k < n) x12_unpack(gp + (12 * k) / 8, n - k, tile + k, hmax);
}
#endif /* __AVX512VBMI__ */

/* ---- runtime-dispatched unpack: widest compiled-and-present form, else scalar ---- */
static inline void x12_unpack_auto(const uint8_t *gp, int n, int16_t *tile, int hmax) {
#ifdef __AVX512VBMI__
    if (__builtin_cpu_supports("avx512vbmi")) { x12_unpack_avx512(gp, n, tile, hmax); return; }
#endif
#ifdef __AVX2__
    if (__builtin_cpu_supports("avx2")) { x12_unpack_avx2(gp, n, tile, hmax); return; }
#endif
    x12_unpack(gp, n, tile, hmax);
}

/* ---- direct integer accumulation from an unpacked tile ----
 * Sum over the tile of count * xq into an int64 accumulator (the caller owns the group
 * scale fold). This is the fused extraction+dot endpoint: unpack once into a cache tile,
 * then the dot is a plain int16 x int32 -> int64 stream with no packed accessor in it. */
static inline int64_t x12_dot_tile(const int16_t *tile, const int32_t *xq, int n) {
    int64_t ia = 0;
    for (int k = 0; k < n; k++) ia += (int64_t)tile[k] * (int64_t)xq[k];
    return ia;
}

#endif /* U_X12_H */
