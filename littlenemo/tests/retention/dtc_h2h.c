/* dtc_h2h.c - head-to-head on ONE packed layer: dense tensor compute straight on packed 3-bit / 6-bit codes vs a plain GEMV on expanded weights.
 * Scratch research code (CPU, AVX2, single thread), not part of the engine. Real weights from the checkpoint, real timing (machine shared).
 *
 * Packed group (G=128 weights along K):
 *   3-bit: 32 bytes of 2-bit crumbs (shift pair j of every byte = chunk j) + one bit plane of 128 bits = 48 bytes.
 *   6-bit: 64 bytes of nibbles (low nibble = weight j, high nibble = weight j+32 of each 64-block) + 32 bytes of 2-bit crumbs = 96 bytes.
 * Level modes: u = uniform (absmax scale, code = q + qmax, 3-bit -3..3, 6-bit -31..31 = 63 levels, the control);
 *              k/z = distribution-placed levels (RMS frame, learned by 1-D Lloyd; z = zero exact, 2^b - 1 levels), decoded IN REGISTERS with vpshufb tables
 *              (3-bit: one 16-byte table; 6-bit: four tables selected by the two high bits).
 * DTC path : decode 32 codes at a time to u8 lanes in registers -> vpmaddubs/vpmaddwd against int8 activations -> int32 -> per-group scale. No layer buffer.
 * Baselines (same quantized weights, same activations):
 *   expand-i8  : decode the whole layer to an int8 matrix (memory), then int8 GEMV. Integer dots are identical => output hash must equal DTC's.
 *   expand-f32 : decode the whole layer to fp32 (scale*level), then fp32 FMA GEMV with FLOAT activations (the traditional path); differs by activation rounding.
 *   resident-* : the same GEMVs on a matrix expanded once beforehand (steady state if the card could hold the expanded layer; memory 4x / 1x of weights).
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include "loader.h"
#define G 128
static double now_s(void) { struct timespec t; timespec_get(&t, TIME_UTC); return t.tv_sec + 1e-9 * t.tv_nsec; }
static float f16r(float x) { if (x == 0.f) return 0.f; int e; float m = frexpf(x, &e); m = rintf(m * 2048.f) / 2048.f; return ldexpf(m, e); }
static uint64_t fnv(const void *p, size_t n) { const uint8_t *b = p; uint64_t h = 1469598103934665603ull; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } return h; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

static inline __m256i bits_to_bytes(uint32_t m) {
    __m256i v = _mm256_set1_epi32((int)m);
    const __m256i sh = _mm256_setr_epi8(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3);
    const __m256i bit = _mm256_setr_epi8(1,2,4,8,16,32,64,(char)128,1,2,4,8,16,32,64,(char)128,1,2,4,8,16,32,64,(char)128,1,2,4,8,16,32,64,(char)128);
    v = _mm256_shuffle_epi8(v, sh); v = _mm256_and_si256(v, bit); v = _mm256_cmpeq_epi8(v, bit);
    return _mm256_and_si256(v, _mm256_set1_epi8(1));
}
typedef struct { __m256i lut[16]; } luts;   /* 16-entry tables duplicated in both 128-bit lanes (8-bit: 16 tables = 256 levels) */
/* decode the 32 weights of chunk j (0..3) of a packed group into u8 lanes */
#define DECODE(NAME, BITS, LUTMODE) \
static inline __attribute__((always_inline)) __m256i NAME(const uint8_t *g, int j, const luts *T) { \
    const __m256i m3 = _mm256_set1_epi8(3); \
    if (BITS == 8) { \
        /* one byte per weight: uniform = the signed int8 level itself; placed = an index 0..255 looked up in 16 nibble tables (signed int8 result) */ \
        __m256i v = _mm256_loadu_si256((const __m256i *)(g + 32 * j)); \
        if (!LUTMODE) return v; \
        __m256i lo = _mm256_and_si256(v, _mm256_set1_epi8(15)), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), _mm256_set1_epi8(15)), r = _mm256_setzero_si256(); \
        for (int h = 0; h < 16; h++) r = _mm256_or_si256(r, _mm256_and_si256(_mm256_shuffle_epi8(T->lut[h], lo), _mm256_cmpeq_epi8(hi, _mm256_set1_epi8((char)h)))); \
        return r; \
    } else if (BITS == 3) { \
        /* 2-bit crumbs: one 32-byte load = 128 weights, shift pair j of every byte is chunk j; 1 high-bit plane of 128 bits */ \
        __m256i cv = _mm256_loadu_si256((const __m256i *)g); \
        __m256i lo2 = _mm256_and_si256(j == 0 ? cv : j == 1 ? _mm256_srli_epi16(cv, 2) : j == 2 ? _mm256_srli_epi16(cv, 4) : _mm256_srli_epi16(cv, 6), m3); \
        uint32_t p2; memcpy(&p2, g + 32 + 4 * j, 4); \
        __m256i idx = _mm256_or_si256(lo2, _mm256_slli_epi16(bits_to_bytes(p2), 2)); \
        return LUTMODE ? _mm256_shuffle_epi8(T->lut[0], idx) : idx; \
    } else { \
        __m256i nv = _mm256_loadu_si256((const __m256i *)(g + 32 * (j >> 1))); \
        __m256i nib = (j & 1) ? _mm256_and_si256(_mm256_srli_epi16(nv, 4), _mm256_set1_epi8(15)) : _mm256_and_si256(nv, _mm256_set1_epi8(15)); \
        __m256i cv = _mm256_loadu_si256((const __m256i *)(g + 64)); \
        __m256i hi = _mm256_and_si256(j == 0 ? cv : j == 1 ? _mm256_srli_epi16(cv, 2) : j == 2 ? _mm256_srli_epi16(cv, 4) : _mm256_srli_epi16(cv, 6), m3); \
        if (!LUTMODE) return _mm256_or_si256(nib, _mm256_slli_epi16(hi, 4)); \
        __m256i r = _mm256_and_si256(_mm256_shuffle_epi8(T->lut[0], nib), _mm256_cmpeq_epi8(hi, _mm256_setzero_si256())); \
        r = _mm256_or_si256(r, _mm256_and_si256(_mm256_shuffle_epi8(T->lut[1], nib), _mm256_cmpeq_epi8(hi, _mm256_set1_epi8(1)))); \
        r = _mm256_or_si256(r, _mm256_and_si256(_mm256_shuffle_epi8(T->lut[2], nib), _mm256_cmpeq_epi8(hi, _mm256_set1_epi8(2)))); \
        return _mm256_or_si256(r, _mm256_and_si256(_mm256_shuffle_epi8(T->lut[3], nib), _mm256_cmpeq_epi8(hi, _mm256_set1_epi8(3)))); \
    } }
DECODE(dec3u, 3, 0) DECODE(dec3l, 3, 1) DECODE(dec6u, 6, 0) DECODE(dec6l, 6, 1) DECODE(dec8u, 8, 0) DECODE(dec8l, 8, 1)

static inline int32_t hsum32(__m256i acc) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E)); s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1)); return _mm_cvtsi128_si32(s);
}
/* ---- the three kernels per decoder ---- */
#define KERNELS(SUF, DEC, SGN) \
static void dtc_##SUF(const uint8_t *pk, size_t gb, const float *sc, const int8_t *xq, const int32_t *sx, int off, int N, int NG, const luts *T, float sxs, float *y) { \
    const __m256i one = _mm256_set1_epi16(1); \
    for (int r = 0; r < N; r++) { const uint8_t *row = pk + (size_t)r * NG * gb; float acc = 0.f; \
        for (int g = 0; g < NG; g++) { const uint8_t *gp = row + (size_t)g * gb; __m256i a = _mm256_setzero_si256(); \
            for (int j = 0; j < 4; j++) { __m256i u = DEC(gp, j, T); __m256i xv = _mm256_loadu_si256((const __m256i *)(xq + g * G + 32 * j)); \
                a = _mm256_add_epi32(a, _mm256_madd_epi16(SGN ? _mm256_maddubs_epi16(_mm256_sign_epi8(u, u), _mm256_sign_epi8(xv, u)) : _mm256_maddubs_epi16(u, xv), one)); } \
            acc += sc[(size_t)r * NG + g] * (float)(hsum32(a) - off * sx[g]); } \
        y[r] = acc * sxs; } } \
static void expand_i8_##SUF(const uint8_t *pk, size_t gb, int off, int N, int NG, const luts *T, int8_t *W8) { \
    const __m256i o = _mm256_set1_epi8((char)off); \
    for (int r = 0; r < N; r++) for (int g = 0; g < NG; g++) { const uint8_t *gp = pk + ((size_t)r * NG + g) * gb; \
        for (int j = 0; j < 4; j++) _mm256_storeu_si256((__m256i *)(W8 + (size_t)r * NG * G + g * G + 32 * j), _mm256_sub_epi8(DEC(gp, j, T), o)); } }
KERNELS(3u, dec3u, 0) KERNELS(3l, dec3l, 0) KERNELS(6u, dec6u, 0) KERNELS(6l, dec6l, 0) KERNELS(8u, dec8u, 1) KERNELS(8l, dec8l, 1)

static void gemv_i8(const int8_t *W8, const float *sc, const int8_t *xq, const int32_t *sx, int N, int NG, float sxs, float *y) {
    (void)sx; const __m256i one = _mm256_set1_epi16(1);
    for (int r = 0; r < N; r++) { float acc = 0.f; const int8_t *w = W8 + (size_t)r * NG * G;
        for (int g = 0; g < NG; g++) { __m256i a = _mm256_setzero_si256();
            for (int j = 0; j < 4; j++) { __m256i wv = _mm256_loadu_si256((const __m256i *)(w + g * G + 32 * j)), xv = _mm256_loadu_si256((const __m256i *)(xq + g * G + 32 * j));
                a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(wv, wv), _mm256_sign_epi8(xv, wv)), one)); }
            acc += sc[(size_t)r * NG + g] * (float)hsum32(a); }
        y[r] = acc * sxs; } }
static void expand_f32(const int8_t *W8, const float *sc, int N, int NG, float *Wf) {
    for (int r = 0; r < N; r++) for (int g = 0; g < NG; g++) { float s = sc[(size_t)r * NG + g]; const int8_t *w = W8 + ((size_t)r * NG + g) * G; float *d = Wf + ((size_t)r * NG + g) * G;
        for (int k = 0; k < G; k += 8) _mm256_storeu_ps(d + k, _mm256_mul_ps(_mm256_set1_ps(s), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(w + k)))))); } }
static void gemv_f32(const float *Wf, const float *x, int N, int K, float *y) {
    for (int r = 0; r < N; r++) { __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(); const float *w = Wf + (size_t)r * K;
        for (int k = 0; k < K; k += 16) { a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k), _mm256_loadu_ps(x + k), a0); a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 8), _mm256_loadu_ps(x + k + 8), a1); }
        a0 = _mm256_add_ps(a0, a1); __m128 s = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1)); s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s); y[r] = _mm_cvtss_f32(s); } }

/* distribution-placed levels: 1-D Lloyd on a histogram of RMS-normalized weights (same method as ln_retain's k / z modes) */
#define NB 4096
#define LIM 8.0f
static int learn(const double *hist, int bits, int zero, float *lev) {
    int K = 1 << bits; double tot = 0; for (int b = 0; b < NB; b++) tot += hist[b]; const float bw = 2 * LIM / NB;
    if (!zero) {
        double cum = 0; int bi = 0; for (int i = 0; i < K; i++) { double tgt = (i + 0.5) / K * tot; while (bi < NB - 1 && cum + hist[bi] < tgt) cum += hist[bi++]; lev[i] = (bi + 0.5f) * bw - LIM; }
        for (int it = 0; it < 80; it++) { double sw[260] = {0}, sx[260] = {0}; int cur = 0;
            for (int b = 0; b < NB; b++) { float x = (b + 0.5f) * bw - LIM; while (cur < K - 1 && fabsf(x - lev[cur + 1]) < fabsf(x - lev[cur])) cur++; sw[cur] += hist[b]; sx[cur] += hist[b] * x; }
            for (int i = 0; i < K; i++) if (sw[i] > 0) lev[i] = (float)(sx[i] / sw[i]); }
        return K;
    }
    int P = (K - 2) / 2; double fh[NB / 2]; for (int b = 0; b < NB / 2; b++) fh[b] = hist[NB / 2 + b] + hist[NB / 2 - 1 - b];
    double ft = 0; for (int b = 0; b < NB / 2; b++) ft += fh[b]; float m[130]; m[0] = 0; double cum = 0; int bi = 0;
    for (int i = 1; i <= P; i++) { double tgt = (i - 0.5) / P * ft; while (bi < NB / 2 - 1 && cum + fh[bi] < tgt) cum += fh[bi++]; m[i] = (bi + 0.5f) * bw; }
    for (int it = 0; it < 80; it++) { double sw[130] = {0}, sx[130] = {0}; int cur = 0;
        for (int b = 0; b < NB / 2; b++) { float x = (b + 0.5f) * bw; while (cur < P && fabsf(x - m[cur + 1]) < fabsf(x - m[cur])) cur++; sw[cur] += fh[b]; sx[cur] += fh[b] * x; }
        for (int i = 1; i <= P; i++) if (sw[i] > 0) m[i] = (float)(sx[i] / sw[i]); }
    for (int i = 0; i < P; i++) { lev[i] = -m[P - i]; lev[P + 1 + i] = m[1 + i]; } lev[P] = 0; return 2 * P + 1;
}

int main(int argc, char **argv) {
    const char *ck = NULL, *leaf = "in_proj"; int layer = 0, bits = 3, reps = 5; char mode = 'u';
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--ckpt") && i + 1 < argc) ck = argv[++i]; else if (!strcmp(argv[i], "--layer") && i + 1 < argc) layer = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--leaf") && i + 1 < argc) leaf = argv[++i]; else if (!strcmp(argv[i], "--bits") && i + 1 < argc) bits = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--levels") && i + 1 < argc) mode = argv[++i][0]; else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
    }
    if (!ck || (bits != 3 && bits != 6 && bits != 8) || (mode != 'u' && mode != 'k' && mode != 'z')) { fprintf(stderr, "usage: dtc_h2h --ckpt DIR [--layer L] [--leaf in_proj|out_proj] --bits 3|6|8 --levels u|k|z [--reps N]\n"); return 1; }
    nemo_checkpoint cp; if (nemo_checkpoint_open(&cp, ck)) { fprintf(stderr, "checkpoint open failed\n"); return 1; }
    char nm[160]; snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.%s.weight", layer, leaf);
    const nemo_tensor_info *ti = nemo_find(&cp, nm); if (!ti) { fprintf(stderr, "no %s\n", nm); return 1; }
    float *W = nemo_load_f32(&cp, ti); int K = (int)ti->shape[ti->ndim - 1], N = (int)(ti->count / (uint64_t)K), NG = K / G;
    if (K % G) { fprintf(stderr, "K not a multiple of %d\n", G); return 1; }
    int lut = mode != 'u'; int qmax = bits == 3 ? 3 : bits == 6 ? 31 : 127; size_t gb = bits == 3 ? 48 : bits == 6 ? 96 : 128;
    /* levels */
    float lev[260]; int L = 0; int8_t levi[260]; float S = 1.f; int off = bits == 8 ? 0 : (lut ? 64 : qmax); double rn = 0;
    float *rms = malloc((size_t)N * NG * 4); float *sc = malloc((size_t)N * NG * 4);
    if (lut) {
        static double hist[NB]; for (int r = 0; r < N; r++) for (int g = 0; g < NG; g++) { const float *s0 = W + (size_t)r * K + g * G; double e2 = 0; for (int k = 0; k < G; k++) e2 += (double)s0[k] * s0[k];
            float q = f16r((float)sqrt(e2 / G)); if (!(q > 0)) q = 1.f; rms[(size_t)r * NG + g] = q; for (int k = 0; k < G; k++) { int b = (int)((s0[k] / q + LIM) * (NB / (2 * LIM))); if (b < 0) b = 0; if (b >= NB) b = NB - 1; hist[b] += 1; } }
        L = learn(hist, bits, mode == 'z', lev); float mx = 0; for (int i = 0; i < L; i++) if (fabsf(lev[i]) > mx) mx = fabsf(lev[i]);
        S = (bits == 8 ? 127.f : 63.f) / mx; for (int i = 0; i < L; i++) levi[i] = (int8_t)lrintf(lev[i] * S);
        for (size_t i = 0; i < (size_t)N * NG; i++) sc[i] = rms[i] / S;
    }
    /* quantize + pack */
    uint8_t *pk = calloc((size_t)N * NG, gb); double en = 0, ed = 0; int8_t *code_lev = malloc(G);
    for (int r = 0; r < N; r++) for (int g = 0; g < NG; g++) {
        const float *s0 = W + (size_t)r * K + g * G; uint8_t *gp = pk + ((size_t)r * NG + g) * gb; uint8_t idx[G]; float s;
        if (!lut) { float m = 0; for (int k = 0; k < G; k++) if (fabsf(s0[k]) > m) m = fabsf(s0[k]); s = m > 0 ? f16r(m / qmax) : 1.f; sc[(size_t)r * NG + g] = s;
            for (int k = 0; k < G; k++) { float q = rintf(s0[k] / s); if (q > qmax) q = qmax; if (q < -qmax) q = -qmax; idx[k] = (uint8_t)(bits == 8 ? (int)q : (int)q + qmax); code_lev[k] = (int8_t)q; } }
        else { s = rms[(size_t)r * NG + g]; for (int k = 0; k < G; k++) { float v = s0[k] / s; int best = 0; float bd = 1e30f; for (int i = 0; i < L; i++) { float d = fabsf(v - lev[i]); if (d < bd) { bd = d; best = i; } } idx[k] = (uint8_t)best; code_lev[k] = levi[best]; } }
        if (bits == 8) { for (int k = 0; k < G; k++) gp[k] = idx[k]; }
        else if (bits == 3) { for (int k = 0; k < G; k++) { int s2 = k >> 5, p = k & 31; gp[p] |= (uint8_t)((idx[k] & 3) << (2 * s2)); if ((idx[k] >> 2) & 1) gp[32 + (k >> 3)] |= (uint8_t)(1u << (k & 7)); } }
        else for (int k = 0; k < G; k++) { int blk = k >> 6, w = k & 63, half = w >> 5, pos = w & 31; uint8_t *nb2 = gp + blk * 32 + pos; if (half) *nb2 |= (uint8_t)((idx[k] & 15) << 4); else *nb2 |= (uint8_t)(idx[k] & 15);
            { int s2 = k >> 5, p = k & 31; gp[64 + p] |= (uint8_t)(((idx[k] >> 4) & 3) << (2 * s2)); } }
        float sc_g = sc[(size_t)r * NG + g]; for (int k = 0; k < G; k++) { double d = (double)s0[k] - (double)code_lev[k] * sc_g; en += d * d; ed += (double)s0[k] * s0[k]; }
    }
    (void)rn;
    luts T; { uint8_t t[16][16]; memset(t, 0, sizeof t);
        if (lut) for (int i = 0; i < L; i++) t[i >> 4][i & 15] = (uint8_t)(bits == 8 ? (int)(uint8_t)levi[i] : levi[i] + 64);
        for (int h = 0; h < 16; h++) T.lut[h] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)t[h])); }
    /* activation: realistic outlier-bearing vector (fixed seed), quantized once per token */
    float *x = malloc(K * 4); int8_t *xq = malloc(K); int32_t *sx = malloc(NG * 4); uint64_t rs = 88172645463325252ull;
    for (int k = 0; k < K; k++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; double u = (rs >> 11) * (1.0 / 9007199254740992.0); rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; double v = (rs >> 11) * (1.0 / 9007199254740992.0);
        x[k] = (float)(sqrt(-2 * log(u + 1e-12)) * cos(6.283185307179586 * v)) * (1.f + (k % 97 == 0) * 6.f); }
    float mxa = 0; for (int k = 0; k < K; k++) if (fabsf(x[k]) > mxa) mxa = fabsf(x[k]);
    float sxs = mxa / 127.f; for (int k = 0; k < K; k++) { float q = rintf(x[k] / sxs); xq[k] = (int8_t)(q > 127 ? 127 : q < -127 ? -127 : q); }
    for (int g = 0; g < NG; g++) { int s = 0; for (int k = 0; k < G; k++) s += xq[g * G + k]; sx[g] = s; }
    size_t Wn = (size_t)N * K; int8_t *W8 = malloc(Wn); float *Wf = malloc(Wn * 4);
    float *y_d = malloc(N * 4), *y_i = malloc(N * 4), *y_f = malloc(N * 4), *y_ri = malloc(N * 4), *y_rf = malloc(N * 4);
    #define BY(F, ARGS) do { if (bits == 3) { if (lut) F##_3l ARGS; else F##_3u ARGS; } else if (bits == 6) { if (lut) F##_6l ARGS; else F##_6u ARGS; } else { if (lut) F##_8l ARGS; else F##_8u ARGS; } } while (0)
    #define RUN_DTC BY(dtc, (pk, gb, sc, xq, sx, off, N, NG, &T, sxs, y_d))
    #define RUN_EXP BY(expand_i8, (pk, gb, off, N, NG, &T, W8))
    double *td = malloc(reps * 8), *te = malloc(reps * 8), *ti8 = malloc(reps * 8), *tef = malloc(reps * 8), *tf = malloc(reps * 8), *tri = malloc(reps * 8), *trf = malloc(reps * 8);
    RUN_DTC; RUN_EXP; gemv_i8(W8, sc, xq, sx, N, NG, sxs, y_i); expand_f32(W8, sc, N, NG, Wf); gemv_f32(Wf, x, N, K, y_f);   /* warm-up + resident copies */
    gemv_i8(W8, sc, xq, sx, N, NG, sxs, y_ri); gemv_f32(Wf, x, N, K, y_rf);
    for (int rp = 0; rp < reps; rp++) {
        double t0 = now_s(); RUN_DTC; td[rp] = now_s() - t0;
        t0 = now_s(); RUN_EXP; te[rp] = now_s() - t0; t0 = now_s(); gemv_i8(W8, sc, xq, sx, N, NG, sxs, y_i); ti8[rp] = now_s() - t0;
        t0 = now_s(); expand_f32(W8, sc, N, NG, Wf); tef[rp] = now_s() - t0; t0 = now_s(); gemv_f32(Wf, x, N, K, y_f); tf[rp] = now_s() - t0;
        t0 = now_s(); gemv_i8(W8, sc, xq, sx, N, NG, sxs, y_ri); tri[rp] = now_s() - t0; t0 = now_s(); gemv_f32(Wf, x, N, K, y_rf); trf[rp] = now_s() - t0;
    }
    #define MED(a) (qsort(a, reps, 8, cmpd), a[reps / 2])
    double mtd = MED(td), mte = MED(te), mti = MED(ti8), mtef = MED(tef), mtf = MED(tf), mtri = MED(tri), mtrf = MED(trf);
    double dn = 0, dd = 0; for (int r = 0; r < N; r++) { double d = (double)y_d[r] - y_f[r]; dn += d * d; dd += (double)y_f[r] * y_f[r]; }
    /* same dense fp32 GEMV, but fed the DEQUANTIZED int8 activations (xq * sxs): isolates float rounding from the activation quantization */
    float *xdq = malloc(K * 4), *y_fq = malloc(N * 4); for (int k = 0; k < K; k++) xdq[k] = (float)xq[k] * sxs; gemv_f32(Wf, xdq, N, K, y_fq);
    double qn = 0, qd = 0; for (int r = 0; r < N; r++) { double d = (double)y_d[r] - y_fq[r]; qn += d * d; qd += (double)y_fq[r] * y_fq[r]; }
    uint64_t hd = fnv(y_d, N * 4), hi = fnv(y_i, N * 4), hr = fnv(y_ri, N * 4), hf = fnv(y_f, N * 4);
    const char *mn = mode == 'u' ? "uniform" : mode == 'k' ? "placed free levels" : "placed zero-exact levels";
    printf("layer %d %s  %d x %d  %d-bit %s  g%d f16 scale | weight rel L2 %.4f | packed %.1f MiB = %.3f bpw complete (codes + f16 scale%s)\n", layer, leaf, N, K, bits, mn, G,
           sqrt(en / ed), (double)N * NG * gb / 1048576.0 + (lut ? 0 : 0), (gb * 8.0 + 16.0) / G, lut ? "; +<=64 table bytes per layer" : "");
    printf("  timings (median of %d, single thread, real-world, machine shared with other jobs), ms per matvec:\n", reps);
    printf("    DTC on packed codes, no expansion        : %9.2f   (%.2f Gweights/s)\n", mtd * 1e3, (double)Wn / mtd / 1e9);
    printf("    expand to int8 (per call)                : %9.2f\n    + int8 GEMV on the expanded matrix       : %9.2f   => decode-then-GEMV total %9.2f  (%.2fx DTC)\n", mte * 1e3, mti * 1e3, (mte + mti) * 1e3, (mte + mti) / mtd);
    printf("    expand to fp32 (per call)                : %9.2f\n    + fp32 FMA GEMV (float activations)      : %9.2f   => traditional total %9.2f  (%.2fx DTC)\n", mtef * 1e3, mtf * 1e3, (mtef + mtf) * 1e3, (mtef + mtf) / mtd);
    printf("    resident int8 GEMV (needs %.0f MiB card)   : %9.2f   (%.2fx DTC)\n    resident fp32 GEMV (needs %.0f MiB card)   : %9.2f   (%.2fx DTC)\n", Wn / 1048576.0, mtri * 1e3, mtri / mtd, Wn * 4 / 1048576.0, mtrf * 1e3, mtrf / mtd);
    printf("  bytes read per matvec: DTC %.1f MiB (codes) + %.2f MiB (f16 scales) | resident int8 %.1f MiB | resident fp32 %.1f MiB (the expanded copies must be resident or rebuilt every call)\n", (double)N * NG * gb / 1048576.0, (double)N * NG * 2 / 1048576.0, Wn / 1048576.0, Wn * 4 / 1048576.0);
    printf("  output hashes (FNV-1a of the %d float outputs): DTC %016llx | expand-i8 GEMV %016llx | resident-i8 %016llx | %s\n", N, (unsigned long long)hd, (unsigned long long)hi, (unsigned long long)hr, (hd == hi && hd == hr) ? "MATCH (bit-identical)" : "MISMATCH");
    printf("  fp32-GEMV output hash %016llx (float activations; differs from DTC by activation int8 rounding: rel L2 %.5f)\n", (unsigned long long)hf, sqrt(dn / dd));
    printf("  dense fp32 GEMV on the same dequantized weights AND dequantized int8 activations: DTC differs by rel L2 %.2e (float rounding only)\n", sqrt(qn / qd));
    return (hd == hi && hd == hr) ? 0 : 3;
}
