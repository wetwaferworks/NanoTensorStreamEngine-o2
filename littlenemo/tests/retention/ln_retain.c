/* ln_retain.c - Little Nemo retention probe, pure C.
 *
 * Teacher-forced retention battery for the NanoTensor packs. A fork of
 * littlenemo/expand/ln_sens.c (the CIC-39 sensitivity probe) with the
 * same layer-major evaluator and the same weight sources (A original
 * bf16, B decoded pack, R decoded pack plus refinement), extended for
 * the 2026-11-27 retention battery:
 *
 *   - per item: gold negative log-likelihood, whether greedy picks every
 *     gold token, the rank and log-probability of the first gold token,
 *     the top five first tokens with their probabilities (is the right
 *     answer still competitive), and the end-of-turn log-probability
 *     right after the gold answer (the termination lane: does the model
 *     want to stop once it has answered);
 *   - the spec "head8" scores a configuration through an int8 per-row
 *     lm_head built exactly as the CUDA lane builds it (accel/nemo_gpu.c:
 *     scale = max|w| / 127, lrintf, clamp to +-127), so the bf16 head
 *     and the CUDA lane's int8 head can be compared with everything else
 *     held fixed (Gizmo's higher-precision-head test);
 *   - "class:<leaf>" puts one tensor class back to the original weights
 *     in every layer (in_proj, out_proj, up_proj, down_proj, attn);
 *   - --set takes a comma list; prompts may carry \n escapes; longer
 *     items (long-context recall) are allowed;
 *   - only the residual streams a later configuration starts from are
 *     cached, so a few thousand tokens fit in RAM.
 *
 * Determinism is the parent's: fixed-order dot products, threads only
 * split rows or items, so --hash is identical at any thread count.
 *
 * Usage: as ln_sens (see there), output columns are documented in
 * littlenemo/tests/retention/README.md.
 *
 * Direction by JD. Co-implementation by Cortana, built with Grok Bot
 * by SpaceX.
 */
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

#include "attn.h"
#include "forward.h"
#include "loader.h"
#include "mamba.h"
#include "nn.h"
#include "pool.h"
#include "tokenizer.h"

#define H NEMO_HIDDEN
#define NL NEMO_LAYERS
#define VOCAB NEMO_VOCAB
#define PROJ 22656
#define INNER 10240
#define MLPD 15680
#define NQ 40
#define NKV 8
#define AD 128
#define EPS 1e-5f
#define MAXITEMS 512
#define MAXTOK 1600

/* ---------------- small utilities ---------------- */

static double now_s(void) {
#ifdef _WIN32
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
#endif
}

static void sleep_s(int s) {
#ifdef _WIN32
    Sleep((DWORD)s * 1000);
#else
    sleep((unsigned)s);
#endif
}

static uint64_t fnv(const void *p, size_t n, uint64_t h) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
#define FNV_SEED 14695981039346656037ull

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "ln_retain: out of memory (%zu bytes)\n", n); exit(3); }
    return p;
}

static const char *g_pause = NULL;
static void pause_gate(void) {
    if (!g_pause) return;
    int said = 0;
    for (;;) {
        FILE *f = fopen(g_pause, "rb");
        if (!f) break;
        fclose(f);
        if (!said) { fprintf(stderr, "ln_sens: paused (%s present)\n", g_pause); said = 1; }
        sleep_s(30);
    }
    if (said) fprintf(stderr, "ln_sens: resumed\n");
}

/* ---------------- blocked GEMM: Y[t][r] = sum_c W[r][c] X[t][c] -------- */

typedef struct {
    const float *W, *X;
    float *Y;
    int R, C, T;
} gemm_ctx;

static inline float hsum8(__m256 v) {
    float a[8];
    _mm256_storeu_ps(a, v);
    return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
}

/* One row against up to four tokens; each (row, token) sum is its own
 * accumulator, so grouping never changes a result. */
static void dot_row(const float *w, const float *X, int C, int t0, int nt,
                    float *out) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    const float *x0 = X + (size_t)t0 * C;
    const float *x1 = x0 + C, *x2 = x1 + C, *x3 = x2 + C;
    if (nt == 4) {
        for (int c = 0; c < C; c += 8) {
            __m256 wv = _mm256_loadu_ps(w + c);
            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + c), a0);
            a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + c), a1);
            a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + c), a2);
            a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + c), a3);
        }
        out[0] = hsum8(a0); out[1] = hsum8(a1); out[2] = hsum8(a2); out[3] = hsum8(a3);
        return;
    }
    for (int k = 0; k < nt; k++) {
        const float *xk = X + (size_t)(t0 + k) * C;
        __m256 a = _mm256_setzero_ps();
        for (int c = 0; c < C; c += 8)
            a = _mm256_fmadd_ps(_mm256_loadu_ps(w + c), _mm256_loadu_ps(xk + c), a);
        out[k] = hsum8(a);
    }
}

#define TB 32
static void gemm_chunk(void *vctx, int begin, int end) {
    gemm_ctx *g = (gemm_ctx *)vctx;
    float o[4];
    for (int tb = 0; tb < g->T; tb += TB) {
        int te = tb + TB < g->T ? tb + TB : g->T;
        for (int r = begin; r < end; r++) {
            const float *w = g->W + (size_t)r * g->C;
            for (int t = tb; t < te; t += 4) {
                int nt = te - t < 4 ? te - t : 4;
                dot_row(w, g->X, g->C, t, nt, o);
                for (int k = 0; k < nt; k++) g->Y[(size_t)(t + k) * g->R + r] = o[k];
            }
        }
    }
}

static nemo_pool g_pool;
static void gemm(const float *W, const float *X, float *Y, int R, int C, int T) {
    gemm_ctx g = {W, X, Y, R, C, T};
    nemo_pool_for(&g_pool, R, gemm_chunk, &g);
}

/* ---------------- refinement pack reader (v3 PQ d4) ---------------- */

typedef struct {
    FILE *s;
    uint64_t header, nblocks;
    int nt;
    char (*name)[256];
    uint64_t *b0, *nb;
    FILE *bk;
    uint64_t book_hdr;
} rpack;

static int rd32(FILE *f, uint32_t *v) { uint8_t b[4]; if (fread(b, 1, 4, f) != 4) return -1; *v = b[0] | (b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24); return 0; }
static int rd64(FILE *f, uint64_t *v) { uint32_t lo, hi; if (rd32(f, &lo) || rd32(f, &hi)) return -1; *v = lo | ((uint64_t)hi << 32); return 0; }

static int rpack_open(rpack *k, const char *path) {
    memset(k, 0, sizeof *k);
    k->s = fopen(path, "rb");
    if (!k->s) { fprintf(stderr, "cannot open %s\n", path); return -1; }
    char mg[4]; uint32_t ver, block, entries, nseg, flags, pq; uint64_t total, gen, sg;
    if (fread(mg, 1, 4, k->s) != 4 || memcmp(mg, "NQ2\0", 4) || rd32(k->s, &ver) || ver != 3
        || rd32(k->s, &block) || rd32(k->s, &entries) || rd64(k->s, &total) || rd64(k->s, &k->nblocks)
        || rd32(k->s, &nseg) || block != 256 || entries != 256) return -1;
    for (uint32_t i = 0; i < nseg; i++) if (rd64(k->s, &sg)) return -1;
    if (rd64(k->s, &gen) || rd32(k->s, &flags) || flags != 1u || rd32(k->s, &pq) || pq != 4) {
        fprintf(stderr, "%s: need a PQ d4 per-tensor v3 pack\n", path); return -1;
    }
    k->header = (uint64_t)ftello(k->s);
    char mp[1200]; snprintf(mp, sizeof mp, "%s", path);
    size_t L = strlen(mp);
    if (L < 5 || strcmp(mp + L - 4, ".nq2")) return -1;
    if (L - 4 + sizeof ".nq2manifest" > sizeof mp) return -1;
    memcpy(mp + L - 4, ".nq2manifest", sizeof ".nq2manifest");
    FILE *m = fopen(mp, "r");
    if (!m) { fprintf(stderr, "manifest %s missing\n", mp); return -1; }
    char line[1200]; unsigned long long mgen; int nt;
    if (!fgets(line, sizeof line, m) || !fgets(line, sizeof line, m) || sscanf(line, "generation %llx", &mgen) != 1
        || mgen != gen || !fgets(line, sizeof line, m) || sscanf(line, "tensors %d", &nt) != 1 || nt != (int)nseg) {
        fclose(m); fprintf(stderr, "manifest does not describe %s\n", path); return -1;
    }
    k->nt = nt;
    k->name = xmalloc(sizeof(*k->name) * (size_t)nt);
    k->b0 = xmalloc(8 * (size_t)nt); k->nb = xmalloc(8 * (size_t)nt);
    for (int i = 0; i < nt; i++) {
        unsigned long long b0, nb, sd, bd; unsigned blk; char kind[16];
        if (!fgets(line, sizeof line, m) || sscanf(line, "tensor %255s %llu %llu %u %llx %llx %15s", k->name[i], &b0, &nb, &blk, &sd, &bd, kind) != 7) {
            fclose(m); return -1;
        }
        k->b0[i] = b0; k->nb[i] = nb;
    }
    fclose(m);
    if (L - 4 + sizeof ".nq2book" > sizeof mp) return -1;
    memcpy(mp + L - 4, ".nq2book", sizeof ".nq2book");
    k->bk = fopen(mp, "rb");
    if (!k->bk) { fprintf(stderr, "book %s missing\n", mp); return -1; }
    k->book_hdr = 4 + 4 + 4 + 4 + 4 + 8 + 4;
    return 0;
}

/* Decode tensor `name` and add it into dst[count] (bf16-rounded decode,
 * exactly the FULL kernel's weight). Returns 0, 1 if absent, -1 on error. */
static float bfr(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) u = 0x7fc00000u;
    else { u += 0x7fffu + ((u >> 16) & 1u); u &= 0xffff0000u; }
    memcpy(&f, &u, 4); return f;
}
static float h2f(uint16_t h) {
    uint32_t sgn = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u, u;
    if (e == 0) { float f = (float)m * 5.9604644775390625e-8f; memcpy(&u, &f, 4); u |= sgn; }
    else if (e == 31) u = sgn | 0x7f800000u | (m << 13);
    else u = sgn | ((e + 112u) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
}
static int rpack_add(rpack *k, const char *name, float *dst, uint64_t count) {
    int i = -1;
    for (int j = 0; j < k->nt; j++) if (!strcmp(k->name[j], name)) { i = j; break; }
    if (i < 0) return 1;
    uint64_t nb = k->nb[i];
    if (nb * 256 != count) { fprintf(stderr, "%s: refine geometry mismatch\n", name); return -1; }
    uint8_t *idx = xmalloc((size_t)nb * 64);
    uint16_t *mn = xmalloc((size_t)nb * 2), *sc = xmalloc((size_t)nb * 2);
    float *book = xmalloc(256 * 256 * sizeof(float));
    int ok = fseeko(k->s, (off_t)(k->header + k->b0[i] * 64), SEEK_SET) == 0 && fread(idx, 1, nb * 64, k->s) == nb * 64
          && fseeko(k->s, (off_t)(k->header + k->nblocks * 64 + 2 * k->b0[i]), SEEK_SET) == 0 && fread(mn, 2, nb, k->s) == nb
          && fseeko(k->s, (off_t)(k->header + k->nblocks * 66 + 2 * k->b0[i]), SEEK_SET) == 0 && fread(sc, 2, nb, k->s) == nb
          && fseeko(k->bk, (off_t)(k->book_hdr + (uint64_t)i * 256 * 256 * 4), SEEK_SET) == 0 && fread(book, 4, 65536, k->bk) == 65536;
    if (ok) {
        for (uint64_t b = 0; b < nb; b++) {
            float m = h2f(mn[b]), c = h2f(sc[b]);
            for (int sub = 0; sub < 64; sub++) {
                const float *q = book + ((size_t)sub * 256 + idx[b * 64 + sub]) * 4;
                float *d = dst + b * 256 + sub * 4;
                for (int t = 0; t < 4; t++) { volatile float pr = c * q[t]; volatile float s = m + pr; d[t] += bfr(s); }
            }
        }
    }
    free(idx); free(mn); free(sc); free(book);
    return ok ? 0 : -1;
}

/* ---------------- configuration ---------------- */

static const char *leaf_of(char t, int j) {
    if (t == 'M') return j == 0 ? "in_proj" : j == 1 ? "out_proj" : NULL;
    if (t == '-') return j == 0 ? "up_proj" : j == 1 ? "down_proj" : NULL;
    static const char *a[4] = {"q_proj", "k_proj", "v_proj", "o_proj"};
    return j < 4 ? a[j] : NULL;
}
static int nslots(char t) { return t == '*' ? 4 : 2; }

typedef struct { char name[96]; unsigned char src[NL][4]; int head8; } config;   /* 0 B, 1 A, 2 R */

/* Quantized or partial restores of the original weights (src codes 64 and up):
 *   q<bits>:<spec>[:<slice>]  original weights rounded to <bits> (8 = int8 per-row absmax, the
 *                             scheme of the CUDA int8 head; 2..7 = absmax groups of 128 per row)
 *   a:<spec>:<slice>          original bf16 values in the slice only, packed elsewhere
 * <spec> is class:<leaf> or L<n>.<leaf>; <slice> picks rows of a Mamba in_proj:
 * z, x, B, C, dt, BC, BCdt (full tensor when absent). src = 64 + slice * 16 + bits (bits 16 = exact). */
static const struct { const char *n; int lo, hi; } g_slices[8] = {
    {"all", 0, 1 << 30}, {"z", 0, 10240}, {"x", 10240, 20480}, {"B", 20480, 21504},
    {"C", 21504, 22528}, {"dt", 22528, 22656}, {"BC", 20480, 22528}, {"BCdt", 20480, 22656}};
/* q-variant table: src = 64 + index. bits 2..8; gsz = weights per scale group along a row (0 = default: whole row
 * for 8 bits, 128 otherwise); smode 0 = fp32 absmax/qmax (original), 1 = f16-rounded scale, 2 = power-of-two scale
 * (shift only), 3 = f16 scale with MSE clip search. bits 16 = exact bf16 restore. */
typedef struct { int bits, gsz, smode, slice, rot; } qvar;   /* rot: orthonormal block-Hadamard rotation of each row along K before quantizing (weight-space emulation of a rotated-basis lane) */
static qvar g_qv[192]; static int g_nqv = 0;
static int g_wl2_detail = 0;
static double g_l2n = 0, g_l2d = 0;   /* weight rel-L2 accumulators (quantized rows), reset per configuration */
static int qv_find(int bits, int gsz, int smode, int slice, int rot) {
    for (int i = 0; i < g_nqv; i++) if (g_qv[i].bits == bits && g_qv[i].gsz == gsz && g_qv[i].smode == smode && g_qv[i].slice == slice && g_qv[i].rot == rot) return i;
    if (g_nqv >= 190) { fprintf(stderr, "too many q variants\n"); exit(2); }
    g_qv[g_nqv] = (qvar){bits, gsz, smode, slice, rot}; return g_nqv++;
}
static float f16r(float x) { /* round to the nearest value with an 11-bit significand (what a half-precision scale keeps) */
    if (x == 0.f) return 0.f; int e; float m = frexpf(x, &e); m = rintf(m * 2048.f) / 2048.f; return ldexpf(m, e);
}
static int parse_spec(config *c, const char *spec);
static int parse_qspec(config *c, const char *spec) {
    int bits, gsz = 0, smode = 0, rot = 0; const char *rest;
    if (spec[0] == 'a' && spec[1] == ':') { bits = 16; rest = spec + 2; }
    else {
        char *e; bits = (int)strtol(spec + 1, &e, 10); if (bits < 2 || bits > 8) return -1;
        if (*e == 'g') { gsz = (int)strtol(e + 1, &e, 10); if (gsz < 4 || gsz > 8192) return -1; }
        if (*e == 'h') { smode = 1; e++; } else if (*e == 'p') { smode = 2; e++; } else if (*e == 'm') { smode = 3; e++; } else if (*e == 'k') { smode = 4; e++; } else if (*e == 'z') { smode = 5; e++; } else if (*e == 'a') { smode = 6; e++; } else if (*e == 'b') { smode = 7; e++; }
        if (*e == 'r') { rot = 1; e++; }
        if (*e != ':') return -1; rest = e + 1;
    }
    char buf[128]; snprintf(buf, sizeof buf, "%s", rest);
    int slice = 0;
    char *colon = strrchr(buf, ':');   /* a trailing :<slice> (class:<leaf> alone is not a slice) */
    if (colon) {
        int k; for (k = 1; k < 8; k++) if (!strcmp(colon + 1, g_slices[k].n)) break;
        if (k < 8) { slice = k; *colon = 0; }
    }
    config t; memset(&t, 0, sizeof t);
    if (parse_spec(&t, buf)) return -1;
    int idx = qv_find(bits == 16 ? 0 : bits, gsz, smode, slice, bits == 16 ? 0 : rot);
    for (int l = 0; l < NL; l++) for (int j = 0; j < 4; j++)
        if (t.src[l][j] == 1) c->src[l][j] = (unsigned char)(64 + idx);
    return 0;
}

static int parse_spec(config *c, const char *spec) {
    if (!strcmp(spec, "base")) return 0;
    if ((spec[0] == 'q' && spec[1] >= '2' && spec[1] <= '8') || (spec[0] == 'a' && spec[1] == ':')) return parse_qspec(c, spec);
    if (!strcmp(spec, "head8")) { c->head8 = 1; return 0; }
    if (!strncmp(spec, "class:", 6)) {
        const char *leaf = spec + 6; int hit = 0;
        for (int l = 0; l < NL; l++) {
            char t = nemo_layer_type(l);
            for (int j = 0; j < nslots(t); j++)
                if (!strcmp(leaf, leaf_of(t, j)) || (!strcmp(leaf, "attn") && t == '*')) { c->src[l][j] = 1; hit = 1; }
        }
        return hit ? 0 : -1;
    }
    if (!strcmp(spec, "ref")) {
        for (int l = 0; l < NL; l++) for (int j = 0; j < 4; j++) c->src[l][j] = 1;
        return 0;
    }
    int code;
    if (spec[0] == 'L') code = 1; else if (spec[0] == 'R') code = 2; else return -1;
    char *e; long l = strtol(spec + 1, &e, 10);
    if (e == spec + 1 || l < 0 || l >= NL) return -1;
    char t = nemo_layer_type((int)l);
    if (*e == 0) { for (int j = 0; j < nslots(t); j++) c->src[l][j] = (unsigned char)code; return 0; }
    if (*e != '.') return -1;
    for (int j = 0; j < nslots(t); j++) if (!strcmp(e + 1, leaf_of(t, j))) { c->src[l][j] = (unsigned char)code; return 0; }
    return -1;
}

/* ---------------- probe items ---------------- */

typedef struct {
    char id[40], set[16], cat[24], answer[160];
    int n, ans0, nans;         /* tokens, first answer token index, answer length */
    int ids[MAXTOK];
    int t0;                    /* offset into the global token list */
} item;

static item g_items[MAXITEMS];
static int g_nitems, g_T;

/* ---------------- model pieces ---------------- */

static nemo_checkpoint g_A, g_B;
static rpack g_R; static int g_have_R;
static int g_layers = NL;

static float *load_f32_from(const nemo_checkpoint *cp, const char *name, uint64_t *count) {
    const nemo_tensor_info *t = nemo_find(cp, name);
    if (!t) { fprintf(stderr, "tensor %s missing\n", name); exit(4); }
    float *f = nemo_load_f32(cp, t);
    if (!f) { fprintf(stderr, "tensor %s failed to load\n", name); exit(4); }
    if (count) *count = t->count;
    return f;
}

/* Orthonormal Walsh-Hadamard transform of each BH-block of a row (self-inverse). BH = 128, else 64, else 32 (the largest that divides K). */
static void rot_rows(float *a, int lo, int hi, int cols) {
    int bh = cols % 128 == 0 ? 128 : cols % 64 == 0 ? 64 : cols % 32 == 0 ? 32 : 0;
    if (!bh) { fprintf(stderr, "rotation: K=%d has no power-of-two block of 32..128\n", cols); exit(4); }
    float nrm = 1.0f / sqrtf((float)bh);
    for (int r = lo; r < hi; r++) for (int c0 = 0; c0 < cols; c0 += bh) {
        float *x = a + (size_t)r * cols + c0;
        for (int h = 1; h < bh; h <<= 1) for (int i = 0; i < bh; i += h << 1) for (int j = i; j < i + h; j++) { float u = x[j], v = x[j + h]; x[j] = u + v; x[j + h] = u - v; }
        for (int i = 0; i < bh; i++) x[i] *= nrm;
    }
}
/* A projection in fp32 from its configured source. */
/* Distribution-placed levels (smode 4 'k', 5 'z'): RMS frame per group of g weights (scale = group RMS rounded to a half-precision
 * significand), levels learned per tensor by 1-D Lloyd on a histogram of the RMS-normalized weights. 'k': 2^bits free levels.
 * 'z': 2^bits - 1 levels symmetric about an exact zero (the spare code is unused). Reconstruction = rms_g * level[code]. */
#define CB_NB 4096
#define CB_LIM 8.0f
static void quant_cb(float *w, const float *a, int lo, int hi, int cols, const qvar *qv, int bits) {
    int g = qv->gsz ? qv->gsz : 128, K = 1 << bits, zero = qv->smode == 5 || qv->smode == 7, amax = qv->smode >= 6;
    const float LIMV = amax ? 1.0f : CB_LIM;   /* amax frame: group absmax -> every value in [-1, 1], top level pinned to +-1 */
    static double hist[CB_NB]; memset(hist, 0, sizeof hist);
    float *rm = xmalloc((size_t)(hi - lo) * (size_t)((cols + g - 1) / g) * 4); size_t ng = 0, nzero = 0;
    for (int r = lo; r < hi; r++) for (int c0 = 0; c0 < cols; c0 += g) {
        int n = c0 + g <= cols ? g : cols - c0; double e2 = 0; const float *s0 = a + (size_t)r * cols + c0;
        float mxa = 0.f; for (int k = 0; k < n; k++) { e2 += (double)s0[k] * s0[k]; if (fabsf(s0[k]) > mxa) mxa = fabsf(s0[k]); }
        float rms = f16r(amax ? mxa : (float)sqrt(e2 / n)); if (!(rms > 0.f)) { rms = 0.f; nzero++; }   /* an all-zero group keeps scale 0 and decodes to exact zeros (it must not feed the level histogram) */
        rm[ng++] = rms; if (rms == 0.f) continue;
        for (int k = 0; k < n; k++) { float v = s0[k] / rms; int b = (int)((v + LIMV) * (CB_NB / (2 * LIMV))); if (b < 0) b = 0; if (b >= CB_NB) b = CB_NB - 1; hist[b] += 1.0; }
    }
    double tot = 0; for (int b = 0; b < CB_NB; b++) tot += hist[b];
    float lev[260]; int L;   /* sorted ascending */
    if (!zero) {
        L = K; double cum = 0; int bi = 0;
        for (int i = 0; i < K; i++) { double tgt = (i + 0.5) / K * tot; while (bi < CB_NB - 1 && cum + hist[bi] < tgt) cum += hist[bi++]; lev[i] = ((float)bi + 0.5f) * (2 * LIMV / CB_NB) - LIMV; }
        for (int it = 0; it < 60; it++) {
            double sw[260], sx[260]; memset(sw, 0, sizeof sw); memset(sx, 0, sizeof sx); int cur = 0;
            for (int b = 0; b < CB_NB; b++) { float x = ((float)b + 0.5f) * (2 * LIMV / CB_NB) - LIMV; while (cur < K - 1 && fabsf(x - lev[cur + 1]) < fabsf(x - lev[cur])) cur++; sw[cur] += hist[b]; sx[cur] += hist[b] * x; }
            for (int i = 0; i < K; i++) if (sw[i] > 0) lev[i] = (float)(sx[i] / sw[i]);
            if (amax) { lev[0] = -1.f; lev[K - 1] = 1.f; }
        }
    } else {
        int P = (K - 2) / 2; L = 2 * P + 1;   /* positive magnitudes m[1..P], zero fixed */
        static double fh[CB_NB / 2]; for (int b = 0; b < CB_NB / 2; b++) fh[b] = hist[CB_NB / 2 + b] + hist[CB_NB / 2 - 1 - b];
        float m[130]; m[0] = 0.f; double cum = 0; int bi = 0; double ft = 0; for (int b = 0; b < CB_NB / 2; b++) ft += fh[b];
        for (int i = 1; i <= P; i++) { double tgt = ((i - 0.5) / P) * ft; while (bi < CB_NB / 2 - 1 && cum + fh[bi] < tgt) cum += fh[bi++]; m[i] = ((float)bi + 0.5f) * (2 * LIMV / CB_NB); }
        for (int it = 0; it < 60; it++) {
            double sw[130], sx[130]; memset(sw, 0, sizeof sw); memset(sx, 0, sizeof sx); int cur = 0;
            for (int b = 0; b < CB_NB / 2; b++) { float x = ((float)b + 0.5f) * (2 * LIMV / CB_NB); while (cur < P && fabsf(x - m[cur + 1]) < fabsf(x - m[cur])) cur++; sw[cur] += fh[b]; sx[cur] += fh[b] * x; }
            for (int i = 1; i <= P; i++) if (sw[i] > 0) m[i] = (float)(sx[i] / sw[i]);
            if (amax) m[P] = 1.f;
            for (int i = 1; i < P; i++) if (m[i + 1] < m[i]) { float t = m[i]; m[i] = m[i + 1]; m[i + 1] = t; }
        }
        for (int i = 0; i < P; i++) { lev[i] = -m[P - i]; lev[P + 1 + i] = m[1 + i]; } lev[P] = 0.f;
    }
    static int shown = 0;
    if (shown < 12) { shown++; fprintf(stderr, "ln_retain: learned %d levels (%s, %d-bit, g%d):", L, zero ? (amax ? "zero-exact, absmax frame" : "zero-exact") : (amax ? "free, absmax frame" : "free"), bits, g); for (int i = 0; i < L && i < 17; i++) fprintf(stderr, " %.3f", lev[i]); fprintf(stderr, "%s\n", L > 17 ? " ..." : ""); }
    float th[260]; for (int i = 0; i + 1 < L; i++) th[i] = 0.5f * (lev[i] + lev[i + 1]);
    size_t gi = 0;
    for (int r = lo; r < hi; r++) for (int c0 = 0; c0 < cols; c0 += g) {
        int n = c0 + g <= cols ? g : cols - c0; float rms = rm[gi++]; const float *s0 = a + (size_t)r * cols + c0; float *dst = w + (size_t)r * cols + c0;
        if (rms == 0.f) { for (int k = 0; k < n; k++) dst[k] = 0.f; continue; }
        for (int k = 0; k < n; k++) {
            float v = s0[k] / rms; int lo2 = 0, hi2 = L - 1;
            while (lo2 < hi2) { int mid = (lo2 + hi2) / 2; if (v > th[mid]) lo2 = mid + 1; else hi2 = mid; }
            float orig = s0[k]; dst[k] = rms * lev[lo2];
            double d = (double)orig - (double)dst[k]; g_l2n += d * d; g_l2d += (double)orig * (double)orig;
        }
    }
    if (g_wl2_detail && nzero) fprintf(stderr, "wl2zero %zu all-zero groups of %zu\n", nzero, ng);
    free(rm);
}

static float *load_proj(int l, int j, int src) {
    char nm[160];
    snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.%s.weight", l, leaf_of(nemo_layer_type(l), j));
    uint64_t cnt;
    if (src == 1) return load_f32_from(&g_A, nm, &cnt);
    if (src >= 64) {
        const qvar *qv = &g_qv[src - 64]; int slice = qv->slice, bits = qv->bits; double n0 = g_l2n, d0 = g_l2d;
        const nemo_tensor_info *ti = nemo_find(&g_A, nm);
        int cols = (int)ti->shape[ti->ndim - 1], rows = (int)(ti->count / (uint64_t)cols);
        float *a = load_f32_from(&g_A, nm, &cnt);
        float *w = slice ? load_f32_from(&g_B, nm, &cnt) : a;
        int lo = slice ? g_slices[slice].lo : 0, hi = slice ? g_slices[slice].hi : rows;
        if (hi > rows) hi = rows;
        if (slice && (nemo_layer_type(l) != 'M' || j != 0)) { fprintf(stderr, "%s: row slices are for Mamba in_proj\n", nm); exit(4); }
        if (qv->rot && bits > 0) rot_rows(a, lo, hi, cols);
        if (qv->smode >= 4 && bits > 0) quant_cb(w, a, lo, hi, cols, qv, bits);
        else for (int r = lo; r < hi; r++) {
            float *dst = w + (size_t)r * cols; const float *s0 = a + (size_t)r * cols;
            if (bits == 0) { if (dst != s0) memcpy(dst, s0, (size_t)cols * 4); continue; }
            int qmax = (1 << (bits - 1)) - 1, g = qv->gsz ? qv->gsz : (bits == 8 ? cols : 128);
            for (int c0 = 0; c0 < cols; c0 += g) {
                int n = c0 + g <= cols ? g : cols - c0; float m = 0.f;
                for (int k = 0; k < n; k++) { float v = fabsf(s0[c0 + k]); if (v > m) m = v; }
                float sc = m > 0.f ? m / (float)qmax : 1.f;
                if (m > 0.f && qv->smode == 1) sc = f16r(sc);
                else if (m > 0.f && qv->smode == 2) sc = ldexpf(1.f, (int)ceilf(log2f(sc)));
                else if (m > 0.f && qv->smode == 3) {
                    float best = 1e30f, bsc = f16r(sc);
                    for (int fi = 0; fi < 10; fi++) {
                        float cs = f16r(sc * (1.0f - 0.05f * (float)fi)), err = 0.f;
                        for (int k = 0; k < n; k++) {
                            float q = rintf(s0[c0 + k] / cs); if (q > qmax) q = (float)qmax; if (q < -qmax) q = (float)-qmax;
                            float d = s0[c0 + k] - q * cs; err += d * d;
                        }
                        if (err < best) { best = err; bsc = cs; }
                    }
                    sc = bsc;
                }
                for (int k = 0; k < n; k++) {
                    float orig = s0[c0 + k], q = rintf(orig / sc);
                    if (q > qmax) q = (float)qmax;
                    if (q < -qmax) q = (float)-qmax;
                    dst[c0 + k] = q * sc;
                    { double d = (double)orig - (double)dst[c0 + k]; g_l2n += d * d; g_l2d += (double)orig * (double)orig; }
                }
            }
        }
        if (qv->rot && bits > 0) rot_rows(w, lo, hi, cols);
        if (g_wl2_detail && g_l2d > d0) fprintf(stderr, "wl2tensor %s %.5f\n", nm, sqrt((g_l2n - n0) / (g_l2d - d0)));
        if (w != a) free(a);
        return w;
    }
    float *w = load_f32_from(&g_B, nm, &cnt);
    if (src == 2) {
        char rn[176]; snprintf(rn, sizeof rn, "%s.refine", nm);
        int rc = g_have_R ? rpack_add(&g_R, rn, w, cnt) : 1;
        if (rc != 0) { fprintf(stderr, "refinement %s %s\n", rn, rc > 0 ? "not in the refine pack" : "failed"); exit(4); }
    }
    return w;
}

typedef struct {
    float *P, *Inner, *Q, *K, *V, *Mid, *Hn, *Yb;
    nemo_mamba_state *ms;     /* one per lane slot */
    nemo_attn_cache *ac;
    int nslot;
    /* per-layer small tensors */
    float *conv_w, *conv_b, *a_log, *d, *dt_bias, *gnorm_w;
    int layer, fail;
} work;
static work g_w;

static void mamba_items(void *ctx, int begin, int end) {
    work *w = (work *)ctx;
    for (int s = begin; s < end; s++) {
        nemo_mamba_state *st = &w->ms[s];
        for (int i = s; i < g_nitems; i += w->nslot) {
            memset(st->ssm_state, 0, (size_t)st->heads * st->head_dim * st->state_size * sizeof(float));
            memset(st->conv_win, 0, (size_t)st->conv_dim * 4 * sizeof(float));
            item *it = &g_items[i];
            for (int t = 0; t < it->n; t++) {
                size_t g = (size_t)(it->t0 + t);
                if (nemo_mamba_decode(st, w->P + g * PROJ, 0, w->conv_w, w->conv_b, w->a_log, w->d,
                                      w->dt_bias, w->gnorm_w, 8, EPS, w->Inner + g * INNER) != 0) w->fail = 1;
            }
        }
    }
}
static void attn_items(void *ctx, int begin, int end) {
    work *w = (work *)ctx;
    for (int s = begin; s < end; s++) {
        nemo_attn_cache *c = &w->ac[s];
        for (int i = s; i < g_nitems; i += w->nslot) {
            c->len = 0;
            item *it = &g_items[i];
            for (int t = 0; t < it->n; t++) {
                size_t g = (size_t)(it->t0 + t);
                if (nemo_attn_push(c, w->K + g * NKV * AD, w->V + g * NKV * AD) != 0
                    || nemo_attn_decode(c, w->Q + g * NQ * AD, w->Inner + g * NQ * AD) != 0) w->fail = 1;
            }
        }
    }
}

typedef struct { const float *X; float *Hn; const float *wn; } norm_ctx;
static void norm_chunk(void *ctx, int b, int e) {
    norm_ctx *n = (norm_ctx *)ctx;
    for (int t = b; t < e; t++) nemo_rmsnorm(n->X + (size_t)t * H, n->wn, n->Hn + (size_t)t * H, H, EPS);
}

/* One layer over every token of every item: X += mixer(norm(X)). */
static void run_layer(int l, const unsigned char *src, float *X) {
    work *w = &g_w;
    char t = nemo_layer_type(l), nm[160];
    int T = g_T;
    snprintf(nm, sizeof nm, "backbone.layers.%d.norm.weight", l);
    float *wn = load_f32_from(&g_A, nm, NULL);
    norm_ctx nc = {X, w->Hn, wn};
    nemo_pool_for(&g_pool, T, norm_chunk, &nc);
    free(wn);
    w->fail = 0;
    if (t == 'M') {
#define SMALL(field, leaf) snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.%s", l, leaf), w->field = load_f32_from(&g_A, nm, NULL)
        SMALL(conv_w, "conv1d.weight"); SMALL(conv_b, "conv1d.bias"); SMALL(a_log, "A_log");
        SMALL(d, "D"); SMALL(dt_bias, "dt_bias"); SMALL(gnorm_w, "norm.weight");
#undef SMALL
        float *Win = load_proj(l, 0, src[0]);
        gemm(Win, w->Hn, w->P, PROJ, H, T);
        free(Win);
        nemo_pool_for(&g_pool, w->nslot, mamba_items, w);
        float *Wout = load_proj(l, 1, src[1]);
        gemm(Wout, w->Inner, w->Yb, H, INNER, T);
        free(Wout);
        free(w->conv_w); free(w->conv_b); free(w->a_log); free(w->d); free(w->dt_bias); free(w->gnorm_w);
    } else if (t == '-') {
        float *Wup = load_proj(l, 0, src[0]);
        gemm(Wup, w->Hn, w->Mid, MLPD, H, T);
        free(Wup);
        for (size_t i = 0; i < (size_t)T * MLPD; i++) w->Mid[i] = nemo_relu2(w->Mid[i]);
        float *Wdn = load_proj(l, 1, src[1]);
        gemm(Wdn, w->Mid, w->Yb, H, MLPD, T);
        free(Wdn);
    } else {
        float *Wq = load_proj(l, 0, src[0]); gemm(Wq, w->Hn, w->Q, NQ * AD, H, T); free(Wq);
        float *Wk = load_proj(l, 1, src[1]); gemm(Wk, w->Hn, w->K, NKV * AD, H, T); free(Wk);
        float *Wv = load_proj(l, 2, src[2]); gemm(Wv, w->Hn, w->V, NKV * AD, H, T); free(Wv);
        nemo_pool_for(&g_pool, w->nslot, attn_items, w);
        float *Wo = load_proj(l, 3, src[3]); gemm(Wo, w->Inner, w->Yb, H, NQ * AD, T); free(Wo);
    }
    if (w->fail) { fprintf(stderr, "layer %d: mixer failed\n", l); exit(5); }
    for (size_t i = 0; i < (size_t)T * H; i++) X[i] += w->Yb[i];
}

/* ---------------- scoring ---------------- */

static uint16_t *g_head;      /* lm_head bf16, resident */
static float *g_normf;

typedef struct {
    double nll; int first_ok, all_ok, pred0;
    int rank0; double lp0;               /* first gold token: rank (0 = top) and log-prob */
    int top[5]; double topp[5];          /* first answer position: top five tokens */
    double end_lp; int end_rank, end_top; /* right after the answer: stop-set log-prob, best stop rank, argmax */
} iscore;
static int g_stop[4], g_nstop;

typedef struct { const float *Hn; float *L; int P, r0, rn; const uint16_t *W; float *Wf; } head_ctx;

static void score(const float *X, iscore *sc, uint64_t *hash, int head8) {
    int P = 0;
    for (int i = 0; i < g_nitems; i++) P += g_items[i].nans + 1;
    float *Hn = xmalloc((size_t)P * H * 4);
    int p = 0;
    for (int i = 0; i < g_nitems; i++) {
        item *it = &g_items[i];
        for (int j = 0; j <= it->nans; j++, p++)
            nemo_rmsnorm(X + (size_t)(it->t0 + it->ans0 - 1 + j) * H, g_normf, Hn + (size_t)p * H, H, EPS);
    }
    float *Lg = xmalloc((size_t)P * VOCAB * 4);
    const int CH = 4096;
    float *Wf = xmalloc((size_t)CH * H * 4), *Lc = xmalloc((size_t)P * CH * 4);
    for (int r0 = 0; r0 < VOCAB; r0 += CH) {
        if (!head8) {
            for (size_t i = 0; i < (size_t)CH * H; i++) Wf[i] = nemo_bf16_to_f32(g_head[(size_t)r0 * H + i]);
        } else {
            /* int8 per-row, exactly as accel/nemo_gpu.c builds the CUDA head */
            for (int r = 0; r < CH; r++) {
                const uint16_t *w = g_head + (size_t)(r0 + r) * H;
                float mx = 0.0f;
                for (int c = 0; c < H; c++) { float v = nemo_bf16_to_f32(w[c]); if (fabsf(v) > mx) mx = fabsf(v); }
                float sc8 = mx > 0.0f ? mx / 127.0f : 1.0f;
                for (int c = 0; c < H; c++) {
                    long q = lrintf(nemo_bf16_to_f32(w[c]) / sc8);
                    if (q > 127) q = 127; if (q < -127) q = -127;
                    Wf[(size_t)r * H + c] = (float)q * sc8;
                }
            }
        }
        gemm(Wf, Hn, Lc, CH, H, P);
        for (int q = 0; q < P; q++) memcpy(Lg + (size_t)q * VOCAB + r0, Lc + (size_t)q * CH, CH * 4);
    }
    free(Wf); free(Lc);
    p = 0;
    uint64_t h = FNV_SEED;
    h = fnv(X, (size_t)g_T * H * 4, h);
    for (int i = 0; i < g_nitems; i++) {
        item *it = &g_items[i];
        sc[i].nll = 0; sc[i].first_ok = 0; sc[i].all_ok = 1;
        for (int j = 0; j <= it->nans; j++, p++) {
            const float *lg = Lg + (size_t)p * VOCAB;
            int am = 0; float mx = lg[0];
            for (int v = 1; v < VOCAB; v++) if (lg[v] > mx) { mx = lg[v]; am = v; }
            double s = 0; for (int v = 0; v < VOCAB; v++) s += exp((double)lg[v] - mx);
            double lz = log(s) + mx;
            if (j == it->nans) {           /* the position right after the answer */
                double es = 0; int best = VOCAB;
                for (int k = 0; k < g_nstop; k++) {
                    float lv = lg[g_stop[k]]; es += exp((double)lv - mx);
                    int r = 0; for (int v = 0; v < VOCAB; v++) if (lg[v] > lv || (lg[v] == lv && v < g_stop[k])) r++;
                    if (r < best) best = r;
                }
                sc[i].end_lp = log(es) + mx - lz; sc[i].end_rank = best; sc[i].end_top = am;
                continue;
            }
            int gold = it->ids[it->ans0 + j];
            sc[i].nll += lz - lg[gold];
            if (j == 0) {
                sc[i].first_ok = am == gold; sc[i].pred0 = am;
                float gv = lg[gold]; int r = 0;
                for (int v = 0; v < VOCAB; v++) if (lg[v] > gv || (lg[v] == gv && v < gold)) r++;
                sc[i].rank0 = r; sc[i].lp0 = gv - lz;
                for (int k = 0; k < 5; k++) { sc[i].top[k] = -1; sc[i].topp[k] = -1e30; }
                for (int v = 0; v < VOCAB; v++) {
                    double lv = lg[v] - lz;
                    if (lv <= sc[i].topp[4]) continue;
                    int k = 4; while (k > 0 && lv > sc[i].topp[k - 1]) { sc[i].top[k] = sc[i].top[k - 1]; sc[i].topp[k] = sc[i].topp[k - 1]; k--; }
                    sc[i].top[k] = v; sc[i].topp[k] = lv;
                }
            }
            if (am != gold) sc[i].all_ok = 0;
        }
    }
    h = fnv(Lg, (size_t)P * VOCAB * 4, h);
    *hash = h;
    free(Lg); free(Hn);
}

/* tab/newline-safe token text for the detail file (static buffer, one use per call site at a time) */
static const char *esc(const char *p) {
    static char b[8][96]; static int k;
    char *o = b[k = (k + 1) & 7]; size_t n = 0;
    if (!p) return "?";
    for (; *p && n + 3 < sizeof b[0]; p++) {
        if (*p == '\n') { o[n++] = '\\'; o[n++] = 'n'; }
        else if (*p == '\t') { o[n++] = '\\'; o[n++] = 't'; }
        else if (*p == '\r') { o[n++] = '\\'; o[n++] = 'r'; }
        else o[n++] = *p;
    }
    o[n] = 0; return o;
}

/* ---------------- main ---------------- */

static int load_probe(const char *path, const char *set, nemo_tokenizer *tk, int max_items) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open probe %s\n", path); return -1; }
    static char line[32768];
    g_nitems = 0; g_T = 0;
    while (fgets(line, sizeof line, f)) {
        size_t n = strlen(line);
        while (n && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
        if (!n || line[0] == '#') continue;
        char *fld[5]; int k = 0; char *s = line;
        for (; k < 5; k++) { fld[k] = s; char *tab = strchr(s, '\t'); if (!tab) { k++; break; } *tab = 0; s = tab + 1; }
        if (k < 5) { fprintf(stderr, "probe line needs 5 fields: %s\n", line); fclose(f); return -1; }
        if (strcmp(set, "all")) {
            char want[256]; snprintf(want, sizeof want, ",%s,", set);
            char mine[40]; snprintf(mine, sizeof mine, ",%s,", fld[1]);
            if (!strstr(want, mine)) continue;
        }
        { char *r = fld[3], *wp = fld[3];      /* \n escapes in the prompt */
          while (*r) { if (r[0] == '\\' && r[1] == 'n') { *wp++ = '\n'; r += 2; } else *wp++ = *r++; }
          *wp = 0; }
        { char *r = fld[4], *wp = fld[4];      /* \n escapes in the answer too (turn-end items) */
          while (*r) { if (r[0] == '\\' && r[1] == 'n') { *wp++ = '\n'; r += 2; } else *wp++ = *r++; }
          *wp = 0; }
        if (g_nitems >= MAXITEMS || (max_items > 0 && g_nitems >= max_items)) break;
        item *it = &g_items[g_nitems];
        snprintf(it->id, sizeof it->id, "%s", fld[0]);
        snprintf(it->set, sizeof it->set, "%s", fld[1]);
        snprintf(it->cat, sizeof it->cat, "%s", fld[2]);
        snprintf(it->answer, sizeof it->answer, "%s", fld[4]);
        static char tpl[32768], full[33000];
        /* the engine's first-turn chat template, thinking off */
        snprintf(tpl, sizeof tpl, "<SPECIAL_10>System\n\n<SPECIAL_11>User\n%s\n<SPECIAL_11>Assistant\n<think></think>", fld[3]);
        snprintf(full, sizeof full, "%s%s", tpl, fld[4]);
        int a = nemo_tokenizer_encode(tk, tpl, it->ids, MAXTOK);
        int b = nemo_tokenizer_encode(tk, full, it->ids, MAXTOK);
        if (a < 1 || b <= a) { fprintf(stderr, "item %s does not tokenize cleanly\n", it->id); fclose(f); return -1; }
        static int chk[MAXTOK]; nemo_tokenizer_encode(tk, tpl, chk, MAXTOK);
        if (memcmp(chk, it->ids, (size_t)a * sizeof(int))) { fprintf(stderr, "item %s: answer changes the prompt tokens\n", it->id); fclose(f); return -1; }
        it->n = b; it->ans0 = a; it->nans = b - a; it->t0 = g_T;
        g_T += b;
        g_nitems++;
    }
    fclose(f);
    return g_nitems > 0 ? 0 : -1;
}

int main(int argc, char **argv) {
    int wl2_only = 0; const char *ref = NULL, *pck = NULL, *tokp = NULL, *probe = NULL, *plan = NULL, *out = NULL, *detail = NULL, *refine = NULL, *set = "tune";
    int threads = 0, max_items = 0, want_hash = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
#define ARG(flag, var) else if (!strcmp(a, flag) && i + 1 < argc) var = argv[++i]
        if (0) {}
        ARG("--ref", ref); ARG("--pack-ckpt", pck); ARG("--tokenizer", tokp); ARG("--probe", probe);
        ARG("--plan", plan); ARG("--out", out); ARG("--detail", detail); ARG("--refine", refine);
        ARG("--set", set); ARG("--pause-file", g_pause);
        else if (!strcmp(a, "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(a, "--layers") && i + 1 < argc) g_layers = atoi(argv[++i]);
        else if (!strcmp(a, "--max-items") && i + 1 < argc) max_items = atoi(argv[++i]);
        else if (!strcmp(a, "--hash")) want_hash = 1;
        else if (!strcmp(a, "--wl2-only")) wl2_only = 1;
        else if (!strcmp(a, "--wl2-detail")) g_wl2_detail = 1;
        else { fprintf(stderr, "ln_retain: unknown argument %s\n", a); return 2; }
#undef ARG
    }
    if (!ref || !pck || !tokp || !probe || !plan || !out) {
        fprintf(stderr, "usage: ln_retain --ref DIR --pack-ckpt DIR --tokenizer FILE --probe FILE --plan FILE --out FILE [--detail FILE] [--refine PACK.nq2] [--set tune|hold|all] [--threads N] [--layers N] [--max-items N] [--pause-file PATH] [--hash] [--wl2-only]\n");
        return 2;
    }
    if (g_layers < 1 || g_layers > NL) g_layers = NL;
    if (threads <= 0) threads = nemo_cores();
    if (nemo_pool_init(&g_pool, threads) != 0) { fprintf(stderr, "pool init failed\n"); return 1; }
    threads = nemo_pool_threads(&g_pool);
    nemo_tokenizer *tk = nemo_tokenizer_load(tokp);
    if (!tk) { fprintf(stderr, "tokenizer load failed\n"); return 1; }
    if (load_probe(probe, set, tk, max_items)) return 1;
    /* the engine's stop set: <|end_of_text|> (or 12), and 2 and 11 in chat */
    { int eos = nemo_tokenizer_special(tk, "<|end_of_text|>"); if (eos < 0) eos = 12;
      g_stop[g_nstop++] = eos; if (eos != 2) g_stop[g_nstop++] = 2; if (eos != 11) g_stop[g_nstop++] = 11;
      if (eos != 12) g_stop[g_nstop++] = 12; }
    if (nemo_checkpoint_open(&g_A, ref) || nemo_checkpoint_open(&g_B, pck)) { fprintf(stderr, "checkpoint open failed\n"); return 1; }
    if (refine) { if (rpack_open(&g_R, refine)) return 1; g_have_R = 1; }

    /* plan */
    FILE *pf = fopen(plan, "r");
    if (!pf) { fprintf(stderr, "cannot open plan %s\n", plan); return 1; }
    static config cfg[512]; int nc = 0; char line[4096];
    while (fgets(line, sizeof line, pf) && nc < 512) {
        char nm[96], specs[3900];
        if (line[0] == '#' || sscanf(line, "%95s %3899s", nm, specs) != 2) continue;
        memset(&cfg[nc], 0, sizeof cfg[nc]);
        snprintf(cfg[nc].name, sizeof cfg[nc].name, "%s", nm);
        for (char *s = strtok(specs, "+"); s; s = strtok(NULL, "+"))
            if (parse_spec(&cfg[nc], s)) { fprintf(stderr, "bad spec %s in %s\n", s, nm); return 2; }
        nc++;
    }
    fclose(pf);
    if (nc == 0) { fprintf(stderr, "empty plan\n"); return 2; }
    for (int l = 0; l < NL; l++) for (int j = 0; j < 4; j++)
        if (cfg[0].src[l][j] || cfg[0].head8) { fprintf(stderr, "the first plan line must be the base configuration\n"); return 2; }

    fprintf(stderr, "ln_retain: %d items (%s), %d tokens, %d configurations, %d threads, %d layers\n",
            g_nitems, set, g_T, nc, threads, g_layers);

    /* resident pieces */
    { uint64_t c; g_normf = load_f32_from(&g_A, "backbone.norm_f.weight", &c);
      const nemo_tensor_info *t = nemo_find(&g_A, "lm_head.weight");
      if (!t) { fprintf(stderr, "lm_head missing\n"); return 1; }
      g_head = nemo_load_bf16(&g_A, t);
      if (!g_head) { fprintf(stderr, "lm_head load failed\n"); return 1; } }
    work *w = &g_w;
    int T = g_T;
    w->P = xmalloc((size_t)T * PROJ * 4); w->Inner = xmalloc((size_t)T * INNER * 4);
    w->Q = xmalloc((size_t)T * NQ * AD * 4); w->K = xmalloc((size_t)T * NKV * AD * 4); w->V = xmalloc((size_t)T * NKV * AD * 4);
    w->Mid = xmalloc((size_t)T * MLPD * 4); w->Hn = xmalloc((size_t)T * H * 4); w->Yb = xmalloc((size_t)T * H * 4);
    w->nslot = threads;
    w->ms = xmalloc(sizeof(nemo_mamba_state) * (size_t)w->nslot);
    w->ac = xmalloc(sizeof(nemo_attn_cache) * (size_t)w->nslot);
    for (int s = 0; s < w->nslot; s++)
        if (nemo_mamba_state_init(&w->ms[s], 128, 80, 128, 8) || nemo_attn_cache_init(&w->ac[s], NQ, NKV, AD, MAXTOK)) {
            fprintf(stderr, "state init failed\n"); return 1;
        }

    /* embeddings -> cache[0] */
    float **cache = xmalloc(sizeof(float *) * (NL + 1));
    for (int l = 0; l <= NL; l++) cache[l] = NULL;
    cache[0] = xmalloc((size_t)T * H * 4);
    {
        const nemo_tensor_info *e = nemo_find(&g_A, "backbone.embeddings.weight");
        FILE *f = e ? fopen(e->shard_path, "rb") : NULL;
        if (!f) { fprintf(stderr, "embeddings missing\n"); return 1; }
        uint16_t row[H];
        for (int i = 0; i < g_nitems; i++)
            for (int t = 0; t < g_items[i].n; t++) {
                if (fseeko(f, (off_t)(e->data_off + (uint64_t)g_items[i].ids[t] * H * 2), SEEK_SET) || fread(row, 2, H, f) != H) {
                    fprintf(stderr, "embedding read failed\n"); return 1;
                }
                float *x = cache[0] + (size_t)(g_items[i].t0 + t) * H;
                for (int k = 0; k < H; k++) x[k] = nemo_bf16_to_f32(row[k]);
            }
        fclose(f);
    }

    FILE *of = fopen(out, "a"), *df = detail ? fopen(detail, "a") : NULL;
    if (!of || (detail && !df)) { fprintf(stderr, "cannot open outputs\n"); return 1; }
    /* residual streams later configurations start from */
    static unsigned char need[NL + 1];
    for (int c = 1; c < nc; c++) {
        int st = g_layers;
        for (int l = 0; l < g_layers && st == g_layers; l++)
            for (int j = 0; j < 4; j++) if (cfg[c].src[l][j]) { st = l; break; }
        need[st] = 1;
    }
    float *X = xmalloc((size_t)T * H * 4);
    iscore *sc = xmalloc(sizeof(iscore) * (size_t)g_nitems);
    for (int c = 0; c < nc; c++) {
        double t0 = now_s(); g_l2n = g_l2d = 0;
        if (wl2_only) {   /* weight rel-L2 only: quantize each configured projection, no forward pass */
            for (int l = 0; l < g_layers; l++) for (int j = 0; j < 4; j++) if (cfg[c].src[l][j]) { float *wq = load_proj(l, j, cfg[c].src[l][j]); free(wq); }
            fprintf(of, "%s\twl2=%.5f\tlayers=%d\tsec=%.1f\n", cfg[c].name, g_l2d > 0 ? sqrt(g_l2n / g_l2d) : 0.0, g_layers, now_s() - t0);
            fflush(of); fprintf(stderr, "%-20s wl2 %.5f  %.1f s\n", cfg[c].name, g_l2d > 0 ? sqrt(g_l2n / g_l2d) : 0.0, now_s() - t0);
            continue;
        }
        int start = 0;
        if (c > 0) {
            start = g_layers;
            for (int l = 0; l < g_layers && start == g_layers; l++)
                for (int j = 0; j < 4; j++) if (cfg[c].src[l][j]) { start = l; break; }
        }
        memcpy(X, cache[start], (size_t)T * H * 4);
        for (int l = start; l < g_layers; l++) {
            pause_gate();
            run_layer(l, cfg[c].src[l], X);
            if (c == 0 && need[l + 1]) { cache[l + 1] = xmalloc((size_t)T * H * 4); memcpy(cache[l + 1], X, (size_t)T * H * 4); }
        }
        uint64_t hh;
        score(X, sc, &hh, cfg[c].head8);
        double nll[2] = {0, 0}; int ntok[2] = {0, 0}, f1[2] = {0, 0}, all[2] = {0, 0}, ni[2] = {0, 0};
        for (int i = 0; i < g_nitems; i++) {
            int s = strcmp(g_items[i].set, "hold") == 0;
            nll[s] += sc[i].nll; ntok[s] += g_items[i].nans; f1[s] += sc[i].first_ok; all[s] += sc[i].all_ok; ni[s]++;
            if (df) {
                char *p0 = nemo_tokenizer_decode(tk, &sc[i].pred0, 1, 0);
                char *et = nemo_tokenizer_decode(tk, &sc[i].end_top, 1, 0);
                fprintf(df, "%s\t%s\t%s\t%s\t%.6f\t%d\t%d\t%s\t%d\t%d\t%.6f\t%.6f\t%d\t%s",
                        cfg[c].name, g_items[i].id, g_items[i].set, g_items[i].cat,
                        sc[i].nll, sc[i].first_ok, sc[i].all_ok, esc(p0), g_items[i].nans,
                        sc[i].rank0, sc[i].lp0, sc[i].end_lp, sc[i].end_rank, esc(et));
                for (int k = 0; k < 5; k++) {
                    char *tp = sc[i].top[k] >= 0 ? nemo_tokenizer_decode(tk, &sc[i].top[k], 1, 0) : NULL;
                    fprintf(df, "\t%d:%.6f:%s", sc[i].top[k], sc[i].topp[k], esc(tp));
                    free(tp);
                }
                fputc('\n', df);
                free(p0); free(et);
            }
        }
        double dt = now_s() - t0;
        fprintf(of, "%s\tstart=%d\ttune_nll=%.6f\ttune_tok=%d\ttune_first=%d/%d\ttune_all=%d/%d\thold_nll=%.6f\thold_tok=%d\thold_first=%d/%d\thold_all=%d/%d\tsec=%.1f\thash=%016llx\twl2=%.5f\n",
                cfg[c].name, start, nll[0], ntok[0], f1[0], ni[0], all[0], ni[0], nll[1], ntok[1], f1[1], ni[1], all[1], ni[1], dt,
                (unsigned long long)hh, g_l2d > 0 ? sqrt(g_l2n / g_l2d) : 0.0);
        fflush(of); if (df) fflush(df);
        fprintf(stderr, "%-20s start %2d  tune nll %9.4f first %d/%d all %d/%d  hold nll %9.4f first %d/%d  %.1f s%s%016llx\n",
                cfg[c].name, start, nll[0], f1[0], ni[0], all[0], ni[0], nll[1], f1[1], ni[1], dt, want_hash ? "  hash " : "  ", (unsigned long long)hh);
    }
    fclose(of); if (df) fclose(df);
    nemo_pool_shutdown(&g_pool);
    return 0;
}
