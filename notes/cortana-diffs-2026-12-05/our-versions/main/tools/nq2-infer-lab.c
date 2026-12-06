/* nq2-infer.c ... NanoQuatTwo inference engine.
 *
 * Implemented by Elfie (E.L.F.I.E.): the engine and this code.
 * Direction and executive planning by JD.
 *
 * A pure C99 inference engine for continuous-diffusion language
 * models of the Nemotron-Labs-Sigma family, built to run on
 * NanoQuatTwo packed models (.nq2 + .nq2book) as well as on the
 * original safetensors weights. The architecture and sampling
 * procedure follow NVIDIA's published reference implementation
 * (modeling_nemotron_labs_sigma.py, NVIDIA Open Model License):
 * blockwise denoising of 16-dimensional continuous embeddings
 * with a KV-cached clean prefix, self-conditioning, optional
 * classifier-free guidance, and DDIM/DDPM transitions.
 *
 * Streaming design (JD's prefetch ruling, 2026-11-23): weights
 * flow disc -> memory -> CPU through a two-deep pipeline. The
 * forward pass consumes tensors in a fixed order; while one
 * tensor computes, the next is already materializing, and the
 * one after waits on disc. At most two weight tensors are ever
 * open at once, however large the model grows. The two big
 * matrices (token embedding, diffusion head) are never wholly
 * materialized: embeddings gather rows, the head multiplies in
 * row tiles.
 *
 * Thread-smart (JD's ruling): a worker pool sizes itself to the
 * machine's cores and partitions every matmul by rows; a
 * dedicated prefetch thread keeps the pipeline fed. Buffer sizes
 * are derived from the model's own tensor shapes at load, never
 * hardcoded.
 *
 * Scope of this first engine: token IDs in, token IDs out.
 * The text tokenizer is the next piece, on its own.
 *
 * Build: cc -O2 -std=c99 -Wall -Wextra -pthread -o nq2-infer \
 *          tools/nq2-infer.c -lm
 */

#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64 /* 64-bit off_t on Windows too */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <dirent.h> /* opendir/readdir directory scan (Archie P0-3) */

#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif
#define NQ2HS_ENGINE_POOL
#include "nq2-handshake.h" /* Tensor Handshake: zero mutex */

/* ================= threads ================= */

static int cpu_count(void)
{
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (int)si.dwNumberOfProcessors;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
#endif
}

/* The compute pool lives in nq2-handshake.h (Tensor Handshake,
 * zero mutex): pool_init / pool_run / pool_shutdown and g_pool,
 * same contract and partitions as before. */

/* ================= small math ================= */

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;

static void rng_seed(uint64_t s) { g_rng = s ? s : 0x9E3779B97F4A7C15ull; }

static uint64_t rng_next(void)
{
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return x * 0x2545F4914F6CDD1Dull;
}

/* Standard normal by Box-Muller; spare cached per call chain
 * (single-threaded use: the sampler only). */
static double randn(void)
{
    static int have_spare = 0;
    static double spare = 0.0;
    if (have_spare) { have_spare = 0; return spare; }
    double u1, u2;
    do { u1 = (double)(rng_next() >> 11) * (1.0 / 9007199254740992.0); }
    while (u1 <= 0.0);
    u2 = (double)(rng_next() >> 11) * (1.0 / 9007199254740992.0);
    double r = sqrt(-2.0 * log(u1));
    double t = 2.0 * 3.14159265358979323846 * u2;
    spare = r * sin(t);
    have_spare = 1;
    return r * cos(t);
}

static float bf16_to_float(uint16_t h)
{
    uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static float f16_to_float(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while (!(mant & 0x400u)) { mant <<= 1; exp--; }
            mant &= 0x3ffu;
            bits = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static float silu_f(float x) { return x / (1.0f + expf(-x)); }

/* y = x @ W^T, W row-major [rows][cols], x [n][cols], y [n][rows].
 * Rows of y are partitioned across the pool. */
typedef struct {
    const float *x;
    const float *w;
    float *y;
    int n, rows, cols;
} MatmulCtx;

static void matmul_work(void *vctx, int worker, int nw)
{
    MatmulCtx *c = (MatmulCtx *)vctx;
    int r0 = (int)((int64_t)c->rows * worker / nw);
    int r1 = (int)((int64_t)c->rows * (worker + 1) / nw);
    for (int r = r0; r < r1; r++) {
        const float *wrow = c->w + (size_t)r * c->cols;
        for (int i = 0; i < c->n; i++) {
            const float *xrow = c->x + (size_t)i * c->cols;
            double acc = 0.0;
            for (int k = 0; k < c->cols; k++) acc += (double)xrow[k] * wrow[k];
            c->y[(size_t)i * c->rows + r] = (float)acc;
        }
    }
}

/* Lab-only fast path (--fast-matmul, fidelity lab 2026-11-27):
 * eight float lanes per dot product over k, four x rows per weight
 * row, lanes and tail combined in double in a fixed order. Each
 * output element is computed by exactly one worker in the same
 * order whatever the thread count, so results are identical
 * across --threads. Off by default; the exact path above is what
 * every pinned anchor uses. */
static int g_fast_mm = 0;

static void matmul_work_fast(void *vctx, int worker, int nw)
{
    MatmulCtx *c = (MatmulCtx *)vctx;
    int r0 = (int)((int64_t)c->rows * worker / nw);
    int r1 = (int)((int64_t)c->rows * (worker + 1) / nw);
    int K8 = c->cols & ~7;
    for (int r = r0; r < r1; r++) {
        const float *wr = c->w + (size_t)r * c->cols;
        int i = 0;
        for (; i + 4 <= c->n; i += 4) {
            const float *x0 = c->x + (size_t)i * c->cols;
            const float *x1 = x0 + c->cols;
            const float *x2 = x1 + c->cols;
            const float *x3 = x2 + c->cols;
            float a0[8] = {0}, a1[8] = {0}, a2[8] = {0}, a3[8] = {0};
            for (int k = 0; k < K8; k += 8)
                for (int j = 0; j < 8; j++) {
                    float wk = wr[k + j];
                    a0[j] += x0[k + j] * wk;
                    a1[j] += x1[k + j] * wk;
                    a2[j] += x2[k + j] * wk;
                    a3[j] += x3[k + j] * wk;
                }
            double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int j = 0; j < 8; j++) {
                s0 += a0[j]; s1 += a1[j]; s2 += a2[j]; s3 += a3[j];
            }
            for (int k = K8; k < c->cols; k++) {
                s0 += (double)x0[k] * wr[k]; s1 += (double)x1[k] * wr[k];
                s2 += (double)x2[k] * wr[k]; s3 += (double)x3[k] * wr[k];
            }
            c->y[(size_t)i * c->rows + r] = (float)s0;
            c->y[(size_t)(i + 1) * c->rows + r] = (float)s1;
            c->y[(size_t)(i + 2) * c->rows + r] = (float)s2;
            c->y[(size_t)(i + 3) * c->rows + r] = (float)s3;
        }
        for (; i < c->n; i++) {
            const float *x0 = c->x + (size_t)i * c->cols;
            float a0[8] = {0};
            for (int k = 0; k < K8; k += 8)
                for (int j = 0; j < 8; j++) a0[j] += x0[k + j] * wr[k + j];
            double s0 = 0;
            for (int j = 0; j < 8; j++) s0 += a0[j];
            for (int k = K8; k < c->cols; k++) s0 += (double)x0[k] * wr[k];
            c->y[(size_t)i * c->rows + r] = (float)s0;
        }
    }
}

static void matmul(const float *x, const float *w, float *y,
                   int n, int rows, int cols)
{
    MatmulCtx c;
    c.x = x; c.w = w; c.y = y; c.n = n; c.rows = rows; c.cols = cols;
    pool_run(g_fast_mm ? matmul_work_fast : matmul_work, &c);
}

/* RMSNorm over rows of x in place-ish (out may alias x). */
static void rmsnorm(float *out, const float *x, const float *w,
                    int n, int dim, float eps)
{
    for (int i = 0; i < n; i++) {
        const float *row = x + (size_t)i * dim;
        float *orow = out + (size_t)i * dim;
        double ss = 0.0;
        for (int k = 0; k < dim; k++) ss += (double)row[k] * row[k];
        double inv = 1.0 / sqrt(ss / dim + eps);
        for (int k = 0; k < dim; k++) orow[k] = (float)(row[k] * inv) * w[k];
    }
}

/* ================= weight sources =================
 *
 * Two backends behind one range-read API:
 *   raw:    the original safetensors shards (bf16/f16/f32)
 *   packed: a NanoQuatTwo .nq2 stream + .nq2book pair
 *
 * The packed format (v1/v2) carries no tensor names or shapes,
 * so the packed backend rebuilds its directory from the model
 * directory's safetensors headers, matching tensors to stream
 * segments in the same order the quantizer packed them. That
 * gap is recorded for a future format v3.
 */

enum { DT_BF16 = 0, DT_F16 = 1, DT_F32 = 2 };

typedef struct {
    char name[256];
    uint64_t count;
    int rows, cols;
    int shard;              /* raw: shard index */
    uint64_t byte_off;      /* raw: absolute offset of the data */
    int dtype;              /* raw */
    uint64_t block0;        /* packed: first stream block */
    uint64_t nblocks;       /* packed: blocks this tensor owns */
} TEnt;

#define MAX_TENSORS 1024
static TEnt g_dir[MAX_TENSORS];
static int g_ndir = 0;

static TEnt *dir_find(const char *name)
{
    for (int i = 0; i < g_ndir; i++)
        if (strcmp(g_dir[i].name, name) == 0) return &g_dir[i];
    return NULL;
}

/* ---- raw safetensors ---- */

#define MAX_SHARDS 8
static FILE *g_shards[MAX_SHARDS];
static int g_nshards = 0;

static int js_string_end(const char *s, long n, long pos)
{
    if (pos >= n || s[pos] != '"') return -1;
    pos++;
    while (pos < n) {
        if (s[pos] == '\\') { pos += 2; continue; }
        if (s[pos] == '"') return (int)(pos + 1);
        pos++;
    }
    return -1;
}

static int shard_open_raw(const char *path, int shard_idx)
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    /* File size, for the data_offsets span check below. */
    uint64_t fsize;
#ifdef _WIN32
    if (_fseeki64(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    { long long s = _ftelli64(f); if (s < 0) { fclose(f); return -1; } fsize = (uint64_t)s; }
    if (_fseeki64(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }
#else
    if (fseeko(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    { off_t s = ftello(f); if (s < 0) { fclose(f); return -1; } fsize = (uint64_t)s; }
    if (fseeko(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }
#endif
    uint8_t lenbuf[8];
    if (fread(lenbuf, 1, 8, f) != 8) { fclose(f); return -1; }
    uint64_t hlen = 0;
    for (int i = 0; i < 8; i++) hlen |= (uint64_t)lenbuf[i] << (8 * i);
    if (hlen == 0 || hlen > (1ull << 28)) { fclose(f); return -1; }
    char *hdr = (char *)malloc(hlen + 1);
    if (!hdr) { fclose(f); return -1; }
    if (fread(hdr, 1, hlen, f) != hlen) { free(hdr); fclose(f); return -1; }
    hdr[hlen] = '\0';
    uint64_t data_start = 8 + hlen;
    g_shards[shard_idx] = f;

    long n = (long)hlen, pos = 0;
    while (pos < n) {
        while (pos < n && hdr[pos] != '"') pos++;
        if (pos >= n) break;
        int ke = js_string_end(hdr, n, pos);
        if (ke < 0) break;
        long klen = ke - pos - 2;
        char key[256];
        if (klen > 250) klen = 250;
        memcpy(key, hdr + pos + 1, klen);
        key[klen] = '\0';
        long p = ke;
        while (p < n && (hdr[p] == ' ' || hdr[p] == ':' || hdr[p] == '\t')) p++;
        if (p >= n || hdr[p] != '{') { pos = ke; continue; }
        const char *obj = hdr + p;
        long depth = 0, q = p;
        int instr = 0;
        while (q < n) {
            char c = hdr[q];
            if (instr) {
                if (c == '\\') { q += 2; continue; }
                if (c == '"') instr = 0;
            } else if (c == '"') instr = 1;
            else if (c == '{' || c == '[') depth++;
            else if (c == '}' || c == ']') { depth--; if (depth == 0) break; }
            q++;
        }
        long olen = q - p + 1;
        pos = q + 1;
        if (strcmp(key, "__metadata__") == 0) continue;
        if (g_ndir >= MAX_TENSORS) { free(hdr); return -1; }
        TEnt *t = &g_dir[g_ndir];
        memset(t, 0, sizeof(*t));
        memcpy(t->name, key, strlen(key) + 1);
        t->shard = shard_idx;
        const char *dt = strstr(obj, "\"dtype\"");
        if (dt && (long)(dt - obj) < olen) {
            const char *colon = strchr(dt + 7, ':');
            const char *q1 = colon ? strchr(colon, '"') : NULL;
            const char *q2 = q1 ? strchr(q1 + 1, '"') : NULL;
            char dts[8] = {0};
            if (q1 && q2 && q2 - q1 - 1 >= 1 && q2 - q1 - 1 <= 7)
                memcpy(dts, q1 + 1, q2 - q1 - 1);
            if (strcmp(dts, "BF16") == 0) t->dtype = DT_BF16;
            else if (strcmp(dts, "F16") == 0) t->dtype = DT_F16;
            else if (strcmp(dts, "F32") == 0) t->dtype = DT_F32;
            else {
                /* Unsupported dtypes are rejected, never
                 * reinterpreted as F32 (Codex Astra review
                 * M-P4, 2026-11-25; the packer does the same). */
                fprintf(stderr, "reject: tensor %s has "
                        "unsupported dtype '%s' (only BF16, "
                        "F16, F32 load)\n", key, dts);
                free(hdr);
                return -1;
            }
        }
        const char *sh = strstr(obj, "\"shape\"");
        if (sh && (long)(sh - obj) < olen) {
            const char *lb = strchr(sh, '[');
            const char *rb = lb ? strchr(lb, ']') : NULL;
            if (lb && rb) {
                char buf[128];
                long bl = rb - lb - 1;
                if (bl > 120) bl = 120;
                memcpy(buf, lb + 1, bl);
                buf[bl] = '\0';
                uint64_t dims[4];
                int nd = 0;
                char *tok = strtok(buf, ", ");
                while (tok && nd < 4) {
                    dims[nd++] = strtoull(tok, NULL, 10);
                    tok = strtok(NULL, ", ");
                }
                if (nd == 1) { t->rows = (int)dims[0]; t->cols = 1; }
                else if (nd >= 2) { t->rows = (int)dims[0]; t->cols = (int)dims[1]; }
                uint64_t cnt = 1;
                for (int i = 0; i < nd; i++) cnt *= dims[i];
                t->count = cnt;
            }
        }
        const char *df = strstr(obj, "\"data_offsets\"");
        if (df && (long)(df - obj) < olen) {
            const char *lb = strchr(df, '[');
            if (lb) {
                uint64_t begin = strtoull(lb + 1, NULL, 10);
                const char *comma = strchr(lb, ',');
                uint64_t end = comma ? strtoull(comma + 1, NULL, 10) : 0;
                uint64_t esz = t->dtype == DT_F32 ? 4 : 2;
                /* Span validation (Archie P0-4): only begin was
                 * read before, unchecked. The span must be
                 * ordered, lie inside the shard file, and (when
                 * both shape and dtype were parsed) match the
                 * shape-derived element count exactly. */
                if (end < begin || end > fsize
                    || data_start + end > fsize
                    || (dt && (long)(dt - obj) < olen && t->count > 0
                        && end - begin != t->count * esz)) {
                    fprintf(stderr, "reject: tensor %s has "
                            "data_offsets [%llu, %llu) inconsistent "
                            "with the shard or its shape\n", key,
                            (unsigned long long)begin,
                            (unsigned long long)end);
                    free(hdr);
                    return -1;
                }
                t->byte_off = data_start + begin;
            }
        }
        g_ndir++;
    }
    free(hdr);
    return 0;
}

static int seek_to(FILE *f, uint64_t off)
{
#ifdef _WIN32
    return _fseeki64(f, (long long)off, SEEK_SET);
#else
    return fseeko(f, (off_t)off, SEEK_SET);
#endif
}

/* 64-bit position/size reads, the same discipline as seek_to.
 * A plain long ftell narrows a stream above 2 GiB on Windows
 * (Archie Round 3 P2-2, completing Codex M-P7, 2026-11-25). */
static off_t tell_of(FILE *f)
{
#ifdef _WIN32
    return (off_t)_ftelli64(f);
#else
    return ftello(f);
#endif
}

static int seek_end(FILE *f)
{
#ifdef _WIN32
    return _fseeki64(f, 0, SEEK_END);
#else
    return fseeko(f, 0, SEEK_END);
#endif
}

/* Read elements [elem0, elem0+nelems) of a raw tensor as fp32. */
static int raw_read_range(const TEnt *t, uint64_t elem0, uint64_t nelems,
                          float *out)
{
    /* Tensor-local bound (Sol H5): a range read may never
     * leave the tensor it names. Without it, a short or
     * misbound tensor's read runs into its neighbour's bytes. */
    if (elem0 > t->count || nelems > t->count - elem0) return -1;
    int esz = t->dtype == DT_F32 ? 4 : 2;
    uint8_t *raw = (uint8_t *)malloc(nelems * (uint64_t)esz);
    if (!raw) return -1;
    FILE *f = g_shards[t->shard];
    if (seek_to(f, t->byte_off + elem0 * (uint64_t)esz) != 0
            || fread(raw, esz, nelems, f) != nelems) {
        free(raw);
        return -1;
    }
    if (t->dtype == DT_BF16) {
        const uint16_t *h = (const uint16_t *)raw;
        for (uint64_t i = 0; i < nelems; i++) out[i] = bf16_to_float(h[i]);
    } else if (t->dtype == DT_F16) {
        const uint16_t *h = (const uint16_t *)raw;
        for (uint64_t i = 0; i < nelems; i++) out[i] = f16_to_float(h[i]);
    } else {
        memcpy(out, raw, nelems * 4);
    }
    free(raw);
    return 0;
}

/* ---- packed .nq2 ---- */

static FILE *g_pk_stream = NULL;
static float *g_pk_book = NULL;         /* all books, fp32 */
static uint32_t g_pk_block = 0, g_pk_entries = 0, g_pk_version = 0;
static uint64_t g_pk_header = 0;        /* stream header bytes */
static uint64_t g_pk_nblocks = 0;

/* Format v3 identity and layouts (H3b, 2026-11-25): the
 * generation id both v3 headers carry, the v3 flags, and the
 * per-tensor tables the v3 layouts need. Legacy packs (v1/v2)
 * leave all of these at their defaults and read exactly as
 * before, with a notice at open. */
static uint64_t g_pk_gen = 0;
static uint32_t g_pk_flags = 0, g_pk_pq_d = 0, g_pk_idxw = 1;
static uint32_t *g_pk_tblock = NULL;    /* per-tensor block sizes */
static uint64_t *g_pk_book_off = NULL;  /* per-tensor book offset */
static uint16_t *g_pk_rawdata = NULL;   /* fp16-raw section */
static uint64_t *g_pk_raw_off = NULL;   /* per-tensor raw offset */

static uint32_t pk_block_of(const TEnt *t)
{
    return g_pk_tblock ? g_pk_tblock[t - g_dir] : g_pk_block;
}
static const float *pk_book_of(const TEnt *t)
{
    return g_pk_book + g_pk_book_off[t - g_dir];
}
static int pk_is_raw(const TEnt *t)
{
    return g_pk_raw_off && g_pk_raw_off[t - g_dir] != ~(uint64_t)0;
}
#define PK_FNV_SEED 14695981039346656037ull
static uint64_t pk_fnv(const void *data, size_t len, uint64_t h)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h;
}
static uint64_t pk_fnv_stream(uint64_t off, uint64_t len, uint64_t h)
{
    uint8_t buf[65536];
    if (seek_to(g_pk_stream, off) != 0) return 0;
    while (len) {
        size_t want = len > sizeof(buf) ? sizeof(buf) : (size_t)len;
        if (fread(buf, 1, want, g_pk_stream) != want) return 0;
        h = pk_fnv(buf, want, h);
        len -= want;
    }
    return h;
}

/* Verify the per-tensor digest manifest beside a v3 pack:
 * the generation line must match the headers, the tensor
 * lines must describe this directory in order, and every
 * segment digest (over the stored stream bytes) and book
 * digest (over the stored book floats) must recompute to
 * the recorded value. A missing manifest is a notice, not a
 * failure: the generation pairing still binds the pair. */
static int pk_verify_manifest(const char *stream_path)
{
    char mpath[1200];
    snprintf(mpath, sizeof(mpath), "%s", stream_path);
    size_t L = strlen(mpath);
    if (L > 4 && strcmp(mpath + L - 4, ".nq2") == 0)
        strcpy(mpath + L - 4, ".nq2manifest");
    else
        strncat(mpath, ".nq2manifest", sizeof(mpath) - L - 1);
    FILE *mf = fopen(mpath, "r");
    if (!mf) {
        fprintf(stderr, "notice: no manifest beside this pack; "
                "generation pairing checked, per-tensor digests "
                "not verified\n");
        return 0;
    }
    char line[1200];
    unsigned long long mgen = 0;
    int nt = -1, bad = 1;
    if (fgets(line, sizeof(line), mf)
            && strcmp(line, "NQ2MANIFEST 1\n") == 0
            && fgets(line, sizeof(line), mf)
            && sscanf(line, "generation %llx", &mgen) == 1
            && fgets(line, sizeof(line), mf)
            && sscanf(line, "tensors %d", &nt) == 1)
        bad = 0;
    if (bad || mgen != g_pk_gen || nt != g_ndir) {
        fprintf(stderr, "pack identity mismatch: the manifest "
                "beside this pack does not describe it "
                "(manifest generation %016llx, pack generation "
                "%016llx); refusing to run\n",
                mgen, (unsigned long long)g_pk_gen);
        fclose(mf);
        return -1;
    }
    for (int i = 0; i < g_ndir; i++) {
        char name[256], kind[16];
        unsigned long long b0, nb, segd, bookd;
        unsigned blk;
        if (!fgets(line, sizeof(line), mf)
                || sscanf(line, "tensor %255s %llu %llu %u %llx "
                          "%llx %15s", name, &b0, &nb, &blk,
                          &segd, &bookd, kind) != 7
                || strcmp(name, g_dir[i].name) != 0
                || b0 != g_dir[i].block0 || nb != g_dir[i].nblocks
                || blk != pk_block_of(&g_dir[i])) {
            fprintf(stderr, "pack identity mismatch: manifest "
                    "line %d does not describe tensor %s; "
                    "refusing to run\n", i, g_dir[i].name);
            fclose(mf);
            return -1;
        }
        uint64_t h = PK_FNV_SEED;
        if (pk_is_raw(&g_dir[i])) {
            h = pk_fnv(g_pk_rawdata + g_pk_raw_off[i],
                       g_dir[i].count * 2, h);
        } else {
            h = pk_fnv_stream(g_pk_header
                    + g_dir[i].block0 * g_pk_idxw,
                    g_dir[i].nblocks * g_pk_idxw, h);
            h = pk_fnv_stream(g_pk_header
                    + g_pk_nblocks * g_pk_idxw
                    + 2 * g_dir[i].block0,
                    2 * g_dir[i].nblocks, h);
            h = pk_fnv_stream(g_pk_header
                    + g_pk_nblocks * (g_pk_idxw + 2)
                    + 2 * g_dir[i].block0,
                    2 * g_dir[i].nblocks, h);
        }
        if (h != segd) {
            fprintf(stderr, "pack identity mismatch: tensor %s "
                    "fails its manifest segment digest; the "
                    "pack has been altered or mispaired\n", name);
            fclose(mf);
            return -1;
        }
        uint64_t bh = PK_FNV_SEED;
        if (!pk_is_raw(&g_dir[i]))
            bh = pk_fnv(pk_book_of(&g_dir[i]),
                        (size_t)g_pk_entries * pk_block_of(&g_dir[i])
                            * sizeof(float), bh);
        if (bh != bookd) {
            fprintf(stderr, "pack identity mismatch: tensor %s "
                    "fails its manifest book digest; the pack "
                    "has been altered or mispaired\n", name);
            fclose(mf);
            return -1;
        }
    }
    fclose(mf);
    printf("pack identity: generation %016llx; manifest "
           "verified for %d tensors\n",
           (unsigned long long)g_pk_gen, g_ndir);
    return 0;
}

static uint32_t pk_rd_u32(FILE *f)
{
    uint8_t b[4];
    if (fread(b, 1, 4, f) != 4) { fprintf(stderr, "short read\n"); exit(1); }
    return (uint32_t)b[0] | ((uint32_t)b[1] << 8)
         | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}

static uint64_t pk_rd_u64(FILE *f)
{
    uint64_t lo = pk_rd_u32(f), hi = pk_rd_u32(f);
    return lo | (hi << 32);
}

static float pk_half(const uint8_t *p)
{
    uint16_t h = (uint16_t)(p[0] | (p[1] << 8));
    return f16_to_float(h);
}

/* Expand packed elements [elem0, elem0+nelems) of one tensor. */
static int packed_read_range(const TEnt *t, uint64_t elem0, uint64_t nelems,
                             float *out)
{
    /* Audit nit: a zero-length range would underflow
     * (elem0 + nelems - 1) below. No caller passes one. */
    if (nelems == 0) return -1;
    uint32_t block = pk_block_of(t);
    uint64_t b0 = t->block0 + elem0 / block;
    uint64_t b1 = t->block0 + (elem0 + nelems - 1) / block;
    uint64_t nb = b1 - b0 + 1;
    uint8_t *idx = (uint8_t *)malloc(nb * g_pk_idxw);
    uint8_t *fr = (uint8_t *)malloc(nb * 4);
    float *tmp = (float *)malloc(block * sizeof(float));
    if (!idx || !fr || !tmp) { free(idx); free(fr); free(tmp); return -1; }
    if (seek_to(g_pk_stream, g_pk_header + b0 * g_pk_idxw) != 0
            || fread(idx, g_pk_idxw, nb, g_pk_stream) != nb) goto fail;
    if (seek_to(g_pk_stream, g_pk_header + g_pk_nblocks * g_pk_idxw
                + 2 * b0) != 0
            || fread(fr, 2, nb, g_pk_stream) != nb) goto fail;
    if (seek_to(g_pk_stream, g_pk_header
                + g_pk_nblocks * (g_pk_idxw + 2) + 2 * b0) != 0
            || fread(fr + nb * 2, 2, nb, g_pk_stream) != nb) goto fail;
    {
        const float *book = pk_book_of(t);
        for (uint64_t b = 0; b < nb; b++) {
            float mn = pk_half(fr + b * 2);
            float sc = pk_half(fr + nb * 2 + b * 2);
            uint64_t g0 = (b0 + b) * block - t->block0 * block;
            uint64_t lo = elem0 > g0 ? elem0 : g0;
            uint64_t hi = elem0 + nelems < g0 + block ? elem0 + nelems
                                                      : g0 + block;
            if (g_pk_pq_d) {
                /* PQ (format v3): the block's prototype is
                 * assembled from one sub-book entry per
                 * subvector; there is no single row to copy,
                 * so every block takes the bounce path. */
                uint32_t nsub = block / g_pk_pq_d;
                for (uint32_t i = 0; i < block; i++) {
                    uint32_t sub = i / g_pk_pq_d;
                    uint8_t ix = idx[b * nsub + sub];
                    if (ix >= g_pk_entries) goto fail;
                    tmp[i] = mn + sc * book[((size_t)sub
                            * g_pk_entries + ix) * g_pk_pq_d
                            + (i % g_pk_pq_d)];
                }
                for (uint64_t e = lo; e < hi; e++)
                    out[e - elem0] = tmp[e - g0];
                continue;
            }
            if (idx[b] >= g_pk_entries) goto fail;
            /* Book lookup optimization (streamtest variant 1,
             * measured +21 percent in the harness): pull the
             * prototype row two blocks ahead toward cache while
             * the current row streams out, so the lookup never
             * waits on memory. */
            if (b + 2 < nb) {
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(book + (size_t)idx[b + 2] * block,
                                   0, 1);
#endif
            }
            const float *proto = book + (size_t)idx[b] * block;
            if (lo == g0 && hi == g0 + block) {
                /* Block-aligned and fully wanted (the streaming
                 * hot path: whole tensors for the pipe): expand
                 * straight into the destination, no bounce copy. */
                const float *restrict src = proto;
                float *restrict dst = out + (g0 - elem0);
                for (uint32_t i = 0; i < block; i++)
                    dst[i] = mn + sc * src[i];
            } else {
                for (uint32_t i = 0; i < block; i++)
                    tmp[i] = mn + sc * proto[i];
                for (uint64_t e = lo; e < hi; e++)
                    out[e - elem0] = tmp[e - g0];
            }
        }
    }
    free(idx); free(fr); free(tmp);
    return 0;
fail:
    free(idx); free(fr); free(tmp);
    return -1;
}

static int g_use_packed = 0;
static int g_forensics = 0;   /* lab build: --forensics */
static const char *g_logits_dump = NULL;  /* lab: --logits-dump */
static int g_logits_dumped = 0;
/* Round 4 P1: --logits-dump-all appends one LOG1 block per
 * denoise evaluation instead of only the first, so the
 * comparator can watch reconstruction error amplify or settle
 * across the diffusion trajectory. */
static int g_logits_dump_all = 0;
static int g_logits_dump_count = 0;
/* Round 4 P4 (behaviorprobe): --restore-tensors name[,name...]
 * serves the named tensors from the raw shards even in packed
 * mode, so a run can restore exactly one packed tensor to full
 * precision and the logit comparator can price that tensor's
 * behavioral contribution. The raw shards are always open, and
 * the packed path already falls back to them for unpacked
 * tails, so this is a routing rule, not a new read path. */
static const char *g_restore_csv = NULL;
static int tensor_restored(const TEnt *t)
{
    if (!g_restore_csv) return 0;
    size_t nl = strlen(t->name);
    const char *p = g_restore_csv;
    while (*p) {
        const char *e = strchr(p, ',');
        size_t l = e ? (size_t)(e - p) : strlen(p);
        if (l == nl && memcmp(p, t->name, l) == 0) return 1;
        if (!e) break;
        p = e + 1;
    }
    return 0;
}

static int src_read_range(const TEnt *t, uint64_t elem0, uint64_t nelems,
                          float *out)
{
    /* The shared range-read boundary enforces the tensor-local
     * bound for the packed path too (Sol H5); the raw path
     * re-checks it in raw_read_range. */
    if (elem0 > t->count || nelems > t->count - elem0) return -1;
    if (!g_use_packed) return raw_read_range(t, elem0, nelems, out);
    if (tensor_restored(t)) return raw_read_range(t, elem0, nelems, out);
    if (pk_is_raw(t)) {
        /* fp16-raw section (format v3): this tensor was
         * stored unquantized; serve it from the section the
         * pack carries, not from the shards. */
        const uint16_t *sec = g_pk_rawdata
            + g_pk_raw_off[t - g_dir] + elem0;
        for (uint64_t i = 0; i < nelems; i++)
            out[i] = f16_to_float(sec[i]);
        return 0;
    }
    /* The stream holds only whole blocks: elements past the last
     * packed block (tensors smaller than one block, and block
     * tails) were never packed. Serve the packed portion from
     * the stream and the remainder from the raw shards, which
     * are always open. Without this, a small tensor's read would
     * silently return the next tensor's first block. */
    uint64_t packed_elems = t->nblocks * pk_block_of(t);
    if (elem0 >= packed_elems)
        return raw_read_range(t, elem0, nelems, out);
    uint64_t in = nelems;
    if (elem0 + in > packed_elems) in = packed_elems - elem0;
    if (packed_read_range(t, elem0, in, out) != 0) return -1;
    if (in < nelems)
        return raw_read_range(t, elem0 + in, nelems - in, out + in);
    return 0;
}

/* Open the packed pair and assign stream segments to directory
 * tensors in directory order (the quantizer's packing order). */
static int packed_open(const char *stream_path, const char *book_path)
{
    g_pk_stream = fopen(stream_path, "rb");
    if (!g_pk_stream) return -1;
    /* The packed reader makes three section reads per range;
     * a large stdio buffer keeps those streaming instead of
     * syscall-bound. */
    setvbuf(g_pk_stream, NULL, _IOFBF, 1 << 18);
    char magic[4];
    if (fread(magic, 1, 4, g_pk_stream) != 4
            || memcmp(magic, "NQ2\0", 4) != 0) return -1;
    g_pk_version = pk_rd_u32(g_pk_stream);
    g_pk_block = pk_rd_u32(g_pk_stream);
    g_pk_entries = pk_rd_u32(g_pk_stream);
    (void)pk_rd_u64(g_pk_stream);           /* total weights */
    g_pk_nblocks = pk_rd_u64(g_pk_stream);
    /* T2 hardening (CODE-REVIEW-2026-11-24): validate the pack
     * geometry before any division or allocation trusts it. */
    if (g_pk_block == 0 || g_pk_block > 4096 || g_pk_entries == 0
        || g_pk_entries > 256) {
        fprintf(stderr, "packed stream header has unsupported "
                "geometry (block %u, entries %u)\n",
                g_pk_block, g_pk_entries);
        return -1;
    }
    uint32_t n_books = 1;
    uint64_t *seg = NULL;
    uint32_t *raw_list = NULL, n_raw = 0;
    uint64_t raw_bytes = 0;
    if (g_pk_version == 2) {
        n_books = pk_rd_u32(g_pk_stream);
        seg = (uint64_t *)malloc(sizeof(uint64_t) * n_books);
        if (!seg) return -1;
        for (uint32_t i = 0; i < n_books; i++) seg[i] = pk_rd_u64(g_pk_stream);
    } else if (g_pk_version == 3) {
        uint32_t n_seg = pk_rd_u32(g_pk_stream);
        if ((int)n_seg != g_ndir) {
            fprintf(stderr, "packed model has %u segments but "
                    "the directory has %d tensors\n",
                    n_seg, g_ndir);
            return -1;
        }
        seg = (uint64_t *)malloc(sizeof(uint64_t) * n_seg);
        if (!seg) return -1;
        for (uint32_t i = 0; i < n_seg; i++)
            seg[i] = pk_rd_u64(g_pk_stream);
        g_pk_gen = pk_rd_u64(g_pk_stream);
        g_pk_flags = pk_rd_u32(g_pk_stream);
        if (g_pk_flags & 1u) {
            g_pk_pq_d = pk_rd_u32(g_pk_stream);
            if (g_pk_pq_d == 0 || g_pk_block % g_pk_pq_d != 0) {
                fprintf(stderr, "packed stream header has an "
                        "invalid PQ subvector dim %u for block "
                        "%u\n", g_pk_pq_d, g_pk_block);
                return -1;
            }
            g_pk_idxw = g_pk_block / g_pk_pq_d;
        }
        if (g_pk_flags & 2u) {
            g_pk_tblock = (uint32_t *)malloc(sizeof(uint32_t) * n_seg);
            if (!g_pk_tblock) return -1;
            for (uint32_t i = 0; i < n_seg; i++) {
                g_pk_tblock[i] = pk_rd_u32(g_pk_stream);
                if (g_pk_tblock[i] == 0 || g_pk_tblock[i] > 4096) {
                    fprintf(stderr, "packed stream header has "
                            "an unsupported per-tensor block %u\n",
                            g_pk_tblock[i]);
                    return -1;
                }
            }
        }
        if (g_pk_flags & 4u) {
            n_raw = pk_rd_u32(g_pk_stream);
            raw_list = (uint32_t *)malloc(sizeof(uint32_t)
                                          * (n_raw ? n_raw : 1));
            if (!raw_list) return -1;
            for (uint32_t i = 0; i < n_raw; i++) {
                raw_list[i] = pk_rd_u32(g_pk_stream);
                if (raw_list[i] >= n_seg) {
                    fprintf(stderr, "packed stream header names "
                            "raw segment %u of %u\n",
                            raw_list[i], n_seg);
                    return -1;
                }
                raw_bytes += g_dir[raw_list[i]].count * 2;
            }
        }
        n_books = n_seg;
    } else if (g_pk_version != 1) {
        return -1;
    }
    {
        off_t hb = tell_of(g_pk_stream);
        g_pk_header = hb > 0 ? (uint64_t)hb : 0;
    }
    /* Read-integrity (Round 4 P0 gap A, generalized): the
     * header's block count must account for the stream's
     * actual bytes exactly: header + index bytes + 2
     * frame-minimum bytes + 2 frame-scale bytes per block,
     * plus the fp16-raw section when present. A truncated or
     * overstated stream is refused here, not discovered
     * mid-read. */
    {
        if (g_pk_nblocks > (UINT64_MAX - g_pk_header) / (g_pk_idxw + 4))
            return -1;      /* header arithmetic would overflow */
        off_t save = tell_of(g_pk_stream);
        if (save < 0 || seek_end(g_pk_stream) != 0)
            return -1;
        off_t fsz = tell_of(g_pk_stream);
        if (fsz < 0 || seek_to(g_pk_stream, (uint64_t)save) != 0)
            return -1;
        uint64_t want = g_pk_header
            + (uint64_t)(g_pk_idxw + 4) * g_pk_nblocks + raw_bytes;
        if ((uint64_t)fsz != want) {
            fprintf(stderr, "packed stream size mismatch: file "
                    "has %lld bytes, header describes %llu\n",
                    (long long)fsz, (unsigned long long)want);
            return -1;
        }
    }
    FILE *bf = fopen(book_path, "rb");
    if (!bf) return -1;
    if (fread(magic, 1, 4, bf) != 4 || memcmp(magic, "NQ2B", 4) != 0)
        return -1;
    uint64_t total_book_floats;
    uint32_t stored_books = 1;
    if (g_pk_version == 3) {
        uint32_t bver = pk_rd_u32(bf);
        uint32_t b_block = pk_rd_u32(bf);
        uint32_t b_entries = pk_rd_u32(bf);
        uint32_t b_books = pk_rd_u32(bf);
        uint64_t b_gen = pk_rd_u64(bf);
        if (g_pk_flags & 1u) {
            uint32_t b_pq = pk_rd_u32(bf);
            if (b_pq != g_pk_pq_d) {
                fprintf(stderr, "stream and book disagree on "
                        "the PQ subvector dim\n");
                return -1;
            }
        }
        if (bver != 3 || b_block != g_pk_block
                || b_entries != g_pk_entries) {
            fprintf(stderr, "stream and book disagree\n");
            return -1;
        }
        if (b_gen != g_pk_gen) {
            fprintf(stderr, "pack identity mismatch: the "
                    "stream carries generation %016llx and the "
                    "book carries generation %016llx; they were "
                    "not packed together and will not be run "
                    "together\n",
                    (unsigned long long)g_pk_gen,
                    (unsigned long long)b_gen);
            return -1;
        }
        stored_books = b_books;
        if (stored_books == 1) {
            total_book_floats = (uint64_t)g_pk_entries * g_pk_block;
        } else {
            total_book_floats = 0;
            for (int i = 0; i < g_ndir; i++) {
                int is_raw = 0;
                for (uint32_t r = 0; r < n_raw; r++)
                    if (raw_list[r] == (uint32_t)i) is_raw = 1;
                if (!is_raw)
                    total_book_floats += (uint64_t)g_pk_entries
                        * (g_pk_tblock ? g_pk_tblock[i] : g_pk_block);
            }
        }
    } else if (g_pk_version == 2) {
        uint32_t bver = pk_rd_u32(bf);
        uint32_t b_block = pk_rd_u32(bf);
        uint32_t b_entries = pk_rd_u32(bf);
        uint32_t b_books = pk_rd_u32(bf);
        if (bver != 2 || b_block != g_pk_block
                || b_entries != g_pk_entries || b_books != n_books) {
            fprintf(stderr, "stream and book disagree\n");
            return -1;
        }
        stored_books = n_books;
        total_book_floats = (uint64_t)n_books * g_pk_entries * g_pk_block;
    } else {
        uint32_t b_block = pk_rd_u32(bf);
        uint32_t b_entries = pk_rd_u32(bf);
        if (b_block != g_pk_block || b_entries != g_pk_entries) {
            fprintf(stderr, "stream and book disagree\n");
            return -1;
        }
        total_book_floats = (uint64_t)g_pk_entries * g_pk_block;
    }
    g_pk_book = (float *)malloc(total_book_floats * sizeof(float));
    if (!g_pk_book) return -1;
    if (fread(g_pk_book, sizeof(float), total_book_floats, bf)
            != total_book_floats) return -1;
    fclose(bf);

    /* Bind segments to directory tensors in directory order
     * (the quantizer's packing order), assign each tensor
     * its book offset, and account for the fp16-raw section. */
    g_pk_book_off = (uint64_t *)calloc((size_t)g_ndir, sizeof(uint64_t));
    g_pk_raw_off = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)g_ndir);
    if (!g_pk_book_off || !g_pk_raw_off) return -1;
    for (int i = 0; i < g_ndir; i++) g_pk_raw_off[i] = ~(uint64_t)0;
    {
        uint64_t raw_cursor = 0;
        for (uint32_t r = 0; r < n_raw; r++) {
            g_pk_raw_off[raw_list[r]] = raw_cursor;
            raw_cursor += g_dir[raw_list[r]].count;
        }
    }
    uint64_t cursor = 0, book_cursor = 0;
    uint32_t books_seen = 0;
    for (int i = 0; i < g_ndir; i++) {
        uint32_t bi = g_pk_tblock ? g_pk_tblock[i] : g_pk_block;
        if (g_pk_raw_off[i] != ~(uint64_t)0) {
            if (seg && seg[i] != 0) {
                fprintf(stderr, "packed segment %d is marked "
                        "raw but holds %llu blocks\n", i,
                        (unsigned long long)seg[i]);
                return -1;
            }
            g_dir[i].block0 = cursor;
            g_dir[i].nblocks = 0;
            continue;
        }
        uint64_t want_blocks;
        if (g_pk_version == 1) {
            want_blocks = g_dir[i].count / g_pk_block;
        } else {
            want_blocks = seg[i];
            /* The segment table must agree with the directory,
             * tensor by tensor: a pack serialized in a
             * different tensor order (or for a different
             * directory) fails loudly here instead of binding
             * stream segments to the wrong weights by
             * position (Codex Astra review H1, 2026-11-25). */
            if (want_blocks != g_dir[i].count / bi) {
                fprintf(stderr, "packed segment %d holds %llu "
                        "blocks but tensor %s has %llu (pack and "
                        "directory do not match)\n", i,
                        (unsigned long long)want_blocks,
                        g_dir[i].name,
                        (unsigned long long)(g_dir[i].count / bi));
                return -1;
            }
        }
        g_dir[i].block0 = cursor;
        g_dir[i].nblocks = want_blocks;
        cursor += want_blocks;
        if (stored_books == 1) {
            g_pk_book_off[i] = 0;
        } else {
            g_pk_book_off[i] = book_cursor;
            book_cursor += (uint64_t)g_pk_entries * bi;
            books_seen++;
        }
    }
    /* Read-integrity (Round 4 P0 gap B): the per-tensor
     * block walk must reconcile with the header's total. */
    if (cursor != g_pk_nblocks) {
        fprintf(stderr, "packed block walk mismatch: directory "
                "accounts for %llu blocks, header says %llu\n",
                (unsigned long long)cursor,
                (unsigned long long)g_pk_nblocks);
        free(seg);
        return -1;
    }
    if (stored_books != 1 && books_seen != stored_books) {
        fprintf(stderr, "packed book holds %u books but %u "
                "packed tensors need one\n",
                stored_books, books_seen);
        return -1;
    }
    if (book_cursor > total_book_floats
            || (stored_books != 1
                && book_cursor != total_book_floats)) {
        fprintf(stderr, "packed book size mismatch\n");
        return -1;
    }
    free(seg);
    free(raw_list);
    if (raw_bytes) {
        g_pk_rawdata = (uint16_t *)malloc(raw_bytes);
        if (!g_pk_rawdata) return -1;
        if (seek_to(g_pk_stream, g_pk_header
                    + (uint64_t)(g_pk_idxw + 4) * g_pk_nblocks) != 0
                || fread(g_pk_rawdata, 1, raw_bytes, g_pk_stream)
                       != raw_bytes)
            return -1;
    }
    if (g_pk_version == 3) {
        if (pk_verify_manifest(stream_path) != 0) return -1;
    } else {
        fprintf(stderr, "notice: legacy pack (format v%u): no "
                "generation identity; the stream and the book "
                "are bound by position, as before\n",
                g_pk_version);
    }
    return 0;
}

/* ================= prefetch pipeline =================
 *
 * JD's two-step prefetch, at tensor granularity: the forward
 * pass consumes weight tensors in a fixed ordinal order. One
 * slot computes while the prefetch thread materializes the
 * next ordinal into the other slot; the ordinal after that is
 * still on disc. Two tensors open at a time, ever.
 */

enum { SLOT_Q = 0, SLOT_K, SLOT_V, SLOT_O, SLOT_GATE, SLOT_UP,
       SLOT_DOWN, SLOTS_PER_LAYER };

/* Wall clock for pipeline telemetry only (never touches the math). */
static double pipe_now(void)
{
#ifdef _WIN32
    static LARGE_INTEGER freq;
    static int have_freq = 0;
    LARGE_INTEGER c;
    if (!have_freq) { QueryPerformanceFrequency(&freq); have_freq = 1; }
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
#endif
}

typedef struct {
    /* Tensor Handshake door (zero mutex, 2026-11-26): every
     * published change bumps it; every waiter opens it before
     * evaluating its predicate. Replaces the lock and condvar.
     * busy is the load token: taken with compare-and-swap by
     * the worker or the consumer, cleared only by its holder,
     * and everything a load writes (the slot's buffer, the
     * last-load and telemetry fields) is owned by the holder. */
    uint32_t door;
    uint32_t exited;        /* worker exit tick (Windows join) */
#ifdef _WIN32
    HANDLE thread;
#else
    pthread_t thread;
#endif
    float *buf[2];
    size_t cap_elems;
    int have[2];
    int want;
    int busy;
    int stop;
    int max_ord;
    /* Telemetry (JD's lookahead, measured): when each ordinal
     * became ready, how long the consumer stalled on misses, how
     * long ready tensors waited on hits (slack), and the load
     * path's own cost. Loads are serialized by the busy flag, so
     * the last-load fields are safe. */
    double *ready_at;
    double load_ms_last;
    uint64_t load_bytes_last;
    double stat_stall_s, stat_slack_s, stat_load_ms;
    uint64_t stat_bytes;
    long stat_hits, stat_miss;
    /* Stall forensics (lab build only): per-ordinal accumulation
     * so every miss is attributable to a layer, a slot, and a
     * cause (waited on the worker, or the consumer gave up and
     * loaded the tensor itself). */
    long *fx_miss_count, *fx_self_count, *fx_load_count;
    double *fx_miss_wait_s, *fx_load_ms_sum;
} Pipe;

static Pipe g_pipe;

static const TEnt *ord_ent(int ord)
{
    int layer = ord / SLOTS_PER_LAYER;
    int slot = ord % SLOTS_PER_LAYER;
    static const char *names[SLOTS_PER_LAYER] = {
        "self_attn.q_proj.weight", "self_attn.k_proj.weight",
        "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight",
        "mlp.down_proj.weight"
    };
    char full[256];
    snprintf(full, sizeof(full), "encoder.layers.%d.%s", layer, names[slot]);
    return dir_find(full);
}

/* The architecture globals are defined in the model
 * section below; tentative declarations so the shape
 * validator can sit with the pipe code it guards.
 * load_model fills them before the validator runs. */
static int M_H, M_L, M_HEADS, M_KVHEADS, M_HD, M_FFN,
    M_VOCAB;
static TEnt *g_head_ent;

/* Exact per-layer projection shapes, validated before any
 * worker starts (Sol H5). The pipeline stages each projection
 * into a shared slot buffer sized by the largest tensor, and
 * the matmuls consume architecture-derived dimensions; before
 * this check, a projection was verified only against the
 * buffer capacity, so a short one left stale bytes in the
 * reused buffer and a transposed same-count one passed every
 * test. The architecture is derived from layer 0 and the
 * embedding, so layer 0's row counts are the derivation
 * itself; every other tensor, and every column count, is
 * checked exactly here. The head is checked too: head_all
 * tiles it as M_VOCAB rows of M_H. */
static int validate_projection_shapes(void)
{
    int qdim = M_HEADS * M_HD, kv_dim = M_KVHEADS * M_HD;
    for (int ord = 0; ord < M_L * SLOTS_PER_LAYER; ord++) {
        const TEnt *t = ord_ent(ord);
        int rows, cols;
        if (!t) {
            fprintf(stderr, "geometry: no tensor for ordinal "
                    "%d\n", ord);
            return -1;
        }
        switch (ord % SLOTS_PER_LAYER) {
        case SLOT_Q: rows = qdim; cols = M_H; break;
        case SLOT_K: case SLOT_V: rows = kv_dim; cols = M_H; break;
        case SLOT_O: rows = M_H; cols = qdim; break;
        case SLOT_GATE: case SLOT_UP: rows = M_FFN; cols = M_H; break;
        default: rows = M_H; cols = M_FFN; break; /* SLOT_DOWN */
        }
        if (t->rows != rows || t->cols != cols) {
            fprintf(stderr, "geometry: %s is %dx%d, the "
                    "architecture requires %dx%d\n",
                    t->name, t->rows, t->cols, rows, cols);
            return -1;
        }
    }
    if (!g_head_ent || g_head_ent->rows != M_VOCAB
            || g_head_ent->cols != M_H) {
        fprintf(stderr, "geometry: diffusion_head.weight must "
                "be %dx%d\n", M_VOCAB, M_H);
        return -1;
    }
    return 0;
}

static void pipe_load(int slot, int ord)
{
    const TEnt *t = ord_ent(ord);
    if (!t || t->count > g_pipe.cap_elems) {
        fprintf(stderr, "pipe: tensor for ordinal %d missing/oversize\n", ord);
        exit(1);
    }
    double t0 = pipe_now();
    if (src_read_range(t, 0, t->count, g_pipe.buf[slot]) != 0) {
        fprintf(stderr, "pipe: read failed for %s\n", t->name);
        exit(1);
    }
    g_pipe.load_ms_last = (pipe_now() - t0) * 1000.0;
    g_pipe.load_bytes_last = t->count * sizeof(float);
}

/* Called by the load-token holder once the ordinal's buffer is
 * complete, before have[] is published. */
static void pipe_mark_ready(int ord)
{
    g_pipe.ready_at[ord] = pipe_now();
    g_pipe.stat_load_ms += g_pipe.load_ms_last;
    g_pipe.stat_bytes += g_pipe.load_bytes_last;
    g_pipe.fx_load_ms_sum[ord] += g_pipe.load_ms_last;
    g_pipe.fx_load_count[ord]++;
}

static HS_THREAD_FN(pipe_worker, unused)
{
    (void)unused;
    for (;;) {
        uint32_t d = hs_door_open(&g_pipe.door);
        if (HS_LD(&g_pipe.stop)) break;
        int ord = HS_LD(&g_pipe.want);
        if (ord >= 0 && ord <= g_pipe.max_ord
                && HS_LD(&g_pipe.have[ord & 1]) != ord
                && hs_cas_int(&g_pipe.busy, 0, 1)) {
            /* Re-check under the token: the consumer may have
             * loaded it between the read and the claim. want
             * cannot move past ord until ord is resident. */
            if (HS_LD(&g_pipe.have[ord & 1]) != ord) {
                pipe_load(ord & 1, ord);
                pipe_mark_ready(ord);
                HS_ST(&g_pipe.have[ord & 1], ord);
            }
            HS_ST(&g_pipe.busy, 0);
            hs_door_bump(&g_pipe.door);
            continue;
        }
        hs_door_wait(&g_pipe.door, d);
    }
    hs_exit_tick(&g_pipe.exited);
    HS_THREAD_RETURN;
}

static void pipe_init(int layers)
{
    size_t max_elems = 0;
    int max_ord = layers * SLOTS_PER_LAYER - 1;
    for (int o = 0; o <= max_ord; o++) {
        const TEnt *t = ord_ent(o);
        if (t && t->count > max_elems) max_elems = t->count;
    }
    g_pipe.cap_elems = max_elems;
    g_pipe.buf[0] = (float *)malloc(max_elems * sizeof(float));
    g_pipe.buf[1] = (float *)malloc(max_elems * sizeof(float));
    if (!g_pipe.buf[0] || !g_pipe.buf[1]) {
        fprintf(stderr, "pipe: out of memory\n");
        exit(1);
    }
    g_pipe.have[0] = g_pipe.have[1] = -1;
    g_pipe.want = -1;
    g_pipe.max_ord = max_ord;
    g_pipe.ready_at = (double *)calloc((size_t)max_ord + 1, sizeof(double));
    g_pipe.fx_miss_count = (long *)calloc((size_t)max_ord + 1, sizeof(long));
    g_pipe.fx_self_count = (long *)calloc((size_t)max_ord + 1, sizeof(long));
    g_pipe.fx_load_count = (long *)calloc((size_t)max_ord + 1, sizeof(long));
    g_pipe.fx_miss_wait_s = (double *)calloc((size_t)max_ord + 1, sizeof(double));
    g_pipe.fx_load_ms_sum = (double *)calloc((size_t)max_ord + 1, sizeof(double));
    if (!g_pipe.ready_at || !g_pipe.fx_miss_count || !g_pipe.fx_self_count
            || !g_pipe.fx_load_count || !g_pipe.fx_miss_wait_s
            || !g_pipe.fx_load_ms_sum) {
        fprintf(stderr, "pipe: out of memory\n");
        exit(1);
    }
    g_pipe.stat_stall_s = g_pipe.stat_slack_s = g_pipe.stat_load_ms = 0.0;
    g_pipe.stat_bytes = 0;
    g_pipe.stat_hits = g_pipe.stat_miss = 0;
#ifdef _WIN32
    g_pipe.thread = CreateThread(NULL, 0, pipe_worker, NULL, 0, NULL);
#else
    pthread_create(&g_pipe.thread, NULL, pipe_worker, NULL);
#endif
}

/* Get the materialized weights for ordinal ord, and set the
 * prefetch of ord+1 in motion. The returned buffer is valid
 * until the request for ord+2. */
static const float *pipe_get(int ord)
{
    /* If the prefetch thread has not produced ord, the consumer
     * takes the load token (busy) with compare-and-swap before
     * it loads, so the prefetcher cannot start the same load
     * into the same slot. Zero mutex, 2026-11-26. */
    double t_entry = pipe_now();
    int was_ready = 0;
    int self_loaded = 0;
    was_ready = (HS_LD(&g_pipe.have[ord & 1]) == ord);
    if (was_ready) {
        g_pipe.stat_hits++;
        g_pipe.stat_slack_s += pipe_now() - g_pipe.ready_at[ord];
    }
    for (;;) {
        uint32_t d = hs_door_open(&g_pipe.door);
        if (HS_LD(&g_pipe.have[ord & 1]) == ord) break;
        if (hs_cas_int(&g_pipe.busy, 0, 1)) {
            if (HS_LD(&g_pipe.have[ord & 1]) != ord) {
                self_loaded = 1;
                pipe_load(ord & 1, ord);
                pipe_mark_ready(ord);
                HS_ST(&g_pipe.have[ord & 1], ord);
            }
            HS_ST(&g_pipe.busy, 0);
            hs_door_bump(&g_pipe.door);
            break;
        }
        hs_door_wait(&g_pipe.door, d);
    }
    if (ord + 1 <= g_pipe.max_ord) {
        HS_ST(&g_pipe.want, ord + 1);
        hs_door_bump(&g_pipe.door);
    }
    if (!was_ready) {
        double wait_s = pipe_now() - t_entry;
        g_pipe.stat_miss++;
        g_pipe.stat_stall_s += wait_s;
        g_pipe.fx_miss_count[ord]++;
        g_pipe.fx_miss_wait_s[ord] += wait_s;
        if (self_loaded) g_pipe.fx_self_count[ord]++;
    }
    return g_pipe.buf[ord & 1];
}

static void pipe_report(void)
{
    long total = g_pipe.stat_hits + g_pipe.stat_miss;
    if (total == 0) return;
    printf("prefetch telemetry: %ld requests, %ld hits (%.1f%%), "
           "%ld misses\n",
           total, g_pipe.stat_hits,
           100.0 * (double)g_pipe.stat_hits / (double)total,
           g_pipe.stat_miss);
    printf("  consumer stall on misses: %.1f ms total; "
           "mean ready slack on hits: %.1f ms\n",
           g_pipe.stat_stall_s * 1000.0,
           g_pipe.stat_hits
               ? g_pipe.stat_slack_s * 1000.0 / g_pipe.stat_hits : 0.0);
    if (g_pipe.stat_load_ms > 0)
        printf("  load path (disc + reconstruct): %.1f ms for "
               "%.2f GB expanded, %.0f MB/sec\n",
               g_pipe.stat_load_ms,
               (double)g_pipe.stat_bytes / 1e9,
               (double)g_pipe.stat_bytes
                   / (g_pipe.stat_load_ms / 1000.0) / 1e6);
    if (g_forensics) {
        printf("  stall forensics by ordinal (misses only; self = "
               "consumer loaded it itself):\n");
        for (int o = 0; o <= g_pipe.max_ord; o++) {
            if (!g_pipe.fx_miss_count[o]) continue;
            const TEnt *t = ord_ent(o);
            printf("    ord %3d %-44s misses %4ld self %4ld "
                   "wait %9.1f ms (mean %7.1f) load mean %7.1f ms\n",
                   o, t ? t->name : "?",
                   g_pipe.fx_miss_count[o], g_pipe.fx_self_count[o],
                   g_pipe.fx_miss_wait_s[o] * 1000.0,
                   g_pipe.fx_miss_wait_s[o] * 1000.0
                       / (double)g_pipe.fx_miss_count[o],
                   g_pipe.fx_load_count[o]
                       ? g_pipe.fx_load_ms_sum[o]
                             / (double)g_pipe.fx_load_count[o]
                       : 0.0);
        }
    }
}

static void pipe_shutdown(void)
{
    HS_ST(&g_pipe.stop, 1);
    hs_door_bump(&g_pipe.door);
#ifdef _WIN32
    hs_wait_count(&g_pipe.exited, 1u);
    CloseHandle(g_pipe.thread);
#else
    pthread_join(g_pipe.thread, NULL);
#endif
}

/* ================= model ================= */

static int M_H = 3072;          /* hidden size */
static int M_L = 26;            /* layers */
static int M_HEADS = 32;
static int M_KVHEADS = 8;
static int M_HD = 128;          /* head dim */
static int M_FFN = 9216;
static int M_VOCAB = 131072;
static int M_ED = 16;           /* continuous embedding dim */
static float M_EPS = 1e-5f;

static float *g_norm_in = NULL;     /* [L][H] */
static float *g_norm_post = NULL;   /* [L][H] */
static float *g_norm_final = NULL;  /* [H] */
static float *g_in_linear = NULL;   /* [H][ED] */
static float *g_sc_linear = NULL;   /* [H][ED] */
static float *g_gamma_linear = NULL;/* [H][64] */
static float *g_E = NULL;           /* [VOCAB][ED], rows normalized */
static double g_gamma0 = -3.0, g_gamma1 = 6.0;

static float *load_small(const char *name)
{
    TEnt *t = dir_find(name);
    if (!t) { fprintf(stderr, "missing tensor %s\n", name); exit(1); }
    float *buf = (float *)malloc(t->count * sizeof(float));
    if (!buf || src_read_range(t, 0, t->count, buf) != 0) {
        fprintf(stderr, "cannot load %s\n", name);
        exit(1);
    }
    return buf;
}

/* load_small with an architecture conformance check (Codex
 * Astra review H4, 2026-11-25): the tensor's own span check
 * cannot catch a tensor whose declared count is smaller than
 * the extent its consumer reads (the layer-norm copy reads
 * M_H floats whatever the norm tensor declares). A checkpoint
 * whose shapes disagree with the derived architecture fails
 * loudly here, before any workspace is allocated or worker
 * started, instead of over-reading the allocation. */
static float *load_small_req(const char *name, uint64_t need)
{
    TEnt *t = dir_find(name);
    if (!t) { fprintf(stderr, "missing tensor %s\n", name); exit(1); }
    if (t->count < need) {
        fprintf(stderr, "tensor %s holds %llu elements, the "
                "architecture requires %llu\n", name,
                (unsigned long long)t->count,
                (unsigned long long)need);
        exit(1);
    }
    return load_small(name);
}

/* YaRN rotary tables, following the reference exactly:
 * factor = max_pos / original_max_pos (0.25 for this model),
 * correction ramp between beta_fast and beta_slow dims. */
static float *g_rope_cos = NULL, *g_rope_sin = NULL;  /* [maxpos][HD] */
static int g_rope_max = 0;

static void rope_init(int max_pos)
{
    const double theta = 1000000.0;
    const double orig_max = 16384.0;
    const double factor = 4096.0 / orig_max;
    const double beta_fast = 32.0, beta_slow = 1.0;
    int half = M_HD / 2;
    double inv_freq[64];
    double corr = 2.0 * log(theta);
    double low_d = M_HD * log(orig_max / (beta_fast * 2.0 * 3.141592653589793))
                   / corr;
    double high_d = M_HD * log(orig_max / (beta_slow * 2.0 * 3.141592653589793))
                    / corr;
    int low = (int)floor(low_d); if (low < 0) low = 0;
    int high = (int)ceil(high_d); if (high > M_HD - 1) high = M_HD - 1;
    for (int i = 0; i < half; i++) {
        double pos_freq = pow(theta, (double)(2 * i) / M_HD);
        double inv_extrap = 1.0 / pos_freq;
        double inv_interp = 1.0 / (factor * pos_freq);
        double ramp = ((double)i - low) / (high - low > 0.001 ? high - low : 0.001);
        if (ramp < 0.0) ramp = 0.0;
        if (ramp > 1.0) ramp = 1.0;
        double ef = 1.0 - ramp;
        inv_freq[i] = inv_interp * (1.0 - ef) + inv_extrap * ef;
    }
    g_rope_max = max_pos;
    g_rope_cos = (float *)malloc((size_t)max_pos * M_HD * sizeof(float));
    g_rope_sin = (float *)malloc((size_t)max_pos * M_HD * sizeof(float));
    if (!g_rope_cos || !g_rope_sin) { fprintf(stderr, "oom rope\n"); exit(1); }
    for (int p = 0; p < max_pos; p++) {
        for (int i = 0; i < half; i++) {
            double ang = inv_freq[i] * p;
            float c = (float)cos(ang), s = (float)sin(ang);
            g_rope_cos[(size_t)p * M_HD + i] = c;
            g_rope_cos[(size_t)p * M_HD + half + i] = c;
            g_rope_sin[(size_t)p * M_HD + i] = s;
            g_rope_sin[(size_t)p * M_HD + half + i] = s;
        }
    }
}

/* KV cache: bf16 storage, fp32 math. K is stored post-rotary,
 * exactly as the reference caches it. */
typedef struct {
    uint16_t **k, **v;      /* [layer][cap * kv_dim] */
    int cap;
    int len;                /* committed positions */
} KVCache;

static KVCache g_cache;

static void cache_init(int cap)
{
    int kv_dim = M_KVHEADS * M_HD;
    g_cache.k = (uint16_t **)malloc(sizeof(uint16_t *) * M_L);
    g_cache.v = (uint16_t **)malloc(sizeof(uint16_t *) * M_L);
    g_cache.cap = cap;
    g_cache.len = 0;
    for (int l = 0; l < M_L; l++) {
        g_cache.k[l] = (uint16_t *)malloc((size_t)cap * kv_dim * 2);
        g_cache.v[l] = (uint16_t *)malloc((size_t)cap * kv_dim * 2);
        if (!g_cache.k[l] || !g_cache.v[l]) {
            fprintf(stderr, "oom cache\n");
            exit(1);
        }
    }
}

static uint16_t f32_to_bf16(float f)
{
    /* round to nearest even, matching the reference's cast;
     * plain truncation biased every cached key and value down */
    uint32_t bits;
    memcpy(&bits, &f, 4);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u; /* NaN -> bf16 quiet NaN; without this the rounding add carries into the sign bit and erases the NaN (Archie P0-5, guard from littlenemo/src/attn.c) */
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

/* ================= encoder ================= */

typedef struct {
    float *xn;        /* [maxn][H] normed input */
    float *q;         /* [maxn][HEADS*HD] */
    float *kcur;      /* [maxn][KVHEADS*HD] */
    float *vcur;      /* [maxn][KVHEADS*HD] */
    float *att;       /* [maxn][HEADS*HD] */
    float *gate;      /* [maxn][FFN] */
    float *up;        /* [maxn][FFN] */
    float *tmp;       /* [maxn][H] */
    int maxn;
} WS;

static WS ws_alloc(int maxn)
{
    WS w;
    w.maxn = maxn;
    w.xn = (float *)malloc((size_t)maxn * M_H * sizeof(float));
    w.q = (float *)malloc((size_t)maxn * M_HEADS * M_HD * sizeof(float));
    w.kcur = (float *)malloc((size_t)maxn * M_KVHEADS * M_HD * sizeof(float));
    w.vcur = (float *)malloc((size_t)maxn * M_KVHEADS * M_HD * sizeof(float));
    w.att = (float *)malloc((size_t)maxn * M_HEADS * M_HD * sizeof(float));
    w.gate = (float *)malloc((size_t)maxn * M_FFN * sizeof(float));
    w.up = (float *)malloc((size_t)maxn * M_FFN * sizeof(float));
    w.tmp = (float *)malloc((size_t)maxn * M_H * sizeof(float));
    if (!w.xn || !w.q || !w.kcur || !w.vcur || !w.att || !w.gate
            || !w.up || !w.tmp) {
        fprintf(stderr, "oom workspace\n");
        exit(1);
    }
    return w;
}

enum { ATT_WRITE = 0, ATT_READ = 1, ATT_BLOCK_ONLY = 2 };

typedef struct {
    const float *q;         /* [n][HEADS*HD], post-rotary */
    const float *kcur;      /* [n][KV] current block keys */
    const float *vcur;
    const int *pos;         /* [n] query positions */
    float *att;             /* [n][HEADS*HD] out */
    int n, layer, mode, clen;
} AttCtx;

static void att_work(void *vctx, int worker, int nw)
{
    AttCtx *c = (AttCtx *)vctx;
    int kv_dim = M_KVHEADS * M_HD;
    int groups = M_HEADS / M_KVHEADS;
    int total_qh = c->n * M_HEADS;
    int a0 = (int)((int64_t)total_qh * worker / nw);
    int a1 = (int)((int64_t)total_qh * (worker + 1) / nw);
    int total_keys = (c->mode == ATT_BLOCK_ONLY) ? c->n : c->clen + c->n;
    const uint16_t *ck = c->layer >= 0 ? g_cache.k[c->layer] : NULL;
    const uint16_t *cv = c->layer >= 0 ? g_cache.v[c->layer] : NULL;
    float *scores = (float *)malloc(sizeof(float) * total_keys);
    if (!scores) exit(1);
    for (int a = a0; a < a1; a++) {
        int i = a / M_HEADS;
        int h = a % M_HEADS;
        int kh = h / groups;
        const float *qv = c->q + (size_t)i * M_HEADS * M_HD + h * M_HD;
        double mx = -1e30;
        for (int j = 0; j < total_keys; j++) {
            int allowed;
            if (c->mode == ATT_WRITE) {
                int kpos = j < c->clen ? j : c->pos[j - c->clen];
                allowed = kpos <= c->pos[i];
            } else {
                allowed = 1;
            }
            if (!allowed) { scores[j] = -1e30f; continue; }
            double dot = 0.0;
            if (j < c->clen && c->mode != ATT_BLOCK_ONLY) {
                const uint16_t *kv = ck + (size_t)j * kv_dim + kh * M_HD;
                for (int d = 0; d < M_HD; d++)
                    dot += (double)qv[d] * bf16_to_float(kv[d]);
            } else {
                const float *kv = c->kcur
                    + (size_t)(j - (c->mode == ATT_BLOCK_ONLY ? 0 : c->clen))
                          * kv_dim + kh * M_HD;
                for (int d = 0; d < M_HD; d++) dot += (double)qv[d] * kv[d];
            }
            double s = dot * (1.0 / sqrt((double)M_HD));
            scores[j] = (float)s;
            if (s > mx) mx = s;
        }
        double sum = 0.0;
        for (int j = 0; j < total_keys; j++) {
            if (scores[j] <= -1e29f) { scores[j] = 0.0f; continue; }
            scores[j] = (float)exp((double)scores[j] - mx);
            sum += scores[j];
        }
        float *ov = c->att + (size_t)i * M_HEADS * M_HD + h * M_HD;
        for (int d = 0; d < M_HD; d++) ov[d] = 0.0f;
        if (sum <= 0.0) continue;
        double inv = 1.0 / sum;
        for (int j = 0; j < total_keys; j++) {
            if (scores[j] == 0.0f) continue;
            double p = scores[j] * inv;
            if (j < c->clen && c->mode != ATT_BLOCK_ONLY) {
                const uint16_t *vv = cv + (size_t)j * kv_dim + kh * M_HD;
                for (int d = 0; d < M_HD; d++)
                    ov[d] += (float)(p * bf16_to_float(vv[d]));
            } else {
                const float *vv = c->vcur
                    + (size_t)(j - (c->mode == ATT_BLOCK_ONLY ? 0 : c->clen))
                          * kv_dim + kh * M_HD;
                for (int d = 0; d < M_HD; d++) ov[d] += (float)(p * vv[d]);
            }
        }
    }
    free(scores);
}

/* ================= fidelity lab (2026-11-27) =================
 *
 * Teacher-forced scoring and calibration taps for the fidelity
 * roadmap (docs/ROADMAP.md, methods 1 to 5). Co-implemented by
 * Cortana at JD's direction; the engine is Elfie's. Everything
 * here is opt-in: without --teacher or --calib-dump the engine
 * runs exactly the code paths it always has, and the pinned
 * anchors are unchanged.
 *
 * --teacher FILE      one token-id sequence per line. Each line is
 *                     scored in blocks of --block: the first block
 *                     is encoded clean as the prefix, then every
 *                     later block is noised to each gamma in
 *                     --teacher-gammas from its own true embedding
 *                     (z = alpha * E[id] + sigma * eps, with eps
 *                     from a counter-based generator keyed on the
 *                     sequence, block and gamma), denoised once,
 *                     scored, and then encoded clean before the
 *                     next block. This is the denoising task the
 *                     model was trained on, with real text as the
 *                     clean side, so it needs no sampler and is
 *                     deterministic by construction.
 * --teacher-ref FILE  the raw model's conditional logits, float32.
 * --teacher-write     write --teacher-ref (raw run); otherwise read
 *                     it and score against it (KL(raw || this),
 *                     top-1 and top-5 agreement).
 * --teacher-out FILE  per-position TSV plus a summary.
 * --calib-dump DIR    append every projection input (per layer:
 *                     qkv, o, gate/up, down) and the diffusion
 *                     head input as float32 rows, for the
 *                     activation-aware quantizer's Hessians.
 * --fast-matmul       eight float lanes per dot product, combined
 *                     in double, in a fixed order (so results do
 *                     not depend on the thread count). Several
 *                     times faster than the exact path; for lab
 *                     comparisons where raw and pack both use it.
 */

static const char *g_teacher_path = NULL;
static const char *g_teacher_ref = NULL;
static const char *g_teacher_out = NULL;
static const char *g_teacher_gammas = NULL;
static int g_teacher_write = 0;
static const char *g_calib_dir = NULL;
static FILE **g_calib_f = NULL;   /* [M_L * 4 + 1], opened lazily */

static void calib_tap(int layer, int which, const float *x, int n,
                      int dim)
{
    if (!g_calib_dir) return;
    int nl = M_L;
    if (!g_calib_f) {
        g_calib_f = (FILE **)calloc((size_t)nl * 4 + 1, sizeof(FILE *));
        if (!g_calib_f) { fprintf(stderr, "oom calib\n"); exit(1); }
    }
    static const char *tag[5] = { "qkv", "o", "gu", "down", "head" };
    int slot = layer < 0 ? nl * 4 : layer * 4 + which;
    if (!g_calib_f[slot]) {
        char path[1024];
        if (layer < 0)
            snprintf(path, sizeof(path), "%s/head.f32", g_calib_dir);
        else
            snprintf(path, sizeof(path), "%s/L%02d.%s.f32", g_calib_dir,
                     layer, tag[which]);
        g_calib_f[slot] = fopen(path, "ab");
        if (!g_calib_f[slot]) {
            fprintf(stderr, "calib: cannot open %s\n", path);
            exit(1);
        }
    }
    if (fwrite(x, sizeof(float), (size_t)n * dim, g_calib_f[slot])
            != (size_t)n * dim) {
        fprintf(stderr, "calib: short write\n");
        exit(1);
    }
}

static void calib_close(void)
{
    if (!g_calib_f) return;
    for (int i = 0; i < M_L * 4 + 1; i++)
        if (g_calib_f[i]) fclose(g_calib_f[i]);
    free(g_calib_f);
    g_calib_f = NULL;
}


/* hidden: [n][H] in/out (residual stream). pos: [n] positions. */
static void encoder_layer(float *hidden, const int *pos, int n, int layer,
                          int mode, WS *w)
{
    int qdim = M_HEADS * M_HD, kv_dim = M_KVHEADS * M_HD;
    int base = layer * SLOTS_PER_LAYER;
    rmsnorm(w->xn, hidden, g_norm_in + (size_t)layer * M_H, n, M_H, M_EPS);
    calib_tap(layer, 0, w->xn, n, M_H);
    matmul(w->xn, pipe_get(base + SLOT_Q), w->q, n, qdim, M_H);
    matmul(w->xn, pipe_get(base + SLOT_K), w->kcur, n, kv_dim, M_H);
    matmul(w->xn, pipe_get(base + SLOT_V), w->vcur, n, kv_dim, M_H);
    /* rotary, in place on q and kcur */
    for (int i = 0; i < n; i++) {
        const float *cs = g_rope_cos + (size_t)pos[i] * M_HD;
        const float *sn = g_rope_sin + (size_t)pos[i] * M_HD;
        float *vecs[2] = { w->q + (size_t)i * qdim, NULL };
        vecs[1] = w->kcur + (size_t)i * kv_dim;
        int dims[2] = { qdim, kv_dim };
        for (int v = 0; v < 2; v++) {
            float *x = vecs[v];
            for (int off = 0; off < dims[v]; off += M_HD) {
                float *xh = x + off;
                float hold[64];
                for (int d = 0; d < M_HD / 2; d++) hold[d] = xh[d];
                for (int d = 0; d < M_HD / 2; d++) {
                    float x1 = hold[d], x2 = xh[M_HD / 2 + d];
                    xh[d] = x1 * cs[d] - x2 * sn[d];
                    xh[M_HD / 2 + d] = x2 * cs[M_HD / 2 + d]
                                       + x1 * sn[M_HD / 2 + d];
                }
            }
        }
        /* Llama-4 style query scaling (1.0 below 16384) */
        double sc = 1.0 + 0.1 * log(1.0 + floor(pos[i] / 16384.0));
        if (sc != 1.0) {
            float *x = w->q + (size_t)i * qdim;
            for (int d = 0; d < qdim; d++) x[d] = (float)(x[d] * sc);
        }
    }
    if (mode == ATT_WRITE) {
        int kv_dim2 = kv_dim;
        for (int i = 0; i < n; i++) {
            uint16_t *kd = g_cache.k[layer] + (size_t)(g_cache.len + i) * kv_dim2;
            uint16_t *vd = g_cache.v[layer] + (size_t)(g_cache.len + i) * kv_dim2;
            for (int d = 0; d < kv_dim2; d++) {
                kd[d] = f32_to_bf16(w->kcur[(size_t)i * kv_dim2 + d]);
                vd[d] = f32_to_bf16(w->vcur[(size_t)i * kv_dim2 + d]);
            }
        }
    }
    AttCtx ac;
    ac.q = w->q; ac.kcur = w->kcur; ac.vcur = w->vcur; ac.pos = pos;
    ac.att = w->att; ac.n = n; ac.layer = layer; ac.mode = mode;
    ac.clen = g_cache.len;
    pool_run(att_work, &ac);
    calib_tap(layer, 1, w->att, n, qdim);
    matmul(w->att, pipe_get(base + SLOT_O), w->tmp, n, M_H, qdim);
    for (int i = 0; i < n * M_H; i++) hidden[i] += w->tmp[i];

    rmsnorm(w->xn, hidden, g_norm_post + (size_t)layer * M_H, n, M_H, M_EPS);
    calib_tap(layer, 2, w->xn, n, M_H);
    matmul(w->xn, pipe_get(base + SLOT_GATE), w->gate, n, M_FFN, M_H);
    matmul(w->xn, pipe_get(base + SLOT_UP), w->up, n, M_FFN, M_H);
    for (int i = 0; i < n * M_FFN; i++)
        w->gate[i] = silu_f(w->gate[i]) * w->up[i];
    calib_tap(layer, 3, w->gate, n, M_FFN);
    matmul(w->gate, pipe_get(base + SLOT_DOWN), w->tmp, n, M_H, M_FFN);
    for (int i = 0; i < n * M_H; i++) hidden[i] += w->tmp[i];
}

/* Full backbone pass. ATT_WRITE commits KV and advances the
 * cache length after the pass. Returns hidden states after the
 * final norm in `hidden`. */
static void encoder_forward(float *hidden, const int *pos, int n, int mode,
                            WS *w)
{
    for (int l = 0; l < M_L; l++)
        encoder_layer(hidden, pos, n, l, mode, w);
    rmsnorm(w->tmp, hidden, g_norm_final, n, M_H, M_EPS);
    memcpy(hidden, w->tmp, (size_t)n * M_H * sizeof(float));
    if (mode == ATT_WRITE) g_cache.len += n;
}

/* ================= diffusion ================= */

static TEnt *g_head_ent = NULL;
static TEnt *g_embed_ent = NULL;

/* Diffusion-head logits for all B hidden rows at once, streaming
 * the head matrix in row tiles: each tile is read from disc once
 * and multiplied against every position. The full matrix is
 * never materialized, and the head crosses the disc-to-CPU path
 * once per pass instead of once per position. */
static void head_all(const float *h, int B, float *logits)
{
    const int TILE = 2048;
    float *tile = (float *)malloc((size_t)TILE * M_H * sizeof(float));
    float *tmp = (float *)malloc((size_t)B * TILE * sizeof(float));
    if (!tile || !tmp) { fprintf(stderr, "oom head tile\n"); exit(1); }
    for (int r0 = 0; r0 < M_VOCAB; r0 += TILE) {
        int rows = M_VOCAB - r0 < TILE ? M_VOCAB - r0 : TILE;
        if (src_read_range(g_head_ent, (uint64_t)r0 * M_H,
                           (uint64_t)rows * M_H, tile) != 0) {
            fprintf(stderr, "head read failed\n");
            exit(1);
        }
        matmul(h, tile, tmp, B, rows, M_H);
        for (int i = 0; i < B; i++)
            for (int j = 0; j < rows; j++)
                logits[(size_t)i * M_VOCAB + r0 + j]
                    = tmp[(size_t)i * rows + j];
    }
    free(tile);
    free(tmp);
}

/* softmax(logits) @ E for one position: the model's clean
 * embedding estimate. */
static void mean_from_logits(const float *logits, float *mean_out)
{
    double mx = -1e30;
    for (int v = 0; v < M_VOCAB; v++)
        if (logits[v] > mx) mx = logits[v];
    double sum = 0.0;
    /* Accumulate in double: summing 131,072 probability-weighted
     * rows into a float loses real digits off the mean. */
    double acc[64];
    for (int d = 0; d < M_ED; d++) acc[d] = 0.0;
    for (int v = 0; v < M_VOCAB; v++) {
        double p = exp((double)logits[v] - mx);
        sum += p;
        const float *erow = g_E + (size_t)v * M_ED;
        for (int d = 0; d < M_ED; d++) acc[d] += p * erow[d];
    }
    for (int d = 0; d < M_ED; d++) mean_out[d] = (float)(acc[d] / sum);
}

/* One denoiser evaluation, mirroring the reference
 * _denoise_block. z is [B][ED] in double. Fills the conditional
 * logits [B][VOCAB], the guided estimate x_guided [B][ED], and
 * the raw conditional mean cond_mean [B][ED]. */
static void denoise(const double *z, double gamma, const float *selfcond,
                    double guidance, const int *bpos, int B,
                    float *logits, float *x_guided, float *cond_mean,
                    WS *w)
{
    double alpha_sq = 1.0 / (1.0 + exp(gamma));
    double sigma_sq = 1.0 / (1.0 + exp(-gamma));
    double alpha = sqrt(alpha_sq);
    double zvar = alpha_sq / M_ED + sigma_sq;
    double zscale = 1.0 / sqrt(zvar);

    float *xin = (float *)malloc((size_t)B * M_ED * sizeof(float));
    float *h = (float *)malloc((size_t)B * M_H * sizeof(float));
    float *hu = (float *)malloc((size_t)B * M_H * sizeof(float));
    float *tmp = (float *)malloc((size_t)B * M_H * sizeof(float));
    if (!xin || !h || !hu || !tmp) { fprintf(stderr, "oom denoise\n"); exit(1); }
    for (int i = 0; i < B * M_ED; i++) xin[i] = (float)(z[i] * zscale);
    matmul(xin, g_in_linear, h, B, M_H, M_ED);
    memcpy(hu, h, (size_t)B * M_H * sizeof(float));
    if (selfcond) {
        float *scin = (float *)malloc((size_t)B * M_ED * sizeof(float));
        if (!scin) { fprintf(stderr, "oom denoise\n"); exit(1); }
        double s = sqrt((double)M_ED);
        for (int i = 0; i < B * M_ED; i++) scin[i] = (float)(selfcond[i] * s);
        matmul(scin, g_sc_linear, tmp, B, M_H, M_ED);
        for (int i = 0; i < B * M_H; i++) h[i] += tmp[i];
        free(scin);
    }
    /* gamma (log-SNR) embedding: sin/cos of exp-spaced freqs */
    {
        float ge[64];
        float *grow = (float *)malloc((size_t)M_H * sizeof(float));
        if (!grow) { fprintf(stderr, "oom denoise\n"); exit(1); }
        for (int j = 0; j < 32; j++) {
            double fr = exp(-5.0 + (10.0 * j) / 31.0);
            ge[j] = (float)sin(fr * gamma);
            ge[32 + j] = (float)cos(fr * gamma);
        }
        matmul(ge, g_gamma_linear, grow, 1, M_H, 64);
        for (int i = 0; i < B; i++)
            for (int d = 0; d < M_H; d++) {
                h[(size_t)i * M_H + d] += grow[d];
                hu[(size_t)i * M_H + d] += grow[d];
            }
        free(grow);
    }
    /* The output prior (alpha / sigma_sq) * (z @ E^T) does not
     * depend on the hidden states, so it is computed once and
     * added to both the conditional and unconditional logits. */
    double prior = alpha / sigma_sq;
    float *prior_dot = (float *)malloc((size_t)B * M_VOCAB * sizeof(float));
    float *zf = (float *)malloc((size_t)B * M_ED * sizeof(float));
    if (!prior_dot || !zf) { fprintf(stderr, "oom denoise\n"); exit(1); }
    for (int i = 0; i < B * M_ED; i++) zf[i] = (float)z[i];
    matmul(zf, g_E, prior_dot, B, M_VOCAB, M_ED);
    for (uint64_t i = 0; i < (uint64_t)B * M_VOCAB; i++)
        prior_dot[i] = (float)(prior * prior_dot[i]);
    free(zf);

    /* conditional pass: block attends the clean prefix cache */
    encoder_forward(h, bpos, B, ATT_READ, w);
    calib_tap(-1, 4, h, B, M_H);
    head_all(h, B, logits);
    for (int i = 0; i < B; i++) {
        float *lg = logits + (size_t)i * M_VOCAB;
        const float *pd = prior_dot + (size_t)i * M_VOCAB;
        for (int v = 0; v < M_VOCAB; v++) lg[v] += pd[v];
        mean_from_logits(lg, cond_mean + (size_t)i * M_ED);
    }
    /* Lab build, behavioral gate (Neon, 2026-11-24): dump the
     * first evaluation's conditional logits, so a raw run and a
     * packed run over the same fixed token IDs can be compared
     * (top-1 / top-5 agreement, cosine) with no tokenizer in the
     * loop. The dump is the conditional logits exactly as the
     * sampler consumed them, prior included. */
    if (g_logits_dump && (g_logits_dump_all || !g_logits_dumped)) {
        FILE *lf = fopen(g_logits_dump,
                         g_logits_dump_count ? "ab" : "wb");
        if (!lf) { fprintf(stderr, "logits dump: cannot open\n"); exit(1); }
        uint32_t hdr[3] = { 0x31474F4Cu, (uint32_t)B, (uint32_t)M_VOCAB };
        if (fwrite(hdr, sizeof(uint32_t), 3, lf) != 3
                || fwrite(logits, sizeof(float), (size_t)B * M_VOCAB, lf)
                       != (size_t)B * M_VOCAB) {
            fprintf(stderr, "logits dump: short write\n"); exit(1); }
        fclose(lf);
        g_logits_dumped = 1;
        g_logits_dump_count++;
    }
    if (guidance != 1.0) {
        float *logits_u = (float *)malloc((size_t)B * M_VOCAB * sizeof(float));
        float *x_u = (float *)malloc((size_t)B * M_ED * sizeof(float));
        if (!logits_u || !x_u) { fprintf(stderr, "oom denoise\n"); exit(1); }
        encoder_forward(hu, bpos, B, ATT_BLOCK_ONLY, w);
        calib_tap(-1, 4, hu, B, M_H);
        head_all(hu, B, logits_u);
        for (int i = 0; i < B; i++) {
            float *lg = logits_u + (size_t)i * M_VOCAB;
            const float *pd = prior_dot + (size_t)i * M_VOCAB;
            for (int v = 0; v < M_VOCAB; v++) lg[v] += pd[v];
            mean_from_logits(lg, x_u + (size_t)i * M_ED);
        }
        for (int i = 0; i < B * M_ED; i++)
            x_guided[i] = (float)(x_u[i] + guidance * (cond_mean[i] - x_u[i]));
        free(logits_u);
        free(x_u);
    } else {
        memcpy(x_guided, cond_mean, (size_t)B * M_ED * sizeof(float));
    }
    free(prior_dot);
    free(xin); free(h); free(hu); free(tmp);
}

static void encode_clean(const int *ids, int n, const int *pos, WS *w)
{
    float *hidden = (float *)malloc((size_t)n * M_H * sizeof(float));
    if (!hidden) { fprintf(stderr, "oom encode\n"); exit(1); }
    for (int i = 0; i < n; i++) {
        if (src_read_range(g_embed_ent, (uint64_t)ids[i] * M_H, M_H,
                           hidden + (size_t)i * M_H) != 0) {
            fprintf(stderr, "embed read failed\n");
            exit(1);
        }
    }
    encoder_forward(hidden, pos, n, ATT_WRITE, w);
    free(hidden);
}

/* ---- fidelity lab: teacher-forced scoring (see the block above encoder_layer) ---- */

typedef struct { int *ids; int n; } TSeq;

static int teacher_load(const char *path, TSeq **out, int *nseq)
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    int cap = 16, ns = 0;
    TSeq *s = (TSeq *)calloc(cap, sizeof(TSeq));
    int icap = 0, n = 0;
    int *ids = NULL;
    int c, have = 0, neg = 0;
    long v = 0;
    for (;;) {
        c = fgetc(f);
        if (c >= '0' && c <= '9') { v = v * 10 + (c - '0'); have = 1; continue; }
        if (c == '-' && !have) { neg = 1; continue; }
        if (have) {
            if (n == icap) {
                icap = icap ? icap * 2 : 1024;
                ids = (int *)realloc(ids, sizeof(int) * icap);
                if (!ids) { fclose(f); return -1; }
            }
            ids[n++] = neg ? -(int)v : (int)v;
            v = 0; have = 0; neg = 0;
        }
        if (c == '\n' || c == EOF) {
            if (n > 0) {
                if (ns == cap) {
                    cap *= 2;
                    s = (TSeq *)realloc(s, sizeof(TSeq) * cap);
                    if (!s) { fclose(f); return -1; }
                }
                s[ns].ids = ids; s[ns].n = n; ns++;
                ids = NULL; n = 0; icap = 0;
            }
            if (c == EOF) break;
        }
    }
    fclose(f);
    free(ids);
    *out = s;
    *nseq = ns;
    return 0;
}

/* Counter-based normal deviates: splitmix64 over a key, two
 * uniforms per Box-Muller pair, no state carried between calls,
 * so the noise of block b of sequence s at gamma g never depends
 * on anything else the run did. */
static uint64_t t_mix(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static double t_normal(uint64_t key, uint64_t i)
{
    uint64_t a = t_mix(key ^ t_mix(2 * (i / 2)));
    uint64_t b = t_mix(key ^ t_mix(2 * (i / 2) + 1));
    double u1 = ((double)(a >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = (double)(b >> 11) * (1.0 / 9007199254740992.0);
    double r = sqrt(-2.0 * log(u1));
    double t = 2.0 * 3.14159265358979323846 * u2;
    return (i & 1) ? r * sin(t) : r * cos(t);
}

typedef struct {
    double n, top1, top5, kl, klmax, ce_ref, ce_q, acc_ref, acc_q;
} TStat;

static int teacher_run(const TSeq *seqs, int nseq, int block,
                       double guidance, uint64_t seed, WS *w)
{
    double gam[16];
    int ng = 0;
    {
        char buf[512];
        snprintf(buf, sizeof(buf), "%s",
                 g_teacher_gammas ? g_teacher_gammas : "6");
        char *tok = strtok(buf, ", ");
        while (tok && ng < 16) { gam[ng++] = atof(tok); tok = strtok(NULL, ", "); }
    }
    FILE *ref = NULL;
    if (g_teacher_ref) {
        ref = fopen(g_teacher_ref, g_teacher_write ? "wb" : "rb");
        if (!ref) { fprintf(stderr, "teacher: cannot open %s\n", g_teacher_ref); return 1; }
    }
    FILE *tsv = g_teacher_out ? fopen(g_teacher_out, "w") : NULL;
    if (g_teacher_out && !tsv) { fprintf(stderr, "teacher: cannot open %s\n", g_teacher_out); return 1; }
    if (tsv) fprintf(tsv, "seq\tblock\tgamma\tpos\ttrue\tref_top1\tq_top1\ttop5_overlap\tkl\tce_ref\tce_q\n");
    double *z = (double *)malloc((size_t)block * M_ED * sizeof(double));
    float *logits = (float *)malloc((size_t)block * M_VOCAB * sizeof(float));
    float *rl = (float *)malloc((size_t)M_VOCAB * sizeof(float));
    float *xg = (float *)malloc((size_t)block * M_ED * sizeof(float));
    float *cm = (float *)malloc((size_t)block * M_ED * sizeof(float));
    int *bpos = (int *)malloc(sizeof(int) * block);
    TStat st[16];
    memset(st, 0, sizeof(st));
    uint64_t digest = PK_FNV_SEED;
    if (!z || !logits || !rl || !xg || !cm || !bpos) { fprintf(stderr, "oom teacher\n"); return 1; }
    double t0 = pipe_now();
    for (int s = 0; s < nseq; s++) {
        int nb = seqs[s].n / block;
        if (nb < 2) continue;
        const int *ids = seqs[s].ids;
        for (int i = 0; i < seqs[s].n; i++)
            if (ids[i] < 0 || ids[i] >= M_VOCAB) {
                fprintf(stderr, "teacher: id %d out of range\n", ids[i]);
                return 1;
            }
        g_cache.len = 0;
        for (int i = 0; i < block; i++) bpos[i] = i;
        encode_clean(ids, block, bpos, w);
        for (int b = 1; b < nb; b++) {
            const int *bid = ids + (size_t)b * block;
            for (int i = 0; i < block; i++) bpos[i] = b * block + i;
            for (int gi = 0; gi < ng; gi++) {
                double g = gam[gi];
                double alpha = sqrt(1.0 / (1.0 + exp(g)));
                double sigma = sqrt(1.0 / (1.0 + exp(-g)));
                uint64_t key = t_mix(seed ^ t_mix(((uint64_t)s << 40)
                                     ^ ((uint64_t)b << 20) ^ (uint64_t)gi));
                for (int i = 0; i < block; i++)
                    for (int d = 0; d < M_ED; d++)
                        z[i * M_ED + d] = alpha * g_E[(size_t)bid[i] * M_ED + d]
                            + sigma * t_normal(key, (uint64_t)i * M_ED + d);
                denoise(z, g, NULL, guidance, bpos, block, logits, xg, cm, w);
                digest = pk_fnv(logits, (size_t)block * M_VOCAB * sizeof(float), digest);
                for (int i = 0; i < block; i++) {
                    const float *lq = logits + (size_t)i * M_VOCAB;
                    if (ref && g_teacher_write) {
                        if (fwrite(lq, sizeof(float), M_VOCAB, ref) != (size_t)M_VOCAB) {
                            fprintf(stderr, "teacher: short write\n"); return 1; }
                        memcpy(rl, lq, sizeof(float) * M_VOCAB);
                    } else if (ref) {
                        if (fread(rl, sizeof(float), M_VOCAB, ref) != (size_t)M_VOCAB) {
                            fprintf(stderr, "teacher: reference too short\n"); return 1; }
                    } else {
                        memcpy(rl, lq, sizeof(float) * M_VOCAB);
                    }
                    double mq = -1e300, mr = -1e300;
                    int aq = 0, ar = 0;
                    for (int v = 0; v < M_VOCAB; v++) {
                        if (lq[v] > mq) { mq = lq[v]; aq = v; }
                        if (rl[v] > mr) { mr = rl[v]; ar = v; }
                    }
                    double sq = 0.0, sr = 0.0;
                    for (int v = 0; v < M_VOCAB; v++) {
                        sq += exp((double)lq[v] - mq);
                        sr += exp((double)rl[v] - mr);
                    }
                    double lseq = mq + log(sq), lser = mr + log(sr);
                    double kl = 0.0;
                    for (int v = 0; v < M_VOCAB; v++) {
                        double lr = (double)rl[v] - lser;
                        double p = exp(lr);
                        if (p > 0.0) kl += p * (lr - ((double)lq[v] - lseq));
                    }
                    if (kl < 0.0) kl = 0.0;
                    /* top-5 sets, ties broken by lower id */
                    int t5q[5], t5r[5];
                    for (int k = 0; k < 5; k++) { t5q[k] = -1; t5r[k] = -1; }
                    for (int v = 0; v < M_VOCAB; v++) {
                        for (int k = 0; k < 5; k++) {
                            if (t5q[k] < 0 || lq[v] > lq[t5q[k]]) {
                                for (int m = 4; m > k; m--) t5q[m] = t5q[m - 1];
                                t5q[k] = v; break;
                            }
                        }
                        for (int k = 0; k < 5; k++) {
                            if (t5r[k] < 0 || rl[v] > rl[t5r[k]]) {
                                for (int m = 4; m > k; m--) t5r[m] = t5r[m - 1];
                                t5r[k] = v; break;
                            }
                        }
                    }
                    int ov = 0;
                    for (int a = 0; a < 5; a++)
                        for (int c = 0; c < 5; c++)
                            if (t5q[a] == t5r[c]) ov++;
                    int tr = bid[i];
                    double ceq = lseq - lq[tr], cer = lser - rl[tr];
                    TStat *S = &st[gi];
                    S->n += 1; S->top1 += (aq == ar); S->top5 += ov / 5.0;
                    S->kl += kl; if (kl > S->klmax) S->klmax = kl;
                    S->ce_ref += cer; S->ce_q += ceq;
                    S->acc_ref += (ar == tr); S->acc_q += (aq == tr);
                    if (tsv)
                        fprintf(tsv, "%d\t%d\t%g\t%d\t%d\t%d\t%d\t%d\t%.6f\t%.6f\t%.6f\n",
                                s, b, g, bpos[i], tr, ar, aq, ov, kl, cer, ceq);
                }
            }
            encode_clean(bid, block, bpos, w);
        }
        fprintf(stderr, "teacher: sequence %d/%d done, %.1f s\n", s + 1,
                nseq, pipe_now() - t0);
    }
    printf("teacher: %d sequences, block %d, guidance %g, %s\n", nseq,
           block, guidance, g_teacher_write ? "reference written" : "scored against reference");
    printf("teacher: logits digest %016llx\n", (unsigned long long)digest);
    for (int gi = 0; gi < ng; gi++) {
        TStat *S = &st[gi];
        double n = S->n > 0 ? S->n : 1;
        char line[512];
        snprintf(line, sizeof(line),
                 "summary gamma %g: positions %.0f top1 %.4f top5 %.4f "
                 "kl_mean %.6f kl_max %.6f ce_ref %.6f ce_q %.6f "
                 "ppl_ref %.3f ppl_q %.3f acc_ref %.4f acc_q %.4f",
                 gam[gi], S->n, S->top1 / n, S->top5 / n, S->kl / n,
                 S->klmax, S->ce_ref / n, S->ce_q / n, exp(S->ce_ref / n),
                 exp(S->ce_q / n), S->acc_ref / n, S->acc_q / n);
        printf("%s\n", line);
        if (tsv) fprintf(tsv, "# %s\n", line);
    }
    if (tsv) {
        fprintf(tsv, "# logits digest %016llx\n", (unsigned long long)digest);
        fclose(tsv);
    }
    if (ref) fclose(ref);
    printf("teacher: wall %.1f s\n", pipe_now() - t0);
    free(z); free(logits); free(rl); free(xg); free(cm); free(bpos);
    return 0;
}

/* ================= main ================= */

static int cmp_str(const void *a, const void *b)
{
    return strcmp((const char *)a, (const char *)b);
}

int main(int argc, char **argv)
{
    const char *dir = NULL;
    const char *pk_stream = NULL, *pk_book = NULL;
    const char *ids_arg = NULL;
    int max_new = 64, steps = 32, block = 32;
    int sampler_ddim = 1, schedule_lognsnr = 1;
    double guidance = 3.0, score_temp = 0.3;
    uint64_t seed = 1234;
    int threads = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) dir = argv[++i];
        else if (strcmp(argv[i], "--packed") == 0 && i + 2 < argc) {
            pk_stream = argv[i + 1];
            pk_book = argv[i + 2];
            i += 2;
        }
        else if (strcmp(argv[i], "--ids") == 0 && i + 1 < argc) ids_arg = argv[++i];
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) max_new = atoi(argv[++i]);
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--block") == 0 && i + 1 < argc) block = atoi(argv[++i]);
        else if (strcmp(argv[i], "--sampler") == 0 && i + 1 < argc) sampler_ddim = strcmp(argv[++i], "ddpm") != 0;
        else if (strcmp(argv[i], "--schedule") == 0 && i + 1 < argc) schedule_lognsnr = strcmp(argv[++i], "edm_sigma") != 0;
        else if (strcmp(argv[i], "--guidance") == 0 && i + 1 < argc) guidance = atof(argv[++i]);
        else if (strcmp(argv[i], "--score-temp") == 0 && i + 1 < argc) score_temp = atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--forensics") == 0) g_forensics = 1;
        else if (strcmp(argv[i], "--logits-dump") == 0 && i + 1 < argc) g_logits_dump = argv[++i];
        else if (strcmp(argv[i], "--logits-dump-all") == 0 && i + 1 < argc) { g_logits_dump = argv[++i]; g_logits_dump_all = 1; }
        else if (strcmp(argv[i], "--restore-tensors") == 0 && i + 1 < argc) g_restore_csv = argv[++i];
        else if (strcmp(argv[i], "--teacher") == 0 && i + 1 < argc) g_teacher_path = argv[++i];
        else if (strcmp(argv[i], "--teacher-ref") == 0 && i + 1 < argc) g_teacher_ref = argv[++i];
        else if (strcmp(argv[i], "--teacher-out") == 0 && i + 1 < argc) g_teacher_out = argv[++i];
        else if (strcmp(argv[i], "--teacher-gammas") == 0 && i + 1 < argc) g_teacher_gammas = argv[++i];
        else if (strcmp(argv[i], "--teacher-write") == 0) g_teacher_write = 1;
        else if (strcmp(argv[i], "--calib-dump") == 0 && i + 1 < argc) g_calib_dir = argv[++i];
        else if (strcmp(argv[i], "--fast-matmul") == 0) g_fast_mm = 1;
        else {
            fprintf(stderr, "unknown or incomplete option: %s\n", argv[i]);
            return 1;
        }
    }
    if (steps < 1) steps = 1;
    if (block < 1) block = 1;
    if (block > 4096) {
        fprintf(stderr, "warning: block clamped to 4096\n");
        block = 4096;
    }
    if (g_teacher_path && !ids_arg) ids_arg = "1";
    if (!dir || !ids_arg) {
        fprintf(stderr,
            "usage: nq2-infer --dir MODEL_DIR [--packed STREAM BOOK]\n"
            "       --ids 1,25,882 [--tokens 64] [--steps 32]\n"
            "       [--block 32] [--sampler ddim|ddpm]\n"
            "       [--schedule log_snr|edm_sigma] [--guidance 3.0]\n"
            "       [--score-temp 0.3] [--seed 1234] [--threads N]\n");
        return 1;
    }

    /* directory: every .safetensors in the model dir, sorted so
     * shard order matches the quantizer's packing order */
    {
        char names[16][512];
        int nn = 0;
        /* opendir/readdir, not popen("ls ...") (Archie P0-3): no
         * shell in the path, so --dir cannot inject commands, and
         * the same code runs on Windows (MinGW carries dirent.h),
         * which also retires the old _WIN32 early exit that refused
         * to run there. loader.c scans its directory the same way. */
        DIR *dd = opendir(dir);
        if (!dd) { fprintf(stderr, "cannot list %s\n", dir); return 1; }
        struct dirent *de;
        while ((de = readdir(dd)) != NULL && nn < MAX_SHARDS) {
            size_t L = strlen(de->d_name);
            if (L > 12 && strcmp(de->d_name + L - 12, ".safetensors") == 0) {
                snprintf(names[nn], 512, "%s", de->d_name);
                nn++;
            }
        }
        closedir(dd);
        qsort(names, nn, 512, cmp_str);
        if (nn == 0) { fprintf(stderr, "no safetensors in %s\n", dir); return 1; }
        for (int s = 0; s < nn; s++) {
            char path[1024];
            snprintf(path, sizeof(path), "%s/%s", dir, names[s]);
            if (shard_open_raw(path, s) != 0) {
                fprintf(stderr, "cannot open %s\n", path);
                return 1;
            }
        }
        g_nshards = nn;
    }

    /* derive the model's shape from its own tensors */
    g_embed_ent = dir_find("encoder.embed_tokens.weight");
    g_head_ent = dir_find("diffusion_head.weight");
    if (!g_embed_ent || !g_head_ent) {
        fprintf(stderr, "not a Sigma-family model directory\n");
        return 1;
    }
    M_VOCAB = g_embed_ent->rows;
    M_H = g_embed_ent->cols;
    {
        TEnt *e = dir_find("replaid_embedding_matrix.matrix");
        TEnt *g0 = dir_find("encoder.layers.0.mlp.gate_proj.weight");
        TEnt *q0 = dir_find("encoder.layers.0.self_attn.q_proj.weight");
        TEnt *k0 = dir_find("encoder.layers.0.self_attn.k_proj.weight");
        if (!e || !g0 || !q0 || !k0) {
            fprintf(stderr, "model directory is incomplete\n");
            return 1;
        }
        M_ED = e->cols;
        if (M_ED > 64) {
            fprintf(stderr, "embed_dim %d above the supported 64\n",
                    M_ED);
            return 1;
        }
        M_FFN = g0->rows;
        if (q0->rows % M_HD != 0 || k0->rows % M_HD != 0 || M_HD > 128) {
            fprintf(stderr, "unsupported head geometry\n");
            return 1;
        }
        M_HEADS = q0->rows / M_HD;
        M_KVHEADS = k0->rows / M_HD;
        /* The attention path groups query heads by
         * M_HEADS / M_KVHEADS: both counts must be real and
         * the division exact (H4). */
        if (M_HEADS < 1 || M_KVHEADS < 1
                || M_HEADS % M_KVHEADS != 0) {
            fprintf(stderr, "unsupported head grouping "
                    "(%d query heads over %d kv heads)\n",
                    M_HEADS, M_KVHEADS);
            return 1;
        }
        int maxl = -1;
        for (int i = 0; i < g_ndir; i++) {
            int li;
            if (sscanf(g_dir[i].name, "encoder.layers.%d.", &li) == 1
                    && li > maxl)
                maxl = li;
        }
        M_L = maxl + 1;
    }

    if (pk_stream) {
        g_use_packed = 1;
        if (packed_open(pk_stream, pk_book) != 0) {
            fprintf(stderr, "cannot open packed model\n");
            return 1;
        }
    }

    /* resident small tensors */
    g_norm_in = (float *)malloc((size_t)M_L * M_H * sizeof(float));
    g_norm_post = (float *)malloc((size_t)M_L * M_H * sizeof(float));
    if (!g_norm_in || !g_norm_post) { fprintf(stderr, "oom\n"); return 1; }
    for (int l = 0; l < M_L; l++) {
        char nm[256];
        snprintf(nm, sizeof(nm), "encoder.layers.%d.input_layernorm.weight", l);
        float *b = load_small_req(nm, (uint64_t)M_H);
        memcpy(g_norm_in + (size_t)l * M_H, b, M_H * sizeof(float));
        free(b);
        snprintf(nm, sizeof(nm), "encoder.layers.%d.post_attention_layernorm.weight", l);
        b = load_small_req(nm, (uint64_t)M_H);
        memcpy(g_norm_post + (size_t)l * M_H, b, M_H * sizeof(float));
        free(b);
    }
    g_norm_final = load_small_req("encoder.norm.weight",
                                  (uint64_t)M_H);
    g_in_linear = load_small_req("replaid_input_linear.weight",
                                 (uint64_t)M_H * M_ED);
    g_sc_linear = load_small_req("replaid_selfcond_linear.weight",
                                 (uint64_t)M_H * M_ED);
    g_gamma_linear = load_small_req("replaid_gamma_linear.weight",
                                    (uint64_t)M_H * 64);
    {
        float *raw_e = load_small_req("replaid_embedding_matrix.matrix",
                                      (uint64_t)M_VOCAB * M_ED);
        g_E = (float *)malloc((size_t)M_VOCAB * M_ED * sizeof(float));
        if (!g_E) { fprintf(stderr, "oom\n"); return 1; }
        for (int v = 0; v < M_VOCAB; v++) {
            const float *r = raw_e + (size_t)v * M_ED;
            double nrm = 0.0;
            for (int d = 0; d < M_ED; d++) nrm += (double)r[d] * r[d];
            double inv = 1.0 / (sqrt(nrm) + 1e-8);
            for (int d = 0; d < M_ED; d++)
                g_E[(size_t)v * M_ED + d] = (float)(r[d] * inv);
        }
        free(raw_e);
        float *gb = load_small_req("gamma_bounds.endpoint_values",
                                   2);
        g_gamma0 = gb[0];
        g_gamma1 = gb[1];
        free(gb);
    }

    /* prompt ids */
    int prompt[8192];
    int plen = 0;
    {
        char buf[65536];
        snprintf(buf, sizeof(buf), "%s", ids_arg);
        char *tok = strtok(buf, ", ");
        while (tok && plen < 8192) {
            prompt[plen++] = atoi(tok);
            tok = strtok(NULL, ", ");
        }
    }
    if (plen == 0) { fprintf(stderr, "empty prompt\n"); return 1; }
    for (int i = 0; i < plen; i++)
        if (prompt[i] < 0 || prompt[i] >= M_VOCAB) {
            fprintf(stderr, "token id %d out of range\n", prompt[i]);
            return 1;
        }

    int cap = plen + max_new + block + 8;
    TSeq *t_seqs = NULL;
    int t_nseq = 0;
    if (g_teacher_path) {
        if (teacher_load(g_teacher_path, &t_seqs, &t_nseq) != 0 || t_nseq == 0) {
            fprintf(stderr, "teacher: cannot read sequences from %s\n", g_teacher_path);
            return 1;
        }
        for (int s = 0; s < t_nseq; s++)
            if (t_seqs[s].n + block + 8 > cap) cap = t_seqs[s].n + block + 8;
    }
    if (validate_projection_shapes() != 0) return 1;
    if (threads <= 0) threads = cpu_count();
    pool_init(threads);
    pipe_init(M_L);
    rope_init(cap);
    cache_init(cap);
    WS w = ws_alloc(plen > block ? plen : block);

    size_t pipe_bytes = 2 * g_pipe.cap_elems * sizeof(float);
    size_t cache_bytes = (size_t)M_L * 2 * cap * (M_KVHEADS * M_HD) * 2;
    printf("NanoQuatTwo inference engine\n");
    printf("model: %d layers, hidden %d, vocab %d, embed_dim %d, "
           "source: %s\n", M_L, M_H, M_VOCAB, M_ED,
           g_use_packed ? "packed .nq2" : "raw safetensors");
    printf("threads: %d workers + 1 prefetch; derived budget: "
           "pipe %.1f MB, KV cache %.1f MB, embedding matrix %.1f MB\n",
           threads, pipe_bytes / 1048576.0, cache_bytes / 1048576.0,
           (size_t)M_VOCAB * M_ED * 4 / 1048576.0);

    /* gamma grid, fp64 */
    double *grid = (double *)malloc(sizeof(double) * (steps + 1));
    if (!grid) { fprintf(stderr, "oom\n"); return 1; }
    if (schedule_lognsnr) {
        for (int i = 0; i <= steps; i++)
            grid[i] = g_gamma1 + (g_gamma0 - g_gamma1) * ((double)i / steps);
    } else {
        double rho = 7.0;
        double smax = exp(g_gamma1 / 2.0), smin = exp(g_gamma0 / 2.0);
        double a = pow(smax, 1.0 / rho), b = pow(smin, 1.0 / rho);
        for (int i = 0; i <= steps; i++) {
            double s = pow(a + (b - a) * ((double)i / steps), rho);
            if (s < 1e-30) s = 1e-30;
            grid[i] = 2.0 * log(s);
        }
    }

    if (g_teacher_path) {
        int rc = teacher_run(t_seqs, t_nseq, block, guidance, seed, &w);
        calib_close();
        pipe_shutdown();
        pool_shutdown();
        pipe_report();
        return rc;
    }
    rng_seed(seed);
    {
        int *pos = (int *)malloc(sizeof(int) * (plen > block ? plen : block));
        for (int i = 0; i < plen; i++) pos[i] = i;
        encode_clean(prompt, plen, pos, &w);

        int *out_ids = (int *)malloc(sizeof(int) * max_new);
        double *z = (double *)malloc((size_t)block * M_ED * sizeof(double));
        float *selfcond = (float *)malloc((size_t)block * M_ED * sizeof(float));
        float *logits = (float *)malloc((size_t)block * M_VOCAB * sizeof(float));
        float *x_guided = (float *)malloc((size_t)block * M_ED * sizeof(float));
        float *cond_mean = (float *)malloc((size_t)block * M_ED * sizeof(float));
        if (!pos || !out_ids || !z || !selfcond || !logits || !x_guided
                || !cond_mean) {
            fprintf(stderr, "oom\n");
            return 1;
        }
        long nfe = 0;
        int generated = 0;
        int nblocks = (max_new + block - 1) / block;
        for (int bidx = 0; bidx < nblocks; bidx++) {
            for (int i = 0; i < block * M_ED; i++) z[i] = randn();
            int have_sc = 0;
            for (int i = 0; i < block; i++)
                pos[i] = plen + generated + i;
            for (int s = 0; s <= steps; s++) {
                double gt = grid[s];
                denoise(z, gt, have_sc ? selfcond : NULL, guidance,
                        pos, block, logits, x_guided, cond_mean, &w);
                nfe += guidance != 1.0 ? 2 : 1;
                if (s == steps) {
                    for (int i = 0; i < block; i++) {
                        const float *lg = logits + (size_t)i * M_VOCAB;
                        int best = 0;
                        for (int v = 1; v < M_VOCAB; v++)
                            if (lg[v] > lg[best]) best = v;
                        if (generated + i < max_new)
                            out_ids[generated + i] = best;
                    }
                    break;
                }
                memcpy(selfcond, cond_mean,
                       (size_t)block * M_ED * sizeof(float));
                have_sc = 1;
                double a_sq_t = 1.0 / (1.0 + exp(gt));
                double a_t = sqrt(a_sq_t);
                double s_t = sqrt(1.0 / (1.0 + exp(-gt)));
                double gs = grid[s + 1];
                double a_sq_s = 1.0 / (1.0 + exp(gs));
                double a_s = sqrt(a_sq_s);
                double s_s = sqrt(1.0 / (1.0 + exp(-gs)));
                for (int i = 0; i < block * M_ED; i++) {
                    double x = x_guided[i];
                    double eps = (z[i] - a_t * x) / (s_t < 1e-8 ? 1e-8 : s_t);
                    if (score_temp != 1.0) {
                        eps /= score_temp;
                        x = (z[i] - s_t * eps) / (a_t < 1e-8 ? 1e-8 : a_t);
                    }
                    if (sampler_ddim) {
                        z[i] = a_s * x + s_s * eps;
                    } else {
                        double c = -expm1(gs - gt);
                        double noise = randn();
                        double var = c * (1.0 - a_sq_s);
                        if (var < 0.0) var = 0.0;
                        z[i] = (1.0 - c) * sqrt(a_sq_s / a_sq_t) * z[i]
                             + c * a_s * x + sqrt(var) * noise;
                    }
                }
            }
            generated += block;
            if (bidx + 1 < nblocks) {
                int blk_ids[4096];
                for (int i = 0; i < block; i++)
                    blk_ids[i] = out_ids[bidx * block + i];
                encode_clean(blk_ids, block, pos, &w);
            }
        }
        printf("generated token ids:");
        for (int i = 0; i < max_new; i++) printf(" %d", out_ids[i]);
        printf("\n");
        printf("nfe: %ld (denoiser evaluations), seed %llu\n",
               nfe, (unsigned long long)seed);
    }

    calib_close();
    pipe_shutdown();     /* join first, then report */
    pool_shutdown();
    pipe_report();
    return 0;
}
