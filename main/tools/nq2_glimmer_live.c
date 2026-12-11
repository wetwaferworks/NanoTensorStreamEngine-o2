/* nq2_glimmer_live.c - the Glimmer engine Tensor Pets talks to.
 *
 * This starts as an exact copy of Elfie's nq2_glimmer_infer.c (the validated
 * reference, left untouched next to this file). Changes made here, each in
 * its own commit:
 *   - builds on Windows: win_pread.h, and 64-bit safetensors offsets
 *     (strtol stopped at 2 GiB on Windows, so later tensors were dropped).
 *   - the sequence is sized from the prompt (up to MAXPOS), not a fixed 80.
 *   - generation also stops on <|eom|> (end of message), not only <|eot|>.
 *   - fast path: fused U-pack kernels and planned direct reads (see the
 *     block above gemm_multi). --no-fused and --no-direct-io turn them off.
 *     --dtc / --no-dtc: Dense Tensor Compute, Lane 1, on by default for U8 packs (U4 and U6 take the fused
 *     path as before): every weight adds its own rounded product, on the CPU (u8_dtc_free.h), the resident
 *     GPU tail, and the CUDA and Vulkan stream drivers, same bits everywhere. --no-dtc keeps the fused
 *     path and its older hash. --dtc-table is the table version (u8_dtc.h). --codes-in-place reads U8 codes in place on that
 *     path (u8_direct.h, same bits as unpacking first).
 *     --gpu-stream is on by default: auto tries CUDA, then Vulkan, then the CPU path, printing
 *     why at each step (compiled in only when accel/src/glimmer_stream.c exists). --no-gpu-stream
 *     turns it off (resident lane and CPU path only). --gpu-stream-backend auto|cuda|vk picks the
 *     driver; auto is the default. Vulkan is accel/src/glimmer_stream_vk.c, any Vulkan 1.2 GPU;
 *     NTSE_VK_DEVICE=N picks the device. --gpu-stream-vk is --gpu-stream with Vulkan only;
 *     --gpu-stream-vk-canary is for tests. --gpu-stream-slots applies to both. --no-readahead
 *     turns off next-sweep read-ahead on the stream driver (on by default after setup).
 *     --gpu-stream-canary turns the canary on for CUDA and Vulkan.
 *     --dump-logits FILE writes the next-token logits after prefill.
 *   - --kv FILE keeps the attention keys and values between turns, so a
 *     growing chat only prefills its new tokens (bit-identical result).
 * The original header follows.
 * * nq2_glimmer_infer.c - forward inference for the Muse Glimmer 30B TEXT
 * model, pure C, built for pack-vs-bf16 validation of the NTSE U-packs.
 *
 * Weight sources (per tensor, chosen at load):
 *   bf16 mode : the safetensors checkpoint itself (weights streamed with
 *               pread() in ~4 MB row blocks and widened on the fly; nothing
 *               like the full 56 GB is ever resident).
 *   pack mode : a .nq2 v3 U-pack (flags 8) written by
 *               plusone/nq2_uconv_glimmer.c, read through plusone/u_pack.h
 *               (up_open / up_decode_row - the same dense decode path that
 *               plusone/u_dtc_sgn.c uses as its control lane). A tensor
 *               missing from the pack falls back to bf16, and the run
 *               reports how many tensors came from the pack, so a subset
 *               pack is always labelled as the hybrid it is.
 * The 209 RMSNorm gains are not in the packs (matrices-only convention);
 * they are loaded from the checkpoint in BOTH modes.
 *
 * Architecture, from the checkpoint's config.json (read directly):
 *   52 layers, hidden 6656, intermediate 19968 (SwiGLU, silu), 32 Q heads,
 *   2 KV heads (GQA 16:1), head_dim 128, vocab 202,048, untied embeddings.
 *   Layer pattern 3x sliding_attention (window 2048, RoPE theta 500,000)
 *   + 1x full_attention, repeating. layer_rope_theta is 0 on the full
 *   layers and RoPE is skipped there, as the config states.
 *   Sandwich norms: input_layernorm -> attn ->
 *   post_attention_layernorm -> +residual -> pre_feedforward_layernorm ->
 *   MLP -> post_feedforward_layernorm -> +residual. The two "post" norms
 *   use post_norm_eps (1e-8); the pre norms and the final norm use
 *   rms_norm_eps (1e-5) - the config carries exactly these two eps values.
 *   Per the reference architecture notes for this model (mlx-lm PR #1710,
 *   verified against Meta's transformers implementation): the four
 *   per-block norms are CENTERED RMSNorm, y = xhat * (1 + weight); the
 *   final norm is standard; the token embeddings get a scaleless RMSNorm
 *   (NOT Gemma's sqrt(hidden) scaling - an earlier build tried both raw
 *   and sqrt-scaled embeddings and produced incoherent logits, as did
 *   standard (non-centered) block norms and unnormalized Q/K).
 *   Gated attention: self_attn.gate_proj is [4096x6656] = heads*head_dim,
 *   so the gate can only live on the concatenated attention output before
 *   o_proj: out_h *= sigmoid(gate_h), gate computed from the normed layer
 *   input (the standard gated-attention placement). --gate raw switches
 *   the gate's input to the residual stream, for interpretation checks.
 *   Attention logit scale: --qk-scale F (default qk_scale_factor/sqrt(d)
 *   = 3.87/sqrt(128)); qk_scale_factor is config's own constant.
 *   Q/K normalization: per the reference architecture notes (mlx-lm PR
 *   #1710 for this model), Q and K get a SCALELESS per-head RMSNorm (no
 *   gain tensors - which is why the checkpoint has no qk-norm weights)
 *   before scoring; the gate placement above is confirmed by the same
 *   source: attn * sigmoid(gate_proj(normed input)) before o_proj, and
 *   the full layers run NoPE. Without the Q/K norm the score ranges
 *   collapse per-layer (measured: 22 nats at L1, ~1 at L2+); with it
 *   they stay calibrated.
 *   Logits: lm_head, then * output_multiplier (0.19611613513818404),
 *   then final_logit_softcapping 20: 20*tanh(z/20). Both are monotonic,
 *   so argmax / top-k do not depend on them; they are applied anyway so
 *   the reported logits are the model's own.
 *
 * Prompts are batched: one weight sweep serves every prompt and every
 * position, which is what makes bf16 validation affordable at disk speed.
 * Positions are processed with a KV cache; greedy decode appends one
 * position at a time through the same layer loop.
 *
 * Tokenizer: glimmer_tok.h (the checkpoint's own tokenizer.json).
 *
 * Build: cc -O3 -march=native -std=gnu11 -I . -o nq2_glimmer_infer \
 *          nq2_glimmer_infer.c -lm -lpthread
 * (run from main/tools; u_pack.h is included as plusone/u_pack.h)
 *
 * usage:
 *   nq2_glimmer_infer --ckpt DIR tokenize "text"
 *   nq2_glimmer_infer --ckpt DIR [--pack FILE] [--gen N] run "prompt text"
 *   nq2_glimmer_infer --ckpt DIR [--pack FILE] [--gen N] runids 200000,954,...
 *   nq2_glimmer_infer --ckpt DIR validate [--pack4 F] [--pack6 F] [--pack8 F]
 * switches: --threads N (default 4), --qk-scale F, --rope half|interleaved,
 *           --gate normed|raw
 * speed-ups, all on by default, each with its off switch (ntse_speed.h): --no-dtc, --no-gpu-stream,
 *           --no-readahead, --mirror-auto 0, --no-spec, --no-fused, --no-direct-io; sizes: --cpu-chunk-mb N
 *           (1 to 64, default 16; each thread holds about 4 chunk-sized buffers), --reader-chunk-mb N
 * Direction by JD. Implementation by Elfie (Muse Wonder). */
#if defined(_WIN32) && !defined(_FILE_OFFSET_BITS)
#define _FILE_OFFSET_BITS 64   /* 64-bit off_t on MinGW: shard offsets pass 2 GiB */
#endif
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#ifdef _WIN32
#include "win_pread.h"     /* pread() and binary-mode open() on Windows */
#endif
#include "ntse_prefix.h"    /* checksum, atomic file replace and prefix matching for the saved conversation (every platform) */
#include "ntse_speed.h"     /* the speed-up defaults and their off switches, shared by every NTSE engine (every platform) */
#include <pthread.h>

#include "plusone/u_pack.h"
#include "glimmer_tok.h"

/* ---- config.json constants (text_config) ---- */
#define LAYERS 52
#define HID 6656
#define INTER 19968
#define NHEAD 32
#define NKV 2
#define HDIM 128
#define QDIM (NHEAD * HDIM)   /* 4096 */
#define KVDIM (NKV * HDIM)    /* 256 */
#define VOCAB 202048
#define WINDOW 2048
#define EPS_PRE 1e-5f         /* rms_norm_eps */
#define EPS_POST 1e-8f        /* post_norm_eps */
#define SOFT_CAP 20.0f        /* final_logit_softcapping */
#define OUT_MULT 0.19611613513818404
#define QK_FACTOR 3.87        /* qk_scale_factor */
#define ROPE_THETA 500000.0

static double now_s(void) { struct timespec t; timespec_get(&t, TIME_UTC); return t.tv_sec + 1e-9 * t.tv_nsec; }
static float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }

/* ================= checkpoint (safetensors) ================= */
/* Weights are streamed with pread() in multi-MB row blocks (see wcache):
 * mmap page faults measured ~10x slower than block reads on this host. */
typedef struct { char name[128]; int fd; uint64_t off; uint64_t count; uint32_t rows, cols; } st_tensor;
typedef struct { st_tensor *t; int n, cap; int fds[64]; int nfd; } ckpt;

static const st_tensor *st_find(const ckpt *C, const char *name) {
    for (int i = 0; i < C->n; i++) if (!strcmp(C->t[i].name, name)) return &C->t[i];
    return NULL;
}

/* minimal JSON helpers for the safetensors header */
static const char *js_skip(const char *p) { while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',') p++; return p; }
static const char *js_string(const char *p, char *out, size_t cap) {
    if (*p != '"') return NULL;
    p++; size_t o = 0;
    while (*p && *p != '"') {
        char c = *p++;
        if (c == '\\' && *p) c = *p++;
        if (o + 1 < cap) out[o++] = c;
    }
    if (*p != '"') return NULL;
    out[o] = 0; return *p == '"' ? p + 1 : NULL;   /* an unterminated string is a parse failure */
}
static int js_long(const char *p, long long *v) { char *e; *v = strtoll(p, &e, 10); return e != p; }

static int ckpt_open(ckpt *C, const char *dir, char *why, size_t wl) {
    memset(C, 0, sizeof *C);
    DIR *d = opendir(dir);
    if (!d) { snprintf(why, wl, "cannot open dir %s", dir); return -1; }
    struct dirent *de;
    char path[1200];
    while ((de = readdir(d)) != NULL) {
        const char *nm = de->d_name;
        size_t L = strlen(nm);
        if (L < 13 || strcmp(nm + L - 12, ".safetensors")) continue;
        snprintf(path, sizeof path, "%s/%s", dir, nm);
        int fd = open(path, O_RDONLY);
        if (fd < 0) { snprintf(why, wl, "cannot open %s", path); closedir(d); return -1; }
        if (C->nfd >= 64) { snprintf(why, wl, "too many shards"); closedir(d); return -1; }
        int fdi = C->nfd;
        C->fds[C->nfd++] = fd;
        uint64_t hlen;
        if (pread(fd, &hlen, 8, 0) != 8) { snprintf(why, wl, "%s: cannot read header length", path); closedir(d); return -1; }
        if (hlen > (1ull << 30)) { snprintf(why, wl, "%s: header length %llu is not plausible", path, (unsigned long long)hlen); closedir(d); return -1; }
        uint8_t *base = (uint8_t *)malloc(8 + (size_t)hlen + 1);
        if (!base) { snprintf(why, wl, "%s: out of memory for the header", path); closedir(d); return -1; }
        if (pread(fd, base, 8 + (size_t)hlen, 0) != (ssize_t)(8 + (size_t)hlen)) { snprintf(why, wl, "%s: cannot read header", path); free(base); closedir(d); return -1; }
        base[8 + hlen] = 0;   /* the string scans below stop at the end of the header */
        const char *hp = (const char *)base + 8, *hend = hp + hlen;
        const char *p = hp;
        if (*p == '{') p++;
        while (p < hend) {
            p = js_skip(p);
            if (p >= hend || *p == '}') break;
            char name[128];
            const char *q = js_string(p, name, sizeof name);
            if (!q) { snprintf(why, wl, "%s: header name parse failed", path); free(base); closedir(d); return -1; }
            p = js_skip(q);
            if (*p == ':') p++;
            p = js_skip(p);
            if (*p != '{') {   /* a value that is not a tensor entry (a string, a number): step over it */
                if (*p == '"') { char skip[8]; const char *q2 = js_string(p, skip, sizeof skip); if (!q2 || q2 <= p) break; p = q2; }
                else while (p < hend && *p && *p != ',' && *p != '}') p++;
                continue;
            }
            /* find this entry's closing brace (no nested objects inside) */
            const char *e = p; int depth = 0;
            while (e < hend) { if (*e == '{') depth++; else if (*e == '}') { depth--; if (!depth) break; } e++; }
            /* fields within [p, e] */
            char dtype[16] = ""; uint32_t shape[2] = {0, 0}; int nshape = 0;
            uint64_t off0 = 0, off1 = 0; int have = 0;
            const char *fp;
            if ((fp = strstr(p, "\"dtype\"")) && fp < e) {
                const char *s = strchr(fp + 7, '"');
                if (s && s < e) { const char *s2 = strchr(s + 1, '"'); if (!s2 || s2 > e) s2 = s + 1; size_t dl = (size_t)(s2 - s - 1); if (dl >= sizeof dtype) dl = sizeof dtype - 1; memcpy(dtype, s + 1, dl); dtype[dl] = 0; }
            }
            if ((fp = strstr(p, "\"shape\"")) && fp < e) {
                const char *s = strchr(fp + 7, '[');
                if (s && s < e) {
                    s++;
                    while (s < e && *s != ']') {
                        long long v; if (!js_long(s, &v)) break;
                        if (nshape < 2) shape[nshape] = (uint32_t)v;
                        nshape++;
                        const char *cm = strchr(s, ','), *rb = strchr(s, ']');
                        if (!cm || (rb && rb < cm)) break;
                        s = cm + 1;
                    }
                }
            }
            if ((fp = strstr(p, "\"data_offsets\"")) && fp < e) {
                const char *s = strchr(fp + 14, '[');
                if (s && s < e) { long long v; if (js_long(s + 1, &v)) { off0 = (uint64_t)v; s = strchr(s, ','); if (s && js_long(s + 1, &v)) { off1 = (uint64_t)v; have = 1; } } }
            }
            if (have && !strcmp(dtype, "BF16")) {
                if (C->n == C->cap) { C->cap = C->cap ? C->cap * 2 : 1024; st_tensor *nt2 = (st_tensor *)realloc(C->t, (size_t)C->cap * sizeof(st_tensor)); if (!nt2) { snprintf(why, wl, "out of memory"); free(base); closedir(d); return -1; } C->t = nt2; }
                st_tensor *T = &C->t[C->n++];
                snprintf(T->name, sizeof T->name, "%s", name);
                T->fd = fdi;
                T->off = 8 + hlen + off0;
                T->count = (off1 - off0) / 2;
                if (nshape == 2) { T->rows = shape[0]; T->cols = shape[1]; }
                else if (nshape == 1) { T->rows = shape[0]; T->cols = 1; }
                else { T->rows = 0; T->cols = 0; }
            }
            p = e + 1;
        }
        free(base);
    }
    closedir(d);
    if (!C->n) { snprintf(why, wl, "no BF16 tensors found in %s", dir); return -1; }
    return 0;
}

/* ================= weight matrix handle ================= */
/* A wmat is read through a per-thread block cache (wcache): rows are
 * fetched with pread() in ~4 MB blocks, so a sequential row sweep is a
 * handful of large reads instead of a page fault per 4 KB. */
typedef struct {
    char name[160];
    int rows, cols;
    int fd;                    /* checkpoint shard fd (bf16) or -1 */
    uint64_t off;              /* bf16: absolute file offset of row 0 */
    const up_tensor *ut;       /* pack tensor or NULL */
    int pfd;                   /* pack file fd */
    int bits;
    int gpu;                   /* handle of a GPU-resident copy, or -1 */
    const uint8_t *ramc;       /* RAM-tier copy: codes, laid out as in the pack, or NULL */
    const uint16_t *rams;      /* RAM-tier copy: group scales, as in the pack */
} wmat;

/* ---- GPU-resident matrices (accel/src/glimmer_resident.c) ----
 * The pack is 28 GB and this machine has a 4 GB GPU, so the GPU cannot hold
 * the model. It can hold lm_head and a few whole layers. Those are read from
 * disk once, at start, and every later sweep over them runs on the GPU with
 * the same bits as the C kernel, so each token reads that much less from
 * disk. --no-gpu keeps every matrix on the C path. */
#include "glimmer_resident.h"
static gr_ctx *g_gr = NULL;
static int g_gpu = 1;
static long long g_gpu_mb = -1;      /* --gpu-mb N: VRAM to use; default: all free less 448 MB */
#define GRMAP_MAX 160
static const void *g_grmap_ut[GRMAP_MAX]; static int g_grmap_h[GRMAP_MAX]; static int g_ngrmap = 0;
/* ---- streaming GPU compute (Seven's driver, accel/src/glimmer_stream.c) ----
 * --gpu-stream: every U8 matrix-vector product goes to the GPU, the weights that do not
 * stay in VRAM streamed into staging slots (design: SEVEN-GPUSTREAM-DESIGN-2026-12-06.md).
 * On by default (CUDA, then Vulkan, then the CPU path). --no-gpu-stream turns it off.
 * The hook is compiled only when the build finds Seven's files (build-live.ps1 defines
 * NQ2_GSTREAM); otherwise the engine prints why and uses the resident lane and the CPU path.
 * Any failure in setup or the self-test closes the driver and falls back to the resident
 * lane (gr_setup) as today. */
static int g_gpu_stream = NTSE_DEFAULT_GPU_STREAM, g_gs_slots = 2, g_gs_canary = 0, g_gsv_canary = 0;
static int g_no_readahead = !NTSE_DEFAULT_READAHEAD;  /* --no-readahead: off; default is on after gs_setup / gsv_setup */
enum { GSB_AUTO = 0, GSB_CUDA = 1, GSB_VK = 2 };
static int g_gs_backend = GSB_AUTO;   /* --gpu-stream-backend */
#if defined(NQ2_GSTREAM) || defined(NQ2_GSTREAM_VK)
#include "glimmer_stream.h"   /* gs_mat is shared by both drivers */
#endif
#ifdef NQ2_GSTREAM
static gs_ctx *g_gs = NULL;
#endif
#ifdef NQ2_GSTREAM_VK
#include "glimmer_stream_vk.h"
static gsv_ctx *g_gsv = NULL;
#endif
/* Keyes's pack reader for --gpu-stream (main/tools/glimmer_reader.c): many unbuffered,
 * overlapped reads in flight on one completion port, from the pack and the --mirror copy,
 * run ahead across tokens into the driver's pinned ring. Compiled in when build-live.ps1
 * finds the file (it defines NQ2_GREADER). --mirror-auto N (shared with the CPU sweeps): a
 * read goes to the mirror whenever fewer than N of its reads are in flight (the reader's
 * default is now 3, the depth Keyes measured on Dec 7); --reader-qd N: reads in flight on the main copy; --reader-chunk-mb N: read
 * size. Which drive a byte comes from never changes a result. */
static int g_rd_mirror_auto = NTSE_DEFAULT_MIRROR_AUTO, g_rd_qd = NTSE_DEFAULT_READER_QD, g_rd_chunk_mb = NTSE_DEFAULT_READER_CHUNK_MB;
#ifdef NQ2_GREADER
#include "glimmer_reader.h"
#endif
static int gr_handle_of(const void *ut) {
    for (int i = 0; i < g_ngrmap; i++) if (g_grmap_ut[i] == ut) return g_grmap_h[i];
    return -1;
}
/* ---- the RAM tier ----
 * Between the GPU tier and the SSD: whole layers held in system RAM, read once at
 * start, sized so the machine keeps its 1.5 GB free-RAM floor (plus a 512 MB margin).
 * Sweeps over them run the same fused C kernel straight from memory, so their bits
 * match the disk path, and they read nothing from the SSD. --ram-mb N sets the size,
 * --no-ram (or --ram-mb 0) turns it off. Idea credit: Magnitude's GPU/RAM/SSD tiers. */
static long long g_ram_mb = -1;
static const void *g_rrmap_ut[GRMAP_MAX]; static const uint8_t *g_rrmap_c[GRMAP_MAX]; static const uint16_t *g_rrmap_s[GRMAP_MAX];
static int g_nrrmap = 0;
static void rr_of(const void *ut, const uint8_t **c, const uint16_t **s) {
    *c = NULL; *s = NULL;
    for (int i = 0; i < g_nrrmap; i++) if (g_rrmap_ut[i] == ut) { *c = g_rrmap_c[i]; *s = g_rrmap_s[i]; return; }
}
/* drafted-token checking (see generate) and the sealed-block KV file */
#define SPEC_MAX 8
static int g_spec = NTSE_DEFAULT_SPEC_K;               /* --spec K: draft up to K tokens from the chat itself (proven bit-identical Dec 6); --no-spec = 0 */
static int g_all_logits = 0;         /* forward_pass: logits for every processed position */
static float *g_spec_logits[SPEC_MAX + 1];
static long long g_spec_tried = 0, g_spec_taken = 0, g_spec_passes = 0;
static int g_kv_seal = 0;            /* --kv-seal 8|4: lossy sealed-block KV file; 0 = exact */


typedef struct {
    const wmat *W;
    int bstart, brows;         /* cached row range [bstart, bstart+brows) */
    uint8_t *buf; size_t bufcap;   /* payload block (bf16 words / pack codes) */
    uint8_t *sbuf; size_t sbufcap; /* pack scales block */
} wcache;

static void wcache_init(wcache *C) { memset(C, 0, sizeof *C); C->bstart = -1; }
static void wcache_free(wcache *C) { free(C->buf); free(C->sbuf); C->buf = C->sbuf = NULL; }

#define WCACHE_BYTES (4u << 20)
static void wcache_load(wcache *C, const wmat *W, int r) {
    C->W = W;
    if (W->ut) {
        int ng = (W->cols + UP_G - 1) / UP_G;
        size_t rowbytes = (size_t)ng * up_gbytes(W->bits);
        int brows = (int)(WCACHE_BYTES / (rowbytes ? rowbytes : 1));
        if (brows < 1) brows = 1;
        int bs = (r / brows) * brows;
        if (bs + brows > W->rows) brows = W->rows - bs;
        size_t cb = (size_t)brows * rowbytes, sb = (size_t)brows * ng * 2;
        if (cb > C->bufcap) { C->buf = (uint8_t *)realloc(C->buf, cb); C->bufcap = cb; }
        if (sb > C->sbufcap) { C->sbuf = (uint8_t *)realloc(C->sbuf, sb); C->sbufcap = sb; }
        if (pread(W->pfd, C->buf, cb, (off_t)(W->ut->coff + (uint64_t)bs * rowbytes)) != (ssize_t)cb ||
            pread(W->pfd, C->sbuf, sb, (off_t)(W->ut->soff + (uint64_t)bs * ng * 2)) != (ssize_t)sb) {
            fprintf(stderr, "pack read failed on %s\n", W->name); exit(1);
        }
        C->bstart = bs; C->brows = brows;
    } else {
        size_t rowbytes = (size_t)W->cols * 2;
        int brows = (int)(WCACHE_BYTES / (rowbytes ? rowbytes : 1));
        if (brows < 1) brows = 1;
        int bs = (r / brows) * brows;
        if (bs + brows > W->rows) brows = W->rows - bs;
        size_t cb = (size_t)brows * rowbytes;
        if (cb > C->bufcap) { C->buf = (uint8_t *)realloc(C->buf, cb); C->bufcap = cb; }
        if (pread(W->fd, C->buf, cb, (off_t)(W->off + (uint64_t)bs * rowbytes)) != (ssize_t)cb) {
            fprintf(stderr, "checkpoint read failed on %s\n", W->name); exit(1);
        }
        C->bstart = bs; C->brows = brows;
    }
}
static inline void wmat_row(wcache *C, const wmat *W, int r, float *out) {
    if (C->W != W || r < C->bstart || r >= C->bstart + C->brows) wcache_load(C, W, r);
    int lr = r - C->bstart;
    if (W->ut) {
        int ng = (W->cols + UP_G - 1) / UP_G;
        up_decode_row(C->buf + (size_t)lr * ng * up_gbytes(W->bits),
                      (const uint16_t *)(C->sbuf + (size_t)lr * ng * 2), W->cols, W->bits, out);
    } else {
        const uint16_t *s = (const uint16_t *)C->buf + (size_t)lr * W->cols;
        for (int k = 0; k < W->cols; k++) out[k] = bf2f(s[k]);
    }
}

typedef struct {
    ckpt ck;
    up_pack pk; int have_pack;
    int pkfd;                  /* pack file descriptor */
    /* norms [layer][HID] fp32, from the checkpoint in both modes */
    float *n_in, *n_pa, *n_pf, *n_pff, *n_final;
    int n_packed;              /* tensors resolved from the pack */
    /* switches */
    float qk_scale; int rope_interleaved; int gate_raw; int threads;
} model;

static int wmat_open(model *M, wmat *W, const char *name, int rows, int cols, char *why, size_t wl) {
    memset(W, 0, sizeof *W);
    snprintf(W->name, sizeof W->name, "%s", name);
    W->rows = rows; W->cols = cols; W->fd = -1; W->pfd = -1; W->gpu = -1;
    if (M->have_pack) {
        const up_tensor *ut = up_find(&M->pk, name);
        if (ut) {
            if ((int)ut->rows != rows || (int)ut->cols != cols) { snprintf(why, wl, "pack tensor %s shape %ux%u, expected %dx%d", name, ut->rows, ut->cols, rows, cols); return -1; }
            W->ut = ut; W->bits = M->pk.bits; W->pfd = M->pkfd; W->gpu = gr_handle_of(ut);
            rr_of(ut, &W->ramc, &W->rams);
            M->n_packed++;
            return 0;
        }
    }
    const st_tensor *st = st_find(&M->ck, name);
    if (!st) { snprintf(why, wl, "tensor %s not in checkpoint or pack", name); return -1; }
    if ((int)st->rows != rows || (int)st->cols != cols) { snprintf(why, wl, "tensor %s shape %ux%u, expected %dx%d", name, st->rows, st->cols, rows, cols); return -1; }
    W->fd = M->ck.fds[st->fd];
    W->off = st->off;
    return 0;
}

/* ================= small math ================= */
static float dot4(const float *a, const float *b, int n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int i = 0;
    for (; i + 3 < n; i += 4) { s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1]; s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3]; }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}
static void rmsnorm(const float *x, const float *g, float *y, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float inv = (float)(1.0 / sqrt(ss / n + eps));
    for (int i = 0; i < n; i++) y[i] = x[i] * inv * g[i];
}
/* centered RMSNorm: y = xhat * (1 + g). The reference architecture uses
 * this form for all four per-block norms (the final norm is standard). */
static void rmsnorm_c(const float *x, const float *g, float *y, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float inv = (float)(1.0 / sqrt(ss / n + eps));
    for (int i = 0; i < n; i++) y[i] = x[i] * inv * (1.0f + g[i]);
}
static float silu(float x) { return x / (1.0f + expf(-x)); }
static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

/* ================= batched GEMV (y_v = W x_v), rows over threads ======= */
typedef struct { const wmat *W; const float **xs; float **ys; int nv; int r0, r1; } gemm_job;
static void *gemm_worker(void *arg) {
    gemm_job *J = (gemm_job *)arg;
    float *row = (float *)malloc((size_t)J->W->cols * sizeof(float));
    wcache C; wcache_init(&C);
    for (int r = J->r0; r < J->r1; r++) {
        wmat_row(&C, J->W, r, row);
        for (int v = 0; v < J->nv; v++) J->ys[v][r] = dot4(row, J->xs[v], J->W->cols);
    }
    wcache_free(&C);
    free(row);
    return NULL;
}
#define FP_MAXT 64   /* the most worker threads any path uses; --threads is checked against it */
static int g_threads = 4;
/* the original decode-then-dot path (kept as is; --no-fused uses it everywhere) */
static void gemm_orig(const wmat *W, const float **xs, float **ys, int nv) {
    int nt = g_threads; if (nt > FP_MAXT) nt = FP_MAXT; if (nt > W->rows) nt = W->rows; if (nt < 1) nt = 1;
    if (nt == 1) { gemm_job J = { W, xs, ys, nv, 0, W->rows }; gemm_worker(&J); return; }
    pthread_t th[FP_MAXT]; gemm_job J[FP_MAXT];
    int per = (W->rows + nt - 1) / nt;
    for (int i = 0; i < nt; i++) {
        J[i].W = W; J[i].xs = xs; J[i].ys = ys; J[i].nv = nv;
        J[i].r0 = i * per; J[i].r1 = J[i].r0 + per; if (J[i].r1 > W->rows) J[i].r1 = W->rows;
        pthread_create(&th[i], NULL, gemm_worker, &J[i]);
    }
    for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
}

/* ================= fast path: fused kernels and planned reads ===========
 * Two changes to how a packed weight matrix becomes y = W x, both measured
 * on the workstation before they went in (research/mflashkv-2026-12-06):
 *
 * 1. Fused kernel (plusone/u_fused.h): dot products straight from the
 *    packed codes, one scale per 128-wide group, AVX2 when the CPU has it.
 *    Same math as decode-then-dot; the last bits can differ. --no-fused
 *    returns to the original decode-then-dot path for every matrix.
 *
 * 2. Planned reads. A dense model reads every weight every token, in an
 *    order known in advance, so the next blocks can be requested before
 *    they are needed. Each thread keeps two block reads in flight and
 *    computes on one while the other arrives ("issue early, finish before
 *    use", the scheduling idea in MiniMax's MFlashKV paper, written here
 *    from scratch for CPU reads). On Windows the pack is opened once with
 *    FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED: reads go straight to
 *    our buffers, do not push other programs out of the file cache, and
 *    are not serialized on one handle. Elsewhere, and with --no-direct-io,
 *    the same blocks are read with plain pread, one at a time.
 *
 * Matrices that share an input (q, k, v, gate; mlp gate and up) are swept
 * as one, so there are fewer stops where every thread waits.
 * Each sweep is cut into chunks. Every thread starts on its own chunk and
 * then takes the next free chunk number from an atomic counter, so fast
 * and slow cores finish together. Each row is still computed whole by one
 * thread in a fixed order, so results do not depend on the thread count or
 * on which thread took which chunk. No locks. */
#include "plusone/u_fused.h"
#include "u8_direct.h"
#include <stdatomic.h>
static int g_fused = NTSE_DEFAULT_FUSED;
/* --codes-in-place: on the multiply-add path, U8 rows are read in place (u8_direct.h) instead of
 * being unpacked into a scratch buffer first (uf_unpack_row + uf_dot). Same bits either way;
 * see test_u8_direct.c. */
static int g_inplace = 0;
#include "u8_dtc.h"
#include "u8_dtc_free.h"
/* --dtc / --no-dtc: Dense Tensor Compute, Lane 1: every weight adds its own rounded product,
 * part + (x * level), with no fma; the weights are never expanded. The CPU path is table-free
 * (u8_dtc_free.h: widen the code, take 128 off, convert, multiply, add). --dtc-table keeps the
 * table version (u8_dtc.h): tables are built once per sweep per input vector and every CPU row
 * of the sweep is lookups and adds. Both give the same bits; the table was measured 17x slower. */
static int g_dtc = NTSE_DEFAULT_DTC, g_dtc_table = 0;   /* on by default (U8 packs); --no-dtc turns it off */
static int g_gs_lane1_failed = 0;   /* a stream driver's Lane 1 self-test failed on this device (review M3) */
static float *g_tab = NULL; static size_t g_tab_cap = 0;     /* floats */
static const float **g_tabv = NULL; static int g_tabv_cap = 0;
static int g_tab_live = 0;                                   /* tables of this sweep are ready */
#define DTC_TAB_MAX ((size_t)1 << 28)                        /* floats: 1 GiB of tables at most; more vectors are split */
static int g_direct = NTSE_DEFAULT_DIRECT_IO;
static int g_avx2 = 0;
/* One CPU-path read is g_fp_chunk bytes of rows; two are in flight per thread. 16 MB by default: Keyes
 * measured 8.13 s/token against 12.20 with 4 MB on Dec 7, same hashes (the drive and the mirror both
 * serve larger requests faster). --cpu-chunk-mb N sets it (4 gives the old size); a build can still
 * start from another size with -DFP_CHUNK_BYTES=... */
#ifdef FP_CHUNK_BYTES
static size_t g_fp_chunk = (size_t)(FP_CHUNK_BYTES);
#else
static size_t g_fp_chunk = (size_t)NTSE_DEFAULT_CPU_CHUNK_MB << 20;
#endif
#define FP_CBYTES (g_fp_chunk + 16384u)
#define FP_SBYTES (g_fp_chunk / 16u + 16384u)
typedef struct { int m, r0, n; int pfd; int dev; uint64_t caoff, csz, cdelta, clen, saoff, ssz, sdelta, slen; } fp_chunk;
/* Per-thread read slots: 0 and 1 carry the thread's own pipeline; 2 and 3
 * carry lookahead reads that the main thread requests for the next sweep
 * (alternating by sweep). Windows cancels a thread's reads when it exits,
 * so lookahead reads come from the main thread, which does not. */
#define FP_SLOTS 4
typedef struct {
    uint8_t *cbuf[FP_SLOTS], *sbuf[FP_SLOTS];
#ifdef _WIN32
    HANDLE ev[FP_SLOTS][2];
    OVERLAPPED ov[FP_SLOTS][2];
#endif
    int inflight[FP_SLOTS];
    int dev[FP_SLOTS];        /* which copy of the pack a slot's read went to */
    int pend_valid[FP_SLOTS];
    fp_chunk pend[FP_SLOTS];
} fp_thread;
static fp_thread g_fp[FP_MAXT];
/* --io-prof (Keyes, measurement only): where decode time goes. Per worker: time blocked on
 * reads vs time computing; per sweep kind (disk, RAM tier, GPU, original path): wall time;
 * and how many chunk reads are in flight each time one is issued. Prints nothing and costs
 * nothing unless the switch is given. --io-depth 1|2: chunk reads a worker keeps in flight. */
static int g_ioprof = 0, g_iodepth = 2;
static double g_pw_wait[FP_MAXT], g_pw_comp[FP_MAXT];
static double g_t_tab;   /* --dtc: building the Lane 1 tables (inside the sweep times) */
static double g_t_disk, g_t_ram, g_t_gpu, g_t_orig; static long long g_n_disk, g_n_ram, g_n_gpu, g_n_orig, g_b_disk;
static atomic_int g_qd_now; static atomic_llong g_qd_sum, g_qd_n; static atomic_int g_qd_max;
static int g_fp_ready = 0;
static unsigned g_sweep = 0;
#ifdef _WIN32
static HANDLE g_dio = INVALID_HANDLE_VALUE;
#endif
static int g_dio_pfd = -1;           /* the pack fd the direct handle belongs to */
/* --mirror FILE: a byte-identical copy of the pack on a second drive. Chunks
 * are split between the two by chunk number (--mirror-share N of every 8 go
 * to the mirror), so both drives read at once. Which copy a chunk came from
 * cannot change a result: the bytes are the same. */
static int g_mirror_auto = NTSE_DEFAULT_MIRROR_AUTO;   /* --mirror-auto (see below); read on every platform */
static atomic_llong g_dev_bytes[2];   /* --io-prof: chunk bytes read from the main copy and the mirror (Windows reader) */
static int g_mirror_share = 1;     /* measured Dec 6: C: 5.9 GB/s, D: 1.5 GB/s, so the slower mirror gets 1 of 8 */
#ifdef _WIN32
static HANDLE g_dio2 = INVALID_HANDLE_VALUE;
/* --mirror-auto N (Keyes): instead of a fixed 1-in-8 split, a chunk read goes to the mirror
 * whenever fewer than N mirror reads are in flight, and to the main copy otherwise. The slow
 * drive is kept exactly as busy as it can be and the fast one takes the rest, whatever their
 * speeds are right now (heat, other programs). The bytes are the same, so no result changes.
 * On by default at 3 (measured Dec 6, 11:28 PM ET: 8.79 vs 9.49 s per token against the fixed
 * 1-in-8 split, identical hashes); --mirror-share N goes back to the fixed split, --mirror-auto 0 too. */
static atomic_int g_dev1_live;   /* g_mirror_auto itself is declared above, outside _WIN32 */

/* same size, and the same first and last MiB. A sample, not a proof: nothing hashes the whole files,
 * so a same-size mirror that differs only in the middle is not caught. */
static int same_pack_bytes(const char *a, const char *b) {
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb"); int same = fa && fb;
    static unsigned char ba[1 << 20], bb[1 << 20];
    if (same) { _fseeki64(fa, 0, SEEK_END); _fseeki64(fb, 0, SEEK_END); same = _ftelli64(fa) == _ftelli64(fb) && _ftelli64(fa) > (2 << 20); }
    for (int end = 0; same && end < 2; end++) {
        _fseeki64(fa, end ? -(1 << 20) : 0, end ? SEEK_END : SEEK_SET); _fseeki64(fb, end ? -(1 << 20) : 0, end ? SEEK_END : SEEK_SET);
        same = fread(ba, 1, sizeof ba, fa) == sizeof ba && fread(bb, 1, sizeof bb, fb) == sizeof bb && !memcmp(ba, bb, sizeof ba);
    }
    if (fa) fclose(fa);
    if (fb) fclose(fb);
    return same;
}
#endif


static void *fp_alloc(size_t n) {
#ifdef _WIN32
    return VirtualAlloc(NULL, n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
    void *p = NULL; if (posix_memalign(&p, 4096, n)) return NULL; return p;
#endif
}
/* called once from the main thread before any sweep */
static void fp_init_all(void) {
    if (g_fp_ready) return;
    int nt = g_threads < FP_MAXT ? g_threads : FP_MAXT;
    for (int t = 0; t < nt; t++) {
        fp_thread *T = &g_fp[t];
        for (int s = 0; s < FP_SLOTS; s++) {
            T->cbuf[s] = (uint8_t *)fp_alloc(FP_CBYTES); T->sbuf[s] = (uint8_t *)fp_alloc(FP_SBYTES);
            if (!T->cbuf[s] || !T->sbuf[s]) { fprintf(stderr, "out of memory for read buffers\n"); exit(1); }
#ifdef _WIN32
            T->ev[s][0] = CreateEventW(NULL, TRUE, FALSE, NULL); T->ev[s][1] = CreateEventW(NULL, TRUE, FALSE, NULL);
#endif
        }
    }
    g_fp_ready = 1;
}
static int fp_usable(const wmat *W) {
    return g_fused && W->ut && uf_ok(W->cols) && uf_bits_ok(W->bits) && (size_t)(W->cols / UP_G) * up_gbytes(W->bits) <= g_fp_chunk;
}

typedef struct { const wmat *W; float **ys; } fp_mat;
/* One sweep: matrices stacked row-wise, cut into chunks numbered 0..nchunks-1.
 * Chunks are g_fp_chunk bytes of rows (16 MB by default). */
typedef struct { const fp_mat *mats; int nm; int crows[8]; int cfirst[9]; int nchunks; } fp_plan;
typedef struct { const fp_mat *mats; int nm; const fp_mat *dummy; const float **xs; int nv; int tid; int la;
                 const fp_plan *plan; atomic_int *next_chunk; } fp_job;

static size_t fp_rowbytes(const wmat *W) { return (size_t)(W->cols / UP_G) * up_gbytes(W->bits); }
static void fp_make_plan(fp_plan *P, const fp_mat *mats, int nm, int nt) {
    size_t tot = 0; for (int m = 0; m < nm; m++) tot += (size_t)mats[m].W->rows * fp_rowbytes(mats[m].W);
    /* this NVMe drive reads 4 MB requests markedly faster than 1-2 MB ones, and 16 MB faster again */
    size_t target = g_fp_chunk; (void)tot; (void)nt;
    P->mats = mats; P->nm = nm; P->cfirst[0] = 0;
    for (int m = 0; m < nm; m++) {
        int cr = (int)(target / fp_rowbytes(mats[m].W)); if (cr < 1) cr = 1;
        P->crows[m] = cr; P->cfirst[m + 1] = P->cfirst[m] + (mats[m].W->rows + cr - 1) / cr;
    }
    P->nchunks = P->cfirst[nm];
}
/* Plan chunk k: its rows and file ranges rounded out to 4 KiB, as direct reads need. */
static void fp_plan_chunk(const fp_plan *P, int k, fp_chunk *c) {
    int m = 0; while (m + 1 < P->nm && k >= P->cfirst[m + 1]) m++;
    const wmat *W = P->mats[m].W;
    int r0 = (k - P->cfirst[m]) * P->crows[m], nrow = P->crows[m]; if (r0 + nrow > W->rows) nrow = W->rows - r0;
    c->m = m; c->r0 = r0; c->n = nrow; c->pfd = W->pfd;
    c->dev = 0;
#ifdef _WIN32
    if (!g_mirror_auto && g_dio2 != INVALID_HANDLE_VALUE && (k & 7) < g_mirror_share) c->dev = 1;
#endif

    int ng = W->cols / UP_G; uint64_t rb = (uint64_t)ng * up_gbytes(W->bits), sb = (uint64_t)ng * 2;
    uint64_t co = W->ut->coff + (uint64_t)r0 * rb, so = W->ut->soff + (uint64_t)r0 * sb;
    c->clen = (uint64_t)nrow * rb; c->slen = (uint64_t)nrow * sb;
    c->caoff = co & ~4095ull; c->cdelta = co - c->caoff; c->csz = (c->cdelta + c->clen + 4095) & ~4095ull;
    c->saoff = so & ~4095ull; c->sdelta = so - c->saoff; c->ssz = (c->sdelta + c->slen + 4095) & ~4095ull;
}static long long fp_total(const fp_mat *mats, int nm) { long long t = 0; for (int m = 0; m < nm; m++) t += mats[m].W->rows; return t; }
static int fp_nthreads(long long total) { int nt = g_threads; if (nt > FP_MAXT) nt = FP_MAXT; if (nt > total) nt = (int)total; return nt < 1 ? 1 : nt; }
static int fp_same(const fp_chunk *a, const fp_chunk *b) {
    return a->pfd == b->pfd && (g_mirror_auto || a->dev == b->dev) && a->caoff == b->caoff && a->csz == b->csz && a->saoff == b->saoff && a->ssz == b->ssz;
}
#ifdef _WIN32
static void fp_issue_one(HANDLE h, HANDLE ev, OVERLAPPED *ov, uint8_t *buf, uint64_t off, uint64_t sz, const char *name) {
    memset(ov, 0, sizeof *ov); ResetEvent(ev); ov->hEvent = ev;
    ov->Offset = (DWORD)off; ov->OffsetHigh = (DWORD)(off >> 32);
    if (!ReadFile(h, buf, (DWORD)sz, NULL, ov) && GetLastError() != ERROR_IO_PENDING) {
        fprintf(stderr, "direct read failed on %s (error %lu)\n", name, (unsigned long)GetLastError()); exit(1);
    }
}
static void fp_wait_one(HANDLE h, OVERLAPPED *ov, uint64_t need, const char *name) {
    DWORD got = 0;
    if (!GetOverlappedResult(h, ov, &got, TRUE) && GetLastError() != ERROR_HANDLE_EOF) {
        fprintf(stderr, "direct read failed on %s (error %lu)\n", name, (unsigned long)GetLastError()); exit(1);
    }
    if ((uint64_t)got < need) { fprintf(stderr, "direct read short on %s\n", name); exit(1); }
}
static void fp_issue(fp_thread *T, int sl, const fp_chunk *c, const char *name) {
    int dev = c->dev;
    if (g_mirror_auto && g_dio2 != INVALID_HANDLE_VALUE) {
        int cur = atomic_load(&g_dev1_live); dev = 0;
        while (cur < g_mirror_auto) { if (atomic_compare_exchange_weak(&g_dev1_live, &cur, cur + 1)) { dev = 1; break; } }
    }
    HANDLE h = dev ? g_dio2 : g_dio; T->dev[sl] = dev;
    if (g_ioprof) atomic_fetch_add(&g_dev_bytes[dev], (long long)(c->csz + c->ssz));
    fp_issue_one(h, T->ev[sl][0], &T->ov[sl][0], T->cbuf[sl], c->caoff, c->csz, name);
    fp_issue_one(h, T->ev[sl][1], &T->ov[sl][1], T->sbuf[sl], c->saoff, c->ssz, name);
    T->inflight[sl] = 1;
    if (g_ioprof) { int q = atomic_fetch_add(&g_qd_now, 1) + 1; atomic_fetch_add(&g_qd_sum, q); atomic_fetch_add(&g_qd_n, 1);
        int mx = atomic_load(&g_qd_max); while (q > mx && !atomic_compare_exchange_weak(&g_qd_max, &mx, q)) {} }
}
static void fp_wait(fp_thread *T, int sl, const fp_chunk *c, const char *name) {
    HANDLE h = T->dev[sl] ? g_dio2 : g_dio;
    fp_wait_one(h, &T->ov[sl][0], c ? c->cdelta + c->clen : 0, name);
    fp_wait_one(h, &T->ov[sl][1], c ? c->sdelta + c->slen : 0, name);
    T->inflight[sl] = 0;
    if (g_ioprof) atomic_fetch_sub(&g_qd_now, 1);
    if (g_mirror_auto && T->dev[sl]) atomic_fetch_sub(&g_dev1_live, 1);
}
#endif
static void fp_read_sync(int fd, uint8_t *buf, uint64_t off, uint64_t sz, uint64_t need, const char *name) {
    long long got = (long long)pread(fd, buf, (size_t)sz, (off_t)off);
    if (got < 0 || (uint64_t)got < need) { fprintf(stderr, "pack read failed on %s\n", name); exit(1); }
}
static void fp_compute(const fp_job *J, const fp_chunk *c, const uint8_t *cb, const uint8_t *sbuf, int8_t *q, float *sd, float *out) {
    const wmat *W = J->mats[c->m].W; float **ys = J->mats[c->m].ys;
    int ng = W->cols / UP_G; size_t rb = (size_t)ng * up_gbytes(W->bits), sb = (size_t)ng * 2;
    int i = 0;
    if (g_dtc && !g_dtc_table && J->nv == 1 && u8f_ok(W->bits, W->cols))   /* Lane 1, four rows at once, same bits per row */
        for (; i + 4 <= c->n; i += 4)
            u8f_dot4r(g_avx2, cb + c->cdelta + (size_t)i * rb, rb, (const uint16_t *)(sbuf + c->sdelta + (size_t)i * sb), (size_t)ng,
                      W->cols, J->xs[0], ys[0] + c->r0 + i);
    else if (g_inplace && !g_tab_live && J->nv == 1 && u8d_ok(W->bits, W->cols))   /* four rows at once, same bits per row */
        for (; i + 4 <= c->n; i += 4)
            u8d_dot4r(g_avx2, cb + c->cdelta + (size_t)i * rb, rb, (const uint16_t *)(sbuf + c->sdelta + (size_t)i * sb), (size_t)ng,
                      W->cols, J->xs[0], ys[0] + c->r0 + i);
    for (; i < c->n; i++) {
        const uint8_t *cp = cb + c->cdelta + (size_t)i * rb;
        const uint16_t *sp = (const uint16_t *)(sbuf + c->sdelta + (size_t)i * sb);
        if (g_tab_live && u8t_ok(W->bits, W->cols)) u8t_row(g_avx2, cp, sp, W->cols, g_tabv, J->nv, out);
        else if (g_dtc && !g_dtc_table && u8f_ok(W->bits, W->cols)) u8f_dot(g_avx2, cp, sp, W->cols, (const float *const *)J->xs, J->nv, out);
        else if (g_inplace && u8d_ok(W->bits, W->cols)) u8d_dot(g_avx2, cp, sp, W->cols, (const float *const *)J->xs, J->nv, out);
        else { uf_unpack_row(cp, sp, W->cols, W->bits, q, sd); uf_dot(g_avx2, q, sd, W->cols, (const float *const *)J->xs, J->nv, out); }
        for (int v = 0; v < J->nv; v++) ys[v][c->r0 + i] = out[v];
    }
}

/* --pin-pcores: workers run on the performance cores only (on this i5-12450H, the
 * logical processors of its 4 P-cores), one worker per logical processor in a fixed
 * order, so the slower E-cores do not hold up the end of a sweep. Which thread computes
 * a row never changes the row's sum: each row's dot product is done start to end by one
 * thread in the kernel's own order. Idea credit: haschka (pinning cut barrier waits in qe). */
static int g_pin = 0, g_npcpu = 0;
static unsigned long long g_pcpu[64];
static void pin_setup(void) {
#ifdef _WIN32
    if (!g_pin) return;
    DWORD len = 0;
    GetSystemCpuSetInformation(NULL, 0, &len, GetCurrentProcess(), 0);
    unsigned char *b = (unsigned char *)malloc(len ? len : 1);
    int best = -1;
    if (b && GetSystemCpuSetInformation((PSYSTEM_CPU_SET_INFORMATION)b, len, &len, GetCurrentProcess(), 0)) {
        for (int pass = 0; pass < 2; pass++)
            for (DWORD o = 0; o < len;) {
                PSYSTEM_CPU_SET_INFORMATION s = (PSYSTEM_CPU_SET_INFORMATION)(b + o);
                if (s->Type == CpuSetInformation && s->CpuSet.Group == 0) {
                    int ec = s->CpuSet.EfficiencyClass;
                    if (pass == 0 && ec > best) best = ec;
                    if (pass == 1 && ec == best && g_npcpu < 64) g_pcpu[g_npcpu++] = 1ull << s->CpuSet.LogicalProcessorIndex;
                }
                o += s->Size;
            }
    }
    free(b);
    printf("pinning: %d performance-core logical processors (efficiency class %d)\n", g_npcpu, best);
#endif
}
static void pin_self(int k) {
#ifdef _WIN32
    if (g_pin && g_npcpu > 0) SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)g_pcpu[k % g_npcpu]);
#else
    (void)k;
#endif
}
static void *fp_worker(void *arg) {
    fp_job *J = (fp_job *)arg; fp_thread *T = &g_fp[J->tid]; const fp_plan *P = J->plan;
    pin_self(J->tid);
    int maxcols = 0;
    for (int m = 0; m < J->nm; m++) if (J->mats[m].W->cols > maxcols) maxcols = J->mats[m].W->cols;
    int8_t *q = (int8_t *)malloc((size_t)maxcols); float *sd = (float *)malloc((size_t)(maxcols / UP_G) * sizeof(float));
    float *out = (float *)malloc((size_t)J->nv * sizeof(float));
    int direct = 0;
#ifdef _WIN32
    direct = g_direct && g_dio != INVALID_HANDLE_VALUE && J->mats[0].W->pfd == g_dio_pfd;
#endif
    /* chunk tid is this thread's own; after that, threads take the next
     * free chunk number, so fast cores do more and none waits idle */
    int first = J->tid < P->nchunks ? J->tid : -1;
    fp_chunk pre; int have_pre = 0;
    if (first >= 0 && direct && T->pend_valid[J->la]) {
        fp_plan_chunk(P, first, &pre);
        if (fp_same(&pre, &T->pend[J->la])) { have_pre = 1; first = -1; }
        T->pend_valid[J->la] = 0;
    }
    fp_chunk ck[2]; int live[2] = {0, 0}, s = 0, done = 0;
    for (;;) {
        for (int k = 0; k < g_iodepth; k++) {
            int sl = (s + k) & 1;
            if (live[sl] || done) continue;
            int idx;
            if (first >= 0) { idx = first; first = -1; }
            else idx = atomic_fetch_add_explicit(J->next_chunk, 1, memory_order_relaxed);
            if (idx >= P->nchunks) { done = 1; continue; }
            fp_chunk *c = &ck[sl]; fp_plan_chunk(P, idx, c);
            const wmat *W = J->mats[c->m].W;
#ifdef _WIN32
            if (direct) fp_issue(T, sl, c, W->name); else
#endif
            {
                fp_read_sync(W->pfd, T->cbuf[sl], c->caoff, c->csz, c->cdelta + c->clen, W->name);
                fp_read_sync(W->pfd, T->sbuf[sl], c->saoff, c->ssz, c->sdelta + c->slen, W->name);
            }
            live[sl] = 1;
        }
        if (have_pre) {
#ifdef _WIN32
            { double w0 = g_ioprof ? now_s() : 0; fp_wait(T, J->la, &pre, "lookahead"); if (g_ioprof) g_pw_wait[J->tid] += now_s() - w0; }
#endif
            { double w0 = g_ioprof ? now_s() : 0; fp_compute(J, &pre, T->cbuf[J->la], T->sbuf[J->la], q, sd, out); if (g_ioprof) g_pw_comp[J->tid] += now_s() - w0; }
            have_pre = 0; continue;
        }
        if (!live[s]) { if (live[s ^ 1]) { s ^= 1; continue; } break; }
#ifdef _WIN32
        if (direct) { double w0 = g_ioprof ? now_s() : 0; fp_wait(T, s, &ck[s], J->mats[ck[s].m].W->name); if (g_ioprof) g_pw_wait[J->tid] += now_s() - w0; }
#endif
        { double w0 = g_ioprof ? now_s() : 0; fp_compute(J, &ck[s], T->cbuf[s], T->sbuf[s], q, sd, out); if (g_ioprof) g_pw_comp[J->tid] += now_s() - w0; }
        live[s] = 0; s ^= 1;
    }
    free(q); free(sd); free(out);
    return NULL;
}static int fp_all_usable(const fp_mat *mats, int nm) {
    if (!mats || nm < 1) return 0;
    for (int m = 0; m < nm; m++) if (!fp_usable(mats[m].W) || mats[m].W->pfd != mats[0].W->pfd) return 0;
    return 1;
}
/* every matrix of this sweep has a GPU-resident copy */
static int g_gr_dead = 0;   /* the resident tail failed at run time: its matrices take the CPU path from then on */
static int gr_all(const fp_mat *mats, int nm) {
    if (!g_gr || g_gr_dead || !mats || nm < 1) return 0;
    for (int m = 0; m < nm; m++) if (mats[m].W->gpu < 0) return 0;
    return 1;
}
/* every matrix of this sweep has a RAM-tier copy */
static int rr_all(const fp_mat *mats, int nm) {
    if (!g_nrrmap || !mats || nm < 1 || nm > 8) return 0;
    for (int m = 0; m < nm; m++) if (!mats[m].W->ramc || !fp_usable(mats[m].W)) return 0;
    return 1;
}
#define RR_BLK 32
typedef struct { const fp_mat *mats; int nm; const float **xs; int nv; atomic_int *next; int bfirst[9]; atomic_int who; } rr_job;
static void *rr_worker(void *arg) {
    rr_job *J = (rr_job *)arg;
    pin_self(atomic_fetch_add_explicit(&J->who, 1, memory_order_relaxed));
    int maxcols = 0;
    for (int m = 0; m < J->nm; m++) if (J->mats[m].W->cols > maxcols) maxcols = J->mats[m].W->cols;
    int8_t *q = (int8_t *)malloc((size_t)maxcols); float *sd = (float *)malloc((size_t)(maxcols / UP_G) * sizeof(float));
    float *out = (float *)malloc((size_t)J->nv * sizeof(float));
    for (;;) {
        int b = atomic_fetch_add_explicit(J->next, 1, memory_order_relaxed);
        if (b >= J->bfirst[J->nm]) break;
        int m = 0; while (b >= J->bfirst[m + 1]) m++;
        const wmat *W = J->mats[m].W; float **ys = J->mats[m].ys;
        int ng = W->cols / UP_G; size_t rb = (size_t)ng * up_gbytes(W->bits);
        int r0 = (b - J->bfirst[m]) * RR_BLK, r1 = r0 + RR_BLK < W->rows ? r0 + RR_BLK : W->rows;
        int r = r0;
        if (g_dtc && !g_dtc_table && J->nv == 1 && u8f_ok(W->bits, W->cols))   /* Lane 1, four rows at once */
            for (; r + 4 <= r1; r += 4)
                u8f_dot4r(g_avx2, W->ramc + (size_t)r * rb, rb, W->rams + (size_t)r * ng, (size_t)ng, W->cols, J->xs[0], ys[0] + r);
        else if (g_inplace && !g_tab_live && J->nv == 1 && u8d_ok(W->bits, W->cols))   /* four rows at once, same bits per row */
            for (; r + 4 <= r1; r += 4)
                u8d_dot4r(g_avx2, W->ramc + (size_t)r * rb, rb, W->rams + (size_t)r * ng, (size_t)ng, W->cols, J->xs[0], ys[0] + r);
        for (; r < r1; r++) {
            if (g_tab_live && u8t_ok(W->bits, W->cols)) u8t_row(g_avx2, W->ramc + (size_t)r * rb, W->rams + (size_t)r * ng, W->cols, g_tabv, J->nv, out);
            else if (g_dtc && !g_dtc_table && u8f_ok(W->bits, W->cols)) u8f_dot(g_avx2, W->ramc + (size_t)r * rb, W->rams + (size_t)r * ng, W->cols, (const float *const *)J->xs, J->nv, out);
            else if (g_inplace && u8d_ok(W->bits, W->cols)) u8d_dot(g_avx2, W->ramc + (size_t)r * rb, W->rams + (size_t)r * ng, W->cols, (const float *const *)J->xs, J->nv, out);
            else { uf_unpack_row(W->ramc + (size_t)r * rb, W->rams + (size_t)r * ng, W->cols, W->bits, q, sd); uf_dot(g_avx2, q, sd, W->cols, (const float *const *)J->xs, J->nv, out); }
            for (int v = 0; v < J->nv; v++) ys[v][r] = out[v];
        }
    }
    free(q); free(sd); free(out);
    return NULL;
}
static void rr_gemm(const fp_mat *mats, int nm, const float **xs, int nv) {
    rr_job J; atomic_int nx; atomic_init(&nx, 0);
    J.mats = mats; J.nm = nm; J.xs = xs; J.nv = nv; J.next = &nx; J.bfirst[0] = 0; atomic_init(&J.who, 0);
    for (int m = 0; m < nm; m++) J.bfirst[m + 1] = J.bfirst[m] + (mats[m].W->rows + RR_BLK - 1) / RR_BLK;
    int nt = g_threads < FP_MAXT ? g_threads : FP_MAXT; if (nt < 1) nt = 1;
    pthread_t th[FP_MAXT];
    for (int i = 1; i < nt; i++) pthread_create(&th[i], NULL, rr_worker, &J);
    rr_worker(&J);
    for (int i = 1; i < nt; i++) pthread_join(th[i], NULL);
}
/* While the GPU or the RAM tier works on this sweep, the SSD starts on the next one:
 * each worker's first chunk of it is requested now, into the lookahead slot that
 * sweep will look in (the same hand-off the disk sweeps use between themselves). */
static void fp_lookahead_from_tier(const fp_mat *mats, const fp_mat *next, int nnext) {
#ifdef _WIN32
    if (!next || nnext < 1 || nnext > 8 || !g_direct || g_dio == INVALID_HANDLE_VALUE || !fp_all_usable(next, nnext) ||
        next[0].W->pfd != g_dio_pfd || gr_all(next, nnext) || rr_all(next, nnext))
        return;
    (void)mats;
    fp_init_all();
    int la_next = 2 + (int)((g_sweep + 1u) & 1u);
    g_sweep++;
    int nnt = fp_nthreads(fp_total(next, nnext));
    fp_plan NP; fp_make_plan(&NP, next, nnext, nnt);
    for (int i = 0; i < nnt && i < NP.nchunks; i++) {
        fp_thread *T = &g_fp[i];
        if (T->inflight[la_next]) fp_wait(T, la_next, NULL, "lookahead");
        fp_plan_chunk(&NP, i, &T->pend[la_next]);
        fp_issue(T, la_next, &T->pend[la_next], next[T->pend[la_next].m].W->name);
        T->pend_valid[la_next] = 1;
    }
#else
    (void)mats; (void)next; (void)nnext;
#endif
}
/* y_m = W_m x for several matrices that share the same inputs. next/nnext
 * name the sweep that comes after this one (or NULL): once the workers are
 * running, the main thread requests each worker's first chunk of that next
 * sweep, so the disk keeps working across the wait at the end of a sweep. */
/* Lane 1 tables for one sweep: vector v's table at g_tab + v * cols * 256, built by the
 * worker threads over disjoint activation ranges (no shared writes). */
typedef struct { const float **xs; int nv, cols, t, nt; } tab_job;
static void *tab_worker(void *a) {
    tab_job *J = (tab_job *)a; int per = (J->cols + J->nt - 1) / J->nt, k0 = J->t * per, k1 = k0 + per < J->cols ? k0 + per : J->cols;
    if (k0 < k1) for (int v = 0; v < J->nv; v++) u8t_build(J->xs[v], k0, k1, g_tab + (size_t)v * u8t_floats(J->cols));
    return NULL;
}
static void tab_build(const float **xs, int nv, int cols) {
    size_t need = (size_t)nv * u8t_floats(cols);
    if (need > g_tab_cap) { free(g_tab); g_tab = (float *)malloc(need * sizeof(float)); g_tab_cap = g_tab ? need : 0;
        if (!g_tab) { fprintf(stderr, "dtc: out of memory for %zu MB of tables\n", (need * 4) >> 20); exit(1); } }
    if (nv > g_tabv_cap) { free(g_tabv); g_tabv = (const float **)malloc((size_t)nv * sizeof(float *)); g_tabv_cap = nv; }
    for (int v = 0; v < nv; v++) g_tabv[v] = g_tab + (size_t)v * u8t_floats(cols);
    int nt = g_threads < FP_MAXT ? g_threads : FP_MAXT; if (nt < 1) nt = 1;
    tab_job J[FP_MAXT]; pthread_t th[FP_MAXT];
    for (int i = 0; i < nt; i++) { J[i].xs = xs; J[i].nv = nv; J[i].cols = cols; J[i].t = i; J[i].nt = nt; }
    for (int i = 1; i < nt; i++) pthread_create(&th[i], NULL, tab_worker, &J[i]);
    tab_worker(&J[0]);
    for (int i = 1; i < nt; i++) pthread_join(th[i], NULL);
}
static int dtc_sweep_ok(const fp_mat *mats, int nm) {
    if (!g_dtc || !g_dtc_table || nm < 1 || nm > 8) return 0;
    for (int m = 0; m < nm; m++) if (!mats[m].W->ut || !u8t_ok(mats[m].W->bits, mats[m].W->cols) || mats[m].W->cols != mats[0].W->cols) return 0;
    return 1;
}
static int g_gs_dead = 0;   /* a stream driver failed at run time: every later sweep takes the CPU path */
#ifdef NQ2_GSTREAM
static int gs_engine_sweep(const fp_mat *mats, int nm, const float **xs, int nv);
#endif
#ifdef NQ2_GSTREAM_VK
static int gsv_engine_sweep(const fp_mat *mats, int nm, const float **xs, int nv);
#endif
static void gemm_multi_next_raw(const fp_mat *mats, int nm, const float **xs, int nv, const fp_mat *next, int nnext) {
#ifdef NQ2_GSTREAM
    /* 0: done on the GPU. -2: this sweep does not fit a slot, -1: the driver failed; either way the CPU path
     * below does it (same lane, same bits: the GPU and CPU Lane 1 / fused sequences are the same). */
    if (g_gs && !g_gs_dead && nm >= 1 && nm <= 8 && fp_all_usable(mats, nm) && mats[0].W->bits == 8 && gs_engine_sweep(mats, nm, xs, nv) == 0) return;
#endif
#ifdef NQ2_GSTREAM_VK
    /* -2: this sweep does not fit a Vulkan slot or the input buffers; the engine's own path does it */
    if (g_gsv && !g_gs_dead && nm >= 1 && nm <= 8 && fp_all_usable(mats, nm) && mats[0].W->bits == 8 && gsv_engine_sweep(mats, nm, xs, nv) != -2) return;
#endif
    if (gr_all(mats, nm)) {
        fp_lookahead_from_tier(mats, next, nnext);
        int gr_ok = 1;
        for (int m = 0; m < nm && gr_ok; m++)
            if (mats[m].ys && gr_gemv(g_gr, mats[m].W->gpu, xs, nv, mats[m].ys)) {
                fprintf(stderr, "gpu: dot products failed on %s; the rest of this run uses the CPU path\n", mats[m].W->name);
                g_gr_dead = 1; gr_ok = 0;   /* this sweep and every later one run on the CPU, same lane, same bits */
            }
        if (gr_ok) return;
        next = NULL; nnext = 0;
    }
    if (!fp_all_usable(mats, nm) || nm > 8) { for (int m = 0; m < nm; m++) gemm_orig(mats[m].W, xs, mats[m].ys, nv); return; }
    if (dtc_sweep_ok(mats, nm) && !g_tab_live) {
        int cols = mats[0].W->cols, per = (int)(DTC_TAB_MAX / u8t_floats(cols)); if (per < 1) per = 1;
        if (nv > per) {   /* tables for all vectors would not fit: the same sweep once per group of vectors */
            for (int v0 = 0; v0 < nv; v0 += per) {
                fp_mat sub[8]; int n = nv - v0 < per ? nv - v0 : per;
                for (int m = 0; m < nm; m++) { sub[m].W = mats[m].W; sub[m].ys = mats[m].ys ? mats[m].ys + v0 : NULL; }
                gemm_multi_next_raw(sub, nm, xs + v0, n, v0 + n >= nv ? next : NULL, v0 + n >= nv ? nnext : 0);
            }
            return;
        }
        { double t0 = g_ioprof ? now_s() : 0; tab_build(xs, nv, cols); if (g_ioprof) g_t_tab += now_s() - t0; } g_tab_live = 1;
        gemm_multi_next_raw(mats, nm, xs, nv, next, nnext);
        g_tab_live = 0;
        return;
    }
    if (rr_all(mats, nm)) { fp_lookahead_from_tier(mats, next, nnext); rr_gemm(mats, nm, xs, nv); return; }
    fp_init_all();
    int direct = 0;
#ifdef _WIN32
    direct = g_direct && g_dio != INVALID_HANDLE_VALUE && mats[0].W->pfd == g_dio_pfd;
#endif
    if (!direct || nnext > 8 || !fp_all_usable(next, nnext) || next[0].W->pfd != mats[0].W->pfd) { next = NULL; nnext = 0; }
    if (next && (gr_all(next, nnext) || rr_all(next, nnext))) { next = NULL; nnext = 0; }   /* that sweep reads nothing from disk */
    int la = 2 + (int)(g_sweep & 1u), la_next = 2 + (int)((g_sweep + 1u) & 1u);
    g_sweep++;
    int nt = fp_nthreads(fp_total(mats, nm));
    fp_plan P; fp_make_plan(&P, mats, nm, nt);
    atomic_int next_chunk; atomic_init(&next_chunk, nt);
    fp_job J[FP_MAXT]; pthread_t th[FP_MAXT];
    for (int i = 0; i < nt; i++) {
        J[i].mats = mats; J[i].nm = nm; J[i].dummy = NULL; J[i].xs = xs; J[i].nv = nv; J[i].tid = i; J[i].la = la;
        J[i].plan = &P; J[i].next_chunk = &next_chunk;
    }
    if (nt > 1) for (int i = 0; i < nt; i++) pthread_create(&th[i], NULL, fp_worker, &J[i]);
#ifdef _WIN32
    if (next) {
        int nnt = fp_nthreads(fp_total(next, nnext));
        fp_plan NP; fp_make_plan(&NP, next, nnext, nnt);
        for (int i = 0; i < nnt && i < NP.nchunks; i++) {
            fp_thread *T = &g_fp[i];
            if (T->inflight[la_next]) fp_wait(T, la_next, NULL, "lookahead");   /* an unused older one */
            fp_plan_chunk(&NP, i, &T->pend[la_next]);
            fp_issue(T, la_next, &T->pend[la_next], next[T->pend[la_next].m].W->name);
            T->pend_valid[la_next] = 1;
        }
    }
#endif
    if (nt == 1) fp_worker(&J[0]);
    else for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    /* lookahead reads for this sweep that no worker used still land in their
     * slot; they are waited out before the slot is reused */
    for (int i = 0; i < FP_MAXT && g_fp_ready; i++) g_fp[i].pend_valid[la] = 0;
}
static void gemm_multi_next(const fp_mat *mats, int nm, const float **xs, int nv, const fp_mat *next, int nnext) {
    if (!g_ioprof) { gemm_multi_next_raw(mats, nm, xs, nv, next, nnext); return; }
    int kind = gr_all(mats, nm) ? 2 : (!fp_all_usable(mats, nm) || nm > 8) ? 3 : rr_all(mats, nm) ? 1 : 0;
    double t0 = now_s();
    gemm_multi_next_raw(mats, nm, xs, nv, next, nnext);
    double dt = now_s() - t0;
    if (kind == 0) { g_t_disk += dt; g_n_disk++; for (int m = 0; m < nm; m++) g_b_disk += (long long)mats[m].W->rows * (long long)(fp_rowbytes(mats[m].W) + (size_t)(mats[m].W->cols / UP_G) * 2); }
    else if (kind == 1) { g_t_ram += dt; g_n_ram++; } else if (kind == 2) { g_t_gpu += dt; g_n_gpu++; } else { g_t_orig += dt; g_n_orig++; }
}
static void prof_reset(void) {
    for (int i = 0; i < FP_MAXT; i++) g_pw_wait[i] = g_pw_comp[i] = 0;
    g_t_disk = g_t_ram = g_t_gpu = g_t_orig = g_t_tab = 0; g_n_disk = g_n_ram = g_n_gpu = g_n_orig = g_b_disk = 0;
    atomic_store(&g_dev_bytes[0], 0); atomic_store(&g_dev_bytes[1], 0);
    atomic_store(&g_qd_sum, 0); atomic_store(&g_qd_n, 0); atomic_store(&g_qd_max, 0);
}
static void prof_print(int made, double dg) {
    if (!g_ioprof || made < 1) return;
    int nt = g_threads < FP_MAXT ? g_threads : FP_MAXT; double w = 0, c = 0, wmax = 0;
    for (int i = 0; i < nt; i++) { w += g_pw_wait[i]; c += g_pw_comp[i]; if (g_pw_wait[i] > wmax) wmax = g_pw_wait[i]; }
    double other = dg - g_t_disk - g_t_ram - g_t_gpu - g_t_orig;
    printf("io-prof per token: wall %.3f s = disk sweeps %.3f s (%lld sweeps, %.2f GB, %.2f GB/s while sweeping) + RAM tier %.3f s + GPU %.3f s + original path %.3f s + other %.3f s\n",
        dg / made, g_t_disk / made, g_n_disk / made, g_b_disk / 1e9 / made, g_t_disk > 0 ? g_b_disk / 1e9 / g_t_disk : 0.0, g_t_ram / made, g_t_gpu / made, g_t_orig / made, other / made);
    printf("io-prof per token, per worker (avg of %d): blocked on reads %.3f s, computing %.3f s, idle/overhead in disk sweeps %.3f s; chunk reads in flight at issue: avg %.1f, max %d (x2 requests: codes + scales); io-depth %d\n",
        nt, w / nt / made, c / nt / made, (g_t_disk - (w + c) / nt) / made, atomic_load(&g_qd_n) ? (double)atomic_load(&g_qd_sum) / atomic_load(&g_qd_n) : 0.0, atomic_load(&g_qd_max), g_iodepth);
    { double b0 = (double)atomic_load(&g_dev_bytes[0]), b1 = (double)atomic_load(&g_dev_bytes[1]);
      if (g_t_tab > 0) printf("io-prof per token: DTC table builds %.3f s (counted inside the sweeps above)\n", g_t_tab / made);
      if (b1 > 0) printf("io-prof per token: main copy %.2f GB, mirror %.2f GB (%.0f%% on the mirror)\n", b0 / 1e9 / made, b1 / 1e9 / made, 100.0 * b1 / (b0 + b1)); }
    fflush(stdout);
}
static void gemm_multi(const fp_mat *mats, int nm, const float **xs, int nv) { gemm_multi_next(mats, nm, xs, nv, NULL, 0); }static void gemm(const wmat *W, const float **xs, float **ys, int nv) {
    fp_mat m = { W, ys };
    gemm_multi(&m, 1, xs, nv);
}

/* ================= model loading ================= */
static float *load_norm(model *M, const char *name, char *why, size_t wl) {
    const st_tensor *st = st_find(&M->ck, name);
    if (!st || st->count != HID) { snprintf(why, wl, "norm %s missing or wrong size", name); return NULL; }
    uint16_t *raw = (uint16_t *)malloc(HID * sizeof(uint16_t));
    if (pread(M->ck.fds[st->fd], raw, HID * sizeof(uint16_t), (off_t)st->off) != (ssize_t)(HID * sizeof(uint16_t))) {
        snprintf(why, wl, "norm %s read failed", name); free(raw); return NULL;
    }
    float *g = (float *)malloc(HID * sizeof(float));
    for (int i = 0; i < HID; i++) g[i] = bf2f(raw[i]);
    free(raw);
    return g;
}
static void model_close(model *M);
static int model_load(model *M, const char *ckpt_dir, const char *pack_path, char *why, size_t wl) {
    memset(M, 0, sizeof *M);
    M->qk_scale = (float)(QK_FACTOR / sqrt((double)HDIM));
    M->threads = 4;
    /* Error-path cleanup (Crew S verification, 2026-12-10): every failure
     * after the checkpoint index is open releases the partial model through
     * model_close, which is written to be safe on a zeroed, partly loaded
     * model. have_pack is set as soon as the pack table exists so the
     * deep-check and descriptor failures are covered too. */
    if (ckpt_open(&M->ck, ckpt_dir, why, wl)) { model_close(M); return -1; }
    if (pack_path) {
        if (up_open(&M->pk, pack_path, why, wl)) { model_close(M); return -1; }
        M->have_pack = 1;
        if (up_deep_check(&M->pk, why, wl)) { model_close(M); return -1; } /* admission (Crew G audit, 2026-12-10): payload admitted before the engine reads it */
        M->pkfd = open(pack_path, O_RDONLY);
        if (M->pkfd < 0) { snprintf(why, wl, "cannot open pack %s", pack_path); model_close(M); return -1; }
    }
    char nm[160];
    M->n_in = (float *)malloc((size_t)LAYERS * HID * sizeof(float));
    M->n_pa = (float *)malloc((size_t)LAYERS * HID * sizeof(float));
    M->n_pf = (float *)malloc((size_t)LAYERS * HID * sizeof(float));
    M->n_pff = (float *)malloc((size_t)LAYERS * HID * sizeof(float));
    float *tmp;
    for (int L = 0; L < LAYERS; L++) {
        snprintf(nm, sizeof nm, "model.language_model.layers.%d.input_layernorm.weight", L);
        if (!(tmp = load_norm(M, nm, why, wl))) { model_close(M); return -1; } memcpy(M->n_in + (size_t)L * HID, tmp, HID * sizeof(float)); free(tmp);
        snprintf(nm, sizeof nm, "model.language_model.layers.%d.post_attention_layernorm.weight", L);
        if (!(tmp = load_norm(M, nm, why, wl))) { model_close(M); return -1; } memcpy(M->n_pa + (size_t)L * HID, tmp, HID * sizeof(float)); free(tmp);
        snprintf(nm, sizeof nm, "model.language_model.layers.%d.pre_feedforward_layernorm.weight", L);
        if (!(tmp = load_norm(M, nm, why, wl))) { model_close(M); return -1; } memcpy(M->n_pf + (size_t)L * HID, tmp, HID * sizeof(float)); free(tmp);
        snprintf(nm, sizeof nm, "model.language_model.layers.%d.post_feedforward_layernorm.weight", L);
        if (!(tmp = load_norm(M, nm, why, wl))) { model_close(M); return -1; } memcpy(M->n_pff + (size_t)L * HID, tmp, HID * sizeof(float)); free(tmp);
    }
    M->n_final = load_norm(M, "model.language_model.norm.weight", why, wl);
    if (!M->n_final) { model_close(M); return -1; }
    return 0;
}
/* exit-path cleanup (code review 2026-12-10): release a loaded model's heap
 * state - the checkpoint index and its shard descriptors, the admitted pack
 * table and its descriptor, and the norm arrays. Called at process exit
 * paths only; inference behavior is unchanged. */
static void model_close(model *M) {
    free(M->ck.t);
    for (int i = 0; i < M->ck.nfd; i++) close(M->ck.fds[i]);
    if (M->have_pack) { free(M->pk.t); if (M->pkfd > 0) close(M->pkfd); }
    free(M->n_in); free(M->n_pa); free(M->n_pf); free(M->n_pff); free(M->n_final);
}

/* per-layer weight handles, resolved once */
typedef struct { wmat q, k, v, o, gate, mg, mu, md; } layer_w;
static int layer_open(model *M, int L, layer_w *W, char *why, size_t wl) {
    char nm[160]; const char *pre = "model.language_model.layers.";
    snprintf(nm, sizeof nm, "%s%d.self_attn.q_proj.weight", pre, L);    if (wmat_open(M, &W->q, nm, QDIM, HID, why, wl)) return -1;
    snprintf(nm, sizeof nm, "%s%d.self_attn.k_proj.weight", pre, L);    if (wmat_open(M, &W->k, nm, KVDIM, HID, why, wl)) return -1;
    snprintf(nm, sizeof nm, "%s%d.self_attn.v_proj.weight", pre, L);    if (wmat_open(M, &W->v, nm, KVDIM, HID, why, wl)) return -1;
    snprintf(nm, sizeof nm, "%s%d.self_attn.o_proj.weight", pre, L);    if (wmat_open(M, &W->o, nm, HID, QDIM, why, wl)) return -1;
    snprintf(nm, sizeof nm, "%s%d.self_attn.gate_proj.weight", pre, L); if (wmat_open(M, &W->gate, nm, QDIM, HID, why, wl)) return -1;
    snprintf(nm, sizeof nm, "%s%d.mlp.gate_proj.weight", pre, L);       if (wmat_open(M, &W->mg, nm, INTER, HID, why, wl)) return -1;
    snprintf(nm, sizeof nm, "%s%d.mlp.up_proj.weight", pre, L);         if (wmat_open(M, &W->mu, nm, INTER, HID, why, wl)) return -1;
    snprintf(nm, sizeof nm, "%s%d.mlp.down_proj.weight", pre, L);       if (wmat_open(M, &W->md, nm, HID, INTER, why, wl)) return -1;
    return 0;
}

/* Copy one pack tensor to the GPU (U8 only). 0 = resident. */
static size_t gr_need(const up_tensor *ut) { return (size_t)ut->rows * ut->cols + (size_t)ut->rows * (ut->cols / UP_G) * 4; }
static int gr_put(model *M, const char *name) {
    const up_tensor *ut = up_find(&M->pk, name);
    if (!ut || M->pk.bits != 8 || ut->cols % UP_G || g_ngrmap >= GRMAP_MAX) return -1;
    int h = gr_alloc(g_gr, (int)ut->rows, (int)ut->cols);
    if (h < 0) return -1;
    size_t ng = ut->cols / UP_G; int step = (int)(((size_t)32 << 20) / ut->cols); if (step < 1) step = 1;
    uint8_t *cb = (uint8_t *)malloc((size_t)step * ut->cols);
    uint16_t *sb = (uint16_t *)malloc((size_t)step * ng * 2);
    float *sf = (float *)malloc((size_t)step * ng * 4);
    int ok = cb && sb && sf;
    for (int r0 = 0; ok && r0 < (int)ut->rows; r0 += step) {
        int n = (int)ut->rows - r0 < step ? (int)ut->rows - r0 : step;
        size_t cl = (size_t)n * ut->cols, sl = (size_t)n * ng * 2;
        if (pread(M->pkfd, cb, cl, (off_t)(ut->coff + (uint64_t)r0 * ut->cols)) != (ssize_t)cl ||
            pread(M->pkfd, sb, sl, (off_t)(ut->soff + (uint64_t)r0 * ng * 2)) != (ssize_t)sl) { ok = 0; break; }
        for (size_t i = 0; i < (size_t)n * ng; i++) sf[i] = up_h2f(sb[i]);
        if (gr_upload(g_gr, h, r0, n, cb, sf)) ok = 0;
    }
    free(cb); free(sb); free(sf);
    if (!ok) return -2;
    g_grmap_ut[g_ngrmap] = ut; g_grmap_h[g_ngrmap] = h; g_ngrmap++;
    return 0;
}
static const char *const LAYER_MATS[8] = { "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                           "self_attn.gate_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" };
/* Review M3: before the first sweep, run real rows of resident layers through the Lane 1 kernel and compare them,
 * bit for bit (NaN by class), with the table-free CPU Lane 1. Returns the number of differing values, or -1 if there was nothing to check. */
static long gr_dtc_check(model *M) {
    if (!g_gr || g_ngrmap < 1 || M->pk.bits != 8) return -1;
    long bad = 0; int did = 0;
    for (int i = 0; i < g_ngrmap && did < 3; i++) {
        const up_tensor *ut = (const up_tensor *)g_grmap_ut[i];
        int cols = (int)ut->cols, ng = cols / UP_G, nr = 8 < (int)ut->rows ? 8 : (int)ut->rows, nv = 2;
        if (!u8f_ok(8, cols)) continue;
        uint8_t *cb = (uint8_t *)malloc((size_t)nr * cols); uint16_t *sb = (uint16_t *)malloc((size_t)nr * ng * 2);
        float *x[2], *y[2];
        x[0] = (float *)malloc((size_t)cols * 4); x[1] = (float *)malloc((size_t)cols * 4);
        y[0] = (float *)malloc((size_t)ut->rows * 4); y[1] = (float *)malloc((size_t)ut->rows * 4);
        if (!cb || !sb || !x[0] || !x[1] || !y[0] || !y[1]) { free(cb); free(sb); free(x[0]); free(x[1]); free(y[0]); free(y[1]); return -1; }
        uint32_t s = 0x9E3779B9u + (uint32_t)i;
        for (int v = 0; v < nv; v++) for (int k = 0; k < cols; k++) { s = s * 1664525u + 1013904223u; x[v][k] = ((int)(s >> 8) - (1 << 23)) / (float)(1 << 22); }
        int ok = pread(M->pkfd, cb, (size_t)nr * cols, (off_t)ut->coff) == (ssize_t)((size_t)nr * cols) &&
                 pread(M->pkfd, sb, (size_t)nr * ng * 2, (off_t)ut->soff) == (ssize_t)((size_t)nr * ng * 2) &&
                 gr_gemv(g_gr, g_grmap_h[i], (const float *const *)x, nv, y) == 0;
        if (!ok) { bad += 1; }
        else for (int r = 0; r < nr; r++) {
            float o[2];
            u8f_dot(g_avx2, cb + (size_t)r * cols, sb + (size_t)r * ng, cols, (const float *const *)x, nv, o);
            for (int v = 0; v < nv; v++) { if (memcmp(&y[v][r], &o[v], 4) && !(y[v][r] != y[v][r] && o[v] != o[v])) bad++; }
        }
        free(cb); free(sb); free(x[0]); free(x[1]); free(y[0]); free(y[1]); did++;
    }
    return did ? bad : -1;
}
/* lm_head first (the biggest single matrix, read every token), then whole
 * layers from the last one down, while they fit. */
static void gr_setup(model *M) {
    if (!g_gpu) { printf("gpu: off (--no-gpu); every matrix on the C path\n"); return; }
    if (!M->have_pack || M->pk.bits != 8) { printf("gpu: not used (the resident lane takes U8 packs only)\n"); return; }
    char why[480]; double t0 = now_s();
    if (gr_open(&g_gr, why, sizeof why)) { g_gr = NULL; printf("gpu: not used (%s); every matrix on the C path\n", why); return; }
    size_t fr = gr_free_bytes(g_gr), keep = (size_t)448 << 20;
    size_t budget = g_gpu_mb >= 0 ? (size_t)g_gpu_mb << 20 : (fr > keep ? fr - keep : 0);
    size_t used = 0; int lm = 0, layers = 0, first = LAYERS;
    const up_tensor *t = up_find(&M->pk, "lm_head.weight");
    if (t && used + gr_need(t) <= budget && gr_put(M, "lm_head.weight") == 0) { used += gr_need(t); lm = 1; }
    char nm[160];
    for (int L = LAYERS - 1; L >= 0; L--) {
        size_t lb = 0; int okL = 1;
        for (int k = 0; k < 8; k++) {
            snprintf(nm, sizeof nm, "model.language_model.layers.%d.%s.weight", L, LAYER_MATS[k]);
            const up_tensor *u = up_find(&M->pk, nm); if (!u) { okL = 0; break; } lb += gr_need(u);
        }
        if (!okL || used + lb > budget) break;
        for (int k = 0; k < 8 && okL; k++) {
            snprintf(nm, sizeof nm, "model.language_model.layers.%d.%s.weight", L, LAYER_MATS[k]);
            if (gr_put(M, nm)) okL = 0;
        }
        if (!okL) break;              /* a part-resident layer is still correct: its sweeps stay on the C path */
        used += lb; layers++; first = L;
    }
    printf("gpu: %s, %.2f GB of weights resident (lm_head %s, %d whole layers%s%d-%d), %.1f s to load; %.2f GB VRAM was free\n",
           gr_device(g_gr), used / 1e9, lm ? "yes" : "no", layers, layers ? ", layers " : "", layers ? first : 0,
           layers ? LAYERS - 1 : 0, now_s() - t0, fr / 1e9);
}

#ifdef NQ2_GSTREAM
/* Seven's driver does the placement (slots first, then lm_head, then layers from the
 * last one down, 448 MiB headroom) and the start-up self-test. 0 = streaming on. */
static int gs_engine_setup(model *M, const char *pack) {
    char why[480];
    if (!M->have_pack || M->pk.bits != 8) { printf("gpu-stream: CUDA not used (U8 packs only)\n"); return -1; }
    if (gs_setup(&g_gs, &M->pk, pack, g_gs_slots, g_gpu_mb, g_gs_canary, why, sizeof why)) {
        g_gs = NULL; printf("gpu-stream: CUDA not used (%s)\n", why); return -1;
    }
    /* DTC Lane 1 on the stream path: Seven's k_u8dot_h_t / k_u8dot_hv_t repeat the Lane 1 step
     * (part += x * level, rounded separately). Set once per run, before the first sweep, then the
     * self-test checks that lane; a failure is handled like a failed gs_setup. */
    if (g_dtc) {
        if (gs_set_dtc(g_gs, 1) || gs_selftest(g_gs, 0, why, sizeof why)) {
            printf("gpu-stream: CUDA not used (DTC Lane 1 self-test failed: %s)\n", why); g_gs_lane1_failed = 1;
            gs_close(g_gs); g_gs = NULL; return -1;
        }
        printf("gpu-stream: DTC Lane 1 on the GPU (self-test passed)\n");
    }
    printf("gpu-stream: %s\n", gs_describe(g_gs));
    /* --no-readahead: once after a successful setup, before the first sweep. Default is on. */
    if (g_no_readahead) {
        if (gs_set_readahead(g_gs, 0)) printf("gpu-stream: could not turn read-ahead off\n");
        else printf("gpu-stream: read-ahead off\n");
    }
    return 0;
}
/* A sweep on the stream driver; the outputs land in the same ys arrays as on the CPU path. */
static int gs_engine_sweep(const fp_mat *mats, int nm, const float **xs, int nv) {
    gs_mat g[8];
    for (int m = 0; m < nm; m++) {
        const wmat *W = mats[m].W;
        g[m].coff = W->ut->coff; g[m].soff = W->ut->soff; g[m].rows = W->rows; g[m].cols = W->cols;
        g[m].ramc = W->ramc; g[m].rams = W->rams; g[m].ys = mats[m].ys;
    }
    int rc = gs_sweep(g_gs, g, nm, (const float *const *)xs, nv);
    if (rc == 0 || rc == -2) return rc;   /* -2 is not a failure: the sweep does not fit a slot (lm_head when it is not resident) */
    fprintf(stderr, "gpu-stream: CUDA failed on %s (%d); the rest of this run uses the CPU path\n", mats[0].W->name, rc);
    g_gs_dead = 1; return -1;
}
#endif
#ifdef NQ2_GSTREAM_VK
/* Vulkan twin of gs_engine_setup (Seven's glimmer_stream_vk.c): same arguments, same self-test,
 * same fallback. 0 = Vulkan streaming on. */
static int gsv_engine_setup(model *M, const char *pack) {
    char why[480];
    if (!M->have_pack || M->pk.bits != 8) { printf("gpu-stream: Vulkan not used (U8 packs only)\n"); return -1; }
    if (gsv_setup(&g_gsv, &M->pk, pack, g_gs_slots, g_gpu_mb, g_gsv_canary, why, sizeof why)) {
        g_gsv = NULL; printf("gpu-stream: Vulkan not used (%s)\n", why); return -1;
    }
    /* DTC Lane 1 on Vulkan: Seven's integer-arithmetic shader (the product rounded on its own, then the add; 3c458eb).
     * Set once, before the first sweep, then the self-test checks that lane; a failure is handled like a failed gsv_setup. */
    if (g_dtc) {
        if (gsv_set_dtc(g_gsv, 1) || gsv_selftest(g_gsv, 0, why, sizeof why)) {
            printf("gpu-stream: Vulkan not used (DTC Lane 1 self-test failed: %s)\n", why); g_gs_lane1_failed = 1;
            gsv_close(g_gsv); g_gsv = NULL; return -1;
        }
        printf("gpu-stream: DTC Lane 1 on Vulkan (self-test passed)\n");
    }
    printf("gpu-stream: %s\n", gsv_describe(g_gsv));
    if (g_no_readahead) {
        if (gsv_set_readahead(g_gsv, 0)) printf("gpu-stream: could not turn read-ahead off\n");
        else printf("gpu-stream: read-ahead off\n");
    }
    return 0;
}
/* A sweep on the Vulkan driver; returns what gsv_sweep returns (-2: the engine's path takes it). */
static int gsv_engine_sweep(const fp_mat *mats, int nm, const float **xs, int nv) {
    gs_mat g[8];
    for (int m = 0; m < nm; m++) {
        const wmat *W = mats[m].W;
        g[m].coff = W->ut->coff; g[m].soff = W->ut->soff; g[m].rows = W->rows; g[m].cols = W->cols;
        g[m].ramc = W->ramc; g[m].rams = W->rams; g[m].ys = mats[m].ys;
    }
    int rc = gsv_sweep(g_gsv, g, nm, (const float *const *)xs, nv);
    if (rc == -1) { fprintf(stderr, "gpu-stream: Vulkan failed on %s; the rest of this run uses the CPU path\n", mats[0].W->name); g_gs_dead = 1; return -2; }
    return rc;
}
#endif
/* The stream reader's counters after the run (re-syncs should be near zero). */
static void gs_print_stats(void) {
#ifdef NQ2_GSTREAM
    if (g_gs) { char b[512]; gs_reader_stats(g_gs, b, sizeof b); printf("gpu-stream reader: %s\n", b); }
#endif
}
/* The RAM tier: whole layers just below the GPU's, while they fit the budget. */
static void rr_setup(model *M) {
    if (!M->have_pack || g_ram_mb == 0 || !g_fused) { printf("ram tier: off\n"); return; }
    long long avail = -1;
#ifdef _WIN32
    MEMORYSTATUSEX ms; ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) avail = (long long)ms.ullAvailPhys;
#endif
    /* margin: 384 MB, plus the CPU read buffers (threads x 4 slots x chunk; 16 MB chunks make them about 0.55 GB) */
    const int fpt = g_threads < FP_MAXT ? g_threads : FP_MAXT;
    const long long fpbuf = (long long)fpt * FP_SLOTS * (long long)(FP_CBYTES + FP_SBYTES);
    const long long floor_b = 1536ll << 20, margin = (384ll << 20) + fpbuf;
    long long budget = g_ram_mb > 0 ? g_ram_mb << 20 : (avail > floor_b + margin ? avail - floor_b - margin : 0);
    if (g_ram_mb > 0 && avail >= 0 && avail - budget < floor_b + fpbuf) budget = avail > floor_b + fpbuf ? avail - floor_b - fpbuf : 0;   /* the CPU read buffers are allocated later; keep the floor with them */
    double t0 = now_s(); long long used = 0; int layers = 0, first = -1, last = -1;
    char nm[160];
    for (int L = LAYERS - 1; L >= 0 && g_nrrmap + 8 <= GRMAP_MAX; L--) {
        const up_tensor *u[8]; long long lb = 0; int ok = 1, on_gpu = 0;
        for (int k = 0; k < 8; k++) {
            snprintf(nm, sizeof nm, "model.language_model.layers.%d.%s.weight", L, LAYER_MATS[k]);
            u[k] = up_find(&M->pk, nm); if (!u[k] || u[k]->cols % UP_G) { ok = 0; break; }
            if (gr_handle_of(u[k]) >= 0) on_gpu = 1;
            lb += (long long)u[k]->rows * (u[k]->cols / UP_G) * (long long)(up_gbytes(M->pk.bits) + 2);
        }
        if (!ok) break;
        if (on_gpu) continue;
        if (used + lb > budget) break;
        for (int k = 0; k < 8 && ok; k++) {
            size_t ng = u[k]->cols / UP_G, cl = (size_t)u[k]->rows * ng * up_gbytes(M->pk.bits), sl = (size_t)u[k]->rows * ng * 2;
            uint8_t *c = (uint8_t *)malloc(cl); uint16_t *s = (uint16_t *)malloc(sl);
            if (!c || !s || pread(M->pkfd, c, cl, (off_t)u[k]->coff) != (ssize_t)cl || pread(M->pkfd, s, sl, (off_t)u[k]->soff) != (ssize_t)sl) {
                free(c); free(s); ok = 0; break;
            }
            g_rrmap_ut[g_nrrmap] = u[k]; g_rrmap_c[g_nrrmap] = c; g_rrmap_s[g_nrrmap] = s; g_nrrmap++;
        }
        if (!ok) { fprintf(stderr, "ram tier: could not read layer %d; stopping there\n", L); break; }
        used += lb; layers++; if (last < 0) last = L; first = L;
    }
    printf("ram tier: %.2f GB of weights in system RAM (%d whole layers%s%d-%d), %.1f s to load; %.2f GB RAM was free, floor 1.50 GB\n",
           used / 1e9, layers, layers ? ", layers " : "", layers ? first : 0, layers ? last : 0, now_s() - t0, avail / 1e9);
}

/* ================= prompt state ================= */
#define MAXPOS 4096
typedef struct {
    int ids[MAXPOS]; int n;         /* sequence so far */
    int t0, t1;                     /* positions to process in this pass */
    float *x;      /* cap x HID residual stream */
    float *h;      /* cap x HID scratch (normed / branch output) */
    float *h2;     /* cap x HID scratch */
    float *q;      /* cap x QDIM */
    float *attn;   /* cap x QDIM */
    float *gt;     /* cap x QDIM gate logits */
    float *kt, *vt;/* cap x KVDIM projection outputs (pre-cache) */
    float *g8, *u8;/* cap x INTER */
    float *kc[LAYERS], *vc[LAYERS]; /* cap x KVDIM */
    float *logits; /* VOCAB */
    int cap;
} prompt_t;

static void prompt_alloc(prompt_t *P, int cap) {
    memset(P, 0, sizeof *P);
    P->cap = cap;
    P->x = (float *)malloc((size_t)cap * HID * sizeof(float));
    P->h = (float *)malloc((size_t)cap * HID * sizeof(float));
    P->h2 = (float *)malloc((size_t)cap * HID * sizeof(float));
    P->q = (float *)malloc((size_t)cap * QDIM * sizeof(float));
    P->attn = (float *)malloc((size_t)cap * QDIM * sizeof(float));
    P->gt = (float *)malloc((size_t)cap * QDIM * sizeof(float));
    P->kt = (float *)malloc((size_t)cap * KVDIM * sizeof(float));
    P->vt = (float *)malloc((size_t)cap * KVDIM * sizeof(float));
    P->g8 = (float *)malloc((size_t)cap * INTER * sizeof(float));
    P->u8 = (float *)malloc((size_t)cap * INTER * sizeof(float));
    for (int L = 0; L < LAYERS; L++) {
        P->kc[L] = (float *)malloc((size_t)cap * KVDIM * sizeof(float));
        P->vc[L] = (float *)malloc((size_t)cap * KVDIM * sizeof(float));
    }
    P->logits = (float *)malloc(VOCAB * sizeof(float));
}
static void prompt_free(prompt_t *P) {
    free(P->x); free(P->h); free(P->h2); free(P->q); free(P->attn); free(P->gt);
    free(P->kt); free(P->vt); free(P->g8); free(P->u8); free(P->logits);
    for (int L = 0; L < LAYERS; L++) { free(P->kc[L]); free(P->vc[L]); }
}

/* ================= forward ================= */
/* Process positions [t0,t1) of every prompt through all layers, sharing
 * each weight sweep across all prompts/positions. Embeddings for those
 * positions must already be in x (see embed_positions). On exit, logits
 * are computed for each prompt's last processed position (t1-1). */
static wmat g_embed, g_lmhead;
static int g_upto = LAYERS;          /* debug: stop after this many layers */
static int g_debug = 0;              /* debug: per-layer instrumentation */
static double g_dbg_ent = 0, g_dbg_maxw = 0; static int g_dbg_cnt = 0;
static double g_dbg_srange = 0, g_dbg_argmax = 0, g_dbg_kdiv = -1, g_dbg_hdiv = -1;
static int g_lens = 0;
static double vec_rms(const float *x, int n) { double s = 0; for (int i = 0; i < n; i++) s += (double)x[i] * x[i]; return sqrt(s / n); }
static int forward_pass(model *M, prompt_t *ps, int np, char *why, size_t wl) {
    /* collect (input,output) vector pairs across prompts for a gemm */
    int maxv = 0;
    for (int p = 0; p < np; p++) maxv += ps[p].t1 - ps[p].t0;
    const float **xs = (const float **)malloc((size_t)maxv * sizeof(float *));
    float **ys = (float **)malloc((size_t)maxv * sizeof(float *));
    float **ysb = (float **)malloc((size_t)3 * (maxv ? maxv : 1) * sizeof(float *));
    float **ys2 = ysb, **ys3 = ysb + maxv, **ys4 = ysb + 2 * (size_t)maxv;
    float *scores = (float *)malloc(MAXPOS * sizeof(float));
    char nm[160];
    (void)nm;
    for (int L = 0; L < LAYERS && L < g_upto; L++) {
        layer_w W;
        if (layer_open(M, L, &W, why, wl)) { free(xs); free(ys); free(ysb); free(scores); return -1; }
        /* the next layer's handles, so each sweep can name the one after it */
        layer_w Wn; int have_next = L + 1 < LAYERS && L + 1 < g_upto;
        if (have_next && layer_open(M, L + 1, &Wn, why, wl)) { free(xs); free(ys); free(ysb); free(scores); return -1; }
        if (g_debug) { g_dbg_ent = 0; g_dbg_maxw = 0; g_dbg_cnt = 0; g_dbg_srange = 0; g_dbg_argmax = 0; g_dbg_kdiv = -1; g_dbg_hdiv = -1; }
        int sliding = (L % 4) != 3;
        double theta = sliding ? ROPE_THETA : 0.0;
        /* phase 1: input norm */
        for (int p = 0; p < np; p++)
            for (int t = ps[p].t0; t < ps[p].t1; t++)
                rmsnorm_c(ps[p].x + (size_t)t * HID, M->n_in + (size_t)L * HID, ps[p].h + (size_t)t * HID, HID, EPS_PRE);
        /* phase 2: q/k/v/gate projections, one weight sweep for all
         * (q, k, v and the attention gate share the normed input, so they
         * are swept together; with --gate raw the gate reads x instead) */
        int nv = 0;
        for (int p = 0; p < np; p++)
            for (int t = ps[p].t0; t < ps[p].t1; t++) {
                xs[nv] = ps[p].h + (size_t)t * HID;
                ys[nv] = ps[p].q + (size_t)t * QDIM; ys2[nv] = ps[p].kt + (size_t)t * KVDIM;
                ys3[nv] = ps[p].vt + (size_t)t * KVDIM; ys4[nv] = ps[p].gt + (size_t)t * QDIM;
                nv++;
            }
        if (!M->gate_raw) {
            fp_mat mm[4] = { { &W.q, ys }, { &W.k, ys2 }, { &W.v, ys3 }, { &W.gate, ys4 } };
            fp_mat hB[1] = { { &W.o, NULL } };
            gemm_multi_next(mm, 4, xs, nv, hB, 1);
        } else {
            fp_mat mm[3] = { { &W.q, ys }, { &W.k, ys2 }, { &W.v, ys3 } };
            gemm_multi(mm, 3, xs, nv);
            nv = 0;
            for (int p = 0; p < np; p++)
                for (int t = ps[p].t0; t < ps[p].t1; t++) { xs[nv] = ps[p].x + (size_t)t * HID; ys[nv] = ps[p].gt + (size_t)t * QDIM; nv++; }
            gemm(&W.gate, xs, ys, nv);
        }
        if (g_debug && np >= 1) {
            prompt_t *P = &ps[0];
            int lt = P->t1 - 1;
            const float *hA = P->h + (size_t)lt * HID, *hB = P->h;
            const float *kA = P->kt + (size_t)lt * KVDIM, *kB = P->kt;
            double dh = 0, nh = 0, dk = 0, nk = 0;
            for (int i = 0; i < HID; i++) { double d = hA[i] - hB[i]; dh += d * d; nh += (double)hA[i] * hA[i]; }
            for (int i = 0; i < KVDIM; i++) { double d = kA[i] - kB[i]; dk += d * d; nk += (double)kA[i] * kA[i]; }
            g_dbg_hdiv = sqrt(dh / nh); g_dbg_kdiv = sqrt(dk / nk);
        }
        /* phase 3: RoPE, cache, attention, gate */
        if (g_debug && (L == 1 || L == 2)) {
            prompt_t *P = &ps[0];
            int lt = P->t1 - 1;
            const float *qq = P->q + (size_t)lt * QDIM;
            printf("  [L%d pre-RoPE] ||q_last|| %.3f; per-head ||q_h||:", L, vec_rms(qq, QDIM) * sqrt((double)QDIM));
            for (int hd = 0; hd < NHEAD; hd += 8) printf(" %.2f", vec_rms(qq + hd * HDIM, HDIM) * sqrt((double)HDIM));
            printf("\n  [L%d pre-RoPE] ||k_j|| j=0..%d:", L, lt);
            for (int j = 0; j <= lt; j++) printf(" %.2f", vec_rms(P->kt + (size_t)j * KVDIM, KVDIM) * sqrt((double)KVDIM));
            printf("\n");
        }
        for (int p = 0; p < np; p++) {
            prompt_t *P = &ps[p];
            for (int t = P->t0; t < P->t1; t++) {
                float *q = P->q + (size_t)t * QDIM;
                float *k = P->kt + (size_t)t * KVDIM;
                if (theta > 0) {
                    for (int hd = 0; hd < NHEAD; hd++) {
                        float *v = q + hd * HDIM;
                        for (int i = 0; i < HDIM / 2; i++) {
                            double ang = t * pow(theta, -2.0 * i / HDIM);
                            float c = (float)cos(ang), s = (float)sin(ang);
                            if (M->rope_interleaved) {
                                float a = v[2 * i], b = v[2 * i + 1];
                                v[2 * i] = a * c - b * s; v[2 * i + 1] = a * s + b * c;
                            } else {
                                float a = v[i], b = v[i + HDIM / 2];
                                v[i] = a * c - b * s; v[i + HDIM / 2] = b * c + a * s;
                            }
                        }
                    }
                    for (int hd = 0; hd < NKV; hd++) {
                        float *v = k + hd * HDIM;
                        for (int i = 0; i < HDIM / 2; i++) {
                            double ang = t * pow(theta, -2.0 * i / HDIM);
                            float c = (float)cos(ang), s = (float)sin(ang);
                            if (M->rope_interleaved) {
                                float a = v[2 * i], b = v[2 * i + 1];
                                v[2 * i] = a * c - b * s; v[2 * i + 1] = a * s + b * c;
                            } else {
                                float a = v[i], b = v[i + HDIM / 2];
                                v[i] = a * c - b * s; v[i + HDIM / 2] = b * c + a * s;
                            }
                        }
                    }
                }
                /* scaleless per-head RMSNorm on Q and K (no gain tensors
                 * exist for it in the checkpoint; reference arch detail),
                 * then scores use qk_scale_factor/sqrt(head_dim) as before.
                 * RoPE is orthogonal within a head, so norm order is free. */
                for (int hd = 0; hd < NHEAD; hd++) {
                    float *v = q + hd * HDIM; double ss = 0;
                    for (int i = 0; i < HDIM; i++) ss += (double)v[i] * v[i];
                    float inv = (float)(1.0 / sqrt(ss / HDIM + 1e-5));
                    for (int i = 0; i < HDIM; i++) v[i] *= inv;
                }
                for (int hd = 0; hd < NKV; hd++) {
                    float *v = k + hd * HDIM; double ss = 0;
                    for (int i = 0; i < HDIM; i++) ss += (double)v[i] * v[i];
                    float inv = (float)(1.0 / sqrt(ss / HDIM + 1e-5));
                    for (int i = 0; i < HDIM; i++) v[i] *= inv;
                }
                memcpy(P->kc[L] + (size_t)t * KVDIM, k, KVDIM * sizeof(float));
                memcpy(P->vc[L] + (size_t)t * KVDIM, P->vt + (size_t)t * KVDIM, KVDIM * sizeof(float));
                /* attention for this position */
                float *out = P->attn + (size_t)t * QDIM;
                const float *gtv = P->gt + (size_t)t * QDIM;
                int j0 = sliding ? (t - (WINDOW - 1) > 0 ? t - (WINDOW - 1) : 0) : 0;
                for (int hd = 0; hd < NHEAD; hd++) {
                    int kvh = hd / (NHEAD / NKV);
                    const float *qh = q + hd * HDIM;
                    float mx = -1e30f;
                    for (int j = j0; j <= t; j++) {
                        float s = M->qk_scale * dot4(qh, P->kc[L] + (size_t)j * KVDIM + kvh * HDIM, HDIM);
                        scores[j] = s; if (s > mx) mx = s;
                    }
                    double sum = 0;
                    for (int j = j0; j <= t; j++) { scores[j] = expf(scores[j] - mx); sum += scores[j]; }
                    float *oh = out + hd * HDIM;
                    memset(oh, 0, HDIM * sizeof(float));
                    for (int j = j0; j <= t; j++) {
                        float w = (float)(scores[j] / sum);
                        const float *vv = P->vc[L] + (size_t)j * KVDIM + kvh * HDIM;
                        for (int i = 0; i < HDIM; i++) oh[i] += w * vv[i];
                    }
                    if (g_debug && p == 0 && t == P->t1 - 1) {
                        double ent = 0; float mw = 0; int am = -1;
                        float smn = 1e30f, smx = -1e30f;
                        for (int j = j0; j <= t; j++) {
                            /* scores[j] here is exp(s-mx); recover range from weights instead */
                            double w = scores[j] / sum; if (w > 1e-12) ent -= w * log(w);
                            if ((float)w > mw) { mw = (float)w; am = j; }
                        }
                        /* score range: recompute raw scores for this head */
                        for (int j = j0; j <= t; j++) { float s = M->qk_scale * dot4(qh, P->kc[L] + (size_t)j * KVDIM + kvh * HDIM, HDIM); if (s < smn) smn = s; if (s > smx) smx = s; }
                        if ((L == 1 || L == 2) && (hd == 0 || hd == 16)) {
                            printf("  [L%d head %d kv%d] raw scores:", L, hd, kvh);
                            for (int j = j0; j <= t; j++) printf(" %.3f", M->qk_scale * dot4(qh, P->kc[L] + (size_t)j * KVDIM + kvh * HDIM, HDIM));
                            printf("  (||q_h|| %.2f)\n", vec_rms(qh, HDIM) * sqrt((double)HDIM));
                        }
                        g_dbg_ent += ent; g_dbg_maxw += mw; g_dbg_cnt++;
                        g_dbg_srange += (smx - smn); g_dbg_argmax += am;
                    }
                    for (int i = 0; i < HDIM; i++) oh[i] *= sigmoid(gtv[hd * HDIM + i]);
                }
            }
        }
        /* phase 4: o_proj, post-attn norm, residual add */
        nv = 0;
        for (int p = 0; p < np; p++)
            for (int t = ps[p].t0; t < ps[p].t1; t++) { xs[nv] = ps[p].attn + (size_t)t * QDIM; ys[nv] = ps[p].h + (size_t)t * HID; nv++; }
        { fp_mat oo[1] = { { &W.o, ys } }; fp_mat hC[2] = { { &W.mg, NULL }, { &W.mu, NULL } }; gemm_multi_next(oo, 1, xs, nv, hC, 2); }
        for (int p = 0; p < np; p++)
            for (int t = ps[p].t0; t < ps[p].t1; t++) {
                float *x = ps[p].x + (size_t)t * HID;
                rmsnorm_c(ps[p].h + (size_t)t * HID, M->n_pa + (size_t)L * HID, ps[p].h2 + (size_t)t * HID, HID, EPS_POST);
                for (int i = 0; i < HID; i++) x[i] += ps[p].h2[(size_t)t * HID + i];
            }
        /* phase 5: pre-ffn norm, SwiGLU, down, post-ffn norm, residual add */
        for (int p = 0; p < np; p++)
            for (int t = ps[p].t0; t < ps[p].t1; t++)
                rmsnorm_c(ps[p].x + (size_t)t * HID, M->n_pf + (size_t)L * HID, ps[p].h + (size_t)t * HID, HID, EPS_PRE);
        nv = 0;
        for (int p = 0; p < np; p++)
            for (int t = ps[p].t0; t < ps[p].t1; t++) { xs[nv] = ps[p].h + (size_t)t * HID; ys[nv] = ps[p].g8 + (size_t)t * INTER; ys2[nv] = ps[p].u8 + (size_t)t * INTER; nv++; }
        { fp_mat mm[2] = { { &W.mg, ys }, { &W.mu, ys2 } }; fp_mat hD[1] = { { &W.md, NULL } }; gemm_multi_next(mm, 2, xs, nv, hD, 1); }
        for (int p = 0; p < np; p++)
            for (int t = ps[p].t0; t < ps[p].t1; t++) {
                float *g = ps[p].g8 + (size_t)t * INTER, *u = ps[p].u8 + (size_t)t * INTER;
                for (int i = 0; i < INTER; i++) g[i] = silu(g[i]) * u[i];
            }
        nv = 0;
        for (int p = 0; p < np; p++)
            for (int t = ps[p].t0; t < ps[p].t1; t++) { xs[nv] = ps[p].g8 + (size_t)t * INTER; ys[nv] = ps[p].h + (size_t)t * HID; nv++; }
        {
            fp_mat dd[1] = { { &W.md, ys } };
            fp_mat hA[4] = { { NULL, NULL }, { NULL, NULL }, { NULL, NULL }, { NULL, NULL } }; int nh = 0;
            if (have_next && !M->gate_raw) { hA[0].W = &Wn.q; hA[1].W = &Wn.k; hA[2].W = &Wn.v; hA[3].W = &Wn.gate; nh = 4; }
            else if (L == LAYERS - 1 && g_upto >= LAYERS) { hA[0].W = &g_lmhead; nh = 1; }
            gemm_multi_next(dd, 1, xs, nv, nh ? hA : NULL, nh);
        }
        for (int p = 0; p < np; p++)
            for (int t = ps[p].t0; t < ps[p].t1; t++) {
                float *x = ps[p].x + (size_t)t * HID;
                rmsnorm_c(ps[p].h + (size_t)t * HID, M->n_pff + (size_t)L * HID, ps[p].h2 + (size_t)t * HID, HID, EPS_POST);
                for (int i = 0; i < HID; i++) x[i] += ps[p].h2[(size_t)t * HID + i];
            }
        if (g_lens && np >= 2 && (L < 4 || L == 5 || L == 8 || L == 12 || L == 20 || L == 35 || L == 51)) {
            static const int TGT[2] = { 13796, 30827 };   /* " Paris", " Rome" */
            const float *xs2[2]; float *ys2[2];
            for (int p = 0; p < 2; p++) {
                prompt_t *P = &ps[p];
                rmsnorm(P->x + (size_t)(P->t1 - 1) * HID, M->n_final, P->h, HID, EPS_PRE);
                xs2[p] = P->h; ys2[p] = P->logits;
            }
            gemm(&g_lmhead, xs2, ys2, 2);
            for (int p = 0; p < 2; p++) {
                prompt_t *P = &ps[p];
                int best = 0; float bv = -1e30f;
                for (int i = 0; i < VOCAB; i++) { double z = P->logits[i] * OUT_MULT; P->logits[i] = (float)(SOFT_CAP * tanh(z / SOFT_CAP)); if (P->logits[i] > bv) { bv = P->logits[i]; best = i; } }
                float tv = P->logits[TGT[p]]; int rank = 0;
                for (int i = 0; i < VOCAB; i++) if (P->logits[i] > tv) rank++;
                printf("  [lens L%02d prompt %d] top1 %d (%.2f), target %d logit %.2f rank %d\n", L, p, best, bv, TGT[p], tv, rank);
            }
        }
        if (g_debug && np >= 2) {
            prompt_t *A = &ps[0], *B = &ps[1];
            const float *xa = A->x + (size_t)(A->t1 - 1) * HID, *xb = B->x + (size_t)(B->t1 - 1) * HID;
            double dd = 0, na = 0;
            for (int i = 0; i < HID; i++) { double d = xa[i] - xb[i]; dd += d * d; na += (double)xa[i] * xa[i]; }
            printf("  L%02d %s: xRMS A %.4f B %.4f, last-pos reldiv %.5f, attn ent %.3f nats, maxw %.3f, srange %.3f, argmax %.1f, hdiv %.4f, kdiv %.4f\n",
                   L, sliding ? "sliding" : "FULL   ",
                   vec_rms(xa, HID), vec_rms(xb, HID), sqrt(dd / na),
                   g_dbg_cnt ? g_dbg_ent / g_dbg_cnt : -1, g_dbg_cnt ? g_dbg_maxw / g_dbg_cnt : -1,
                   g_dbg_cnt ? g_dbg_srange / g_dbg_cnt : -1, g_dbg_cnt ? g_dbg_argmax / g_dbg_cnt : -1,
                   g_dbg_hdiv, g_dbg_kdiv);
        }
    }
    if (g_upto < LAYERS) { free(xs); free(ys); free(ysb); free(scores); return 0; }
    /* drafted-token check: final norm + lm_head for every position of this
     * pass (each row of lm_head is computed exactly as for one position) */
    if (g_all_logits && np == 1 && g_upto >= LAYERS) {
        prompt_t *P = &ps[0]; int n = P->t1 - P->t0;
        const float *xa[SPEC_MAX + 1]; float *ya[SPEC_MAX + 1];
        for (int i = 0; i < n; i++) {
            int t = P->t0 + i;
            rmsnorm(P->x + (size_t)t * HID, M->n_final, P->h + (size_t)t * HID, HID, EPS_PRE);
            if (!g_spec_logits[i]) g_spec_logits[i] = (float *)malloc(VOCAB * sizeof(float));
            xa[i] = P->h + (size_t)t * HID; ya[i] = g_spec_logits[i];
        }
        gemm(&g_lmhead, xa, ya, n);
        for (int i = 0; i < n; i++)
            for (int v = 0; v < VOCAB; v++) { double z = ya[i][v] * OUT_MULT; ya[i][v] = (float)(SOFT_CAP * tanh(z / SOFT_CAP)); }
        memcpy(P->logits, ya[n - 1], VOCAB * sizeof(float));
        free(xs); free(ys); free(ysb); free(scores);
        return 0;
    }
    /* final norm + lm_head for each prompt's last processed position */
    for (int p = 0; p < np; p++) {
        prompt_t *P = &ps[p];
        int t = P->t1 - 1;
        rmsnorm(P->x + (size_t)t * HID, M->n_final, P->h, HID, EPS_PRE);
        const float *xs1[1] = { P->h };
        float *ys1[1] = { P->logits };
        gemm(&g_lmhead, xs1, ys1, 1);
        for (int i = 0; i < VOCAB; i++) {
            double z = P->logits[i] * OUT_MULT;
            P->logits[i] = (float)(SOFT_CAP * tanh(z / SOFT_CAP));
        }
    }
    free(xs); free(ys); free(ysb); free(scores);
    return 0;
}

static float g_embed_scale = 1.0f;
static int g_embed_norm = 1;   /* reference arch: scaleless RMSNorm on embeddings */
static void embed_positions(prompt_t *P, int t0, int t1) {
    static wcache C; static int ready = 0;
    if (!ready) { wcache_init(&C); ready = 1; }
    for (int t = t0; t < t1; t++) {
        float *x = P->x + (size_t)t * HID;
        wmat_row(&C, &g_embed, P->ids[t], x);
        if (g_embed_norm) {
            double ss = 0;
            for (int i = 0; i < HID; i++) ss += (double)x[i] * x[i];
            float inv = (float)(1.0 / sqrt(ss / HID + 1e-5));
            for (int i = 0; i < HID; i++) x[i] *= inv;
        }
        if (g_embed_scale != 1.0f)
            for (int i = 0; i < HID; i++) x[i] *= g_embed_scale;
    }
}

/* ================= keeping the KV cache between turns =================
 * A chat grows by appending turns, so the start of each new prompt is the
 * whole previous conversation. --kv FILE saves the attention keys and values
 * after a run and, on the next run, reuses them for the longest shared start
 * of the token ids, so only the new tokens are prefilled. A key or value at
 * position j depends only on tokens 0..j, and every position is computed the
 * same way whether it is prefilled alone or with others, so the result is
 * bit-identical to prefilling everything again. The file records the pack
 * generation and bit width and a checksum; any mismatch means a full prefill.
 * Layout: "NTSEKV3\0", u64 generation, u64 math fingerprint (kv_math_fp), i32 bits, n, layers, kv width,
 * i32 ids[n], then per layer fp32 keys[n][kv width] and values[n][kv width],
 * then u64 FNV-1a of everything before it. Written to FILE.tmp, then renamed. */
#define kv_fnv ntse_fnv64   /* the shared checksum (ntse_prefix.h) */
/* The math the keys and values were computed under: --qk-scale, --rope, --gate,
 * --embed-scale, --no-fused, and every norm gain read from the checkpoint. Saved in
 * the KV header (since NTSEKV3/NTSEKV4); a file made under other math is not reused. */
static uint64_t kv_math_fp(const model *M) {
    uint64_t h = kv_fnv(1469598103934665603ull, "glimmer-kv-math-2", 17);
    /* Lane 1 (DTC) and the fused sequence write different K/V bits, so the lane in use is part of the math */
    int32_t sw[4] = { M->rope_interleaved, M->gate_raw, g_fused, g_fused && g_dtc };
    h = kv_fnv(h, &M->qk_scale, sizeof M->qk_scale); h = kv_fnv(h, &g_embed_scale, sizeof g_embed_scale); h = kv_fnv(h, sw, sizeof sw);
    const size_t nl = (size_t)LAYERS * HID * sizeof(float);
    h = kv_fnv(h, M->n_in, nl); h = kv_fnv(h, M->n_pa, nl); h = kv_fnv(h, M->n_pf, nl); h = kv_fnv(h, M->n_pff, nl);
    return kv_fnv(h, M->n_final, HID * sizeof(float));
}
static int kv_save(const char *path, const model *M, const prompt_t *P) {
    ntse_state_writer w; if (ntse_state_begin(&w, path)) return -1;
    uint64_t gen = M->have_pack ? M->pk.gen : 0, fp = kv_math_fp(M);
    int32_t hdr[4] = { M->have_pack ? M->pk.bits : 16, P->n, LAYERS, KVDIM };
    const char magic[8] = "NTSEKV3";
    ntse_state_put(&w, magic, 8); ntse_state_put(&w, &gen, 8); ntse_state_put(&w, &fp, 8); ntse_state_put(&w, hdr, sizeof hdr);
    ntse_state_put(&w, P->ids, (size_t)P->n * sizeof(int32_t));
    for (int L = 0; L < LAYERS; L++) { ntse_state_put(&w, P->kc[L], (size_t)P->n * KVDIM * sizeof(float)); ntse_state_put(&w, P->vc[L], (size_t)P->n * KVDIM * sizeof(float)); }
    return ntse_state_finish(&w);   /* checksum, then FILE.tmp renamed over FILE */
}
/* Returns how many leading positions of P can reuse saved keys and values
 * (0 if the file is missing, damaged or from another pack), loaded into P. */
static int kv_load(const char *path, const model *M, prompt_t *P) {
    /* Streamed: the header is checked against the file size first, then the ids and one
     * layer's keys or values at a time are read (at most MAXPOS x KVDIM floats, 4 MB),
     * hashed, and the reusable positions copied in. If the checksum at the end does not
     * match, nothing is reused: the copied positions are recomputed by the prefill. */
    FILE *f = fopen(path, "rb"); if (!f) return 0;
    fseek(f, 0, SEEK_END); long long sz = ftello(f); fseek(f, 0, SEEK_SET);
    uint8_t head[40]; int32_t *ids = NULL; uint8_t *lay = NULL; int reuse = 0;
    if (sz < 40 || fread(head, 1, 40, f) != 40) goto done;
    uint64_t gen, fp, h, want = M->have_pack ? M->pk.gen : 0; int32_t hdr[4];
    memcpy(&gen, head + 8, 8); memcpy(&fp, head + 16, 8); memcpy(hdr, head + 24, sizeof hdr);
    int n = hdr[1];
    if (memcmp(head, "NTSEKV3", 8) || gen != want || hdr[0] != (M->have_pack ? M->pk.bits : 16) || hdr[2] != LAYERS || hdr[3] != KVDIM
        || n < 1 || n > MAXPOS) goto done;
    const size_t lb = (size_t)n * KVDIM * 4;
    if ((unsigned long long)sz != 40 + (unsigned long long)n * 4 + (unsigned long long)LAYERS * 2 * lb + 8) goto done;
    if (fp != kv_math_fp(M)) { printf("kv: %s was made under other math settings (qk-scale, rope, gate, embed-scale, fused, dtc, or norm gains); not used\n", path); goto done; }
    ids = (int32_t *)malloc((size_t)n * 4); lay = (uint8_t *)malloc(lb);
    if (!ids || !lay || fread(ids, 4, (size_t)n, f) != (size_t)n) goto done;
    h = kv_fnv(kv_fnv(1469598103934665603ull, head, 40), ids, (size_t)n * 4);
    reuse = ntse_prefix_match(ids, n, P->ids, P->n, NTSE_PREFIX_TRUNCATE);   /* keeps one position to produce logits */
    for (int L = 0; L < LAYERS; L++)
        for (int w = 0; w < 2; w++) {
            if (fread(lay, 1, lb, f) != lb) { reuse = 0; goto done; }
            h = kv_fnv(h, lay, lb);
            memcpy(w ? P->vc[L] : P->kc[L], lay, (size_t)reuse * KVDIM * 4);
        }
    uint64_t want_h;
    if (fread(&want_h, 8, 1, f) != 1 || want_h != h) reuse = 0;
done:
    fclose(f); free(ids); free(lay);
    return reuse;
}
/* ================= sealed-block KV file (opt-in, lossy) =================
 * --kv-seal 8|4 writes the kept keys and values in sealed blocks, after
 * SealKV (Yang, Dao, Netravali, Saha and Balin, arXiv 2612.02036): a block
 * of 16 positions is coded only once all 16 have arrived; each block keeps
 * its own per-channel mean, which is subtracted before coding; the newest
 * positions (the unsealed tail) stay exact. The codes here are plain
 * per-channel scalar codes, not SealKV's trellis codes. The values are
 * widened back to fp32 on load (this engine has no fused dequant-attention:
 * attention over a short chat is a tiny share of a token here). Lossy, so
 * it is off by default; without it the file is the exact NTSEKV1 format. */
#define KVS_B 16
static int kv_save_sealed(const char *path, const model *M, const prompt_t *P, int bits) {
    ntse_state_writer sw; if (ntse_state_begin(&sw, path)) return -1;
    uint64_t gen = M->have_pack ? M->pk.gen : 0, fp = kv_math_fp(M);
    int32_t hdr[5] = { M->have_pack ? M->pk.bits : 16, P->n, LAYERS, KVDIM, bits };
    const char magic[8] = "NTSEKV4";
    int qmax = bits == 4 ? 7 : 127, nb = P->n / KVS_B;
    float mean[KVDIM], sc[KVDIM]; int8_t code[KVS_B * KVDIM];
#define KVW(ptr, sz) ntse_state_put(&sw, (ptr), (sz))
    KVW(magic, 8); KVW(&gen, 8); KVW(&fp, 8); KVW(hdr, sizeof hdr); KVW(P->ids, (size_t)P->n * sizeof(int32_t));
    for (int L = 0; L < LAYERS; L++)
        for (int w = 0; w < 2; w++) {
            const float *src = w ? P->vc[L] : P->kc[L];
            for (int b = 0; b < nb; b++) {
                const float *blk = src + (size_t)b * KVS_B * KVDIM;
                for (int c = 0; c < KVDIM; c++) {
                    double m = 0; for (int t = 0; t < KVS_B; t++) m += blk[t * KVDIM + c];
                    mean[c] = (float)(m / KVS_B);
                    float mx = 0; for (int t = 0; t < KVS_B; t++) { float r = fabsf(blk[t * KVDIM + c] - mean[c]); if (r > mx) mx = r; }
                    sc[c] = mx > 0 ? mx / qmax : 1.0f;
                    for (int t = 0; t < KVS_B; t++) {
                        long q = lrintf((blk[t * KVDIM + c] - mean[c]) / sc[c]);
                        code[t * KVDIM + c] = (int8_t)(q > qmax ? qmax : q < -qmax ? -qmax : q);
                    }
                }
                KVW(mean, sizeof mean); KVW(sc, sizeof sc);
                if (bits == 4) {   /* two codes a byte */
                    uint8_t pk[KVS_B * KVDIM / 2];
                    for (int i = 0; i < KVS_B * KVDIM; i += 2) pk[i / 2] = (uint8_t)((code[i] + 8) | ((code[i + 1] + 8) << 4));
                    KVW(pk, sizeof pk);
                } else KVW(code, sizeof code);
            }
            KVW(src + (size_t)nb * KVS_B * KVDIM, (size_t)(P->n - nb * KVS_B) * KVDIM * sizeof(float));
        }
#undef KVW
    return ntse_state_finish(&sw);
}
static int kv_load_sealed(const char *path, const model *M, prompt_t *P) {
    FILE *f = fopen(path, "rb"); if (!f) return 0;
    fseek(f, 0, SEEK_END); long long sz = ftello(f); fseek(f, 0, SEEK_SET);
    if (sz < 56 || sz > ((long long)1 << 31)) { fclose(f); return 0; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(buf); return 0; }
    fclose(f);
    int reuse = 0; uint64_t gen, fp, h, want = M->have_pack ? M->pk.gen : 0; int32_t hdr[5];
    memcpy(&gen, buf + 8, 8); memcpy(&fp, buf + 16, 8); memcpy(hdr, buf + 24, sizeof hdr);
    int n = hdr[1], bits = hdr[4], nb = n > 0 ? n / KVS_B : 0;
    size_t blkb = (size_t)2 * KVDIM * 4 + (bits == 4 ? KVS_B * KVDIM / 2 : KVS_B * KVDIM);
    size_t per = (size_t)nb * blkb + (size_t)(n - nb * KVS_B) * KVDIM * 4;
    size_t need = 44 + (size_t)(n > 0 ? n : 0) * 4 + (size_t)LAYERS * 2 * per + 8;
    if (memcmp(buf, "NTSEKV4", 8) || gen != want || hdr[0] != (M->have_pack ? M->pk.bits : 16) || hdr[2] != LAYERS || hdr[3] != KVDIM
        || bits != g_kv_seal || n < 1 || n > MAXPOS || (size_t)sz != need || fp != kv_math_fp(M)) goto done;
    memcpy(&h, buf + need - 8, 8);
    if (kv_fnv(1469598103934665603ull, buf, need - 8) != h) goto done;
    const int32_t *ids = (const int32_t *)(buf + 44);
    reuse = ntse_prefix_match(ids, n, P->ids, P->n, NTSE_PREFIX_TRUNCATE);
    const uint8_t *p = buf + 44 + (size_t)n * 4;
    for (int L = 0; L < LAYERS; L++)
        for (int w = 0; w < 2; w++) {
            float *dst = w ? P->vc[L] : P->kc[L];
            float tmpv[KVS_B * KVDIM];
            for (int b = 0; b < nb; b++) {
                const float *mean = (const float *)p, *sc = (const float *)(p + KVDIM * 4);
                const uint8_t *cd = p + 2 * KVDIM * 4;
                for (int i = 0; i < KVS_B * KVDIM; i++) {
                    int q = bits == 4 ? (int)((cd[i / 2] >> ((i & 1) * 4)) & 15) - 8 : (int)(int8_t)cd[i];
                    tmpv[i] = mean[i % KVDIM] + sc[i % KVDIM] * (float)q;
                }
                int t0 = b * KVS_B;
                for (int t = 0; t < KVS_B; t++) if (t0 + t < reuse) memcpy(dst + (size_t)(t0 + t) * KVDIM, tmpv + t * KVDIM, KVDIM * 4);
                p += blkb;
            }
            int tail = n - nb * KVS_B;
            for (int t = 0; t < tail; t++) if (nb * KVS_B + t < reuse) memcpy(dst + (size_t)(nb * KVS_B + t) * KVDIM, p + (size_t)t * KVDIM * 4, KVDIM * 4);
            p += (size_t)tail * KVDIM * 4;
        }
done:
    free(buf);
    return reuse;
}
static int kv_save_any(const char *path, const model *M, const prompt_t *P) {
    return g_kv_seal ? kv_save_sealed(path, M, P, g_kv_seal) : kv_save(path, M, P);
}
/* The exact file first. A sealed (lossy) file is used only when --kv-seal asks for it;
 * otherwise it is refused, with a line saying so, and the prompt is prefilled in full. */
static int kv_load_any(const char *path, const model *M, prompt_t *P) {
    int r = kv_load(path, M, P);
    if (r || g_kv_seal) return r ? r : kv_load_sealed(path, M, P);
    FILE *f = fopen(path, "rb");
    char magic[8] = {0};
    if (f) { if (fread(magic, 1, 8, f) != 8) memset(magic, 0, 8); fclose(f); }
    if (!memcmp(magic, "NTSEKV2", 8) || !memcmp(magic, "NTSEKV4", 8)) printf("kv: %s is a sealed (lossy) file and --kv-seal is off; not used, full prefill\n", path);
    if (!memcmp(magic, "NTSEKV1", 8)) printf("kv: %s predates the math fingerprint (NTSEKV1); not used, full prefill (it is rewritten after this run)\n", path);
    return 0;
}

/* ================= reporting helpers ================= */
static void topk(const float *lg, int k, int *ids, float *vals) {
    for (int i = 0; i < k; i++) { ids[i] = -1; vals[i] = -1e30f; }
    for (int i = 0; i < VOCAB; i++) {
        float v = lg[i];
        if (v > vals[k - 1]) {
            int j = k - 1;
            while (j > 0 && vals[j - 1] < v) { vals[j] = vals[j - 1]; ids[j] = ids[j - 1]; j--; }
            vals[j] = v; ids[j] = i;
        }
    }
}
static int argmax(const float *lg) { int b = 0; for (int i = 1; i < VOCAB; i++) if (lg[i] > lg[b]) b = i; return b; }
static double logit_prob(const float *lg, int id) {
    float mx = lg[argmax(lg)];
    double s = 0;
    for (int i = 0; i < VOCAB; i++) s += exp((double)lg[i] - mx);
    return exp((double)lg[id] - mx) / s;
}

/* ================= driver ================= */
static const char *VAL_PROMPTS[] = {
    "The capital of France is",
    "The first person to walk on the moon was",
    "Water is made of hydrogen and",
    "In a shocking turn of events, the small town of",
    "The mitochondria is known as the powerhouse of the",
};
#define NVAL 5

static gtok TK;
static int g_gen = 0;

static void print_top5(const char *tag, prompt_t *P, const gtok *T) {
    int ids[5]; float vals[5];
    topk(P->logits, 5, ids, vals);
    char buf[256];
    printf("%s top-5:", tag);
    for (int i = 0; i < 5; i++) {
        int one[1] = { ids[i] };
        gtok_decode(T, one, 1, buf, sizeof buf);
        printf("  [%d \"%s\" logit %.3f p %.4f]", ids[i], buf, vals[i], logit_prob(P->logits, ids[i]));
    }
    printf("\n");
}

/* Drafts without a draft model ("prompt lookup"). Glimmer has no MTP heads,
 * so the drafts come from the chat itself: find the latest earlier place
 * where the last token and the token just chosen appear together, and
 * propose the tokens that followed there. All drafts are checked in one
 * weight sweep; a draft is kept only if it is exactly the token greedy
 * decoding picks, so the reply and every kept logit are unchanged. */
static int is_stop(int t) { return t == 200001 || t == 200007 || t == 200008; }
static int spec_draft(const prompt_t *P, int nx, int K, int *d) {
    int n = P->n;
    if (K < 1 || n < 3) return 0;
    int a = P->ids[n - 1];
    for (int i = n - 2; i >= 1; i--)
        if (P->ids[i - 1] == a && P->ids[i] == nx) {
            int c = 0;
            for (int j = i + 1; j < n && c < K; j++) d[c++] = P->ids[j];
            return c;
        }
    return 0;
}
/* --stream: each kept token's text is also printed at once, as "@@tok TEXT" (newline
 * written as \n, backslash as \\), so a caller can show the reply while it grows.
 * It only prints; what is computed, and the final report, are the same either way. */
static int g_stream = 0;
static void stream_piece(const char *tb) {
    fputs("@@tok ", stdout);
    for (const char *p = tb; *p; p++) {
        if (*p == '\n') fputs("\\n", stdout);
        else if (*p == '\r') fputs("\\r", stdout);
        else if (*p == '\\') fputs("\\\\", stdout);
        else fputc(*p, stdout);
    }
    fputc('\n', stdout); fflush(stdout);
}
static void add_text(const gtok *T, int id, char *buf, int *nb, size_t cap) {
    int one[1] = { id }; char tb[64]; gtok_decode(T, one, 1, tb, sizeof tb);
    size_t l = strlen(tb);
    if ((size_t)*nb + l < cap - 1) { memcpy(buf + *nb, tb, l); *nb += (int)l; buf[*nb] = 0; }
    if (g_stream) stream_piece(tb);
}
/* greedy-generate g_gen tokens for a single prompt whose prefill is done;
 * P->n is the current length, logits hold the next-token distribution. */
/* --dump-steps FILE: the next-token distribution after every kept token, in order
 * (VOCAB floats each), so two runs can be compared bit for bit step by step. */
static FILE *g_dump_steps = NULL;
static void dump_step(const float *lg) { if (g_dump_steps) fwrite(lg, sizeof(float), VOCAB, g_dump_steps); }
static void generate(model *M, prompt_t *P, const gtok *T, char *why, size_t wl) {
    char buf[1024]; int nb = 0;
    buf[0] = 0;
    const int n_start = P->n;
    for (int s = 0; s < g_gen;) {
        int nx = argmax(P->logits);
        /* stop tokens: <|end_of_text|> 200001, <|eom|> 200007, <|eot|> 200008 */
        if (is_stop(nx)) {
            printf("  [eos at step %d: %s]\n", s, nx == 200008 ? "eot" : nx == 200007 ? "eom" : "end_of_text");
            break;
        }
        if (P->n >= P->cap || P->n >= MAXPOS) { printf("  [sequence full]\n"); break; }
        int d[SPEC_MAX], nd = g_spec > 0 ? spec_draft(P, nx, g_spec > SPEC_MAX ? SPEC_MAX : g_spec, d) : 0;
        if (nd > g_gen - s - 1) nd = g_gen - s - 1;
        if (nd > P->cap - P->n - 1) nd = P->cap - P->n - 1;
        if (nd > MAXPOS - P->n - 1) nd = MAXPOS - P->n - 1;
        if (nd < 0) nd = 0;
        int base = P->n;
        P->ids[base] = nx;
        for (int i = 0; i < nd; i++) P->ids[base + 1 + i] = d[i];
        P->t0 = base; P->t1 = base + 1 + nd;
        embed_positions(P, P->t0, P->t1);
        g_all_logits = nd > 0;
        int bad = forward_pass(M, P, 1, why, wl);
        g_all_logits = 0;
        if (bad) { fprintf(stderr, "forward failed: %s\n", why); return; }
        add_text(T, nx, buf, &nb, sizeof buf); s++;
        P->n = base + 1;
        if (nd == 0) dump_step(P->logits);
        if (nd > 0) {
            /* g_spec_logits[i] is the next-token distribution after position base+i */
            int acc = 0;
            while (acc < nd && argmax(g_spec_logits[acc]) == d[acc] && !is_stop(d[acc])) acc++;
            for (int i = 0; i <= acc; i++) dump_step(g_spec_logits[i]);
            for (int i = 0; i < acc; i++) add_text(T, d[i], buf, &nb, sizeof buf);
            s += acc; P->n = base + 1 + acc;
            memcpy(P->logits, g_spec_logits[acc], VOCAB * sizeof(float));
            g_spec_tried += nd; g_spec_taken += acc;
        }
        g_spec_passes++;
    }
    printf("  generated text: \"%s\"\n", buf);
    printf("  generated ids:");
    for (int i = n_start; i < P->n; i++) printf(" %d", P->ids[i]);
    printf("\n");
    if (g_spec > 0) printf("  drafts: %lld proposed, %lld kept, %lld weight sweeps\n", g_spec_tried, g_spec_taken, g_spec_passes);
}

/* The one-line summary of what this run uses, printed once the run has settled it: the stream backend that
 * actually came up, whether Lane 1 survived the pack check and the self-checks, and whether direct I/O opened. */
static void print_speedups(int gs_on, const char *kvpath, int direct_on, int has_mirror, int validate) {
    ntse_speed_settings ss; ntse_speed_defaults(&ss);
    ss.dtc = g_dtc && g_fused;                       /* Lane 1 runs only inside the fused path */
    ss.readahead = !g_no_readahead && gs_on;         /* read-ahead belongs to the stream drivers */
    ss.mirror_auto = has_mirror ? g_mirror_auto : 0; /* has_mirror: the mirror passed the pack check */
    ss.cpu_chunk_mb = (int)(g_fp_chunk >> 20); ss.reader_chunk_mb = g_rd_chunk_mb > 0 ? g_rd_chunk_mb : 16;
    ss.spec_k = g_spec; ss.fused = g_fused; ss.direct_io = direct_on;
    ss.stream = validate || !g_gpu_stream || !g_gpu ? "off" : "cpu-fallback";   /* wanted, but no backend came up */
#ifdef NQ2_GSTREAM
    if (gs_on && g_gs) ss.stream = "cuda";
#endif
#ifdef NQ2_GSTREAM_VK
    if (gs_on && g_gsv) ss.stream = "vk";
#endif
    (void)gs_on;
    ss.kv = kvpath;
    ntse_speed_print(stdout, &ss);
}

int main(int argc, char **argv) {
    const char *ckpt_dir = NULL, *pack = NULL, *pack4 = NULL, *pack6 = NULL, *pack8 = NULL;
    const char *reffile = NULL, *dumpref = NULL, *dumplogits = NULL, *kvpath = NULL, *mirror = NULL;
    const char *mode = NULL, *arg = NULL;
    float qk = -1; int rope_i = -1, gate_r = -1, threads = 4;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--ckpt") && i + 1 < argc) ckpt_dir = argv[++i];
        else if (!strcmp(a, "--pack") && i + 1 < argc) pack = argv[++i];
        else if (!strcmp(a, "--pack4") && i + 1 < argc) pack4 = argv[++i];
        else if (!strcmp(a, "--pack6") && i + 1 < argc) pack6 = argv[++i];
        else if (!strcmp(a, "--pack8") && i + 1 < argc) pack8 = argv[++i];
        else if (!strcmp(a, "--ref") && i + 1 < argc) reffile = argv[++i];
        else if (!strcmp(a, "--dump-ref") && i + 1 < argc) dumpref = argv[++i];
        else if (!strcmp(a, "--gen") && i + 1 < argc) g_gen = atoi(argv[++i]);
        else if (!strcmp(a, "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(a, "--qk-scale") && i + 1 < argc) qk = (float)atof(argv[++i]);
        else if (!strcmp(a, "--embed-scale") && i + 1 < argc) g_embed_scale = (float)atof(argv[++i]);
        else if (!strcmp(a, "--upto") && i + 1 < argc) { g_upto = atoi(argv[++i]); g_debug = 1; }
        else if (!strcmp(a, "--lens")) g_lens = 1;
        else if (!strcmp(a, "--rope") && i + 1 < argc) rope_i = !strcmp(argv[++i], "interleaved") ? 1 : 0;
        else if (!strcmp(a, "--gate") && i + 1 < argc) gate_r = !strcmp(argv[++i], "raw") ? 1 : 0;
        else if (!strcmp(a, "--kv") && i + 1 < argc) kvpath = argv[++i];
        else if (!strcmp(a, "--no-fused")) g_fused = 0;
        else if (!strcmp(a, "--no-direct-io")) g_direct = 0;
        else if (!strcmp(a, "--mirror") && i + 1 < argc) mirror = argv[++i];
        else if (!strcmp(a, "--mirror-share") && i + 1 < argc) { g_mirror_share = atoi(argv[++i]); g_mirror_auto = 0; g_rd_mirror_auto = 0; }
        else if (!strcmp(a, "--no-gpu")) g_gpu = 0;
        else if (!strcmp(a, "--gpu-mb") && i + 1 < argc) g_gpu_mb = atoll(argv[++i]);
        else if (!strcmp(a, "--ram-mb") && i + 1 < argc) g_ram_mb = atoll(argv[++i]);
        else if (!strcmp(a, "--no-ram")) g_ram_mb = 0;
        else if (!strcmp(a, "--io-prof")) g_ioprof = 1;
        else if (!strcmp(a, "--reader-qd") && i + 1 < argc) g_rd_qd = atoi(argv[++i]);
        else if (!strcmp(a, "--reader-chunk-mb") && i + 1 < argc) g_rd_chunk_mb = atoi(argv[++i]);
        else if (!strcmp(a, "--mirror-auto") && i + 1 < argc) { g_mirror_auto = atoi(argv[++i]); if (g_mirror_auto < 0) g_mirror_auto = 0; g_rd_mirror_auto = g_mirror_auto; }
        else if (!strcmp(a, "--cpu-chunk-mb") && i + 1 < argc) { int mb = atoi(argv[++i]); if (mb < 1 || mb > 64) { fprintf(stderr, "--cpu-chunk-mb takes 1 to 64\n"); return 2; } g_fp_chunk = (size_t)mb << 20; }
        else if (!strcmp(a, "--io-depth") && i + 1 < argc) { g_iodepth = atoi(argv[++i]); if (g_iodepth < 1) g_iodepth = 1; if (g_iodepth > 2) g_iodepth = 2; }
        else if (!strcmp(a, "--stream")) g_stream = 1;
        else if (!strcmp(a, "--pin-pcores")) g_pin = 1;
        else if (!strcmp(a, "--dtc")) g_dtc = 1;
        else if (!strcmp(a, "--no-dtc")) g_dtc = 0;
        else if (!strcmp(a, "--dtc-table")) { g_dtc = 1; g_dtc_table = 1; }
        else if (!strcmp(a, "--codes-in-place")) g_inplace = 1;
        else if (!strcmp(a, "--gpu-stream")) g_gpu_stream = 1;
        else if (!strcmp(a, "--no-gpu-stream")) g_gpu_stream = 0;
        else if (!strcmp(a, "--gpu-stream-slots") && i + 1 < argc) g_gs_slots = atoi(argv[++i]);
        else if (!strcmp(a, "--gpu-stream-canary")) g_gs_canary = g_gsv_canary = 1;
        else if (!strcmp(a, "--gpu-stream-vk")) { g_gpu_stream = 1; g_gs_backend = GSB_VK; }
        else if (!strcmp(a, "--gpu-stream-vk-canary")) g_gsv_canary = 1;
        else if (!strcmp(a, "--no-readahead")) g_no_readahead = 1;
        else if (!strcmp(a, "--gpu-stream-backend") && i + 1 < argc) {
            const char *b = argv[++i];
            if (!strcmp(b, "auto")) g_gs_backend = GSB_AUTO; else if (!strcmp(b, "cuda")) g_gs_backend = GSB_CUDA; else if (!strcmp(b, "vk")) g_gs_backend = GSB_VK;
            else { fprintf(stderr, "--gpu-stream-backend: auto, cuda or vk, not %s\n", b); return 2; }
        }
        else if (!strcmp(a, "--dump-steps") && i + 1 < argc) {
            g_dump_steps = fopen(argv[++i], "wb");
            if (!g_dump_steps) { fprintf(stderr, "cannot write %s\n", argv[i]); return 2; }
        }
        else if (!strcmp(a, "--spec") && i + 1 < argc) g_spec = atoi(argv[++i]);
        else if (!strcmp(a, "--no-spec")) g_spec = 0;
        else if (!strcmp(a, "--kv-seal") && i + 1 < argc) g_kv_seal = atoi(argv[++i]);
        else if (!strcmp(a, "--dump-logits") && i + 1 < argc) dumplogits = argv[++i];
        else if (!mode) mode = a;
        else if (!arg) arg = a;
        else { fprintf(stderr, "unexpected argument %s\n", a); return 2; }
    }
    if (!ckpt_dir || !mode) {
        fprintf(stderr, "usage: nq2_glimmer_infer --ckpt DIR [--pack FILE] tokenize|run|runids|validate [arg]\n");
        return 2;
    }
    char why[512];
    char tokpath[1200];
    snprintf(tokpath, sizeof tokpath, "%s/tokenizer.json", ckpt_dir);
    double t0 = now_s();
    if (gtok_load(&TK, tokpath, why, sizeof why)) { fprintf(stderr, "tokenizer: %s\n", why); return 1; }
    printf("tokenizer loaded: %d vocab, %d merges (%.1f s)\n", GTOK_VOCAB, TK.n_merges, now_s() - t0);

    if (!strcmp(mode, "tokenize")) {
        if (!arg) { fprintf(stderr, "tokenize needs a text argument\n"); return 2; }
        int offs[256], lens[256];
        int np = gtok_split(arg, offs, lens, 256);
        printf("pieces (%d):", np);
        for (int i = 0; i < np; i++) printf(" \"%.*s\"", lens[i], arg + offs[i]);
        printf("\n");
        int ids[1024];
        int n = gtok_encode(&TK, arg, ids, 1024);
        if (n < 0) { fprintf(stderr, "encode failed\n"); return 1; }
        printf("ids (%d):", n);
        for (int i = 0; i < n; i++) printf(" %d", ids[i]);
        printf("\n");
        char buf[2048]; gtok_decode(&TK, ids, n, buf, sizeof buf);
        printf("round-trip: \"%s\"\n", buf);
        return 0;
    }

    if (threads < 1 || threads > FP_MAXT) { fprintf(stderr, "--threads takes 1 to %d\n", FP_MAXT); return 2; }
    if (g_gen < 0 || g_gen > MAXPOS) { fprintf(stderr, "--gen takes 0 to %d\n", MAXPOS); return 2; }
    model M;
    if (model_load(&M, ckpt_dir, pack, why, sizeof why)) { fprintf(stderr, "model: %s\n", why); return 1; }
    if (qk > 0) M.qk_scale = qk;
    if (rope_i >= 0) M.rope_interleaved = rope_i;
    if (gate_r >= 0) M.gate_raw = gate_r;
    M.threads = threads; g_threads = threads;
    pin_setup();
    g_avx2 = uf_have_avx2();
    if (g_kv_seal != 0 && g_kv_seal != 4 && g_kv_seal != 8) { fprintf(stderr, "--kv-seal takes 4 or 8\n"); model_close(&M); return 2; }
    if (g_spec > SPEC_MAX) g_spec = SPEC_MAX;
    if (g_spec < 0) g_spec = 0;
    if (g_mirror_share < 0 || g_mirror_share > 8) { fprintf(stderr, "--mirror-share takes 0 to 8\n"); model_close(&M); return 2; }
#ifdef _WIN32
    if (g_fused && g_direct && pack && strcmp(mode, "validate")) {
        g_dio = CreateFileA(pack, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, NULL);
        if (g_dio != INVALID_HANDLE_VALUE) g_dio_pfd = M.pkfd;
    }

    if (mirror && pack && !same_pack_bytes(pack, mirror)) {   /* checked once for every reader: a rejected mirror is not used anywhere */
        printf("mirror: %s does not match the pack (size, first or last MiB); not used\n", mirror);
        mirror = NULL;
    }
    if (mirror && g_dio != INVALID_HANDLE_VALUE) {
        g_dio2 = CreateFileA(mirror, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, NULL);
        if (g_dio2 != INVALID_HANDLE_VALUE) { if (g_mirror_auto) printf("mirror: %s takes a chunk whenever fewer than %d of its reads are in flight (--mirror-auto)\n", mirror, g_mirror_auto); else printf("mirror: %s reads %d of every 8 chunks\n", mirror, g_mirror_share); }
    }

    int direct_on = g_dio != INVALID_HANDLE_VALUE;
#else
    int direct_on = 0;
#endif
    printf("fast path: kernel %s, reads %s\n",
           !g_fused ? "original decode-then-dot" : g_avx2 ? "fused AVX2" : "fused portable C",
           !g_fused ? "original 4 MB pread blocks" : direct_on ? "direct, two in flight per thread" : "pread, one at a time per thread");
    if (wmat_open(&M, &g_embed, "model.language_model.embed_tokens.weight", VOCAB, HID, why, sizeof why)) { fprintf(stderr, "%s\n", why); model_close(&M); return 1; }
    if (wmat_open(&M, &g_lmhead, "lm_head.weight", VOCAB, HID, why, sizeof why)) { fprintf(stderr, "%s\n", why); model_close(&M); return 1; }
    printf("model loaded: pack=%s (bits %d, %d tensors from pack), qk_scale=%.5f, rope=%s, gate=%s, threads=%d\n",
           pack ? pack : "(none, bf16)", M.have_pack ? M.pk.bits : 0, M.n_packed,
           M.qk_scale, M.rope_interleaved ? "interleaved" : "half", M.gate_raw ? "raw" : "normed", threads);
    if (g_dtc && strcmp(mode, "validate") && (!M.have_pack || M.pk.bits != 8)) {   /* Lane 1 is U8 only (validate mixes packs; its tensors pick the lane themselves) */
        if (M.have_pack) printf("dtc: Lane 1 is U8 only; this pack (bits %d) takes the fused path as before\n", M.pk.bits);
        g_dtc = 0;
    }
    int gs_on = 0;
    if (!strcmp(mode, "validate")) print_speedups(0, kvpath, direct_on, mirror != NULL, 1);
    if (strcmp(mode, "validate")) {
#ifdef NQ2_GREADER
        {   /* settings for the stream driver's reader, read when it opens */
            grd_opts ro; grd_default_opts(&ro);
            ro.chunk_bytes = (size_t)(g_rd_chunk_mb > 0 ? g_rd_chunk_mb : 16) << 20; ro.qd_main = g_rd_qd > 0 ? g_rd_qd : 4;
            ro.qd_mirror = g_rd_mirror_auto > 0 ? g_rd_mirror_auto : 2;
            ro.mirror_mode = !mirror ? GRD_MIRROR_OFF : g_rd_mirror_auto > 0 ? GRD_MIRROR_AUTO : GRD_MIRROR_SHARE;
            ro.share_permille = g_mirror_share * 125; ro.cyclic = 1;
            grd_set_engine_defaults(mirror, &ro);
        }
#endif
        /* Default: auto tries CUDA, then Vulkan, then the CPU path, and says why at each step.
         * --no-gpu-stream keeps the resident lane and the CPU path only. */
        if (g_gpu_stream && g_gpu) {
            if (g_gs_backend == GSB_AUTO) printf("gpu-stream: auto (CUDA, then Vulkan, then CPU)\n");
            if (g_gs_backend != GSB_VK) {
#ifdef NQ2_GSTREAM
                if (g_gs_backend == GSB_AUTO) printf("gpu-stream: trying CUDA\n");
                gs_on = gs_engine_setup(&M, pack) == 0;
#else
                printf("gpu-stream: CUDA not used (not in this build: accel/src/glimmer_stream.c not present)\n");
#endif
            }
            if (!gs_on && g_gs_backend != GSB_CUDA) {
#ifdef NQ2_GSTREAM_VK
                if (g_gs_backend == GSB_AUTO) printf("gpu-stream: trying Vulkan\n");
                gs_on = gsv_engine_setup(&M, pack) == 0;
#else
                printf("gpu-stream: Vulkan not used (not in this build: accel/src/glimmer_stream_vk.c not present)\n");
#endif
            }
            if (!gs_on) printf("gpu-stream: not running; resident lane and CPU path as usual\n");
        } else if (!g_gpu_stream) {
            printf("gpu-stream: off (--no-gpu-stream); resident lane and CPU path\n");
        }
        if (!gs_on && g_fused) { gr_setup(&M); if (g_lmhead.ut) g_lmhead.gpu = gr_handle_of(g_lmhead.ut); }
        rr_setup(&M);
        /* No mixing: a run never uses two sequences in one forward pass. --gpu-stream repeats
         * Lane 1 on the GPU (set and self-tested in gs_engine_setup), and so does the resident
         * tail's k_u8dot_t (glimmer_resident.c), switched here once, before the first sweep. */
        if (g_dtc && g_gr && !gs_on && g_gs_lane1_failed) {
            printf("dtc: off for this run (a stream driver's Lane 1 self-test failed on this device; the resident tail is not tried)\n");
            g_dtc = 0;
        } else if (g_dtc && g_gr && gr_set_dtc(g_gr, 1)) {
            printf("dtc: off for this run (the resident GPU tail could not switch to Lane 1)\n");
            g_dtc = 0;
        } else if (g_dtc && g_gr) {
            long bad = gr_dtc_check(&M);
            if (bad > 0 || (bad < 0 && g_ngrmap > 0)) {
                if (bad > 0)
                    printf("dtc: off for this run (resident Lane 1 differs from the CPU Lane 1 in %ld of the checked values)\n", bad);
                else
                    printf("dtc: off for this run (the resident GPU tail's Lane 1 could not be checked against the CPU)\n");
                gr_set_dtc(g_gr, 0); g_dtc = 0;
            } else if (bad == 0) printf("dtc: resident GPU tail on Lane 1 (rows of resident layers match the CPU Lane 1 bit for bit, NaN by class)\n");
        }
        print_speedups(gs_on, kvpath, direct_on, mirror != NULL, 0);   /* after every choice above is made */
#ifdef NQ2_GSTREAM_VK
        /* (Vulkan repeats Lane 1 too since gsv_set_dtc: nothing to force off here.) */
        if (g_gsv) for (int i = 0; i < g_nrrmap; i++) {   /* returns -1 (ignored): the copy goes through the staging ring */
            const up_tensor *u = (const up_tensor *)g_rrmap_ut[i]; size_t ng = u->cols / UP_G;
            gsv_host_register(g_gsv, (void *)g_rrmap_c[i], (size_t)u->rows * ng * up_gbytes(M.pk.bits));
            gsv_host_register(g_gsv, (void *)g_rrmap_s[i], (size_t)u->rows * ng * 2);
        }
#endif
#ifdef NQ2_GSTREAM
        if (g_gs) for (int i = 0; i < g_nrrmap; i++) {   /* failure is fine: the copy then goes through the pinned ring */
            const up_tensor *u = (const up_tensor *)g_rrmap_ut[i]; size_t ng = u->cols / UP_G;
            gs_host_register(g_gs, (void *)g_rrmap_c[i], (size_t)u->rows * ng * up_gbytes(M.pk.bits));
            gs_host_register(g_gs, (void *)g_rrmap_s[i], (size_t)u->rows * ng * 2);
        }
#endif
    }

    if (!strcmp(mode, "debug")) {
        /* fixed probe pair: identical except one context token, same last token */
        const char *PA = "The capital of France is", *PB = "The capital of Italy is";
        prompt_t ps[2];
        for (int i = 0; i < 2; i++) {
            prompt_alloc(&ps[i], 64);
            ps[i].n = gtok_encode(&TK, i ? PB : PA, ps[i].ids, MAXPOS);
            ps[i].t0 = 0; ps[i].t1 = ps[i].n;
            embed_positions(&ps[i], 0, ps[i].n);
            printf("debug prompt %d (%d tokens): \"%s\"; last-pos embed RMS %.4f\n",
                   i, ps[i].n, i ? PB : PA, vec_rms(ps[i].x + (size_t)(ps[i].n - 1) * HID, HID));
        }
        if (forward_pass(&M, ps, 2, why, sizeof why)) { fprintf(stderr, "forward: %s\n", why); prompt_free(&ps[0]); prompt_free(&ps[1]); model_close(&M); return 1; }
        printf("debug done (layers run: %d)\n", g_upto);
        prompt_free(&ps[0]); prompt_free(&ps[1]);
        model_close(&M);
        return 0;
    }

    if (!strcmp(mode, "run") || !strcmp(mode, "runids")) {
        if (!arg) { fprintf(stderr, "%s needs an argument\n", mode); model_close(&M); return 2; }
        /* Read the prompt first, then size the sequence from it: room for the
         * whole prompt plus the reply (it used to be a fixed 80 positions). */
        static int pids[MAXPOS]; int pn = 0;
        if (!strcmp(mode, "run")) {
            pn = gtok_encode(&TK, arg, pids, MAXPOS);
            if (pn < 0) { fprintf(stderr, "encode failed\n"); model_close(&M); return 1; }
        } else {
            char *s = (char *)arg, *e;
            while (*s) {
                long v = strtol(s, &e, 10); if (e == s) break;
                if (pn >= MAXPOS) { fprintf(stderr, "prompt longer than %d tokens\n", MAXPOS); model_close(&M); return 2; }
                if (v < 0 || v >= VOCAB) { fprintf(stderr, "token id %ld out of range [0, %d)\n", v, VOCAB); model_close(&M); return 2; }
                pids[pn++] = (int)v; s = (*e == ',') ? e + 1 : e;
            }
        }
        if (pn < 1) { fprintf(stderr, "empty prompt\n"); model_close(&M); return 2; }
        if (pn + g_gen > MAXPOS) { fprintf(stderr, "prompt (%d) plus reply (%d) is longer than %d positions\n", pn, g_gen, MAXPOS); model_close(&M); return 2; }
        prompt_t P;
        int cap = pn + g_gen + 1;
        prompt_alloc(&P, cap);
        P.n = pn; memcpy(P.ids, pids, (size_t)pn * sizeof(int));
        printf("prompt ids (%d):", P.n);
        for (int i = 0; i < P.n; i++) printf(" %d", P.ids[i]);
        printf("\n");
        int reuse = kvpath ? kv_load_any(kvpath, &M, &P) : 0;
        if (kvpath) printf("kv: reused %d of %d prompt positions from %s\n", reuse, P.n, kvpath);
        P.t0 = reuse; P.t1 = P.n;
        double ts = now_s();
        embed_positions(&P, reuse, P.n);
        if (forward_pass(&M, &P, 1, why, sizeof why)) { fprintf(stderr, "forward: %s\n", why); prompt_free(&P); model_close(&M); return 1; }
        printf("prefill: %.1f s for %d positions\n", now_s() - ts, P.n - reuse);
        print_top5("next-token", &P, &TK);
        if (dumplogits) { FILE *f = fopen(dumplogits, "wb"); if (!f || fwrite(P.logits, sizeof(float), VOCAB, f) != VOCAB) { fprintf(stderr, "cannot write %s\n", dumplogits); if (f) fclose(f); prompt_free(&P); model_close(&M); return 1; } fclose(f); }
        if (g_gen > 0) {
            int n0 = P.n; prof_reset(); double tg = now_s();
            generate(&M, &P, &TK, why, sizeof why);
            int made = P.n - n0; double dg = now_s() - tg;
            printf("decode: %.1f s for %d tokens (%.2f s per token)\n", dg, made, made ? dg / made : 0.0); prof_print(made, dg); gs_print_stats();
        }
        if (kvpath && kv_save_any(kvpath, &M, &P)) fprintf(stderr, "kv: could not save %s\n", kvpath);
        prompt_free(&P);
        model_close(&M);
        return 0;
    }

    /* serve: a resident engine. Requests arrive one a line on stdin,
     *   runids GEN id,id,...
     * and each answer is the same report runids prints, ending with "@@end".
     * The model, the GPU-resident weights and the last chat's keys and values
     * stay in memory, so a growing chat only prefills its new tokens. */
    if (!strcmp(mode, "serve")) {
        static char line[1 << 16];
        static int pids[MAXPOS];
        prompt_t S; int have = 0;
        printf("serve: ready\n@@end\n"); fflush(stdout);
        while (fgets(line, sizeof line, stdin)) {
            if (!strncmp(line, "quit", 4)) break;
            if (strncmp(line, "runids ", 7)) { printf("serve: unknown request\n@@end\n"); fflush(stdout); continue; }
            char *s = line + 7, *e;
            long genl = strtol(s, &e, 10); s = e; while (*s == ' ') s++;
            int gen = (genl < 0 || genl > MAXPOS) ? -1 : (int)genl;
            int pn = 0; long badid = 0; int bad = 0;
            while (*s && pn < MAXPOS) {
                long v = strtol(s, &e, 10); if (e == s) break;
                if (v < 0 || v >= VOCAB) { bad = 1; badid = v; break; }
                pids[pn++] = (int)v; s = (*e == ',') ? e + 1 : e;
            }
            if (bad) { printf("serve: bad request (token id %ld out of range [0, %d))\n@@end\n", badid, VOCAB); fflush(stdout); continue; }
            if (pn < 1 || gen < 0 || pn + gen + 1 > MAXPOS) { printf("serve: bad request (%d prompt ids, gen %ld)\n@@end\n", pn, genl); fflush(stdout); continue; }
            prompt_t P; prompt_alloc(&P, pn + gen + 1);
            P.n = pn; memcpy(P.ids, pids, (size_t)pn * sizeof(int));
            int reuse = 0; const char *from = "none";
            if (have) {
                while (reuse < S.n && reuse < pn && S.ids[reuse] == pids[reuse]) reuse++;
                if (reuse >= pn) reuse = pn - 1;
                for (int L = 0; L < LAYERS; L++) {
                    memcpy(P.kc[L], S.kc[L], (size_t)reuse * KVDIM * sizeof(float));
                    memcpy(P.vc[L], S.vc[L], (size_t)reuse * KVDIM * sizeof(float));
                }
                prompt_free(&S); have = 0; from = "memory";
            } else if (kvpath) { reuse = kv_load_any(kvpath, &M, &P); from = kvpath; }
            printf("kv: reused %d of %d prompt positions from %s\n", reuse, pn, from);
            P.t0 = reuse; P.t1 = pn;
            double ts = now_s();
            embed_positions(&P, reuse, pn);
            if (forward_pass(&M, &P, 1, why, sizeof why)) { printf("serve: forward failed: %s\n@@end\n", why); fflush(stdout); prompt_free(&P); continue; }
            printf("prefill: %.1f s for %d positions\n", now_s() - ts, pn - reuse);
            print_top5("next-token", &P, &TK);
            g_gen = gen;
            if (gen > 0) {
                int n0 = P.n; prof_reset(); double tg = now_s();
                generate(&M, &P, &TK, why, sizeof why);
                int made = P.n - n0; double dg = now_s() - tg;
                printf("decode: %.1f s for %d tokens (%.2f s per token)\n", dg, made, made ? dg / made : 0.0); prof_print(made, dg); gs_print_stats();
            }
            if (kvpath && kv_save_any(kvpath, &M, &P)) fprintf(stderr, "kv: could not save %s\n", kvpath);
            S = P; have = 1;
            printf("@@end\n"); fflush(stdout);
        }
        if (have) prompt_free(&S);
        gr_close(g_gr);
        model_close(&M);
        return 0;
    }

    if (!strcmp(mode, "validate")) {
        /* prompts, tokenized once */
        prompt_t base[NVAL];
        int cap = 64;
        for (int i = 0; i < NVAL; i++) {
            prompt_alloc(&base[i], cap);
            base[i].n = gtok_encode(&TK, VAL_PROMPTS[i], base[i].ids, MAXPOS);
            if (base[i].n < 0) { fprintf(stderr, "encode failed for prompt %d\n", i); for (int j = 0; j <= i; j++) prompt_free(&base[j]); model_close(&M); return 1; }
            base[i].t0 = 0; base[i].t1 = base[i].n;
            printf("prompt %d (%d tokens): \"%s\"\n", i, base[i].n, VAL_PROMPTS[i]);
        }
        /* bf16 reference pass (or load a dumped reference) */
        float *ref[NVAL];
        for (int i = 0; i < NVAL; i++) ref[i] = (float *)malloc(VOCAB * sizeof(float));
        if (reffile) {
            FILE *f = fopen(reffile, "rb");
            if (!f) { fprintf(stderr, "cannot open ref %s\n", reffile); for (int j = 0; j < NVAL; j++) { prompt_free(&base[j]); free(ref[j]); } model_close(&M); return 1; }
            for (int i = 0; i < NVAL; i++)
                if (fread(ref[i], sizeof(float), VOCAB, f) != VOCAB) { fprintf(stderr, "ref file short\n"); fclose(f); for (int j = 0; j < NVAL; j++) { prompt_free(&base[j]); free(ref[j]); } model_close(&M); return 1; }
            fclose(f);
            printf("reference logits loaded from %s (bf16 pass skipped)\n", reffile);
            for (int i = 0; i < NVAL; i++) {
                prompt_t tmp; memset(&tmp, 0, sizeof tmp); tmp.logits = ref[i];
                char tag[64]; snprintf(tag, sizeof tag, "bf16(ref) prompt %d", i);
                print_top5(tag, &tmp, &TK);
            }
        } else {
            double ts = now_s();
            for (int i = 0; i < NVAL; i++) embed_positions(&base[i], 0, base[i].n);
            if (forward_pass(&M, base, NVAL, why, sizeof why)) { fprintf(stderr, "forward bf16: %s\n", why); for (int j = 0; j < NVAL; j++) { prompt_free(&base[j]); free(ref[j]); } model_close(&M); return 1; }
            printf("bf16 pass: %.1f s (tensors from pack: %d)\n", now_s() - ts, M.n_packed);
            for (int i = 0; i < NVAL; i++) {
                memcpy(ref[i], base[i].logits, VOCAB * sizeof(float));
                char tag[64]; snprintf(tag, sizeof tag, "bf16 prompt %d", i);
                print_top5(tag, &base[i], &TK);
            }
            if (dumpref) {
                FILE *f = fopen(dumpref, "wb");
                if (!f) { fprintf(stderr, "cannot write ref %s\n", dumpref); for (int j = 0; j < NVAL; j++) { prompt_free(&base[j]); free(ref[j]); } model_close(&M); return 1; }
                for (int i = 0; i < NVAL; i++) fwrite(ref[i], sizeof(float), VOCAB, f);
                fclose(f);
                printf("reference logits dumped to %s\n", dumpref);
            }
        }
        double ts;
        const char *names[3] = { "U4", "U6", "U8" };
        const char *paths[3] = { pack4, pack6, pack8 };
        for (int w = 0; w < 3; w++) {
            if (!paths[w]) { printf("%s: no pack given, skipped\n", names[w]); continue; }
            model MP;
            if (model_load(&MP, ckpt_dir, paths[w], why, sizeof why)) { fprintf(stderr, "%s model: %s\n", names[w], why); for (int j = 0; j < NVAL; j++) { prompt_free(&base[j]); free(ref[j]); } model_close(&M); return 1; }
            MP.qk_scale = M.qk_scale; MP.rope_interleaved = M.rope_interleaved; MP.gate_raw = M.gate_raw; MP.threads = threads;
            wmat em, lh;
            if (wmat_open(&MP, &em, "model.language_model.embed_tokens.weight", VOCAB, HID, why, sizeof why)) { fprintf(stderr, "%s\n", why); model_close(&MP); for (int j = 0; j < NVAL; j++) { prompt_free(&base[j]); free(ref[j]); } model_close(&M); return 1; }
            if (wmat_open(&MP, &lh, "lm_head.weight", VOCAB, HID, why, sizeof why)) { fprintf(stderr, "%s\n", why); model_close(&MP); for (int j = 0; j < NVAL; j++) { prompt_free(&base[j]); free(ref[j]); } model_close(&M); return 1; }
            /* swap the globals to this model's handles for the pass */
            wmat save_e = g_embed, save_l = g_lmhead;
            g_embed = em; g_lmhead = lh;
            prompt_t pp[NVAL];
            for (int i = 0; i < NVAL; i++) {
                prompt_alloc(&pp[i], cap);
                pp[i].n = base[i].n; memcpy(pp[i].ids, base[i].ids, (size_t)base[i].n * sizeof(int));
                pp[i].t0 = 0; pp[i].t1 = pp[i].n;
                embed_positions(&pp[i], 0, pp[i].n);
            }
            ts = now_s();
            int rc = forward_pass(&MP, pp, NVAL, why, sizeof why);
            double dt = now_s() - ts;
            g_embed = save_e; g_lmhead = save_l;
            if (rc) { fprintf(stderr, "%s forward: %s\n", names[w], why); for (int j = 0; j < NVAL; j++) prompt_free(&pp[j]); model_close(&MP); for (int j = 0; j < NVAL; j++) { prompt_free(&base[j]); free(ref[j]); } model_close(&M); return 1; }
            printf("== %s pass: %.1f s, tensors from pack: %d / %d ==\n", names[w], dt, MP.n_packed, 418);
            int agree = 0;
            for (int i = 0; i < NVAL; i++) {
                int a_ref = argmax(ref[i]), a_pk = argmax(pp[i].logits);
                int match = a_ref == a_pk; agree += match;
                int t5r[5], t5p[5]; float v5[5];
                topk(ref[i], 5, t5r, v5); topk(pp[i].logits, 5, t5p, v5);
                int ov = 0;
                for (int a = 0; a < 5; a++) for (int b = 0; b < 5; b++) if (t5r[a] == t5p[b]) ov++;
                double dot = 0, nr = 0, nd = 0;
                for (int v = 0; v < VOCAB; v++) {
                    double r = ref[i][v], q = pp[i].logits[v];
                    dot += r * q; nr += r * r; nd += (r - q) * (r - q);
                }
                double nq = 0; for (int v = 0; v < VOCAB; v++) { double q = pp[i].logits[v]; nq += q * q; }
                double cos = dot / sqrt(nr * nq);
                double rell2 = sqrt(nd / nr);
                char tb[128]; int one[1] = { a_pk };
                gtok_decode(&TK, one, 1, tb, sizeof tb);
                printf("  prompt %d: argmax %s (ref %d, pack %d \"%s\"), top5 overlap %d/5, logit cos %.6f, rel L2 %.4f\n",
                       i, match ? "MATCH" : "DIFF", a_ref, a_pk, tb, ov, cos, rell2);
                char tag[64]; snprintf(tag, sizeof tag, "%s prompt %d", names[w], i);
                print_top5(tag, &pp[i], &TK);
                prompt_free(&pp[i]);
            }
            printf("== %s first-token agreement: %d/%d ==\n", names[w], agree, NVAL);
            model_close(&MP);
        }
        for (int j = 0; j < NVAL; j++) { prompt_free(&base[j]); free(ref[j]); }
        model_close(&M);
        return 0;
    }

    fprintf(stderr, "unknown mode %s\n", mode);
    model_close(&M);
    return 2;
}
