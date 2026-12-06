/* pk_lane3_cap.c - lane 3 (scratch): capture real activations and the KV cache of Little Nemo on a text
 * prompt, for the r = 1/2 plus-one shape study. Layer-major prefill in chunks; at each layer entry the
 * hook copies the previous layer's buffers (the chunk's last token): relu^2 MLP hidden (down_proj input),
 * Mamba gated output (out_proj input), attention output (o_proj input), the normed layer input and the
 * residual stream. After the prompt, every attention layer's K and V cache (bf16, widened exactly).
 * Output: a flat record file [kind u32][layer u32][rows u32][cols u32] then rows*cols fp32. No weights.
 * usage: pk_lane3_cap --ckpt DIR --tokenizer FILE --text FILE --out FILE [--chunk 16] [--max-tokens 256]
 *                     [--threads 4] [--simd 1]
 * Direction by JD. Lane 3 by Seven, built with Grok Bot by SpaceX. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "loader.h"
#include "forward.h"
#include "tokenizer.h"
#include "nn.h"

enum { K_RELU2 = 1, K_MAMBA_OUT = 2, K_ATTN_OUT = 3, K_NORMED = 4, K_RESID = 5, K_KCACHE = 6, K_VCACHE = 7 };
typedef struct { FILE *f; nemo_model *m; uint64_t fnv; long nrec; int bad; } cap;
static uint64_t fnv(uint64_t h, const void *p, size_t n) { const uint8_t *b = p; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } return h; }
static void put(cap *c, uint32_t kind, uint32_t layer, uint32_t rows, uint32_t cols, const float *d) {
    uint32_t hd[4] = {kind, layer, rows, cols}; size_t n = (size_t)rows * cols;
    if (fwrite(hd, 4, 4, c->f) != 4 || fwrite(d, 4, n, c->f) != n) c->bad = 1;
    c->fnv = fnv(fnv(c->fnv, hd, 16), d, n * 4); c->nrec++;
}
static void grab(cap *c, int prev) {
    nemo_model *m = c->m; char t = nemo_layer_type(prev);
    if (t == '-') put(c, K_RELU2, prev, 1, 15680, m->mid);
    else if (t == 'M') put(c, K_MAMBA_OUT, prev, 1, 10240, m->inner);
    else put(c, K_ATTN_OUT, prev, 1, 5120, m->inner);
    put(c, K_NORMED, prev, 1, NEMO_HIDDEN, m->h);
    put(c, K_RESID, prev, 1, NEMO_HIDDEN, m->x);
}
static void on_layer(void *u, int layer, char t) { (void)t; cap *c = u; if (layer > 0) grab(c, layer - 1); }
static float bf(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
int main(int argc, char **argv) {
    const char *ckpt = NULL, *tokp = NULL, *txt = NULL, *out = NULL; int chunk = 16, maxt = 256, nt = 4, simd = 1;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--ckpt")) ckpt = argv[i + 1]; else if (!strcmp(argv[i], "--tokenizer")) tokp = argv[i + 1];
        else if (!strcmp(argv[i], "--text")) txt = argv[i + 1]; else if (!strcmp(argv[i], "--out")) out = argv[i + 1];
        else if (!strcmp(argv[i], "--chunk")) chunk = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--max-tokens")) maxt = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--threads")) nt = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--simd")) simd = atoi(argv[i + 1]);
        else { fprintf(stderr, "pk_lane3_cap: unknown option %s\n", argv[i]); return 2; }
    }
    if (!ckpt || !tokp || !txt || !out || chunk < 1 || chunk > NEMO_PREFILL_CHUNK || maxt < 1) { fprintf(stderr, "usage: pk_lane3_cap --ckpt DIR --tokenizer FILE --text FILE --out FILE [--chunk 16] [--max-tokens 256] [--threads 4] [--simd 1]\n"); return 2; }
    { FILE *e = fopen(out, "rb"); if (e) { fclose(e); fprintf(stderr, "pk_lane3_cap: %s exists; refusing to overwrite\n", out); return 2; } }
    FILE *tf = fopen(txt, "rb"); if (!tf) { fprintf(stderr, "cannot read %s\n", txt); return 1; }
    fseek(tf, 0, SEEK_END); long tl = ftell(tf); fseek(tf, 0, SEEK_SET); char *text = malloc(tl + 1);
    if (fread(text, 1, tl, tf) != (size_t)tl) return 1; text[tl] = 0; fclose(tf);
    nemo_tokenizer *tk = nemo_tokenizer_load(tokp); if (!tk) { fprintf(stderr, "tokenizer load failed\n"); return 1; }
    int *ids = malloc(sizeof(int) * 65536); int n = nemo_tokenizer_encode(tk, text, ids, 65536);
    if (n < 1) { fprintf(stderr, "encode failed\n"); return 1; } if (n > maxt) n = maxt;
    nemo_checkpoint cp; if (nemo_checkpoint_open(&cp, ckpt)) { fprintf(stderr, "checkpoint open failed\n"); return 1; }
    nemo_set_simd(simd);
    nemo_model m; if (nemo_model_init_ex(&m, &cp, 0, n + 1, nt) != 0) { fprintf(stderr, "model init failed\n"); return 1; }
    cap c = {0}; c.m = &m; c.fnv = 1469598103934665603ull; c.f = fopen(out, "wb"); if (!c.f) { fprintf(stderr, "cannot write %s\n", out); return 1; }
    m.on_layer = on_layer; m.on_layer_user = &c;
    float *hid = malloc(NEMO_HIDDEN * 4);
    fprintf(stderr, "pk_lane3_cap: %d tokens, chunk %d, threads %d, simd %d\n", n, chunk, nt, nemo_simd_active());
    for (int i = 0; i < n; i += chunk) {
        int k = n - i < chunk ? n - i : chunk;
        if (nemo_model_prefill(&m, ids + i, k, hid) != 0) { fprintf(stderr, "prefill failed at %d\n", i); return 1; }
        grab(&c, NEMO_LAYERS - 1);
        fprintf(stderr, "  tokens %d/%d\n", i + k, n);
    }
    m.on_layer = NULL;
    for (int L = 0; L < NEMO_LAYERS; L++) {
        if (nemo_layer_type(L) != '*') continue;
        nemo_attn_cache *a = &m.attn[L]; int cols = a->n_kv * a->d; size_t N = (size_t)a->len * cols; float *t = malloc(N * 4);
        for (size_t q = 0; q < N; q++) t[q] = bf(a->k[q]); put(&c, K_KCACHE, L, a->len, cols, t);
        for (size_t q = 0; q < N; q++) t[q] = bf(a->v[q]); put(&c, K_VCACHE, L, a->len, cols, t);
        free(t);
    }
    if (fclose(c.f) != 0 || c.bad) { fprintf(stderr, "write failed\n"); return 1; }
    printf("pk_lane3_cap: tokens %d records %ld hash %016llx threads %d\n", n, c.nrec, (unsigned long long)c.fnv, nt);
    nemo_model_free(&m); nemo_checkpoint_close(&cp); nemo_tokenizer_free(tk);
    return 0;
}
