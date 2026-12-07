/* test_state.c - Little Nemo's saved conversation (state.c).
 *
 *     test_state                    synthetic model, no checkpoint: round trip is bit-exact, damage and
 *                                   mismatches are refused and leave the model fresh, prefix rule holds
 *     test_state <ckpt> [layers]    also runs a truncated stack on a real checkpoint: save after a prefix,
 *                                   restore into a fresh model, continue; hidden states must be
 *                                   bit-identical to the uninterrupted run (default 16 layers) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/forward.h"
#include "../src/state.h"

static int fails = 0;
#define CHECK(c, what) do { int ok_ = (c); printf("%s %s\n", ok_ ? "ok  " : "FAIL", what); if (!ok_) fails++; } while (0)

static uint32_t rng = 12345u;
static float rnd(void) { rng = rng * 1664525u + 1013904223u; return (float)(rng >> 8) / 16777216.0f - 0.5f; }

/* A model with the real layer geometry and no checkpoint: enough for the state code. */
static int make_model(nemo_model *m, int layers, int max_pos) {
    memset(m, 0, sizeof *m);
    m->layer_limit = layers; m->max_pos = max_pos; m->state_valid = 1;
    for (int i = 0; i < layers; i++) {
        char t = nemo_layer_type(i);
        if (t == 'M' && nemo_mamba_state_init(&m->mamba[i], 128, 80, 128, 8) != 0) return -1;
        if (t == '*' && nemo_attn_cache_init(&m->attn[i], 40, 8, 128, max_pos) != 0) return -1;
    }
    return 0;
}
static void free_model(nemo_model *m) {
    for (int i = 0; i < NEMO_LAYERS; i++) {
        if (m->mamba[i].ssm_state) nemo_mamba_state_free(&m->mamba[i]);
        if (m->attn[i].k) nemo_attn_cache_free(&m->attn[i]);
    }
}
static void fill(nemo_model *m, int n) {
    for (int i = 0; i < m->layer_limit; i++) {
        char t = nemo_layer_type(i);
        if (t == 'M') {
            nemo_mamba_state *s = &m->mamba[i];
            for (size_t k = 0; k < (size_t)s->heads * s->head_dim * s->state_size; k++) s->ssm_state[k] = rnd();
            for (size_t k = 0; k < (size_t)s->conv_dim * 4; k++) s->conv_win[k] = rnd();
        } else if (t == '*') {
            nemo_attn_cache *c = &m->attn[i];
            size_t w = (size_t)c->n_kv * c->d;
            float *kk = (float *)malloc(w * sizeof(float)), *vv = (float *)malloc(w * sizeof(float));
            for (int p = 0; p < n; p++) {
                for (size_t k = 0; k < w; k++) { kk[k] = rnd(); vv[k] = rnd(); }
                nemo_attn_push(c, kk, vv);
            }
            free(kk); free(vv);
        }
    }
    m->n_pos = n;
}
static int same_state(const nemo_model *a, const nemo_model *b) {
    if (a->n_pos != b->n_pos) return 0;
    for (int i = 0; i < a->layer_limit; i++) {
        char t = nemo_layer_type(i);
        if (t == 'M') {
            const nemo_mamba_state *x = &a->mamba[i], *y = &b->mamba[i];
            if (memcmp(x->ssm_state, y->ssm_state, (size_t)x->heads * x->head_dim * x->state_size * sizeof(float))) return 0;
            if (memcmp(x->conv_win, y->conv_win, (size_t)x->conv_dim * 4 * sizeof(float))) return 0;
        } else if (t == '*') {
            const nemo_attn_cache *x = &a->attn[i], *y = &b->attn[i];
            size_t bytes = (size_t)a->n_pos * x->n_kv * x->d * sizeof(uint16_t);
            if (x->len != y->len || memcmp(x->k, y->k, bytes) || memcmp(x->v, y->v, bytes)) return 0;
        }
    }
    return 1;
}
static int is_fresh(const nemo_model *m) {
    if (m->n_pos != 0) return 0;
    for (int i = 0; i < m->layer_limit; i++) {
        char t = nemo_layer_type(i);
        if (t == 'M') {
            const nemo_mamba_state *s = &m->mamba[i];
            for (size_t k = 0; k < (size_t)s->heads * s->head_dim * s->state_size; k++) if (s->ssm_state[k] != 0.0f) return 0;
        } else if (t == '*' && m->attn[i].len != 0) return 0;
    }
    return 1;
}

static void synthetic(void) {
    const char *path = "test_state.bin";
    const int layers = 16, maxp = 64, n = 9;
    nemo_model a, b;
    if (make_model(&a, layers, maxp) || make_model(&b, layers, maxp)) { printf("FAIL allocation\n"); fails++; return; }
    fill(&a, n);
    int ids[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9}, back[64], prompt[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    char why[96];
    uint64_t fp = 0xABCDEF0123456789ull;
    CHECK(nemo_state_save(path, &a, fp, ids, n) == 0, "save");
    /* resume */
    CHECK(nemo_state_load(path, &b, fp, NULL, 0, back, 64, why, sizeof why) == n && same_state(&a, &b) && !memcmp(back, ids, sizeof ids),
          "resume restores every state buffer and the ids bit-exactly");
    /* prefix rule */
    nemo_model_reset(&b);
    CHECK(nemo_state_load(path, &b, fp, prompt, 12, back, 64, why, sizeof why) == n && same_state(&a, &b), "a prompt that extends the saved ids restores it");
    nemo_model_reset(&b);
    int other[12] = {1, 2, 3, 4, 99, 6, 7, 8, 9, 10, 11, 12};
    CHECK(nemo_state_load(path, &b, fp, other, 12, back, 64, why, sizeof why) == 0 && is_fresh(&b), "a prompt that diverges inside the saved ids restores nothing");
    CHECK(nemo_state_load(path, &b, fp, ids, n, back, 64, why, sizeof why) == 0 && is_fresh(&b), "the same prompt restores nothing (a token must remain to process)");
    CHECK(nemo_state_load(path, &b, fp, prompt, 5, back, 64, why, sizeof why) == 0 && is_fresh(&b), "a shorter prompt restores nothing (a Mamba state cannot be rewound)");
    /* mismatches */
    CHECK(nemo_state_load(path, &b, fp + 1, NULL, 0, back, 64, why, sizeof why) == 0 && is_fresh(&b), "other weights or settings are refused");
    { nemo_model c; make_model(&c, 12, maxp); CHECK(nemo_state_load(path, &c, fp, NULL, 0, back, 64, why, sizeof why) == 0 && is_fresh(&c), "another layer count is refused"); free_model(&c); }
    { nemo_model c; make_model(&c, layers, 4); CHECK(nemo_state_load(path, &c, fp, NULL, 0, back, 64, why, sizeof why) == 0, "a context too small for the saved conversation is refused"); free_model(&c); }
    CHECK(nemo_state_load("no-such-state.bin", &b, fp, NULL, 0, back, 64, why, sizeof why) == 0, "a missing file is refused");
    /* a save that cannot be trusted is not written */
    a.n_pos = 8; CHECK(nemo_state_save("test_state2.bin", &a, fp, ids, n) != 0, "save refuses when the id count and n_pos disagree"); a.n_pos = n;
    a.state_valid = 0; CHECK(nemo_state_save("test_state2.bin", &a, fp, ids, n) != 0, "save refuses an invalid model state"); a.state_valid = 1;
    { FILE *f = fopen("test_state2.bin", "rb"); CHECK(f == NULL, "no file left behind by a refused save"); if (f) fclose(f); }
    /* damage: flip one byte deep in the file, then cut it short */
    { FILE *f = fopen(path, "r+b"); fseek(f, 100000, SEEK_SET); int ch = fgetc(f); fseek(f, 100000, SEEK_SET); fputc(ch ^ 4, f); fclose(f); }
    CHECK(nemo_state_load(path, &b, fp, NULL, 0, back, 64, why, sizeof why) == 0 && is_fresh(&b), "a flipped byte is caught and the half-read state is cleared");
    CHECK(nemo_state_save(path, &a, fp, ids, n) == 0, "save again");
    { FILE *f = fopen(path, "rb"); fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET); char *buf = (char *)malloc((size_t)sz); fread(buf, 1, (size_t)sz, f); fclose(f);
      f = fopen(path, "wb"); fwrite(buf, 1, (size_t)sz - 5000, f); fclose(f); free(buf); }
    CHECK(nemo_state_load(path, &b, fp, NULL, 0, back, 64, why, sizeof why) == 0 && is_fresh(&b), "a truncated file is refused and the model stays fresh");
    remove(path);
    free_model(&a); free_model(&b);
}

static void with_checkpoint(const char *dir, int layers) {
    nemo_checkpoint cp;
    if (nemo_checkpoint_open(&cp, dir) != 0) { printf("FAIL open checkpoint\n"); fails++; return; }
    int toks[10] = {1032, 1261, 5000, 12, 777, 42, 31337, 99, 2048, 4096}, split = 6;
    static float hu[NEMO_HIDDEN], hr[NEMO_HIDDEN];
    nemo_model u, p, r;
    if (nemo_model_init_ex(&u, &cp, layers, 64, 3) || nemo_model_init_ex(&p, &cp, layers, 64, 3) || nemo_model_init_ex(&r, &cp, layers, 64, 3)) { printf("FAIL init\n"); fails++; return; }
    for (int i = 0; i < 10; i++) if (nemo_model_step_hidden(&u, toks[i], hu) != 0) { printf("FAIL uninterrupted step %d\n", i); fails++; return; }
    for (int i = 0; i < split; i++) if (nemo_model_step_hidden(&p, toks[i], hr) != 0) { printf("FAIL prefix step %d\n", i); fails++; return; }
    uint64_t fp = nemo_state_fingerprint(&cp, layers, 0);
    CHECK(fp == nemo_state_fingerprint(&cp, layers, 0) && fp != nemo_state_fingerprint(&cp, layers, 1), "fingerprint is stable and follows the caller's settings");
    CHECK(nemo_state_save("test_state_real.bin", &p, fp, toks, split) == 0, "save after the first 6 tokens");
    int back[64]; char why[96];
    CHECK(nemo_state_load("test_state_real.bin", &r, fp, toks, 10, back, 64, why, sizeof why) == split, "a fresh model restores 6 positions for the 10-token prompt");
    for (int i = split; i < 10; i++) if (nemo_model_step_hidden(&r, toks[i], hr) != 0) { printf("FAIL continue step %d\n", i); fails++; return; }
    CHECK(!memcmp(hu, hr, sizeof hu), "continuing from the restored state gives a bit-identical hidden state");
    CHECK(u.n_pos == r.n_pos, "positions agree after continuing");
    remove("test_state_real.bin");
    nemo_model_free(&u); nemo_model_free(&p); nemo_model_free(&r);
    nemo_checkpoint_close(&cp);
}

int main(int argc, char **argv) {
    /* U8 and bf16 extras must never collide, including across AVX2 and across pack generations. No checkpoint needed. */
    {
        uint64_t bf = nemo_state_extra(0, 0, 0), u8 = nemo_state_extra(0, 1, 0xD425C0EA47F63B1Eull);
        CHECK(bf != u8, "U8 and bf16 extras differ");
        CHECK(nemo_state_extra(1, 0, 0) != nemo_state_extra(1, 1, 0xD425C0EA47F63B1Eull), "U8 and bf16 extras differ when AVX2 is on");
        CHECK(nemo_state_extra(0, 1, 1) != nemo_state_extra(0, 1, 2), "two packs produce different extras");
        CHECK(nemo_state_extra(0, 1, 0) != nemo_state_extra(0, 0, 0), "U8 with generation 0 still differs from bf16");
        CHECK(nemo_state_extra(0, 0, 99) == nemo_state_extra(0, 0, 0), "a generation is ignored when no pack is in use");
        CHECK(nemo_state_extra(0, 1, 7) != nemo_state_extra(1, 1, 7), "AVX2 on and off differ under the same pack");
        CHECK(nemo_state_extra(0, 0, 0) == nemo_state_extra(0, 0, 0), "extra is stable");
    }
    synthetic();
    if (argc > 1) with_checkpoint(argv[1], argc > 2 ? atoi(argv[2]) : 16);
    printf("RESULT: %s\n", fails ? "FAILURES" : "ALL PASS");
    return fails ? 1 : 0;
}