/* state.c - see state.h. MIT License, (c) 2026 Jaydee Wetwork / Wet Wafer Works. */
#define _POSIX_C_SOURCE 200809L
#include "state.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../tools/ntse_prefix.h"

#define NH 12 /* header words */

/* Token ids are written as raw ints, in the machine's own byte order (little-endian on every supported target). */
_Static_assert(sizeof(int) == 4, "state files hold 4-byte ids");

static void say(char *why, size_t n, const char *s) {
    if (why && n) snprintf(why, n, "%s", s);
}

static long long file_size(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    long long n = -1;
    if (fseeko(f, 0, SEEK_END) == 0) n = (long long)ftello(f);
    fclose(f);
    return n;
}

/* The first and last MiB of a shard, so two checkpoints that happen to share shapes and sizes (a re-quantised or
 * fine-tuned copy) do not share a fingerprint. Reading 2 MiB per shard is cheap next to loading the model. */
static uint64_t shard_edges(uint64_t h, const char *path, long long size) {
    FILE *f = fopen(path, "rb");
    if (!f) return h;
    static unsigned char buf[1 << 20];
    long long n = size < (long long)sizeof buf ? size : (long long)sizeof buf;
    if (n > 0 && fread(buf, 1, (size_t)n, f) == (size_t)n) h = ntse_fnv64(h, buf, (size_t)n);
    if (size > n && fseeko(f, (off_t)(size - n), SEEK_SET) == 0 && fread(buf, 1, (size_t)n, f) == (size_t)n) h = ntse_fnv64(h, buf, (size_t)n);
    fclose(f);
    return h;
}

/* NEMO_STATE_MATH changes whenever the numbers a step computes change (a new kernel, a different order of
 * additions), so a state saved before the change is never loaded after it. */
#define NEMO_STATE_MATH "littlenemo-state-math-3"

uint64_t nemo_state_extra(int simd, int u8_on, uint64_t pack_gen) {
    /* A hash of the three fields, not an XOR, so a crafted pack generation cannot cancel a flag. */
    uint64_t h = ntse_fnv64(NTSE_FNV_SEED, "littlenemo-state-extra-1", 24);
    int32_t s = simd ? 1 : 0, u = u8_on ? 1 : 0;
    uint64_t g = u ? pack_gen : 0ull;   /* a generation is only meaningful when a pack is in use */
    h = ntse_fnv64(h, &s, sizeof s);
    h = ntse_fnv64(h, &u, sizeof u);
    h = ntse_fnv64(h, &g, sizeof g);
    return h;
}

uint64_t nemo_state_fingerprint(const nemo_checkpoint *cp, int layer_limit, uint64_t extra) {
    uint64_t h = ntse_fnv64(NTSE_FNV_SEED, NEMO_STATE_MATH, sizeof NEMO_STATE_MATH);
    int32_t lim = layer_limit <= 0 || layer_limit > NEMO_LAYERS ? NEMO_LAYERS : layer_limit;
    h = ntse_fnv64(h, &lim, sizeof lim);
    h = ntse_fnv64(h, &extra, sizeof extra);
    const char *shard = NULL;
    for (int i = 0; i < cp->n; i++) {
        const nemo_tensor_info *t = &cp->items[i];
        h = ntse_fnv64(h, t->name, strlen(t->name) + 1);
        h = ntse_fnv64(h, &t->data_off, sizeof t->data_off);
        h = ntse_fnv64(h, &t->count, sizeof t->count);
        h = ntse_fnv64(h, t->shape, sizeof(uint64_t) * (size_t)(t->ndim > 8 ? 8 : t->ndim));
        h = ntse_fnv64(h, &t->elem_size, sizeof t->elem_size);
        if (!shard || strcmp(shard, t->shard_path)) {   /* each shard's size, once per run of tensors */
            long long sz = file_size(t->shard_path);
            h = ntse_fnv64(h, &sz, sizeof sz);
            h = shard_edges(h, t->shard_path, sz);
            shard = t->shard_path;
        }
    }
    return h;
}

/* The geometry every layer must share; fills hdr[3..11] from the model, or returns -1 if layers differ. */
static int geometry(const nemo_model *m, int32_t *hdr) {
    int have_m = 0, have_a = 0, nm = 0, na = 0;
    for (int i = 0; i < m->layer_limit; i++) {
        char t = nemo_layer_type(i);
        if (t == 'M') {
            const nemo_mamba_state *s = &m->mamba[i];
            if (!s->ssm_state || !s->conv_win) return -1;
            int32_t g[5] = { s->heads, s->head_dim, s->state_size, s->groups, s->conv_dim };
            if (!have_m) { memcpy(hdr + 3, g, sizeof g); have_m = 1; }
            else if (memcmp(hdr + 3, g, sizeof g)) return -1;
            nm++;
        } else if (t == '*') {
            const nemo_attn_cache *c = &m->attn[i];
            if (!c->k || !c->v) return -1;
            int32_t g[2] = { c->n_kv, c->d };
            if (!have_a) { memcpy(hdr + 8, g, sizeof g); have_a = 1; }
            else if (memcmp(hdr + 8, g, sizeof g)) return -1;
            na++;
        }
    }
    if (!have_m) memset(hdr + 3, 0, 5 * sizeof(int32_t));
    if (!have_a) memset(hdr + 8, 0, 2 * sizeof(int32_t));
    hdr[10] = nm;
    hdr[11] = na;
    return 0;
}

int nemo_state_save(const char *path, const nemo_model *m, uint64_t fp, const int *ids, int n_ids) {
    if (!m->state_valid || n_ids < 1 || n_ids != m->n_pos || n_ids > m->max_pos) return -1;
    int32_t hdr[NH];
    hdr[0] = m->layer_limit; hdr[1] = n_ids; hdr[2] = m->n_pos;
    if (geometry(m, hdr) != 0) return -1;
    for (int i = 0; i < m->layer_limit; i++)
        if (nemo_layer_type(i) == '*' && m->attn[i].len != n_ids) return -1;
    ntse_state_writer w;
    if (ntse_state_begin(&w, path)) return -1;
    const char magic[8] = "NTSENM1";
    ntse_state_put(&w, magic, 8);
    ntse_state_put(&w, &fp, 8);
    ntse_state_put(&w, hdr, sizeof hdr);
    ntse_state_put(&w, ids, (size_t)n_ids * sizeof(int32_t));
    for (int i = 0; i < m->layer_limit; i++) {
        char t = nemo_layer_type(i);
        if (t == 'M') {
            const nemo_mamba_state *s = &m->mamba[i];
            ntse_state_put(&w, s->ssm_state, (size_t)s->heads * s->head_dim * s->state_size * sizeof(float));
            ntse_state_put(&w, s->conv_win, (size_t)s->conv_dim * 4 * sizeof(float));
        } else if (t == '*') {
            const nemo_attn_cache *c = &m->attn[i];
            size_t b = (size_t)n_ids * c->n_kv * c->d * sizeof(uint16_t);
            ntse_state_put(&w, c->k, b);
            ntse_state_put(&w, c->v, b);
        }
    }
    return ntse_state_finish(&w);
}

int nemo_state_load(const char *path, nemo_model *m, uint64_t fp, const int *prompt, int n_prompt,
                    int *ids_out, int ids_cap, char *why, size_t whyn) {
    ntse_state_reader r;
    if (ntse_state_open(&r, path)) { say(why, whyn, "no state file"); return 0; }
    char magic[8]; uint64_t file_fp; int32_t hdr[NH], want[NH];
    int n = 0, touched = 0, *ids = NULL;
    if (ntse_state_get(&r, magic, 8) || ntse_state_get(&r, &file_fp, 8) || ntse_state_get(&r, hdr, sizeof hdr)) {
        say(why, whyn, "state file too short"); goto fail;
    }
    if (memcmp(magic, "NTSENM1", 8)) { say(why, whyn, "not a Little Nemo state file"); goto fail; }
    if (file_fp != fp) { say(why, whyn, "made under other weights or settings"); goto fail; }
    want[0] = m->layer_limit; want[1] = hdr[1]; want[2] = hdr[1];
    if (geometry(m, want) != 0) { say(why, whyn, "model layers are not uniform"); goto fail; }
    if (memcmp(hdr, want, sizeof hdr)) {
        say(why, whyn, "geometry differs from this model"); goto fail;
    }
    n = hdr[1];
    if (n < 1 || n > m->max_pos || !ids_out || n > ids_cap) { say(why, whyn, "saved conversation does not fit this context"); goto fail; }
    ids = ids_out;
    if (ntse_state_get(&r, ids, (size_t)n * sizeof(int32_t))) { say(why, whyn, "state file too short"); goto fail; }
    if (prompt && ntse_prefix_match(ids, n, prompt, n_prompt, NTSE_PREFIX_EXACT_PREFIX) != n) {
        say(why, whyn, "saved conversation is not a prefix of this prompt"); goto fail;
    }
    touched = 1;
    for (int i = 0; i < m->layer_limit; i++) {
        char t = nemo_layer_type(i);
        if (t == 'M') {
            nemo_mamba_state *s = &m->mamba[i];
            if (ntse_state_get(&r, s->ssm_state, (size_t)s->heads * s->head_dim * s->state_size * sizeof(float)) ||
                ntse_state_get(&r, s->conv_win, (size_t)s->conv_dim * 4 * sizeof(float))) { say(why, whyn, "state file too short"); goto fail; }
        } else if (t == '*') {
            nemo_attn_cache *c = &m->attn[i];
            size_t b = (size_t)n * c->n_kv * c->d * sizeof(uint16_t);
            if (ntse_state_get(&r, c->k, b) || ntse_state_get(&r, c->v, b)) { say(why, whyn, "state file too short"); goto fail; }
            c->len = n;
        }
    }
    if (!ntse_state_end(&r)) { say(why, whyn, "state file damaged (checksum or size)"); nemo_model_reset(m); return 0; }
    m->n_pos = n;
    m->state_valid = 1;
    say(why, whyn, "ok");
    return n;
fail:
    ntse_state_end(&r);
    if (touched) nemo_model_reset(m);   /* half-restored state is never left behind */
    return 0;
}