/* nt_tier1_gen.c - BOUNDED TIER 1 GENERATION INSTRUMENT (Crew A3, 2026-12-11,
 * Gizmo Morning Technical Disposition item A6, second half). Closes finding F-7:
 * until now no in-repo engine path could run generation from a Tier 1 pack, so
 * generation-level sfmt 2 evaluation was blocked (Crew U closed F-8 at pack
 * level only).
 *
 * WHAT IT IS: a minimal greedy-decoding instrument for ONE architecture --
 * Qwen2.5-1.5B as packed by this tree (28 layers, hidden 1536, 12 query heads /
 * 2 KV heads at head_dim 128, intermediate 8960, tied embeddings, QKV biases,
 * RMSNorm eps 1e-6, RoPE theta 1e6 rotate-half; the shape is read from the
 * pack's tensor table and refused if it does not match this family). Every
 * matmul runs through the production execution layer (nt_layers.h Layer C, the
 * dense reference backend) over tensors admitted by the production readers
 * (up_open / ud_open) and deep-checked before the first token. Scale payloads
 * are consumed through up_read_tensor_f32 / ud_read_tensor_f32, i.e. widened to
 * binary32 exactly (sfmt 1) or as stored (sfmt 2).
 *
 * WHAT IT IS NOT (scope limits, stated plainly): not a product engine. No
 * tokenizer (the prompt is supplied as token ids; detokenization is the
 * caller's business), no sampling (greedy argmax only, lowest index wins a
 * tie), no batching, no beam search, no GPU, no speed claims -- it is
 * single-threaded scalar code and slow by design. Tensor payloads are loaded
 * once and held, so peak memory is roughly the pack size. Bounds: prompt at
 * most 512 tokens, at most 64 generated tokens, context (prompt + generated)
 * at most 576 positions. It exists to answer one kind of question honestly: given this
 * pack, what tokens does greedy decoding produce, at full per-step resolution
 * (every generated token id and its winning logit is printed).
 *
 * usage: nt_tier1_gen PACK.nq2 --ids 9707,379,29871,... [--gen 16]
 * Output: a config header (pack family/bits/sfmt/generation hash, model shape,
 * prompt), one line per generated token, and a final TOKENS line. Exit status:
 * 0 on completion, 1 on a named refusal, 2 on usage error.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "u_pack.h"
#include "u_dec.h"
#include "nt_layers.h"

#define MAX_PROMPT 512
#define MAX_GEN 64
#define HEAD_DIM 128

typedef struct {
    int family;              /* 0 uniform, 1 UDEC */
    int bits, sfmt;
    up_pack UP; ud_pack UD;
    const nt_rep *rep;
    nt_enc enc;
} model_t;

/* The two families' tensor structs are layout-identical (name, rows, cols, ngr,
 * coff, cbytes, soff, sbytes); the instrument keeps its own normalized copy. */
typedef struct { char name[160]; uint32_t rows, cols, ngr; uint64_t coff, cbytes, soff, sbytes; } gtensor;
static int gfind(const model_t *M, const char *name, gtensor *out) {
    if (M->family) { const ud_tensor *t = ud_find(&M->UD, name); if (!t) return -1; memcpy(out, t, sizeof *out); return 0; }
    const up_tensor *t = up_find(&M->UP, name); if (!t) return -1; memcpy(out, t, sizeof *out); return 0;
}
/* Tensor payloads are loaded once and held for the whole run (the bench's
 * storage is slow; re-reading a tensor per token would dominate everything).
 * Peak instrument memory is therefore roughly the pack size -- one more reason
 * this instrument is bounded to Tier 1 models. The cache borrows the buffers;
 * callers never free them. */
typedef struct { char name[160]; uint8_t *codes; float *scales; } cache_ent;
static cache_ent g_cache[1024];
static int g_ncache = 0;
/* Exit cleanup: the readers own the tensor table until up_close/ud_close, and
 * the cache owns its buffers; register once the pack is open so every exit
 * path (including refusals) releases both. Registered by main. */
static model_t g_close_copy;
static int g_close_armed = 0;
static void cleanup_at_exit(void) {
    for (int i = 0; i < g_ncache; i++) { free(g_cache[i].codes); free(g_cache[i].scales); }
    if (g_close_armed) {
        if (g_close_copy.family) ud_close(&g_close_copy.UD);
        else { free(g_close_copy.UP.t); g_close_copy.UP.t = NULL; }   /* u_pack.h has no up_close; the table is the reader's only heap state */
    }
}
static int gread(const model_t *M, const gtensor *T, uint8_t **codes, float **scales) {
    for (int i = 0; i < g_ncache; i++)
        if (!strcmp(g_cache[i].name, T->name)) { *codes = g_cache[i].codes; *scales = g_cache[i].scales; return 0; }
    uint8_t *cd = NULL; float *sc = NULL;
    int rc;
    if (M->family) { ud_tensor t; memcpy(&t, T, sizeof t); rc = ud_read_tensor_f32(&M->UD, &t, &cd, &sc); }
    else { up_tensor t; memcpy(&t, T, sizeof t); rc = up_read_tensor_f32(&M->UP, &t, &cd, &sc); }
    if (rc) return rc;
    if (g_ncache >= (int)(sizeof g_cache / sizeof g_cache[0])) { free(cd); free(sc); return -1; }
    snprintf(g_cache[g_ncache].name, sizeof g_cache[0].name, "%s", T->name);
    g_cache[g_ncache].codes = cd; g_cache[g_ncache].scales = sc; g_ncache++;
    *codes = cd; *scales = sc;
    return 0;
}
/* decode one row of a tensor to fp32 (embeddings, norms, biases) */
static int grow_decode(const model_t *M, const gtensor *T, uint32_t row, float *out) {
    uint8_t *codes = NULL; float *scales = NULL;
    if (gread(M, T, &codes, &scales)) return -1;
    int GB = M->family ? ud_gbytes(M->bits) : up_gbytes(M->bits);
    size_t stride = (size_t)T->ngr * (size_t)GB;
    if (M->family) ud_decode_row_f32(codes + row * stride, scales + (size_t)row * T->ngr, (int)T->cols, M->bits, out);
    else up_decode_row_f32(codes + row * stride, scales + (size_t)row * T->ngr, (int)T->cols, M->bits, out);
    return 0;   /* codes/scales are cache-owned */
}
/* y = W x for a packed matrix tensor, through the production dense backend */
static int ggemv(const model_t *M, const gtensor *T, const float *x, float *y) {
    uint8_t *codes = NULL; float *scales = NULL;
    if (gread(M, T, &codes, &scales)) return -1;
    nt_tensor nt; nt.rep = M->rep; nt.enc = &M->enc; nt.codes = codes; nt.scales = scales;
    nt.rows = (int)T->rows; nt.cols = (int)T->cols;
    nt_gemv_dense(&nt, x, NULL, y);
    return 0;   /* codes/scales are cache-owned */
}
static void rmsnorm(const float *x, const float *w, int n, float *out) {
    double ss = 0; for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    double inv = 1.0 / sqrt(ss / n + 1e-6);
    for (int i = 0; i < n; i++) out[i] = (float)(x[i] * inv) * w[i];
}
static void rope(float *v, int nheads, int pos) {
    for (int h = 0; h < nheads; h++) {
        float *x = v + (size_t)h * HEAD_DIM;
        for (int i = 0; i < HEAD_DIM / 2; i++) {
            double ang = pos * pow(1000000.0, -(double)(2 * i) / HEAD_DIM);
            float c = (float)cos(ang), s = (float)sin(ang);
            float x1 = x[i], x2 = x[i + HEAD_DIM / 2];
            x[i] = x1 * c - x2 * s;
            x[i + HEAD_DIM / 2] = x2 * c + x1 * s;
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: nt_tier1_gen PACK.nq2 --ids 1,2,3 [--gen 16]\n"); return 2; }
    const char *path = argv[1];
    int ids[MAX_PROMPT], nprompt = 0, gen = 16;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--ids") && i + 1 < argc) {
            char *copy = (char *)malloc(strlen(argv[i + 1]) + 1); strcpy(copy, argv[++i]);
            for (char *tok = strtok(copy, ","); tok; tok = strtok(NULL, ",")) {
                if (nprompt >= MAX_PROMPT) { fprintf(stderr, "prompt longer than %d tokens (instrument bound)\n", MAX_PROMPT); return 2; }
                char *end = NULL; long v = strtol(tok, &end, 10);
                if (!end || *end || v < 0 || v > 10000000) { fprintf(stderr, "bad token id '%s'\n", tok); return 2; }
                ids[nprompt++] = (int)v;
            }
            free(copy);
        } else if (!strcmp(argv[i], "--gen") && i + 1 < argc) {
            gen = atoi(argv[++i]);
            if (gen < 1 || gen > MAX_GEN) { fprintf(stderr, "--gen must be 1..%d (instrument bound)\n", MAX_GEN); return 2; }
        } else { fprintf(stderr, "unknown argument '%s'\n", argv[i]); return 2; }
    }
    if (!nprompt) { fprintf(stderr, "no prompt ids given\n"); return 2; }

    model_t M; memset(&M, 0, sizeof M);
    char why[512];
    M.family = 0;
    if (up_open(&M.UP, path, why, sizeof why)) {
        char why_u[512]; snprintf(why_u, sizeof why_u, "%s", why);
        M.family = 1;
        if (ud_open(&M.UD, path, why, sizeof why)) {
            fprintf(stderr, "nt_tier1_gen: pack refused: uniform: %s; UDEC: %s\n", why_u, why);
            return 1;
        }
        g_close_copy = M; g_close_armed = 1; atexit(cleanup_at_exit);
        if (ud_deep_check(&M.UD, why, sizeof why)) { fprintf(stderr, "nt_tier1_gen: deep check refused: %s\n", why); return 1; }
        M.bits = M.UD.bits; M.sfmt = M.UD.sfmt;
        M.rep = M.bits == 8 ? &NT_REP_UDEC8 : M.bits == 12 ? &NT_REP_UDEC12 : &NT_REP_UDEC16;
    } else {
        g_close_copy = M; g_close_armed = 1; atexit(cleanup_at_exit);
        if (up_deep_check(&M.UP, why, sizeof why)) { fprintf(stderr, "nt_tier1_gen: deep check refused: %s\n", why); return 1; }
        M.bits = M.UP.bits; M.sfmt = M.UP.sfmt;
        /* nt_layers.h carries no U16 representation constant; the value is
         * the same grid data, stated locally (nt_rep is plain data). */
        static const nt_rep REP_U16 = {"U16", NT_GRID_INTEGER, -32767, 32767, 32768, 1, 0, NT_SCALE_ABSMAX_QMAX, NT_ROUND_RNE, NT_SAT_CLAMP};
        M.rep = M.bits == 4 ? &NT_REP_U4 : M.bits == 6 ? &NT_REP_U6 : M.bits == 8 ? &NT_REP_U8 : M.bits == 12 ? &NT_REP_U12 : &REP_U16;
    }
    /* the instrument always consumes binary32 scales (read_tensor_f32 widens
     * sfmt 1 exactly), so the execution encoding is the f32 form of the pack's
     * own grid; the pack's stored sfmt is reported, not reinterpreted */
    M.enc.name = "tier1-gen"; M.enc.packed_bits = M.bits; M.enc.group = UP_G;
    M.enc.gbytes = M.family ? ud_gbytes(M.bits) : up_gbytes(M.bits);
    M.enc.sfmt = NT_SFMT_F32; M.enc.container_flags = M.family ? 32u : 8u;
    M.enc.code_family = M.family ? 32 : 8;

    gtensor emb, normf;
    if (gfind(&M, "model.embed_tokens.weight", &emb) || gfind(&M, "model.norm.weight", &normf)) {
        fprintf(stderr, "nt_tier1_gen: pack lacks model.embed_tokens.weight or model.norm.weight (not a full Qwen2.5 pack)\n");
        return 1;
    }
    int HID = (int)emb.cols, VOCAB = (int)emb.rows;
    int layers = 0; { char nm[192]; gtensor t; for (int i = 0; i < 256; i++) { snprintf(nm, sizeof nm, "model.layers.%d.mlp.down_proj.weight", i); if (gfind(&M, nm, &t)) break; layers++; } }
    gtensor l0q, l0k, l0g;
    if (!layers || gfind(&M, "model.layers.0.self_attn.q_proj.weight", &l0q) || gfind(&M, "model.layers.0.self_attn.k_proj.weight", &l0k) || gfind(&M, "model.layers.0.mlp.gate_proj.weight", &l0g)) {
        fprintf(stderr, "nt_tier1_gen: pack layer tensors incomplete\n"); return 1;
    }
    int NH = (int)l0q.rows / HEAD_DIM, NKV = (int)l0k.rows / HEAD_DIM, INTER = (int)l0g.rows;
    if (HID % HEAD_DIM || NH * HEAD_DIM != (int)l0q.rows || NKV < 1 || NH % NKV) {
        fprintf(stderr, "nt_tier1_gen: unsupported head geometry (hidden %d, q rows %u, k rows %u)\n", HID, l0q.rows, l0k.rows);
        return 1;
    }
    for (int i = 0; i < nprompt; i++) if (ids[i] >= VOCAB) { fprintf(stderr, "prompt id %d outside the vocabulary %d\n", ids[i], VOCAB); return 1; }

    printf("PACK %s family=%s bits=%d sfmt=%d gen=%016llx tensors=%u\n", path,
           M.family ? "UDEC" : "U", M.bits, M.sfmt,
           (unsigned long long)(M.family ? M.UD.gen : M.UP.gen), M.family ? M.UD.n : M.UP.n);
    printf("MODEL hidden=%d layers=%d heads=%d kv_heads=%d intermediate=%d vocab=%d tied=1\n", HID, layers, NH, NKV, INTER, VOCAB);
    printf("PROMPT %d ids:", nprompt); for (int i = 0; i < nprompt; i++) printf(" %d", ids[i]); printf("\n");

    int maxpos = nprompt + gen;
    float *x = (float *)malloc((size_t)HID * 4), *h = (float *)malloc((size_t)HID * 4);
    float *q = (float *)malloc((size_t)NH * HEAD_DIM * 4), *kk = (float *)malloc((size_t)NKV * HEAD_DIM * 4), *vv = (float *)malloc((size_t)NKV * HEAD_DIM * 4);
    float *att = (float *)malloc((size_t)NH * HEAD_DIM * 4), *gate = (float *)malloc((size_t)INTER * 4), *up = (float *)malloc((size_t)INTER * 4);
    float *logits = (float *)malloc((size_t)VOCAB * 4);
    float *nw = (float *)malloc((size_t)HID * 4), *bias = (float *)malloc((size_t)NH * HEAD_DIM * 4);
    float **KC = (float **)calloc((size_t)layers, sizeof(float *)), **VC = (float **)calloc((size_t)layers, sizeof(float *));
    if (!x || !h || !q || !kk || !vv || !att || !gate || !up || !logits || !nw || !bias || !KC || !VC) { fprintf(stderr, "out of memory\n"); return 1; }
    for (int l = 0; l < layers; l++) {
        KC[l] = (float *)malloc((size_t)maxpos * NKV * HEAD_DIM * 4);
        VC[l] = (float *)malloc((size_t)maxpos * NKV * HEAD_DIM * 4);
        if (!KC[l] || !VC[l]) { fprintf(stderr, "out of memory\n"); return 1; }
    }

    int out[MAX_GEN], nout = 0, cur = ids[0];
    for (int pos = 0; pos < maxpos; pos++) {
        if (grow_decode(&M, &emb, (uint32_t)cur, x)) { fprintf(stderr, "embedding read failed\n"); return 1; }
        for (int l = 0; l < layers; l++) {
            char nm[192]; gtensor T;
#define NEED(pat, var) do { snprintf(nm, sizeof nm, pat, l); if (gfind(&M, nm, &var)) { fprintf(stderr, "missing tensor %s\n", nm); return 1; } } while (0)
            NEED("model.layers.%d.input_layernorm.weight", T); if (grow_decode(&M, &T, 0, nw)) return 1;
            rmsnorm(x, nw, HID, h);
            NEED("model.layers.%d.self_attn.q_proj.weight", T); if (ggemv(&M, &T, h, q)) return 1;
            NEED("model.layers.%d.self_attn.q_proj.bias", T); if (grow_decode(&M, &T, 0, bias)) return 1;
            for (int i = 0; i < NH * HEAD_DIM; i++) q[i] += bias[i];
            NEED("model.layers.%d.self_attn.k_proj.weight", T); if (ggemv(&M, &T, h, kk)) return 1;
            NEED("model.layers.%d.self_attn.k_proj.bias", T); if (grow_decode(&M, &T, 0, bias)) return 1;
            for (int i = 0; i < NKV * HEAD_DIM; i++) kk[i] += bias[i];
            NEED("model.layers.%d.self_attn.v_proj.weight", T); if (ggemv(&M, &T, h, vv)) return 1;
            NEED("model.layers.%d.self_attn.v_proj.bias", T); if (grow_decode(&M, &T, 0, bias)) return 1;
            for (int i = 0; i < NKV * HEAD_DIM; i++) vv[i] += bias[i];
            rope(q, NH, pos); rope(kk, NKV, pos);
            memcpy(KC[l] + (size_t)pos * NKV * HEAD_DIM, kk, (size_t)NKV * HEAD_DIM * 4);
            memcpy(VC[l] + (size_t)pos * NKV * HEAD_DIM, vv, (size_t)NKV * HEAD_DIM * 4);
            int rep = NH / NKV;
            for (int hd = 0; hd < NH; hd++) {
                const float *K = KC[l] + (size_t)(hd / rep) * HEAD_DIM, *V = VC[l] + (size_t)(hd / rep) * HEAD_DIM;
                const float *qq = q + (size_t)hd * HEAD_DIM;
                double mx = -1e300; static double sc[MAX_PROMPT + MAX_GEN];
                for (int t = 0; t <= pos; t++) {
                    double d = 0; const float *kt = K + (size_t)t * NKV * HEAD_DIM;
                    for (int i = 0; i < HEAD_DIM; i++) d += (double)qq[i] * kt[i];
                    sc[t] = d / sqrt((double)HEAD_DIM); if (sc[t] > mx) mx = sc[t];
                }
                double sum = 0; for (int t = 0; t <= pos; t++) { sc[t] = exp(sc[t] - mx); sum += sc[t]; }
                float *o = att + (size_t)hd * HEAD_DIM;
                for (int i = 0; i < HEAD_DIM; i++) o[i] = 0;
                for (int t = 0; t <= pos; t++) {
                    const float *vt = V + (size_t)t * NKV * HEAD_DIM;
                    double wgt = sc[t] / sum;
                    for (int i = 0; i < HEAD_DIM; i++) o[i] += (float)(wgt * vt[i]);
                }
            }
            NEED("model.layers.%d.self_attn.o_proj.weight", T); if (ggemv(&M, &T, att, h)) return 1;
            for (int i = 0; i < HID; i++) x[i] += h[i];
            NEED("model.layers.%d.post_attention_layernorm.weight", T); if (grow_decode(&M, &T, 0, nw)) return 1;
            rmsnorm(x, nw, HID, h);
            NEED("model.layers.%d.mlp.gate_proj.weight", T); if (ggemv(&M, &T, h, gate)) return 1;
            NEED("model.layers.%d.mlp.up_proj.weight", T); if (ggemv(&M, &T, h, up)) return 1;
            for (int i = 0; i < INTER; i++) { float g = gate[i]; gate[i] = (g / (1.f + expf(-g))) * up[i]; }
            NEED("model.layers.%d.mlp.down_proj.weight", T); if (ggemv(&M, &T, gate, h)) return 1;
            for (int i = 0; i < HID; i++) x[i] += h[i];
#undef NEED
        }
        if (grow_decode(&M, &normf, 0, nw)) return 1;
        rmsnorm(x, nw, HID, h);
        if (ggemv(&M, &emb, h, logits)) return 1;
        int best = 0; for (int i = 1; i < VOCAB; i++) if (logits[i] > logits[best]) best = i;
        if (pos + 1 < nprompt) { cur = ids[pos + 1]; continue; }
        out[nout] = best;
        printf("STEP %d pos=%d token=%d logit=%.6f\n", nout, pos, best, (double)logits[best]);
        nout++;
        if (nout >= gen) break;
        cur = best;
    }
    printf("TOKENS"); for (int i = 0; i < nout; i++) printf(" %d", out[i]); printf("\n");
    free(x); free(h); free(q); free(kk); free(vv); free(att); free(gate); free(up);
    free(logits); free(nw); free(bias);
    for (int l = 0; l < layers; l++) { free(KC[l]); free(VC[l]); }
    free(KC); free(VC);
    return 0;   /* cache buffers and the pack handle are released by cleanup_at_exit */
}
