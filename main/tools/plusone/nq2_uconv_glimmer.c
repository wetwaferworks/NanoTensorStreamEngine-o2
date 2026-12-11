/* nq2_uconv_glimmer.c - write Muse Glimmer 30B (text stack) U4 / U6 / U8 packs with the same encoder and the
 * same .nq2 v3 container nq2_uconv writes for Little Nemo (u_conv.h + u_pack.h: flags 8, one f16 scale per
 * 128-weight group, levels U4 = 15, U6 = 63, U8 = 255). Only the scale choice per group comes from the recipe
 * (default absmax, byte-identical in spirit to nq2_uconv's member 0); every reader and DTC lane that accepts a
 * Nemo U-pack accepts these packs unchanged, because the container, the generation hash recipe and the tensor
 * payload layout are the same code paths, copied line for line where the format is decided.
 *
 * What differs from nq2_uconv, and why:
 *   - The tensor source. nq2_uconv is Nemo-shaped (loader.h + forward.h, backbone.layers.*.mixer leaves).
 *     This tool walks a Muse Glimmer checkpoint with the generic half of loader.h only (nemo_checkpoint_open
 *     indexes every *.safetensors shard in the directory; no forward.h, no Nemo constants).
 *   - Streaming reads. A Glimmer matrix is far too large to widen whole on a small machine (embed_tokens alone
 *     is 1.34e9 weights, 5.4 GB as fp32), so each tensor is read from its shard in row blocks through the
 *     loader's published data_off / shard_path, widened block by block, and quantized for every width from the
 *     same block. Peak memory is a few tens of MB regardless of tensor size. Rows are independent and every
 *     counter is summed in row order, so the packs do not depend on the thread count or the block size.
 *   - No pool, no CUDA lane, no lattice / price reports: the first job is a faithful Glimmer port of the plain
 *     converter. --recipe still selects any single u_conv.h recipe for every tensor.
 *
 * Tensor-name mapping (checkpoint name -> pack name is the identity; the pack keeps the checkpoint's own names
 * so a future Glimmer engine finds its weights under the names it already knows):
 *   model.language_model.embed_tokens.weight            [202048 x 6656]   class embed
 *   model.language_model.layers.L.self_attn.q_proj.weight    [4096 x 6656]   class attn q_proj
 *   model.language_model.layers.L.self_attn.k_proj.weight    [ 256 x 6656]   class attn k_proj   (2 KV heads)
 *   model.language_model.layers.L.self_attn.v_proj.weight    [ 256 x 6656]   class attn v_proj
 *   model.language_model.layers.L.self_attn.o_proj.weight    [6656 x 4096]   class attn o_proj
 *   model.language_model.layers.L.self_attn.gate_proj.weight [4096 x 6656]   class attn gate_proj (per-head gate)
 *   model.language_model.layers.L.mlp.gate_proj.weight       [19968 x 6656]  class mlp gate_proj
 *   model.language_model.layers.L.mlp.up_proj.weight         [19968 x 6656]  class mlp up_proj
 *   model.language_model.layers.L.mlp.down_proj.weight       [6656 x 19968]  class mlp down_proj
 *   lm_head.weight                                      [202048 x 6656]   class lm_head (untied)
 * for L = 0..51 (52 layers, discovered by probing, not hardcoded: enumeration stops at the first layer whose
 * q_proj is absent). Enumeration order is embed_tokens, then layers ascending, then lm_head, so
 * --max-tensors N always takes a prefix (embed + the first layers), which is what validation subsets want.
 * Every Glimmer dimension is a multiple of 128, so no group is ever short.
 *
 * Norms and biases: the Glimmer text stack has NO biases anywhere (attention_bias is false and the MLPs are
 * bias-free). Its only non-matrix tensors are 209 RMSNorm gain vectors (four per layer: input_layernorm,
 * post_attention_layernorm, pre_feedforward_layernorm, post_feedforward_layernorm, plus the final
 * model.language_model.norm.weight), 1,391,104 parameters in all, 0.005% of the stack. Following nq2_uconv's
 * convention (its packs hold matrices only; the rest of the checkpoint stays bf16 and the engine reads it from
 * there), the norms are NOT packed: they are counted and reported as skipped. Quantizing a 1-D gain vector
 * would spend accuracy where it hurts most to save nothing worth saving. The vision tower, the vision adapter
 * and the vision projection are not the text stack and are skipped the same way, also counted and reported.
 *
 * Outputs are written as NAME.tmp and renamed at the end; the writer refuses when NAME or NAME.tmp exists.
 * Rows with NaN or Inf are refused. --max-tensors may be used with pack writing here (unlike nq2_uconv): a
 * subset pack is a complete, self-describing container over its prefix of the tensor list, and says so on
 * stdout; it is a validation artifact, not a model pack.
 * usage: nq2_uconv_glimmer --ckpt DIR (--out-dir DIR | --stats-only) [--bits 4,6,8,12,16] [--name glimmer30b]
 *                          [--recipe R] [--threads T] [--max-tensors N] [--tsv F]
 * Direction by JD. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "loader.h"
#include "u_conv.h"
#include "pk_thr.h"
#ifdef _WIN32
#define FSEEK _fseeki64
#define FTELL _ftelli64
#else
#define FSEEK fseeko
#define FTELL ftello
#endif
#define NCLS 10
#define BROWS 512   /* rows per streaming block; results do not depend on it */
static double now_s(void) { struct timespec t; timespec_get(&t, TIME_UTC); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t al(uint64_t x) { return (x + UP_ALIGN - 1) / UP_ALIGN * UP_ALIGN; }
static int exists(const char *p) { FILE *f = fopen(p, "rb"); if (f) { fclose(f); return 1; } return 0; }
static const char *cls_name[NCLS] = {"embed", "attn q_proj", "attn k_proj", "attn v_proj", "attn o_proj",
                                     "attn gate_proj", "mlp gate_proj", "mlp up_proj", "mlp down_proj", "lm_head"};
/* the eight matrices of one Glimmer layer, in enumeration order */
static const struct { const char *leaf; int cls; } LEAF[8] = {
    {"self_attn.q_proj.weight", 1}, {"self_attn.k_proj.weight", 2}, {"self_attn.v_proj.weight", 3},
    {"self_attn.o_proj.weight", 4}, {"self_attn.gate_proj.weight", 5}, {"mlp.gate_proj.weight", 6},
    {"mlp.up_proj.weight", 7}, {"mlp.down_proj.weight", 8}
};
typedef struct { char name[160]; int rows, cols, cls; const nemo_tensor_info *ti; } tdesc;

typedef struct { const uc_opts *o; const float *w; int C, NG; uint8_t *cd; uint16_t *sc; uc_stats *st; int *bad; } job;
static void run_rows(void *p, long lo, long hi) {
    job *J = p; int GB = up_gbytes(J->o->bits);
    for (long r = lo; r < hi; r++) {
        const float *wr = J->w + (size_t)r * J->C; if (!up_row_ok(wr, J->C)) { J->bad[r] = 1; continue; }
        memset(&J->st[r], 0, sizeof(uc_stats));
        uc_quant_row_pk(J->o, wr, J->C, J->cd + (size_t)r * J->NG * GB, J->sc + (size_t)r * J->NG, &J->st[r], NULL);
    }
}

int main(int argc, char **argv) {
    const char *ckpt = NULL, *odir = NULL, *bl = "4,6,8", *nm = "glimmer30b", *recipe = "absmax", *tsv = NULL;
    int nt = 4, stats = 0, maxt = 1 << 30;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i]; const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--ckpt") && v) { ckpt = v; i++; } else if (!strcmp(a, "--out-dir") && v) { odir = v; i++; }
        else if (!strcmp(a, "--bits") && v) { bl = v; i++; } else if (!strcmp(a, "--name") && v) { nm = v; i++; }
        else if (!strcmp(a, "--recipe") && v) { recipe = v; i++; } else if (!strcmp(a, "--threads") && v) { nt = atoi(v); i++; }
        else if (!strcmp(a, "--max-tensors") && v) { maxt = atoi(v); i++; } else if (!strcmp(a, "--tsv") && v) { tsv = v; i++; }
        else if (!strcmp(a, "--stats-only")) stats = 1;
        else { fprintf(stderr, "usage: nq2_uconv_glimmer --ckpt DIR (--out-dir DIR | --stats-only) [--bits 4,6,8,12,16] [--name N] [--recipe R] [--threads T] [--max-tensors N] [--tsv F]\n"); return 2; }
    }
    if (!ckpt || (!odir && !stats)) { fprintf(stderr, "need --ckpt and --out-dir (or --stats-only)\n"); return 2; }
    int B[3], nb = 0; for (const char *p = bl; *p && nb < 3;) {
        if (*p == ',') { fprintf(stderr, "empty --bits entry\n"); return 2; }
        int v = atoi(p); if (v != 4 && v != 6 && v != 8 && v != 12 && v != 16) { fprintf(stderr, "bits must be 4, 6, 8, 12 or 16\n"); return 2; }
        for (int i = 0; i < nb; i++) if (B[i] == v) { fprintf(stderr, "duplicate --bits %d\n", v); return 2; }
        B[nb++] = v; while (*p && *p != ',') p++; if (*p) p++; }
    if (nb == 0) { fprintf(stderr, "need at least one --bits width\n"); return 2; }
    uc_opts E[3]; char why[256];
    for (int b = 0; b < nb; b++) if (uc_parse(&E[b], B[b], recipe, why, sizeof why)) { fprintf(stderr, "recipe %s at U%d: %s\n", recipe, B[b], why); return 2; }

    nemo_checkpoint cp; if (nemo_checkpoint_open(&cp, ckpt)) { fprintf(stderr, "cannot open checkpoint %s\n", ckpt); return 1; }

    /* ---- enumerate the text stack: embed, layers ascending, lm_head ---- */
    /* Error-path cleanup (Crew S verification, 2026-12-10): the enumeration
     * exits run before the fail label's scope exists, so they release the
     * checkpoint index and the tensor list explicitly instead of returning
     * past them. */
#define ENUM_FAIL(code) do { nemo_checkpoint_close(&cp); free(T); return (code); } while (0)
    int cap = 64, n = 0; tdesc *T = malloc((size_t)cap * sizeof *T); if (!T) { fprintf(stderr, "out of memory\n"); ENUM_FAIL(1); }
#define PUSH(nm_, cls_) do { \
        const nemo_tensor_info *ti = nemo_find(&cp, nm_); \
        if (!ti || !ti->is_bf16 || ti->ndim != 2) { fprintf(stderr, "%s missing, not bf16, or not a matrix\n", nm_); ENUM_FAIL(1); } \
        if (n == cap) { cap *= 2; tdesc *nT = realloc(T, (size_t)cap * sizeof *T); if (!nT) { fprintf(stderr, "out of memory\n"); ENUM_FAIL(1); } T = nT; } \
        snprintf(T[n].name, sizeof T[n].name, "%s", nm_); T[n].rows = (int)ti->shape[0]; T[n].cols = (int)ti->shape[1]; \
        if ((uint64_t)T[n].rows * (uint64_t)T[n].cols != ti->count) { fprintf(stderr, "%s shape does not match its element count\n", nm_); ENUM_FAIL(1); } \
        T[n].cls = cls_; T[n].ti = ti; n++; } while (0)
    PUSH("model.language_model.embed_tokens.weight", 0);
    int nlayers = 0;
    for (int l = 0;; l++) {
        char probe[160]; snprintf(probe, sizeof probe, "model.language_model.layers.%d.self_attn.q_proj.weight", l);
        if (!nemo_find(&cp, probe)) break;
        for (int j = 0; j < 8; j++) { char tn[160]; snprintf(tn, sizeof tn, "model.language_model.layers.%d.%s", l, LEAF[j].leaf); PUSH(tn, LEAF[j].cls); }
        nlayers++;
    }
    PUSH("lm_head.weight", 9);
#undef PUSH
    int nfull = n;
    /* ---- inventory of everything NOT packed (norms, vision, anything else) ---- */
    uint64_t skip_text_n = 0, skip_vis_n = 0, skip_oth_n = 0, skip_text_p = 0, skip_vis_p = 0, skip_oth_p = 0;
    for (int i = 0; i < cp.n; i++) {
        const nemo_tensor_info *ti = &cp.items[i]; int packed = 0;
        for (int j = 0; j < n; j++) if (T[j].ti == ti) { packed = 1; break; }
        if (packed) continue;
        if (!strncmp(ti->name, "model.language_model", 20)) { skip_text_n++; skip_text_p += ti->count; }
        else if (!strncmp(ti->name, "model.vision", 12) || !strcmp(ti->name, "model.vision_projection.weight")) { skip_vis_n++; skip_vis_p += ti->count; }
        else { skip_oth_n++; skip_oth_p += ti->count; }
    }
    uint64_t tw_all = 0; for (int i = 0; i < n; i++) tw_all += (uint64_t)T[i].rows * T[i].cols;
    printf("Glimmer text stack: %d layers, %d matrices, %llu weights to pack\n", nlayers, nfull, (unsigned long long)tw_all);
    printf("skipped, not packed: %llu text non-matrix tensors (%llu params, the RMSNorm gains), %llu vision tensors (%llu params), %llu other (%llu params)\n",
           (unsigned long long)skip_text_n, (unsigned long long)skip_text_p, (unsigned long long)skip_vis_n, (unsigned long long)skip_vis_p,
           (unsigned long long)skip_oth_n, (unsigned long long)skip_oth_p);
    if (n > maxt) { n = maxt; printf("subset: converting the first %d of %d tensors (--max-tensors)\n", n, nfull); }
    if (n <= 0) { fprintf(stderr, "nothing to convert\n"); ENUM_FAIL(2); }

    /* container header (same layout and size formula as nq2_uconv) */
    uint64_t hdr = 4 + 4 * 3 + 8 * 2 + 4 + 8ull * (uint64_t)n + 8 + 4 + 4 * 6 + 8; for (int i = 0; i < n; i++) hdr += 2 + strlen(T[i].name) + 4 * 3 + 8 * 4;
    uint64_t body = al(hdr), tw = 0, tg = 0;
    for (int i = 0; i < n; i++) { tw += (uint64_t)T[i].rows * T[i].cols; tg += (uint64_t)T[i].rows * ((T[i].cols + 127) / 128); }
    FILE *F[3] = {0}; FILE *TS = NULL; uint64_t gen[3], pos[3];
    uint64_t *cofs[3], *sofs[3], *cby[3], *sby[3], *cfnv[3], *sfnv[3];
    double *tsse[3], *tbytes[3]; uc_stats *tst[3];
    /* streaming-buffer pointers, declared (zeroed) before the first goto fail
     * so the exit-path cleanup below can free them unconditionally */
    uint16_t *raw = NULL; float *bw = NULL;
    uint8_t *bcd[3] = {0}; uint16_t *bsc[3] = {0}; uc_stats *bst = NULL; int *bbad = NULL;
    for (int b = 0; b < nb; b++) { cofs[b] = malloc((size_t)n * 8); sofs[b] = malloc((size_t)n * 8); cby[b] = malloc((size_t)n * 8); sby[b] = malloc((size_t)n * 8);
        cfnv[b] = malloc((size_t)n * 8); sfnv[b] = malloc((size_t)n * 8); tsse[b] = malloc((size_t)n * sizeof(double)); tbytes[b] = malloc((size_t)n * sizeof(double)); tst[b] = calloc((size_t)n, sizeof(uc_stats));
        if (!cofs[b] || !sofs[b] || !cby[b] || !sby[b] || !cfnv[b] || !sfnv[b] || !tsse[b] || !tbytes[b] || !tst[b]) { fprintf(stderr, "out of memory\n"); for (int q = 0; q <= b; q++) { free(cofs[q]); free(sofs[q]); free(cby[q]); free(sby[q]); free(cfnv[q]); free(sfnv[q]); free(tsse[q]); free(tbytes[q]); free(tst[q]); } ENUM_FAIL(1); } }
    char path[3][1300], tmpp[3][1310], tag[3][80];
    for (int b = 0; b < nb; b++) {
        if (!uc_any(&E[b])) tag[b][0] = 0; else { char r[64]; uc_name(&E[b], r, sizeof r); for (char *c = r; *c; c++) if (*c == '+') *c = '-'; snprintf(tag[b], sizeof tag[b], "-%s", r); }
        if (stats) continue;
        snprintf(path[b], sizeof path[b], "%s/%s-u%d%s.nq2", odir, nm, B[b], tag[b]); snprintf(tmpp[b], sizeof tmpp[b], "%s.tmp", path[b]);
        if (exists(path[b]) || exists(tmpp[b])) { fprintf(stderr, "refusing: %s or its .tmp already exists\n", path[b]); goto fail; }
        F[b] = fopen(tmpp[b], "wb+"); if (!F[b]) { fprintf(stderr, "cannot write %s\n", tmpp[b]); goto fail; }
    }
    for (int b = 0; b < nb; b++) {
        gen[b] = UP_FNV0; gen[b] = up_fnv(gen[b], "NQ2U", 4); uint32_t bb = (uint32_t)B[b], nn = (uint32_t)n; gen[b] = up_fnv(gen[b], &bb, 4); gen[b] = up_fnv(gen[b], &nn, 4);
        for (int i = 0; i < n; i++) { uint32_t r = (uint32_t)T[i].rows, c = (uint32_t)T[i].cols; gen[b] = up_fnv(gen[b], T[i].name, strlen(T[i].name)); gen[b] = up_fnv(gen[b], &r, 4); gen[b] = up_fnv(gen[b], &c, 4); }
        pos[b] = body;
        for (int i = 0; i < n; i++) { int NG = (T[i].cols + 127) / 128; uint64_t cb = (uint64_t)T[i].rows * NG * (uint64_t)up_gbytes(B[b]), sb = (uint64_t)T[i].rows * NG * 2;
            cofs[b][i] = pos[b]; cby[b][i] = cb; sofs[b][i] = al(pos[b] + cb); sby[b][i] = sb; pos[b] = al(sofs[b][i] + sb); }
    }
    TS = tsv ? fopen(tsv, "w") : NULL; if (tsv && !TS) { fprintf(stderr, "cannot write %s\n", tsv); goto fail; }
    if (TS) fprintf(TS, "tensor\tclass\trows\tcols\tbits\tmember\trel_l2\trel_l2_absmax\tgain\tgroups\tchanged\tby_search\tby_lattice\tneg_groups\texact_groups\tclip_groups\tclip_weights\tclip_steps_max\tclip_rel_max\tbest_so_far\n");
    double l2n[3][NCLS] = {{0}}, l2b[3][NCLS] = {{0}}, l2d[NCLS] = {0}; uint64_t cw[NCLS] = {0}, ccb[3][NCLS] = {{0}}, csb[3][NCLS] = {{0}};
    uc_stats tot[3]; memset(tot, 0, sizeof tot);
    double t0 = now_s(); static const uint8_t zero[UP_ALIGN];
    /* streaming buffers, sized once for the widest tensor in the list */
    int maxC = 0, maxNG = 0; for (int i = 0; i < n; i++) { if (T[i].cols > maxC) maxC = T[i].cols; int NG = (T[i].cols + 127) / 128; if (NG > maxNG) maxNG = NG; }
    raw = malloc((size_t)BROWS * (size_t)maxC * 2);
    bw = malloc((size_t)BROWS * (size_t)maxC * 4);
    bst = malloc((size_t)BROWS * sizeof(uc_stats)); bbad = malloc((size_t)BROWS * sizeof(int));
    for (int b = 0; b < nb; b++) { bcd[b] = malloc((size_t)BROWS * (size_t)maxNG * (size_t)up_gbytes(B[b])); bsc[b] = malloc((size_t)BROWS * (size_t)maxNG * 2); }
    if (!raw || !bw || !bst || !bbad) { fprintf(stderr, "out of memory\n"); goto fail; }
    for (int b = 0; b < nb; b++) if (!bcd[b] || !bsc[b]) { fprintf(stderr, "out of memory\n"); goto fail; }

    for (int i = 0; i < n; i++) {
        int R = T[i].rows, C = T[i].cols, NG = (C + 127) / 128; const nemo_tensor_info *ti = T[i].ti;
        FILE *sf = fopen(ti->shard_path, "rb"); if (!sf) { fprintf(stderr, "cannot open shard %s\n", ti->shard_path); goto fail; }
        double dn = 0; uc_stats S[3]; memset(S, 0, sizeof S);
        uint16_t *tsc[3]; for (int b = 0; b < nb; b++) { tsc[b] = malloc((size_t)R * NG * 2); if (!tsc[b]) { fprintf(stderr, "out of memory\n"); fclose(sf); goto fail; } cfnv[b][i] = UP_FNV0; }
        for (int r0 = 0; r0 < R; r0 += BROWS) {
            int nr = R - r0 < BROWS ? R - r0 : BROWS; size_t cnt = (size_t)nr * C;
            if (FSEEK(sf, (long long)(ti->data_off + (uint64_t)r0 * C * 2), SEEK_SET) || fread(raw, 2, cnt, sf) != cnt) { fprintf(stderr, "read %s rows %d.. failed\n", T[i].name, r0); fclose(sf); goto fail; }
            for (size_t k = 0; k < cnt; k++) { uint32_t u = (uint32_t)raw[k] << 16; memcpy(&bw[k], &u, 4); }
            for (int r = 0; r < nr; r++) for (int k = 0; k < C; k++) dn += (double)bw[(size_t)r * C + k] * bw[(size_t)r * C + k];
            for (int b = 0; b < nb; b++) {
                int GB = up_gbytes(B[b]); job J = {&E[b], bw, C, NG, bcd[b], bsc[b], bst, bbad};
                memset(bbad, 0, (size_t)nr * sizeof(int));
                pk_parallel(nt, nr, run_rows, &J);
                uc_stats BS; memset(&BS, 0, sizeof BS);
                for (int r = 0; r < nr; r++) { if (bbad[r]) { fprintf(stderr, "%s row %d has a NaN or Inf; refusing\n", T[i].name, r0 + r); fclose(sf); goto fail; } uc_stats_add(&BS, &bst[r]); }
                uc_stats_add(&S[b], &BS);
                size_t cb = (size_t)nr * NG * GB, sb = (size_t)nr * NG * 2;
                memcpy(tsc[b] + (size_t)r0 * NG, bsc[b], sb);
                cfnv[b][i] = up_fnv(cfnv[b][i], bcd[b], cb);
                gen[b] = up_fnv(gen[b], bcd[b], cb);   /* the generation chain takes the codes block by block, in order */
                if (F[b]) { if (FSEEK(F[b], (long long)(cofs[b][i] + (uint64_t)r0 * NG * GB), SEEK_SET) || fwrite(bcd[b], 1, cb, F[b]) != cb) { fprintf(stderr, "write failed\n"); fclose(sf); goto fail; } }
            }
        }
        fclose(sf);
        for (int b = 0; b < nb; b++) {
            /* write the tensor's scales (buffered while its codes streamed out), then fold them into the
             * generation chain: per tensor the chain takes codes first, then scales, exactly nq2_uconv's order */
            size_t sb = (size_t)R * NG * 2;
            sfnv[b][i] = up_fnv(UP_FNV0, tsc[b], sb);
            if (F[b]) { if (FSEEK(F[b], (long long)sofs[b][i], SEEK_SET) || fwrite(tsc[b], 1, sb, F[b]) != sb) { fprintf(stderr, "write failed\n"); goto fail; } }
            gen[b] = up_fnv(gen[b], tsc[b], sb);
            free(tsc[b]);
        }
        for (int b = 0; b < nb; b++) {
            tsse[b][i] = S[b].sse; tbytes[b][i] = (double)(cby[b][i] + sby[b][i]); tst[b][i] = S[b];
            uc_stats_add(&tot[b], &S[b]);
            l2n[b][T[i].cls] += S[b].sse; l2b[b][T[i].cls] += S[b].sse_base;
            ccb[b][T[i].cls] += cby[b][i]; csb[b][T[i].cls] += sby[b][i];
            if (TS) fprintf(TS, "%s\t%s\t%d\t%d\t%d\t%s\t%.6f\t%.6f\t%.5f\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%.4f\t%.5f\tyes\n", T[i].name, cls_name[T[i].cls], R, C, B[b], recipe,
                sqrt(S[b].sse / (dn > 0 ? dn : 1)), sqrt(S[b].sse_base / (dn > 0 ? dn : 1)), S[b].sse_base > 0 ? 1.0 - S[b].sse / S[b].sse_base : 0.0,
                (unsigned long long)S[b].groups, (unsigned long long)S[b].changed, (unsigned long long)S[b].by_search, (unsigned long long)S[b].by_lattice,
                (unsigned long long)S[b].neg_groups, (unsigned long long)S[b].exact_groups, (unsigned long long)S[b].clip_groups, (unsigned long long)S[b].clip_weights,
                S[b].clip_steps_max, S[b].clip_rel_max);
        }
        l2d[T[i].cls] += dn; cw[T[i].cls] += (uint64_t)R * C;
        fprintf(stderr, "[%6.0f s] %3d/%d %s %dx%d\n", now_s() - t0, i + 1, n, T[i].name, R, C);
    }
    if (TS) fclose(TS);
    int rc = 0;
    for (int b = 0; b < nb; b++) {
        if (F[b]) {
            FILE *f = F[b]; FSEEK(f, 0, SEEK_SET);
            uint32_t ver = 3, blk = 128, ent = 1u << B[b], nn = (uint32_t)n, flags = UP_FLAG_UNIFORM, bits = (uint32_t)B[b], qmax = (uint32_t)up_qmax(B[b]), off = (uint32_t)up_off(B[b]), sfmt = 1, aln = UP_ALIGN, rsv = 0;
#define UW(ptr, sz, cnt) do { if (fwrite((ptr), (sz), (cnt), f) != (size_t)(cnt)) { fprintf(stderr, "write failed\n"); fclose(f); F[b] = NULL; remove(tmpp[b]); rc = 1; goto after_pack; } } while (0)
            UW("NQ2\0", 1, 4); UW(&ver, 4, 1); UW(&blk, 4, 1); UW(&ent, 4, 1); UW(&tw, 8, 1); UW(&tg, 8, 1); UW(&nn, 4, 1);
            for (int i = 0; i < n; i++) { uint64_t g = (uint64_t)T[i].rows * ((T[i].cols + 127) / 128); UW(&g, 8, 1); }
            UW(&gen[b], 8, 1); UW(&flags, 4, 1);
            UW(&bits, 4, 1); UW(&qmax, 4, 1); UW(&off, 4, 1); UW(&sfmt, 4, 1); UW(&aln, 4, 1); UW(&rsv, 4, 1); UW(&body, 8, 1);
            for (int i = 0; i < n; i++) { uint16_t L = (uint16_t)strlen(T[i].name); uint32_t r = (uint32_t)T[i].rows, c = (uint32_t)T[i].cols, g = (uint32_t)((T[i].cols + 127) / 128);
                UW(&L, 2, 1); UW(T[i].name, 1, L); UW(&r, 4, 1); UW(&c, 4, 1); UW(&g, 4, 1);
                UW(&cofs[b][i], 8, 1); UW(&cby[b][i], 8, 1); UW(&sofs[b][i], 8, 1); UW(&sby[b][i], 8, 1); }
#undef UW
            if ((uint64_t)FTELL(f) != hdr) { fprintf(stderr, "header size mismatch\n"); fclose(f); F[b] = NULL; remove(tmpp[b]); rc = 1; continue; }
            if (FTELL(f) < (long long)body && fwrite(zero, 1, (size_t)(body - hdr), f) != (size_t)(body - hdr)) { fprintf(stderr, "write failed\n"); fclose(f); F[b] = NULL; remove(tmpp[b]); rc = 1; continue; }
            FSEEK(f, 0, SEEK_END); uint64_t fsz = (uint64_t)FTELL(f);
            if (fsz < pos[b]) { if (fwrite(zero, 1, (size_t)(pos[b] - fsz), f) != (size_t)(pos[b] - fsz)) { fprintf(stderr, "write failed\n"); fclose(f); F[b] = NULL; remove(tmpp[b]); rc = 1; continue; } fsz = pos[b]; }   /* the tail pad to the last tensor's aligned end, as nq2_uconv writes it */
            if (fclose(f)) { F[b] = NULL; fprintf(stderr, "could not finish %s\n", path[b]); rc = 1; continue; }
            F[b] = NULL;
            if (rename(tmpp[b], path[b])) { fprintf(stderr, "could not finish %s\n", path[b]); rc = 1; continue; }
            char mp[1320]; snprintf(mp, sizeof mp, "%smanifest", path[b]); FILE *M = fopen(mp, "w");
            if (M) { fprintf(M, "nq2-uniform-manifest 1\ngeneration %016llx\nbits %d\ngroup 128\ntensors %d\n", (unsigned long long)gen[b], B[b], n);
                for (int i = 0; i < n; i++) fprintf(M, "tensor %d %s %d %d codes_fnv=%016llx scales_fnv=%016llx\n", i, T[i].name, T[i].rows, T[i].cols, (unsigned long long)cfnv[b][i], (unsigned long long)sfnv[b][i]);
                fprintf(M, "end\n"); fclose(M); }
            if (uc_any(&E[b])) { snprintf(mp, sizeof mp, "%s.recipe.tsv", path[b]); FILE *Rf = fopen(mp, "w");
                if (Rf) { fprintf(Rf, "# conversion recipe per tensor (nq2_uconv_glimmer); the pack format is unchanged: flags 8, w' = (code - %d) * f16 scale\ntensor\trecipe\tgroups\tclip_groups\tclip_weights\tclip_steps_max\tclip_rel_max\n", up_off(B[b]));
                    for (int i = 0; i < n; i++) { const uc_stats *Q = &tst[b][i]; fprintf(Rf, "%s\t%s\t%llu\t%llu\t%llu\t%.4f\t%.5f\n", T[i].name, recipe, (unsigned long long)Q->groups, (unsigned long long)Q->clip_groups, (unsigned long long)Q->clip_weights, Q->clip_steps_max, Q->clip_rel_max); } fclose(Rf); } }
            printf("U%d pack %s\n  generation %016llx  file %llu B (%.3f GiB)\n", B[b], path[b], (unsigned long long)gen[b], (unsigned long long)fsz, fsz / 1073741824.0);
        } else printf("U%d (stats only)\n", B[b]);
        after_pack: ;
        uint64_t Cb = 0, Sb = 0; double a = 0, ab = 0, d = 0; for (int c = 0; c < NCLS; c++) { Cb += ccb[b][c]; Sb += csb[b][c]; a += l2n[b][c]; ab += l2b[b][c]; d += l2d[c]; }
        printf("  tensors %d  weights %llu  COMPLETE BPW %.4f (unchanged by the recipe)\n", n, (unsigned long long)tw, (Cb + Sb) * 8.0 / (double)tw);
        for (int c = 0; c < NCLS; c++) if (cw[c]) printf("  %-18s weight rel L2 %.5f  (absmax %.5f)\n", cls_name[c], sqrt(l2n[b][c] / l2d[c]), sqrt(l2b[b][c] / l2d[c]));
        printf("  weight rel L2 (all) %.5f  (absmax %.5f, squared error %+.2f%%)\n", sqrt(a / d), sqrt(ab / d), ab > 0 ? 100.0 * (a / ab - 1.0) : 0.0);
        { uc_stats *S = &tot[b]; printf("  member %-22s squared error %+.2f%% vs absmax; groups changed %.2f%% (search %.2f%%, lattice %.2f%%), using level -(qmax+1) %.2f%%, exact %.4f%% (absmax %.4f%%)\n", recipe,
            S->sse_base > 0 ? 100.0 * (S->sse / S->sse_base - 1.0) : 0.0, 100.0 * S->changed / (double)(S->groups ? S->groups : 1), 100.0 * S->by_search / (double)(S->groups ? S->groups : 1), 100.0 * S->by_lattice / (double)(S->groups ? S->groups : 1), 100.0 * S->neg_groups / (double)(S->groups ? S->groups : 1), 100.0 * S->exact_groups / (double)(S->groups ? S->groups : 1), 100.0 * S->exact_base / (double)(S->groups ? S->groups : 1)); }
    }
    printf("total %.0f s\n", now_s() - t0);
    /* exit-path cleanup (code review 2026-12-10): release the checkpoint index
     * and every heap block main still owns, so a LeakSanitizer build reports
     * nothing on a successful run. Behavior is unchanged: all output was
     * written and closed above. */
    nemo_checkpoint_close(&cp);
    free(T);
    for (int b = 0; b < nb; b++) { free(cofs[b]); free(sofs[b]); free(cby[b]); free(sby[b]); free(cfnv[b]); free(sfnv[b]); free(tsse[b]); free(tbytes[b]); free(tst[b]); free(bcd[b]); free(bsc[b]); }
    free(raw); free(bw); free(bst); free(bbad);
    return rc;
fail:
    for (int q = 0; q < nb; q++) if (F[q]) { fclose(F[q]); F[q] = NULL; remove(tmpp[q]); }
    if (TS) fclose(TS);
    nemo_checkpoint_close(&cp);
    free(T);
    for (int b = 0; b < nb; b++) { free(cofs[b]); free(sofs[b]); free(cby[b]); free(sby[b]); free(cfnv[b]); free(sfnv[b]); free(tsse[b]); free(tbytes[b]); free(tst[b]); free(bcd[b]); free(bsc[b]); }
    free(raw); free(bw); free(bst); free(bbad);
    return 1;
}
