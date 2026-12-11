/* nq2_udec_conv.c - write UDEC packs (UDEC8 / UDEC12 / UDEC16, u_dec.h: .nq2 v3, flags 32, one scale
 * per 128-weight group in the --sfmt storage format, JD's decimal number family) from three sources, one binary:
 *
 *   --ckpt DIR --model glimmer   a Muse Glimmer bf16 checkpoint, streamed in row blocks exactly as
 *                                nq2_uconv_glimmer.c enumerates and reads it (embedding, per-layer probe
 *                                loop, lm_head; non-matrix tensors counted and reported as skipped).
 *   --ckpt DIR --model nemo      a Little Nemo bf16 checkpoint, enumerated exactly as nq2_uconv.c
 *                                (the backbone.layers.<i>.mixer.* leaves per nemo_layer_type, and
 *                                nothing else: the shipped converter packs the mixer stack only),
 *                                whole tensors loaded with nemo_load_f32 and every width quantized
 *                                from the one load.
 *   --from-pack IN.nq2           an existing uniform U pack (flags 8, any width 4 / 6 / 8 / 12 / 16): each tensor
 *                                row is decoded with up_decode_row and requantized with ud_quant_row,
 *                                streamed in row blocks; nothing whole-tensor is held beyond a block.
 *
 * Every row is quantized per row with ud_quant_row and its squared error against the source row is
 * summed in row order, so the packs and the reported rel L2 do not depend on the thread count or the
 * block size. The container is the uniform family's layout, field for field (see u_dec.h): six u32
 * slots after flags hold bits, hmax, hmax, scale format 1, alignment 256, reserved 0; the body is
 * 256-aligned and each tensor's codes then scales are each 256-aligned. The generation chain is
 * ud_gen_prefix (tag "NQ2D", bits, tensor count, per tensor name / rows / cols) then, per tensor,
 * an FNV fold (up_fnv) of its codes bytes and then its scales bytes. Streaming writers fold the
 * scales from the written pack itself, read back in blocks after the tensor's codes are complete,
 * which keeps the chain order exact without buffering a tensor's scales in memory.
 *
 * One read of the source feeds every width in --bits (one output pack per width, NAME-udec<bits>.nq2).
 * Outputs are written as NAME.tmp and renamed at the end; the writer refuses when NAME or NAME.tmp
 * exists. Rows with NaN or Inf are refused. Each pack gets a manifest sidecar (NAME-udec<bits>.nq2manifest,
 * "nq2-udec-manifest 1") with the per-width median / p95 / max tensor rel L2.
 * usage: nq2_udec_conv (--ckpt DIR --model glimmer|nemo | --from-pack IN.nq2) (--out-dir DIR | --stats-only)
 *                      [--bits 8,12,16] [--name N] [--threads T] [--max-tensors N] [--tsv F] [--sfmt 1|2]
 * --sfmt selects the scale storage format written into the container's sfmt slot:
 * 1 = binary16 scales (the default; every pack this writer produced before 2026-12-10),
 * 2 = binary32 scales (Crew I production adoption, directive section 4). The default
 * stays 1: sfmt 2 is written only when it is explicitly requested.
 * Direction by JD. Implementation by Elfie (Muse Wonder). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include "loader.h"
#include "forward.h"
#include "u_pack.h"
#include "u_dec.h"
#include "pk_thr.h"
#ifdef _WIN32
#define FSEEK _fseeki64
#define FTELL _ftelli64
#else
#define FSEEK fseeko
#define FTELL ftello
#endif
#define BROWS 256   /* rows per streaming block; results do not depend on it */
#define MAXW 3
static double now_s(void) { struct timespec t; timespec_get(&t, TIME_UTC); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t al(uint64_t x) { return (x + UP_ALIGN - 1) / UP_ALIGN * UP_ALIGN; }
static int exists(const char *p) { FILE *f = fopen(p, "rb"); if (f) { fclose(f); return 1; } return 0; }
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y ? 1 : 0; }
/* median / p95 / max of the per-tensor rel L2 values of one width */
static void rel_stats(const double *rel, int n, double *med, double *p95, double *mx) {
    double *s = malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    if (!s || n <= 0) { *med = *p95 = *mx = 0; free(s); return; }
    memcpy(s, rel, (size_t)n * sizeof(double)); qsort(s, (size_t)n, sizeof(double), cmp_d);
    *med = n & 1 ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
    int i95 = (int)(0.95 * n + 0.999999) - 1; if (i95 < 0) i95 = 0; if (i95 >= n) i95 = n - 1;
    *p95 = s[i95]; *mx = s[n - 1]; free(s);
}

typedef struct { char name[160]; int rows, cols, cls; const nemo_tensor_info *ti; } tdesc;

/* one width's pack writer and per-tensor bookkeeping */
typedef struct {
    int bits; FILE *f; char path[1300], tmpp[1310];
    uint64_t gen, pos, cfnv_run;   /* cfnv_run: running codes fold of the tensor being streamed */
    uint64_t *cofs, *sofs, *cby, *sby, *cfnv, *sfnv;
    double *rel, *sse;
} wr;

/* quantize rows [lo, hi) of J->w in J->sfmt's scale storage, decode each row back
 * with the matching decoder and keep its squared error. J->sc is uint16_t scales
 * under sfmt 1 and float scales under sfmt 2; the byte counts are the caller's. */
typedef struct { int bits, sfmt; const float *w; int C, NG; uint8_t *cd; void *sc; double *sse; int *bad; } job;
static void run_rows(void *p, long lo, long hi) {
    job *J = p; int GB = ud_gbytes(J->bits);
    float *dec = malloc((size_t)J->C * sizeof(float)); if (!dec) { for (long r = lo; r < hi; r++) J->bad[r] = 1; return; }
    for (long r = lo; r < hi; r++) {
        const float *wrow = J->w + (size_t)r * J->C;
        if (!ud_row_ok(wrow, J->C)) { J->bad[r] = 1; J->sse[r] = 0; continue; }
        uint8_t *cd = J->cd + (size_t)r * J->NG * GB;
        if (J->sfmt == UD_SFMT_F32) {
            float *sc = (float *)J->sc + (size_t)r * J->NG;
            ud_quant_row_f32(wrow, J->C, J->bits, cd, sc);
            ud_decode_row_f32(cd, sc, J->C, J->bits, dec);
        } else {
            uint16_t *sc = (uint16_t *)J->sc + (size_t)r * J->NG;
            ud_quant_row(wrow, J->C, J->bits, cd, sc);
            ud_decode_row(cd, sc, J->C, J->bits, dec);
        }
        double e = 0; for (int k = 0; k < J->C; k++) { double d = (double)wrow[k] - dec[k]; e += d * d; }
        J->sse[r] = e;
    }
    free(dec);
}
/* decode rows [lo, hi) of a uniform U pack block into fp32 (the --from-pack source rows) */
typedef struct { int bits; const uint8_t *cd; const uint16_t *sc; int C, NG; float *w; } djob;
static void run_dec(void *p, long lo, long hi) {
    djob *J = p; int GB = up_gbytes(J->bits);
    for (long r = lo; r < hi; r++)
        up_decode_row(J->cd + (size_t)r * J->NG * GB, J->sc + (size_t)r * J->NG, J->C, J->bits, J->w + (size_t)r * J->C);
}
/* fold bytes already written to a pack file (a finished tensor's scales) into a generation chain */
static int fold_region(FILE *f, uint64_t off, uint64_t bytes, uint64_t *g) {
    uint8_t buf[65536];
    if (fflush(f) || FSEEK(f, (long long)off, SEEK_SET)) return -1;
    while (bytes) {
        size_t want = bytes < sizeof buf ? (size_t)bytes : sizeof buf;
        if (fread(buf, 1, want, f) != want) return -1;
        *g = up_fnv(*g, buf, want); bytes -= want;
    }
    return 0;
}

/* ---- nemo enumeration helpers, copied from nq2_uconv.c ---- */
static const char *leaf_of(char t, int j) {
    if (t == 'M') return j == 0 ? "in_proj" : j == 1 ? "out_proj" : NULL;
    if (t == '-') return j == 0 ? "up_proj" : j == 1 ? "down_proj" : NULL;
    static const char *a[4] = {"q_proj", "k_proj", "v_proj", "o_proj"}; return j < 4 ? a[j] : NULL;
}
static int nslots(char t) { return t == '*' ? 4 : 2; }
static int cls_of(const char *leaf) { if (!strcmp(leaf, "in_proj")) return 0; if (!strcmp(leaf, "out_proj")) return 1; if (!strcmp(leaf, "up_proj")) return 2; if (!strcmp(leaf, "down_proj")) return 3; return 4; }
static const char *nemo_cls[8] = {"mamba in_proj", "mamba out_proj", "mlp up_proj", "mlp down_proj", "attention q/k/v/o", "embed", "norm", "lm_head"};
/* ---- glimmer enumeration tables, copied from nq2_uconv_glimmer.c ---- */
static const char *glim_cls[10] = {"embed", "attn q_proj", "attn k_proj", "attn v_proj", "attn o_proj",
                                   "attn gate_proj", "mlp gate_proj", "mlp up_proj", "mlp down_proj", "lm_head"};
static const struct { const char *leaf; int cls; } LEAF[8] = {
    {"self_attn.q_proj.weight", 1}, {"self_attn.k_proj.weight", 2}, {"self_attn.v_proj.weight", 3},
    {"self_attn.o_proj.weight", 4}, {"self_attn.gate_proj.weight", 5}, {"mlp.gate_proj.weight", 6},
    {"mlp.up_proj.weight", 7}, {"mlp.down_proj.weight", 8}
};

int main(int argc, char **argv) {
    const char *ckpt = NULL, *model = NULL, *frompack = NULL, *odir = NULL, *bl = "12", *nm = NULL, *tsv = NULL;
    int nt = 4, stats = 0, maxt = 1 << 30, sfmt = UD_SFMT_F16;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i]; const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--ckpt") && v) { ckpt = v; i++; } else if (!strcmp(a, "--model") && v) { model = v; i++; }
        else if (!strcmp(a, "--from-pack") && v) { frompack = v; i++; } else if (!strcmp(a, "--out-dir") && v) { odir = v; i++; }
        else if (!strcmp(a, "--bits") && v) { bl = v; i++; } else if (!strcmp(a, "--name") && v) { nm = v; i++; }
        else if (!strcmp(a, "--threads") && v) { nt = atoi(v); i++; } else if (!strcmp(a, "--max-tensors") && v) { maxt = atoi(v); i++; }
        else if (!strcmp(a, "--tsv") && v) { tsv = v; i++; } else if (!strcmp(a, "--stats-only")) stats = 1;
        else if (!strcmp(a, "--sfmt") && v) { sfmt = atoi(v); i++; }
        else { fprintf(stderr, "usage: nq2_udec_conv (--ckpt DIR --model glimmer|nemo | --from-pack IN.nq2) (--out-dir DIR | --stats-only) [--bits 8,12,16] [--name N] [--threads T] [--max-tensors N] [--tsv F] [--sfmt 1|2]\n"); return 2; }
    }
    if (!ud_sfmt_ok(sfmt)) { fprintf(stderr, "--sfmt must be 1 (binary16 scales) or 2 (binary32 scales)\n"); return 2; }
    const int SPG = ud_sbytes_pg(sfmt);   /* stored bytes per group scale under the chosen format */
    if ((ckpt && frompack) || (!ckpt && !frompack)) { fprintf(stderr, "need exactly one source: --ckpt DIR --model glimmer|nemo, or --from-pack IN.nq2\n"); return 2; }
    int mode = 0;   /* 1 glimmer, 2 nemo, 3 from-pack */
    if (frompack) mode = 3;
    else if (model && !strcmp(model, "glimmer")) mode = 1;
    else if (model && !strcmp(model, "nemo")) mode = 2;
    else { fprintf(stderr, "--ckpt needs --model glimmer or --model nemo\n"); return 2; }
    if (!odir && !stats) { fprintf(stderr, "need --out-dir (or --stats-only)\n"); return 2; }
    if (!nm) nm = mode == 1 ? "glimmer30b" : mode == 2 ? "nemo9b" : "udec";
    int B[MAXW], nb = 0; for (const char *p = bl; *p && nb < MAXW;) {
        if (*p == ',') { fprintf(stderr, "empty --bits entry\n"); return 2; }
        int v = atoi(p); if (v != 8 && v != 12 && v != 16) { fprintf(stderr, "bits must be 8, 12 or 16\n"); return 2; }
        for (int i = 0; i < nb; i++) if (B[i] == v) { fprintf(stderr, "duplicate --bits %d\n", v); return 2; }
        B[nb++] = v; while (*p && *p != ',') p++; if (*p) p++; }
    if (nb == 0) { fprintf(stderr, "need at least one --bits width\n"); return 2; }

    /* ---- enumerate the source tensors ---- */
    nemo_checkpoint cp; int have_cp = 0;
    up_pack SP; int have_sp = 0; char why[512];
    tdesc *T = NULL; int n = 0, cap = 0, nfull = 0, nlayers = 0;
    /* Error-path cleanup (Crew S verification, 2026-12-10): the enumeration
     * and geometry exits below run before the fail label's scope exists (its
     * cleanup reads buffers declared further down), so they release the
     * checkpoint index, the source pack table and the tensor list through
     * this macro instead of returning past them. */
#define EARLY_EXIT(code) do { if (have_cp) nemo_checkpoint_close(&cp); if (have_sp) free(SP.t); free(T); return (code); } while (0)
    const char **cls_name = NULL; int ncls = 0;
    char src_desc[1400];
    uint64_t skip_text_n = 0, skip_vis_n = 0, skip_oth_n = 0, skip_text_p = 0, skip_vis_p = 0, skip_oth_p = 0;
#define PUSH(nm_, cls_, ti_) do { \
        if (strlen(nm_) >= sizeof T[n].name) { fprintf(stderr, "%s: tensor name does not fit the container's %d-byte name field; refusing rather than truncating it into a possible collision\n", nm_, (int)sizeof T[n].name); EARLY_EXIT(1); } \
        if (n == cap) { cap = cap ? cap * 2 : 64; tdesc *nT = realloc(T, (size_t)cap * sizeof *T); if (!nT) { fprintf(stderr, "out of memory\n"); EARLY_EXIT(1); } T = nT; } \
        snprintf(T[n].name, sizeof T[n].name, "%s", nm_); T[n].cls = cls_; T[n].ti = ti_; n++; } while (0)
    if (mode == 1 || mode == 2) {
        if (nemo_checkpoint_open(&cp, ckpt)) { fprintf(stderr, "cannot open checkpoint %s\n", ckpt); return 1; }
        have_cp = 1;
    }
    if (mode == 1) {
        cls_name = glim_cls; ncls = 10;
        snprintf(src_desc, sizeof src_desc, "bf16 checkpoint %s (model glimmer)", ckpt);
#define GPUSH(nm_, cls_) do { \
            const nemo_tensor_info *ti = nemo_find(&cp, nm_); \
            if (!ti || !ti->is_bf16 || ti->ndim != 2) { fprintf(stderr, "%s missing, not bf16, or not a matrix\n", nm_); EARLY_EXIT(1); } \
            PUSH(nm_, cls_, ti); T[n - 1].rows = (int)ti->shape[0]; T[n - 1].cols = (int)ti->shape[1]; \
            if ((uint64_t)T[n - 1].rows * (uint64_t)T[n - 1].cols != ti->count) { fprintf(stderr, "%s shape does not match its element count\n", nm_); EARLY_EXIT(1); } } while (0)
        GPUSH("model.language_model.embed_tokens.weight", 0);
        for (int l = 0;; l++) {
            char probe[160]; snprintf(probe, sizeof probe, "model.language_model.layers.%d.self_attn.q_proj.weight", l);
            if (!nemo_find(&cp, probe)) break;
            for (int j = 0; j < 8; j++) { char tn[160]; snprintf(tn, sizeof tn, "model.language_model.layers.%d.%s", l, LEAF[j].leaf); GPUSH(tn, LEAF[j].cls); }
            nlayers++;
        }
        GPUSH("lm_head.weight", 9);
#undef GPUSH
        nfull = n;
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
    } else if (mode == 2) {
        cls_name = nemo_cls; ncls = 8;
        snprintf(src_desc, sizeof src_desc, "bf16 checkpoint %s (model nemo)", ckpt);
#define NPUSH(nm_, cls_) do { \
            const nemo_tensor_info *ti = nemo_find(&cp, nm_); \
            if (!ti || !ti->is_bf16) { fprintf(stderr, "%s missing or not bf16\n", nm_); EARLY_EXIT(1); } \
            if (ti->ndim < 1 || ti->shape[ti->ndim - 1] < 1 || ti->shape[ti->ndim - 1] > 2147483647ull || ti->count % ti->shape[ti->ndim - 1] || ti->count / ti->shape[ti->ndim - 1] > 2147483647ull) { fprintf(stderr, "%s has an unusable shape\n", nm_); EARLY_EXIT(1); } \
            PUSH(nm_, cls_, ti); T[n - 1].cols = (int)ti->shape[ti->ndim - 1]; T[n - 1].rows = (int)(ti->count / (uint64_t)T[n - 1].cols); } while (0)
        for (int l = 0; l < NEMO_LAYERS; l++) { char t = nemo_layer_type(l); for (int j = 0; j < nslots(t); j++) {
            char tn[160]; snprintf(tn, sizeof tn, "backbone.layers.%d.mixer.%s.weight", l, leaf_of(t, j)); NPUSH(tn, cls_of(leaf_of(t, j))); } }
#undef NPUSH
        nfull = n;
        if (n > maxt) { if (!stats) { fprintf(stderr, "--max-tensors needs --stats-only (a pack must hold every tensor)\n"); EARLY_EXIT(2); } n = maxt; }
    } else {
        static const char *fp_cls[1] = {"matrix"};
        cls_name = fp_cls; ncls = 1;
        if (up_open(&SP, frompack, why, sizeof why)) { fprintf(stderr, "%s\n", why); return 1; }
        have_sp = 1;   /* the pack table is ours from here on, admission included */
        /* Admission (Crew G audit, 2026-12-10): a pack changed after it was written must not be
         * converted into a fresh trusted pack; admit the payload before decoding any of it. */
        if (up_deep_check(&SP, why, sizeof why)) { fprintf(stderr, "%s: %s\n", frompack, why); EARLY_EXIT(1); }
        snprintf(src_desc, sizeof src_desc, "uniform pack %s (U%d, flags 8)", frompack, SP.bits);
        for (uint32_t i = 0; i < SP.n; i++) { if (SP.t[i].rows > 2147483647u || SP.t[i].cols > 2147483647u) { fprintf(stderr, "%s: shape too large to convert\n", SP.t[i].name); EARLY_EXIT(1); } PUSH(SP.t[i].name, 0, NULL); T[n - 1].rows = (int)SP.t[i].rows; T[n - 1].cols = (int)SP.t[i].cols; }
        nfull = n;
        if (n > maxt) { n = maxt; printf("subset: converting the first %d of %d tensors (--max-tensors)\n", n, nfull); }
    }
#undef PUSH
    if (n <= 0) { fprintf(stderr, "nothing to convert\n"); EARLY_EXIT(2); }
    if (n > 100000) { fprintf(stderr, "too many tensors for the container (the reader's limit is 100000)\n"); EARLY_EXIT(1); }

    /* ---- container geometry, identical for every width except the code byte counts ---- */
    ud_tensor *UT = calloc((size_t)n, sizeof(ud_tensor));
    if (!UT) { fprintf(stderr, "out of memory\n"); EARLY_EXIT(1); }
    uint64_t tw = 0, tg = 0;
    for (int i = 0; i < n; i++) {
        snprintf(UT[i].name, sizeof UT[i].name, "%s", T[i].name);
        UT[i].rows = (uint32_t)T[i].rows; UT[i].cols = (uint32_t)T[i].cols; UT[i].ngr = (uint32_t)((T[i].cols + UP_G - 1) / UP_G);
        tw += (uint64_t)T[i].rows * T[i].cols; tg += (uint64_t)T[i].rows * UT[i].ngr;
    }
    uint64_t hdr = ud_hdr_size((uint32_t)n, UT), body = al(hdr);
    wr W[MAXW]; memset(W, 0, sizeof W);
    FILE *TS = NULL; FILE *spf = NULL; int rc = 0;
    /* streaming-buffer pointers, declared (zeroed) before the first goto fail
     * so the exit-path cleanup below can free them unconditionally */
    uint16_t *raw = NULL; float *bw = NULL;
    uint8_t *bcd[MAXW] = {0}, *src_cd = NULL; uint8_t *bsc[MAXW] = {0}; uint16_t *src_sc = NULL;
    double *bsse[MAXW] = {0};
    int *bbad = NULL;
    double *dn_t = calloc((size_t)n, sizeof(double));         /* per-tensor source norm, shared by all widths */
    double (*l2n)[10] = calloc((size_t)nb, sizeof *l2n);      /* per width, per class squared error */
    double *l2d = calloc((size_t)(ncls > 0 ? ncls : 1), sizeof(double));
    uint64_t *cw = calloc((size_t)(ncls > 0 ? ncls : 1), sizeof(uint64_t));
    if (!dn_t || !l2n || !l2d || !cw) { fprintf(stderr, "out of memory\n"); free(UT); free(dn_t); free(l2n); free(l2d); free(cw); EARLY_EXIT(1); }
    for (int b = 0; b < nb; b++) {
        W[b].bits = B[b];
        W[b].cofs = malloc((size_t)n * 8); W[b].sofs = malloc((size_t)n * 8); W[b].cby = malloc((size_t)n * 8); W[b].sby = malloc((size_t)n * 8);
        W[b].cfnv = malloc((size_t)n * 8); W[b].sfnv = malloc((size_t)n * 8); W[b].rel = calloc((size_t)n, sizeof(double)); W[b].sse = calloc((size_t)n, sizeof(double));
        if (!W[b].cofs || !W[b].sofs || !W[b].cby || !W[b].sby || !W[b].cfnv || !W[b].sfnv || !W[b].rel || !W[b].sse) { fprintf(stderr, "out of memory\n"); for (int q = 0; q < nb; q++) { free(W[q].cofs); free(W[q].sofs); free(W[q].cby); free(W[q].sby); free(W[q].cfnv); free(W[q].sfnv); free(W[q].rel); free(W[q].sse); } free(UT); free(dn_t); free(l2n); free(l2d); free(cw); EARLY_EXIT(1); }
        W[b].gen = ud_gen_prefix(B[b], (uint32_t)n, UT);
        uint64_t pos = body;
        for (int i = 0; i < n; i++) { uint64_t cb = (uint64_t)T[i].rows * UT[i].ngr * (uint64_t)ud_gbytes(B[b]), sb = (uint64_t)T[i].rows * UT[i].ngr * (uint64_t)SPG;
            W[b].cofs[i] = pos; W[b].cby[i] = cb; W[b].sofs[i] = al(pos + cb); W[b].sby[i] = sb; pos = al(W[b].sofs[i] + sb); }
        W[b].pos = pos;
        if (stats) continue;
        snprintf(W[b].path, sizeof W[b].path, "%s/%s-udec%d.nq2", odir, nm, B[b]);
        snprintf(W[b].tmpp, sizeof W[b].tmpp, "%s.tmp", W[b].path);
        if (exists(W[b].path) || exists(W[b].tmpp)) { fprintf(stderr, "refusing: %s or its .tmp already exists\n", W[b].path); goto fail; }
        W[b].f = fopen(W[b].tmpp, "wb+"); if (!W[b].f) { fprintf(stderr, "cannot write %s\n", W[b].tmpp); goto fail; }
    }
    TS = tsv ? fopen(tsv, "w") : NULL; if (tsv && !TS) { fprintf(stderr, "cannot write %s\n", tsv); goto fail; }
    if (TS) fprintf(TS, "tensor\tclass\trows\tcols\tbits\trel_l2\n");
    double t0 = now_s(); static const uint8_t zero[UP_ALIGN];

    /* streaming buffers, sized once for the widest tensor in the list (modes 1 and 3) */
    int maxC = 0, maxNG = 0; for (int i = 0; i < n; i++) { if (T[i].cols > maxC) maxC = T[i].cols; int NG = (T[i].cols + UP_G - 1) / UP_G; if (NG > maxNG) maxNG = NG; }
    bbad = malloc((size_t)BROWS * sizeof(int));
    for (int b = 0; b < nb; b++) bsse[b] = malloc((size_t)BROWS * sizeof(double));
    if (!bbad) { fprintf(stderr, "out of memory\n"); goto fail; }
    for (int b = 0; b < nb; b++) if (!bsse[b]) { fprintf(stderr, "out of memory\n"); goto fail; }
    if (mode != 2) {
        raw = malloc((size_t)BROWS * (size_t)maxC * 2); bw = malloc((size_t)BROWS * (size_t)maxC * sizeof(float));
        for (int b = 0; b < nb; b++) { bcd[b] = malloc((size_t)BROWS * (size_t)maxNG * (size_t)ud_gbytes(B[b])); bsc[b] = malloc((size_t)BROWS * (size_t)maxNG * (size_t)SPG); }
        if (!raw || !bw) { fprintf(stderr, "out of memory\n"); goto fail; }
        for (int b = 0; b < nb; b++) if (!bcd[b] || !bsc[b]) { fprintf(stderr, "out of memory\n"); goto fail; }
        if (mode == 3) { src_cd = malloc((size_t)BROWS * (size_t)maxNG * (size_t)up_gbytes(SP.bits)); src_sc = malloc((size_t)BROWS * (size_t)maxNG * 2);
            if (!src_cd || !src_sc) { fprintf(stderr, "out of memory\n"); goto fail; } }
    }
    if (mode == 3) { spf = fopen(SP.path, "rb"); if (!spf) { fprintf(stderr, "cannot open %s\n", SP.path); goto fail; } }

    for (int i = 0; i < n; i++) {
        int R = T[i].rows, C = T[i].cols, NG = (C + UP_G - 1) / UP_G;
        double dn = 0;
        for (int b = 0; b < nb; b++) { W[b].sse[i] = 0; W[b].cfnv_run = UP_FNV0; if (W[b].f) W[b].cfnv[i] = UP_FNV0; }
        if (mode == 2) {
            /* whole tensor in fp32; every width loops over the one load, as nq2_uconv does */
            float *w = nemo_load_f32(&cp, T[i].ti); if (!w) { fprintf(stderr, "load %s failed\n", T[i].name); goto fail; }
            for (size_t k = 0; k < (size_t)R * C; k++) dn += (double)w[k] * w[k];
            double *sse_row = malloc((size_t)R * sizeof(double)); int *bad = calloc((size_t)R, sizeof(int));
            if (!sse_row || !bad) { fprintf(stderr, "out of memory\n"); free(w); goto fail; }
            for (int b = 0; b < nb; b++) {
                int GB = ud_gbytes(B[b]); size_t cb = (size_t)R * NG * GB, sb = (size_t)R * NG * (size_t)SPG;
                uint8_t *cd = malloc(cb); void *sc = malloc(sb);
                if (!cd || !sc) { fprintf(stderr, "out of memory\n"); free(cd); free(sc); free(w); free(sse_row); free(bad); goto fail; }
                memset(bad, 0, (size_t)R * sizeof(int));
                job J = {B[b], sfmt, w, C, NG, cd, sc, sse_row, bad};
                pk_parallel(nt, R, run_rows, &J);
                double e = 0;
                for (int r = 0; r < R; r++) { if (bad[r]) { fprintf(stderr, "%s row %d has a NaN or Inf; refusing\n", T[i].name, r); free(cd); free(sc); free(w); free(sse_row); free(bad); goto fail; } e += sse_row[r]; }
                W[b].sse[i] = e;
                W[b].cfnv[i] = up_fnv(UP_FNV0, cd, cb); W[b].sfnv[i] = up_fnv(UP_FNV0, sc, sb);
                W[b].gen = up_fnv(W[b].gen, cd, cb); W[b].gen = up_fnv(W[b].gen, sc, sb);
                if (W[b].f) {
                    if (FSEEK(W[b].f, (long long)W[b].cofs[i], SEEK_SET) || fwrite(cd, 1, cb, W[b].f) != cb) { fprintf(stderr, "write failed\n"); free(cd); free(sc); free(w); free(sse_row); free(bad); goto fail; }
                    if (FSEEK(W[b].f, (long long)W[b].sofs[i], SEEK_SET) || fwrite(sc, 1, sb, W[b].f) != sb) { fprintf(stderr, "write failed\n"); free(cd); free(sc); free(w); free(sse_row); free(bad); goto fail; }
                }
                free(cd); free(sc);
            }
            free(w); free(sse_row); free(bad);
        } else {
            /* streamed source: glimmer reads bf16 blocks from the shard; from-pack decodes U rows */
            FILE *sf = NULL;
            if (mode == 1) { sf = fopen(T[i].ti->shard_path, "rb"); if (!sf) { fprintf(stderr, "cannot open shard %s\n", T[i].ti->shard_path); goto fail; } }
            for (int r0 = 0; r0 < R; r0 += BROWS) {
                int nr = R - r0 < BROWS ? R - r0 : BROWS; size_t cnt = (size_t)nr * C;
                if (mode == 1) {
                    if (FSEEK(sf, (long long)(T[i].ti->data_off + (uint64_t)r0 * C * 2), SEEK_SET) || fread(raw, 2, cnt, sf) != cnt) { fprintf(stderr, "read %s rows %d.. failed\n", T[i].name, r0); fclose(sf); goto fail; }
                    for (size_t k = 0; k < cnt; k++) { uint32_t u = (uint32_t)raw[k] << 16; memcpy(&bw[k], &u, 4); }
                } else {
                    const up_tensor *st = &SP.t[i]; int SGB = up_gbytes(SP.bits);
                    size_t scb = (size_t)nr * NG * SGB, ssb = (size_t)nr * NG * 2;
                    if (FSEEK(spf, (long long)(st->coff + (uint64_t)r0 * NG * SGB), SEEK_SET) || fread(src_cd, 1, scb, spf) != scb ||
                        FSEEK(spf, (long long)(st->soff + (uint64_t)r0 * NG * 2), SEEK_SET) || fread(src_sc, 1, ssb, spf) != ssb) { fprintf(stderr, "read %s rows %d.. failed\n", T[i].name, r0); goto fail; }
                    djob DJ = {SP.bits, src_cd, src_sc, C, NG, bw};
                    pk_parallel(nt, nr, run_dec, &DJ);
                }
                for (int r = 0; r < nr; r++) for (int k = 0; k < C; k++) dn += (double)bw[(size_t)r * C + k] * bw[(size_t)r * C + k];
                for (int b = 0; b < nb; b++) {
                    int GB = ud_gbytes(B[b]);
                    memset(bbad, 0, (size_t)nr * sizeof(int));
                    job J = {B[b], sfmt, bw, C, NG, bcd[b], bsc[b], bsse[b], bbad};
                    pk_parallel(nt, nr, run_rows, &J);
                    double e = 0;
                    for (int r = 0; r < nr; r++) { if (bbad[r]) { fprintf(stderr, "%s row %d has a NaN or Inf; refusing\n", T[i].name, r0 + r); if (sf) fclose(sf); goto fail; } e += bsse[b][r]; }
                    W[b].sse[i] += e;
                    size_t cb = (size_t)nr * NG * GB, sb = (size_t)nr * NG * (size_t)SPG;
                    W[b].cfnv_run = up_fnv(W[b].cfnv_run, bcd[b], cb);
                    if (W[b].f) {
                        W[b].gen = up_fnv(W[b].gen, bcd[b], cb);   /* codes fold into the chain block by block, in order */
                        if (FSEEK(W[b].f, (long long)(W[b].cofs[i] + (uint64_t)r0 * NG * GB), SEEK_SET) || fwrite(bcd[b], 1, cb, W[b].f) != cb) { fprintf(stderr, "write failed\n"); if (sf) fclose(sf); goto fail; }
                        if (FSEEK(W[b].f, (long long)(W[b].sofs[i] + (uint64_t)r0 * NG * (uint64_t)SPG), SEEK_SET) || fwrite(bsc[b], 1, sb, W[b].f) != sb) { fprintf(stderr, "write failed\n"); if (sf) fclose(sf); goto fail; }
                    }
                }
            }
            if (sf) fclose(sf);
            for (int b = 0; b < nb; b++) {
                W[b].cfnv[i] = W[b].cfnv_run;
                if (W[b].f) {
                    /* the chain takes this tensor's scales after all its codes: fold them back from the pack */
                    uint64_t g = W[b].gen;
                    if (fold_region(W[b].f, W[b].sofs[i], W[b].sby[i], &g)) { fprintf(stderr, "write failed\n"); goto fail; }
                    W[b].gen = g;
                    uint64_t sg = UP_FNV0;   /* the manifest's scales fingerprint: up_fnv over the scales bytes from UP_FNV0, as in nq2_uconv */
                    if (fold_region(W[b].f, W[b].sofs[i], W[b].sby[i], &sg)) { fprintf(stderr, "write failed\n"); goto fail; }
                    W[b].sfnv[i] = sg;
                }
            }
        }
        dn_t[i] = dn; l2d[T[i].cls] += dn; cw[T[i].cls] += (uint64_t)R * C;
        for (int b = 0; b < nb; b++) {
            W[b].rel[i] = sqrt(W[b].sse[i] / (dn > 0 ? dn : 1));
            l2n[b][T[i].cls] += W[b].sse[i];
            printf("%s %dx%d UDEC%d rel L2 %.6f\n", T[i].name, R, C, B[b], W[b].rel[i]);
            if (TS) fprintf(TS, "%s\t%s\t%d\t%d\t%d\t%.6f\n", T[i].name, cls_name[T[i].cls], R, C, B[b], W[b].rel[i]);
        }
        fprintf(stderr, "[%6.0f s] %3d/%d %s %dx%d\n", now_s() - t0, i + 1, n, T[i].name, R, C);
    }
    if (spf) fclose(spf);
    if (TS) { fclose(TS); TS = NULL; }

    for (int b = 0; b < nb; b++) {
        double med, p95, mx; rel_stats(W[b].rel, n, &med, &p95, &mx);
        if (W[b].f) {
            FILE *f = W[b].f; FSEEK(f, 0, SEEK_SET);
            uint32_t ver = 3, blk = 128, ent = 1u << B[b], nn = (uint32_t)n, flags = UD_FLAG_DECIMAL, bits = (uint32_t)B[b],
                     hmax = (uint32_t)ud_hmax(B[b]), sfmtw = (uint32_t)sfmt, aln = UP_ALIGN, rsv = 0;
#define UW(ptr, sz, cnt) do { if (fwrite((ptr), (sz), (cnt), f) != (size_t)(cnt)) { fprintf(stderr, "write failed\n"); fclose(f); W[b].f = NULL; remove(W[b].tmpp); rc = 1; goto after_pack; } } while (0)
            UW("NQ2\0", 1, 4); UW(&ver, 4, 1); UW(&blk, 4, 1); UW(&ent, 4, 1); UW(&tw, 8, 1); UW(&tg, 8, 1); UW(&nn, 4, 1);
            for (int i = 0; i < n; i++) { uint64_t g = (uint64_t)T[i].rows * UT[i].ngr; UW(&g, 8, 1); }
            UW(&W[b].gen, 8, 1); UW(&flags, 4, 1);
            UW(&bits, 4, 1); UW(&hmax, 4, 1); UW(&hmax, 4, 1); UW(&sfmtw, 4, 1); UW(&aln, 4, 1); UW(&rsv, 4, 1); UW(&body, 8, 1);
            for (int i = 0; i < n; i++) { uint16_t L = (uint16_t)strlen(T[i].name); uint32_t r = (uint32_t)T[i].rows, c = (uint32_t)T[i].cols, g = UT[i].ngr;
                UW(&L, 2, 1); UW(T[i].name, 1, L); UW(&r, 4, 1); UW(&c, 4, 1); UW(&g, 4, 1);
                UW(&W[b].cofs[i], 8, 1); UW(&W[b].cby[i], 8, 1); UW(&W[b].sofs[i], 8, 1); UW(&W[b].sby[i], 8, 1); }
#undef UW
            if ((uint64_t)FTELL(f) != hdr) { fprintf(stderr, "header size mismatch\n"); fclose(f); W[b].f = NULL; remove(W[b].tmpp); rc = 1; continue; }
            if (FTELL(f) < (long long)body && fwrite(zero, 1, (size_t)(body - hdr), f) != (size_t)(body - hdr)) { fprintf(stderr, "write failed\n"); fclose(f); W[b].f = NULL; remove(W[b].tmpp); rc = 1; continue; }
            FSEEK(f, 0, SEEK_END); uint64_t fsz = (uint64_t)FTELL(f);
            uint64_t want = W[b].sofs[n - 1] + W[b].sby[n - 1];   /* the file ends at the last tensor, per ud_open */
            if (fsz != want) { fprintf(stderr, "file size mismatch on %s (%llu, want %llu)\n", W[b].path, (unsigned long long)fsz, (unsigned long long)want); fclose(f); W[b].f = NULL; remove(W[b].tmpp); rc = 1; continue; }
            if (fclose(f)) { W[b].f = NULL; fprintf(stderr, "could not finish %s\n", W[b].path); rc = 1; continue; }
            W[b].f = NULL;
            if (rename(W[b].tmpp, W[b].path)) { fprintf(stderr, "could not finish %s\n", W[b].path); rc = 1; continue; }
            char mp[1320]; snprintf(mp, sizeof mp, "%smanifest", W[b].path); FILE *M = fopen(mp, "w");
            if (M) { fprintf(M, "nq2-udec-manifest 1\nname %s\nformat UDEC%d\nsfmt %d\ngeneration %016llx\nbits %d\nflags 32\ngroup 128\ntensors %d\nweights %llu\nsource %s\nrel_l2_median %.6f\nrel_l2_p95 %.6f\nrel_l2_max %.6f\n",
                    nm, B[b], sfmt, (unsigned long long)W[b].gen, B[b], n, (unsigned long long)tw, src_desc, med, p95, mx);
                for (int i = 0; i < n; i++) fprintf(M, "tensor %d %s %d %d codes_fnv=%016llx scales_fnv=%016llx rel_l2=%.6f\n", i, T[i].name, T[i].rows, T[i].cols, (unsigned long long)W[b].cfnv[i], (unsigned long long)W[b].sfnv[i], W[b].rel[i]);
                fprintf(M, "end\n"); fclose(M); }
            printf("UDEC%d pack %s\n  generation %016llx  file %llu B (%.3f GiB)\n", B[b], W[b].path, (unsigned long long)W[b].gen, (unsigned long long)fsz, fsz / 1073741824.0);
        } else printf("UDEC%d (stats only)\n", B[b]);
        after_pack: ;
        uint64_t Cb = 0, Sb = 0; double a = 0, d = 0;
        for (int i = 0; i < n; i++) { Cb += W[b].cby[i]; Sb += W[b].sby[i]; }
        for (int c = 0; c < ncls; c++) { a += l2n[b][c]; d += l2d[c]; }
        printf("  tensors %d  weights %llu  COMPLETE BPW %.4f\n", n, (unsigned long long)tw, tw ? (Cb + Sb) * 8.0 / (double)tw : 0.0);
        for (int c = 0; c < ncls; c++) if (cw[c]) printf("  %-18s weight rel L2 %.5f\n", cls_name[c], sqrt(l2n[b][c] / l2d[c]));
        printf("  weight rel L2 (all) %.5f  tensor rel L2 median %.6f  p95 %.6f  max %.6f\n", d > 0 ? sqrt(a / d) : 0.0, med, p95, mx);
    }
    printf("total %.0f s\n", now_s() - t0);
    /* exit-path cleanup (code review 2026-12-10): release every heap block main
     * still owns, so a LeakSanitizer build reports nothing on a successful run.
     * Behavior is unchanged: all output was written and closed above. */
    if (have_cp) nemo_checkpoint_close(&cp);
    if (have_sp) { free(SP.t); }
    free(T); free(UT); free(dn_t); free(l2n); free(l2d); free(cw);
    for (int b = 0; b < nb; b++) { free(W[b].cofs); free(W[b].sofs); free(W[b].cby); free(W[b].sby); free(W[b].cfnv); free(W[b].sfnv); free(W[b].rel); free(W[b].sse); free(bsse[b]); free(bcd[b]); free(bsc[b]); }
    free(bbad); free(raw); free(bw); free(src_cd); free(src_sc);
    return rc;
fail:
    for (int q = 0; q < nb; q++) if (W[q].f) { fclose(W[q].f); W[q].f = NULL; remove(W[q].tmpp); }
    if (TS) fclose(TS);
    if (spf) fclose(spf);
    if (have_cp) nemo_checkpoint_close(&cp);
    if (have_sp) { free(SP.t); }
    free(T); free(UT); free(dn_t); free(l2n); free(l2d); free(cw);
    for (int b = 0; b < nb; b++) { free(W[b].cofs); free(W[b].sofs); free(W[b].cby); free(W[b].sby); free(W[b].cfnv); free(W[b].sfnv); free(W[b].rel); free(W[b].sse); free(bsse[b]); free(bcd[b]); free(bsc[b]); }
    free(bbad); free(raw); free(bw); free(src_cd); free(src_sc);
    return 1;
}
