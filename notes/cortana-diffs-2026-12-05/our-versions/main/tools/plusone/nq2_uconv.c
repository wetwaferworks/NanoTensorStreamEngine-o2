/* nq2_uconv.c - write Little Nemo U4 / U6 / U8 packs with the Ozaki II conversion candidates (u_conv.h), and measure
 * the occupied bf16 lattice. The packs are the same format nq2_upack writes (.nq2 v3, flags 8, f16 scale per 128
 * weights); only the scale choice per group changes, so every reader and DTC lane reads them unchanged.
 *
 *   --recipe absmax          (default) the U recipe itself: the output is byte-identical to nq2_upack's packs.
 *   --recipe R               one recipe for every tensor: search, noclip, lattice, neg, joined with '+' (u_conv.h).
 *   --pool R1,R2,...         best in pool, per tensor: absmax is always member 0, and a tensor moves off it only when
 *                            another member lowers its squared weight error by at least --min-gain (default 0.01 = 1%).
 * One read of the checkpoint feeds every width in --bits. Outputs are written as NAME.tmp and renamed at the end; the
 * writer refuses when NAME or NAME.tmp exists. Rows with NaN or Inf are refused.
 * --clip-bound N:STEPS:GAIN sets the clip bound of search (u_conv.h, uc_try): at most N clipped weights per 128-weight
 *                          group, none by more than STEPS steps beyond its end level, and only for at least GAIN less
 *                          squared error than the best scale that clips nothing (default 1:0.25:0.10; noclip clips nothing).
 *                          Clipping is counted per width and member on stdout and in --tsv.
 * Reports: --tsv (per tensor and width: recipe, error against bf16, gain over absmax, groups changed),
 *          --lattice-tsv (per tensor: occupied mantissa values, low-bit zero fractions, groups whose lattice fits each grid),
 *          --price-mixed (what a per-tensor width choice would buy: a costing table only, not a pack; memo 2.7).
 * --verify-against DIR compares every converted tensor with DIR/NAME-u<b>.nq2 byte for byte (with --stats-only, no
 * pack is written, so a few tensors can be checked cheaply with --max-tensors).
 * The CUDA lane (built with -DNQ2_GPU, accel/build-gpuconv.bat): the scale search runs on the GPU and every group
 * is finished by the CPU code below, so packs and logs are byte-identical to the CPU path (accel/src/gc_kernels.cu
 * says why; docs/GPU-QUANTIZER.md has the parity runs). It is on by default in that build; --no-gpu turns it off,
 * --gpu-device N picks the device, --gpu-verify also runs the CPU search and compares every tensor's codes, scales
 * and counters (exit 4 on any difference). Without a usable GPU the converter says so and runs on the CPU.
 * --tensor-stride S and --row-sample N (stats only) take every S-th tensor and N evenly spaced rows of each, for cheap
 * pool statistics; the error ratios they print are estimates over that sample, and say so.
 * Architectures (tables below, "architecture tables"): nemotron-h (Little Nemo, the default name nemo9b) and muse-glimmer
 * (Meta Muse Glimmer 30B, default name muse-glimmer-30b). --arch picks one; without it the converter probes the checkpoint
 * for each table's first tensor and says which it found. A table lists the tensors a pack holds, their order and their
 * class; everything else (embeddings, output head, norms, the vision tower) stays in the original safetensors, the same
 * rule Little Nemo has always had (docs/GLIMMER-CONVERSION.md). The Nemotron-H table writes the packs on record byte for byte.
 * usage: nq2_uconv --ckpt DIR (--out-dir DIR | --stats-only) [--arch nemotron-h|muse-glimmer] [--bits 4,6,8] [--name nemo9b] [--recipe R | --pool LIST]
 *                  [--min-gain G] [--window LO:HI] [--clip-bound N:STEPS:GAIN] [--threads T] [--tsv F] [--lattice-tsv F] [--price-mixed F]
 *                  [--max-tensors N] [--verify-against DIR] [--no-gpu | --gpu-verify] [--gpu-device N] [--no-prefetch]
 * Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "loader.h"
#include "forward.h"
#include "u_conv.h"
#include "pk_thr.h"
#ifdef NQ2_GPU
#include <stddef.h>
#include "gc_cuda.h"
#include "gc_prefetch.h"
_Static_assert(sizeof(gc_pick) == sizeof(uc_pick) && offsetof(gc_pick, hc) == offsetof(uc_pick, hc) && offsetof(gc_pick, snc) == offsetof(uc_pick, snc)
    && offsetof(gc_pick, sc) == offsetof(uc_pick, sc) && offsetof(gc_pick, flags) == offsetof(uc_pick, flags) && GC_PICK_CLIP == UC_PICK_CLIP && GC_PICK_CPU == UC_PICK_CPU, "gc_pick and uc_pick must match");
#endif
#ifdef _WIN32
#define FSEEK _fseeki64
#define FTELL _ftelli64
#else
#define FSEEK fseeko
#define FTELL ftello
#endif
#define MAXT 512   /* tensors per pack: the largest table is Muse Glimmer's 52 layers x 8 */
#define MAXE 8
static double now_s(void) { struct timespec t; timespec_get(&t, TIME_UTC); return t.tv_sec + 1e-9 * t.tv_nsec; }
/* ---- architecture tables ------------------------------------------------------------------------------------
 * A pack holds the dense projection tensors, in layer order; which tensors those are is data, one table per model
 * family. A slot says which layer kinds have the tensor ("kinds"), its name (%d is the layer) and its class (the
 * index into the table's class names, for the per-class error lines). A new family is a new table and nothing else.
 * Slot order within a layer is the order the tensors are written, so it is part of the pack: never reorder a table
 * that has packs on record. Kept out of every table, on purpose: embeddings and the output head (Little Nemo has always
 * kept them in bf16: the head is the largest tensor and the least tolerant of rounding, and a lookup table gains
 * nothing from a matmul kernel), norms and biases (tiny), and the vision tower. */
#define MAXCLS 8
typedef struct { const char *kinds, *fmt; int cls; } arch_slot;
typedef struct {
    const char *id, *default_name; int layers; char (*kind)(int layer);
    const arch_slot *slot; int nslot; int ncls; const char *cls_name[MAXCLS];
} arch_desc;
/* Nemotron-H (Little Nemo, NVIDIA Nemotron Nano 9B v2): kinds M (Mamba), - (MLP), * (attention) from nemo_layer_type */
static const arch_slot NEMOTRON_H_SLOTS[] = {
    {"M", "backbone.layers.%d.mixer.in_proj.weight", 0},  {"M", "backbone.layers.%d.mixer.out_proj.weight", 1},
    {"-", "backbone.layers.%d.mixer.up_proj.weight", 2},  {"-", "backbone.layers.%d.mixer.down_proj.weight", 3},
    {"*", "backbone.layers.%d.mixer.q_proj.weight", 4},   {"*", "backbone.layers.%d.mixer.k_proj.weight", 4},
    {"*", "backbone.layers.%d.mixer.v_proj.weight", 4},   {"*", "backbone.layers.%d.mixer.o_proj.weight", 4},
};
/* Muse Glimmer 30B (meta-models/Muse-Glimmer-30B): 52 identical dense layers (kind G). Attention is grouped-query with a
 * gate (q/k/v/o plus gate_proj), the MLP is SwiGLU. Local and global layers have the same tensors, so one kind serves. */
#define GLIMMER_LAYERS 52
static char glimmer_kind(int l) { return l >= 0 && l < GLIMMER_LAYERS ? 'G' : '?'; }
static const arch_slot MUSE_GLIMMER_SLOTS[] = {
    {"G", "model.language_model.layers.%d.self_attn.q_proj.weight", 0},    {"G", "model.language_model.layers.%d.self_attn.k_proj.weight", 0},
    {"G", "model.language_model.layers.%d.self_attn.v_proj.weight", 0},    {"G", "model.language_model.layers.%d.self_attn.o_proj.weight", 0},
    {"G", "model.language_model.layers.%d.self_attn.gate_proj.weight", 1}, {"G", "model.language_model.layers.%d.mlp.gate_proj.weight", 2},
    {"G", "model.language_model.layers.%d.mlp.up_proj.weight", 3},         {"G", "model.language_model.layers.%d.mlp.down_proj.weight", 4},
};
#define NSLOT(a) ((int)(sizeof(a) / sizeof((a)[0])))
static const arch_desc ARCHS[] = {
    {"nemotron-h", "nemo9b", NEMO_LAYERS, nemo_layer_type, NEMOTRON_H_SLOTS, NSLOT(NEMOTRON_H_SLOTS), 5,
        {"mamba in_proj", "mamba out_proj", "mlp up_proj", "mlp down_proj", "attention q/k/v/o"}},
    {"muse-glimmer", "muse-glimmer-30b", GLIMMER_LAYERS, glimmer_kind, MUSE_GLIMMER_SLOTS, NSLOT(MUSE_GLIMMER_SLOTS), 5,
        {"attention q/k/v/o", "attention gate", "mlp gate_proj", "mlp up_proj", "mlp down_proj"}},
};
#define NARCH ((int)(sizeof ARCHS / sizeof ARCHS[0]))
/* the name of a table's first tensor (layer 0, first slot that exists there), for probing a checkpoint */
static int arch_probe_name(const arch_desc *A, char *buf, size_t cap) {
    char k = A->kind(0);
    for (int s = 0; s < A->nslot; s++) if (k && strchr(A->slot[s].kinds, k)) { snprintf(buf, cap, A->slot[s].fmt, 0); return 0; }
    return -1;
}
typedef struct { char name[160]; int rows, cols, cls; } tdesc;
static uint64_t al(uint64_t x) { return (x + UP_ALIGN - 1) / UP_ALIGN * UP_ALIGN; }
static int exists(const char *p) { FILE *f = fopen(p, "rb"); if (f) { fclose(f); return 1; } return 0; }
/* the pack's tensor list for one architecture: every slot of every layer, in layer then slot order, each looked up in the
 * checkpoint (missing, not bf16, or not a matrix is a named refusal). Returns the count, or -1. */
static int build_table(const arch_desc *A, const nemo_checkpoint *cp, tdesc *T, int cap) {
    int n = 0;
    for (int l = 0; l < A->layers; l++) { char k = A->kind(l);
        for (int s = 0; s < A->nslot; s++) { const arch_slot *S = &A->slot[s]; if (!k || !strchr(S->kinds, k)) continue;
            if (n >= cap) { fprintf(stderr, "more than %d tensors for %s\n", cap, A->id); return -1; }
            snprintf(T[n].name, sizeof T[n].name, S->fmt, l);
            const nemo_tensor_info *ti = nemo_find(cp, T[n].name); if (!ti || !ti->is_bf16) { fprintf(stderr, "%s missing or not bf16\n", T[n].name); return -1; }
            if (ti->ndim != 2 || ti->shape[0] == 0 || ti->shape[1] == 0 || ti->shape[0] > 0x7fffffffu || ti->shape[1] > 0x7fffffffu) { fprintf(stderr, "%s is not a matrix of a size the pack header can hold\n", T[n].name); return -1; }
            T[n].cols = (int)ti->shape[ti->ndim - 1]; T[n].rows = (int)(ti->count / (uint64_t)T[n].cols); T[n].cls = S->cls; n++; } }
    return n;
}

typedef struct { const uc_opts *o; const float *w; int C, NG; uint8_t *cd; uint16_t *sc; uc_stats *st; int *bad; const uc_pick *pk; } job;
static void run_rows(void *p, long lo, long hi) {
    job *J = p; int GB = up_gbytes(J->o->bits);
    for (long r = lo; r < hi; r++) {
        const float *wr = J->w + (size_t)r * J->C; if (!up_row_ok(wr, J->C)) { J->bad[r] = 1; continue; }
        memset(&J->st[r], 0, sizeof(uc_stats));
        uc_quant_row_pk(J->o, wr, J->C, J->cd + (size_t)r * J->NG * GB, J->sc + (size_t)r * J->NG, &J->st[r], J->pk ? J->pk + (size_t)r * J->NG : NULL);
    }
}
/* one tensor's load: the floats, the evenly spaced row sample (--row-sample) and the norm, in this order on every
 * path (the CUDA-lane build may run it on the reader thread of gc_prefetch.h, one tensor ahead) */
typedef struct { const nemo_checkpoint *cp; const char *name; int R, C, rsample; float *w; double dn, rscale; } tload;
static void load_tensor(void *p) {
    tload *L = p; L->w = NULL; L->dn = 0; L->rscale = 1.0;
    const nemo_tensor_info *ti = nemo_find(L->cp, L->name); float *w = ti ? nemo_load_f32(L->cp, ti) : NULL; if (!w) return;
    int R = L->R, C = L->C; double dn = 0;
    if (L->rsample > 0 && L->rsample < R) {   /* evenly spaced rows, for cheap statistics */
        for (int r = 0; r < L->rsample; r++) memmove(w + (size_t)r * C, w + (size_t)((long long)r * R / L->rsample) * C, (size_t)C * 4);
        L->rscale = (double)R / L->rsample; R = L->rsample; }
    for (size_t k = 0; k < (size_t)R * C; k++) dn += (double)w[k] * w[k];
    L->R = R; L->dn = dn; L->w = w;
}
typedef struct { uc_lat *L; const float *w; int C; } ljob;
static void run_lat(void *p, long lo, long hi) { ljob *J = p; for (long r = lo; r < hi; r++) uc_lat_row(&J->L[r], J->w + (size_t)r * J->C, J->C); }

int main(int argc, char **argv) {
#ifdef NQ2_GPU
    double tm0 = now_s();
#endif
    const char *ckpt = NULL, *odir = NULL, *bl = "4,6,8", *nm = NULL, *archn = NULL, *recipe = "absmax", *pool = NULL, *tsv = NULL, *ltsv = NULL, *ptsv = NULL, *vdir = NULL, *win = NULL, *clip = NULL;
    int nt = 4, stats = 0, maxt = 1 << 30, tstride = 1, rsample = 0; double min_gain = 0.01;
#ifdef NQ2_GPU
    int gpu = 1, gpu_asked = 0, gpu_verify = 0, gpu_dev = 0, prefetch = 1;
#endif
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i]; const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--ckpt") && v) { ckpt = v; i++; } else if (!strcmp(a, "--out-dir") && v) { odir = v; i++; }
        else if (!strcmp(a, "--bits") && v) { bl = v; i++; } else if (!strcmp(a, "--name") && v) { nm = v; i++; } else if (!strcmp(a, "--arch") && v) { archn = v; i++; }
        else if (!strcmp(a, "--recipe") && v) { recipe = v; i++; } else if (!strcmp(a, "--pool") && v) { pool = v; i++; }
        else if (!strcmp(a, "--min-gain") && v) { min_gain = atof(v); i++; } else if (!strcmp(a, "--window") && v) { win = v; i++; }
        else if (!strcmp(a, "--clip-bound") && v) { clip = v; i++; }
        else if (!strcmp(a, "--threads") && v) { nt = atoi(v); i++; } else if (!strcmp(a, "--tsv") && v) { tsv = v; i++; }
        else if (!strcmp(a, "--lattice-tsv") && v) { ltsv = v; i++; } else if (!strcmp(a, "--price-mixed") && v) { ptsv = v; i++; }
        else if (!strcmp(a, "--max-tensors") && v) { maxt = atoi(v); i++; } else if (!strcmp(a, "--verify-against") && v) { vdir = v; i++; }
        else if (!strcmp(a, "--tensor-stride") && v) { tstride = atoi(v); i++; } else if (!strcmp(a, "--row-sample") && v) { rsample = atoi(v); i++; }
        else if (!strcmp(a, "--stats-only")) stats = 1;
#ifdef NQ2_GPU
        else if (!strcmp(a, "--no-gpu")) gpu = 0; else if (!strcmp(a, "--no-prefetch")) prefetch = 0; else if (!strcmp(a, "--gpu")) { gpu = 1; gpu_asked = 1; }
        else if (!strcmp(a, "--gpu-verify")) { gpu = 1; gpu_asked = 1; gpu_verify = 1; } else if (!strcmp(a, "--gpu-device") && v) { gpu_dev = atoi(v); gpu_asked = 1; i++; }
#else
        else if (!strcmp(a, "--no-gpu")) {} else if (!strcmp(a, "--gpu") || !strcmp(a, "--gpu-verify") || !strcmp(a, "--gpu-device") || !strcmp(a, "--no-prefetch")) { fprintf(stderr, "%s: this build has no CUDA lane (build it with accel/build-gpuconv.bat)\n", a); return 2; }
#endif
        else { fprintf(stderr, "usage: nq2_uconv --ckpt DIR (--out-dir DIR | --stats-only) [--arch nemotron-h|muse-glimmer] [--bits 4,6,8] [--name N] [--recipe R | --pool LIST] [--min-gain G] [--window LO:HI] [--clip-bound N:STEPS:GAIN] [--threads T] [--tsv F] [--lattice-tsv F] [--price-mixed F] [--max-tensors N] [--tensor-stride S] [--row-sample N] [--verify-against DIR] [--no-gpu | --gpu-verify] [--gpu-device N] [--no-prefetch]\n"); return 2; }
    }
    if ((tstride > 1 || rsample > 0) && !stats) { fprintf(stderr, "--tensor-stride and --row-sample are for --stats-only (a pack must hold every row of every tensor)\n"); return 2; }
    if ((tstride > 1 || rsample > 0) && vdir) { fprintf(stderr, "--verify-against compares whole tensors; drop --tensor-stride / --row-sample\n"); return 2; }
    if (!ckpt || (!odir && !stats)) { fprintf(stderr, "need --ckpt and --out-dir (or --stats-only)\n"); return 2; }
    int B[3], nb = 0; for (const char *p = bl; *p && nb < 3;) { int v = atoi(p); if (v != 4 && v != 6 && v != 8) { fprintf(stderr, "bits must be 4, 6 or 8\n"); return 2; } B[nb++] = v; while (*p && *p != ',') p++; if (*p) p++; }
    /* the recipe entries, per width (neg is dropped at U8 with a note, never silently) */
    char ename[MAXE][64]; int ne = 0; char why[256];
    if (pool) { snprintf(ename[ne++], 64, "absmax"); char buf[512]; snprintf(buf, sizeof buf, "%s", pool);
        for (char *t = strtok(buf, ","); t; t = strtok(NULL, ",")) { if (!strcmp(t, "absmax")) continue; if (ne >= MAXE) { fprintf(stderr, "at most %d pool members\n", MAXE); return 2; } snprintf(ename[ne++], 64, "%s", t); } }
    else snprintf(ename[ne++], 64, "%s", recipe);
    uc_opts E[3][MAXE]; int eok[3][MAXE];
    for (int b = 0; b < nb; b++) for (int e = 0; e < ne; e++) {
        eok[b][e] = uc_parse(&E[b][e], B[b], ename[e], why, sizeof why) == 0;
        if (eok[b][e] && win) { float lo = 0, hi = 0; if (sscanf(win, "%f:%f", &lo, &hi) != 2) { fprintf(stderr, "--window wants LO:HI\n"); return 2; } E[b][e].win_lo = lo; E[b][e].win_hi = hi;
            if (uc_check(&E[b][e], why, sizeof why)) { fprintf(stderr, "%s\n", why); return 2; } }
        if (eok[b][e] && clip && !E[b][e].noclip) { int cn = 0; float cs = 0, cg = 0; if (sscanf(clip, "%d:%f:%f", &cn, &cs, &cg) != 3) { fprintf(stderr, "--clip-bound wants COUNT:STEPS:GAIN, e.g. 1:0.25:0.10\n"); return 2; }
            E[b][e].clip_max_count = cn; E[b][e].clip_max_steps = cs; E[b][e].clip_min_gain = cg;
            if (uc_check(&E[b][e], why, sizeof why)) { fprintf(stderr, "%s\n", why); return 2; } }
        if (!eok[b][e]) { if (!pool) { fprintf(stderr, "recipe %s at U%d: %s\n", ename[e], B[b], why); return 2; } fprintf(stderr, "note: pool member %s skipped at U%d (%s)\n", ename[e], B[b], why); }
    }
    nemo_checkpoint cp; if (nemo_checkpoint_open(&cp, ckpt)) { fprintf(stderr, "cannot open checkpoint %s\n", ckpt); return 1; }
#ifdef NQ2_GPU
    int any_search = 0; for (int b = 0; b < nb; b++) for (int e = 0; e < ne; e++) if (eok[b][e] && uc_any(&E[b][e])) any_search = 1;
    if (gpu && any_search) { char gw[1100];
        if (gc_init(gpu_dev, gw, sizeof gw)) { if (gpu_asked) { fprintf(stderr, "--gpu: %s\n", gw); return 1; } fprintf(stderr, "note: no CUDA lane (%s); the search runs on the CPU\n", gw); gpu = 0; }
        else { gc_set_threads(nt); fprintf(stderr, "CUDA lane: %s%s%s\n", gc_device_name(), gpu_verify ? " (verifying every tensor against the CPU search)" : "", prefetch ? "; reading the next tensor ahead" : ""); } }
    else gpu = 0;
    uint64_t gv_same = 0, gv_diff = 0, g_fail = 0; double tp_load = 0, tp_finish = 0, tp_lane = 0, tp_iter = 0;
    int pf_on = gpu && prefetch, pf_i = -1; gc_pf pf = {0}; tload pf_ld;   /* the reader thread for the next tensor (CUDA-lane runs only) */
#endif
    /* the architecture: --arch, or the table whose first tensor the checkpoint holds */
    const arch_desc *A = NULL;
    if (archn) { for (int q = 0; q < NARCH; q++) if (!strcmp(archn, ARCHS[q].id)) A = &ARCHS[q];
        if (!A) { fprintf(stderr, "unknown --arch %s (known:", archn); for (int q = 0; q < NARCH; q++) fprintf(stderr, " %s", ARCHS[q].id); fprintf(stderr, ")\n"); return 2; } }
    else { for (int q = 0; q < NARCH; q++) { char pn[160]; if (!arch_probe_name(&ARCHS[q], pn, sizeof pn) && nemo_find(&cp, pn)) { A = &ARCHS[q]; break; } }
        if (!A) { fprintf(stderr, "%s holds no tensor of a known architecture (known:", ckpt); for (int q = 0; q < NARCH; q++) fprintf(stderr, " %s", ARCHS[q].id); fprintf(stderr, "); name one with --arch\n"); return 1; } }
    if (!nm) nm = A->default_name;
    fprintf(stderr, "architecture: %s (%d layers, %d table slots)%s\n", A->id, A->layers, A->nslot, archn ? "" : ", found by probing the checkpoint");
    static tdesc T[MAXT]; int n = build_table(A, &cp, T, MAXT); if (n < 0) return 1;
    if (n > maxt) { if (!stats) { fprintf(stderr, "--max-tensors needs --stats-only (a pack must hold every tensor)\n"); return 2; } n = maxt; }
    up_pack VP[3]; int vok[3] = {0};
    if (vdir) for (int b = 0; b < nb; b++) { char vp[1300]; snprintf(vp, sizeof vp, "%s/%s-u%d.nq2", vdir, nm, B[b]); if (up_open(&VP[b], vp, why, sizeof why)) { fprintf(stderr, "verify: %s\n", why); return 1; } vok[b] = 1; }
    /* container header (same layout as nq2_upack) */
    uint64_t hdr = 4 + 4 * 3 + 8 * 2 + 4 + 8ull * n + 8 + 4 + 4 * 6 + 8; for (int i = 0; i < n; i++) hdr += 2 + strlen(T[i].name) + 4 * 3 + 8 * 4;
    uint64_t body = al(hdr), tw = 0, tg = 0;
    for (int i = 0; i < n; i++) { tw += (uint64_t)T[i].rows * T[i].cols; tg += (uint64_t)T[i].rows * ((T[i].cols + 127) / 128); }
    FILE *F[3] = {0}; uint64_t gen[3], pos[3]; static uint64_t cofs[3][MAXT], sofs[3][MAXT], cby[3][MAXT], sby[3][MAXT], cfnv[3][MAXT], sfnv[3][MAXT];
    static int chosen[3][MAXT]; static double tsse[3][MAXT], tbytes[3][MAXT]; static uc_stats tst[3][MAXT];
    char path[3][1300], tmpp[3][1310], tag[3][80];
    for (int b = 0; b < nb; b++) {
        if (pool) snprintf(tag[b], sizeof tag[b], "-pool"); else if (!uc_any(&E[b][0])) tag[b][0] = 0; else { char r[64]; uc_name(&E[b][0], r, sizeof r); for (char *c = r; *c; c++) if (*c == '+') *c = '-'; snprintf(tag[b], sizeof tag[b], "-%s", r); }
        if (stats) continue;
        snprintf(path[b], sizeof path[b], "%s/%s-u%d%s.nq2", odir, nm, B[b], tag[b]); snprintf(tmpp[b], sizeof tmpp[b], "%s.tmp", path[b]);
        if (exists(path[b]) || exists(tmpp[b])) { fprintf(stderr, "refusing: %s or its .tmp already exists\n", path[b]); return 1; }
        F[b] = fopen(tmpp[b], "wb+"); if (!F[b]) { fprintf(stderr, "cannot write %s\n", tmpp[b]); return 1; }
    }
    for (int b = 0; b < nb; b++) {
        gen[b] = UP_FNV0; gen[b] = up_fnv(gen[b], "NQ2U", 4); uint32_t bb = (uint32_t)B[b], nn = (uint32_t)n; gen[b] = up_fnv(gen[b], &bb, 4); gen[b] = up_fnv(gen[b], &nn, 4);
        for (int i = 0; i < n; i++) { uint32_t r = (uint32_t)T[i].rows, c = (uint32_t)T[i].cols; gen[b] = up_fnv(gen[b], T[i].name, strlen(T[i].name)); gen[b] = up_fnv(gen[b], &r, 4); gen[b] = up_fnv(gen[b], &c, 4); }
        pos[b] = body;
    }
    FILE *TS = tsv ? fopen(tsv, "w") : NULL, *LT = ltsv ? fopen(ltsv, "w") : NULL;
    if ((tsv && !TS) || (ltsv && !LT)) { fprintf(stderr, "cannot write a report file\n"); return 1; }
    if (TS) fprintf(TS, "tensor\tclass\trows\tcols\tbits\tmember\trel_l2\trel_l2_absmax\tgain\tgroups\tchanged\tby_search\tby_lattice\tneg_groups\texact_groups\tclip_groups\tclip_weights\tclip_steps_max\tclip_rel_max\tbest_so_far\n");
    if (LT) fprintf(LT, "tensor\tclass\tweights\tzeros\toccupied_mantissas_of_128\tmantissa_entropy_bits\tlow1_zero\tlow2_zero\tlow3_zero\tlow4_zero\tgroups\tgroups_exact_on_U4\tgroups_exact_on_U6\tgroups_exact_on_U8\n");
    double l2n[3][MAXCLS] = {{0}}, l2b[3][MAXCLS] = {{0}}, l2d[MAXCLS] = {0}; uint64_t cw[MAXCLS] = {0}, ccb[3][MAXCLS] = {{0}}, csb[3][MAXCLS] = {{0}}; uc_stats tot[3][MAXE]; memset(tot, 0, sizeof tot);
    int vsame[3] = {0}, vdiff[3] = {0}, moved[3] = {0}; double t0 = now_s(); static const uint8_t zero[UP_ALIGN];
    uc_lat Lall; memset(&Lall, 0, sizeof Lall);
    for (int i = 0; i < n; i++) {
        if (tstride > 1 && i % tstride) continue;
#ifdef NQ2_GPU
        double tq0 = now_s(), tqi = tq0;
#endif
        tload LD = {&cp, T[i].name, T[i].rows, T[i].cols, rsample, NULL, 0, 1.0};
#ifdef NQ2_GPU
        if (pf_on) {   /* the reader already holds this tensor (or starts on it now, for the first one) */
            if (pf_i != i) { pf_ld = LD; gc_pf_start(&pf, load_tensor, &pf_ld); }
            gc_pf_join(&pf); LD = pf_ld; pf_i = -1;
            int nx = i + 1; if (tstride > 1) while (nx < n && nx % tstride) nx++;
            if (nx < n) { tload N = {&cp, T[nx].name, T[nx].rows, T[nx].cols, rsample, NULL, 0, 1.0}; pf_ld = N; pf_i = nx; gc_pf_start(&pf, load_tensor, &pf_ld); }
        } else
#endif
        load_tensor(&LD);
        float *w = LD.w; if (!w) { fprintf(stderr, "load %s failed\n", T[i].name); return 1; }
        int R = LD.R, C = T[i].cols, NG = (C + 127) / 128; double dn = LD.dn, rscale = LD.rscale;
        l2d[T[i].cls] += dn; cw[T[i].cls] += (uint64_t)R * C;
        int *bad = calloc(R, sizeof(int)); uc_stats *st = malloc((size_t)R * sizeof(uc_stats));
#ifdef NQ2_GPU
        tp_load += now_s() - tq0; tq0 = now_s();
        int gres = gpu && gc_set_tensor(w, R, C) == 0; if (gpu && !gres) g_fail++;
        tp_lane += now_s() - tq0;
        uc_pick *pick = gres ? malloc((size_t)R * NG * sizeof(uc_pick)) : NULL; if (gres && !pick) { fprintf(stderr, "out of memory\n"); return 1; }
#endif
        if (LT) { uc_lat *L = calloc(R, sizeof(uc_lat)); ljob J = {L, w, C}; pk_parallel(nt, R, run_lat, &J); uc_lat S; memset(&S, 0, sizeof S);
            for (int r = 0; r < R; r++) { S.n += L[r].n; S.zeros += L[r].zeros; for (int m = 0; m < 128; m++) S.mant[m] += L[r].mant[m]; for (int z = 0; z < 8; z++) S.lowz[z] += L[r].lowz[z]; S.groups += L[r].groups; for (int g = 0; g < 3; g++) S.grp_on_grid[g] += L[r].grp_on_grid[g]; }
            double nz = (double)(S.n - S.zeros); if (nz <= 0) nz = 1;
            fprintf(LT, "%s\t%s\t%llu\t%llu\t%d\t%.3f\t%.4f\t%.4f\t%.4f\t%.4f\t%llu\t%.5f\t%.5f\t%.5f\n", T[i].name, A->cls_name[T[i].cls], (unsigned long long)S.n, (unsigned long long)S.zeros, uc_lat_occupied(&S), uc_lat_entropy(&S),
                S.lowz[1] / nz, S.lowz[2] / nz, S.lowz[3] / nz, S.lowz[4] / nz, (unsigned long long)S.groups, S.grp_on_grid[0] / (double)S.groups, S.grp_on_grid[1] / (double)S.groups, S.grp_on_grid[2] / (double)S.groups);
            Lall.n += S.n; Lall.zeros += S.zeros; for (int m = 0; m < 128; m++) Lall.mant[m] += S.mant[m]; for (int z = 0; z < 8; z++) Lall.lowz[z] += S.lowz[z]; Lall.groups += S.groups; for (int g = 0; g < 3; g++) Lall.grp_on_grid[g] += S.grp_on_grid[g];
            free(L); }
        for (int b = 0; b < nb; b++) {
            int GB = up_gbytes(B[b]); size_t cb = (size_t)R * NG * GB, sb = (size_t)R * NG * 2;
            uint8_t *bc = NULL; uint16_t *bs = NULL; double bsse = 0, base = 0; int be = -1;
            for (int e = 0; e < ne; e++) {
                if (!eok[b][e]) continue;
                uint8_t *cd = malloc(cb); uint16_t *sc = malloc(sb); if (!cd || !sc) { fprintf(stderr, "out of memory\n"); return 1; }
                job J = {&E[b][e], w, C, NG, cd, sc, st, bad, NULL};
#ifdef NQ2_GPU
                if (gres && uc_any(&E[b][e])) { const uc_opts *o = &E[b][e]; int qm = up_qmax(o->bits);
                    gc_uopt go = {qm, o->neg ? -(qm + 1) : -qm, o->search, o->lattice, o->neg && !o->search, o->clip_max_count, o->clip_max_steps, o->win_lo, o->win_hi};
                    double tq1 = now_s();
                    if (gc_upick(&go, (gc_pick *)pick) == 0) J.pk = pick; else { g_fail++; fprintf(stderr, "note: CUDA lane failed on %s; this member runs on the CPU\n", T[i].name); }
                    tp_lane += now_s() - tq1; }
                if (J.pk && gpu_verify) {   /* the CPU search into separate buffers, compared byte for byte */
                    uint8_t *cd2 = malloc(cb); uint16_t *sc2 = malloc(sb); uc_stats *st2 = malloc((size_t)R * sizeof(uc_stats)); if (!cd2 || !sc2 || !st2) { fprintf(stderr, "out of memory\n"); return 1; }
                    job J2 = J; J2.cd = cd2; J2.sc = sc2; J2.st = st2; J2.pk = NULL; pk_parallel(nt, R, run_rows, &J2); pk_parallel(nt, R, run_rows, &J);
                    int same = !memcmp(cd, cd2, cb) && !memcmp(sc, sc2, sb); for (int r = 0; r < R && same; r++) if (!bad[r] && memcmp(&st[r], &st2[r], sizeof(uc_stats))) same = 0;
                    if (same) gv_same++; else { gv_diff++; fprintf(stderr, "GPU VERIFY: %s U%d %s differs from the CPU search\n", T[i].name, B[b], ename[e]); }
                    free(cd2); free(sc2); free(st2);
                } else { double tq2 = now_s(); pk_parallel(nt, R, run_rows, &J); tp_finish += now_s() - tq2; }
#else
                pk_parallel(nt, R, run_rows, &J);
#endif
                uc_stats S; memset(&S, 0, sizeof S); for (int r = 0; r < R; r++) { if (bad[r]) { fprintf(stderr, "%s row %d has a NaN or Inf weight; refusing\n", T[i].name, r); for (int q = 0; q < nb; q++) if (F[q]) { fclose(F[q]); remove(tmpp[q]); } return 1; } uc_stats_add(&S, &st[r]); }
                uc_stats_add(&tot[b][e], &S); if (be < 0) base = S.sse_base;
                int take = be < 0 || (pool ? (S.sse < bsse && (base - S.sse) >= min_gain * base) : 0);
                if (TS) fprintf(TS, "%s\t%s\t%d\t%d\t%d\t%s\t%.6f\t%.6f\t%.5f\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t", T[i].name, A->cls_name[T[i].cls], R, C, B[b], ename[e], sqrt(S.sse / (dn > 0 ? dn : 1)), sqrt(S.sse_base / (dn > 0 ? dn : 1)),
                    S.sse_base > 0 ? 1.0 - S.sse / S.sse_base : 0.0, (unsigned long long)S.groups, (unsigned long long)S.changed, (unsigned long long)S.by_search, (unsigned long long)S.by_lattice, (unsigned long long)S.neg_groups, (unsigned long long)S.exact_groups);
                if (TS) fprintf(TS, "%llu\t%llu\t%.4f\t%.5f\t", (unsigned long long)S.clip_groups, (unsigned long long)S.clip_weights, S.clip_steps_max, S.clip_rel_max);
                if (take) { free(bc); free(bs); bc = cd; bs = sc; bsse = S.sse; be = e; tst[b][i] = S; } else { free(cd); free(sc); }
                if (TS) fprintf(TS, "%s\n", take ? "yes" : "no");
            }
            chosen[b][i] = be; tsse[b][i] = bsse * rscale; tbytes[b][i] = (double)(cb + sb) * rscale; if (be > 0) moved[b]++;
            l2n[b][T[i].cls] += bsse; l2b[b][T[i].cls] += base;
            if (vok[b]) { const up_tensor *vt = up_find(&VP[b], T[i].name); int same = 0;
                if (vt && vt->cbytes == cb && vt->sbytes == sb) { FILE *vf = fopen(VP[b].path, "rb"); uint8_t *tc = malloc(cb); uint16_t *ts = malloc(sb);
                    if (vf && !FSEEK(vf, (long long)vt->coff, SEEK_SET) && fread(tc, 1, cb, vf) == cb && !FSEEK(vf, (long long)vt->soff, SEEK_SET) && fread(ts, 1, sb, vf) == sb) same = !memcmp(tc, bc, cb) && !memcmp(ts, bs, sb);
                    if (vf) fclose(vf); free(tc); free(ts); }
                if (same) vsame[b]++; else vdiff[b]++; }
            cfnv[b][i] = up_fnv(UP_FNV0, bc, cb); sfnv[b][i] = up_fnv(UP_FNV0, bs, sb);
            gen[b] = up_fnv(gen[b], bc, cb); gen[b] = up_fnv(gen[b], bs, sb);
            ccb[b][T[i].cls] += cb; csb[b][T[i].cls] += sb;
            if (F[b]) {
                cofs[b][i] = pos[b]; cby[b][i] = cb; sofs[b][i] = al(pos[b] + cb); sby[b][i] = sb; pos[b] = al(sofs[b][i] + sb);
                if (FSEEK(F[b], (long long)cofs[b][i], SEEK_SET) || fwrite(bc, 1, cb, F[b]) != cb) { fprintf(stderr, "write failed\n"); return 1; }
                if (sofs[b][i] > cofs[b][i] + cb) fwrite(zero, 1, sofs[b][i] - cofs[b][i] - cb, F[b]);
                if (fwrite(bs, 1, sb, F[b]) != sb) { fprintf(stderr, "write failed\n"); return 1; }
                if (pos[b] > sofs[b][i] + sb) fwrite(zero, 1, pos[b] - sofs[b][i] - sb, F[b]);
            }
            free(bc); free(bs);
        }
        free(w); free(bad); free(st);
#ifdef NQ2_GPU
        free(pick); tp_iter += now_s() - tqi;
#endif
        fprintf(stderr, "[%6.0f s] %3d/%d %s %dx%d\n", now_s() - t0, i + 1, n, T[i].name, R, C);
    }
#ifdef NQ2_GPU
    double tm_loop = now_s();
#endif
    if (TS) fclose(TS);
    if (LT) { double nz = (double)(Lall.n - Lall.zeros); if (nz <= 0) nz = 1;
        printf("occupied lattice, all tensors: %d of 128 mantissa values used, entropy %.3f bits; low 1 / 2 / 3 / 4 mantissa bits zero in %.2f%% / %.2f%% / %.2f%% / %.2f%% of weights (uniform data: 50 / 25 / 12.5 / 6.25)\n",
            uc_lat_occupied(&Lall), uc_lat_entropy(&Lall), 100 * Lall.lowz[1] / nz, 100 * Lall.lowz[2] / nz, 100 * Lall.lowz[3] / nz, 100 * Lall.lowz[4] / nz);
        printf("  groups whose whole lattice fits the grid exactly: U4 %.4f%%  U6 %.4f%%  U8 %.4f%%\n", 100.0 * Lall.grp_on_grid[0] / Lall.groups, 100.0 * Lall.grp_on_grid[1] / Lall.groups, 100.0 * Lall.grp_on_grid[2] / Lall.groups);
        fclose(LT); }
    int rc = 0;
    for (int b = 0; b < nb; b++) {
        if (F[b]) {
            FILE *f = F[b]; FSEEK(f, 0, SEEK_SET);
            uint32_t ver = 3, blk = 128, ent = 1u << B[b], nn = (uint32_t)n, flags = UP_FLAG_UNIFORM, bits = (uint32_t)B[b], qmax = (uint32_t)up_qmax(B[b]), off = (uint32_t)up_off(B[b]), sfmt = 1, aln = UP_ALIGN, rsv = 0;
            fwrite("NQ2\0", 1, 4, f); fwrite(&ver, 4, 1, f); fwrite(&blk, 4, 1, f); fwrite(&ent, 4, 1, f); fwrite(&tw, 8, 1, f); fwrite(&tg, 8, 1, f); fwrite(&nn, 4, 1, f);
            for (int i = 0; i < n; i++) { uint64_t g = (uint64_t)T[i].rows * ((T[i].cols + 127) / 128); fwrite(&g, 8, 1, f); }
            fwrite(&gen[b], 8, 1, f); fwrite(&flags, 4, 1, f);
            fwrite(&bits, 4, 1, f); fwrite(&qmax, 4, 1, f); fwrite(&off, 4, 1, f); fwrite(&sfmt, 4, 1, f); fwrite(&aln, 4, 1, f); fwrite(&rsv, 4, 1, f); fwrite(&body, 8, 1, f);
            for (int i = 0; i < n; i++) { uint16_t L = (uint16_t)strlen(T[i].name); uint32_t r = (uint32_t)T[i].rows, c = (uint32_t)T[i].cols, g = (uint32_t)((T[i].cols + 127) / 128);
                fwrite(&L, 2, 1, f); fwrite(T[i].name, 1, L, f); fwrite(&r, 4, 1, f); fwrite(&c, 4, 1, f); fwrite(&g, 4, 1, f);
                fwrite(&cofs[b][i], 8, 1, f); fwrite(&cby[b][i], 8, 1, f); fwrite(&sofs[b][i], 8, 1, f); fwrite(&sby[b][i], 8, 1, f); }
            if ((uint64_t)FTELL(f) != hdr) { fprintf(stderr, "header size mismatch\n"); fclose(f); remove(tmpp[b]); rc = 1; continue; }
            if (FTELL(f) < (long long)body) fwrite(zero, 1, body - hdr, f);
            FSEEK(f, 0, SEEK_END); uint64_t fsz = (uint64_t)FTELL(f);
            if (fclose(f) || rename(tmpp[b], path[b])) { fprintf(stderr, "could not finish %s\n", path[b]); rc = 1; continue; }
            char mp[1320]; snprintf(mp, sizeof mp, "%smanifest", path[b]); FILE *M = fopen(mp, "w");
            if (M) { fprintf(M, "nq2-uniform-manifest 1\ngeneration %016llx\nbits %d\ngroup 128\ntensors %d\n", (unsigned long long)gen[b], B[b], n);
                for (int i = 0; i < n; i++) fprintf(M, "tensor %d %s %d %d codes_fnv=%016llx scales_fnv=%016llx\n", i, T[i].name, T[i].rows, T[i].cols, (unsigned long long)cfnv[b][i], (unsigned long long)sfnv[b][i]);
                fprintf(M, "end\n"); fclose(M); }
            if (uc_any(&E[b][0]) || pool) { snprintf(mp, sizeof mp, "%s.recipe.tsv", path[b]); FILE *Rf = fopen(mp, "w");
                if (Rf) { fprintf(Rf, "# conversion recipe per tensor (nq2_uconv); the pack format is unchanged: flags 8, w' = (code - %d) * f16 scale\n# min_gain %.4f\n# clip log per tensor: groups that clip, weights clipped, largest clip in steps beyond the end level and as a fraction of the weight\ntensor\trecipe\tgroups\tclip_groups\tclip_weights\tclip_steps_max\tclip_rel_max\n", up_off(B[b]), pool ? min_gain : 0.0);
                    for (int i = 0; i < n; i++) { const uc_stats *Q = &tst[b][i]; fprintf(Rf, "%s\t%s\t%llu\t%llu\t%llu\t%.4f\t%.5f\n", T[i].name, ename[chosen[b][i] < 0 ? 0 : chosen[b][i]], (unsigned long long)Q->groups, (unsigned long long)Q->clip_groups, (unsigned long long)Q->clip_weights, Q->clip_steps_max, Q->clip_rel_max); } fclose(Rf); } }
            printf("U%d pack %s\n  generation %016llx  file %llu B (%.3f GiB)\n", B[b], path[b], (unsigned long long)gen[b], (unsigned long long)fsz, fsz / 1073741824.0);
        } else printf("U%d (stats only)\n", B[b]);
        uint64_t Cb = 0, Sb = 0; double a = 0, ab = 0, d = 0; for (int c = 0; c < A->ncls; c++) { Cb += ccb[b][c]; Sb += csb[b][c]; a += l2n[b][c]; ab += l2b[b][c]; d += l2d[c]; }
        if (tstride > 1 || rsample > 0) printf("  tensors %d  weights %llu  BPW not measured on a sample (the recipe never changes it)\n", n, (unsigned long long)tw);
        else printf("  tensors %d  weights %llu  COMPLETE BPW %.4f (unchanged by the recipe)\n", n, (unsigned long long)tw, (Cb + Sb) * 8.0 / tw);
        for (int c = 0; c < A->ncls; c++) if (cw[c]) printf("  %-18s weight rel L2 %.5f  (absmax %.5f)\n", A->cls_name[c], sqrt(l2n[b][c] / l2d[c]), sqrt(l2b[b][c] / l2d[c]));
        printf("  weight rel L2 (all) %.5f  (absmax %.5f, squared error %+.2f%%)\n", sqrt(a / d), sqrt(ab / d), ab > 0 ? 100.0 * (a / ab - 1.0) : 0.0);
        for (int e = 0; e < ne; e++) if (eok[b][e]) { uc_stats *S = &tot[b][e]; printf("  member %-22s squared error %+.2f%% vs absmax; groups changed %.2f%% (search %.2f%%, lattice %.2f%%), using level -(qmax+1) %.2f%%, exact %.4f%% (absmax %.4f%%)\n", ename[e],
            S->sse_base > 0 ? 100.0 * (S->sse / S->sse_base - 1.0) : 0.0, 100.0 * S->changed / (S->groups ? S->groups : 1), 100.0 * S->by_search / (S->groups ? S->groups : 1), 100.0 * S->by_lattice / (S->groups ? S->groups : 1), 100.0 * S->neg_groups / (S->groups ? S->groups : 1), 100.0 * S->exact_groups / (S->groups ? S->groups : 1), 100.0 * S->exact_base / (S->groups ? S->groups : 1));
            if (E[b][e].search || E[b][e].lattice) printf("    clipping: %.4f%% of groups, %llu weights (%.5f%% of weights), largest clip %.3f steps (%.2f%% of the weight); bound %d per group, %.2f steps, %.0f%% gain%s\n",
                100.0 * S->clip_groups / (S->groups ? S->groups : 1), (unsigned long long)S->clip_weights, 100.0 * S->clip_weights / ((double)(S->groups ? S->groups : 1) * UP_G), S->clip_steps_max, 100.0 * S->clip_rel_max,
                E[b][e].clip_max_count, E[b][e].clip_max_steps, 100.0 * E[b][e].clip_min_gain, E[b][e].clip_max_count ? "" : " (never clips)"); }
        if (pool) printf("  pool: %d tensors moved off absmax (min gain %.2f%%)\n", moved[b], 100 * min_gain);
        if (tstride > 1 || rsample > 0) printf("  SAMPLED: every %d-th tensor, %s rows; the error figures above are estimates over that sample\n", tstride, rsample > 0 ? "evenly spaced sampled" : "all");
        if (vok[b]) { printf("  verify against %s: %d tensors byte-identical, %d differ\n", VP[b].path, vsame[b], vdiff[b]); if (vdiff[b] && !uc_any(&E[b][0]) && !pool) rc = 3; }
    }
    /* memo 2.7: what a per-tensor width choice would buy, priced step by step. Costing only; no pack has mixed widths. */
    if (ptsv) {
        int i4 = -1, i6 = -1, i8 = -1; for (int b = 0; b < nb; b++) { if (B[b] == 4) i4 = b; if (B[b] == 6) i6 = b; if (B[b] == 8) i8 = b; }
        FILE *P = fopen(ptsv, "w");
        if (!P || i4 < 0 || i6 < 0) { fprintf(stderr, "--price-mixed needs --bits with 4 and 6 (and 8 for the last rungs)\n"); if (P) fclose(P); }
        else {
            int *lev = calloc(n, sizeof(int)); double bytes = 0, err = 0, d = 0; for (int i = 0; i < n; i++) { bytes += tbytes[i4][i]; err += tsse[i4][i]; } for (int c = 0; c < A->ncls; c++) d += l2d[c];
            double b0 = bytes; fprintf(P, "step\ttensor\tfrom\tto\tbytes\tbytes_vs_all_u4\tweight_rel_l2\n0\t-\t-\t-\t%.0f\t1.0000\t%.6f\n", bytes, sqrt(err / d));
            for (int s = 1;; s++) {
                int bi = -1, bt = 0; double best = 0;
                for (int i = 0; i < n; i++) { int to = lev[i] == 0 ? i6 : lev[i] == 1 ? i8 : -1; if (to < 0) continue; int fr = lev[i] == 0 ? i4 : i6;
                    double db = tbytes[to][i] - tbytes[fr][i], de = tsse[fr][i] - tsse[to][i]; if (db <= 0) continue; double r = de / db; if (r > best) { best = r; bi = i; bt = to; } }
                if (bi < 0) break; int fr = lev[bi] == 0 ? i4 : i6; bytes += tbytes[bt][bi] - tbytes[fr][bi]; err += tsse[bt][bi] - tsse[fr][bi]; lev[bi]++;
                fprintf(P, "%d\t%s\tU%d\tU%d\t%.0f\t%.4f\t%.6f\n", s, T[bi].name, B[fr], B[bt], bytes, bytes / b0, sqrt(err / d));
            }
            fclose(P); free(lev); printf("mixed-width price ladder written to %s (costing only; a mixed pack is a format change and JD's call)\n", ptsv);
        }
    }
#ifdef NQ2_GPU
    if (gpu) { gc_tele g; gc_telemetry(&g);
        fprintf(stderr, "CUDA lane: %llu groups, %.1f candidates and %.1f 16-weight blocks screened per group, %llu settled by the exact recompute, %llu left to the CPU; init %.2f s, upload %.2f s, kernels %.2f s, download %.2f s; tensors bf16 %llu fp32 %llu; failures %llu\nCUDA lane phases: checkpoint read and widen (waiting on the reader when it runs ahead) %.2f s, lane calls %.2f s, CPU finish of the groups (or the CPU search) %.2f s, the rest (stats, hashes, writes, frees) %.2f s\n",
            (unsigned long long)g.groups, g.groups ? (double)g.cands / g.groups : 0.0, g.groups ? (double)g.blocks / g.groups : 0.0, (unsigned long long)g.exact, (unsigned long long)g.cpu, g.t_init, g.t_up, g.t_kern, g.t_down, (unsigned long long)g.bf16_tensors, (unsigned long long)g.fp32_tensors, (unsigned long long)g_fail, tp_load, tp_lane, tp_finish, tp_iter - tp_load - tp_lane - tp_finish);
        if (gpu_verify) { fprintf(stderr, "GPU VERIFY: %llu tensor-members identical to the CPU search, %llu differ\n", (unsigned long long)gv_same, (unsigned long long)gv_diff); if (gv_diff) rc = 4; }
        double ts0 = now_s(); gc_shutdown();
        fprintf(stderr, "CUDA lane wall: start to first tensor %.2f s, tensor loop %.2f s, reports %.2f s, lane shutdown %.2f s\n", t0 - tm0, tm_loop - t0, ts0 - tm_loop, now_s() - ts0); }
#endif
    printf("total %.0f s\n", now_s() - t0);
    return rc;
}
