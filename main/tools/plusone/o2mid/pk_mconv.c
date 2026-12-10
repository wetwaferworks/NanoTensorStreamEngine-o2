/* pk_mconv.c - the Ozaki II scale search (u_conv.h) for the plus-one family packs: the U4M / U6M
 * midpoint grids and the S5 / S7 / S9c signed-correction packs. It writes the same .nq2 flag-16 packs that
 * nq2_plusone writes; only the f16 scale chosen for each 128-weight group can differ, so ln_retain_p and pk_dtc read
 * them unchanged.
 *   --recipe absmax   the pack's own rule (s = absmax / vtop, pk_quant_row): byte-identical to nq2_plusone's packs.
 *   --recipe search   every f16 scale in a window around absmax / vtop, with the clip bound of u_conv.h: a scale that
 *                     clips is used only if at most N weights of the group clip, none by more than STEPS end steps,
 *                     and it lowers the group's squared error by at least GAIN against the best scale that clips
 *                     nothing (default 1:0.25:0.10; --clip-bound N:STEPS:GAIN). The end step is the gap between the
 *                     two outermost values of the format (2 units on U4M, 2R on S5).
 *   --recipe noclip   the same scan with no clipping at all.
 * The lattice and neg members of u_conv.h do not carry over: the midpoint grid has no zero level and no spare code,
 * and the plus-one values are not a uniform lattice.
 * Every group is re-encoded with pk_nearest (the writer's own rounding and tie rules), and a group whose exact error
 * would come out above the absmax rule keeps the absmax rule, so no group is ever worse than the pack on record.
 * --only-class LIST writes only those tensor classes (in_proj, out_proj, up_proj, down_proj, attn); ln_retain_p finds
 * tensors by name, so a pack holding only Mamba in_proj can be used where a reader asks for that class alone.
 * Determinism: rows are independent and every group scans scales in a fixed order; no mutexes.
 * The CUDA lane (built with -DNQ2_GPU, accel/build-gpuconv.bat) runs the scale scan on the GPU and finishes every
 * group with the code below, so packs and the .clips.tsv are byte-identical to the CPU path (accel/src/gc_kernels.cu,
 * docs/GPU-QUANTIZER.md). On by default in that build; --no-gpu turns it off, --gpu-device N picks the device,
 * --gpu-verify also runs the CPU search and compares every tensor (exit 4 on any difference).
 * Builds against tools/plusone/pk1.h (which defines the PK_M kind):
 *   gcc -O2 -std=gnu11 -I tools/plusone -I littlenemo/src -o pk_mconv tools/plusone/o2mid/pk_mconv.c <littlenemo objs> -lm
 * usage: pk_mconv --ckpt DIR (--out-dir DIR | --stats-only) --format U4M[,S5:1/4,...] [--recipe absmax|search|noclip]
 *                 [--clip-bound N:STEPS:GAIN] [--window LO:HI] [--only-class LIST] [--name nemo9b] [--threads T]
 *                 [--tsv F] [--max-tensors N] [--verify-against PACK]
 * Method after Mazumder, Calotoiu and Hoefler, arXiv:2609.37693. Direction by JD. Co-implementation by Cortana,
 * built with Grok Bot by SpaceX. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "loader.h"
#include "forward.h"
#include "pk1.h"
#include "pk_thr.h"
/* one group's answer from the CUDA lane: the best unclipped scale hnc (h0 keeps the absmax rule) and, with
 * MP_CLIP, the best clipped scale hc; MP_CPU = run the scan here. Same layout as gc_pick (gc_cuda.h). */
typedef struct { uint16_t hnc, hc; uint8_t snc, sc, flags, pad; } mpick;
#define MP_CLIP 1
#define MP_CPU 2
#ifdef NQ2_GPU
#include <stddef.h>
#include "gc_cuda.h"
#include "gc_prefetch.h"
_Static_assert(sizeof(gc_pick) == sizeof(mpick) && offsetof(gc_pick, hc) == offsetof(mpick, hc) && offsetof(gc_pick, flags) == offsetof(mpick, flags) && GC_PICK_CLIP == MP_CLIP && GC_PICK_CPU == MP_CPU, "gc_pick and mpick must match");
#endif
#define MAXF 4
static double now_s(void) { struct timespec t; timespec_get(&t, TIME_UTC); return t.tv_sec + 1e-9 * t.tv_nsec; }
static const char *leaf_of(char t, int j) {
    if (t == 'M') return j == 0 ? "in_proj" : j == 1 ? "out_proj" : NULL;
    if (t == '-') return j == 0 ? "up_proj" : j == 1 ? "down_proj" : NULL;
    static const char *a[4] = {"q_proj", "k_proj", "v_proj", "o_proj"}; return j < 4 ? a[j] : NULL;
}
static int nslots(char t) { return t == '*' ? 4 : 2; }
static int cls_of(const char *leaf) { if (!strcmp(leaf, "in_proj")) return 0; if (!strcmp(leaf, "out_proj")) return 1; if (!strcmp(leaf, "up_proj")) return 2; if (!strcmp(leaf, "down_proj")) return 3; return 4; }
static const char *cls_key[5] = {"in_proj", "out_proj", "up_proj", "down_proj", "attn"};
static const char *cls_name[5] = {"mamba in_proj", "mamba out_proj", "mlp up_proj", "mlp down_proj", "attention q/k/v/o"};

typedef struct { int search, clip_n; float clip_s, clip_g, wlo, whi; } mopt;
typedef struct { uint64_t groups, changed, clip_groups, clip_weights, reverted; double sse, sse_base; float clip_max, clip_rel; } mstat;

/* nearest format value (in units) to x; ties do not matter here because both sides give the same error */
static inline int near_val(const pk_fmt *F, float x) {
    int lo = 0, hi = F->nval;
    while (lo < hi) { int mid = (lo + hi) >> 1; if ((float)F->sv[mid] > x) hi = mid; else lo = mid + 1; }
    if (lo == 0) return F->sv[0]; if (lo == F->nval) return F->sv[F->nval - 1];
    float a = (float)F->sv[lo - 1], b = (float)F->sv[lo]; return (x - a <= b - x) ? F->sv[lo - 1] : F->sv[lo];
}
static inline double score(const pk_fmt *F, const float *w, int n, float qf, double stop) {
    double e = 0; const float inv = 1.0f / qf;
    for (int k0 = 0; k0 < n; k0 += 16) { int kn = n - k0 < 16 ? n - k0 : 16; double eb = 0;
        for (int k = 0; k < kn; k++) { float d = w[k0 + k] - (float)near_val(F, w[k0 + k] * inv) * qf; eb += (double)d * d; }
        e += eb; if (e >= stop) return e; }
    return e;
}
/* clipped weights on step qf: |x| beyond the outermost value by more than half the end step */
static inline int clips(const pk_fmt *F, const float *w, int n, float qf, float *mx, float *rel) {
    float top = (float)F->sv[F->nval - 1], bot = (float)F->sv[0], st = (float)(F->sv[F->nval - 1] - F->sv[F->nval - 2]), inv = 1.0f / qf, m = 0.f, r = 0.f; int c = 0;
    for (int k = 0; k < n; k++) { float x = w[k] * inv, over = x > top ? x - top : x < bot ? bot - x : 0.f; if (over > 0.5f * st) { c++; float s = over / st - 0.5f; if (s > m) m = s; float rr = over / fabsf(x); if (rr > r) r = rr; } }
    *mx = m; *rel = r; return c;
}
static void enc_group(const pk_fmt *F, const float *w, int n, uint16_t h, uint8_t *gp) {
    int c[PK_G]; float qf = pk_h2f(h) * F->inv_unit; int zs = !(pk_h2f(h) > 0.f);
    for (int k = 0; k < PK_G; k++) c[k] = (k >= n || zs) ? F->zcode : pk_nearest(F, w[k], qf);
    for (int b = 0; b < 16; b++) pk_put_block(F, gp + b * F->bbytes, c + 8 * b);
}
static double grp_err(const pk_fmt *F, const float *w, int n, const uint8_t *gp, uint16_t h) {
    float d[PK_G]; pk_decode_row(F, gp, &h, n, d);
    double e = 0; for (int k = 0; k < n; k++) { double x = (double)w[k] - d[k]; e += x * x; } return e;
}
/* the scan proper for one group, in a fixed order: the best unclipped scale (hnc, from h0) and the best clipped one
 * inside the bound (hc, when ec is finite). The CUDA lane finds the same two winners (gc_kernels.cu); test_gc_pick
 * checks them against this function. */
static void scan(const pk_fmt *F, const mopt *o, const float *s0, int n, float m, uint16_t h0, double *enc_, uint16_t *hnc_, double *ec_, uint16_t *hc_, int *cc_, float *cm_, float *cr_) {
    float top = (float)F->sv[F->nval - 1], est = (float)(F->sv[F->nval - 1] - F->sv[F->nval - 2]);
    float s = m / F->vtop;   /* the absmax scale before f16 rounding */
    float slo = s * o->wlo, shi = s * o->whi;
    float L = m / ((top + est * (0.5f + (o->clip_n > 0 ? o->clip_s : 0.f))) * F->inv_unit) * 0.999f; if (L > slo) slo = L;
    uint16_t hl = pk_f2h(slo), hh = pk_f2h(shi); if (hl < 1) hl = 1; if (hh > 0x7bffu) hh = 0x7bffu;
    double enc = score(F, s0, n, pk_h2f(h0) * F->inv_unit, INFINITY), ec = INFINITY; uint16_t hnc = h0, hc = 0; int cc = 0; float cm = 0.f, cr = 0.f;
    for (uint32_t h = hl; h <= hh; h++) {
        if (h == h0) continue; float qf = pk_h2f((uint16_t)h) * F->inv_unit; float mx, rel; float inv = 1.0f / qf;
        int clipped = m * inv > top + 0.5f * est;
        if (!clipped) { double e = score(F, s0, n, qf, enc); if (e < enc) { enc = e; hnc = (uint16_t)h; } continue; }
        if (o->clip_n <= 0 || (m * inv - top) / est - 0.5f > o->clip_s) continue;
        double e = score(F, s0, n, qf, ec); if (!(e < ec)) continue;
        int c = clips(F, s0, n, qf, &mx, &rel); if (c > o->clip_n || mx > o->clip_s) continue;
        ec = e; hc = (uint16_t)h; cc = c; cm = mx; cr = rel;
    }
    *enc_ = enc; *hnc_ = hnc; *ec_ = ec; *hc_ = hc; *cc_ = cc; *cm_ = cm; *cr_ = cr;
}
/* pk: NULL, or the CUDA lane's answer per group of this row; absmax_done: codes and scales already hold pk_quant_row's
 * output (the lane needs the absmax scales first) */
static void quant_row(const pk_fmt *F, const mopt *o, const float *w, int cols, uint8_t *codes, uint16_t *scales, mstat *st, const mpick *pk, int absmax_done) {
    if (!absmax_done) pk_quant_row(F, w, cols, codes, scales);   /* the absmax rule, exactly as nq2_plusone */
    int NG = (cols + PK_G - 1) / PK_G;
    for (int gi = 0; gi < NG; gi++) {
        const float *s0 = w + (size_t)gi * PK_G; int n = gi * PK_G + PK_G <= cols ? PK_G : cols - gi * PK_G; uint8_t *gp = codes + (size_t)gi * F->gbytes;
        uint16_t h0 = scales[gi]; double e0 = grp_err(F, s0, n, gp, h0);
        st->groups++; st->sse_base += e0;
        float m = 0.f; for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; }
        if (!o->search || !(pk_h2f(h0) > 0.f) || m == 0.f) { st->sse += e0; continue; }
        double enc, ec = INFINITY; uint16_t hnc = h0, hc = 0; int cc = 0; float cm = 0.f, cr = 0.f;
        if (pk && !(pk[gi].flags & MP_CPU)) {   /* the lane's winners; a winner the scan accepted was summed to the end, so no stop gives the same double */
            hnc = pk[gi].hnc; enc = score(F, s0, n, pk_h2f(hnc) * F->inv_unit, INFINITY);
            if (pk[gi].flags & MP_CLIP) { float qf = pk_h2f(pk[gi].hc) * F->inv_unit; hc = pk[gi].hc; ec = score(F, s0, n, qf, INFINITY); cc = clips(F, s0, n, qf, &cm, &cr); }
        } else scan(F, o, s0, n, m, h0, &enc, &hnc, &ec, &hc, &cc, &cm, &cr);
        int useclip = ec < enc * (1.0 - (double)o->clip_g); uint16_t hb = useclip ? hc : hnc;
        if (hb == h0) { st->sse += e0; continue; }
        uint8_t save[16 * 9]; memcpy(save, gp, F->gbytes);
        enc_group(F, s0, n, hb, gp); double eb = grp_err(F, s0, n, gp, hb);
        if (!(eb < e0)) { memcpy(gp, save, F->gbytes); st->sse += e0; st->reverted++; continue; }   /* never worse than the pack on record */
        scales[gi] = hb; st->sse += eb; st->changed++;
        if (useclip) { st->clip_groups++; st->clip_weights += (uint64_t)cc; if (cm > st->clip_max) st->clip_max = cm; if (cr > st->clip_rel) st->clip_rel = cr; }
    }
}
/* phase 0: the whole row (CPU path); 1: only the absmax rule (before the lane); 2: the rest, with the lane's picks */
typedef struct { const pk_fmt *F; const mopt *o; const float *w; int C, NG; uint8_t *cd; uint16_t *sc; mstat *st; int *bad; const mpick *pk; int phase; } job;
static void run_rows(void *p, long lo, long hi) {
    job *J = p;
    for (long r = lo; r < hi; r++) { const float *wr = J->w + (size_t)r * J->C; uint8_t *cr = J->cd + (size_t)r * J->NG * J->F->gbytes; uint16_t *sr = J->sc + (size_t)r * J->NG;
        if (J->phase != 2) { memset(&J->st[r], 0, sizeof(mstat)); if (!pk_row_ok(wr, J->C)) { J->bad[r] = 1; continue; } }
        else if (J->bad[r]) continue;
        if (J->phase == 1) { pk_quant_row(J->F, wr, J->C, cr, sr); continue; }
        quant_row(J->F, J->o, wr, J->C, cr, sr, &J->st[r], J->pk ? J->pk + (size_t)r * J->NG : NULL, J->phase == 2); }
}
/* one tensor's load and norm, in this order on every path (the CUDA-lane build may run it one tensor ahead on the
 * reader thread of gc_prefetch.h) */
typedef struct { const nemo_checkpoint *cp; const char *name; size_t nw; float *w; double dn; } tload;
static void load_tensor(void *p) {
    tload *L = p; L->dn = 0;
    const nemo_tensor_info *ti = nemo_find(L->cp, L->name); L->w = ti ? nemo_load_f32(L->cp, ti) : NULL; if (!L->w) return;
    double dn = 0; for (size_t k = 0; k < L->nw; k++) dn += (double)L->w[k] * L->w[k]; L->dn = dn;
}
int main(int argc, char **argv) {
    const char *ckpt = NULL, *odir = NULL, *fl = NULL, *nm = "nemo9b", *tsv = NULL, *rec = "absmax", *cb = NULL, *win = NULL, *only = NULL, *vp = NULL;
    int nt = 4, stats = 0, maxt = 1 << 30;
#ifdef NQ2_GPU
    int gpu = 1, gpu_asked = 0, gpu_verify = 0, gpu_dev = 0, prefetch = 1;
    double tm0 = now_s();
#endif
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--ckpt") && v) { ckpt = v; i++; } else if (!strcmp(a, "--out-dir") && v) { odir = v; i++; }
        else if (!strcmp(a, "--format") && v) { fl = v; i++; } else if (!strcmp(a, "--name") && v) { nm = v; i++; }
        else if (!strcmp(a, "--recipe") && v) { rec = v; i++; } else if (!strcmp(a, "--clip-bound") && v) { cb = v; i++; }
        else if (!strcmp(a, "--window") && v) { win = v; i++; } else if (!strcmp(a, "--only-class") && v) { only = v; i++; }
        else if (!strcmp(a, "--threads") && v) { nt = atoi(v); i++; } else if (!strcmp(a, "--tsv") && v) { tsv = v; i++; }
        else if (!strcmp(a, "--max-tensors") && v) { maxt = atoi(v); i++; } else if (!strcmp(a, "--verify-against") && v) { vp = v; i++; }
        else if (!strcmp(a, "--stats-only")) stats = 1;
#ifdef NQ2_GPU
        else if (!strcmp(a, "--no-gpu")) gpu = 0; else if (!strcmp(a, "--no-prefetch")) prefetch = 0; else if (!strcmp(a, "--gpu")) { gpu = 1; gpu_asked = 1; }
        else if (!strcmp(a, "--gpu-verify")) { gpu = 1; gpu_asked = 1; gpu_verify = 1; } else if (!strcmp(a, "--gpu-device") && v) { gpu_dev = atoi(v); gpu_asked = 1; i++; }
#else
        else if (!strcmp(a, "--no-gpu")) {} else if (!strcmp(a, "--gpu") || !strcmp(a, "--gpu-verify") || !strcmp(a, "--gpu-device") || !strcmp(a, "--no-prefetch")) { fprintf(stderr, "%s: this build has no CUDA lane (build it with accel/build-gpuconv.bat)\n", a); return 2; }
#endif
        else { fprintf(stderr, "usage: pk_mconv --ckpt DIR (--out-dir DIR | --stats-only) --format LIST [--recipe absmax|search|noclip] [--clip-bound N:STEPS:GAIN] [--window LO:HI] [--only-class LIST] [--name N] [--threads T] [--tsv F] [--max-tensors N] [--verify-against PACK] [--no-gpu | --gpu-verify] [--gpu-device N] [--no-prefetch]\n"); return 2; }
    }
    if (!ckpt || !fl || (!odir && !stats)) { fprintf(stderr, "need --ckpt, --format and --out-dir (or --stats-only)\n"); return 2; }
    mopt O = {0, 1, 0.25f, 0.10f, 0.70f, 1.02f};
    if (!strcmp(rec, "search")) O.search = 1; else if (!strcmp(rec, "noclip")) { O.search = 1; O.clip_n = 0; } else if (strcmp(rec, "absmax")) { fprintf(stderr, "recipe must be absmax, search or noclip\n"); return 2; }
    if (cb) { if (!O.search || O.clip_n == 0) { fprintf(stderr, "--clip-bound is for --recipe search\n"); return 2; }
        if (sscanf(cb, "%d:%f:%f", &O.clip_n, &O.clip_s, &O.clip_g) != 3 || O.clip_n < 0 || O.clip_n > PK_G || O.clip_s < 0 || O.clip_g < 0 || O.clip_g >= 1) { fprintf(stderr, "--clip-bound wants N:STEPS:GAIN with 0 <= N <= 128, STEPS >= 0, 0 <= GAIN < 1\n"); return 2; } }
    if (win && (sscanf(win, "%f:%f", &O.wlo, &O.whi) != 2 || !(O.wlo > 0 && O.wlo <= 1 && O.whi >= 1 && O.whi <= 2))) { fprintf(stderr, "--window wants LO:HI with 0 < LO <= 1 <= HI <= 2\n"); return 2; }
    int want[5] = {1, 1, 1, 1, 1};
    if (only) { memset(want, 0, sizeof want); char b[256]; snprintf(b, sizeof b, "%s", only); for (char *t = strtok(b, ","); t; t = strtok(NULL, ",")) { int ok = 0; for (int c = 0; c < 5; c++) if (!strcmp(t, cls_key[c])) { want[c] = 1; ok = 1; } if (!ok) { fprintf(stderr, "unknown class %s\n", t); return 2; } } }
    pk_fmt F[MAXF]; int nf = 0; char why[512];
    { char buf[256]; snprintf(buf, sizeof buf, "%s", fl); for (char *t = strtok(buf, ","); t; t = strtok(NULL, ",")) { if (!t[0] || nf >= MAXF || pk_fmt_parse(&F[nf], t, why, sizeof why)) { fprintf(stderr, "%s\n", !t[0] ? "empty --format entry" : nf >= MAXF ? "too many formats" : why); return 2; }
        if (F[nf].kind == PK_U) { fprintf(stderr, "%s: the U controls are the U series; use nq2_uconv\n", t); return 2; } nf++; } }
    pk_pack V; int vok = 0; if (vp) { if (pk_open(&V, vp, why, sizeof why)) { fprintf(stderr, "--verify-against: %s\n", why); return 1; } vok = 1; }
    nemo_checkpoint cp; if (nemo_checkpoint_open(&cp, ckpt)) { fprintf(stderr, "cannot open checkpoint %s\n", ckpt); return 1; }
#ifdef NQ2_GPU
    if (gpu && O.search) { char gw[1100];
        if (gc_init(gpu_dev, gw, sizeof gw)) { if (gpu_asked) { fprintf(stderr, "--gpu: %s\n", gw); return 1; } fprintf(stderr, "note: no CUDA lane (%s); the scan runs on the CPU\n", gw); gpu = 0; }
        else { gc_set_threads(nt); fprintf(stderr, "CUDA lane: %s%s%s\n", gc_device_name(), gpu_verify ? " (verifying every tensor against the CPU scan)" : "", prefetch ? "; reading the next tensor ahead" : ""); } }
    else gpu = 0;
    uint64_t gv_same = 0, gv_diff = 0, g_fail = 0; double tp_load = 0, tp_abs = 0, tp_lane = 0, tp_finish = 0, tp_iter = 0;
    int pf_on = gpu && prefetch, pf_i = -1; gc_pf pf = {0}; tload pf_ld;   /* the reader thread for the next tensor (CUDA-lane runs only) */
#endif
    static char names[NEMO_LAYERS * 4][160]; const char *np[NEMO_LAYERS * 4]; uint32_t rows[NEMO_LAYERS * 4], cols[NEMO_LAYERS * 4]; int cls[NEMO_LAYERS * 4], n = 0;
    for (int l = 0; l < NEMO_LAYERS; l++) { char t = nemo_layer_type(l); for (int j = 0; j < nslots(t); j++) {
        int c = cls_of(leaf_of(t, j)); if (!want[c]) continue;
        snprintf(names[n], 160, "backbone.layers.%d.mixer.%s.weight", l, leaf_of(t, j));
        const nemo_tensor_info *ti = nemo_find(&cp, names[n]); if (!ti || !ti->is_bf16) { fprintf(stderr, "%s missing or not bf16\n", names[n]); return 1; }
        cols[n] = (uint32_t)ti->shape[ti->ndim - 1]; rows[n] = (uint32_t)(ti->count / cols[n]); cls[n] = c; np[n] = names[n]; n++; } }
    if (n > maxt) n = maxt;
    static pk_writer W[MAXF]; char path[MAXF][1200]; FILE *T = NULL;
    if (!stats) for (int f = 0; f < nf; f++) {
        char suf[32]; pk_fmt_file(&F[f], suf, sizeof suf);
        snprintf(path[f], sizeof path[f], "%s/%s-%s%s%s%s.nq2", odir, nm, suf, O.search ? "-" : "", O.search ? rec : "", only ? "-only-" : "");
        if (only) { size_t L = strlen(path[f]) - 4; char b[256]; snprintf(b, sizeof b, "%s", only); for (char *p = b; *p; p++) if (*p == ',') *p = '-'; snprintf(path[f] + L, sizeof path[f] - L, "%s.nq2", b); }
        if (pk_writer_begin(&W[f], path[f], &F[f], (uint32_t)n, np, rows, cols, why, sizeof why)) { fprintf(stderr, "refusing: %s\n", why); goto fail; } }
    T = tsv ? fopen(tsv, "w") : NULL; if (tsv && !T) { fprintf(stderr, "cannot write %s\n", tsv); goto fail; }
    if (T) fprintf(T, "tensor\tclass\trows\tcols\tformat\trecipe\trel_l2\trel_l2_absmax\tgroups\tchanged\tclip_groups\tclip_weights\tclip_steps_max\tclip_rel_max\treverted\n");
    mstat tot[MAXF][5]; memset(tot, 0, sizeof tot); static mstat tlog[MAXF][NEMO_LAYERS * 4]; double l2d[5] = {0}; uint64_t tw = 0; double t0 = now_s(); int vsame = 0, vdiff = 0;
    for (int i = 0; i < n; i++) {
        tload LD = {&cp, names[i], (size_t)rows[i] * cols[i], NULL, 0};
#ifdef NQ2_GPU
        double tq0 = now_s(), tqi = tq0;
        if (pf_on) {   /* the reader already holds this tensor (or starts on it now, for the first one) */
            if (pf_i != i) { pf_ld = LD; gc_pf_start(&pf, load_tensor, &pf_ld); }
            gc_pf_join(&pf); LD = pf_ld; pf_i = -1;
            if (i + 1 < n) { tload N = {&cp, names[i + 1], (size_t)rows[i + 1] * cols[i + 1], NULL, 0}; pf_ld = N; pf_i = i + 1; gc_pf_start(&pf, load_tensor, &pf_ld); }
        } else
#endif
        load_tensor(&LD);
        float *w = LD.w; if (!w) { fprintf(stderr, "load %s failed\n", names[i]); goto fail; }
        int R = (int)rows[i], C = (int)cols[i], NG = (C + 127) / 128; double dn = LD.dn;
#ifdef NQ2_GPU
        tp_load += now_s() - tq0; tq0 = now_s();
#endif
        l2d[cls[i]] += dn; tw += (uint64_t)R * C;
        mstat *st = malloc((size_t)R * sizeof(mstat)); int *bad = calloc(R, 4);
#ifdef NQ2_GPU
        int gres = gpu && gc_set_tensor(w, R, C) == 0; if (gpu && !gres) g_fail++;
        tp_lane += now_s() - tq0;
        mpick *pick = gres ? malloc((size_t)R * NG * sizeof(mpick)) : NULL; if (gres && !pick) { fprintf(stderr, "out of memory\n"); goto fail; }
#endif
        for (int f = 0; f < nf; f++) {
            size_t cbz = (size_t)R * NG * F[f].gbytes, sbz = (size_t)R * NG * 2; uint8_t *cd = malloc(cbz); uint16_t *sc = malloc(sbz); if (!cd || !sc || !st || !bad) { fprintf(stderr, "out of memory\n"); goto fail; }
            job J = {&F[f], &O, w, C, NG, cd, sc, st, bad, NULL, 0};
#ifdef NQ2_GPU
            if (gres) {
                double tq1 = now_s(); J.phase = 1; pk_parallel(nt, R, run_rows, &J);   /* the absmax scales, which the lane starts from */
                tp_abs += now_s() - tq1; tq1 = now_s();
                const pk_fmt *Ff = &F[f]; int nv = Ff->nval;
                gc_popt go = {nv, (float)Ff->sv[nv - 1], (float)Ff->sv[0], (float)(Ff->sv[nv - 1] - Ff->sv[nv - 2]), Ff->inv_unit, Ff->vtop, Ff->sv, O.clip_n, O.clip_s, O.wlo, O.whi};
                { int anybad = 0; for (int r = 0; r < R; r++) if (bad[r]) anybad = 1;
                  if (anybad) J.phase = 0;
                  else if (gc_ppick(&go, sc, (gc_pick *)pick) == 0) { J.pk = pick; J.phase = 2; }
                  else { g_fail++; J.phase = 0; fprintf(stderr, "note: CUDA lane failed on %s; this format runs on the CPU\n", names[i]); } }
                tp_lane += now_s() - tq1;
            }
            if (J.pk && gpu_verify) {   /* the CPU scan into separate buffers, compared byte for byte */
                uint8_t *cd2 = malloc(cbz); uint16_t *sc2 = malloc(sbz); mstat *st2 = malloc((size_t)R * sizeof(mstat)); if (!cd2 || !sc2 || !st2) { fprintf(stderr, "out of memory\n"); goto fail; }
                job J2 = J; J2.cd = cd2; J2.sc = sc2; J2.st = st2; J2.pk = NULL; J2.phase = 0; pk_parallel(nt, R, run_rows, &J2); pk_parallel(nt, R, run_rows, &J);
                int same = !memcmp(cd, cd2, cbz) && !memcmp(sc, sc2, sbz); for (int r = 0; r < R && same; r++) if (!bad[r] && memcmp(&st[r], &st2[r], sizeof(mstat))) same = 0;
                char fn2[32]; pk_fmt_name(&F[f], fn2, sizeof fn2);
                if (same) gv_same++; else { gv_diff++; fprintf(stderr, "GPU VERIFY: %s %s differs from the CPU scan\n", names[i], fn2); }
                free(cd2); free(sc2); free(st2);
            } else { double tq2 = now_s(); pk_parallel(nt, R, run_rows, &J); tp_finish += now_s() - tq2; }
#else
            pk_parallel(nt, R, run_rows, &J);
#endif
            mstat S; memset(&S, 0, sizeof S);
            for (int r = 0; r < R; r++) { if (bad[r]) { fprintf(stderr, "%s row %d has a NaN or Inf weight; refusing\n", names[i], r); goto fail; }
                S.groups += st[r].groups; S.changed += st[r].changed; S.clip_groups += st[r].clip_groups; S.clip_weights += st[r].clip_weights; S.reverted += st[r].reverted; S.sse += st[r].sse; S.sse_base += st[r].sse_base; if (st[r].clip_max > S.clip_max) S.clip_max = st[r].clip_max; if (st[r].clip_rel > S.clip_rel) S.clip_rel = st[r].clip_rel; }
            mstat *A = &tot[f][cls[i]]; A->groups += S.groups; A->changed += S.changed; A->clip_groups += S.clip_groups; A->clip_weights += S.clip_weights; A->reverted += S.reverted; A->sse += S.sse; A->sse_base += S.sse_base; if (S.clip_max > A->clip_max) A->clip_max = S.clip_max; if (S.clip_rel > A->clip_rel) A->clip_rel = S.clip_rel; tlog[f][i] = S;
            if (vok && f == 0) { const pk_tensor *vt = pk_find(&V, names[i]); uint8_t *vc = NULL; uint16_t *vs = NULL; int same = vt && vt->rows == (uint32_t)R && vt->cols == (uint32_t)C && !pk_read_tensor(&V, vt, &vc, &vs) && !memcmp(vc, cd, cbz) && !memcmp(vs, sc, sbz); free(vc); free(vs); if (same) vsame++; else vdiff++; }
            if (!stats && pk_writer_add(&W[f], (uint32_t)i, cd, sc)) { fprintf(stderr, "write(failed: %s\n", path[f]); goto fail; }
            char fn[32]; pk_fmt_name(&F[f], fn, sizeof fn);
            if (T) fprintf(T, "%s\t%s\t%d\t%d\t%s\t%s\t%.6f\t%.6f\t%llu\t%llu\t%llu\t%llu\t%.4f\t%.5f\t%llu\n", names[i], cls_name[cls[i]], R, C, fn, rec, sqrt(S.sse / (dn > 0 ? dn : 1)), sqrt(S.sse_base / (dn > 0 ? dn : 1)),
                (unsigned long long)S.groups, (unsigned long long)S.changed, (unsigned long long)S.clip_groups, (unsigned long long)S.clip_weights, S.clip_max, S.clip_rel, (unsigned long long)S.reverted);
            free(cd); free(sc);
        }
        free(st); free(bad); free(w);
#ifdef NQ2_GPU
        tp_iter += now_s() - tqi;
        free(pick);
#endif
        fprintf(stderr, "[%6.0f s] %3d/%d %s %dx%d\n", now_s() - t0, i + 1, n, names[i], R, C);
    }
    if (T) fclose(T);
    int rc = 0;
    for (int f = 0; f < nf; f++) {
        char fn[32]; pk_fmt_name(&F[f], fn, sizeof fn); uint64_t fs = 0;
        if (!stats && pk_writer_end(&W[f], &fs, why, sizeof why)) { fprintf(stderr, "%s: %s\n", path[f], why); rc = 1; continue; }
        printf("%s, recipe %s%s%s\n", fn, rec, stats ? " (stats only)" : ", pack ", stats ? "" : path[f]);
        if (!stats && O.search) { char lp[1300]; snprintf(lp, sizeof lp, "%s.clips.tsv", path[f]); FILE *Lf = fopen(lp, "w");
            if (Lf) { fprintf(Lf, "# clip log per tensor (pk_mconv, recipe %s, bound %d per group, %.2f end steps, %.0f%% gain)\ntensor\tgroups\tchanged\tclip_groups\tclip_weights\tclip_steps_max\tclip_rel_max\n", rec, O.clip_n, O.clip_s, 100.0 * O.clip_g);
                for (int i = 0; i < n; i++) fprintf(Lf, "%s\t%llu\t%llu\t%llu\t%llu\t%.4f\t%.5f\n", names[i], (unsigned long long)tlog[f][i].groups, (unsigned long long)tlog[f][i].changed, (unsigned long long)tlog[f][i].clip_groups, (unsigned long long)tlog[f][i].clip_weights, tlog[f][i].clip_max, tlog[f][i].clip_rel); fclose(Lf); } }
        if (!stats) printf("  generation %016llx  file %llu B (%.3f GiB)\n", (unsigned long long)W[f].gen, (unsigned long long)fs, fs / 1073741824.0);
        mstat S; memset(&S, 0, sizeof S); double d = 0;
        for (int c = 0; c < 5; c++) { mstat *A = &tot[f][c]; if (!A->groups) continue; d += l2d[c];
            printf("  %-18s weight rel L2 %.5f  (absmax %.5f)\n", cls_name[c], sqrt(A->sse / l2d[c]), sqrt(A->sse_base / l2d[c]));
            S.groups += A->groups; S.changed += A->changed; S.clip_groups += A->clip_groups; S.clip_weights += A->clip_weights; S.reverted += A->reverted; S.sse += A->sse; S.sse_base += A->sse_base; if (A->clip_max > S.clip_max) S.clip_max = A->clip_max; if (A->clip_rel > S.clip_rel) S.clip_rel = A->clip_rel; }
        printf("  tensors %d  weights %llu\n  weight rel L2 (all) %.5f  (absmax %.5f, squared error %+.2f%%)\n", n, (unsigned long long)tw, sqrt(S.sse / d), sqrt(S.sse_base / d), S.sse_base > 0 ? 100.0 * (S.sse / S.sse_base - 1) : 0.0);
        printf("  groups changed %.2f%%; clipping: %.4f%% of groups, %llu weights, largest clip %.3f end steps (%.2f%% of the weight); bound %d per group, %.2f steps, %.0f%% gain; kept absmax after the exact check %llu\n",
            100.0 * S.changed / (S.groups ? S.groups : 1), 100.0 * S.clip_groups / (S.groups ? S.groups : 1), (unsigned long long)S.clip_weights, S.clip_max, 100.0 * S.clip_rel, O.search ? O.clip_n : 0, O.clip_s, 100.0 * O.clip_g, (unsigned long long)S.reverted);
        if (vok && f == 0) { printf("  verify against %s: %d tensors byte-identical, %d differ\n", vp, vsame, vdiff); if (vdiff && !O.search) rc = 3; }
    }
#ifdef NQ2_GPU
    if (gpu) { gc_tele g; gc_telemetry(&g);
        fprintf(stderr, "CUDA lane: %llu groups, %.1f candidates and %.1f 16-weight blocks screened per group, %llu settled by the exact recompute, %llu left to the CPU; init %.2f s, upload %.2f s, kernels %.2f s, download %.2f s; tensors bf16 %llu fp32 %llu; failures %llu\n",
            (unsigned long long)g.groups, g.groups ? (double)g.cands / g.groups : 0.0, g.groups ? (double)g.blocks / g.groups : 0.0, (unsigned long long)g.exact, (unsigned long long)g.cpu, g.t_init, g.t_up, g.t_kern, g.t_down, (unsigned long long)g.bf16_tensors, (unsigned long long)g.fp32_tensors, (unsigned long long)g_fail);
        if (gpu_verify) { fprintf(stderr, "GPU VERIFY: %llu tensor-formats identical to the CPU scan, %llu differ\n", (unsigned long long)gv_same, (unsigned long long)gv_diff); if (gv_diff) rc = 4; }
        fprintf(stderr, "CUDA lane phases: checkpoint read and widen (waiting on the reader when it runs ahead) %.2f s, absmax rule before the lane %.2f s, lane calls %.2f s, CPU finish of the groups (or the CPU scan) %.2f s, the rest (stats, verify, writes, frees) %.2f s\n",
            tp_load, tp_abs, tp_lane, tp_finish, tp_iter - tp_load - tp_abs - tp_lane - tp_finish);
        double ts0 = now_s(); gc_shutdown();
        fprintf(stderr, "CUDA lane wall: start to first tensor %.2f s, after the loop to exit %.2f s\n", t0 - tm0, now_s() - ts0); }
#endif
    printf("total %.0f s\n", now_s() - t0);
    nemo_checkpoint_close(&cp); /* exit-path cleanup (code review 2026-12-10): the loader index was never released */
    return rc;
#ifdef NQ2_GPU
fail:
    gc_pf_join(&pf);
    if (gpu) gc_shutdown();
#else
fail:
#endif
    if (!stats) for (int g = 0; g < nf; g++) pk_writer_abort(&W[g]);
    if (T) fclose(T);
    return 1;
}
