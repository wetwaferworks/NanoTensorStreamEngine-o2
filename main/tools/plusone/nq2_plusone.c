/* nq2_plusone.c - write Little Nemo plus-one packs (S5 / S7 / S9c at any family ratio) and the uniform
 * controls (U5 / U7 / U9) from the bf16 checkpoint, as new .nq2 files (flag 16). One read of every
 * projection feeds every requested format. Existing packs are never opened for writing: each output is
 * written as NAME.tmp and renamed into place, and the writer refuses when NAME or NAME.tmp exists.
 * Gate 1 (weight rel L2 against bf16) is measured on the decoded pack, per class and per tensor.
 * usage: nq2_plusone --ckpt DIR --out-dir DIR --formats S5:1/4,S5:3/8,...,U5 [--name nemo9b]
 *                    [--threads 4] [--stats-only] [--tsv FILE] [--max-tensors N]
 * Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "loader.h"
#include "forward.h"
#include "pk1.h"
#include "pk_thr.h"
#define MAXF 16
static double now_s(void) { struct timespec t; timespec_get(&t, TIME_UTC); return t.tv_sec + 1e-9 * t.tv_nsec; }
static const char *leaf_of(char t, int j) {
    if (t == 'M') return j == 0 ? "in_proj" : j == 1 ? "out_proj" : NULL;
    if (t == '-') return j == 0 ? "up_proj" : j == 1 ? "down_proj" : NULL;
    static const char *a[4] = {"q_proj", "k_proj", "v_proj", "o_proj"}; return j < 4 ? a[j] : NULL;
}
static int nslots(char t) { return t == '*' ? 4 : 2; }
static int cls_of(const char *leaf) { if (!strcmp(leaf, "in_proj")) return 0; if (!strcmp(leaf, "out_proj")) return 1; if (!strcmp(leaf, "up_proj")) return 2; if (!strcmp(leaf, "down_proj")) return 3; return 4; }
static const char *cls_name[5] = {"mamba in_proj", "mamba out_proj", "mlp up_proj", "mlp down_proj", "attention q/k/v/o"};
typedef struct { const pk_fmt *F; const float *w; int R, C, NG; uint8_t *cd; uint16_t *sc; double *err; int *bad; int *nz; } job;
static void run_rows(void *p, long lo, long hi) {
    job *J = p; float *dec = malloc((size_t)J->C * 4);
    if (!dec) { for (long r = lo; r < hi; r++) J->bad[r] = 1; return; }   /* OOM: mark the slice bad; main refuses the run instead of shipping uninitialized codes */
    for (long r = lo; r < hi; r++) {
        const float *wr = J->w + (size_t)r * J->C;
        if (!pk_row_ok(wr, J->C)) { J->bad[r] = 1; continue; }
        J->nz[r] = pk_quant_row(J->F, wr, J->C, J->cd + (size_t)r * J->NG * J->F->gbytes, J->sc + (size_t)r * J->NG);
        pk_decode_row(J->F, J->cd + (size_t)r * J->NG * J->F->gbytes, J->sc + (size_t)r * J->NG, J->C, dec);
        double e = 0; for (int k = 0; k < J->C; k++) { double d = (double)wr[k] - dec[k]; e += d * d; } J->err[r] = e;
    }
    free(dec);
}
int main(int argc, char **argv) {
    const char *ckpt = NULL, *odir = NULL, *fl = NULL, *nm = "nemo9b", *tsv = NULL; int nt = 4, stats = 0, maxt = 1 << 30;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--ckpt") && i + 1 < argc) ckpt = argv[++i]; else if (!strcmp(argv[i], "--out-dir") && i + 1 < argc) odir = argv[++i];
        else if (!strcmp(argv[i], "--formats") && i + 1 < argc) fl = argv[++i]; else if (!strcmp(argv[i], "--name") && i + 1 < argc) nm = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) nt = atoi(argv[++i]); else if (!strcmp(argv[i], "--stats-only")) stats = 1;
        else if (!strcmp(argv[i], "--tsv") && i + 1 < argc) tsv = argv[++i]; else if (!strcmp(argv[i], "--max-tensors") && i + 1 < argc) maxt = atoi(argv[++i]);
        else { fprintf(stderr, "usage: nq2_plusone --ckpt DIR --out-dir DIR --formats LIST [--name N] [--threads T] [--stats-only] [--tsv FILE] [--max-tensors N]\n"); return 2; } }
    if (!ckpt || (!odir && !stats) || !fl) { fprintf(stderr, "need --ckpt, --formats and --out-dir (or --stats-only)\n"); return 2; }
    pk_fmt F[MAXF]; int nf = 0; char why[512];
    { char buf[1024]; snprintf(buf, sizeof buf, "%s", fl); for (char *t = strtok(buf, ","); t; t = strtok(NULL, ",")) {
        if (!t[0]) { fprintf(stderr, "empty --formats entry\n"); return 2; }
        if (nf >= MAXF) { fprintf(stderr, "at most %d formats\n", MAXF); return 2; }
        if (pk_fmt_parse(&F[nf], t, why, sizeof why)) { fprintf(stderr, "%s\n", why); return 2; }
        char n0[32], n1[32]; pk_fmt_name(&F[nf], n0, sizeof n0);
        for (int i = 0; i < nf; i++) { pk_fmt_name(&F[i], n1, sizeof n1); if (!strcmp(n0, n1)) { fprintf(stderr, "duplicate --formats %s\n", n0); return 2; } }
        nf++; }
      if (nf == 0) { fprintf(stderr, "need at least one --formats entry\n"); return 2; } }
    nemo_checkpoint cp; if (nemo_checkpoint_open(&cp, ckpt)) { fprintf(stderr, "cannot open checkpoint %s\n", ckpt); return 1; }
    static char names[NEMO_LAYERS * 4][160]; const char *np[NEMO_LAYERS * 4]; uint32_t rows[NEMO_LAYERS * 4], cols[NEMO_LAYERS * 4]; int cls[NEMO_LAYERS * 4], n = 0;
    for (int l = 0; l < NEMO_LAYERS; l++) { char t = nemo_layer_type(l); for (int j = 0; j < nslots(t); j++) {
        snprintf(names[n], 160, "backbone.layers.%d.mixer.%s.weight", l, leaf_of(t, j));
        const nemo_tensor_info *ti = nemo_find(&cp, names[n]); if (!ti || !ti->is_bf16) { fprintf(stderr, "%s missing or not bf16\n", names[n]); return 1; }
        if (ti->ndim < 1 || ti->shape[ti->ndim - 1] < 1 || ti->shape[ti->ndim - 1] > 4294967295ull || ti->count % ti->shape[ti->ndim - 1] || ti->count / ti->shape[ti->ndim - 1] > 4294967295ull) { fprintf(stderr, "%s has an unusable shape\n", names[n]); return 1; }
        cols[n] = (uint32_t)ti->shape[ti->ndim - 1]; rows[n] = (uint32_t)(ti->count / cols[n]); cls[n] = cls_of(leaf_of(t, j)); np[n] = names[n]; n++; } }
    if (n > maxt) n = maxt;
    static pk_writer W[MAXF]; char path[MAXF][1200];
    if (!stats) for (int f = 0; f < nf; f++) {
        char suf[32]; pk_fmt_file(&F[f], suf, sizeof suf); snprintf(path[f], sizeof path[f], "%s/%s-%s.nq2", odir, nm, suf);
        if (pk_writer_begin(&W[f], path[f], &F[f], (uint32_t)n, np, rows, cols, why, sizeof why)) { fprintf(stderr, "refusing: %s\n", why); for (int g = 0; g < f; g++) pk_writer_abort(&W[g]); return 1; } }
    FILE *T = tsv ? fopen(tsv, "w") : NULL; if (tsv && !T) { fprintf(stderr, "cannot write %s\n", tsv); if (!stats) for (int g = 0; g < nf; g++) pk_writer_abort(&W[g]); return 1; }
    if (T) fprintf(T, "tensor\tclass\trows\tcols\tformat\trel_l2\tzero_scale_groups\n");
    double l2d[5] = {0}, l2n[MAXF][5] = {{0}}; uint64_t cw[5] = {0}, cby[MAXF][5] = {{0}}, zg[MAXF] = {0}, tw = 0; double t0 = now_s();
    for (int i = 0; i < n; i++) {
        const nemo_tensor_info *ti = nemo_find(&cp, names[i]); float *w = nemo_load_f32(&cp, ti); if (!w) { fprintf(stderr, "load %s failed\n", names[i]); if (!stats) for (int g = 0; g < nf; g++) pk_writer_abort(&W[g]); return 1; }
        int R = (int)rows[i], C = (int)cols[i], NG = (C + 127) / 128; double dn = 0;
        for (size_t k = 0; k < (size_t)R * C; k++) dn += (double)w[k] * w[k];
        l2d[cls[i]] += dn; cw[cls[i]] += (uint64_t)R * C; tw += (uint64_t)R * C;
        double *err = malloc((size_t)R * 8); int *bad = calloc(R, 4), *nz = calloc(R, 4);
        if (!err || !bad || !nz) { fprintf(stderr, "out of memory\n"); if (!stats) for (int g = 0; g < nf; g++) pk_writer_abort(&W[g]); return 1; }
        for (int f = 0; f < nf; f++) {
            size_t cb = (size_t)R * NG * F[f].gbytes, sb = (size_t)R * NG * 2; uint8_t *cd = malloc(cb); uint16_t *sc = malloc(sb); if (!cd || !sc) { fprintf(stderr, "out of memory\n"); if (!stats) for (int g = 0; g < nf; g++) pk_writer_abort(&W[g]); return 1; }
            memset(bad, 0, R * 4); memset(nz, 0, R * 4);
            job J = {&F[f], w, R, C, NG, cd, sc, err, bad, nz}; pk_parallel(nt, R, run_rows, &J);
            double e = 0; long z = 0; for (int r = 0; r < R; r++) { if (bad[r]) { fprintf(stderr, "%s row %d has a NaN or Inf weight; refusing\n", names[i], r); if (!stats) for (int g = 0; g < nf; g++) pk_writer_abort(&W[g]); return 1; } e += err[r]; z += nz[r]; }
            l2n[f][cls[i]] += e; cby[f][cls[i]] += cb + sb; zg[f] += (uint64_t)z;
            if (!stats && pk_writer_add(&W[f], (uint32_t)i, cd, sc)) { fprintf(stderr, "write failed: %s\n", path[f]); for (int g = 0; g < nf; g++) pk_writer_abort(&W[g]); return 1; }
            char fn[32]; pk_fmt_name(&F[f], fn, sizeof fn);
            if (T) fprintf(T, "%s\t%s\t%d\t%d\t%s\t%.6f\t%ld\n", names[i], cls_name[cls[i]], R, C, fn, sqrt(e / (dn > 0 ? dn : 1)), z);
            free(cd); free(sc);
        }
        free(err); free(bad); free(nz); free(w);
        fprintf(stderr, "[%6.0f s] %3d/%d %s %dx%d\n", now_s() - t0, i + 1, n, names[i], R, C);
    }
    if (T) fclose(T);
    int rc = 0;
    for (int f = 0; f < nf; f++) {
        char fn[32]; pk_fmt_name(&F[f], fn, sizeof fn); uint64_t fs = 0;
        if (!stats) { if (pk_writer_end(&W[f], &fs, why, sizeof why)) { fprintf(stderr, "%s: %s\n", path[f], why); rc = 1; continue; } }
        uint64_t B = 0; double a = 0, d = 0; for (int c = 0; c < 5; c++) { B += cby[f][c]; a += l2n[f][c]; d += l2d[c]; }
        printf("%s%s%s\n", fn, stats ? " (stats only)" : " pack ", stats ? "" : path[f]);
        if (!stats) printf("  generation %016llx  file %llu B (%.3f GiB)\n", (unsigned long long)W[f].gen, (unsigned long long)fs, fs / 1073741824.0);
        printf("  tensors %d  weights %llu  COMPLETE BPW %.4f (codes + f16 scales, short-group padding included)%s\n", n, (unsigned long long)tw, B * 8.0 / tw, stats ? "" : "");
        if (!stats) printf("  file bpw %.4f\n", fs * 8.0 / tw);
        for (int c = 0; c < 5; c++) if (cw[c]) printf("  %-18s weights %11llu  complete bpw %.4f  weight rel L2 %.5f\n", cls_name[c], (unsigned long long)cw[c], cby[f][c] * 8.0 / cw[c], sqrt(l2n[f][c] / l2d[c]));
        printf("  weight rel L2 (all) %.5f\n  zero-scale groups %llu\n", sqrt(a / d), (unsigned long long)zg[f]);
    }
    printf("total %.0f s\n", now_s() - t0);
    nemo_checkpoint_close(&cp); /* exit-path cleanup (code review 2026-12-10): the loader index was never released */
    return rc;
}
