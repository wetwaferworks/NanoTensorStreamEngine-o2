/* nt_admission_test.c - the hostile-input admission regression battery
 * (Second Integration and Release Hardening Directive, section 4; Crew L,
 * 2026-12-10). This battery is the regression suite of the admission contract
 * documented in ADMISSION-AUDIT-2026-12-10.md. It converts Crew G's eleven
 * audit demonstrations (D1-D11) and the directive's named hostile classes
 * (malformed codes, non-finite scales, mutated payloads, invalid shapes,
 * invalid quantization inputs) into permanent cases, each with a valid-control
 * twin proving the same site accepts legitimate input unchanged.
 *
 * Structure:
 *   Part A - production tools driven on hostile pack files (Crew G's sites).
 *   Part B - the boundary interfaces in-process: whole-pack admission and
 *            token invalidation (sfmt 1 and sfmt 2), the in-memory payload
 *            token, checked quantization, the strict padding audit, and the
 *            sfmt 2 in-memory validator seam (documented, not redesigned).
 *   Part C - ordering proofs: at every path that mints a new trusted pack
 *            from an existing pack or external data, validation precedes the
 *            transformation; a refused run leaves no output artifact.
 *
 * All fixtures are generated in-process (plus the tree's own pk_mk for the
 * plus-one fixture, byte-identical to Crew G's audit fixture). Nothing is
 * read from outside the work directory.
 *
 * usage: nt_admission_test WORKDIR TOOLSDIR
 *   WORKDIR   scratch directory for fixtures and logs (created if missing)
 *   TOOLSDIR  directory holding the built tools (the Makefile's OUT)
 * Exit status: 0 when every check passes, 1 otherwise.
 * Direction by JD. Implementation by Elfie (Muse Wonder). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#include "u_dec.h"
#include "u_dec_checked.h"
#include "u_pack.h"
#include "pk1.h"
#include "nt_pack_verify.h"
#include "nn_u8.h"

static char WD[1200], TD[1200];
static int nchecks, nfail;
#define CHECK(cond, ...) do { nchecks++; if (!(cond)) { nfail++; printf("  FAIL: "); printf(__VA_ARGS__); printf("\n"); } } while (0)

static void pj(char *buf, size_t n, const char *dir, const char *name) { snprintf(buf, n, "%s/%s", dir, name); }
static void xmkdir(const char *path) { mkdir(path, 0777); }

/* Run a command, capturing combined output into WORKDIR/<logname>.
 * Returns the child exit status, or -1 when the shell itself failed. */
static int run_log(const char *cmd, const char *logname) {
    char full[4096], lp[1400];
    pj(lp, sizeof lp, WD, logname);
    snprintf(full, sizeof full, "%s > %s 2>&1", cmd, lp);
    int rc = system(full);
    if (rc == -1) return -1;
    return WEXITSTATUS(rc);
}
static char *slurp(const char *logname) {
    char lp[1400]; pj(lp, sizeof lp, WD, logname);
    FILE *f = fopen(lp, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)n + 1); if (fread(b, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(b); return NULL; }
    b[n] = 0; fclose(f); return b;
}
static int log_has(const char *logname, const char *needle) { char *b = slurp(logname); int r = b && strstr(b, needle) != NULL; free(b); return r; }
static int log_lacks(const char *logname, const char *needle) { return !log_has(logname, needle); }

/* Copy a fixture, then patch bytes in the copy. */
static void copy_file(const char *src, const char *dst) {
    FILE *a = fopen(src, "rb"), *b = fopen(dst, "wb");
    if (!a || !b) { fprintf(stderr, "copy %s -> %s failed\n", src, dst); exit(1); }
    uint8_t buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, a)) > 0) fwrite(buf, 1, n, b);
    fclose(a); fclose(b);
}
static void poke(const char *path, uint64_t off, const uint8_t *bytes, size_t n) {
    FILE *f = fopen(path, "r+b"); if (!f) { fprintf(stderr, "poke: cannot open %s\n", path); exit(1); }
    fseek(f, (long)off, SEEK_SET); fwrite(bytes, 1, n, f); fclose(f);
}
static void poke_xor(const char *path, uint64_t off, uint8_t mask) {
    FILE *f = fopen(path, "r+b"); if (!f) { fprintf(stderr, "poke: cannot open %s\n", path); exit(1); }
    fseek(f, (long)off, SEEK_SET); int c = fgetc(f); fseek(f, (long)off, SEEK_SET); fputc(c ^ mask, f); fclose(f);
}
/* Any entry whose name contains ".nq2" (packs and their manifests alike). */
static int dir_has_pack(const char *dirpath) {
    DIR *d = opendir(dirpath); if (!d) return 0;
    struct dirent *e; int found = 0;
    while ((e = readdir(d))) if (strstr(e->d_name, ".nq2")) { found = 1; break; }
    closedir(d); return found;
}

/* ---------------- fixture generation ---------------- */
static uint64_t lcg_s;
static float frand1(void) { lcg_s = lcg_s * 6364136223846793005ull + 1442695040888963407ull; return (float)((lcg_s >> 40) & 0xffffff) / 16777216.f; }
static uint16_t f2bf(float v) { uint32_t u; memcpy(&u, &v, 4); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }

/* UDEC pack, two small tensors (the Crew G fixture shapes), sfmt-parameterized.
 * zero_cbytes0 writes tensor 0's table cbytes as 0 (payload laid out correctly):
 * the invalid-shape fixture, refused at open. */
static void fx_udec(const char *path, int bits, int sfmt, int zero_cbytes0) {
    static const struct { const char *name; int rows, cols; } TS[2] = { { "test.alpha", 4, 256 }, { "test.beta", 2, 128 } };
    ud_tensor T[2]; uint8_t *cd[2]; void *sc[2];
    int GB = ud_gbytes(bits), spg = ud_sbytes_pg(sfmt);
    uint64_t tw = 0, tg = 0;
    for (int i = 0; i < 2; i++) {
        memset(&T[i], 0, sizeof T[i]); snprintf(T[i].name, sizeof T[i].name, "%s", TS[i].name);
        T[i].rows = (uint32_t)TS[i].rows; T[i].cols = (uint32_t)TS[i].cols; T[i].ngr = (uint32_t)((TS[i].cols + UP_G - 1) / UP_G);
        cd[i] = malloc((size_t)T[i].rows * T[i].ngr * (size_t)GB); sc[i] = malloc((size_t)T[i].rows * T[i].ngr * (size_t)spg);
        float *w = malloc((size_t)TS[i].rows * TS[i].cols * 4);
        lcg_s = 0x9e3779b97f4a7c15ull ^ up_fnv(UP_FNV0, TS[i].name, strlen(TS[i].name));
        for (int r = 0; r < TS[i].rows; r++) for (int k = 0; k < TS[i].cols; k++) w[(size_t)r * TS[i].cols + k] = (frand1() - 0.5f) * 0.4f;
        for (int r = 0; r < TS[i].rows; r++) {
            uint8_t *rc = cd[i] + (size_t)r * T[i].ngr * (size_t)GB; void *rs = (uint8_t *)sc[i] + (size_t)r * T[i].ngr * (size_t)spg;
            if (sfmt == UD_SFMT_F32) ud_quant_row_f32(w + (size_t)r * TS[i].cols, TS[i].cols, bits, rc, (float *)rs);
            else ud_quant_row(w + (size_t)r * TS[i].cols, TS[i].cols, bits, rc, (uint16_t *)rs);
        }
        free(w);
        tw += (uint64_t)T[i].rows * T[i].cols; tg += (uint64_t)T[i].rows * T[i].ngr;
    }
    uint64_t hdr = ud_hdr_size(2, T), body = ud_al(hdr), pos = body;
    for (int i = 0; i < 2; i++) {
        T[i].coff = pos; T[i].cbytes = (uint64_t)T[i].rows * T[i].ngr * (uint64_t)GB; pos = ud_al(pos + T[i].cbytes);
        T[i].soff = pos; T[i].sbytes = (uint64_t)T[i].rows * T[i].ngr * (uint64_t)spg; pos = ud_al(pos + T[i].sbytes);
    }
    uint64_t gen = ud_gen_prefix(bits, 2, T);
    for (int i = 0; i < 2; i++) { gen = up_fnv(gen, cd[i], (size_t)T[i].cbytes); gen = up_fnv(gen, sc[i], (size_t)T[i].sbytes); }
    FILE *f = fopen(path, "wb"); if (!f) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
    uint32_t u32; uint64_t u64;
    fwrite("NQ2\0", 4, 1, f);
    u32 = 3; fwrite(&u32, 4, 1, f); u32 = UP_G; fwrite(&u32, 4, 1, f); u32 = (uint32_t)(1u << bits); fwrite(&u32, 4, 1, f);
    fwrite(&tw, 8, 1, f); fwrite(&tg, 8, 1, f); u32 = 2; fwrite(&u32, 4, 1, f);
    for (int i = 0; i < 2; i++) { u64 = (uint64_t)T[i].rows * T[i].ngr; fwrite(&u64, 8, 1, f); }
    fwrite(&gen, 8, 1, f);
    u32 = UD_FLAG_DECIMAL; fwrite(&u32, 4, 1, f);
    u32 = (uint32_t)bits; fwrite(&u32, 4, 1, f); u32 = (uint32_t)ud_hmax(bits); fwrite(&u32, 4, 1, f); fwrite(&u32, 4, 1, f);
    u32 = (uint32_t)sfmt; fwrite(&u32, 4, 1, f); u32 = UP_ALIGN; fwrite(&u32, 4, 1, f); u32 = 0; fwrite(&u32, 4, 1, f);
    fwrite(&body, 8, 1, f);
    for (int i = 0; i < 2; i++) {
        uint16_t L = (uint16_t)strlen(T[i].name); fwrite(&L, 2, 1, f); fwrite(T[i].name, L, 1, f);
        fwrite(&T[i].rows, 4, 1, f); fwrite(&T[i].cols, 4, 1, f); fwrite(&T[i].ngr, 4, 1, f);
        uint64_t cb = (i == 0 && zero_cbytes0) ? 0 : T[i].cbytes;
        fwrite(&T[i].coff, 8, 1, f); fwrite(&cb, 8, 1, f); fwrite(&T[i].soff, 8, 1, f); fwrite(&T[i].sbytes, 8, 1, f);
    }
    static const uint8_t Z[256] = { 0 };
    uint64_t at = hdr;
    for (int i = 0; i < 2; i++) {
        while (at < T[i].coff) { uint64_t ch = T[i].coff - at < 256 ? T[i].coff - at : 256; fwrite(Z, 1, (size_t)ch, f); at += ch; }
        fwrite(cd[i], 1, (size_t)T[i].cbytes, f); at += T[i].cbytes;
        while (at < T[i].soff) { uint64_t ch = T[i].soff - at < 256 ? T[i].soff - at : 256; fwrite(Z, 1, (size_t)ch, f); at += ch; }
        fwrite(sc[i], 1, (size_t)T[i].sbytes, f); at += T[i].sbytes;
        free(cd[i]); free(sc[i]);
    }
    fclose(f);
}

/* Uniform pack (the Crew G mk_upack fixture patterns): plain (two x.* tensors,
 * the engine/glimmer shape) or nemo (the 120 Little Nemo tensor names at 2x128). */
static const char *u_leaf(char t, int j) {
    if (t == 'M') return j == 0 ? "in_proj" : "out_proj";
    if (t == '-') return j == 0 ? "up_proj" : "down_proj";
    static const char *a[4] = { "q_proj", "k_proj", "v_proj", "o_proj" }; return a[j];
}
static int u_nslots(char t) { return t == '*' ? 4 : 2; }
static void fx_upack(const char *path, int bits, int nemo) {
    static const char PAT[57] = "M-M-M-MM-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M*-M-MM-M-M-M-M-M-";
    int cap = nemo ? 200 : 2, n = 0;
    char (*names)[160] = malloc((size_t)cap * 160); uint32_t *rows = malloc((size_t)cap * 4), *cols = malloc((size_t)cap * 4);
    if (!nemo) {
        snprintf(names[0], 160, "x.in_proj.weight"); rows[0] = 300; cols[0] = 452;
        snprintf(names[1], 160, "x.down_proj.weight"); rows[1] = 64; cols[1] = 1570; n = 2;
    } else {
        for (int l = 0; l < 56; l++) { char t = PAT[l]; for (int j = 0; j < u_nslots(t); j++) {
            snprintf(names[n], 160, "backbone.layers.%d.mixer.%s.weight", l, u_leaf(t, j)); rows[n] = 2; cols[n] = 128; n++; } }
    }
    int GB = up_gbytes(bits);
    uint8_t **cd = malloc((size_t)n * sizeof(void *)); uint16_t **sc = malloc((size_t)n * sizeof(void *));
    uint64_t tw = 0, tg = 0, hdr = 4 + 4 * 3 + 8 * 2 + 4 + 8ull * (uint64_t)n + 8 + 4 + 4 * 6 + 8;
    for (int i = 0; i < n; i++) hdr += 2 + strlen(names[i]) + 4 * 3 + 8 * 4;
    uint64_t body = ud_al(hdr), pos = body;
    uint64_t *cofs = malloc((size_t)n * 8), *sofs = malloc((size_t)n * 8), *cby = malloc((size_t)n * 8), *sby = malloc((size_t)n * 8);
    for (int i = 0; i < n; i++) {
        uint32_t ngr = (cols[i] + UP_G - 1) / UP_G;
        cd[i] = malloc((size_t)rows[i] * ngr * GB); sc[i] = malloc((size_t)rows[i] * ngr * 2);
        float *w = malloc((size_t)cols[i] * 4);
        lcg_s = 0x9e3779b97f4a7c15ull ^ up_fnv(UP_FNV0, names[i], strlen(names[i]));
        for (uint32_t r = 0; r < rows[i]; r++) { for (uint32_t k = 0; k < cols[i]; k++) w[k] = (frand1() - 0.5f) * 0.4f;
            up_quant_row(w, (int)cols[i], bits, cd[i] + (size_t)r * ngr * GB, sc[i] + (size_t)r * ngr); }
        free(w);
        tw += (uint64_t)rows[i] * cols[i]; tg += (uint64_t)rows[i] * ngr;
        cofs[i] = pos; cby[i] = (uint64_t)rows[i] * ngr * GB; pos = ud_al(pos + cby[i]);
        sofs[i] = pos; sby[i] = (uint64_t)rows[i] * ngr * 2; pos = ud_al(pos + sby[i]);
    }
    uint64_t gen = UP_FNV0; gen = up_fnv(gen, "NQ2U", 4); { uint32_t bb = (uint32_t)bits, nn = (uint32_t)n; gen = up_fnv(gen, &bb, 4); gen = up_fnv(gen, &nn, 4); }
    for (int i = 0; i < n; i++) { gen = up_fnv(gen, names[i], strlen(names[i])); gen = up_fnv(gen, &rows[i], 4); gen = up_fnv(gen, &cols[i], 4); }
    for (int i = 0; i < n; i++) { gen = up_fnv(gen, cd[i], (size_t)cby[i]); gen = up_fnv(gen, sc[i], (size_t)sby[i]); }
    FILE *f = fopen(path, "wb"); if (!f) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
    uint32_t u32; uint64_t u64;
    fwrite("NQ2\0", 4, 1, f);
    u32 = 3; fwrite(&u32, 4, 1, f); u32 = UP_G; fwrite(&u32, 4, 1, f); u32 = (uint32_t)(1u << bits); fwrite(&u32, 4, 1, f);
    fwrite(&tw, 8, 1, f); fwrite(&tg, 8, 1, f); u32 = (uint32_t)n; fwrite(&u32, 4, 1, f);
    for (int i = 0; i < n; i++) { u64 = (uint64_t)rows[i] * ((cols[i] + UP_G - 1) / UP_G); fwrite(&u64, 8, 1, f); }
    fwrite(&gen, 8, 1, f);
    u32 = UP_FLAG_UNIFORM; fwrite(&u32, 4, 1, f);
    u32 = (uint32_t)bits; fwrite(&u32, 4, 1, f); u32 = (uint32_t)up_qmax(bits); fwrite(&u32, 4, 1, f); u32 = (uint32_t)up_off(bits); fwrite(&u32, 4, 1, f);
    u32 = 1; fwrite(&u32, 4, 1, f); u32 = UP_ALIGN; fwrite(&u32, 4, 1, f); u32 = 0; fwrite(&u32, 4, 1, f);
    fwrite(&body, 8, 1, f);
    for (int i = 0; i < n; i++) { uint16_t L = (uint16_t)strlen(names[i]); uint32_t g = (cols[i] + UP_G - 1) / UP_G;
        fwrite(&L, 2, 1, f); fwrite(names[i], 1, L, f); fwrite(&rows[i], 4, 1, f); fwrite(&cols[i], 4, 1, f); fwrite(&g, 4, 1, f);
        fwrite(&cofs[i], 8, 1, f); fwrite(&cby[i], 8, 1, f); fwrite(&sofs[i], 8, 1, f); fwrite(&sby[i], 8, 1, f); }
    static const uint8_t Z[256] = { 0 };
    uint64_t at = hdr;
    for (int i = 0; i < n; i++) {
        while (at < cofs[i]) { uint64_t ch = cofs[i] - at < 256 ? cofs[i] - at : 256; fwrite(Z, 1, (size_t)ch, f); at += ch; }
        fwrite(cd[i], 1, (size_t)cby[i], f); at += cby[i];
        while (at < sofs[i]) { uint64_t ch = sofs[i] - at < 256 ? sofs[i] - at : 256; fwrite(Z, 1, (size_t)ch, f); at += ch; }
        fwrite(sc[i], 1, (size_t)sby[i], f); at += sby[i];
        free(cd[i]); free(sc[i]);
    }
    fclose(f);
    free(names); free(rows); free(cols); free(cd); free(sc); free(cofs); free(sofs); free(cby); free(sby);
}

/* ---------------- checkpoint fixtures (safetensors) ---------------- */
/* One shard: 8-byte header length, JSON header, raw bf16 data. nan_slot >= 0
 * plants a bf16 NaN (0x7fc0) at that element of the named tensor. */
typedef struct { const char *name; uint32_t rows, cols; } tspec;
static void fx_safetensors(const char *dirpath, const tspec *ts, int n, const char *nan_tensor, long nan_slot, float fill1) {
    xmkdir(dirpath);
    char hp[1400]; pj(hp, sizeof hp, dirpath, "model.safetensors");
    /* header first (sizes known), then data */
    char *hdr = malloc(1 << 20); size_t hl = 0; uint64_t off = 0;
    hl += (size_t)snprintf(hdr + hl, (1 << 20) - hl, "{");
    uint64_t *offs = malloc((size_t)n * 8);
    for (int i = 0; i < n; i++) {
        uint64_t bytes = (uint64_t)ts[i].rows * ts[i].cols * 2; offs[i] = off;
        hl += (size_t)snprintf(hdr + hl, (1 << 20) - hl, "%s\"%s\":{\"dtype\":\"BF16\",\"shape\":[%u,%u],\"data_offsets\":[%llu,%llu]}",
            i ? "," : "", ts[i].name, ts[i].rows, ts[i].cols,
            (unsigned long long)off, (unsigned long long)(off + bytes));
        off += bytes;
    }
    hl += (size_t)snprintf(hdr + hl, (1 << 20) - hl, "}");
    FILE *f = fopen(hp, "wb"); if (!f) { fprintf(stderr, "cannot write %s\n", hp); exit(1); }
    uint64_t h64 = hl; fwrite(&h64, 8, 1, f); fwrite(hdr, 1, hl, f);
    for (int i = 0; i < n; i++) {
        uint64_t cnt = (uint64_t)ts[i].rows * ts[i].cols;
        uint16_t *data = malloc((size_t)cnt * 2);
        lcg_s = 0x9e3779b97f4a7c15ull ^ up_fnv(UP_FNV0, ts[i].name, strlen(ts[i].name)) ^ 0x5eed5eedull;
        for (uint64_t k = 0; k < cnt; k++) data[k] = fill1 ? 0x3f80u : f2bf((frand1() - 0.5f) * 0.4f);
        if (nan_tensor && !strcmp(nan_tensor, ts[i].name) && nan_slot >= 0 && (uint64_t)nan_slot < cnt) data[nan_slot] = 0x7fc0u;
        fwrite(data, 2, (size_t)cnt, f); free(data);
    }
    fclose(f); free(hdr); free(offs);
}
static void fx_nemo_ckpt(const char *dirpath, int nan) {
    static const char PAT[57] = "M-M-M-MM-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M*-M-MM-M-M-M-M-M-";
    tspec ts[200]; char (*names)[160] = malloc(200 * 160); int n = 0;
    for (int l = 0; l < 56; l++) { char t = PAT[l]; for (int j = 0; j < u_nslots(t); j++) {
        snprintf(names[n], 160, "backbone.layers.%d.mixer.%s.weight", l, u_leaf(t, j));
        ts[n].name = names[n]; ts[n].rows = 2; ts[n].cols = 128; n++; } }
    fx_safetensors(dirpath, ts, n, nan ? "backbone.layers.0.mixer.in_proj.weight" : NULL, 7, 0);
    free(names);
}
static void fx_glimmer_min_ckpt(const char *dirpath, int nan) {
    static const tspec ts[2] = { { "model.language_model.embed_tokens.weight", 64, 128 }, { "lm_head.weight", 64, 128 } };
    fx_safetensors(dirpath, ts, 2, nan ? "model.language_model.embed_tokens.weight" : NULL, 3, 0);
}
/* The infer/live startup fixture: the 209 RMSNorm tensors model_load reads
 * from the checkpoint, plus a tokenizer.json with exactly 200000 vocab
 * entries and an empty merges list (gtok_load's stated requirements). */
static void fx_glimmer_full_ckpt(const char *dirpath) {
    xmkdir(dirpath);
    tspec ts[209]; char (*names)[160] = malloc(209 * 160); int n = 0;
    static const char *kinds[4] = { "input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm" };
    for (int l = 0; l < 52; l++) for (int k = 0; k < 4; k++) {
        snprintf(names[n], 160, "model.language_model.layers.%d.%s.weight", l, kinds[k]);
        ts[n].name = names[n]; ts[n].rows = 1; ts[n].cols = 6656; n++; }
    snprintf(names[n], 160, "model.language_model.norm.weight"); ts[n].name = names[n]; ts[n].rows = 1; ts[n].cols = 6656; n++;
    fx_safetensors(dirpath, ts, n, NULL, -1, 1);
    free(names);
    char tp[1400]; pj(tp, sizeof tp, dirpath, "tokenizer.json");
    FILE *f = fopen(tp, "wb"); if (!f) { fprintf(stderr, "cannot write %s\n", tp); exit(1); }
    static const char alpha[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    fprintf(f, "{\"vocab\":{");
    for (int i = 0; i < 200000; i++) {
        char key[8]; int x = i, kl = 0; char tmp[8];
        do { tmp[kl++] = alpha[x % 62]; x /= 62; } while (x);
        for (int k = 0; k < kl; k++) key[k] = tmp[kl - 1 - k]; key[kl] = 0;
        fprintf(f, "%s\"%s\":%d", i ? "," : "", key, i);
    }
    fprintf(f, "},\"merges\":[]}");
    fclose(f);
}

/* ---------------- pack payload offsets (via the family readers) -------- */
static void udec_offsets(const char *path, uint64_t *coff, uint64_t *soff) {
    ud_pack P; char why[512];
    if (ud_open(&P, path, why, sizeof why)) { fprintf(stderr, "offsets: %s\n", why); exit(1); }
    *coff = P.t[0].coff; *soff = P.t[0].soff; ud_close(&P);
}
static void upack_offsets(const char *path, uint64_t *coff, uint64_t *soff) {
    up_pack P; char why[512];
    if (up_open(&P, path, why, sizeof why)) { fprintf(stderr, "offsets: %s\n", why); exit(1); }
    *coff = P.t[0].coff; *soff = P.t[0].soff; free(P.t);
}
static void pk_offsets(const char *path, uint64_t *soff) {
    pk_pack P; char why[512];
    if (pk_open(&P, path, why, sizeof why)) { fprintf(stderr, "offsets: %s\n", why); exit(1); }
    *soff = P.t[0].soff; pk_close(&P);
}
static const uint8_t F16_INF[2] = { 0x00, 0x7e }, F16_NAN[2] = { 0x01, 0x7e }, F32_NAN[4] = { 0x00, 0x00, 0xc0, 0x7f }, FF2[2] = { 0xff, 0xff };

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: nt_admission_test WORKDIR TOOLSDIR\n"); return 2; }
    snprintf(WD, sizeof WD, "%s", argv[1]); snprintf(TD, sizeof TD, "%s", argv[2]);
    xmkdir(WD);
    char p[1400], q[1400], cmd[4096], why[512];
    uint64_t coff, soff;

    /* ---------- fixtures ---------- */
    printf("fixtures\n");
    pj(p, sizeof p, WD, "udec8.nq2"); fx_udec(p, 8, UD_SFMT_F16, 0);
    pj(p, sizeof p, WD, "udec12.nq2"); fx_udec(p, 12, UD_SFMT_F16, 0);
    pj(p, sizeof p, WD, "udec12s2.nq2"); fx_udec(p, 12, UD_SFMT_F32, 0);
    pj(p, sizeof p, WD, "udec-badshape.nq2"); fx_udec(p, 12, UD_SFMT_F16, 1);
    pj(p, sizeof p, WD, "u8.nq2"); fx_upack(p, 8, 0);
    pj(p, sizeof p, WD, "u4.nq2"); fx_upack(p, 4, 0);
    pj(p, sizeof p, WD, "u8nemo.nq2"); fx_upack(p, 8, 1);
    pj(p, sizeof p, WD, "u12.nq2"); fx_upack(p, 12, 0);
    pj(p, sizeof p, WD, "s5.nq2");
    snprintf(cmd, sizeof cmd, "%s/pk_mk %s S5:1/4", TD, p);
    CHECK(run_log(cmd, "fx-s5.log") == 0, "pk_mk could not write the plus-one fixture");
    pj(p, sizeof p, WD, "nemo-ckpt"); fx_nemo_ckpt(p, 0);
    pj(p, sizeof p, WD, "nemo-ckpt-nan"); fx_nemo_ckpt(p, 1);
    pj(p, sizeof p, WD, "glim-ckpt"); fx_glimmer_min_ckpt(p, 0);
    pj(p, sizeof p, WD, "glim-ckpt-nan"); fx_glimmer_min_ckpt(p, 1);
    pj(p, sizeof p, WD, "glimfull-ckpt"); fx_glimmer_full_ckpt(p);

    /* mutants (copies of valid fixtures, patched at reader-reported offsets) */
    pj(p, sizeof p, WD, "udec8.nq2"); pj(q, sizeof q, WD, "udec8-badcode.nq2"); copy_file(p, q);
    udec_offsets(q, &coff, &soff); { uint8_t b = 0xff; poke(q, coff, &b, 1); }
    pj(p, sizeof p, WD, "udec12.nq2"); pj(q, sizeof q, WD, "udec12-badcode.nq2"); copy_file(p, q);
    udec_offsets(q, &coff, &soff); poke(q, coff, FF2, 2);
    pj(q, sizeof q, WD, "udec12-flipscale.nq2"); copy_file(p, q);
    udec_offsets(q, &coff, &soff); poke_xor(q, soff, 0x01);
    pj(p, sizeof p, WD, "udec12s2.nq2"); pj(q, sizeof q, WD, "udec12s2-nanscale.nq2"); copy_file(p, q);
    udec_offsets(q, &coff, &soff); poke(q, soff, F32_NAN, 4);
    pj(q, sizeof q, WD, "udec12s2-flipscale.nq2"); copy_file(p, q);
    udec_offsets(q, &coff, &soff); poke_xor(q, soff, 0x01);
    pj(p, sizeof p, WD, "u8.nq2"); pj(q, sizeof q, WD, "u8-nanscale.nq2"); copy_file(p, q);
    upack_offsets(q, &coff, &soff); poke(q, soff, F16_NAN, 2);
    pj(q, sizeof q, WD, "u8-flipcode.nq2"); copy_file(p, q);
    upack_offsets(q, &coff, &soff); poke_xor(q, coff + 10, 0x01);
    pj(p, sizeof p, WD, "u4.nq2"); pj(q, sizeof q, WD, "u4-flipcode.nq2"); copy_file(p, q);
    upack_offsets(q, &coff, &soff); poke_xor(q, coff + 3, 0x01);
    pj(p, sizeof p, WD, "u8nemo.nq2"); pj(q, sizeof q, WD, "u8nemo-infscale.nq2"); copy_file(p, q);
    upack_offsets(q, &coff, &soff); poke(q, soff, F16_INF, 2);
    pj(p, sizeof p, WD, "u12.nq2"); pj(q, sizeof q, WD, "u12-infscale.nq2"); copy_file(p, q);
    upack_offsets(q, &coff, &soff); poke(q, soff, F16_INF, 2);
    pj(p, sizeof p, WD, "s5.nq2"); pj(q, sizeof q, WD, "s5-infscale.nq2"); copy_file(p, q);
    pk_offsets(q, &soff); poke(q, soff, F16_INF, 2);

    /* ---------- Part A: production tools on hostile packs (D1-D11) ---------- */
    printf("Part A: production consumers refuse hostile packs\n");
    /* D1/D2: malformed codes into the Split DTC lane (the audit's memory-safety hole) */
    pj(p, sizeof p, WD, "udec8-badcode.nq2"); snprintf(cmd, sizeof cmd, "%s/u_dtc_dec --pack %s", TD, p);
    CHECK(run_log(cmd, "a1.log") != 0 && log_has("a1.log", "code 255 outside the UDEC8 range 0..198"), "D1: u_dtc_dec did not refuse the UDEC8 code-255 pack by name");
    pj(p, sizeof p, WD, "udec8.nq2"); snprintf(cmd, sizeof cmd, "%s/u_dtc_dec --pack %s", TD, p);
    CHECK(run_log(cmd, "a1c.log") == 0 && log_has("a1c.log", "PASS"), "D1 control: u_dtc_dec rejected or failed the valid UDEC8 pack");
    pj(p, sizeof p, WD, "udec12-badcode.nq2"); snprintf(cmd, sizeof cmd, "%s/u_dtc_dec --pack %s", TD, p);
    CHECK(run_log(cmd, "a2.log") != 0 && log_has("a2.log", "code 4095 outside the UDEC12 range 0..1998"), "D2: u_dtc_dec did not refuse the UDEC12 code-4095 pack by name");
    pj(p, sizeof p, WD, "udec12.nq2"); snprintf(cmd, sizeof cmd, "%s/u_dtc_dec --pack %s", TD, p);
    CHECK(run_log(cmd, "a2c.log") == 0 && log_has("a2c.log", "PASS"), "D2 control: u_dtc_dec rejected or failed the valid UDEC12 pack");
    /* D3-D5: non-finite scales into the three DTC lane tools */
    pj(p, sizeof p, WD, "s5-infscale.nq2"); snprintf(cmd, sizeof cmd, "%s/pk_dtc --pack %s", TD, p);
    CHECK(run_log(cmd, "a3.log") != 0 && log_has("a3.log", "scale is not finite"), "D3: pk_dtc did not refuse the Inf-scale pack");
    pj(p, sizeof p, WD, "s5.nq2"); snprintf(cmd, sizeof cmd, "%s/pk_dtc --pack %s", TD, p);
    CHECK(run_log(cmd, "a3c.log") == 0 && log_has("a3c.log", "PASS"), "D3 control: pk_dtc rejected or failed the valid plus-one pack");
    pj(p, sizeof p, WD, "u8-nanscale.nq2"); snprintf(cmd, sizeof cmd, "%s/u_dtc_sgn --pack %s", TD, p);
    CHECK(run_log(cmd, "a4.log") != 0 && log_has("a4.log", "scale is not finite"), "D4: u_dtc_sgn did not refuse the NaN-scale pack");
    pj(p, sizeof p, WD, "u8.nq2"); snprintf(cmd, sizeof cmd, "%s/u_dtc_sgn --pack %s", TD, p);
    CHECK(run_log(cmd, "a4c.log") == 0 && log_has("a4c.log", "PASS"), "D4 control: u_dtc_sgn rejected or failed the valid U8 pack");
    pj(p, sizeof p, WD, "u12-infscale.nq2"); snprintf(cmd, sizeof cmd, "%s/u_dtc_r16 --pack %s", TD, p);
    CHECK(run_log(cmd, "a5.log") != 0 && log_has("a5.log", "scale is not finite"), "D5: u_dtc_r16 did not refuse the Inf-scale pack");
    pj(p, sizeof p, WD, "u12.nq2"); snprintf(cmd, sizeof cmd, "%s/u_dtc_r16 --pack %s", TD, p);
    CHECK(run_log(cmd, "a5c.log") == 0 && log_has("a5c.log", "PASS"), "D5 control: u_dtc_r16 rejected or failed the valid U12 pack");
    /* D6: non-finite scale into the statistics tool */
    pj(p, sizeof p, WD, "nemo-ckpt"); pj(q, sizeof q, WD, "mix-mutant.tsv");
    { char up[1400], ck[1400]; pj(up, sizeof up, WD, "u8nemo-infscale.nq2"); pj(ck, sizeof ck, WD, "nemo-ckpt");
      snprintf(cmd, sizeof cmd, "%s/pk_mixstat --ckpt %s --out %s --upack %s --max-tensors 2", TD, ck, q, up); }
    CHECK(run_log(cmd, "a6.log") != 0 && log_has("a6.log", "scale is not finite"), "D6: pk_mixstat did not refuse the Inf-scale pack");
    pj(q, sizeof q, WD, "mix-valid.tsv");
    { char up[1400], ck[1400]; pj(up, sizeof up, WD, "u8nemo.nq2"); pj(ck, sizeof ck, WD, "nemo-ckpt");
      snprintf(cmd, sizeof cmd, "%s/pk_mixstat --ckpt %s --out %s --upack %s --max-tensors 2", TD, ck, q, up); }
    CHECK(run_log(cmd, "a6c.log") == 0 && log_has("a6c.log", "pk_mixstat: 2 tensors"), "D6 control: pk_mixstat rejected or failed the valid pack");
    /* D9: malformed code into the Glimmer inference tool's model_load */
    { char ck[1400], pk[1400]; pj(ck, sizeof ck, WD, "glimfull-ckpt"); pj(pk, sizeof pk, WD, "udec8-badcode.nq2");
      snprintf(cmd, sizeof cmd, "%s/nq2_glimmer_infer --ckpt %s --pack %s run", TD, ck, pk); }
    CHECK(run_log(cmd, "a9.log") != 0 && log_has("a9.log", "code 255 outside the UDEC8 range") && log_lacks("a9.log", "not in checkpoint or pack"),
          "D9: glimmer infer did not refuse the bad-code pack at model_load");
    { char ck[1400], pk[1400]; pj(ck, sizeof ck, WD, "glimfull-ckpt"); pj(pk, sizeof pk, WD, "udec8.nq2");
      snprintf(cmd, sizeof cmd, "%s/nq2_glimmer_infer --ckpt %s --pack %s run", TD, ck, pk); }
    run_log(cmd, "a9c.log");
    CHECK(log_has("a9c.log", "not in checkpoint or pack") && log_lacks("a9c.log", "outside the UDEC8 range"),
          "D9 control: glimmer infer did not admit the valid pack through model_load");
    /* D10: non-finite scale into the Glimmer live tool's model_load */
    { char ck[1400], pk[1400]; pj(ck, sizeof ck, WD, "glimfull-ckpt"); pj(pk, sizeof pk, WD, "u8-nanscale.nq2");
      snprintf(cmd, sizeof cmd, "%s/nq2_glimmer_live --ckpt %s --pack %s run", TD, ck, pk); }
    CHECK(run_log(cmd, "a10.log") != 0 && log_has("a10.log", "scale is not finite") && log_lacks("a10.log", "fast path"),
          "D10: glimmer live did not refuse the NaN-scale pack at model_load");
    { char ck[1400], pk[1400]; pj(ck, sizeof ck, WD, "glimfull-ckpt"); pj(pk, sizeof pk, WD, "u8.nq2");
      snprintf(cmd, sizeof cmd, "%s/nq2_glimmer_live --ckpt %s --pack %s run", TD, ck, pk); }
    run_log(cmd, "a10c.log");
    CHECK(log_has("a10c.log", "fast path") && log_lacks("a10c.log", "scale is not finite"),
          "D10 control: glimmer live did not admit the valid pack through model_load");
    /* D11: invalid quantization input into the diagnostic writer */
    { char ck[1400]; pj(ck, sizeof ck, WD, "nemo-ckpt-nan");
      snprintf(cmd, sizeof cmd, "%s/pk_diag %s backbone.layers.0.mixer.in_proj.weight U5 S5:1/4", TD, ck); }
    CHECK(run_log(cmd, "a11.log") != 0 && log_has("a11.log", "non-finite"), "D11: pk_diag did not refuse the NaN checkpoint row");
    { char ck[1400]; pj(ck, sizeof ck, WD, "nemo-ckpt");
      snprintf(cmd, sizeof cmd, "%s/pk_diag %s backbone.layers.0.mixer.in_proj.weight U5 S5:1/4", TD, ck); }
    CHECK(run_log(cmd, "a11c.log") == 0, "D11 control: pk_diag rejected the valid checkpoint");
    /* sfmt 2 at the gate: mutated payload and non-finite scale refused; valid admitted */
    pj(p, sizeof p, WD, "udec12s2-flipscale.nq2"); snprintf(cmd, sizeof cmd, "%s/pk_check %s", TD, p);
    CHECK(run_log(cmd, "a12.log") != 0 && log_has("a12.log", "generation hash mismatch"), "sfmt 2: pk_check did not refuse the payload-mutated pack on its hash");
    pj(p, sizeof p, WD, "udec12s2-nanscale.nq2"); snprintf(cmd, sizeof cmd, "%s/pk_check %s", TD, p);
    CHECK(run_log(cmd, "a13.log") != 0 && log_has("a13.log", "REFUSED"), "sfmt 2: pk_check did not refuse the NaN-scale pack");
    pj(p, sizeof p, WD, "udec12s2.nq2"); snprintf(cmd, sizeof cmd, "%s/pk_check %s", TD, p);
    CHECK(run_log(cmd, "a13c.log") == 0 && log_has("a13c.log", "OK"), "sfmt 2 control: pk_check rejected the valid pack");
    /* invalid shape at the file level: zeroed byte-count field refused at open */
    pj(p, sizeof p, WD, "udec-badshape.nq2"); snprintf(cmd, sizeof cmd, "%s/pk_check %s", TD, p);
    CHECK(run_log(cmd, "a14.log") != 0 && log_has("a14.log", "byte counts do not match its shape"), "shape: pk_check did not refuse the zeroed byte-count pack at open");
    /* Crew L fix: the CRT audit tool admits before it decodes */
    pj(p, sizeof p, WD, "u8-flipcode.nq2"); snprintf(cmd, sizeof cmd, "%s/u_crt_audit --pack %s --max-tensors 1 --rows 2 --vectors 2", TD, p);
    CHECK(run_log(cmd, "a15.log") != 0 && log_has("a15.log", "generation hash mismatch"), "L1: u_crt_audit did not refuse the payload-flipped pack at load");
    pj(p, sizeof p, WD, "u8-nanscale.nq2"); snprintf(cmd, sizeof cmd, "%s/u_crt_audit --pack %s --max-tensors 1 --rows 2 --vectors 2", TD, p);
    CHECK(run_log(cmd, "a16.log") != 0 && log_has("a16.log", "scale is not finite"), "L1: u_crt_audit did not refuse the NaN-scale pack at load");
    pj(p, sizeof p, WD, "u8.nq2"); snprintf(cmd, sizeof cmd, "%s/u_crt_audit --pack %s --max-tensors 1 --rows 2 --vectors 2", TD, p);
    CHECK(run_log(cmd, "a16c.log") == 0 && log_has("a16c.log", "AUDIT: PASS"), "L1 control: u_crt_audit rejected or failed the valid pack");

    /* ---------- Part B: the boundary interfaces in-process ---------- */
    printf("Part B: admission, tokens, checked quantization\n");
    /* D8: the Little Nemo engine reader (production API, linked directly) */
    pj(p, sizeof p, WD, "u8-nanscale.nq2");
    { nemo_u8pack *np = nemo_u8pack_open(p, why, sizeof why);
      CHECK(np == NULL && strstr(why, "scale is not finite") != NULL, "D8: nemo_u8pack_open did not refuse the NaN-scale pack (why: %s)", why); }
    pj(p, sizeof p, WD, "u8.nq2");
    { nemo_u8pack *np = nemo_u8pack_open(p, why, sizeof why);
      CHECK(np != NULL, "D8 control: nemo_u8pack_open refused the valid pack (%s)", why);
      if (np) { nemo_u8mat m; uint8_t *cd; uint16_t *sc;
        CHECK(nemo_u8pack_find(np, "x.in_proj.weight", &m) == 0, "D8 control: tensor not found");
        CHECK(nemo_u8pack_fetch(np, &m, &cd, &sc) == 0, "D8 control: fetch failed");
        float *x = malloc((size_t)m.cols_p * 4), *y = malloc((size_t)m.rows * 4);
        for (int k = 0; k < m.cols_p; k++) x[k] = 0.01f;
        nemo_linear_u8_rows(0, cd, sc, m.cols_p, x, y, 0, m.rows);
        int nbad = 0; for (int r = 0; r < m.rows; r++) if (!isfinite(y[r])) nbad++;
        CHECK(nbad == 0, "D8 control: engine produced %d non-finite outputs on the valid pack", nbad);
        free(x); free(y); free(cd); free(sc); nemo_u8pack_close(np); } }
    /* Whole-pack admission and token invalidation, sfmt 1 (work item 4) */
    pj(p, sizeof p, WD, "udec12.nq2"); pj(q, sizeof q, WD, "adm1.nq2"); copy_file(p, q);
    { ud_admitted A;
      CHECK(ud_admit_pack(&A, q, why, sizeof why) == 0, "admission: ud_admit_pack refused the valid sfmt 1 pack (%s)", why);
      CHECK(ud_admission_intact(&A, why, sizeof why) == 0, "admission: fresh sfmt 1 admission not intact (%s)", why);
      udec_offsets(q, &coff, &soff); poke_xor(q, soff, 0x01);   /* scale byte flip: still finite and legal; only the hash can catch it */
      CHECK(ud_admission_intact(&A, why, sizeof why) != 0, "token: sfmt 1 admission remained valid after a payload scale mutation");
      ud_admission_close(&A); }
    pj(q, sizeof q, WD, "adm2.nq2"); copy_file(p, q);
    { ud_admitted A;
      CHECK(ud_admit_pack(&A, q, why, sizeof why) == 0, "admission: ud_admit_pack refused the valid sfmt 1 pack (2) (%s)", why);
      udec_offsets(q, &coff, &soff); poke_xor(q, coff + 5, 0x01);   /* code-region mutation */
      CHECK(ud_admission_intact(&A, why, sizeof why) != 0, "token: sfmt 1 admission remained valid after a payload code mutation");
      ud_admission_close(&A); }
    /* Whole-pack admission and token invalidation, sfmt 2 */
    pj(p, sizeof p, WD, "udec12s2.nq2"); pj(q, sizeof q, WD, "adm3.nq2"); copy_file(p, q);
    { ud_admitted A;
      CHECK(ud_admit_pack(&A, q, why, sizeof why) == 0, "admission: ud_admit_pack refused the valid sfmt 2 pack (%s)", why);
      CHECK(ud_admission_intact(&A, why, sizeof why) == 0, "admission: fresh sfmt 2 admission not intact (%s)", why);
      udec_offsets(q, &coff, &soff); poke_xor(q, soff, 0x01);
      CHECK(ud_admission_intact(&A, why, sizeof why) != 0, "token: sfmt 2 admission remained valid after a payload scale mutation");
      ud_admission_close(&A); }
    /* The in-memory payload token (Crew A's section 5.2 boundary) */
    { ud_tensor T; memset(&T, 0, sizeof T); snprintf(T.name, sizeof T.name, "tok.test");
      T.rows = 2; T.cols = 256; T.ngr = 2;
      int GB = ud_gbytes(12); T.cbytes = (uint64_t)T.rows * T.ngr * GB; T.sbytes = (uint64_t)T.rows * T.ngr * 2;
      uint8_t *cd = malloc(T.cbytes); uint16_t *sc = malloc(T.sbytes);
      float w[256]; lcg_s = 0xabcdef1234567ull;
      for (int r = 0; r < 2; r++) { for (int k = 0; k < 256; k++) w[k] = (frand1() - 0.5f) * 0.4f;
        ud_quant_row(w, 256, 12, cd + (size_t)r * T.ngr * GB, sc + (size_t)r * T.ngr); }
      ud_payload_token tok;
      CHECK(ud_validate_payload(12, &T, cd, sc, &tok, why, sizeof why) == 0, "token: ud_validate_payload refused a valid payload (%s)", why);
      CHECK(ud_payload_token_intact(&tok, 12, &T, cd, sc) == 1, "token: fresh token not intact");
      cd[3] ^= 0x01; CHECK(ud_payload_token_intact(&tok, 12, &T, cd, sc) == 0, "token: code mutation did not invalidate the token"); cd[3] ^= 0x01;
      ((uint8_t *)sc)[1] ^= 0x01; CHECK(ud_payload_token_intact(&tok, 12, &T, cd, sc) == 0, "token: scale mutation did not invalidate the token"); ((uint8_t *)sc)[1] ^= 0x01;
      T.ngr = 3; CHECK(ud_payload_token_intact(&tok, 12, &T, cd, sc) == 0, "token: geometry change did not invalidate the token"); T.ngr = 2;
      /* invalid shape at the boundary validator */
      ud_tensor T2 = T; T2.cbytes = 0;
      CHECK(ud_validate_payload(12, &T2, cd, sc, &tok, why, sizeof why) != 0 && strstr(why, "byte counts do not match its shape") != NULL,
            "shape: ud_validate_payload did not refuse the zeroed byte-count tensor by name (why: %s)", why);
      free(cd); free(sc); }
    /* Invalid quantization inputs at the checked interface */
    { float w[256]; uint8_t cd[2 * 192]; uint16_t sc[2]; uint8_t cd2[2 * 192]; uint16_t sc2[2];
      for (int k = 0; k < 256; k++) w[k] = (k - 128) * 0.001f;
      memset(cd, 0xab, sizeof cd); memset(sc, 0xab, sizeof sc);
      w[5] = NAN;
      CHECK(ud_quant_row_checked(w, 256, 12, cd, sc, why, sizeof why) != 0 && strstr(why, "NaN") != NULL,
            "quantize: NaN row not refused by name (why: %s)", why);
      int untouched = 1; for (size_t i = 0; i < sizeof cd; i++) if (cd[i] != 0xab) untouched = 0;
      for (size_t i = 0; i < sizeof sc; i++) if (((uint8_t *)sc)[i] != 0xab) untouched = 0;
      CHECK(untouched, "quantize: refused NaN row left partial output behind");
      w[5] = INFINITY;
      CHECK(ud_quant_row_checked(w, 256, 12, cd, sc, why, sizeof why) != 0 && strstr(why, "infinite") != NULL,
            "quantize: +Inf row not refused by name (why: %s)", why);
      uint8_t one; int sat;
      CHECK(udec_encode_checked(NAN, &one, &sat, why, sizeof why) != 0, "quantize: scalar NaN not refused");
      w[5] = 0.0f;
      CHECK(ud_quant_row_checked(w, 256, 12, cd, sc, why, sizeof why) == 0, "quantize control: finite row refused (%s)", why);
      ud_quant_row(w, 256, 12, cd2, sc2);
      CHECK(memcmp(cd, cd2, sizeof cd) == 0 && memcmp(sc, sc2, sizeof sc) == 0, "quantize control: checked output differs from the unchecked fast path"); }
    /* sfmt 2 in-memory payloads: the format-aware checker, and the documented
     * validator seam (ud_validate_payload is binary16-typed; it refuses sfmt 2
     * byte counts, the safe direction; file-facing admission covers sfmt 2). */
    { ud_tensor T; memset(&T, 0, sizeof T); snprintf(T.name, sizeof T.name, "sfx.test");
      T.rows = 2; T.cols = 256; T.ngr = 2;
      int GB = ud_gbytes(12); T.cbytes = (uint64_t)T.rows * T.ngr * GB; T.sbytes = (uint64_t)T.rows * T.ngr * 4;
      uint8_t *cd = malloc(T.cbytes); float *sc = malloc(T.sbytes);
      float w[256]; lcg_s = 0x1234567abcdefull;
      for (int r = 0; r < 2; r++) { for (int k = 0; k < 256; k++) w[k] = (frand1() - 0.5f) * 0.4f;
        ud_quant_row_f32(w, 256, 12, cd + (size_t)r * T.ngr * GB, sc + (size_t)r * T.ngr); }
      CHECK(ud_check_tensor_sfmt(12, UD_SFMT_F32, &T, cd, sc, why, sizeof why) == 0, "sfmt 2: format-aware checker refused a valid payload (%s)", why);
      float keep = sc[0]; sc[0] = NAN;
      CHECK(ud_check_tensor_sfmt(12, UD_SFMT_F32, &T, cd, sc, why, sizeof why) != 0 && strstr(why, "scale is not finite") != NULL,
            "sfmt 2: NaN binary32 scale not refused by name (why: %s)", why);
      sc[0] = -1.0f;
      CHECK(ud_check_tensor_sfmt(12, UD_SFMT_F32, &T, cd, sc, why, sizeof why) != 0 && strstr(why, "negative scale") != NULL,
            "sfmt 2: negative binary32 scale not refused by name (why: %s)", why);
      sc[0] = keep;
      ud_payload_token tok;
      CHECK(ud_validate_payload(12, &T, cd, (const uint16_t *)sc, &tok, why, sizeof why) != 0 && strstr(why, "byte counts do not match") != NULL,
            "sfmt 2 seam: the binary16-typed payload validator did not refuse the sfmt 2 payload (why: %s)", why);
      free(cd); free(sc); }
    /* The container gate: admission, and the strict padding tripwire */
    pj(p, sizeof p, WD, "udec12.nq2");
    CHECK(nt_pack_admit(p, NT_FAM_UDEC, why, sizeof why) == 0, "gate: nt_pack_admit refused the valid pack (%s)", why);
    CHECK(nt_pack_verify_strict(p, NT_FAM_UDEC, NULL, why, sizeof why) == 0, "gate: strict verify refused the valid pack (%s)", why);
    pj(q, sizeof q, WD, "udec12-flipscale.nq2");
    CHECK(nt_pack_admit(q, NT_FAM_UDEC, why, sizeof why) != 0, "gate: nt_pack_admit admitted the payload-mutated pack");
    pj(q, sizeof q, WD, "udec12-pad.nq2"); copy_file(p, q);
    { ud_pack P; if (ud_open(&P, q, why, sizeof why)) { fprintf(stderr, "gate: %s\n", why); return 1; }
      uint64_t hdr = ud_hdr_size(P.n, P.t); uint64_t body = P.body; ud_close(&P);
      CHECK(body > hdr + 2, "gate: fixture has no header padding to flip");
      poke_xor(q, hdr + 2, 0x40); }
    CHECK(nt_pack_admit(q, NT_FAM_UDEC, why, sizeof why) == 0, "gate: padding mutation changed admission (it must not: padding is not payload)");
    CHECK(nt_pack_verify_strict(q, NT_FAM_UDEC, NULL, why, sizeof why) == 2 && strstr(why, "strict padding audit") != NULL,
          "gate: strict verify did not trip on the nonzero padding byte (why: %s)", why);

    /* ---------- Part C: validation precedes minting (work item 3) ---------- */
    printf("Part C: ordering proofs at every minting path\n");
    /* Each entry: source kind, hostile argument builder, refusal needle.
     * Hostile run: refusal with the needle and NO pack artifact in the out dir.
     * Control run: exit 0 and a pack artifact present. */
    { static const struct { const char *id, *fmt, *src, *needle; } ORD[8] = {
        { "C1 from-pack sfmt1", "%s/nq2_udec_conv --from-pack %s --out-dir %s --bits 8", "u4-flipcode.nq2", "generation hash mismatch" },
        { "C2 from-pack sfmt2", "%s/nq2_udec_conv --from-pack %s --out-dir %s --bits 8 --sfmt 2", "u4-flipcode.nq2", "generation hash mismatch" },
        { "C3 udec_conv nemo", "%s/nq2_udec_conv --ckpt %s --model nemo --out-dir %s --bits 8", "nemo-ckpt-nan", "NaN or Inf" },
        { "C4 udec_conv glimmer", "%s/nq2_udec_conv --ckpt %s --model glimmer --out-dir %s --bits 8", "glim-ckpt-nan", "NaN or Inf" },
        { "C5 uconv", "%s/nq2_uconv --ckpt %s --out-dir %s --bits 8", "nemo-ckpt-nan", "NaN or Inf" },
        { "C6 uconv_glimmer", "%s/nq2_uconv_glimmer --ckpt %s --out-dir %s --bits 8", "glim-ckpt-nan", "NaN or Inf" },
        { "C7 plusone", "%s/nq2_plusone --ckpt %s --out-dir %s --formats U5", "nemo-ckpt-nan", "NaN or Inf" },
        { "C8 mconv", "%s/pk_mconv --ckpt %s --out-dir %s --format U4M", "nemo-ckpt-nan", "NaN or Inf" },
      };
      static const char *CTL[8] = { "u4.nq2", "u4.nq2", "nemo-ckpt", "glim-ckpt", "nemo-ckpt", "glim-ckpt", "nemo-ckpt", "nemo-ckpt" };
      for (int i = 0; i < 8; i++) {
        char src[1400], od[1400], logn[64];
        pj(src, sizeof src, WD, ORD[i].src); pj(od, sizeof od, WD, "ord-h"); xmkdir(od);
        snprintf(cmd, sizeof cmd, ORD[i].fmt, TD, src, od);
        snprintf(logn, sizeof logn, "c%dh.log", i + 1);
        int rc = run_log(cmd, logn);
        CHECK(rc != 0 && log_has(logn, ORD[i].needle) && !dir_has_pack(od),
              "%s: hostile run not refused before minting (rc %d, needle '%s', artifact %s)",
              ORD[i].id, rc, ORD[i].needle, dir_has_pack(od) ? "PRESENT" : "absent");
        pj(src, sizeof src, WD, CTL[i]); pj(od, sizeof od, WD, "ord-c"); xmkdir(od);
        snprintf(cmd, sizeof cmd, ORD[i].fmt, TD, src, od);
        snprintf(logn, sizeof logn, "c%dc.log", i + 1);
        rc = run_log(cmd, logn);
        CHECK(rc == 0 && dir_has_pack(od), "%s control: valid source did not mint a pack (rc %d)", ORD[i].id, rc);
        /* reset both out dirs for the next path */
        snprintf(cmd, sizeof cmd, "rm -rf %s/ord-h %s/ord-c", WD, WD); if (system(cmd)) return 1;
      } }

    printf("nt_admission_test: %d checks, %d failures\n", nchecks, nfail);
    return nfail ? 1 : 0;
}
