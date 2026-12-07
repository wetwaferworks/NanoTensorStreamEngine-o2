/* pk_test.c - unit and damaged-pack tests for the plus-one family (pk1.h). Pure C.
 * Build with -DPK_WITH_UPACK to add the U-series cross-checks against u_pack.h (the root build does).
 * usage: pk_test [work-dir]   (writes small synthetic packs there and removes them) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "pk1.h"
#include "pk_thr.h"
#ifdef PK_WITH_UPACK
#include "u_pack.h"
#endif
static int g_pass = 0, g_fail = 0;
#define CHECK(c, ...) do { if (c) g_pass++; else { g_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)
static uint64_t g_rs = 0x9e3779b97f4a7c15ull;
static uint64_t rnd(void) { uint64_t z = (g_rs += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
static float frand(void) { return (float)((rnd() >> 11) * (1.0 / 9007199254740992.0)) * 2.f - 1.f; }
/* bf16-exact random weight with a heavy-ish tail */
static float wrand(void) { float a = frand() + frand() + frand(); if ((rnd() & 63) == 0) a *= 8.f; uint32_t u; memcpy(&u, &a, 4); u &= 0xffff0000u; memcpy(&a, &u, 4); return a * 0.02f; }
static const char *ALL[] = {"S5:1/4", "S5:3/8", "S5:1/2", "S7:1/4", "S7:3/8", "S7:1/2", "S9c:1/4", "S9c:3/8", "S9c:1/2", "U5", "U7", "U9", "U4M", "U6M"};
#define NALL ((int)(sizeof ALL / sizeof ALL[0]))

static void t_shapes(void) {
    char why[256]; pk_fmt F;
    /* r = 1/4 of the base step at every rung = the uniform midpoint grid with twice the levels */
    for (int b = 4; b <= 8; b += 2) {
        CHECK(!pk_fmt_init(&F, PK_S, b, b + 1, 1, 4, why, sizeof why), "init S%d r=1/4: %s", b + 1, why);
        int M = 2 << b; CHECK(F.nval == M, "S%d r=1/4 distinct values %d, want %d", b + 1, F.nval, M);
        int ok = 1; for (int i = 0; i < F.nval; i++) if (F.sv[i] * M != (2 * i + 1 - M) * F.unit) ok = 0;   /* value/unit == (2i+1-M)/M */
        CHECK(ok, "S%d r=1/4 values are not the uniform %d-level midpoint grid", b + 1, M);
        for (int c = 0; c < F.ncodes; c++) CHECK(F.canon[c], "S%d r=1/4 code %d not canonical (no duplicates expected)", b + 1, c);
    }
    /* r = 1/2: 2N+1 distinct values (17 at 4+1), zero and both endpoints exact */
    for (int b = 4; b <= 8; b += 2) {
        pk_fmt_init(&F, PK_S, b, b + 1, 1, 2, why, sizeof why); int N = 1 << b;
        CHECK(F.nval == N + 1, "S%d r=1/2 distinct values %d, want %d", b + 1, F.nval, N + 1);
        CHECK(F.sv[0] == -F.unit && F.sv[F.nval - 1] == F.unit, "S%d r=1/2 endpoints are not +-1 x scale", b + 1);
        int z = 0; for (int i = 0; i < F.nval; i++) if (F.sv[i] == 0) z = 1; CHECK(z, "S%d r=1/2 has no exact zero", b + 1);
        int nc = 0; for (int c = 0; c < F.ncodes; c++) nc += !F.canon[c]; CHECK(nc == N - 1, "S%d r=1/2 duplicate codes %d, want %d", b + 1, nc, N - 1);
        /* canonical = the lower code of each pair: (j,+) = 2j+1 is kept, (j+1,-) = 2j+2 is the duplicate */
        for (int j = 0; j + 1 < N; j++) CHECK(F.canon[2 * j + 1] && !F.canon[2 * j + 2] && F.val[2 * j + 1] == F.val[2 * j + 2], "S%d r=1/2 pair %d canonical rule", b + 1, j);
        CHECK(F.val[F.zcode] == 0, "S%d r=1/2 zero code does not decode to 0", b + 1);
    }
    if (F.nval == 17) {} /* silence */
    pk_fmt_init(&F, PK_S, 4, 5, 1, 2, why, sizeof why); CHECK(F.nval == 17, "4+1 r=1/2 must have 17 values (got %d)", F.nval);
    /* r = 3/8 at 4+1: positive values in 64ths 1, 7, 9, 15, ..., 57, 63 (design section 2) */
    pk_fmt_init(&F, PK_S, 4, 5, 3, 8, why, sizeof why);
    static const int want[16] = {1, 7, 9, 15, 17, 23, 25, 31, 33, 39, 41, 47, 49, 55, 57, 63};
    CHECK(F.nval == 32 && F.unit == 64, "4+1 r=3/8 shape: %d values, unit %d", F.nval, F.unit);
    int ok = 1; for (int i = 0; i < 16; i++) if (F.sv[16 + i] != want[i] || F.sv[15 - i] != -want[i]) ok = 0; CHECK(ok, "4+1 r=3/8 values differ from the design");
    /* family membership: ratios and widths outside the family are refused */
    CHECK(pk_fmt_init(&F, PK_S, 4, 5, 1, 3, why, sizeof why), "ratio 1/3 accepted");
    CHECK(pk_fmt_init(&F, PK_S, 5, 6, 1, 4, why, sizeof why), "base 5 accepted");
    CHECK(pk_fmt_init(&F, PK_S, 4, 6, 1, 4, why, sizeof why), "4+2 accepted");
    CHECK(pk_fmt_init(&F, PK_U, 0, 4, 0, 0, why, sizeof why), "U4 accepted by the plus-one container (U4 belongs to the U series)");
    CHECK(pk_fmt_parse(&F, "S9c:3/8", why, sizeof why) == 0 && F.base == 8 && F.R == 3, "parse S9c:3/8");
    CHECK(pk_fmt_parse(&F, "S9:3/8", why, sizeof why) != 0, "parse S9 accepted");
}
/* reference midpoint-uniform quantizer, written independently: nearest odd multiple of 1/M (M levels) */
static float mid_ref(float w, float sd, int M) {
    double y = (double)w / ((double)sd / M);          /* in units of 1/M of the scale */
    double best = 0; int bo = 0; double bd = 1e300;
    for (int o = -(M - 1); o <= M - 1; o += 2) { double d = fabs((double)w - (double)((float)o * (float)(sd / M))); if (d < bd || (d == bd && (abs(o) < abs(bo) || (abs(o) == abs(bo) && o > bo)))) { bd = d; bo = o; best = o; } }
    (void)y; (void)best; return (float)bo * (float)(sd / M);
}
static void t_uniform_equiv(void) {
    char why[256]; pk_fmt F; int cols = 1000, NG = (cols + 127) / 128;
    for (int b = 4; b <= 8; b += 2) {
        pk_fmt_init(&F, PK_S, b, b + 1, 1, 4, why, sizeof why); int M = 2 << b; long bad = 0;
        float *w = malloc(cols * 4), *d = malloc(cols * 4); uint8_t *cd = calloc(NG, F.gbytes); uint16_t *sc = calloc(NG, 2);
        for (int rep = 0; rep < 50; rep++) {
            for (int k = 0; k < cols; k++) w[k] = wrand();
            pk_quant_row(&F, w, cols, cd, sc); pk_decode_row(&F, cd, sc, cols, d);
            for (int k = 0; k < cols; k++) { float sd = pk_h2f(sc[k / 128]); if (memcmp(&d[k], &(float){mid_ref(w[k], sd, M)}, 4)) bad++; }
        }
        CHECK(bad == 0, "S%d r=1/4 decode differs from the independent uniform-%d midpoint quantizer in %ld weights", b + 1, b + 1, bad);
        free(w); free(d); free(cd); free(sc);
    }
}
/* every weight decodes to the nearest representable value (brute force over all codes) */
static void t_nearest(void) {
    char why[256]; int cols = 777, NG = (cols + 127) / 128;
    for (int f = 0; f < NALL; f++) {
        pk_fmt F; pk_fmt_parse(&F, ALL[f], why, sizeof why); long bad = 0, tie = 0;
        float *w = malloc(cols * 4), *d = malloc(cols * 4); uint8_t *cd = calloc(NG, F.gbytes); uint16_t *sc = calloc(NG, 2);
        for (int rep = 0; rep < 30; rep++) {
            for (int k = 0; k < cols; k++) w[k] = wrand();
            if (rep == 1) for (int k = 0; k < cols; k += 7) w[k] = 0.f;
            pk_quant_row(&F, w, cols, cd, sc); pk_decode_row(&F, cd, sc, cols, d);
            for (int k = 0; k < cols; k++) {
                float qf = pk_h2f(sc[k / 128]) * F.inv_unit; double bd = 1e300; int first = F.kind == PK_U ? 1 : 0;
                for (int c = first; c < F.ncodes; c++) { double e = fabs((double)w[k] - (double)((float)F.val[c] * qf)); if (e < bd) bd = e; }
                double e = fabs((double)w[k] - (double)d[k]);
                if (F.kind == PK_S && e > bd) bad++;
                if (F.kind == PK_U && e > bd * (1 + 1e-6) + 1e-30) tie++;   /* U keeps the U-series rintf recipe */
            }
        }
        CHECK(bad == 0, "%s: %ld weights not at the nearest representable value", ALL[f], bad);
        CHECK(tie == 0, "%s: %ld weights farther than nearest", ALL[f], tie);
        free(w); free(d); free(cd); free(sc);
    }
}
static void t_packing(void) {
    char why[256];
    for (int f = 0; f < NALL; f++) {
        pk_fmt F; pk_fmt_parse(&F, ALL[f], why, sizeof why); long bad = 0;
        CHECK(F.bbytes == F.bits && F.gbytes == 16 * F.bits, "%s block %d bytes", ALL[f], F.bbytes);
        for (int rep = 0; rep < 2000; rep++) { int c[8], e[8]; uint8_t blk[16]; memset(blk, 0xA5, 16);
            for (int t = 0; t < 8; t++) c[t] = (int)(rnd() % (uint64_t)F.ncodes);
            pk_put_block(&F, blk, c); pk_get_block(&F, blk, e); for (int t = 0; t < 8; t++) if (c[t] != e[t]) bad++;
            if (blk[F.bbytes] != 0xA5) bad++; }
        CHECK(bad == 0, "%s: block round trip failed %ld", ALL[f], bad);
    }
    /* explicit layout: S5 sign byte first, then nibble-free 4-bit LE stream */
    pk_fmt F; pk_fmt_parse(&F, "S5:3/8", why, sizeof why); int c[8] = {(3 << 1) | 1, (15 << 1), 1, 0, 0, 0, 0, (9 << 1) | 1}; uint8_t b[5];
    pk_put_block(&F, b, c); CHECK(b[0] == 0x85 && b[1] == 0xF3 && b[4] == 0x90, "S5 layout bytes %02x %02x %02x", b[0], b[1], b[4]);
}
static void t_rules(void) {
    char why[256]; float w[300]; uint8_t cd[3 * 144]; uint16_t sc[3]; float d[300];
    for (int f = 0; f < NALL; f++) {
        pk_fmt F; pk_fmt_parse(&F, ALL[f], why, sizeof why);
        for (int k = 0; k < 300; k++) w[k] = wrand();
        for (int k = 0; k < 128; k++) w[k] = 0.f;                 /* group 0: all zero */
        for (int k = 128; k < 256; k++) w[k] = (k & 1 ? 1e-9f : -1e-9f);   /* group 1: scale underflows f16 */
        int nz = pk_quant_row(&F, w, 300, cd, sc); pk_decode_row(&F, cd, sc, 300, d);
        int zero = 1; for (int k = 0; k < 256; k++) if (d[k] != 0.f) zero = 0;
        CHECK(zero, "%s: zero and underflow groups must decode to 0", ALL[f]);
        CHECK(sc[1] == 0, "%s: underflow group scale must be stored as 0", ALL[f]);
        if (F.kind == PK_S || F.kind == PK_M) CHECK(sc[0] == 0 && nz == 2, "%s: zero group scale 0 (nz %d)", ALL[f], nz);
        else CHECK(sc[0] == 0x3C00 && nz == 1, "%s: U zero group keeps the U-series scale 1.0 (nz %d)", ALL[f], nz);
        pk_tensor T; memset(&T, 0, sizeof T); strcpy(T.name, "t"); T.rows = 1; T.cols = 300; T.ngr = 3;
        CHECK(!pk_check_tensor(&F, &T, cd, sc, why, sizeof why), "%s: deep check of a fresh row: %s", ALL[f], why);
        w[5] = NAN; CHECK(!pk_row_ok(w, 300), "%s: NaN row not refused", ALL[f]); w[5] = INFINITY; CHECK(!pk_row_ok(w, 300), "Inf row not refused"); w[5] = 0;
        /* r=1/2: group absmax lands on the f16 scale exactly, zeros are exact */
        if (F.kind == PK_S && F.rnum == 1 && F.rden == 2) {
            for (int k = 256; k < 300; k++) w[k] = (k == 260) ? 0.5f : (k == 261 ? 0.f : wrand());
            pk_quant_row(&F, w, 300, cd, sc); pk_decode_row(&F, cd, sc, 300, d);
            CHECK(d[260] == pk_h2f(sc[2]) && d[260] == 0.5f && d[261] == 0.f, "%s: endpoint or zero not exact (%g, %g)", ALL[f], d[260], d[261]);
        }
    }
}
/* threads: the same rows quantized with 1 and 4 workers give identical bytes */
typedef struct { const pk_fmt *F; const float *w; int cols; uint8_t *cd; uint16_t *sc; } qctx;
static void qjob(void *p, long lo, long hi) { qctx *q = p; int NG = (q->cols + 127) / 128; for (long r = lo; r < hi; r++) pk_quant_row(q->F, q->w + r * q->cols, q->cols, q->cd + r * NG * q->F->gbytes, q->sc + r * NG); }
static void t_threads(void) {
    char why[256]; int R = 64, C = 1000, NG = 8;
    float *w = malloc((size_t)R * C * 4); for (long k = 0; k < (long)R * C; k++) w[k] = wrand();
    for (int f = 0; f < NALL; f++) { pk_fmt F; pk_fmt_parse(&F, ALL[f], why, sizeof why);
        uint8_t *a = calloc((size_t)R * NG, F.gbytes), *b = calloc((size_t)R * NG, F.gbytes); uint16_t *sa = calloc(R * NG, 2), *sb = calloc(R * NG, 2);
        qctx q1 = {&F, w, C, a, sa}, q4 = {&F, w, C, b, sb}; pk_parallel(1, R, qjob, &q1); pk_parallel(4, R, qjob, &q4);
        CHECK(!memcmp(a, b, (size_t)R * NG * F.gbytes) && !memcmp(sa, sb, R * NG * 2), "%s: 1 vs 4 threads differ", ALL[f]);
        free(a); free(b); free(sa); free(sb); }
    free(w);
}
#ifdef PK_WITH_UPACK
/* the generic U recipe at 4, 6 and 8 bits reproduces u_pack.h decoded weights bit for bit */
static void t_upack_compat(void) {
    int C = 15680 / 4 + 64, NG = (C + 127) / 128;
    for (int b = 4; b <= 8; b += 2) {
        pk_fmt F; memset(&F, 0, sizeof F); F.kind = PK_U; F.bits = b; F.qmax = (1 << (b - 1)) - 1; F.unit = 1; F.inv_unit = 1.f; F.ncodes = 1 << b; F.bbytes = b; F.gbytes = 16 * b; F.zcode = 1 << (b - 1);
        for (int c = 0; c < F.ncodes; c++) { F.val[c] = c - (1 << (b - 1)); F.canon[c] = c > 0; }
        float *w = malloc(C * 4), *d1 = malloc(C * 4), *d2 = malloc(C * 4); uint8_t *c1 = calloc(NG, F.gbytes), *c2 = calloc(NG, 16 * b); uint16_t *s1 = calloc(NG, 2), *s2 = calloc(NG, 2); long bad = 0;
        for (int rep = 0; rep < 40; rep++) { for (int k = 0; k < C; k++) w[k] = wrand(); if (rep == 3) for (int k = 0; k < 128; k++) w[k] = 0;
            pk_quant_row(&F, w, C, c1, s1); pk_decode_row(&F, c1, s1, C, d1); up_quant_row(w, C, b, c2, s2); up_decode_row(c2, s2, C, b, d2);
            if (memcmp(d1, d2, C * 4) || memcmp(s1, s2, NG * 2)) bad++; }
        CHECK(bad == 0, "generic U%d differs from u_pack.h in %ld rows", b, bad);
        free(w); free(d1); free(d2); free(c1); free(c2); free(s1); free(s2);
    }
}
#endif
/* ---- container: write, read back, damage ---- */
static char g_dir[600];
static int write_small(const char *path, const pk_fmt *F, char *why) {
    const char *names[3] = {"a.weight", "b.weight", "c.weight"}; uint32_t rows[3] = {5, 3, 2}, cols[3] = {300, 128, 1000};
    pk_writer W; if (pk_writer_begin(&W, path, F, 3, names, rows, cols, why, 256)) return -1;
    for (int i = 0; i < 3; i++) { int NG = (cols[i] + 127) / 128; uint8_t *cd = calloc((size_t)rows[i] * NG, F->gbytes); uint16_t *sc = calloc((size_t)rows[i] * NG, 2); float *w = malloc(cols[i] * 4);
        for (uint32_t r = 0; r < rows[i]; r++) { for (uint32_t k = 0; k < cols[i]; k++) w[k] = wrand(); pk_quant_row(F, w, (int)cols[i], cd + (size_t)r * NG * F->gbytes, sc + (size_t)r * NG); }
        if (pk_writer_add(&W, (uint32_t)i, cd, sc)) { strcpy(why, "add failed"); return -1; } free(cd); free(sc); free(w); }
    uint64_t fs; return pk_writer_end(&W, &fs, why, 256);
}
static long fsz(const char *p) { FILE *f = fopen(p, "rb"); if (!f) return -1; fseek(f, 0, SEEK_END); long n = ftell(f); fclose(f); return n; }
/* Windows can hold a just-written file briefly (scanners); retry the open instead of failing the test */
#ifdef _WIN32
#include <windows.h>
static FILE *xopen(const char *p, const char *m) { for (int i = 0; i < 200; i++) { FILE *f = fopen(p, m); if (f) return f; Sleep(10); } fprintf(stderr, "cannot open %s\n", p); exit(3); }
#else
static FILE *xopen(const char *p, const char *m) { FILE *f = fopen(p, m); if (!f) { fprintf(stderr, "cannot open %s\n", p); exit(3); } return f; }
#endif
static void copyf(const char *a, const char *b, long trunc) { FILE *f = xopen(a, "rb"), *g = xopen(b, "wb"); long n = fsz(a); if (trunc >= 0) n = trunc; char *buf = malloc(n); if (!buf) { fclose(f); fclose(g); return; } size_t got = fread(buf, 1, n, f); fwrite(buf, 1, got, g); fclose(f); fclose(g); free(buf); }
static void poke(const char *p, long off, const void *v, int n) { FILE *f = xopen(p, "rb+"); fseek(f, off, SEEK_SET); fwrite(v, 1, n, f); fclose(f); }
static void peek(const char *p, long off, void *v, int n) { FILE *f = xopen(p, "rb"); fseek(f, off, SEEK_SET); fread(v, 1, n, f); fclose(f); }
static void t_container(void) {
    char why[256], path[700], dmg[700];
    for (int f = 0; f < NALL; f++) {
        pk_fmt F; pk_fmt_parse(&F, ALL[f], why, sizeof why); char suf[32]; pk_fmt_file(&F, suf, sizeof suf);
        snprintf(path, sizeof path, "%s/pktest-%s.nq2", g_dir, suf); snprintf(dmg, sizeof dmg, "%s/pktest-dmg.nq2", g_dir);
        char mp[720]; snprintf(mp, sizeof mp, "%smanifest", path); remove(path); remove(mp);
        CHECK(!write_small(path, &F, why), "%s: write: %s", ALL[f], why);
        CHECK(write_small(path, &F, why) != 0 && strstr(why, "never overwrites"), "%s: second write over an existing pack was not refused", ALL[f]);
        pk_pack P; CHECK(!pk_open(&P, path, why, sizeof why), "%s: open: %s", ALL[f], why);
        CHECK(!pk_deep_check(&P, why, sizeof why), "%s: deep check: %s", ALL[f], why);
        CHECK(P.F.kind == F.kind && P.F.rnum == F.rnum && P.F.rden == F.rden && P.n == 3, "%s: header round trip", ALL[f]);
        long hz = (long)P.body, c0 = (long)P.t[0].coff, s0 = (long)P.t[0].soff, N = fsz(path); pk_close(&P);
#ifdef PK_WITH_UPACK
        { up_pack U; CHECK(up_open(&U, path, why, sizeof why) != 0, "%s: the U-series reader accepted a plus-one pack", ALL[f]); }
#endif
        /* header damage: each must be refused by pk_open */
        long nameoff = 4 + 12 + 16 + 4 + 8 * 3 + 8 + 4 + 4 + 44 + 8;   /* first tensor-table entry */
        struct { const char *what; long off; uint32_t v; int n; } D[] = {
            {"bad magic", 0, 0x0032514Eu, 4}, {"version 2", 4, 2, 4}, {"block 64", 8, 64, 4}, {"entries", 12, 7, 4},
            {"total weights", 16, 12345, 4}, {"tensor count 0", 32, 0, 4}, {"group table", 36, 999, 4}, {"flags 8 (uniform)", 4 + 12 + 16 + 4 + 24 + 8, 8, 4},
            {"tag", 72, 0x00003953u, 4}, {"kind", 76, 3, 4}, {"base 5", 80, 5, 4}, {"bits", 84, 6, 4}, {"ratio 1/3", 88, 1, 4},
            {"block bytes", 96, 4, 4}, {"group bytes", 100, 1, 4}, {"scale format", 104, 2, 4}, {"align", 108, 64, 4}, {"zero code", 112, 1, 4}, {"reserved", 116, 1, 4},
            {"body offset", 120, 512, 4}, {"name length 0", nameoff, 0, 2}, {"name length huge", nameoff, 400, 2}, {"rows 0", nameoff + 2 + 8, 0, 4},
            {"group count", nameoff + 2 + 8 + 8, 9, 4}, {"code offset misaligned", nameoff + 2 + 8 + 12, (uint32_t)(c0 + 4), 4},
            {"code bytes", nameoff + 2 + 8 + 20, 17, 4}, {"scale offset beyond EOF", nameoff + 2 + 8 + 28, (uint32_t)(N + 256), 4}, {"scale bytes", nameoff + 2 + 8 + 36, 3, 4},
        };
        (void)hz; (void)s0;
        int nd = (int)(sizeof D / sizeof D[0]), refused = 0;
        for (int d = 0; d < nd; d++) {
            copyf(path, dmg, -1);
            if (!strcmp(D[d].what, "ratio 1/3")) { uint32_t a = 1, b = 3; poke(dmg, 88, &a, 4); poke(dmg, 92, &b, 4); }
            else if (!strcmp(D[d].what, "tag") && F.kind == PK_U) { uint32_t t = 0x00003555u; peek(dmg, 72, &t, 4); t ^= 0x0200; poke(dmg, 72, &t, 4); }
            else poke(dmg, D[d].off, &D[d].v, D[d].n);
            uint32_t chk; peek(path, D[d].off, &chk, 4);
            pk_pack Q; int rc = pk_open(&Q, dmg, why, sizeof why);
            if (rc == 0) { int same = 1; if (D[d].n == 4 && chk == D[d].v) same = 1; else same = 0; if (!same) printf("  %s: damage '%s' was not refused\n", ALL[f], D[d].what); pk_close(&Q); if (same) refused++; }
            else refused++;
        }
        CHECK(refused == nd, "%s: %d of %d header damages refused", ALL[f], refused, nd);
        if (getenv("PK_TRACE")) printf("  %s: header damages done\n", ALL[f]);
        /* truncations */
        int tr = 0; long cuts[4] = {3, 40, hz - 1, N - 1};
        for (int k = 0; k < 4; k++) { copyf(path, dmg, cuts[k]); pk_pack Q; if (pk_open(&Q, dmg, why, sizeof why)) tr++; else pk_close(&Q); }
        CHECK(tr == 4, "%s: %d of 4 truncations refused", ALL[f], tr);
        copyf(path, dmg, -1); { FILE *g = xopen(dmg, "ab"); fputc(0, g); fclose(g); pk_pack Q; int o = pk_open(&Q, dmg, why, sizeof why); CHECK(o != 0, "%s: trailing byte accepted", ALL[f]); if (!o) pk_close(&Q); }
        if (getenv("PK_TRACE")) printf("  %s: truncations done\n", ALL[f]);
        /* payload damage: opens, but the deep check refuses */
        copyf(path, dmg, -1); { uint8_t x; peek(dmg, c0 + 3, &x, 1); x ^= 0x10; poke(dmg, c0 + 3, &x, 1); }
        { pk_pack Q; int o = pk_open(&Q, dmg, why, sizeof why); CHECK(o == 0, "flipped code bit must still open"); CHECK(o != 0 || pk_deep_check(&Q, why, sizeof why) != 0, "%s: flipped code bit passed the deep check", ALL[f]); if (!o) pk_close(&Q); }
        copyf(path, dmg, -1); { uint16_t h = 0x7c00; poke(dmg, s0, &h, 2); }
        { pk_pack Q; pk_open(&Q, dmg, why, sizeof why); CHECK(pk_deep_check(&Q, why, sizeof why) != 0 && strstr(why, "not finite"), "%s: Inf scale passed: %s", ALL[f], why); pk_close(&Q); }
        copyf(path, dmg, -1); { uint16_t h = 0xBC00; poke(dmg, s0, &h, 2); }
        { pk_pack Q; pk_open(&Q, dmg, why, sizeof why); CHECK(pk_deep_check(&Q, why, sizeof why) != 0 && strstr(why, "negative"), "%s: negative scale passed: %s", ALL[f], why); pk_close(&Q); }
        if (F.kind == PK_U) { copyf(path, dmg, -1); uint8_t z[16] = {0}; poke(dmg, c0, z, F.bbytes);
            pk_pack Q; pk_open(&Q, dmg, why, sizeof why); CHECK(pk_deep_check(&Q, why, sizeof why) != 0 && strstr(why, "code 0"), "%s: code 0 passed: %s", ALL[f], why); pk_close(&Q); }
        if (F.kind == PK_S && F.rnum == 1 && F.rden == 2) {   /* write a non-canonical duplicate code (j+1, -) into weight 0 */
            copyf(path, dmg, -1); uint8_t blk[16]; peek(dmg, c0, blk, F.bbytes); int c[8]; pk_get_block(&F, blk, c);
            c[0] = (c[0] & 1) ? c[0] + 1 : (c[0] > 0 ? c[0] - 1 : 2); pk_put_block(&F, blk, c); poke(dmg, c0, blk, F.bbytes);
            pk_pack Q; pk_open(&Q, dmg, why, sizeof why); CHECK(pk_deep_check(&Q, why, sizeof why) != 0 && strstr(why, "canonical"), "%s: non-canonical code passed: %s", ALL[f], why); pk_close(&Q); }
        /* padding damage: tensor a has cols 300, weights 300..383 of group 2 are padding */
        copyf(path, dmg, -1); { long po = c0 + 2 * F.gbytes + 15 * F.bbytes; uint8_t x; peek(dmg, po, &x, 1); x ^= 0x01; poke(dmg, po, &x, 1); }
        { pk_pack Q; pk_open(&Q, dmg, why, sizeof why); CHECK(pk_deep_check(&Q, why, sizeof why) != 0, "%s: damaged padding passed", ALL[f]); pk_close(&Q); }
        remove(dmg); remove(path); remove(mp);
    }
}
int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    snprintf(g_dir, sizeof g_dir, "%s", argc > 1 ? argv[1] : ".");
    t_shapes(); t_uniform_equiv(); t_nearest(); t_packing(); t_rules(); t_threads();
#ifdef PK_WITH_UPACK
    t_upack_compat();
#endif
    t_container();
    printf("pk_test: %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
