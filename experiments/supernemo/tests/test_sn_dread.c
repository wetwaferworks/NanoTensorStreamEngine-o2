/* test_sn_dread.c - SN_XS_DIRECT / SN_XS_SEQSCAN read paths: alignment/splitting logic, raw reader vs fread,
 * and every converted pack read site bit-identical to the flags-off path.
 *
 *   test_sn_dread                       logic only
 *   test_sn_dread DIR                   logic + reader + fake-pack tests, fixtures written in DIR
 *   test_sn_dread --file PATH [N]       read-only: N random batched reads of PATH vs fread (all modes)
 *   test_sn_dread --pack PREFIX SHAPES [N]  read-only: N packed + raw tensors of a real pack, every mode vs off
 * Exit 0 = all passed. Pure C99. */
#include "../src/sn_pack.h"
#include "../src/sn_pqk.h"
#include "../src/sn_dread.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails = 0, checks = 0;
#define CHECK(c, ...) do { checks++; if (!(c)) { fails++; if (fails < 30) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } } } while (0)

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static uint64_t rndn(uint64_t n) { return n ? rnd() % n : 0; }

static void set_env(const char *k, const char *v)
{
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1); else unsetenv(k);
#endif
}

/* Reader modes (direct, par, qd). The env flags: SN_XS_DIRECT=1 maps to direct+par at SN_XS_DIRECT_QD;
 * seq=1 sets SN_XS_SEQSCAN=1 (buffered stdio path, Windows open flag only). */
typedef struct { const char *name; int direct, par; const char *qd; int seq; } mode_t_;
static const mode_t_ MODES[] = {
    { "off", 0, 0, NULL, 0 }, { "SEQSCAN", 0, 0, NULL, 1 }, { "DIRECT", 1, 1, NULL, 0 }, { "DIRECT qd1", 1, 1, "1", 0 },
    { "DIRECT qd4", 1, 1, "4", 0 }, { "DIRECT qd16", 1, 1, "16", 0 }, { "unbuf sync (api)", 1, 0, NULL, 0 }, { "buffered ovl (api)", 0, 1, NULL, 0 },
};
#define NMODES ((int)(sizeof(MODES) / sizeof(MODES[0])))
#define NFLAGMODES 6          /* MODES[0..5] are reachable through env flags (pack-site tests) */

static void apply_mode(const mode_t_ *m)
{
    set_env("SN_XS_DIRECT", (m->direct && m->par) ? "1" : NULL);
    set_env("SN_XS_SEQSCAN", m->seq ? "1" : NULL);
    set_env("SN_XS_DIRECT_QD", m->qd);
}

/* ------------------------------------------------------------------ logic */

static void check_span(uint64_t off, uint64_t len, uint32_t a)
{
    sn_dr_span s;
    int rc = sn_dr_span_of(off, len, a, &s);
    CHECK(rc == 0, "span rc off=%llu len=%llu a=%u", (unsigned long long)off, (unsigned long long)len, a);
    if (rc) return;
    CHECK(s.aoff % a == 0 && s.alen % a == 0, "span unaligned");
    CHECK(s.aoff <= off && s.aoff + s.alen >= off + len, "span does not cover");
    CHECK(s.head == off - s.aoff && s.head < a, "head");
    CHECK(s.alen < len + 2ull * a, "span too wide");
    CHECK(len != 0 || s.alen <= a, "empty span");
    if (a == 1) CHECK(s.aoff == off && s.alen == len && s.head == 0, "align 1 must be identity");
}

static void test_logic(void)
{
    const uint32_t al[] = { 1, 2, 512, 4096, 8192, 65536 };
    for (int ai = 0; ai < 6; ai++) {
        uint32_t a = al[ai];
        for (uint64_t off = 0; off < 3ull * a + 3; off += (a > 64 ? a / 8 + 1 : 1))
            for (uint64_t len = 0; len < 3ull * a + 3; len += (a > 64 ? a / 4 + 3 : 1)) check_span(off, len, a);
        for (int i = 0; i < 20000; i++) {
            uint64_t off = rnd() >> (20 + rndn(40)), len = rnd() >> (30 + rndn(34));
            check_span(off, len, a);
        }
        check_span((1ull << 40) + 1, a, a);
        check_span(UINT64_MAX - 3ull * a, a, a);
    }
    sn_dr_span s;
    CHECK(sn_dr_span_of(0, 10, 0, &s) == -1, "align 0");
    CHECK(sn_dr_span_of(0, 10, 3, &s) == -1, "align 3");
    CHECK(sn_dr_span_of(0, 10, 4096 + 512, &s) == -1, "align not pow2");
    CHECK(sn_dr_span_of(UINT64_MAX - 5, 10, 1, &s) == -1, "len overflow");
    CHECK(sn_dr_span_of(UINT64_MAX - 5, 3, 4096, &s) == -1, "roundup overflow");
    CHECK(sn_dr_span_of(0, 1, 4096, NULL) == -1, "null out");
    sn_dr_span_of(4095, 2, 4096, &s); CHECK(s.aoff == 0 && s.alen == 8192 && s.head == 4095, "straddle");
    sn_dr_span_of(8192, 4096, 4096, &s); CHECK(s.aoff == 8192 && s.alen == 4096 && s.head == 0, "exact");
    sn_dr_span_of(100, 0, 4096, &s); CHECK(s.aoff == 0 && s.alen == 4096 && s.head == 100, "zero len mid-sector");

    const uint64_t ch[] = { 4096, 65536, SN_DR_CHUNK, 1ull << 30 };
    for (int ci = 0; ci < 4; ci++) for (int i = 0; i < 3000; i++) {
        uint64_t c = ch[ci], alen = (i < 50) ? (uint64_t)i * 4096 : (rnd() >> (34 + rndn(20))) & ~4095ull;
        if (i == 50) alen = c;
        else if (i == 51) alen = c + 4096;
        else if (i == 52) alen = 3 * c;
        else if (i == 53) alen = c - 4096;
        uint64_t n = sn_dr_nchunks(alen, c), sum = 0, prev_end = 0;
        CHECK(n == (alen + c - 1) / c, "nchunks");
        for (uint64_t k = 0; k < n; k++) {
            uint64_t st, cl; sn_dr_chunk(alen, c, k, &st, &cl);
            CHECK(st == prev_end && st % c == 0 && cl > 0 && cl <= c, "chunk k=%llu", (unsigned long long)k);
            CHECK(k + 1 == n || cl == c, "only the last chunk is short");
            CHECK(st % 4096 == 0 && cl % 4096 == 0, "chunk keeps sector alignment");
            sum += cl; prev_end = st + cl;
        }
        CHECK(sum == alen, "chunks partition the span");
        uint64_t st, cl; sn_dr_chunk(alen, c, n, &st, &cl); CHECK(cl == 0, "chunk past end empty");
    }
    CHECK(sn_dr_nchunks(10, 0) == 0, "chunk 0");
    /* need: whole span read must deliver exactly head+len bytes, never more than each chunk */
    for (int i = 0; i < 20000; i++) {
        uint32_t a = 4096; uint64_t off = rnd() >> 24, len = rnd() >> (40 + rndn(24));
        sn_dr_span sp; sn_dr_span_of(off, len, a, &sp);
        uint64_t c = (i & 1) ? SN_DR_CHUNK : 65536, n = sn_dr_nchunks(sp.alen, c), tot = 0;
        for (uint64_t k = 0; k < n; k++) {
            uint64_t s0, cl; sn_dr_chunk(sp.alen, c, k, &s0, &cl);
            uint64_t nd = sn_dr_need(sp.head, len, s0, cl);
            CHECK(nd <= cl, "need <= clen");
            if (s0 + cl <= sp.head + len) CHECK(nd == cl, "inner chunk must be full");
            tot += nd;
        }
        if (len) CHECK(tot == sp.head + len, "need total = head + len");
    }
    CHECK(sn_dr_need(100, 50, 4096, 4096) == 0, "chunk after range");
    CHECK(sn_dr_need(100, 5000, 4096, 4096) == 1004, "range ends inside chunk");
    set_env("SN_XS_DIRECT_QD", "0");  CHECK(sn_dr_env_qd() == 1, "qd clamp low");
    set_env("SN_XS_DIRECT_QD", "99"); CHECK(sn_dr_env_qd() == SN_DR_QD_MAX, "qd clamp high");
    set_env("SN_XS_DIRECT_QD", NULL); CHECK(sn_dr_env_qd() == 8, "qd default");
    set_env("SN_XS_DIRECT", "1");  CHECK(sn_dr_flag("SN_XS_DIRECT") == 1, "flag 1");
    set_env("SN_XS_DIRECT", "11"); CHECK(sn_dr_flag("SN_XS_DIRECT") == 0, "flag 11 is off");
    set_env("SN_XS_DIRECT", "0");  CHECK(sn_dr_flag("SN_XS_DIRECT") == 0, "flag 0");
    set_env("SN_XS_DIRECT", NULL); CHECK(sn_dr_flag("SN_XS_DIRECT") == 0, "flag unset");
    CHECK(sn_dr_open("x", "y", 0, 0, 8) == NULL, "both off -> NULL");
    printf("logic: %d checks, %d failures\n", checks, fails);
}

/* ------------------------------------------------------------------ raw reader vs fread */

static int64_t fsize(const char *p)
{
    FILE *f = fopen(p, "rb"); if (!f) return -1;
#ifdef _WIN32
    _fseeki64(f, 0, SEEK_END); int64_t n = _ftelli64(f);
#else
    fseeko(f, 0, SEEK_END); int64_t n = (int64_t)ftello(f);
#endif
    fclose(f); return n;
}

static int ref_read(FILE *f, uint64_t off, void *dst, uint64_t len)
{
#ifdef _WIN32
    if (_fseeki64(f, (long long)off, SEEK_SET) != 0) return -1;
#else
    if (fseeko(f, (off_t)off, SEEK_SET) != 0) return -1;
#endif
    return fread(dst, 1, (size_t)len, f) == len ? 0 : -1;
}

static void reader_vs_fread(const char *p0, const char *p1, int iters, const char *tag)
{
    int64_t sz[2] = { fsize(p0), fsize(p1) };
    FILE *rf[2] = { fopen(p0, "rb"), fopen(p1, "rb") };
    if (sz[0] <= 0 || sz[1] <= 0 || !rf[0] || !rf[1]) { CHECK(0, "cannot open %s / %s", p0, p1); return; }
    const uint64_t MAXL = 3ull * 1024 * 1024 + 4321;
    unsigned char *got = (unsigned char *)malloc(6 * MAXL), *ref = (unsigned char *)malloc(MAXL);
    for (int mi = 1; mi < NMODES; mi++) {
        if (!MODES[mi].direct && !MODES[mi].par) continue;      /* SEQSCAN is not a reader mode */
        apply_mode(&MODES[mi]);
        sn_dr *d = sn_dr_open(p0, p1, MODES[mi].direct, MODES[mi].par, sn_dr_env_qd());
        if (!d) { printf("  %-18s %s: reader not available here (stdio path)\n", MODES[mi].name, tag); continue; }
        int f0 = fails;
        for (int it = 0; it < iters; it++) {
            int n = 1 + (int)rndn(6);
            sn_dr_seg s[6];
            for (int i = 0; i < n; i++) {
                int fi = (int)rndn(2); uint64_t S = (uint64_t)sz[fi], len, off;
                switch (rndn(5)) {
                case 0: len = rndn(64) + 1; break;
                case 1: len = rndn(MAXL) + 1; break;
                case 2: len = SN_DR_CHUNK + rndn(8192); break;
                default: len = rndn(300000) + 1; break;
                }
                if (len > S) len = S;
                off = (rndn(4) == 0) ? S - len : rndn(S - len + 1);       /* some end exactly at EOF */
                if (rndn(8) == 0) off &= ~4095ull;
                if (off + len > S) off = S - len;
                s[i].file = fi; s[i].off = off; s[i].len = len; s[i].dst = got + (size_t)i * MAXL;
                if (rndn(10) == 0) s[i].len = 0;
            }
            int rc = sn_dr_readv(d, s, n);
            CHECK(rc == 0, "%s readv rc it=%d", MODES[mi].name, it);
            for (int i = 0; i < n && rc == 0; i++) {
                if (!s[i].len) continue;
                ref_read(rf[s[i].file], s[i].off, ref, s[i].len);
                CHECK(memcmp(ref, s[i].dst, (size_t)s[i].len) == 0, "%s bytes differ it=%d seg=%d off=%llu len=%llu", MODES[mi].name, it, i,
                      (unsigned long long)s[i].off, (unsigned long long)s[i].len);
            }
        }
        sn_dr_seg bad = { 0, (uint64_t)sz[0] - 10, got, 20 };       /* past EOF must fail */
        CHECK(sn_dr_readv(d, &bad, 1) == -1, "%s past-EOF read must fail", MODES[mi].name);
        sn_dr_seg bad2 = { 1, (uint64_t)sz[1] + 8192, got, 4096 };
        CHECK(sn_dr_readv(d, &bad2, 1) == -1, "%s beyond-EOF read must fail", MODES[mi].name);
        printf("  %-18s %s: align %u, %d batches, %s\n", MODES[mi].name, tag, sn_dr_align(d), iters, fails == f0 ? "identical" : "MISMATCH");
        sn_dr_close(d);
    }
    apply_mode(&MODES[0]);
    free(got); free(ref); fclose(rf[0]); fclose(rf[1]);
}

/* ------------------------------------------------------------------ pack sites */

static uint64_t fnv(uint64_t h, const void *p, size_t n)
{
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 0x100000001B3ull; }
    return h;
}

#define NOPS 12
static const char *OPN[NOPS] = { "res_read_into A", "res_read_into B", "res_load A", "load_book B", "expand A", "expand raw C",
                                 "expand_book B", "pq_rows A", "pqk_rows A", "raw_read16 C", "raw_rows C", "rawk_rows C" };

/* Run every converted read site once; h[k] = hash of op k's output (0 = op failed). */
static void run_sites(const sn_pack *p, sn_rd *r, const sn_tensor *A, const sn_tensor *B, const sn_tensor *C, uint64_t *h)
{
    uint64_t H0 = 0xcbf29ce484222325ull;
    for (int k = 0; k < NOPS; k++) h[k] = 0;
    float *book = (float *)malloc((size_t)p->book_floats * 4);
    const sn_tensor *T2[2] = { A, B };
    for (int k = 0; k < 2; k++) {
        const sn_tensor *t = T2[k]; if (!t) continue;
        uint8_t *idx = (uint8_t *)malloc((size_t)(t->nblocks * p->nsub)); uint16_t *mn = (uint16_t *)malloc((size_t)t->nblocks * 2), *sc = (uint16_t *)malloc((size_t)t->nblocks * 2);
        if (sn_res_read_into(p, r, t, idx, mn, sc, book) == 0)
            h[k] = fnv(fnv(fnv(fnv(H0, idx, (size_t)(t->nblocks * p->nsub)), mn, (size_t)t->nblocks * 2), sc, (size_t)t->nblocks * 2), book, (size_t)p->book_floats * 4);
        free(idx); free(mn); free(sc);
    }
    if (A) { sn_pq_res res; if (sn_res_load(p, r, A, &res) == 0) { h[2] = fnv(fnv(fnv(fnv(H0, res.idx, (size_t)(res.nblocks * p->nsub)), res.mn, (size_t)res.nblocks * 2), res.sc, (size_t)res.nblocks * 2), res.book, (size_t)p->book_floats * 4); sn_res_free(&res); } }
    if (B && sn_load_book(p, r, B, book) == 0) h[3] = fnv(H0, book, (size_t)p->book_floats * 4);
    if (A) {
        uint64_t first = A->count / 7 + 3, n = A->count / 3; float *o = (float *)malloc((size_t)n * 4);
        if (sn_expand(p, r, A, first, n, o) == 0) h[4] = fnv(H0, o, (size_t)n * 4);
        free(o);
    }
    if (C) {
        uint64_t first = C->count / 5 + 1, n = C->count / 2; float *o = (float *)malloc((size_t)n * 4);
        if (sn_expand(p, r, C, first, n, o) == 0) h[5] = fnv(H0, o, (size_t)n * 4);
        free(o);
    }
    if (B && sn_load_book(p, r, B, book) == 0) {
        uint64_t first = B->count / 9, n = B->count - B->count / 9 - B->count / 13; float *o = (float *)malloc((size_t)n * 4);
        if (sn_expand_book(p, r, B, book, first, n, o) == 0) h[6] = fnv(H0, o, (size_t)n * 4);
        free(o);
    }
    if (A && A->cols && !(A->cols & 3) && sn_load_book(p, r, A, book) == 0) {
        int cols = (int)A->cols, rows = (int)(A->count / cols), r0 = rows > 10 ? 3 : 0, r1 = rows > 10 ? rows - 2 : rows;
        float *x = (float *)malloc((size_t)cols * 4 * 2); double *P = (double *)malloc((size_t)(cols + 1) * 8 * 2);
        float *y = (float *)malloc((size_t)rows * 4 * 2);
        for (int v = 0; v < 2; v++) { P[(size_t)v * (cols + 1)] = 0; for (int j = 0; j < cols; j++) { x[(size_t)v * cols + j] = (float)((int)rndn(2001) - 1000) / 1000.0f; P[(size_t)v * (cols + 1) + j + 1] = P[(size_t)v * (cols + 1) + j] + x[(size_t)v * cols + j]; } }
        if (sn_pq_rows(p, r, A, book, cols, x, P, r0, r1, y) == 0) h[7] = fnv(H0, y, (size_t)(r1 - r0) * 4);
        sn_mv mv = SN_MV_INIT(2);
        for (int v = 0; v < 2; v++) { mv.x[v] = x + (size_t)v * cols; mv.P[v] = P + (size_t)v * (cols + 1); mv.y[v] = y + (size_t)v * rows; }
        if (sn_pqk_rows(p, r, A, book, cols, &mv, r0, r1) == 0) h[8] = fnv(fnv(H0, y, (size_t)(r1 - r0) * 4), y + rows, (size_t)(r1 - r0) * 4);
        free(x); free(P); free(y);
    }
    if (C) {
        uint64_t first = C->count / 8, n = C->count / 2; uint16_t *o = (uint16_t *)malloc((size_t)n * 2);
        if (sn_raw_read16(p, r, C, first, n, o) == 0) h[9] = fnv(H0, o, (size_t)n * 2);
        free(o);
        int cols = (int)C->cols, rows = cols ? (int)(C->count / cols) : 0;
        if (cols > 0 && rows > 4) {
            float *x = (float *)malloc((size_t)cols * 4), *y = (float *)malloc((size_t)rows * 4);
            for (int j = 0; j < cols; j++) x[j] = (float)((int)rndn(2001) - 1000) / 1000.0f;
            if (sn_raw_rows(p, r, C, cols, x, 1, rows - 1, y) == 0) h[10] = fnv(H0, y, (size_t)(rows - 2) * 4);
            sn_mv mv = SN_MV_INIT(1); mv.x[0] = x; mv.y[0] = y;
            if (sn_rawk_rows(p, r, C, cols, &mv, 1, rows - 1) == 0) h[11] = fnv(H0, y, (size_t)(rows - 2) * 4);
            free(x); free(y);
        }
    }
    free(book);
}

static void compare_modes(const sn_pack *p, const sn_tensor *A, const sn_tensor *B, const sn_tensor *C, const char *tag)
{
    uint64_t h0[NOPS], h[NOPS];
    uint64_t seed = rs;
    for (int mi = 0; mi < NFLAGMODES; mi++) {
        apply_mode(&MODES[mi]);
        sn_rd r;
        if (sn_rd_open(p, &r) != 0) { CHECK(0, "sn_rd_open %s", MODES[mi].name); continue; }
        int active = r.dr != NULL;
        rs = seed;                                         /* same x vectors in every mode */
        run_sites(p, &r, A, B, C, mi == 0 ? h0 : h);
        sn_rd_close(&r);
        if (mi == 0) {
            for (int k = 0; k < NOPS; k++) {
                int need = (k <= 1 && (k ? B : A)) || (k == 2 && A) || ((k == 3 || k == 6) && B) || (k == 4 && A) || (k == 5 && C) || ((k == 7 || k == 8) && A && A->cols && !(A->cols & 3)) || (k >= 9 && C);
                if (k >= 10 && C && (!C->cols || C->count / C->cols <= 4)) need = 0;
                CHECK(!need || h0[k] != 0, "%s: %s failed with flags off", tag, OPN[k]);
            }
            continue;
        }
        int bad = 0;
        for (int k = 0; k < NOPS; k++) if (h[k] != h0[k]) { bad++; CHECK(0, "%s %s: %s hash %016llx vs off %016llx", tag, MODES[mi].name, OPN[k], (unsigned long long)h[k], (unsigned long long)h0[k]); }
        printf("  %-18s %s: reader %s, %d ops %s\n", MODES[mi].name, tag, active ? "on" : "off(stdio)", NOPS, bad ? "MISMATCH" : "identical to flags-off");
    }
    apply_mode(&MODES[0]);
}

static int wfile(const char *path, const unsigned char *b, size_t n)
{
    FILE *f = fopen(path, "wb"); if (!f) return -1;
    int ok = fwrite(b, 1, n, f) == n; return (fclose(f) == 0 && ok) ? 0 : -1;
}

static uint16_t sane_half(void) { return (uint16_t)(0x2c00u + rndn(0x0fffu)) | (uint16_t)(rndn(2) << 15); }

static void test_fake_pack(const char *dir)
{
    sn_pack p; memset(&p, 0, sizeof(p));
    char prefix[1024]; snprintf(prefix, sizeof(prefix), "%s/fakepack", dir);
    p.prefix = prefix; p.block = 256; p.pq_d = 4; p.nsub = 64; p.entries = 256; p.book_floats = 65536;
    p.body_off = 777; p.tot_blocks = 24000;
    sn_tensor t[3]; memset(t, 0, sizeof(t));
    t[0].name = (char *)"A"; t[0].block0 = 1111; t[0].nblocks = 12000; t[0].count = 12000ull * 256; t[0].cols = 1024; t[0].book_off = 501;
    t[1].name = (char *)"B"; t[1].block0 = 13111; t[1].nblocks = 10000; t[1].count = 10000ull * 256 - 100; t[1].cols = 2556; t[1].book_off = 501 + 2 * 262144;
    t[2].name = (char *)"C"; t[2].raw = 1; t[2].raw_off = p.body_off + p.tot_blocks * 68 + 13; t[2].count = 600000; t[2].cols = 1000;
    size_t nq2 = (size_t)(t[2].raw_off + t[2].count * 2 + 2049), nbk = 501 + 3 * 262144 + 77;
    unsigned char *a = (unsigned char *)malloc(nq2), *b = (unsigned char *)malloc(nbk);
    for (size_t i = 0; i < nq2; i++) a[i] = (unsigned char)rnd();
    uint16_t *ms = (uint16_t *)(void *)(a + p.body_off + p.tot_blocks * 64);   /* mn and sc regions */
    for (uint64_t i = 0; i < 2 * p.tot_blocks; i++) { uint16_t v = sane_half(); memcpy((unsigned char *)ms + i * 2, &v, 2); }
    for (uint64_t i = 0; i < t[2].count; i++) { uint16_t v = sane_half(); memcpy(a + t[2].raw_off + i * 2, &v, 2); }
    for (size_t i = 0; i < nbk; i++) b[i] = (unsigned char)rnd();
    for (size_t i = 501; i + 4 <= 501 + 3 * 262144; i += 4) { float v = (float)((int)rndn(20001) - 10000) / 10000.0f; memcpy(b + i, &v, 4); }
    char p0[1100], p1[1100];
    snprintf(p0, sizeof(p0), "%s.nq2", prefix); snprintf(p1, sizeof(p1), "%s.nq2book", prefix);
    if (wfile(p0, a, nq2) || wfile(p1, b, nbk)) { CHECK(0, "cannot write fixtures in %s", dir); free(a); free(b); return; }
    free(a); free(b);
    printf("reader vs fread (%s):\n", dir);
    reader_vs_fread(p0, p1, 400, "fixture");
    printf("pack read sites (%s):\n", dir);
    compare_modes(&p, &t[0], &t[1], &t[2], "fake pack");
    remove(p0); remove(p1);
}

static void init_lut(void) { for (uint32_t i = 0; i < 65536; i++) sn_f16_lut[i] = sn_f16_to_f32((uint16_t)i); }

int main(int argc, char **argv)
{
    init_lut();
    test_logic();
    if (argc >= 3 && !strcmp(argv[1], "--file")) {
        int n = argc >= 4 ? atoi(argv[3]) : 200;
        printf("reader vs fread, read-only (%s):\n", argv[2]);
        reader_vs_fread(argv[2], argv[2], n, "file");
    } else if (argc >= 4 && !strcmp(argv[1], "--pack")) {
        int n = argc >= 5 ? atoi(argv[4]) : 16;
        sn_pack p;
        if (sn_pack_open(&p, argv[2], argv[3]) != 0) { fprintf(stderr, "cannot open pack\n"); return 2; }
        const sn_tensor *raws[64]; int nr = 0;
        for (int i = 0; i < p.n && nr < 64; i++) if (p.t[i].raw && p.t[i].count < (8u << 20) && p.t[i].cols) raws[nr++] = &p.t[i];
        printf("pack read sites, read-only (%s, %d tensors):\n", argv[2], p.n);
        for (int k = 0; k < n; k++) {
            const sn_tensor *A = NULL, *B = NULL, *C = nr ? raws[rndn((uint64_t)nr)] : NULL;
            for (int tries = 0; tries < 10000 && (!A || !B); tries++) {
                const sn_tensor *t = &p.t[rndn((uint64_t)p.n)];
                if (t->raw || t->count > (16u << 20)) continue;          /* expert-sized tensors */
                if (!A) A = t; else B = t;
            }
            char tag[64]; snprintf(tag, sizeof(tag), "pack set %d", k);
            compare_modes(&p, A, B, C, tag);
        }
        sn_pack_close(&p);
    } else if (argc >= 2) {
        test_fake_pack(argv[1]);
    }
    printf("%s: %d checks, %d failures\n", fails ? "FAILED" : "PASSED", checks, fails);
    return fails ? 1 : 0;
}
