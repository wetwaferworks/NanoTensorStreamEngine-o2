/* test_sn_pack_manifest.c - hostile-manifest checks for sn_pack_open().
 *
 * Starts from the tiny SuperNemo pack and mutates only the .nq2manifest:
 * unknown kind, wrong block size, missing trailing "end", and valid packs
 * that carry optional gate lines before or after "end".
 *
 * Found in Archie's round 7 review. Her final review (round 8) added the
 * stream's raw tensor index: a hostile count or index must be refused
 * before it is used to index the tensor table.
 * Pure C99, no locks.
 *
 *   test_sn_pack_manifest [TINY_PREFIX]
 * Default prefix: testdata/tiny/tiny (run from the tree root) or
 * ../testdata/tiny/tiny (run from supernemo/), both relative to the repository.
 * If no tiny pack is present, the test writes a generated one (header plus
 * a small synthetic body, not committed weights) into the temp folder and
 * runs against that.
 */
#include "../src/sn_pack.h"
#include "../src/sn_cuda.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  include <direct.h>
#  include <io.h>
#  define MKDIR(p) _mkdir(p)
#else
#  include <sys/stat.h>
#  include <unistd.h>
#  define MKDIR(p) mkdir((p), 0700)
#endif

static int passes, fails;
#define CHECK(c, ...) do { if (c) { passes++; printf("PASS "); } else { fails++; printf("FAIL "); } printf(__VA_ARGS__); printf("\n"); } while (0)

static int copy_file(const char *src, const char *dst)
{
    FILE *in = fopen(src, "rb"), *out = fopen(dst, "wb");
    if (!in || !out) { if (in) fclose(in); if (out) fclose(out); return -1; }
    char buf[1 << 16]; size_t n;
    int rc = 0;
    while ((n = fread(buf, 1, sizeof buf, in)) > 0)
        if (fwrite(buf, 1, n, out) != n) { rc = -1; break; }
    if (fclose(in) || fclose(out)) rc = -1;
    return rc;
}

static char *slurp(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f); if (sz < 0) { fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *b = (char *)malloc((size_t)sz + 1);
    if (!b || fread(b, 1, (size_t)sz, f) != (size_t)sz) { free(b); fclose(f); return NULL; }
    b[sz] = 0; fclose(f); if (n) *n = (size_t)sz; return b;
}

/* Mutate a copy of the manifest. kind_from/kind_to rewrite a kind token;
 * blk_from/blk_to rewrite a block-size field (0 = leave);
 * end_mode: 0 = keep end, 1 = drop end, 2 = gate lines before end,
 * 3 = gate lines after end. */
static int write_manifest(const char *src, const char *dst,
                          const char *kind_from, const char *kind_to,
                          const char *blk_from, const char *blk_to, int end_mode)
{
    size_t n = 0; char *s = slurp(src, &n); if (!s) return -1;
    FILE *f = fopen(dst, "wb");
    if (!f) { free(s); return -1; }
    int rc = 0, seen_end = 0, rewrote_kind = 0, rewrote_blk = 0;
    char *cur = s;
    while (*cur) {
        char *nl = strchr(cur, '\n');
        size_t ln = nl ? (size_t)(nl - cur + 1) : strlen(cur);
        char line[4096];
        if (ln >= sizeof line) { rc = -1; break; }
        memcpy(line, cur, ln); line[ln] = 0;
        cur += ln;

        char trim[4096]; memcpy(trim, line, ln + 1);
        size_t t = strlen(trim);
        while (t && (trim[t - 1] == '\n' || trim[t - 1] == '\r')) trim[--t] = 0;

        if (strcmp(trim, "end") == 0) {
            if (end_mode == 1) { seen_end = 1; continue; } /* drop */
            if (end_mode == 2) fputs("gate 1\ngate-gen 00\n", f);
            fputs(line, f);
            if (end_mode == 3) fputs("gate 1\ngate-gen 00\n", f);
            seen_end = 1;
            continue;
        }
        if (kind_from && !rewrote_kind && strncmp(trim, "tensor ", 7) == 0
            && strstr(trim, kind_from)) {
            /* replace the last token if it is kind_from */
            char *sp = strrchr(trim, ' ');
            if (sp && strcmp(sp + 1, kind_from) == 0) {
                fprintf(f, "%.*s%s\n", (int)(sp - trim + 1), trim, kind_to);
                rewrote_kind = 1;
                continue;
            }
        }
        if (blk_from && !rewrote_blk && strncmp(trim, "tensor ", 7) == 0) {
            /* fields: tensor name b0 nbl bk digest digest kind */
            char name[1024], kind[16];
            unsigned long long b0, nbl, d1, d2; unsigned bk;
            if (sscanf(trim, "tensor %1023s %llu %llu %u %llx %llx %15s",
                       name, &b0, &nbl, &bk, &d1, &d2, kind) == 7
                && bk == (unsigned)strtoul(blk_from, NULL, 10)) {
                fprintf(f, "tensor %s %llu %llu %s %016llx %016llx %s\n",
                        name, b0, nbl, blk_to, d1, d2, kind);
                rewrote_blk = 1;
                continue;
            }
        }
        fputs(line, f);
    }
    if (fclose(f)) rc = -1;
    free(s);
    (void)seen_end; (void)rewrote_kind; (void)rewrote_blk;
    return rc;
}

static uint32_t get32(const unsigned char *b) { return b[0] | (b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24); }
static void put32(unsigned char *b, uint32_t v) { b[0] = (unsigned char)v; b[1] = (unsigned char)(v >> 8); b[2] = (unsigned char)(v >> 16); b[3] = (unsigned char)(v >> 24); }

/* Where the raw tensor index sits in an NQ2 v3 stream header:
 * magic version block entries total_weights total_blocks nseg nb[nseg]
 * gen flags [pq_d if flags&1] [n_raw raw_ix[n_raw] if flags&4].
 * Returns the offset of n_raw, or 0 when the stream has no raw index. */
static size_t raw_index_off(const unsigned char *b, size_t n, uint32_t *nseg_out)
{
    if (n < 36) return 0;
    uint32_t nseg = get32(b + 32);
    size_t off = 36 + (size_t)nseg * 8 + 8;
    if (off + 4 > n) return 0;
    uint32_t flags = get32(b + off); off += 4;
    if (flags & 1u) off += 4;
    if (!(flags & 4u) || off + 4 > n) return 0;
    *nseg_out = nseg;
    return off;
}


static void wr32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void wr64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }

/* Write a two-tensor NQ2 v3 pack (one packed, one raw) under prefix.
 * flags, bver, tot_blocks and short_files control hostile variants. 0 on success. */
static int write_tiny_pack(const char *prefix, uint32_t flags, uint32_t bver,
                           uint64_t tot_blocks, int short_files)
{
    char path[1100];
    const uint32_t block = 256, entries = 256, nseg = 2, pq_d = 4, n_raw = 1;
    const uint64_t gen = 0xabcdef0123456789ull;
    const uint64_t raw_count = 16;
    uint32_t nsub = pq_d ? block / pq_d : 1;
    FILE *f;

    snprintf(path, sizeof path, "%s.nq2", prefix);
    f = fopen(path, "wb"); if (!f) return -1;
    { char mg[4] = {'N','Q','2',0}; fwrite(mg, 1, 4, f); }
    wr32(f, 3); wr32(f, block); wr32(f, entries);
    wr64(f, 1024); wr64(f, tot_blocks); wr32(f, nseg);
    wr64(f, tot_blocks); wr64(f, 0);  /* packed block count matches the header */
    wr64(f, gen); wr32(f, flags);
    if (flags & 1u) wr32(f, pq_d);
    if (flags & 4u) { wr32(f, n_raw); wr32(f, 1); }
    if (!short_files) {
        uint64_t packed_bytes = tot_blocks * ((uint64_t)nsub + 4);
        if (tot_blocks > 16) packed_bytes = 2 * ((uint64_t)nsub + 4);
        {
            uint8_t *z = (uint8_t *)calloc((size_t)packed_bytes + (size_t)raw_count * 2 + 1, 1);
            if (!z) { fclose(f); return -1; }
            fwrite(z, 1, (size_t)packed_bytes + (size_t)raw_count * 2, f);
            free(z);
        }
    }
    if (fclose(f)) return -1;

    snprintf(path, sizeof path, "%s.nq2book", prefix);
    f = fopen(path, "wb"); if (!f) return -1;
    fwrite("NQ2B", 1, 4, f);
    wr32(f, bver); wr32(f, block); wr32(f, entries); wr32(f, 1); wr64(f, gen);
    if (flags & 1u) wr32(f, pq_d);
    if (!short_files) {
        size_t n = (size_t)entries * (size_t)block;
        float *b = (float *)calloc(n, 4);
        if (!b) { fclose(f); return -1; }
        for (size_t i = 0; i < n; i++) b[i] = (float)i * 0.001f;
        fwrite(b, 4, n, f);
        free(b);
    }
    if (fclose(f)) return -1;

    snprintf(path, sizeof path, "%s.nq2manifest", prefix);
    f = fopen(path, "wb"); if (!f) return -1;
    fprintf(f, "NQ2MANIFEST\ngeneration %llx\ntensors 2\n", (unsigned long long)gen);
    fprintf(f, "tensor w.packed 0 %llu 256 0 0 packed\n", (unsigned long long)tot_blocks);
    fprintf(f, "tensor w.raw %llu 0 256 0 0 raw\n", (unsigned long long)tot_blocks);
    fprintf(f, "end\n");
    if (fclose(f)) return -1;

    {
        char dir[1100];
        const char *slash, *bslash, *cut;
        snprintf(dir, sizeof dir, "%s", prefix);
        slash = strrchr(dir, '/'); bslash = strrchr(dir, '\\');
        cut = (bslash && (!slash || bslash > slash)) ? bslash : slash;
        if (cut) {
            size_t keep = (size_t)(cut - dir + 1);
            snprintf(path, sizeof path, "%.*sshapes.tsv", (int)keep, dir);
        } else snprintf(path, sizeof path, "shapes.tsv");
        f = fopen(path, "wb"); if (!f) return -1;
        fprintf(f, "name\tdtype\tshape\tcount\n");
        fprintf(f, "w.packed\tf16\t2x256\t512\n");
        fprintf(f, "w.raw\tf16\t4x4\t16\n");
        if (fclose(f)) return -1;
    }
    return 0;
}

static int write_bytes(const char *path, const unsigned char *b, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int rc = fwrite(b, 1, n, f) == n ? 0 : -1;
    if (fclose(f)) rc = -1;
    return rc;
}

static int try_open(const char *prefix, const char *shapes, int want_ok, const char *label)
{
    sn_pack p;
    int rc = sn_pack_open(&p, prefix, shapes);
    if (rc == 0) sn_pack_close(&p);
    else sn_pack_close(&p); /* prefix may have been allocated */
    int ok = want_ok ? rc == 0 : rc != 0;
    CHECK(ok, "%s (rc=%d)", label, rc);
    return ok;
}

static int try_src(const char *prefix, const char *shapes)
{
    FILE *s = fopen(shapes, "rb");
    char stream[1100];
    snprintf(stream, sizeof stream, "%s.nq2", prefix);
    FILE *q = fopen(stream, "rb");
    int ok = s && q;
    if (s) fclose(s);
    if (q) fclose(q);
    return ok ? 0 : -1;
}

int main(int argc, char **argv)
{
    const char *src_prefix = argc > 1 ? argv[1] : NULL;
    const char *cands[] = {
        src_prefix,
        "testdata/tiny/tiny",
        "../testdata/tiny/tiny",
        NULL
    };
    char src_shapes[1100] = "", src_man[1100] = "", src_nq2[1100] = "", src_book[1100] = "";
    int found = 0;
    for (int i = 0; i < 3; i++) {   /* the argument (if any), then the two relative defaults */
        if (!cands[i]) continue;
        snprintf(src_nq2, sizeof src_nq2, "%s.nq2", cands[i]);
        snprintf(src_book, sizeof src_book, "%s.nq2book", cands[i]);
        snprintf(src_man, sizeof src_man, "%s.nq2manifest", cands[i]);
        /* shapes.tsv sits beside the prefix */
        snprintf(src_shapes, sizeof src_shapes, "%s", cands[i]);
        char *slash = strrchr(src_shapes, '/');
        char *bslash = strrchr(src_shapes, '\\');
        if (bslash && (!slash || bslash > slash)) slash = bslash;
        if (slash) { slash[1] = 0; strcat(src_shapes, "shapes.tsv"); }
        else snprintf(src_shapes, sizeof src_shapes, "shapes.tsv");
        if (try_src(cands[i], src_shapes) == 0) { src_prefix = cands[i]; found = 1; break; }
    }
    if (!found) {
        char gdir[512], gpre[600];
#if defined(_WIN32)
        snprintf(gdir, sizeof gdir, "%s\\ntse-pack-manifest-gen", getenv("TEMP") ? getenv("TEMP") : ".");
#else
        snprintf(gdir, sizeof gdir, "/tmp/ntse-pack-manifest-gen");
#endif
        MKDIR(gdir);
        snprintf(gpre, sizeof gpre, "%s/tiny", gdir);
        if (write_tiny_pack(gpre, 1u | 4u, 3, 2, 0) != 0) {
            CHECK(0, "write generated tiny pack");
            printf("%d PASS / %d FAIL\n", passes, fails);
            return 1;
        }
        src_prefix = gpre;
        snprintf(src_nq2, sizeof src_nq2, "%s.nq2", src_prefix);
        snprintf(src_book, sizeof src_book, "%s.nq2book", src_prefix);
        snprintf(src_man, sizeof src_man, "%s.nq2manifest", src_prefix);
        snprintf(src_shapes, sizeof src_shapes, "%s/shapes.tsv", gdir);
        found = 1;
        printf("generated tiny pack at %s\n", src_prefix);
    }

    char dir[512], dst_prefix[600], dst_man[650], dst_nq2[650], dst_book[650];
#if defined(_WIN32)
    snprintf(dir, sizeof dir, "%s\\ntse-r7-pack-manifest", getenv("TEMP") ? getenv("TEMP") : ".");
#else
    snprintf(dir, sizeof dir, "/tmp/ntse-r7-pack-manifest");
#endif
    MKDIR(dir);
    snprintf(dst_prefix, sizeof dst_prefix, "%s/host", dir);
    snprintf(dst_nq2, sizeof dst_nq2, "%s.nq2", dst_prefix);
    snprintf(dst_book, sizeof dst_book, "%s.nq2book", dst_prefix);
    snprintf(dst_man, sizeof dst_man, "%s.nq2manifest", dst_prefix);

    CHECK(copy_file(src_nq2, dst_nq2) == 0, "copy stream");
    CHECK(copy_file(src_book, dst_book) == 0, "copy book");
    if (fails) { printf("%d PASS / %d FAIL\n", passes, fails); return 1; }

    /* valid, unmodified end */
    CHECK(copy_file(src_man, dst_man) == 0, "copy valid manifest");
    try_open(dst_prefix, src_shapes, 1, "valid packed+raw manifest with end");

    if (write_manifest(src_man, dst_man, NULL, NULL, NULL, NULL, 2) == 0)
        try_open(dst_prefix, src_shapes, 1, "valid manifest with gate lines before end");
    else CHECK(0, "write gate-before-end manifest");

    if (write_manifest(src_man, dst_man, NULL, NULL, NULL, NULL, 3) == 0)
        try_open(dst_prefix, src_shapes, 1, "valid manifest with gate lines after end");
    else CHECK(0, "write gate-after-end manifest");

    if (write_manifest(src_man, dst_man, "packed", "foo", NULL, NULL, 0) == 0)
        try_open(dst_prefix, src_shapes, 0, "unknown kind is refused");
    else CHECK(0, "write unknown-kind manifest");

    if (write_manifest(src_man, dst_man, NULL, NULL, "256", "128", 0) == 0)
        try_open(dst_prefix, src_shapes, 0, "wrong block size is refused");
    else CHECK(0, "write wrong-block manifest");

    if (write_manifest(src_man, dst_man, NULL, NULL, NULL, NULL, 1) == 0)
        try_open(dst_prefix, src_shapes, 0, "missing trailing end line is refused");
    else CHECK(0, "write missing-end manifest");

    /* Round 8: hostile raw tensor index in the stream header. Each case
       mutates a copy of the stream and keeps the original manifest. */
    CHECK(copy_file(src_man, dst_man) == 0, "restore valid manifest");
    size_t sn = 0;
    unsigned char *sb = (unsigned char *)slurp(src_nq2, &sn);
    uint32_t nseg = 0;
    size_t ro = sb ? raw_index_off(sb, sn, &nseg) : 0;
    if (!sb) CHECK(0, "read stream");
    else if (!ro) printf("SKIP the tiny stream carries no raw tensor index\n");
    else {
        uint32_t n_raw = get32(sb + ro);
        unsigned char *mb = (unsigned char *)malloc(sn);
        if (!mb || ro + 4 + (size_t)n_raw * 4 > sn) CHECK(0, "raw index fits the stream");
        else {
            const unsigned char *ix = sb + ro + 4;
            uint32_t packed_ix = 0;   /* the first tensor the raw list does not name */
            for (uint32_t k = 0; k < n_raw && get32(ix + 4 * (size_t)k) == packed_ix; k++) packed_ix++;
            printf("tiny stream: %u tensors, %u raw\n", nseg, n_raw);
            struct { const char *label; int field; uint32_t value; } cases[] = {
                { "raw count of 0xFFFFFFFF is refused",          -1, 0xFFFFFFFFu },
                { "raw count above the tensor count is refused",  -1, nseg + 1 },
                { "raw count one short of the manifest is refused", -1, n_raw ? n_raw - 1 : 0 },
                { "raw index equal to the tensor count is refused", 0, nseg },
                { "raw index of 0xFFFFFFFF is refused",            0, 0xFFFFFFFFu },
                { "raw index naming a packed tensor is refused",   0, packed_ix },
                { "repeated raw index is refused",                 1, n_raw > 1 ? get32(ix) : 0 },
            };
            for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
                if (cases[c].field >= (int)n_raw || (cases[c].field < 0 && n_raw == 0)) {
                    printf("SKIP %s (only %u raw tensors)\n", cases[c].label, n_raw); continue; }
                memcpy(mb, sb, sn);
                put32(cases[c].field < 0 ? mb + ro : mb + ro + 4 + 4 * (size_t)cases[c].field, cases[c].value);
                if (write_bytes(dst_nq2, mb, sn) == 0) try_open(dst_prefix, src_shapes, 0, cases[c].label);
                else CHECK(0, "write mutated stream");
            }
            CHECK(copy_file(src_nq2, dst_nq2) == 0, "restore valid stream");
            try_open(dst_prefix, src_shapes, 1, "valid stream opens again after the hostile cases");
        }
        free(mb);
    }
    free(sb);

    /* Fresh generated packs for the remaining guards (independent of testdata). */
    {
        char gdir[512], gpre[600], gshapes[650];
#if defined(_WIN32)
        snprintf(gdir, sizeof gdir, "%s\\ntse-pack-guards", getenv("TEMP") ? getenv("TEMP") : ".");
#else
        snprintf(gdir, sizeof gdir, "/tmp/ntse-pack-guards");
#endif
        MKDIR(gdir);
        snprintf(gpre, sizeof gpre, "%s/g", gdir);
        snprintf(gshapes, sizeof gshapes, "%s/shapes.tsv", gdir);

        CHECK(write_tiny_pack(gpre, 1u | 4u, 3, 2, 0) == 0, "write valid generated pack");
        try_open(gpre, gshapes, 1, "generated pack opens");
        {
            sn_pack p;
            CHECK(sn_pack_open(&p, gpre, gshapes) == 0, "reopen generated pack for expand");
            CHECK(sn_pack_lane_ok(&p), "256x256 pack is a valid SuperNemo lane book");
            {
                sn_rd r;
                float out[512];
                const sn_tensor *tp, *tr;
                memset(out, 0, sizeof out);
                CHECK(sn_rd_open(&p, &r) == 0, "reader opens generated pack");
                tp = sn_pack_find(&p, "w.packed");
                tr = sn_pack_find(&p, "w.raw");
                CHECK(tp && !tp->raw && tr && tr->raw, "generated pack has packed and raw tensors");
                CHECK(sn_expand_book(&p, &r, tp, NULL, 0, 512, out) != 0,
                      "NULL book on a packed tensor is refused");
                CHECK(sn_expand_mem(&p, tp, NULL, 0, 2, (const uint8_t *)out,
                                    (const uint16_t *)out, (const uint16_t *)out, 0, 512, out) != 0,
                      "NULL book in sn_expand_mem is refused");
                CHECK(sn_expand_book(&p, &r, tr, NULL, 0, 16, out) == 0,
                      "NULL book on a raw tensor is allowed");
                sn_rd_close(&r);
            }
            sn_pack_close(&p);
        }

        CHECK(write_tiny_pack(gpre, 1u | 4u, 3, 2, 1) == 0, "write short-files pack");
        try_open(gpre, gshapes, 0, "stream or book shorter than the header is refused");

        CHECK(write_tiny_pack(gpre, 1u | 4u, 3, (1ull << 50), 0) == 0, "write 2^50-block header pack");
        try_open(gpre, gshapes, 0, "header block count past the file size is refused");

        CHECK(write_tiny_pack(gpre, 1u | 4u, 3, (UINT64_MAX / 68ull) + 1ull, 0) == 0,
              "write wrapping tot_blocks pack");
        try_open(gpre, gshapes, 0, "wrapping packed-stream offset is refused");

        CHECK(write_tiny_pack(gpre, 1u | 4u | 8u, 3, 2, 0) == 0, "write unknown-flag pack");
        try_open(gpre, gshapes, 0, "unknown stream flag bits are refused");

        CHECK(write_tiny_pack(gpre, 1u | 4u, 99, 2, 0) == 0, "write unknown book version pack");
        try_open(gpre, gshapes, 0, "unknown book version is refused");

        CHECK(!sn_cuda_xs_index_ok(-1, 4, 0, 8)
              && !sn_cuda_xs_index_ok(4, 4, 0, 8)
              && !sn_cuda_xs_index_ok(0, 4, -1, 8)
              && !sn_cuda_xs_index_ok(0, 4, 8, 8)
              && !sn_cuda_xs_index_ok(0, 0, 0, 8)
              && sn_cuda_xs_index_ok(0, 4, 0, 8)
              && sn_cuda_xs_index_ok(3, 4, 7, 8),
              "staging index bounds: negative, past-end, and in-range");
    }

    printf("%d PASS / %d FAIL\n", passes, fails);
    return fails ? 1 : 0;
}
