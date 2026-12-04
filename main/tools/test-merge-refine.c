/* test-merge-refine.c - nq2-merge-refine publishes without overwriting.
 *
 * Builds two one-tensor v3 PQ packs from scratch (a base tensor "w" and
 * its refinement "w.refine", digests and generation ids computed with the
 * converter's formula), then runs the tool:
 *   - a clean merge publishes stream, book and manifest and no .tmp files;
 *   - the merged pack is reproducible (same generation on a second prefix);
 *   - with only OUT.nq2book, only OUT.nq2manifest, or only a leftover
 *     staging file present, the tool refuses, leaves that file byte for
 *     byte as it was, and creates nothing else.
 *
 * Found by Archie (Google Argon) in her final review: the tool checked
 * only OUT.nq2 before publishing with rename().
 * Pure C99, no locks.
 *
 *   test-merge-refine [path-to-nq2-merge-refine]
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  include <direct.h>
#  define MKDIR(p) _mkdir(p)
#  define DEFAULT_TOOL "nq2-merge-refine.exe"
#else
#  include <sys/stat.h>
#  define MKDIR(p) mkdir((p), 0700)
#  define DEFAULT_TOOL "./nq2-merge-refine"
#endif

static int passes, fails;
#define CHECK(c, ...) do { if (c) { passes++; printf("PASS "); } else { fails++; printf("FAIL "); } printf(__VA_ARGS__); printf("\n"); } while (0)

#define SEED 14695981039346656037ull
static uint64_t fnv(const void *p, size_t n, uint64_t h) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
static void le32(uint8_t *b, uint32_t v) { b[0] = (uint8_t)v; b[1] = (uint8_t)(v >> 8); b[2] = (uint8_t)(v >> 16); b[3] = (uint8_t)(v >> 24); }
static uint64_t fnv32(uint32_t v, uint64_t h) { uint8_t b[4]; le32(b, v); return fnv(b, 4, h); }
static int w32(FILE *f, uint32_t v) { uint8_t b[4]; le32(b, v); return fwrite(b, 1, 4, f) == 4 ? 0 : -1; }
static int w64(FILE *f, uint64_t v) { return w32(f, (uint32_t)v) || w32(f, (uint32_t)(v >> 32)); }

#define BOOK (256u * 256u * 4u)
static uint8_t g_book[BOOK];

/* One tensor, one block: book, 64 index bytes, 2 bytes minima, 2 bytes scale. */
static int make_pack(const char *prefix, const char *name, uint8_t salt)
{
    uint8_t idx[64], mn[2], sc[2];
    for (uint32_t i = 0; i < BOOK; i++) g_book[i] = (uint8_t)(i * 31u + salt);
    for (int i = 0; i < 64; i++) idx[i] = (uint8_t)(i * 7 + salt);
    mn[0] = salt; mn[1] = 1; sc[0] = (uint8_t)(salt + 3); sc[1] = 2;
    uint64_t bd = fnv(g_book, BOOK, SEED);
    uint64_t sd = fnv(sc, 2, fnv(mn, 2, fnv(idx, 64, SEED)));
    uint64_t g = SEED;
    g = fnv32(256, g); g = fnv32(256, g); g = fnv32(1, g); g = fnv32(1, g); g = fnv32(4, g);
    g = fnv(name, strlen(name), g);
    g = fnv(g_book, BOOK, g); g = fnv(idx, 64, g); g = fnv(mn, 2, g); g = fnv(sc, 2, g);

    char p[700]; FILE *f; int bad = 0;
    snprintf(p, sizeof p, "%s.nq2", prefix);
    if (!(f = fopen(p, "wb"))) return -1;
    bad |= fwrite("NQ2\0", 1, 4, f) != 4;
    bad |= w32(f, 3) || w32(f, 256) || w32(f, 256) || w64(f, 256) || w64(f, 1) || w32(f, 1) || w64(f, 1);
    bad |= w64(f, g) || w32(f, 1) || w32(f, 4);
    bad |= fwrite(idx, 1, 64, f) != 64 || fwrite(mn, 1, 2, f) != 2 || fwrite(sc, 1, 2, f) != 2;
    bad |= fclose(f) != 0;
    snprintf(p, sizeof p, "%s.nq2book", prefix);
    if (!(f = fopen(p, "wb"))) return -1;
    bad |= fwrite("NQ2B", 1, 4, f) != 4;
    bad |= w32(f, 3) || w32(f, 256) || w32(f, 256) || w32(f, 1) || w64(f, g) || w32(f, 4);
    bad |= fwrite(g_book, 1, BOOK, f) != BOOK;
    bad |= fclose(f) != 0;
    snprintf(p, sizeof p, "%s.nq2manifest", prefix);
    if (!(f = fopen(p, "w"))) return -1;
    fprintf(f, "NQ2MANIFEST 1\ngeneration %016llx\ntensors 1\ntensor %s 0 1 256 %016llx %016llx packed\nend\n",
            (unsigned long long)g, name, (unsigned long long)sd, (unsigned long long)bd);
    bad |= fclose(f) != 0;
    return bad ? -1 : 0;
}

static int exists(const char *p) { FILE *f = fopen(p, "rb"); if (f) { fclose(f); return 1; } return 0; }

static uint64_t file_hash(const char *p, long *len)
{
    FILE *f = fopen(p, "rb");
    if (!f) { *len = -1; return 0; }
    uint64_t h = SEED; long n = 0; int c;
    while ((c = fgetc(f)) != EOF) { uint8_t b = (uint8_t)c; h = fnv(&b, 1, h); n++; }
    fclose(f); *len = n; return h;
}

static int put_text(const char *p, const char *s)
{
    FILE *f = fopen(p, "wb"); if (!f) return -1;
    int rc = fputs(s, f) < 0 ? -1 : 0;
    if (fclose(f)) rc = -1;
    return rc;
}

static void rm_out(const char *pre)
{
    const char *ext[6] = { ".nq2", ".nq2book", ".nq2manifest", ".nq2.tmp", ".nq2book.tmp", ".nq2manifest.tmp" };
    char p[700];
    for (int i = 0; i < 6; i++) { snprintf(p, sizeof p, "%s%s", pre, ext[i]); remove(p); }
}

static int run_tool(const char *tool, const char *base, const char *ref, const char *out)
{
    char cmd[3000];
#if defined(_WIN32)
    snprintf(cmd, sizeof cmd, "\"\"%s\" \"%s.nq2\" \"%s.nq2\" \"%s\" >nul 2>nul\"", tool, base, ref, out);
#else
    snprintf(cmd, sizeof cmd, "\"%s\" \"%s.nq2\" \"%s.nq2\" \"%s\" >/dev/null 2>&1", tool, base, ref, out);
#endif
    return system(cmd);
}

/* Only `taken` exists under the prefix beforehand: the tool must refuse,
 * keep it byte for byte and create no other output or staging file. */
static void refuse_case(const char *tool, const char *base, const char *ref, const char *out, const char *ext)
{
    const char *all[6] = { ".nq2", ".nq2book", ".nq2manifest", ".nq2.tmp", ".nq2book.tmp", ".nq2manifest.tmp" };
    char taken[700], p[700];
    rm_out(out);
    snprintf(taken, sizeof taken, "%s%s", out, ext);
    if (put_text(taken, "an earlier file that must survive\n")) { CHECK(0, "write %s", ext); return; }
    long l0, l1; uint64_t h0 = file_hash(taken, &l0);
    int rc = run_tool(tool, base, ref, out);
    uint64_t h1 = file_hash(taken, &l1);
    int others = 0;
    for (int i = 0; i < 6; i++) {
        if (!strcmp(all[i], ext)) continue;
        snprintf(p, sizeof p, "%s%s", out, all[i]);
        others += exists(p);
    }
    CHECK(rc != 0, "existing OUT%s: the tool refuses (rc=%d)", ext, rc);
    CHECK(h0 == h1 && l0 == l1, "existing OUT%s: left byte for byte as it was", ext);
    CHECK(others == 0, "existing OUT%s: no other output or staging file created", ext);
    rm_out(out);
}

int main(int argc, char **argv)
{
    const char *tool = argc > 1 ? argv[1] : DEFAULT_TOOL;
    if (!exists(tool)) { printf("SKIP %s not built\n", tool); return 0; }
    char dir[600], base[700], ref[700], out[700], out2[700], p[760];
#if defined(_WIN32)
    snprintf(dir, sizeof dir, "%s\\ntse-merge-refine-test", getenv("TEMP") ? getenv("TEMP") : ".");
#else
    snprintf(dir, sizeof dir, "/tmp/ntse-merge-refine-test");
#endif
    MKDIR(dir);
    snprintf(base, sizeof base, "%s/base", dir);
    snprintf(ref, sizeof ref, "%s/base.refine", dir);
    snprintf(out, sizeof out, "%s/expanded", dir);
    snprintf(out2, sizeof out2, "%s/expanded2", dir);
    rm_out(out); rm_out(out2);
    CHECK(make_pack(base, "w", 5) == 0, "write base pack");
    CHECK(make_pack(ref, "w.refine", 9) == 0, "write refinement pack");
    if (fails) { printf("%d PASS / %d FAIL\n", passes, fails); return 1; }

    /* clean merge */
    int rc = run_tool(tool, base, ref, out);
    int ok = 1;
    const char *pub[3] = { ".nq2", ".nq2book", ".nq2manifest" };
    for (int i = 0; i < 3; i++) { snprintf(p, sizeof p, "%s%s", out, pub[i]); ok &= exists(p); }
    CHECK(rc == 0 && ok, "clean merge publishes stream, book and manifest (rc=%d)", rc);
    int tmps = 0;
    for (int i = 0; i < 3; i++) { snprintf(p, sizeof p, "%s%s.tmp", out, pub[i]); tmps += exists(p); }
    CHECK(tmps == 0, "clean merge leaves no staging files");

    /* reproducible: same bytes on a second prefix */
    rc = run_tool(tool, base, ref, out2);
    int same = rc == 0;
    for (int i = 0; i < 3 && same; i++) {
        char a[760], b[760]; long la, lb;
        snprintf(a, sizeof a, "%s%s", out, pub[i]); snprintf(b, sizeof b, "%s%s", out2, pub[i]);
        same = file_hash(a, &la) == file_hash(b, &lb) && la == lb && la > 0;
    }
    CHECK(same, "a second merge gives byte-identical files");

    /* rerun onto the published prefix: all three exist, all three kept */
    {
        long l[3], m[3]; uint64_t h[3], k[3];
        for (int i = 0; i < 3; i++) { snprintf(p, sizeof p, "%s%s", out, pub[i]); h[i] = file_hash(p, &l[i]); }
        rc = run_tool(tool, base, ref, out);
        int kept = 1;
        for (int i = 0; i < 3; i++) { snprintf(p, sizeof p, "%s%s", out, pub[i]); k[i] = file_hash(p, &m[i]); kept &= h[i] == k[i] && l[i] == m[i]; }
        CHECK(rc != 0 && kept, "merging onto a published pack refuses and keeps it (rc=%d)", rc);
    }
    rm_out(out2);

    refuse_case(tool, base, ref, out, ".nq2book");
    refuse_case(tool, base, ref, out, ".nq2manifest");
    refuse_case(tool, base, ref, out, ".nq2.tmp");
    refuse_case(tool, base, ref, out, ".nq2book.tmp");
    refuse_case(tool, base, ref, out, ".nq2manifest.tmp");

    printf("%d PASS / %d FAIL\n", passes, fails);
    return fails ? 1 : 0;
}
