/* test_glimmer_reader.c - correctness and throughput of glimmer_reader (Keyes, 2026-12-06).
 *   verify PACK MIRROR|-            byte-for-byte check against plain buffered reads: odd offsets,
 *                                   odd chunk sizes, a small ring (wraps and back-pressure), a slow
 *                                   consumer, the plan wrapping (cyclic), all three mirror modes
 *   bench PACK MIRROR|- SECS MODE QDM QDMIR PERMILLE [CHUNK_MB]
 *                                   read the layer-shaped plan as fast as possible for SECS seconds,
 *                                   consumer releases at once; prints GB/s total and per drive, per second
 * Read-only. Pure C, Windows. */
#include "glimmer_reader.h"
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
static double now_s(void) { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart / f.QuadPart; }
static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint64_t xr(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

/* the four sweeps of one layer (pack bytes, from Seven's table), laid end to end like the pack */
static const uint64_t SWEEP[4] = { 58839040ull, 27688960ull, 269967360ull, 134983680ull };

static int verify_one(const char *pack, const char *mirror, int mode, size_t chunk, size_t ringb, int passes) {
    grd_seg plan[24]; uint64_t off = 1365844480ull + 12345;   /* past the embedding, odd start */
    for (int i = 0; i < 24; i++) {
        uint64_t len = (i % 3 == 0) ? 1000 + xr() % 9000 : (i % 3 == 1) ? 3000000 + xr() % 9000000 : 4096 * (1 + xr() % 600);
        plan[i].off = off + (xr() % 5) * 777; plan[i].len = len; plan[i].tag = 1000 + i; plan[i].dst = (uint64_t)i * 7;
        off = plan[i].off + len + (xr() % 3) * 4096 + 1;
    }
    uint64_t total = 0; for (int i = 0; i < 24; i++) total += plan[i].len;
    uint8_t *ring = (uint8_t *)VirtualAlloc(NULL, ringb, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    uint8_t *ref = (uint8_t *)malloc(chunk + 16);
    grd_opts o; grd_default_opts(&o); o.chunk_bytes = chunk; o.mirror_mode = mode; o.qd_main = 8; o.qd_mirror = 3; o.share_permille = 300; o.cyclic = 1;
    char why[300]; grd *r;
    if (grd_open(&r, pack, mirror, ring, ringb, plan, 24, &o, why, sizeof why)) { printf("open failed: %s\n", why); return 1; }
    HANDLE hb = CreateFileA(pack, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    uint64_t got = 0, bad = 0, order_bad = 0, nchunks = 0, devs[2] = {0, 0}; int expect_seg = 0; uint64_t expect_pos = 0, expect_pass = 0;
    while (got < total * (uint64_t)passes) {
        grd_chunk c; int k = grd_next(r, &c, 10000);
        if (k != 1) { printf("grd_next returned %d: %s\n", k, grd_error(r)); bad++; break; }
        if (c.seg != expect_seg || c.pos != expect_pos || c.pass != expect_pass || c.tag != plan[c.seg].tag || c.dst != plan[c.seg].dst || (c.ring_off & 4095)) order_bad++;
        expect_pos += c.n; if (expect_pos == plan[expect_seg].len) { expect_pos = 0; if (++expect_seg == 24) { expect_seg = 0; expect_pass++; } }
        LARGE_INTEGER li; li.QuadPart = (LONGLONG)(plan[c.seg].off + c.pos); SetFilePointerEx(hb, li, NULL, FILE_BEGIN);
        DWORD n = 0; ReadFile(hb, ref, (DWORD)c.n, &n, NULL);
        if (n != c.n || memcmp(ref, ring + c.ring_off + c.delta, c.n)) bad++;
        devs[c.dev]++; nchunks++; got += c.n;
        if (nchunks % 7 == 0) Sleep((DWORD)(xr() % 4));      /* a slow, uneven consumer */
        grd_release(r, &c);
    }
    grd_close(r); CloseHandle(hb); VirtualFree(ring, 0, MEM_RELEASE); free(ref);
    printf("verify mode %d chunk %zu ring %zu: %llu chunks (%llu main, %llu mirror), %.1f MB, %d passes: %llu byte mismatches, %llu order/tag errors -> %s\n",
        mode, chunk, ringb, (unsigned long long)nchunks, (unsigned long long)devs[0], (unsigned long long)devs[1], got / 1e6, passes,
        (unsigned long long)bad, (unsigned long long)order_bad, (bad || order_bad) ? "FAIL" : "PASS");
    return (bad || order_bad) ? 1 : 0;
}

/* grd_seek: restart the plan at index N without reopening. Takes some chunks, releases them,
 * seeks to a chosen range, and checks that the next chunk is range N pos 0 pass 0 with the right
 * bytes, and that the plan then runs on in order. Also: seek with chunks published but never
 * taken, repeated seeks, a seek back to 0, and (non-cyclic) a seek after the plan has ended. */
static int verify_seek(const char *pack, const char *mirror, int mode, int cyclic) {
    enum { NS = 12 };
    grd_seg plan[NS]; uint64_t off = 1365844480ull + 777;
    for (int i = 0; i < NS; i++) {
        uint64_t len = (i % 3 == 0) ? 5000 + xr() % 9000 : (i % 3 == 1) ? 2500000 + xr() % 3000000 : 4096 * (50 + xr() % 300);
        plan[i].off = off + (xr() % 4) * 555; plan[i].len = len; plan[i].tag = 500 + i; plan[i].dst = (uint64_t)i * 11;
        off = plan[i].off + len + 12345;
    }
    size_t ringb = (size_t)12 << 20, chunk = (size_t)1 << 20;
    uint8_t *ring = (uint8_t *)VirtualAlloc(NULL, ringb, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    uint8_t *ref = (uint8_t *)malloc(chunk + 16);
    grd_opts o; grd_default_opts(&o); o.chunk_bytes = chunk; o.mirror_mode = mode; o.qd_main = 6; o.qd_mirror = 3; o.share_permille = 300; o.cyclic = cyclic;
    char why[300]; grd *r;
    if (grd_open(&r, pack, mirror, ring, ringb, plan, NS, &o, why, sizeof why)) { printf("open failed: %s\n", why); return 1; }
    HANDLE hb = CreateFileA(pack, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    int bad = 0, steps = 0; int targets[] = { 0, 7, 3, 11, 0, 5, 5, 9 };
    for (int t = 0; t < 8; t++) {
        /* take a few chunks (or none: the reader runs ahead and fills the ring with untaken ones) */
        int take = t % 3 == 0 ? 0 : 2 + t;
        for (int k = 0; k < take; k++) { grd_chunk c; if (grd_next(r, &c, 10000) != 1) { if (cyclic) bad++; break; } grd_release(r, &c); }
        if (t == 6 && !cyclic) {   /* drain the whole non-cyclic plan so it ends, then seek */
            grd_chunk c; int k;
            while ((k = grd_next(r, &c, 10000)) == 1) grd_release(r, &c);
            if (k != 0) { printf("non-cyclic end: grd_next returned %d\n", k); bad++; }
        }
        if (grd_seek(r, targets[t])) { printf("grd_seek(%d) failed: %s\n", targets[t], grd_error(r)); bad++; break; }
        /* from the target on, check ordering and bytes for a while (a whole lap if cyclic) */
        int seg = targets[t]; uint64_t pos = 0, pass = 0; int nchk = 0, lim = cyclic ? 300 : 120;
        for (;;) {
            grd_chunk c; int k = grd_next(r, &c, 10000);
            if (k == 0 && !cyclic && seg == 0 && pass == 1) break;   /* plan ended */
            if (k != 1) { printf("after seek %d: grd_next returned %d: %s\n", targets[t], k, grd_error(r)); bad++; break; }
            if (c.seg != seg || c.pos != pos || c.pass != pass || c.tag != plan[seg].tag || c.dst != plan[seg].dst) { bad++; printf("seek %d: got seg %d pos %llu pass %llu, expected seg %d pos %llu pass %llu\n", targets[t], c.seg, (unsigned long long)c.pos, (unsigned long long)c.pass, seg, (unsigned long long)pos, (unsigned long long)pass); }
            LARGE_INTEGER li; li.QuadPart = (LONGLONG)(plan[c.seg].off + c.pos); SetFilePointerEx(hb, li, NULL, FILE_BEGIN);
            DWORD n = 0; ReadFile(hb, ref, (DWORD)c.n, &n, NULL);
            if (n != c.n || memcmp(ref, ring + c.ring_off + c.delta, c.n)) { bad++; printf("seek %d: byte mismatch in seg %d pos %llu\n", targets[t], c.seg, (unsigned long long)c.pos); }
            pos += c.n; if (pos == plan[seg].len) { pos = 0; if (++seg == NS) { seg = 0; pass++; } }
            grd_release(r, &c); nchk++; steps++;
            if (nchk >= lim || (!cyclic && pass == 1)) { if (!cyclic && pass == 1) { grd_chunk d; if (grd_next(r, &d, 5000) != 0) { bad++; printf("non-cyclic plan did not end\n"); } } break; }
            if (!cyclic && seg == 0 && pass == 1) continue;
        }
    }
    grd_close(r); CloseHandle(hb); VirtualFree(ring, 0, MEM_RELEASE); free(ref);
    printf("verify seek (mode %d, %s): %d seeks, %d chunks checked: %d errors -> %s\n", mode, cyclic ? "cyclic" : "non-cyclic", 8, steps, bad, bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
static int bench(const char *pack, const char *mirror, double secs, int mode, int qdm, int qdmir, int permille, double chunk_mb) {
    enum { NL = 42 };   /* about 42 streamed layers, as with today's GPU and RAM tiers */
    grd_seg plan[NL * 4]; uint64_t off = 1365844480ull;
    for (int i = 0; i < NL * 4; i++) { plan[i].off = off; plan[i].len = SWEEP[i % 4]; plan[i].tag = i; plan[i].dst = 0; off += SWEEP[i % 4]; }
    size_t ringb = (size_t)256 << 20;
    uint8_t *ring = (uint8_t *)VirtualAlloc(NULL, ringb, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    grd_opts o; grd_default_opts(&o); o.mirror_mode = mode; o.qd_main = qdm; o.qd_mirror = qdmir; o.share_permille = permille; o.cyclic = 1;
    o.chunk_bytes = (size_t)(chunk_mb * 1048576.0) & ~(size_t)4095;
    char why[300]; grd *r;
    if (grd_open(&r, pack, mirror, ring, ringb, plan, NL * 4, &o, why, sizeof why)) { printf("open failed: %s\n", why); return 1; }
    double t0 = now_s(), tn = t0 + 1; uint64_t sec = 0, tot = 0; char line[4096]; int lp = 0; line[0] = 0;
    for (;;) {
        grd_chunk c; int k = grd_next(r, &c, 2000);
        if (k != 1) { printf("grd_next %d: %s\n", k, grd_error(r)); break; }
        sec += c.n; tot += c.n; grd_release(r, &c);
        double t = now_s();
        if (t >= tn) { lp += snprintf(line + lp, sizeof line - lp, " %.2f", sec / 1e9); sec = 0; tn += 1; }
        if (t - t0 >= secs) break;
    }
    double el = now_s() - t0; uint64_t bm, bmi, rd; grd_stats(r, &bm, &bmi, &rd);
    grd_close(r); VirtualFree(ring, 0, MEM_RELEASE);
    const char *mn[3] = { "C: only", "auto", "share" };
    printf("bench %s qd %d/%d permille %d chunk %.1f MB: %.2f GB/s consumed (%.2f GB in %.1f s); drives read %.2f GB main + %.2f GB mirror (%.0f%% mirror)\n  per second:%s\n",
        mn[mode], qdm, qdmir, permille, chunk_mb, tot / 1e9 / el, tot / 1e9, el, bm / 1e9, bmi / 1e9, bm + bmi ? 100.0 * bmi / (bm + bmi) : 0.0, line);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 4 && !strcmp(argv[1], "verify")) {
        const char *m = strcmp(argv[3], "-") ? argv[3] : NULL; int fails = 0;
        fails += verify_one(argv[2], NULL, GRD_MIRROR_OFF, (size_t)1 << 20, (size_t)8 << 20, 3);
        fails += verify_one(argv[2], NULL, GRD_MIRROR_OFF, ((size_t)4 << 20) + 12288, (size_t)24 << 20, 2);
        if (m) {
            fails += verify_one(argv[2], m, GRD_MIRROR_AUTO, (size_t)1 << 20, (size_t)8 << 20, 3);
            fails += verify_one(argv[2], m, GRD_MIRROR_SHARE, (size_t)2 << 20, (size_t)16 << 20, 2);
        }
        fails += verify_seek(argv[2], NULL, GRD_MIRROR_OFF, 1);
        fails += verify_seek(argv[2], NULL, GRD_MIRROR_OFF, 0);
        if (m) fails += verify_seek(argv[2], m, GRD_MIRROR_AUTO, 1);
        printf("verify: %s\n", fails ? "FAIL" : "ALL PASS");
        return fails ? 1 : 0;
    }
    if (argc >= 9 && !strcmp(argv[1], "bench"))
        return bench(argv[2], strcmp(argv[3], "-") ? argv[3] : NULL, atof(argv[4]), atoi(argv[5]), atoi(argv[6]), atoi(argv[7]), atoi(argv[8]), argc > 9 ? atof(argv[9]) : 4.0);
    fprintf(stderr, "usage: test_glimmer_reader verify PACK MIRROR|-  |  bench PACK MIRROR|- SECS MODE(0 off,1 auto,2 share) QDMAIN QDMIRROR PERMILLE [CHUNK_MB]\n");
    return 2;
}