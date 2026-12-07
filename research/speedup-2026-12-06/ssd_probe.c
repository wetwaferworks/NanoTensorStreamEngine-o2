/* ssd_probe: how fast does this drive really read? Measures, on an existing big file:
 *   sequential 4 MB reads, unbuffered + overlapped, at queue depth 1, 4, 8, 16, 32
 *   sequential 4 MB reads through the OS cache (buffered, one at a time)
 *   random 4 KB reads, unbuffered, at queue depth 1 and 32
 *   random 4 MB reads, unbuffered, at queue depth 8 (the engine's own pattern)
 * Each test reads a fresh region of the file, so nothing comes from the cache.
 * Usage: ssd_probe FILE [seconds_per_test]. Read-only. */
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
static double now_s(void) { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart / f.QuadPart; }
static uint64_t rng = 88172645463325252ull;
static uint64_t xr(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static uint64_t g_size, g_cursor, g_sync;
static const char *g_path;
static double run(int unbuffered, int qd, uint64_t bs, int random, double secs, uint64_t cap_bytes, double *iops) {
    DWORD fl = FILE_FLAG_OVERLAPPED | (unbuffered ? FILE_FLAG_NO_BUFFERING : FILE_FLAG_SEQUENTIAL_SCAN);
    HANDLE h = CreateFileA(g_path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, fl, NULL);
    if (h == INVALID_HANDLE_VALUE) { fprintf(stderr, "open failed %lu\n", GetLastError()); exit(1); }
    uint8_t **buf = malloc(sizeof *buf * qd); OVERLAPPED *ov = calloc(qd, sizeof *ov); HANDLE *ev = malloc(sizeof *ev * qd);
    for (int i = 0; i < qd; i++) { buf[i] = VirtualAlloc(NULL, bs, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE); ev[i] = CreateEventA(NULL, TRUE, FALSE, NULL); }
    uint64_t region = cap_bytes ? cap_bytes : 4ull << 30;
    if (g_cursor + region > g_size) g_cursor = 0;
    uint64_t base = g_cursor, pos = base, done = 0, nreq = 0; g_cursor += region;
    double t0 = now_s(), t1;
    int live = 0, head = 0;
    for (;;) {
        while (live < qd) {
            int i = (head + live) % qd;
            uint64_t off;
            if (random) off = base + (xr() % (region / bs)) * bs;
            else { if (pos + bs > base + region) break; off = pos; pos += bs; }
            memset(&ov[i], 0, sizeof ov[i]); ov[i].hEvent = ev[i]; ResetEvent(ev[i]);
            ov[i].Offset = (DWORD)off; ov[i].OffsetHigh = (DWORD)(off >> 32);
            if (ReadFile(h, buf[i], (DWORD)bs, NULL, &ov[i])) g_sync++; else if (GetLastError() != ERROR_IO_PENDING) { fprintf(stderr, "read failed %lu\n", GetLastError()); exit(1); }
            live++;
        }
        if (!live) break;
        DWORD got = 0; GetOverlappedResult(h, &ov[head], &got, TRUE);
        done += got; nreq++; head = (head + 1) % qd; live--;
        t1 = now_s();
        if (t1 - t0 >= secs && random) { while (live) { GetOverlappedResult(h, &ov[head], &got, TRUE); head = (head + 1) % qd; live--; } break; }
        if (t1 - t0 >= secs && !random && live == 0) break;
        if (t1 - t0 >= secs && !random) pos = base + region;   /* stop issuing, drain */
    }
    t1 = now_s();
    for (int i = 0; i < qd; i++) { VirtualFree(buf[i], 0, MEM_RELEASE); CloseHandle(ev[i]); }
    free(buf); free(ov); free(ev); CloseHandle(h);
    if (iops) *iops = nreq / (t1 - t0);
    return done / (t1 - t0) / 1e9;
}
int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: ssd_probe FILE [seconds]\n"); return 2; }
    g_path = argv[1]; double secs = argc > 2 ? atof(argv[2]) : 3.0;
    WIN32_FILE_ATTRIBUTE_DATA a; GetFileAttributesExA(g_path, GetFileExInfoStandard, &a);
    g_size = ((uint64_t)a.nFileSizeHigh << 32 | a.nFileSizeLow) & ~((4ull << 20) - 1);
    g_cursor = (xr() % (g_size / (4ull << 30))) * (4ull << 30);
    printf("file %s, %.2f GB, %.1f s per test\n", g_path, g_size / 1e9, secs);
    double io;
    if (argc > 3) { /* random-only quick check */
        int q[] = {1, 4, 32, 128};
        for (int k = 0; k < 4; k++) { g_sync = 0; double g = run(1, q[k], 4096, 1, secs, 16ull << 30, &io); printf("random 4 KB unbuffered QD%-3d : %.3f GB/s, %.0f IOPS (%llu finished synchronously)\n", q[k], g, io, (unsigned long long)g_sync); }
        return 0;
    }
    int qds[] = {1, 4, 8, 16, 32};
    for (int k = 0; k < 5; k++) printf("sequential 4 MB unbuffered overlapped QD%-2d : %.2f GB/s\n", qds[k], run(1, qds[k], 4u << 20, 0, secs, 0, NULL));
    printf("sequential 1 MB unbuffered overlapped QD16 : %.2f GB/s\n", run(1, 16, 1u << 20, 0, secs, 0, NULL));
    printf("sequential 4 MB buffered (OS cache) QD1    : %.2f GB/s\n", run(0, 1, 4u << 20, 0, secs, 0, NULL));
    double g = run(1, 1, 4096, 1, secs, 16ull << 30, &io);  printf("random 4 KB unbuffered QD1                 : %.3f GB/s, %.0f IOPS, %.0f us each\n", g, io, 1e6 / io);
    g = run(1, 32, 4096, 1, secs, 16ull << 30, &io);        printf("random 4 KB unbuffered QD32                : %.3f GB/s, %.0f IOPS\n", g, io);
    g = run(1, 8, 4u << 20, 1, secs, 16ull << 30, &io);     printf("random 4 MB unbuffered QD8                 : %.2f GB/s, %.0f reads/s\n", g, io);
    return 0;
}

