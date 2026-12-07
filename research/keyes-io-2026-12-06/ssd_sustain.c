/* ssd_sustain: sustained read rate of a drive over time, the way the Glimmer engine reads.
 * Unbuffered + overlapped reads of BS MB, QD in flight, sequential from OFFSET_GB, for SECS
 * seconds, printing GB/s for every second so a thermal or cache drop shows up.
 * --small N: after every big read, also one N-byte read (the engine reads a chunk's codes
 * and its scales as two separate requests). --with FILE2 QD2: read a second file at the same
 * time from its own thread (the C: + D: mirror split).
 * Usage: ssd_sustain FILE QD BS_MB SECS OFFSET_GB [--small BYTES] [--with FILE2 QD2]
 * Read-only. Pure C, Windows. Keyes, 2026-12-06. */
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
static double now_s(void) { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart / f.QuadPart; }
typedef struct { const char *path; int qd; uint64_t bs, small; double secs; uint64_t off; double t0; double gbs[512]; int nsec; double total; } job;
static DWORD WINAPI runj(LPVOID arg) {
    job *J = (job *)arg;
    HANDLE h = CreateFileA(J->path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING, NULL);
    if (h == INVALID_HANDLE_VALUE) { fprintf(stderr, "open failed %s %lu\n", J->path, GetLastError()); exit(1); }
    LARGE_INTEGER fs; GetFileSizeEx(h, &fs); uint64_t size = (uint64_t)fs.QuadPart & ~((uint64_t)(8u << 20) - 1);
    int per = J->small ? 2 : 1, n = J->qd * per;
    uint8_t **buf = malloc(sizeof *buf * n); OVERLAPPED *ov = calloc(n, sizeof *ov); HANDLE *ev = malloc(sizeof *ev * n);
    for (int i = 0; i < n; i++) { buf[i] = VirtualAlloc(NULL, J->bs, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE); ev[i] = CreateEventA(NULL, TRUE, FALSE, NULL); }
    uint64_t pos = J->off % size, spos = (J->off / 2) % size; double done_sec = 0, total = 0, tnext = J->t0 + 1.0; int live = 0, head = 0;
    for (;;) {
        int stop = now_s() - J->t0 >= J->secs;
        while (!stop && live + per <= n) {
            for (int part = 0; part < per; part++) {
                int i = (head + live) % n; uint64_t b = part ? J->small : J->bs, o;
                if (part) { o = spos; spos += b; if (spos + b > size) spos = 0; }
                else { if (pos + b > size) pos = 0; o = pos; pos += b; }
                memset(&ov[i], 0, sizeof ov[i]); ov[i].hEvent = ev[i]; ResetEvent(ev[i]);
                ov[i].Offset = (DWORD)o; ov[i].OffsetHigh = (DWORD)(o >> 32);
                if (!ReadFile(h, buf[i], (DWORD)b, NULL, &ov[i]) && GetLastError() != ERROR_IO_PENDING) { fprintf(stderr, "read failed %lu\n", GetLastError()); exit(1); }
                live++;
            }
        }
        if (!live) break;
        DWORD got = 0; GetOverlappedResult(h, &ov[head], &got, TRUE);
        done_sec += got; total += got; head = (head + 1) % n; live--;
        double t = now_s();
        while (t >= tnext && J->nsec < 512) { J->gbs[J->nsec++] = done_sec / 1e9; done_sec = 0; tnext += 1.0; }
    }
    J->total = total; CloseHandle(h);
    return 0;
}
int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: ssd_sustain FILE QD BS_MB SECS OFFSET_GB [--small BYTES] [--with FILE2 QD2]\n"); return 2; }
    static job A, B; int two = 0;
    A.path = argv[1]; A.qd = atoi(argv[2]); A.bs = (uint64_t)(atof(argv[3]) * 1048576.0) & ~4095ull; A.secs = atof(argv[4]); A.off = (uint64_t)(atof(argv[5]) * 1e9) & ~4095ull;
    for (int i = 6; i < argc; i++) {
        if (!strcmp(argv[i], "--small") && i + 1 < argc) A.small = ((uint64_t)atoll(argv[++i]) + 4095) & ~4095ull;
        else if (!strcmp(argv[i], "--with") && i + 2 < argc) { two = 1; B.path = argv[++i]; B.qd = atoi(argv[++i]); }
    }
    B.bs = A.bs; B.secs = A.secs; B.off = A.off + 3000000000ull; B.small = A.small;
    A.t0 = B.t0 = now_s();
    HANDLE ta = CreateThread(NULL, 0, runj, &A, 0, NULL), tb = two ? CreateThread(NULL, 0, runj, &B, 0, NULL) : NULL;
    WaitForSingleObject(ta, INFINITE); if (tb) WaitForSingleObject(tb, INFINITE);
    double el = now_s() - A.t0;
    printf("A %s QD%d bs %.2f MB small %llu B: %.2f GB in %.1f s = %.2f GB/s\n", A.path, A.qd, A.bs / 1048576.0, (unsigned long long)A.small, A.total / 1e9, el, A.total / 1e9 / el);
    printf("A per second:"); for (int i = 0; i < A.nsec; i++) printf(" %.2f", A.gbs[i]); printf("\n");
    if (two) {
        printf("B %s QD%d: %.2f GB = %.2f GB/s\n", B.path, B.qd, B.total / 1e9, B.total / 1e9 / el);
        printf("B per second:"); for (int i = 0; i < B.nsec; i++) printf(" %.2f", B.gbs[i]); printf("\n");
        printf("A+B: %.2f GB/s\n", (A.total + B.total) / 1e9 / el);
    }
    return 0;
}