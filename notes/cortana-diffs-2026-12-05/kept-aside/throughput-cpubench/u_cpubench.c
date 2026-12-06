/* u_cpubench.c - NTSE CPU throughput profile (scratch, Mr Data 2026-11-30). Read-only on every pack.
 * Stages for a U4/U6/U8 .nq2 pack (u_pack.h container), CPU only:
 *   resident : map the pack read-only and touch every 4 KiB page once (time-to-resident, MB/s; warm or cold as the cache finds it)
 *   unpack   : decode every row of every projection tensor to fp32 in an L1 buffer, no multiply (unpack cost per token)
 *   compute  : fp32 dot of an L1-resident decoded row with x for every row (matmul cost with weights already decoded, in cache)
 *   gemv     : fused decode + dot for every row = one decode token over all packed projections (B = 1)
 *   prefill  : decode each row once, dot with B inputs (tokens in per pass = B)
 *   gemvref  : same as gemv but through u_pack.h up_decode_row (the tree's reference decoder)
 * Other modes: membw (streaming read GB/s on a RAM buffer), disk (sequential / random reads of a file, buffered or unbuffered).
 * Each output row is computed by one thread in a fixed order, so the output hash does not depend on the thread count.
 * Threads are pinned one per logical CPU from --cpus (comma list). Process priority is set to BelowNormal. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <windows.h>
#include <psapi.h>
#include <immintrin.h>
#include "u_pack.h"

static double now_s(void) { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart / (double)f.QuadPart; }
static double peak_ws_mb(void) { PROCESS_MEMORY_COUNTERS pc; GetProcessMemoryInfo(GetCurrentProcess(), &pc, sizeof pc); return pc.PeakWorkingSetSize / 1048576.0; }
static double ws_mb(void) { PROCESS_MEMORY_COUNTERS pc; GetProcessMemoryInfo(GetCurrentProcess(), &pc, sizeof pc); return pc.WorkingSetSize / 1048576.0; }

static int g_T = 1, g_cpu[64];
static SYNCHRONIZATION_BARRIER g_bar;
static volatile LONG g_quit = 0;
typedef void (*job_fn)(int tid);
static job_fn g_job;

static DWORD WINAPI worker(LPVOID a) {
    int tid = (int)(intptr_t)a;
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << g_cpu[tid]);
    for (;;) {
        EnterSynchronizationBarrier(&g_bar, 0);
        if (g_quit) return 0;
        g_job(tid);
        EnterSynchronizationBarrier(&g_bar, 0);
    }
}
static void run_job(job_fn f) { g_job = f; EnterSynchronizationBarrier(&g_bar, 0); f(0); EnterSynchronizationBarrier(&g_bar, 0); }
static void pool_start(void) {
    InitializeSynchronizationBarrier(&g_bar, g_T, -1);
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << g_cpu[0]);
    for (int t = 1; t < g_T; t++) CloseHandle(CreateThread(NULL, 0, worker, (LPVOID)(intptr_t)t, 0, NULL));
}

/* ---------------- pack state ---------------- */
static up_pack P; static const uint8_t *base; static uint64_t fsize;
static float *g_x;            /* inputs: B vectors of max cols, deterministic */
static float **g_y;           /* per tensor outputs, rows * B */
static int g_B = 1, g_maxcols = 0;
static float *g_tmp[64];      /* per-thread decoded row buffer */
static double g_sink[64];

/* decode one group of 128 codes to float * scale, fast path. n = real weights in the group */
static inline void dec_group(int b, const uint8_t *gp, float sd, int n, float *w) {
    int8_t q[UP_G];
    if (b == 8) { for (int k = 0; k < UP_G; k++) q[k] = (int8_t)((int)gp[k] - 128); }
    else if (b == 4) { for (int k = 0; k < UP_G / 2; k++) { q[2 * k] = (int8_t)((gp[k] & 15) - 8); q[2 * k + 1] = (int8_t)((gp[k] >> 4) - 8); } }
    else { for (int k = 0; k < UP_G / 4; k++) { const uint8_t *p = gp + 3 * k; q[4 * k] = (int8_t)((p[0] & 63) - 32); q[4 * k + 1] = (int8_t)(((p[0] >> 6) | ((p[1] & 15) << 2)) - 32);
                                                  q[4 * k + 2] = (int8_t)(((p[1] >> 4) | ((p[2] & 3) << 4)) - 32); q[4 * k + 3] = (int8_t)((p[2] >> 2) - 32); } }
    __m256 s = _mm256_set1_ps(sd);
    for (int k = 0; k < UP_G; k += 8) {
        __m256 v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + k))));
        _mm256_storeu_ps(w + k, _mm256_mul_ps(v, s));
    }
    (void)n;
}
static inline float dot8(const float *w, const float *x, int n) {   /* fixed-order 8-lane dot; n multiple of 8 handled, tail scalar */
    __m256 a = _mm256_setzero_ps(); int k = 0;
    for (; k + 8 <= n; k += 8) a = _mm256_fmadd_ps(_mm256_loadu_ps(w + k), _mm256_loadu_ps(x + k), a);
    float t[8]; _mm256_storeu_ps(t, a); float s = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
    for (; k < n; k++) s += w[k] * x[k];
    return s;
}
static void decode_row_fast(const up_tensor *T, uint32_t r, float *w) {
    int b = P.bits, GB = up_gbytes(b), NG = (int)T->ngr, cols = (int)T->cols;
    const uint8_t *codes = base + T->coff + (size_t)r * NG * GB; const uint16_t *sc = (const uint16_t *)(base + T->soff) + (size_t)r * NG;
    for (int g = 0; g < NG; g++) { int n = g * UP_G + UP_G <= cols ? UP_G : cols - g * UP_G; dec_group(b, codes + (size_t)g * GB, up_h2f(sc[g]), n, w + (size_t)g * UP_G); }
}
static int g_mode; enum { M_UNPACK, M_COMPUTE, M_GEMV, M_PREFILL, M_GEMVREF };
static void job_pack(int tid) {
    float *w = g_tmp[tid]; double sink = 0;
    for (uint32_t i = 0; i < P.n; i++) {
        const up_tensor *T = &P.t[i]; uint32_t N = T->rows, r0 = (uint32_t)((uint64_t)N * tid / g_T), r1 = (uint32_t)((uint64_t)N * (tid + 1) / g_T); int cols = (int)T->cols;
        float *y = g_y[i];
        if (g_mode == M_COMPUTE) { decode_row_fast(T, 0, w); for (int k = T->ngr * UP_G - 1; k >= cols; k--) w[k] = 0.f; }
        for (uint32_t r = r0; r < r1; r++) {
            if (g_mode == M_UNPACK) { decode_row_fast(T, r, w); sink += w[r % cols]; continue; }
            if (g_mode == M_GEMVREF) { const uint8_t *codes = base + T->coff + (size_t)r * T->ngr * up_gbytes(P.bits); const uint16_t *sc = (const uint16_t *)(base + T->soff) + (size_t)r * T->ngr;
                                      up_decode_row(codes, sc, cols, P.bits, w); y[r] = dot8(w, g_x, cols); continue; }
            if (g_mode != M_COMPUTE) decode_row_fast(T, r, w);
            for (int bb = 0; bb < g_B; bb++) y[(size_t)r * g_B + bb] = dot8(w, g_x + (size_t)bb * g_maxcols, cols);
        }
    }
    g_sink[tid] += sink;
}
static uint64_t hash_y(void) {
    uint64_t h = UP_FNV0;
    for (uint32_t i = 0; i < P.n; i++) h = up_fnv(h, g_y[i], (size_t)P.t[i].rows * g_B * sizeof(float));
    return h;
}

/* ---------------- membw ---------------- */
static uint8_t *g_buf; static size_t g_bufsz; static double g_bsum[64];
static void job_bw(int tid) {
    size_t n = g_bufsz / 32, a = n * tid / g_T, b = n * (tid + 1) / g_T; const __m256i *p = (const __m256i *)g_buf;
    __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0; size_t i = a;
    for (; i + 4 <= b; i += 4) { s0 = _mm256_add_epi64(s0, _mm256_load_si256(p + i)); s1 = _mm256_add_epi64(s1, _mm256_load_si256(p + i + 1)); s2 = _mm256_add_epi64(s2, _mm256_load_si256(p + i + 2)); s3 = _mm256_add_epi64(s3, _mm256_load_si256(p + i + 3)); }
    s0 = _mm256_add_epi64(_mm256_add_epi64(s0, s1), _mm256_add_epi64(s2, s3)); int64_t t[4]; _mm256_storeu_si256((__m256i *)t, s0); g_bsum[tid] += (double)(t[0] + t[1] + t[2] + t[3]);
}
static void job_touch(int tid) {
    uint64_t pages = (fsize + 4095) / 4096, a = pages * tid / g_T, b = pages * (tid + 1) / g_T; volatile uint8_t s = 0;
    for (uint64_t pg = a; pg < b; pg++) s += base[pg * 4096];
    g_sink[tid] += s;
}

/* ---------------- disk ---------------- */
static const char *g_dfile; static uint64_t g_doff, g_dlen; static int g_dunbuf, g_drand; static uint32_t g_dchunk; static volatile LONG64 g_dbytes;
static void job_disk(int tid) {
    HANDLE h = CreateFileA(g_dfile, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | (g_dunbuf ? FILE_FLAG_NO_BUFFERING : 0) | (g_drand ? FILE_FLAG_RANDOM_ACCESS : FILE_FLAG_SEQUENTIAL_SCAN), NULL);
    if (h == INVALID_HANDLE_VALUE) { fprintf(stderr, "open failed %lu\n", GetLastError()); return; }
    uint8_t *buf = VirtualAlloc(NULL, g_dchunk, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    uint64_t nch = g_dlen / g_dchunk, a = nch * tid / g_T, b = nch * (tid + 1) / g_T; uint64_t rs = 0x9E3779B97F4A7C15ull ^ (uint64_t)(tid + 1) * 0x1234567ull; LONG64 got = 0;
    for (uint64_t c = a; c < b; c++) {
        uint64_t off;
        if (g_drand) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; off = g_doff + (rs % nch) * g_dchunk; } else off = g_doff + c * g_dchunk;
        LARGE_INTEGER li; li.QuadPart = (LONGLONG)off; SetFilePointerEx(h, li, NULL, FILE_BEGIN); DWORD rd = 0;
        if (!ReadFile(h, buf, g_dchunk, &rd, NULL)) { fprintf(stderr, "read failed %lu\n", GetLastError()); break; }
        got += rd;
    }
    InterlockedAdd64(&g_dbytes, got); VirtualFree(buf, 0, MEM_RELEASE); CloseHandle(h);
}

int main(int argc, char **argv) {
    const char *mode = NULL, *pack = NULL, *cpus = "0"; int reps = 3; double mb = 2048;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--pack") && i + 1 < argc) pack = argv[++i];
        else if (!strcmp(argv[i], "--cpus") && i + 1 < argc) cpus = argv[++i];
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--B") && i + 1 < argc) g_B = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mb") && i + 1 < argc) mb = atof(argv[++i]);
        else if (!strcmp(argv[i], "--file") && i + 1 < argc) g_dfile = argv[++i];
        else if (!strcmp(argv[i], "--off") && i + 1 < argc) g_doff = _strtoui64(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--len") && i + 1 < argc) g_dlen = _strtoui64(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--chunk") && i + 1 < argc) g_dchunk = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--unbuffered")) g_dunbuf = 1;
        else if (!strcmp(argv[i], "--random")) g_drand = 1;
    }
    if (!mode) { fprintf(stderr, "usage: u_cpubench --mode resident|unpack|compute|gemv|prefill|gemvref|membw|disk [--pack F] [--cpus 0,2,4] [--reps N] [--B b] [--mb M] [--file F --off O --len L --chunk C [--unbuffered] [--random]]\n"); return 2; }
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
    { char tmp[512]; snprintf(tmp, sizeof tmp, "%s", cpus); g_T = 0; for (char *t = strtok(tmp, ","); t && g_T < 64; t = strtok(NULL, ",")) g_cpu[g_T++] = atoi(t); }
    pool_start();
    printf("CONFIG mode=%s threads=%d cpus=%s priority=BelowNormal B=%d reps=%d\n", mode, g_T, cpus, g_B, reps);
    if (!strcmp(mode, "membw")) {
        g_bufsz = (size_t)(mb * 1048576.0); g_bufsz &= ~(size_t)4095; g_buf = VirtualAlloc(NULL, g_bufsz, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!g_buf) { fprintf(stderr, "alloc failed\n"); return 1; }
        for (size_t i = 0; i < g_bufsz; i += 8) *(uint64_t *)(g_buf + i) = i;
        double best = 1e9, tot = 0;
        for (int r = 0; r < reps; r++) { double t0 = now_s(); run_job(job_bw); double dt = now_s() - t0; tot += dt; if (dt < best) best = dt; }
        printf("MEMBW read_GBps_best=%.2f read_GBps_mean=%.2f buffer_MB=%.0f peak_ws_MB=%.0f\n", g_bufsz / best / 1e9, g_bufsz * reps / tot / 1e9, g_bufsz / 1048576.0, peak_ws_mb());
        g_quit = 1; return 0;
    }
    if (!strcmp(mode, "disk")) {
        if (!g_dchunk) g_dchunk = 8u << 20;
        if (g_dunbuf && (g_doff % 4096 || g_dchunk % 4096)) { fprintf(stderr, "unbuffered needs 4 KiB alignment\n"); return 2; }
        double t0 = now_s(); run_job(job_disk); double dt = now_s() - t0;
        printf("DISK file=%s off=%llu len=%llu chunk=%u %s %s bytes=%lld s=%.3f MBps=%.1f peak_ws_MB=%.0f\n", g_dfile, (unsigned long long)g_doff, (unsigned long long)g_dlen, g_dchunk,
               g_dunbuf ? "unbuffered" : "buffered", g_drand ? "random" : "sequential", (long long)g_dbytes, dt, g_dbytes / dt / 1e6, peak_ws_mb());
        g_quit = 1; return 0;
    }
    char why[512]; if (!pack || up_open(&P, pack, why, sizeof why)) { fprintf(stderr, "%s\n", pack ? why : "need --pack"); return 1; }
    HANDLE fh = CreateFileA(pack, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (fh == INVALID_HANDLE_VALUE) { fprintf(stderr, "open failed\n"); return 1; }
    LARGE_INTEGER fs; GetFileSizeEx(fh, &fs); fsize = (uint64_t)fs.QuadPart;
    HANDLE mh = CreateFileMappingA(fh, NULL, PAGE_READONLY, 0, 0, NULL); base = mh ? (const uint8_t *)MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0) : NULL;
    if (!base) { fprintf(stderr, "map failed %lu\n", GetLastError()); return 1; }
    uint64_t wbytes = 0, wts = 0; for (uint32_t i = 0; i < P.n; i++) { wbytes += P.t[i].cbytes + P.t[i].sbytes; wts += (uint64_t)P.t[i].rows * P.t[i].cols; if ((int)(P.t[i].ngr * UP_G) > g_maxcols) g_maxcols = (int)(P.t[i].ngr * UP_G); }
    printf("PACK file=%s bits=%d tensors=%u weights=%llu weight_bytes=%llu file_bytes=%llu gen=%016llx\n", pack, P.bits, P.n, (unsigned long long)wts, (unsigned long long)wbytes, (unsigned long long)fsize, (unsigned long long)P.gen);
    if (!strcmp(mode, "resident")) {
        double t0 = now_s(); run_job(job_touch); double dt = now_s() - t0;
        printf("RESIDENT touch_s=%.3f MBps=%.1f ws_MB=%.0f peak_ws_MB=%.0f\n", dt, fsize / dt / 1e6, ws_mb(), peak_ws_mb());
        g_quit = 1; return 0;
    }
    g_mode = !strcmp(mode, "unpack") ? M_UNPACK : !strcmp(mode, "compute") ? M_COMPUTE : !strcmp(mode, "gemv") ? M_GEMV : !strcmp(mode, "prefill") ? M_PREFILL : !strcmp(mode, "gemvref") ? M_GEMVREF : -1;
    if (g_mode < 0) { fprintf(stderr, "bad mode\n"); return 2; }
    if (g_mode != M_PREFILL) g_B = 1;
    g_x = _aligned_malloc((size_t)g_maxcols * g_B * sizeof(float), 64); uint32_t s = 12345u;
    for (size_t i = 0; i < (size_t)g_maxcols * g_B; i++) { s = s * 1664525u + 1013904223u; g_x[i] = ((int)(s >> 9) - (1 << 22)) / (float)(1 << 22); }
    g_y = calloc(P.n, sizeof *g_y); for (uint32_t i = 0; i < P.n; i++) g_y[i] = calloc((size_t)P.t[i].rows * g_B, sizeof(float));
    for (int t = 0; t < g_T; t++) g_tmp[t] = _aligned_malloc((size_t)g_maxcols * sizeof(float), 64);
    double t0 = now_s(); run_job(job_touch); double tres = now_s() - t0;
    printf("RESIDENT touch_s=%.3f MBps=%.1f ws_MB=%.0f\n", tres, fsize / tres / 1e6, ws_mb());
    double best = 1e9, tot = 0; uint64_t h0 = 0;
    for (int r = 0; r < reps; r++) {
        double a = now_s(); run_job(job_pack); double dt = now_s() - a; tot += dt; if (dt < best) best = dt;
        uint64_t h = hash_y(); if (r == 0) h0 = h; else if (h != h0) printf("WARN hash changed between reps\n");
        printf("PASS rep=%d s=%.4f\n", r, dt);
    }
    double tps_best = g_B / best, tps_mean = g_B * reps / tot;
    printf("RESULT mode=%s bits=%d threads=%d B=%d pass_s_best=%.4f pass_s_mean=%.4f tok_s_best=%.3f tok_s_mean=%.3f weight_GBps_best=%.2f hash=%016llx peak_ws_MB=%.0f\n",
           mode, P.bits, g_T, g_B, best, tot / reps, tps_best, tps_mean, wbytes / best / 1e9, (unsigned long long)(g_mode == M_UNPACK ? 0 : h0), peak_ws_mb());
    g_quit = 1; return 0;
}
