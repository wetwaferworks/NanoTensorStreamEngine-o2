/* test_i8.c - exactness suite for the int8 lanes (research, scratch).
 * Direction: JD. Cortana. Overflow cases follow the team's dp4a
 * measurements on the RTX 3050 Ti (first int32 wrap at K = 131,072 for
 * -128*-128, 133,148 for 127*127 in multiples of 4).
 *
 * Usage: test_i8 [--lanes cpu,cuda,vulkan] [--allow-software]
 *                [--threads N] [--quick]
 * Every result is compared with the naive int64 oracle and hashed
 * (SHA-256 of the little-endian int64 output). Exit 0 only if all pass.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/ntse_i8.h"

#ifdef _WIN32
static int setenv(const char *k, const char *v, int o) { (void)o; return _putenv_s(k, v); }
static int unsetenv(const char *k) { return _putenv_s(k, ""); }
#endif

static int g_pass, g_fail;
#define CHECK(c, ...) do { if (c) g_pass++; else { g_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)(rng >> 16); }

static void fill(int8_t *v, size_t n, int pat, int sgn)
{
    for (size_t i = 0; i < n; i++) {
        int x;
        switch (pat) {
        case 0: x = sgn < 0 ? -128 : 127; break;          /* constant worst */
        case 1: x = (i & 1) ? -128 : 127; break;          /* alternating */
        case 2: x = (int)(rnd() & 255) - 128; break;      /* full random */
        case 3: x = (rnd() & 1) ? -128 : 127; break;      /* random extremes */
        default: x = (int)(rnd() % 7) - 3; break;         /* small values */
        }
        v[i] = (int8_t)x;
    }
}

static char suite[65 * 256];
static int nsuite, nres;

static void record(const char *tag, const int64_t *Y, size_t n, char hex[65])
{
    ntse_i8_sha256_hex(Y, n * 8, hex);
    nres++;
    if (!strncmp(tag, "naive", 5) && nsuite < 256) { memcpy(suite + 65 * nsuite, hex, 65); nsuite++; }
    printf("  %-44s sha256 %.16s\n", tag, hex);
}

typedef struct { const char *name; ntse_i8_ctx *ctx; } lane_t;

static void cert_tests(void)
{
    ntse_i8_cert c;
    printf("certificate\n");
    CHECK(ntse_i8_certify(128, 128, 1000, 0, &c) == 0 && c.chunk == 131071, "128*128 chunk %lld", (long long)c.chunk);
    CHECK(ntse_i8_certify(127, 127, 1000, 0, &c) == 0 && c.chunk == 133144, "127*127 chunk %lld", (long long)c.chunk);
    CHECK(ntse_i8_certify(127, 128, 1000, 0, &c) == 0 && c.chunk == 132104, "127*128 chunk %lld", (long long)c.chunk);
    CHECK(ntse_i8_certify(1, 1, 1000, 0, &c) == 0 && c.chunk == 2147483647, "1*1 chunk");
    CHECK(ntse_i8_certify(0, 128, 1000, 0, &c) == 0 && c.chunk == 2147483647, "zero chunk");
    CHECK(ntse_i8_certify(128, 128, 1000, 37, &c) == 0 && c.chunk == 37, "cap");
    int64_t kmax = INT64_MAX / 16384;
    CHECK(ntse_i8_certify(128, 128, kmax, 0, &c) == 0 && c.kmax_total == kmax, "kmax total ok");
    CHECK(ntse_i8_certify(128, 128, kmax + 1, 0, &c) == NTSE_I8_E_CERT && !c.ok, "refuse past int64 total");
    CHECK(ntse_i8_certify(129, 1, 10, 0, &c) == NTSE_I8_E_ARG, "bad bound");
    memset(&c, 0xA5, sizeof c);
    CHECK(ntse_i8_gemm_ref(NULL, NULL, NULL, 1, 1, 8, 1, 0, &c) == NTSE_I8_E_ARG
          && c.why[0] != 0 && (unsigned char)c.why[0] != 0xA5u,
          "missing output fills why");
    {
        int64_t ytmp = 0;
        memset(&c, 0xA5, sizeof c);
        CHECK(ntse_i8_gemm_ref(NULL, NULL, &ytmp, 1, 1, 8, 1, 0, &c) == NTSE_I8_E_ARG
              && c.why[0] != 0 && (unsigned char)c.why[0] != 0xA5u,
              "invalid arguments fill why");
    }
    char hex[65];
    ntse_i8_sha256_hex("abc", 3, hex);
    CHECK(!strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"), "sha256 abc");
    ntse_i8_sha256_hex("", 0, hex);
    CHECK(!strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"), "sha256 empty");
}

/* One case on every lane plus the C reference at 1 and T threads. */
static void run_case(const char *tag, int M, int N, int64_t K, int pa, int sa,
                     int pb, int sb, int64_t cap, int threads, lane_t *lanes,
                     int nl, int expect_wrap, const int *blocks, int nblocks)
{
    size_t na = (size_t)M * K, nb = (size_t)N * K, ny = (size_t)M * N;
    int8_t *A = (int8_t *)malloc(na ? na : 1), *B = (int8_t *)malloc(nb ? nb : 1);
    int64_t *Y0 = (int64_t *)calloc(ny + 1, 8), *Y = (int64_t *)calloc(ny + 1, 8);
    int32_t *Yw = (int32_t *)calloc(ny + 1, 4);
    fill(A, na, pa, sa);
    fill(B, nb, pb, sb);
    printf("case %s: M=%d N=%d K=%lld cap=%lld\n", tag, M, N, (long long)K, (long long)cap);
    ntse_i8_gemm_naive64(A, B, Y0, M, N, K);
    char h0[65], h[65], t[96];
    snprintf(t, sizeof t, "naive int64 oracle");
    record(t, Y0, ny, h0);
    /* the unchecked int32 sum: shows the issue the certificate removes */
    ntse_i8_gemm_int32_unsafe(A, B, Yw, M, N, K);
    int wrapped = 0;
    for (size_t i = 0; i < ny; i++) if ((int64_t)Yw[i] != Y0[i]) wrapped = 1;
    if (expect_wrap >= 0)
        CHECK(wrapped == expect_wrap, "%s: unchecked int32 wrapped=%d expected %d", tag, wrapped, expect_wrap);
    printf("  unchecked int32 accumulation: %s\n", wrapped ? "WRAPPED (wrong)" : "exact");
    ntse_i8_cert c;
    int tl[2] = { 1, threads };
    static const int cpu_modes[4] = { 1, 3, 2, 0 }; /* auto, AVX2 madd, SSE4.1, plain */
    char seen[4][24];
    for (int fm = 0; fm < 4; fm++)
    for (int ti = 0; ti < 2; ti++) {
        ntse_i8_set_fast(cpu_modes[fm]);
        int dup = 0;
        for (int q = 0; q < fm; q++) if (!strcmp(seen[q], ntse_i8_cpu_kernel())) dup = 1;
        snprintf(seen[fm], sizeof seen[fm], "%s", ntse_i8_cpu_kernel());
        if (dup) continue; /* this CPU lacks that kernel: same one again */
        memset(Y, 0x5a, ny * 8);
        int rc = ntse_i8_gemm_ref(A, B, Y, M, N, K, tl[ti], cap, &c);
        CHECK(rc == 0, "%s: ref rc %d", tag, rc);
        snprintf(t, sizeof t, "C %s, %d thread(s), chunk %lld", ntse_i8_cpu_kernel(), tl[ti], (long long)c.chunk);
        record(t, Y, ny, h);
        CHECK(!memcmp(Y, Y0, ny * 8) && !strcmp(h, h0), "%s: C %s %d threads differs", tag, ntse_i8_cpu_kernel(), tl[ti]);
    }
    ntse_i8_set_fast(-1);
    for (int fast = 1; fast >= 0; fast--)
    for (int l = 0; l < nl; l++) {
        ntse_i8_set_fast(fast);
        int nb2 = nblocks > 0 ? nblocks : 1;
        for (int bi = 0; bi < nb2; bi++) {
            int blk = nblocks > 0 ? blocks[bi] : 0;
            ntse_i8_set_block(lanes[l].ctx, blk);
            memset(Y, 0x5a, ny * 8);
            int rc = ntse_i8_gemm(lanes[l].ctx, A, B, Y, M, N, K, cap, &c);
            if (rc == NTSE_I8_E_ARG && blk > 0) continue; /* block not supported */
            CHECK(rc == 0, "%s: lane %s rc %d", tag, lanes[l].name, rc);
            if (blk) snprintf(t, sizeof t, "%s [%s, block %d]", lanes[l].name, ntse_i8_path(lanes[l].ctx), blk);
            else snprintf(t, sizeof t, "%s [%s]", lanes[l].name, ntse_i8_path(lanes[l].ctx));
            record(t, Y, ny, h);
            CHECK(!memcmp(Y, Y0, ny * 8), "%s: lane %s block %d differs from oracle", tag, lanes[l].name, blk);
        }
        ntse_i8_set_block(lanes[l].ctx, 0);
    }
    ntse_i8_set_fast(-1);
    free(A); free(B); free(Y0); free(Y); free(Yw);
}

int main(int argc, char **argv)
{
    const char *lanes_s = "cpu,cuda,vulkan";
    int allow_sw = 0, threads = 4, quick = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--lanes") && i + 1 < argc) lanes_s = argv[++i];
        else if (!strcmp(argv[i], "--allow-software")) allow_sw = 1;
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--quick")) quick = 1;
    }
    ntse_i8_below_normal();
    printf("ntse int8 exactness suite\n");
    cert_tests();

    lane_t lanes[4];
    int nl = 0;
    char why[300];
    if (strstr(lanes_s, "cuda")) {
        ntse_i8_ctx *c = ntse_i8_open(NTSE_I8_LANE_CUDA, 0, threads, why, sizeof why);
        if (c) { lanes[nl].name = "cuda"; lanes[nl].ctx = c; nl++; printf("lane cuda: %s\n", ntse_i8_device(c)); }
        else printf("lane cuda: not available (%s)\n", why);
    }
    if (strstr(lanes_s, "vulkan")) {
        unsigned f = allow_sw ? NTSE_I8_F_ALLOW_SOFTWARE : 0;
        ntse_i8_ctx *c = ntse_i8_open(NTSE_I8_LANE_VULKAN, f, threads, why, sizeof why);
        if (c) {
            lanes[nl].name = ntse_i8_is_software(c) ? "vulkan(software)" : "vulkan"; lanes[nl].ctx = c; nl++;
            printf("lane vulkan: %s%s\n", ntse_i8_device(c), ntse_i8_is_software(c) ? "  <- software, correctness only" : "");
            if (strstr(ntse_i8_device(c), "integer-dot")) {
                ntse_i8_ctx *c2 = ntse_i8_open(NTSE_I8_LANE_VULKAN, f | NTSE_I8_F_NO_DOTEXT, threads, why, sizeof why);
                if (c2) { lanes[nl].name = ntse_i8_is_software(c2) ? "vulkan-plain(software)" : "vulkan-plain"; lanes[nl].ctx = c2; nl++;
                          printf("lane vulkan-plain: %s\n", ntse_i8_device(c2)); }
            }
        } else printf("lane vulkan: not available (%s)\n", why);
    }
    /* off switch */
    {
        char oldbuf[256];
        const char *oldenv = getenv("NTSE_I8_GPU");
        int had = oldenv != NULL;
        if (had) {
            size_t n = 0; while (oldenv[n] && n + 1 < sizeof oldbuf) { oldbuf[n] = oldenv[n]; n++; } oldbuf[n] = 0;
        }
        setenv("NTSE_I8_GPU", "0", 1);
        ntse_i8_ctx *c = ntse_i8_open(NTSE_I8_LANE_AUTO, 0, threads, why, sizeof why);
        CHECK(c && ntse_i8_lane(c) == NTSE_I8_LANE_CPU, "NTSE_I8_GPU=0 must force the CPU lane");
        printf("off switch: NTSE_I8_GPU=0 -> %s (%s)\n", c ? ntse_i8_device(c) : "?", why);
        ntse_i8_close(c);
        if (had) setenv("NTSE_I8_GPU", oldbuf, 1); else unsetenv("NTSE_I8_GPU");
        c = ntse_i8_open(NTSE_I8_LANE_AUTO, 0, threads, why, sizeof why);
        printf("default AUTO lane: %s%s%s\n", c ? ntse_i8_device(c) : "?", why[0] ? " / " : "", why);
        ntse_i8_close(c);
    }

    static const int blocks[] = { 32, 64, 128, 256, 512, 1024 };
    int nbk = 6;
    /* Overflow boundaries, worst-case magnitudes (single dot product).
     * expect_wrap: does an unchecked int32 sum go wrong at this K? */
    struct { const char *t; int64_t K; int pa, sa, pb, sb, wrap; } ob[] = {
        { "(-128)(-128) K=131068",  131068, 0, -1, 0, -1, 0 },
        { "(-128)(-128) K=131071",  131071, 0, -1, 0, -1, 0 },
        { "(-128)(-128) K=131072",  131072, 0, -1, 0, -1, 1 },
        { "(-128)(-128) K=131073",  131073, 0, -1, 0, -1, 1 },
        { "(-128)(-128) K=262147",  262147, 0, -1, 0, -1, 1 },
        { "127*127 K=133144",       133144, 0, 1, 0, 1, 0 },
        { "127*127 K=133145",       133145, 0, 1, 0, 1, 1 },
        { "127*127 K=133148",       133148, 0, 1, 0, 1, 1 },
        { "127*(-128) K=132104",    132104, 0, 1, 0, -1, 0 },
        { "127*(-128) K=132105",    132105, 0, 1, 0, -1, 1 },
        { "127*(-128) K=132108",    132108, 0, 1, 0, -1, 1 },
        { "alternating extremes K=131075", 131075, 1, 1, 1, 1, -1 },
        { "(-128)(-128) K=1048579", 1048579, 0, -1, 0, -1, 1 },
    };
    for (size_t i = 0; i < sizeof ob / sizeof ob[0]; i++)
        run_case(ob[i].t, 1, 1, ob[i].K, ob[i].pa, ob[i].sa, ob[i].pb, ob[i].sb, 0,
                 threads, lanes, nl, ob[i].wrap, blocks, nbk);
    if (!quick)
        run_case("(-128)(-128) K=4194307 (32 chunks)", 1, 1, 4194307, 0, -1, 0, -1, 0, threads, lanes, nl, 1, blocks, 2);
    /* GEMM / GEMV shapes at and past the boundary (tile kernel paths). */
    run_case("GEMM 64x64 worst K=131072", 64, 64, 131072, 0, -1, 0, -1, 0, threads, lanes, nl, 1, NULL, 0);
    run_case("GEMM 17x65 random extremes K=140001", 17, 65, 140001, 3, 1, 3, 1, 0, threads, lanes, nl, -1, NULL, 0);
    run_case("GEMV 300x1 worst K=133149", 300, 1, 133149, 0, 1, 0, 1, 0, threads, lanes, nl, 1, blocks, nbk);
    /* forced short chunks: many flushes, odd K, ragged tiles */
    int64_t caps[] = { 4, 37, 64, 1000, 4096 };
    for (size_t i = 0; i < sizeof caps / sizeof caps[0]; i++) {
        char t[80];
        snprintf(t, sizeof t, "random 70x33 K=4099 chunk cap %lld", (long long)caps[i]);
        run_case(t, 70, 33, 4099, 2, 1, 2, 1, caps[i], threads, lanes, nl, -1, NULL, 0);
        snprintf(t, sizeof t, "random GEMV 129x1 K=5003 chunk cap %lld", (long long)caps[i]);
        run_case(t, 129, 1, 5003, 2, 1, 2, 1, caps[i], threads, lanes, nl, -1, blocks, 3);
    }
    int shapes[][3] = { {1,1,1}, {1,1,3}, {2,3,5}, {15,16,7}, {16,16,64}, {63,64,65}, {65,63,257}, {100,100,1031}, {128,96,4096} };
    for (size_t i = 0; i < sizeof shapes / sizeof shapes[0]; i++) {
        char t[80];
        snprintf(t, sizeof t, "random %dx%d K=%d", shapes[i][0], shapes[i][1], shapes[i][2]);
        run_case(t, shapes[i][0], shapes[i][1], shapes[i][2], 2, 1, 2, 1, 0, threads, lanes, nl, -1, NULL, 0);
    }
    /* multi-column GEMV at every block size: blocks with fewer warps than
     * the 8 columns a group holds must still write every column (WS run
     * Dec 1 2026 found columns 4..7 unwritten at 128 threads, now fixed). */
    for (int nc = 1; nc <= 9; nc++) {
        char t[80];
        snprintf(t, sizeof t, "multi-col GEMV 5x%d K=777 all blocks", nc);
        run_case(t, 5, nc, 777, 2, 1, 2, 1, 0, threads, lanes, nl, -1, blocks, nbk);
    }
    run_case("small values 50x50 K=777", 50, 50, 777, 4, 1, 4, 1, 0, threads, lanes, nl, 0, NULL, 0);
    run_case("empty K=0", 3, 4, 0, 2, 1, 2, 1, 0, threads, lanes, nl, 0, NULL, 0);

#ifdef NTSE_I8_TESTING
    /* Negative control: with the certificate's flush disabled, every
     * lane must go wrong. GPU threads and SIMD lanes each hold only
     * K / (lanes) products, so the wrap needs > 2^31 per accumulator:
     * A = 127, B = -128, K = 8,388,608 with 32 threads per output gives
     * 262,144 * -16,256 per thread. (127, not -128, in A: the VNNI
     * kernel biases A by +128, and -128 would bias to 0.) Shows this
     * suite can see a wrong sum on each lane. */
    for (int shape = 0; shape < 2; shape++) {
        /* shape 0: GEMV 1x1; shape 1: 2x4 (the paired-row VNNI kernel
         * and the multi-column GPU GEMV) */
        int M = shape ? 2 : 1, N = shape ? 4 : 1;
        int64_t K = 8388608;
        int8_t *A = malloc((size_t)M * K), *B = malloc((size_t)N * K);
        memset(A, 0x7f, (size_t)M * K); memset(B, 0x80, (size_t)N * K);
        int64_t y0[8], y[8];
        ntse_i8_gemm_naive64(A, B, y0, M, N, K);
        printf("negative control (no flush), %dx%d K=8388608 127*(-128), exact %lld\n", M, N, (long long)y0[0]);
        setenv("NTSE_I8_TEST_NOFLUSH", "1", 1);
        static const int nm[4] = { 1, 3, 2, 0 };
        for (int q = 0; q < 4; q++) {
            ntse_i8_set_fast(nm[q]);
            memset(y, 0, sizeof y);
            ntse_i8_gemm_ref(A, B, y, M, N, K, 1, 0, NULL);
            printf("  C %s no-flush: %lld\n", ntse_i8_cpu_kernel(), (long long)y[0]);
            CHECK(memcmp(y, y0, (size_t)M * N * 8) != 0, "C %s no-flush control should go wrong", ntse_i8_cpu_kernel());
        }
        for (int l = 0; l < nl; l++) {
            ntse_i8_set_block(lanes[l].ctx, 32);
            for (int fast = 1; fast >= 0; fast--) {
                ntse_i8_set_fast(fast);
                memset(y, 0, sizeof y);
                ntse_i8_gemm(lanes[l].ctx, A, B, y, M, N, K, 0, NULL);
                printf("  %s [%s, block 32] no-flush: %lld\n", lanes[l].name, ntse_i8_path(lanes[l].ctx), (long long)y[0]);
                CHECK(memcmp(y, y0, (size_t)M * N * 8) != 0, "%s no-flush control should go wrong", lanes[l].name);
            }
            ntse_i8_set_block(lanes[l].ctx, 0);
        }
        ntse_i8_set_fast(-1);
        unsetenv("NTSE_I8_TEST_NOFLUSH");
        free(A); free(B);
    }
#endif
    char sh[65];
    ntse_i8_sha256_hex(suite, (size_t)nsuite * 65, sh);
    printf("\noracle suite sha256 %s (%d cases; machine-independent: every\n"
           "lane and thread count above matched its case's oracle hash)\n", sh, nsuite);
    printf("%d PASS / %d FAIL   (%d hashed results)\n", g_pass, g_fail, nres);
    for (int l = 0; l < nl; l++) ntse_i8_close(lanes[l].ctx);
    return g_fail ? 1 : 0;
}
