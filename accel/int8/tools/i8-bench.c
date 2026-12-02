/* i8-bench.c - throughput of the int8 lanes, with a parity hash on
 * every timed result (research, scratch). Cortana.
 * Usage: i8-bench [--lanes cpu,cuda,vulkan] [--allow-software]
 *                 [--threads N] [--reps R] [--small]
 * Prints one TSV line per (shape, lane) starting with "R\t":
 *   R shape M N K lane path kernel_ms total_ms GOPS(kernel) GOPS(total) exact
 * GOPS counts 2*M*N*K integer ops (multiply + add) per call.
 * kernel_ms: device time per launch on resident data (Vulkan: GPU
 * timestamps; CUDA: host timer around synchronized launches).
 * total_ms: one full call including packing, upload and download.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/ntse_i8.h"

static uint64_t rng = 0x243f6a8885a308d3ull;
static int8_t r8(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (int8_t)(rng >> 40); }

int main(int argc, char **argv)
{
    const char *lanes_s = "cpu,cuda,vulkan";
    int allow_sw = 0, threads = 4, reps = 10, small = 0, cpu_modes = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--lanes") && i + 1 < argc) lanes_s = argv[++i];
        else if (!strcmp(argv[i], "--allow-software")) allow_sw = 1;
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--small")) small = 1;
        else if (!strcmp(argv[i], "--cpu-modes")) cpu_modes = 1; /* every CPU kernel */
    }
    ntse_i8_below_normal();
    struct { const char *n; int M, N, K; } big[] = {
        { "gemv-4096", 4096, 1, 4096 }, { "gemv-11008x4096", 11008, 1, 4096 },
        { "batch2-4096", 4096, 2, 4096 }, { "batch4-4096", 4096, 4, 4096 },
        { "batch8-4096", 4096, 8, 4096 }, { "gemm-1024x1024x4096", 1024, 1024, 4096 },
        { "gemm-2048", 2048, 2048, 2048 },
    }, sm[] = {
        { "gemv-1024", 1024, 1, 1024 }, { "batch8-1024", 1024, 8, 1024 },
        { "gemm-256x256x1024", 256, 256, 1024 },
    };
    int ns = small ? (int)(sizeof sm / sizeof sm[0]) : (int)(sizeof big / sizeof big[0]);
    ntse_i8_ctx *ctx[4];
    const char *ln[4];
    int nl = 0;
    char why[300];
    if (strstr(lanes_s, "cpu")) { ctx[nl] = ntse_i8_open(NTSE_I8_LANE_CPU, 0, threads, why, sizeof why); ln[nl++] = "cpu"; }
    if (strstr(lanes_s, "cuda")) {
        ntse_i8_ctx *c = ntse_i8_open(NTSE_I8_LANE_CUDA, 0, threads, why, sizeof why);
        if (c) { ctx[nl] = c; ln[nl++] = "cuda"; } else printf("# cuda unavailable: %s\n", why);
    }
    if (strstr(lanes_s, "vulkan")) {
        unsigned f = allow_sw ? NTSE_I8_F_ALLOW_SOFTWARE : 0;
        ntse_i8_ctx *c = ntse_i8_open(NTSE_I8_LANE_VULKAN, f, threads, why, sizeof why);
        if (c) {
            ctx[nl] = c; ln[nl++] = ntse_i8_is_software(c) ? "vulkan-software" : "vulkan";
            if (strstr(ntse_i8_device(c), "integer-dot")) {
                ntse_i8_ctx *c2 = ntse_i8_open(NTSE_I8_LANE_VULKAN, f | NTSE_I8_F_NO_DOTEXT, threads, why, sizeof why);
                if (c2) { ctx[nl] = c2; ln[nl++] = ntse_i8_is_software(c2) ? "vulkan-plain-software" : "vulkan-plain"; }
            }
        } else printf("# vulkan unavailable: %s\n", why);
    }
    for (int l = 0; l < nl; l++) printf("# lane %s: %s\n", ln[l], ntse_i8_device(ctx[l]));
    printf("R\tshape\tM\tN\tK\tlane\tpath\tkernel_ms\ttotal_ms\tGOPS_kernel\tGOPS_total\texact_vs_cpu\n");
    for (int s = 0; s < ns; s++) {
        int M = small ? sm[s].M : big[s].M, N = small ? sm[s].N : big[s].N, K = small ? sm[s].K : big[s].K;
        const char *name = small ? sm[s].n : big[s].n;
        int8_t *A = malloc((size_t)M * K), *B = malloc((size_t)N * K);
        int64_t *Y0 = malloc((size_t)M * N * 8), *Y = malloc((size_t)M * N * 8);
        if (!A || !B || !Y0 || !Y) { fprintf(stderr, "out of memory\n"); return 1; }
        for (size_t i = 0; i < (size_t)M * K; i++) A[i] = r8();
        for (size_t i = 0; i < (size_t)N * K; i++) B[i] = r8();
        ntse_i8_gemm_ref(A, B, Y0, M, N, K, threads, 0, NULL);
        char h0[65];
        ntse_i8_sha256_hex(Y0, (size_t)M * N * 8, h0);
        double ops = 2.0 * M * N * (double)K;
        if (cpu_modes) {
            static const int md[4] = { 1, 3, 2, 0 };
            char seen[4][24];
            ntse_i8_ctx *cc = ntse_i8_open(NTSE_I8_LANE_CPU, 0, threads, NULL, 0);
            for (int q = 0; q < 4; q++) {
                ntse_i8_set_fast(md[q]);
                snprintf(seen[q], sizeof seen[q], "%s", ntse_i8_cpu_kernel());
                int dup = 0;
                for (int z = 0; z < q; z++) if (!strcmp(seen[z], seen[q])) dup = 1;
                if (dup) continue;
                double ks = 0, ts = 0;
                ntse_i8_bench(cc, A, B, Y, M, N, K, 3, &ks, &ts);
                char h[65];
                ntse_i8_sha256_hex(Y, (size_t)M * N * 8, h);
                printf("R\t%s\t%d\t%d\t%d\tcpu-t%d\t%s\t%.3f\t%.3f\t%.2f\t%.2f\t%s\n", name, M, N, K, threads,
                       ntse_i8_cpu_kernel(), ks * 1e3, ts * 1e3, ks > 0 ? ops / ks * 1e-9 : 0, ts > 0 ? ops / ts * 1e-9 : 0, strcmp(h, h0) ? "DIFFERS" : "yes");
            }
            ntse_i8_set_fast(-1);
            ntse_i8_close(cc);
        }
        for (int l = 0; l < nl; l++) {
            double ks = 0, ts = 0;
            int r = !strcmp(ln[l], "cpu") || strstr(ln[l], "software") ? 1 : reps;
            int rc = ntse_i8_bench(ctx[l], A, B, Y, M, N, K, r, &ks, &ts);
            if (rc) { printf("R\t%s\t%d\t%d\t%d\t%s\tERROR %d\n", name, M, N, K, ln[l], rc); continue; }
            char h[65];
            ntse_i8_sha256_hex(Y, (size_t)M * N * 8, h);
            printf("R\t%s\t%d\t%d\t%d\t%s\t%s\t%.3f\t%.3f\t%.2f\t%.2f\t%s\n", name, M, N, K, ln[l],
                   ntse_i8_path(ctx[l]), ks * 1e3, ts * 1e3, ks > 0 ? ops / ks * 1e-9 : 0, ts > 0 ? ops / ts * 1e-9 : 0,
                   strcmp(h, h0) ? "DIFFERS" : "yes");
            fflush(stdout);
        }
        printf("# %s result sha256 %s\n", name, h0);
        free(A); free(B); free(Y0); free(Y);
    }
    for (int l = 0; l < nl; l++) ntse_i8_close(ctx[l]);
    return 0;
}
