/* test_i8_cudasrc.c - compile-check the CUDA int8 kernels with NVRTC on
 * a machine that may have no GPU (cubin for sm_61 and sm_86, PTX for
 * compute_61). Skips (exit 0, "SKIP") when NVRTC is absent. Cortana. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/i8_internal.h"

char *i8_cuda_compile(void *rtc_lib, int major, int minor, int arch_real,
                      size_t *size, char *why, size_t wl);

int main(void)
{
    const char *p = getenv("NTSE_NVRTC_DLL");
    void *lib = p && *p ? i8_dl_open(p) : NULL;
#ifdef _WIN32
    if (!lib && getenv("CUDA_PATH")) {
        static const char *nm[] = { "nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_112_0.dll", "nvrtc64_111_0.dll" };
        for (int i = 0; i < 4 && !lib; i++) {
            char path[1024];
            snprintf(path, sizeof path, "%s\\bin\\x64\\%s", getenv("CUDA_PATH"), nm[i]);
            lib = i8_dl_open(path);
            if (!lib) { snprintf(path, sizeof path, "%s\\bin\\%s", getenv("CUDA_PATH"), nm[i]); lib = i8_dl_open(path); }
        }
    }
#else
    if (!lib) lib = i8_dl_open("libnvrtc.so.12");
#endif
    if (!lib) { printf("SKIP: NVRTC not found (set NTSE_NVRTC_DLL)\n"); return 0; }
    int fails = 0;
    struct { int mj, mn, real; } t[] = { {6,1,1}, {7,5,1}, {8,6,1}, {8,9,1}, {6,1,0}, {8,6,0} };
    for (size_t i = 0; i < sizeof t / sizeof t[0]; i++) {
        char why[600] = "";
        size_t sz = 0;
        char *img = i8_cuda_compile(lib, t[i].mj, t[i].mn, t[i].real, &sz, why, sizeof why);
        if (!img && strstr(why, "invalid value for --gpu-architecture")) {
            /* newer NVRTC (CUDA 13+) dropped this target; not an issue
             * with the kernels, the lane compiles for the device's own SM */
            printf("SKIP %s_%d%d: this NVRTC does not support the target\n", t[i].real ? "sm" : "compute", t[i].mj, t[i].mn);
            continue;
        }
        int dp4a = 0;
        if (img && !t[i].real) dp4a = strstr(img, "dp4a.s32.s32") != NULL;
        printf("%s %s_%d%d: %s, %zu bytes%s\n", img ? "PASS" : "FAIL", t[i].real ? "sm" : "compute",
               t[i].mj, t[i].mn, img ? "compiled" : why, sz, t[i].real ? "" : (dp4a ? ", PTX uses dp4a.s32.s32" : ", PTX has NO dp4a"));
        if (!img || (!t[i].real && !dp4a)) fails++;
        free(img);
    }
    printf("%s\n", fails ? "FAILED" : "all NVRTC builds PASS");
    i8_dl_close(lib);
    return fails != 0;
}
