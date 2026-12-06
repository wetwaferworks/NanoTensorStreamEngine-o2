/* test_sn_cuda_close.c - GPU-only: sn_cuda_close releases the primary context and unloads NVRTC.
 *
 * Found in Archie's round 7 review (sn_cuda.c: full-path NVRTC loads and context release). The test opens
 * the CUDA lane, closes it, then checks from outside the lane that (1) the device's primary context is no
 * longer active and (2) no NVRTC module is still mapped in the process. It repeats open/close three times.
 * The driver library (nvcuda / libcuda) is reported but not required to unload, because the driver may
 * keep itself resident. Opening the lane at all also exercises the full-path NVRTC load when CUDA_PATH or
 * SN_NVRTC names one.
 *
 * With no NVIDIA driver, device, context or NVRTC it prints one SKIP line and exits 0, so CPU-only builds
 * and CI pass cleanly. Run it only with a GPU go (Master Chief's queue).
 *   test_sn_cuda_close [budget_mb]      (default 64)
 * Pure C99, no locks. */
#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/sn_cuda.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
typedef HMODULE lib_t;
static lib_t lib_open(const char *n) { return LoadLibraryA(n); }
static void *lib_sym(lib_t h, const char *n) { return (void *)GetProcAddress(h, n); }
static void lib_close(lib_t h) { if (h) FreeLibrary(h); }
static const char *DRV = "nvcuda.dll";
static int drv_resident(void) { return GetModuleHandleA("nvcuda.dll") != NULL; }
static int nvrtc_mapped(char *name, size_t len)   /* any nvrtc64_* module still loaded */
{
    HMODULE mods[1024]; DWORD need = 0;
    if (!EnumProcessModules(GetCurrentProcess(), mods, sizeof mods, &need)) return 0;
    for (DWORD i = 0; i < need / sizeof(HMODULE) && i < 1024; i++) {
        char b[MAX_PATH];
        if (GetModuleBaseNameA(GetCurrentProcess(), mods[i], b, sizeof b) && (b[0] | 32) == 'n' && (b[1] | 32) == 'v'
            && (b[2] | 32) == 'r' && (b[3] | 32) == 't' && (b[4] | 32) == 'c') {
            snprintf(name, len, "%s", b); return 1;
        }
    }
    return 0;
}
#else
#include <dlfcn.h>
#include <link.h>
typedef void *lib_t;
static lib_t lib_open(const char *n) { return dlopen(n, RTLD_NOW); }
static void *lib_sym(lib_t h, const char *n) { return dlsym(h, n); }
static void lib_close(lib_t h) { if (h) dlclose(h); }
static const char *DRV = "libcuda.so.1";
static int drv_resident(void) { void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD); if (h) { dlclose(h); return 1; } return 0; }
typedef struct { char *name; size_t len; int found; } scan_t;
static int scan_cb(struct dl_phdr_info *info, size_t sz, void *u)
{
    (void)sz; scan_t *s = (scan_t *)u;
    if (info->dlpi_name && strstr(info->dlpi_name, "libnvrtc")) { snprintf(s->name, s->len, "%s", info->dlpi_name); s->found = 1; return 1; }
    return 0;
}
static int nvrtc_mapped(char *name, size_t len) { scan_t s = { name, len, 0 }; dl_iterate_phdr(scan_cb, &s); return s.found; }
#endif

typedef int CUres;
static int passes, fails;
#define CHECK(c, ...) do { if (c) { passes++; printf("PASS "); } else { fails++; printf("FAIL "); } printf(__VA_ARGS__); printf("\n"); } while (0)

/* Is device 0's primary context active? 1 yes, 0 no, -1 cannot tell. Loads the driver on its own and drops it again. */
static int primary_active(void)
{
    lib_t h = lib_open(DRV); if (!h) return -1;
    CUres (*cuInit)(unsigned) = (CUres (*)(unsigned))lib_sym(h, "cuInit");
    CUres (*cuDeviceGet)(int *, int) = (CUres (*)(int *, int))lib_sym(h, "cuDeviceGet");
    CUres (*getState)(int, unsigned *, int *) = (CUres (*)(int, unsigned *, int *))lib_sym(h, "cuDevicePrimaryCtxGetState");
    int dev = 0, active = -1; unsigned flags = 0;
    if (cuInit && cuDeviceGet && getState && cuInit(0) == 0 && cuDeviceGet(&dev, 0) == 0 && getState(dev, &flags, &active) == 0) {}
    else active = -1;
    lib_close(h);
    return active;
}

int main(int argc, char **argv)
{
    long long budget = (argc > 1 ? atoll(argv[1]) : 64) << 20;
    char why[400] = "";
    sn_cuda *c = sn_cuda_open(budget, 0, why, sizeof why);
    if (!c) { printf("SKIP no CUDA lane on this machine: %s\n", why[0] ? why : "sn_cuda_open returned NULL"); return 0; }
    printf("GPU %s\n", sn_cuda_name(c));
    CHECK(1, "lane opened, NVRTC loaded%s", (getenv("SN_NVRTC") || getenv("CUDA_PATH")) ? " (full path from SN_NVRTC / CUDA_PATH available)" : "");
    for (int round = 1; round <= 3; round++) {
        if (round > 1) {
            c = sn_cuda_open(budget, 0, why, sizeof why);
            CHECK(c != NULL, "round %d: lane reopens after close%s%s", round, c ? "" : ": ", c ? "" : why);
            if (!c) break;
        }
        sn_cuda_close(c); c = NULL;
        char nm[512] = "";
        int mapped = nvrtc_mapped(nm, sizeof nm);
        CHECK(!mapped, "round %d: NVRTC unloaded after sn_cuda_close%s%s", round, mapped ? ", still mapped: " : "", nm);
        printf("NOTE round %d: driver %s %s after close\n", round, DRV, drv_resident() ? "still resident (allowed)" : "unloaded");
        int act = primary_active();
        if (act < 0) printf("NOTE round %d: could not read the primary context state (cuDevicePrimaryCtxGetState)\n", round);
        else CHECK(act == 0, "round %d: primary context released (active=%d)", round, act);
    }
    printf("%d PASS / %d FAIL\n", passes, fails);
    return fails ? 1 : 0;
}
