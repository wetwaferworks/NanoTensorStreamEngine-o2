/* i8_cuda.c - CUDA lane for exact int8 GEMM / GEMV (research, scratch).
 * Direction: JD. Implemented by Cortana; dp4a wrap measured by the
 * team on the RTX 3050 Ti.
 *
 * Same design as accel/src/accel_cuda.c (not modified): the CUDA
 * driver API and NVRTC are loaded at run time, so the build needs only
 * gcc and a machine without CUDA falls back cleanly. Kernels are
 * compiled for the device's own sm_XY (cubin), PTX fallback.
 * Requires dp4a: compute capability 6.1 or newer.
 * Single-threaded use per context; no locks anywhere.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "i8_internal.h"
#include "i8_kernels_cuda.h"

typedef int CUresult;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef int nvrtcResult;
typedef struct _nvrtcProgram *nvrtcProgram;

#define CU_OK 0
#define CU_ATTR_INTEGRATED 18
#define CU_ATTR_CC_MAJOR 75
#define CU_ATTR_CC_MINOR 76

typedef struct {
    CUresult (*cuInit)(unsigned);
    CUresult (*cuDeviceGetCount)(int *);
    CUresult (*cuDeviceGet)(CUdevice *, int);
    CUresult (*cuDeviceGetName)(char *, int, CUdevice);
    CUresult (*cuDeviceGetAttribute)(int *, int, CUdevice);
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
    CUresult (*cuDevicePrimaryCtxRelease)(CUdevice);
    CUresult (*cuCtxSetCurrent)(CUcontext);
    CUresult (*cuCtxSynchronize)(void);
    CUresult (*cuMemGetInfo)(size_t *, size_t *);
    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t);
    CUresult (*cuMemFree)(CUdeviceptr);
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
    CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
    CUresult (*cuModuleLoadData)(CUmodule *, const void *);
    CUresult (*cuModuleUnload)(CUmodule);
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned,
                               unsigned, unsigned, unsigned, unsigned,
                               CUstream, void **, void **);
    CUresult (*cuGetErrorString)(CUresult, const char **);
} cu_api;

typedef struct {
    nvrtcResult (*nvrtcCreateProgram)(nvrtcProgram *, const char *, const char *,
                                      int, const char *const *, const char *const *);
    nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram, int, const char *const *);
    nvrtcResult (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t *);
    nvrtcResult (*nvrtcGetProgramLog)(nvrtcProgram, char *);
    nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram, size_t *);
    nvrtcResult (*nvrtcGetPTX)(nvrtcProgram, char *);
    nvrtcResult (*nvrtcGetCUBINSize)(nvrtcProgram, size_t *);
    nvrtcResult (*nvrtcGetCUBIN)(nvrtcProgram, char *);
    nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram *);
} rtc_api;

typedef struct {
    void *lib_cu, *lib_rtc;
    cu_api cu;
    rtc_api rtc;
    CUdevice dev;
    CUcontext ctx;
    int retained;
    CUmodule mod;
    CUfunction f_gemv, f_tile, f_gemv4n;
} cu_be;

static int sym(void *lib, const char *n, void *slot, int need)
{
    void *p = i8_dl_sym(lib, n);
    if (!p) return need ? -1 : 0;
    memcpy(slot, &p, sizeof p);
    return 0;
}

static void *open_nvrtc(void)
{
    const char *env = getenv("NTSE_NVRTC_DLL");
    if (env && *env) return i8_dl_open(env);
#ifdef _WIN32
    static const char *names[] = { "nvrtc64_130_0.dll", "nvrtc64_120_0.dll",
                                   "nvrtc64_112_0.dll", "nvrtc64_111_0.dll" };
    const char *cp = getenv("CUDA_PATH");
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++) {
        void *h = NULL;
        if (cp && *cp) {
            char path[1024];
            snprintf(path, sizeof path, "%s\\bin\\%s", cp, names[i]);
            h = i8_dl_open(path);
            if (!h) {
                snprintf(path, sizeof path, "%s\\bin\\x64\\%s", cp, names[i]);
                h = i8_dl_open(path);
            }
        }
        if (!h) h = i8_dl_open(names[i]);
        if (h) return h;
    }
    return NULL;
#else
    static const char *names[] = { "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so" };
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++) {
        void *h = i8_dl_open(names[i]);
        if (h) return h;
    }
    return NULL;
#endif
}

static int load_rtc(rtc_api *r, void *lib)
{
    return sym(lib, "nvrtcCreateProgram", &r->nvrtcCreateProgram, 1) |
           sym(lib, "nvrtcCompileProgram", &r->nvrtcCompileProgram, 1) |
           sym(lib, "nvrtcGetProgramLogSize", &r->nvrtcGetProgramLogSize, 1) |
           sym(lib, "nvrtcGetProgramLog", &r->nvrtcGetProgramLog, 1) |
           sym(lib, "nvrtcGetPTXSize", &r->nvrtcGetPTXSize, 1) |
           sym(lib, "nvrtcGetPTX", &r->nvrtcGetPTX, 1) |
           sym(lib, "nvrtcGetCUBINSize", &r->nvrtcGetCUBINSize, 0) |
           sym(lib, "nvrtcGetCUBIN", &r->nvrtcGetCUBIN, 0) |
           sym(lib, "nvrtcDestroyProgram", &r->nvrtcDestroyProgram, 1);
}

/* Compile i8_cuda_src. arch_real: cubin for sm_XY, else PTX for
 * compute_XY. Exposed (non-static) so tests can compile-check the
 * kernel source on a machine with NVRTC but no GPU. */
char *i8_cuda_compile(void *rtc_lib, int major, int minor, int arch_real,
                      size_t *size, char *why, size_t wl)
{
    rtc_api r;
    memset(&r, 0, sizeof r);
    if (load_rtc(&r, rtc_lib) != 0) { snprintf(why, wl, "NVRTC symbols missing"); return NULL; }
    if (arch_real && (!r.nvrtcGetCUBINSize || !r.nvrtcGetCUBIN)) {
        snprintf(why, wl, "NVRTC has no cubin output");
        return NULL;
    }
    nvrtcProgram p = NULL;
    if (r.nvrtcCreateProgram(&p, i8_cuda_src, "ntse_i8.cu", 0, NULL, NULL) != 0) {
        snprintf(why, wl, "nvrtcCreateProgram failed");
        return NULL;
    }
    char arch[64];
    snprintf(arch, sizeof arch, "--gpu-architecture=%s_%d%d",
             arch_real ? "sm" : "compute", major, minor);
    /* --fmad=false matches the production accel flags (team hardware ledger, Dec 1).
     * These kernels do integer math only, so it cannot change a result. */
    const char *opts[] = { arch, "--std=c++11", "--fmad=false" };
    if (r.nvrtcCompileProgram(p, 3, opts) != 0) {
        size_t ls = 0;
        char log[400] = "";
        r.nvrtcGetProgramLogSize(p, &ls);
        if (ls > 1 && ls < (1u << 20)) {
            char *full = (char *)malloc(ls);
            if (full && r.nvrtcGetProgramLog(p, full) == 0) snprintf(log, sizeof log, "%s", full);
            free(full);
        }
        snprintf(why, wl, "NVRTC compile (%s) failed: %.300s", arch + 19, log);
        r.nvrtcDestroyProgram(&p);
        return NULL;
    }
    size_t sz = 0;
    char *img = NULL;
    nvrtcResult g = arch_real ? r.nvrtcGetCUBINSize(p, &sz) : r.nvrtcGetPTXSize(p, &sz);
    if (g == 0 && sz && (img = (char *)malloc(sz)))
        g = arch_real ? r.nvrtcGetCUBIN(p, img) : r.nvrtcGetPTX(p, img);
    r.nvrtcDestroyProgram(&p);
    if (g != 0 || !img) { free(img); snprintf(why, wl, "NVRTC output failed"); return NULL; }
    if (size) *size = sz;
    return img;
}

static void cu_destroy(void *vb)
{
    cu_be *b = (cu_be *)vb;
    if (!b) return;
    if (b->ctx) b->cu.cuCtxSetCurrent(b->ctx);
    if (b->mod) b->cu.cuModuleUnload(b->mod);
    if (b->retained) b->cu.cuDevicePrimaryCtxRelease(b->dev);
    i8_dl_close(b->lib_rtc);
    i8_dl_close(b->lib_cu);
    free(b);
}

static int cu_gemm(void *vb, const int8_t *A, const int8_t *B, int64_t *Y,
                   int M, int N, int64_t K, int64_t chunk, int block,
                   int reps, double *kernel_s, const char **path)
{
    cu_be *b = (cu_be *)vb;
    if (b->cu.cuCtxSetCurrent(b->ctx) != CU_OK) return NTSE_I8_E_DEVICE;
    /* rows padded to a multiple of 16 bytes (4 words) for int4 loads */
    int64_t K4 = ((K + 15) / 16) * 4;
    if (K4 > 0x7fffffff || chunk / 4 > 0x7fffffff) return NTSE_I8_E_NODEV;
    int k4 = (int)K4, chunk4 = (int)(chunk / 4);
    int k16 = k4 / 4, chunk16 = (int)(chunk / 16);
    int tile_chunks = chunk4 / 16;
    /* tiled kernel for real GEMMs; gemv kernels for skinny problems and
     * when a chunk is shorter than one 16-word tile */
    int use_tile = N >= 16 && M >= 16 && tile_chunks >= 1;
    /* x8-col GEMV pays off only when a row of A is reused: measured on
     * the RTX 3050 Ti (Dec 1), N = 1 runs ~20% faster on the baseline
     * kernel, N = 8 ~4.8x faster on x8-col. So N = 1 keeps the baseline. */
    int use_v4 = !use_tile && N >= I8_V4_MIN_N && chunk16 >= 1 && ntse_i8_fast_enabled();
    if (!use_tile && !use_v4 && N > 65535) return NTSE_I8_E_NODEV;
    if (M > 0x7fffffff / 2) return NTSE_I8_E_NODEV;
    size_t sa = (size_t)M * K4 * 4, sb = (size_t)N * K4 * 4, sy = (size_t)M * N * 8;
    size_t fr = 0, to = 0;
    if (b->cu.cuMemGetInfo(&fr, &to) != CU_OK) return NTSE_I8_E_DEVICE;
    if (sa + sb + sy + ((size_t)256 << 20) > fr) return NTSE_I8_E_MEM;
    int32_t *pa = i8_pack_words(A, M, K, K4), *pb = i8_pack_words(B, N, K, K4);
    CUdeviceptr da = 0, db = 0, dy = 0;
    int rc = NTSE_I8_E_DEVICE;
    if (!pa || !pb) { rc = NTSE_I8_E_MEM; goto done; }
    if (b->cu.cuMemAlloc(&da, sa ? sa : 4) || b->cu.cuMemAlloc(&db, sb ? sb : 4) ||
        b->cu.cuMemAlloc(&dy, sy)) { rc = NTSE_I8_E_MEM; goto done; }
    if (sa && b->cu.cuMemcpyHtoD(da, pa, sa)) goto done;
    if (sb && b->cu.cuMemcpyHtoD(db, pb, sb)) goto done;
    {
        double t0 = 0;
        for (int r = 0; r < reps; r++) {
            if (r == 0 || r == 1) { b->cu.cuCtxSynchronize(); t0 = ntse_i8_now_s(); }
            CUresult e;
            unsigned gx, gy;
            if (use_tile) { gx = (unsigned)((N + 63) / 64); gy = (unsigned)((M + 63) / 64); }
            else if (use_v4) { gx = (unsigned)M; gy = (unsigned)((N + 7) / 8); }
            else { gx = (unsigned)M; gy = (unsigned)N; }
            if (gx > 65535u || gy > 65535u) { rc = NTSE_I8_E_NODEV; goto done; }
            if (use_tile) {
                void *args[] = { &da, &db, &dy, &M, &N, &k4, &tile_chunks };
                e = b->cu.cuLaunchKernel(b->f_tile, gx, gy, 1, 256, 1, 1,
                                         0, NULL, args, NULL);
            } else if (use_v4) {
                unsigned t = block > 0 ? (unsigned)block : 128;
                if (t < 32) t = 32;
                if (t > 1024) t = 1024;
                t &= ~31u;
                void *args[] = { &da, &db, &dy, &M, &N, &k16, &chunk16 };
                e = b->cu.cuLaunchKernel(b->f_gemv4n, gx, gy, 1,
                                         t, 1, 1, 0, NULL, args, NULL);
            } else {
                unsigned t = block > 0 ? (unsigned)block : 256;
                if (t < 32) t = 32;
                if (t > 1024) t = 1024;
                t &= ~31u;
                void *args[] = { &da, &db, &dy, &M, &N, &k4, &chunk4 };
                e = b->cu.cuLaunchKernel(b->f_gemv, gx, gy, 1,
                                         t, 1, 1, 0, NULL, args, NULL);
            }
            if (e != CU_OK) goto done;
        }
        if (b->cu.cuCtxSynchronize() != CU_OK) goto done;
        if (kernel_s) *kernel_s = (ntse_i8_now_s() - t0) / (reps > 1 ? reps - 1 : 1);
    }
    if (b->cu.cuMemcpyDtoH(Y, dy, sy)) goto done;
    *path = use_tile ? "cuda dp4a tile 64x64" : use_v4 ? "cuda dp4a gemv int4 x8-col" : "cuda dp4a gemv (baseline)";
    rc = NTSE_I8_OK;
done:
    if (da) b->cu.cuMemFree(da);
    if (db) b->cu.cuMemFree(db);
    if (dy) b->cu.cuMemFree(dy);
    free(pa);
    free(pb);
    return rc;
}

static const i8_ops cu_ops = { cu_gemm, cu_destroy };

void *i8_cuda_open(const i8_ops **ops, char *name, size_t nl, char *why, size_t wl)
{
    cu_be *b = (cu_be *)calloc(1, sizeof *b);
    if (!b) return NULL;
#ifdef _WIN32
    b->lib_cu = i8_dl_open("nvcuda.dll");
#else
    b->lib_cu = i8_dl_open("libcuda.so.1");
#endif
    if (!b->lib_cu) { snprintf(why, wl, "CUDA driver library not found"); goto fail; }
    void *L = b->lib_cu;
    if (sym(L, "cuInit", &b->cu.cuInit, 1) | sym(L, "cuDeviceGetCount", &b->cu.cuDeviceGetCount, 1) |
        sym(L, "cuDeviceGet", &b->cu.cuDeviceGet, 1) | sym(L, "cuDeviceGetName", &b->cu.cuDeviceGetName, 1) |
        sym(L, "cuDeviceGetAttribute", &b->cu.cuDeviceGetAttribute, 1) |
        sym(L, "cuDevicePrimaryCtxRetain", &b->cu.cuDevicePrimaryCtxRetain, 1) |
        sym(L, "cuDevicePrimaryCtxRelease_v2", &b->cu.cuDevicePrimaryCtxRelease, 1) |
        sym(L, "cuCtxSetCurrent", &b->cu.cuCtxSetCurrent, 1) |
        sym(L, "cuCtxSynchronize", &b->cu.cuCtxSynchronize, 1) |
        sym(L, "cuMemGetInfo_v2", &b->cu.cuMemGetInfo, 1) | sym(L, "cuMemAlloc_v2", &b->cu.cuMemAlloc, 1) |
        sym(L, "cuMemFree_v2", &b->cu.cuMemFree, 1) | sym(L, "cuMemcpyHtoD_v2", &b->cu.cuMemcpyHtoD, 1) |
        sym(L, "cuMemcpyDtoH_v2", &b->cu.cuMemcpyDtoH, 1) |
        sym(L, "cuModuleLoadData", &b->cu.cuModuleLoadData, 1) |
        sym(L, "cuModuleUnload", &b->cu.cuModuleUnload, 1) |
        sym(L, "cuModuleGetFunction", &b->cu.cuModuleGetFunction, 1) |
        sym(L, "cuLaunchKernel", &b->cu.cuLaunchKernel, 1) |
        sym(L, "cuGetErrorString", &b->cu.cuGetErrorString, 0)) {
        snprintf(why, wl, "CUDA driver is missing an entry point");
        goto fail;
    }
    int n = 0;
    if (b->cu.cuInit(0) != CU_OK || b->cu.cuDeviceGetCount(&n) != CU_OK || n < 1) {
        snprintf(why, wl, "no CUDA device");
        goto fail;
    }
    int found = 0, mj = 0, mn = 0;
    for (int i = 0; i < n && !found; i++) {
        if (b->cu.cuDeviceGet(&b->dev, i) != CU_OK) continue;
        b->cu.cuDeviceGetAttribute(&mj, CU_ATTR_CC_MAJOR, b->dev);
        b->cu.cuDeviceGetAttribute(&mn, CU_ATTR_CC_MINOR, b->dev);
        if (mj * 10 + mn >= 61) found = 1; /* dp4a needs sm_61+ */
    }
    if (!found) { snprintf(why, wl, "no CUDA device with dp4a (sm_61+)"); goto fail; }
    b->lib_rtc = open_nvrtc();
    if (!b->lib_rtc) { snprintf(why, wl, "NVRTC library not found (set NTSE_NVRTC_DLL or CUDA_PATH)"); goto fail; }
    if (b->cu.cuDevicePrimaryCtxRetain(&b->ctx, b->dev) != CU_OK) { snprintf(why, wl, "context retain failed"); goto fail; }
    b->retained = 1;
    if (b->cu.cuCtxSetCurrent(b->ctx) != CU_OK) { snprintf(why, wl, "cuCtxSetCurrent failed"); goto fail; }
    char r1[400] = "";
    size_t sz = 0;
    char *img = i8_cuda_compile(b->lib_rtc, mj, mn, 1, &sz, r1, sizeof r1);
    if (!img || b->cu.cuModuleLoadData(&b->mod, img) != CU_OK) {
        free(img);
        b->mod = NULL;
        img = i8_cuda_compile(b->lib_rtc, mj, mn, 0, &sz, r1, sizeof r1);
        if (!img || b->cu.cuModuleLoadData(&b->mod, img) != CU_OK) {
            free(img);
            b->mod = NULL;
            snprintf(why, wl, "kernel build failed: %.200s", r1);
            goto fail;
        }
    }
    free(img);
    if (b->cu.cuModuleGetFunction(&b->f_gemv, b->mod, "i8_gemv") != CU_OK ||
        b->cu.cuModuleGetFunction(&b->f_tile, b->mod, "i8_gemm_tile") != CU_OK ||
        b->cu.cuModuleGetFunction(&b->f_gemv4n, b->mod, "i8_gemv4n") != CU_OK) {
        snprintf(why, wl, "kernel lookup failed");
        goto fail;
    }
    char dn[200] = "";
    b->cu.cuDeviceGetName(dn, (int)sizeof dn, b->dev);
    snprintf(name, nl, "CUDA %s (sm_%d%d)", dn, mj, mn);
    *ops = &cu_ops;
    return b;
fail:
    cu_destroy(b);
    return NULL;
}
