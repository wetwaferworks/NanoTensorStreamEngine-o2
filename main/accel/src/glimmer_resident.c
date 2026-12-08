/* glimmer_resident.c - see glimmer_resident.h. */
#include "glimmer_resident.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
static void *gr_dl(const char *n) { return (void *)LoadLibraryA(n); }
static void *gr_sym(void *l, const char *n) { return l ? (void *)GetProcAddress((HMODULE)l, n) : NULL; }
#else
#include <dlfcn.h>
static void *gr_dl(const char *n) { return dlopen(n, RTLD_NOW); }
static void *gr_sym(void *l, const char *n) { return l ? dlsym(l, n) : NULL; }
#endif

typedef int CUresult;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct _nvrtcProgram *nvrtcProgram;

/* The kernel. One row is 8 consecutive threads; thread j of a row owns
 * elements k+j of every 8-wide step, exactly as AVX2 lane j does in
 * uf_dot_avx2 (and part[j] in uf_dot_c). */
static const char *gr_body =
"extern \"C\" __global__ void K_NAME(const unsigned char *codes, const float *sc, int rows, int cols,\n"
"                                   const float *X, int nv, float *Y) {\n"
"    int tid = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    int r = tid >> 3, j = tid & 7, NG = cols >> 7;\n"
"    int live = r < rows;\n"
"    const unsigned char *row = codes + (size_t)(live ? r : 0) * cols;\n"
"    const float *s = sc + (size_t)(live ? r : 0) * NG;\n"
"    for (int v = 0; v < nv; v++) {\n"
"        const float *x = X + (size_t)v * cols;\n"
"        float acc = 0.0f;\n"
"        if (live) {\n"
"            for (int g = 0; g < NG; g++) {\n"
"                const unsigned char *qq = row + (size_t)g * 128; const float *xx = x + (size_t)g * 128;\n"
"                float part = 0.0f;\n"
"                for (int k = 0; k < 128; k += 8) part = STEP((float)((int)qq[k + j] - 128), xx[k + j], part);\n"
"                acc = __fmaf_rn(s[g], part, acc);\n"
"            }\n"
"        }\n"
"        float a0 = __shfl_sync(0xffffffffu, acc, 0, 8), a1 = __shfl_sync(0xffffffffu, acc, 1, 8);\n"
"        float a2 = __shfl_sync(0xffffffffu, acc, 2, 8), a3 = __shfl_sync(0xffffffffu, acc, 3, 8);\n"
"        float a4 = __shfl_sync(0xffffffffu, acc, 4, 8), a5 = __shfl_sync(0xffffffffu, acc, 5, 8);\n"
"        float a6 = __shfl_sync(0xffffffffu, acc, 6, 8), a7 = __shfl_sync(0xffffffffu, acc, 7, 8);\n"
"        if (live && j == 0)\n"
"            Y[(size_t)v * rows + r] = __fadd_rn(__fadd_rn(__fadd_rn(a0, a4), __fadd_rn(a2, a6)),\n"
"                                                __fadd_rn(__fadd_rn(a1, a5), __fadd_rn(a3, a7)));\n"
"    }\n"
"}\n";

/* The kernel above is compiled twice into one module, from this one text:
 *   k_u8dot   : STEP = one fused multiply-add (the engine's default sequence, uf_dot's)
 *   k_u8dot_t : STEP = part + (x * level), the product rounded on its own and then added (DTC Lane 1,
 *               u8_dtc_free.h / DTC-LANE1-SEQUENCE.md). The only difference is that one line. */
static const char *gr_head_a = "#define K_NAME k_u8dot\n#define STEP(q, x, p) __fmaf_rn(q, x, p)\n";
static const char *gr_head_b = "\n#undef K_NAME\n#undef STEP\n#define K_NAME k_u8dot_t\n#define STEP(q, x, p) __fadd_rn(p, __fmul_rn(x, q))\n";

#define GR_MAXM 160
typedef struct { CUdeviceptr codes, sc; int rows, cols; } gr_mat;
struct gr_ctx {
    void *lcu, *lrtc;
    CUresult (*cuInit)(unsigned);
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
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                               void *, void **, void **);
    int (*nvrtcCreateProgram)(nvrtcProgram *, const char *, const char *, int, const char *const *, const char *const *);
    int (*nvrtcCompileProgram)(nvrtcProgram, int, const char *const *);
    int (*nvrtcGetCUBINSize)(nvrtcProgram, size_t *);
    int (*nvrtcGetCUBIN)(nvrtcProgram, char *);
    int (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t *);
    int (*nvrtcGetProgramLog)(nvrtcProgram, char *);
    int (*nvrtcDestroyProgram)(nvrtcProgram *);
    CUdevice dev; CUcontext ctx; CUmodule mod; CUfunction fn, fn_t; int dtc;
    char name[128];
    gr_mat m[GR_MAXM]; int nm;
    CUdeviceptr X, Y; size_t xcap, ycap;
    float *hy; size_t hycap;
};

#define GR_LOAD(lib, f) do { void *p_ = gr_sym(lib, #f); if (!p_) { snprintf(why, wl, "missing %s", #f); goto fail; } memcpy(&g->f, &p_, sizeof p_); } while (0)
#define GR_LOADN(lib, f, n) do { void *p_ = gr_sym(lib, n); if (!p_) { snprintf(why, wl, "missing %s", n); goto fail; } memcpy(&g->f, &p_, sizeof p_); } while (0)

static void *gr_open_nvrtc(void) {
    const char *env = getenv("NTSE_NVRTC_DLL");
    if (env && *env) return gr_dl(env);
#ifdef _WIN32
    static const char *names[] = { "nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_112_0.dll" };
    const char *cp = getenv("CUDA_PATH");
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++) {
        char path[1024]; void *h = NULL;
        if (cp && *cp) {
            snprintf(path, sizeof path, "%s\\bin\\x64\\%s", cp, names[i]); h = gr_dl(path);
            if (!h) { snprintf(path, sizeof path, "%s\\bin\\%s", cp, names[i]); h = gr_dl(path); }
        }
        if (!h) h = gr_dl(names[i]);
        if (h) return h;
    }
    return NULL;
#else
    void *h = gr_dl("libnvrtc.so.13"); if (!h) h = gr_dl("libnvrtc.so.12"); if (!h) h = gr_dl("libnvrtc.so");
    return h;
#endif
}

int gr_open(gr_ctx **out, char *why, size_t wl) {
    *out = NULL;
    gr_ctx *g = (gr_ctx *)calloc(1, sizeof *g);
    if (!g) { snprintf(why, wl, "out of memory"); return -1; }
#ifdef _WIN32
    g->lcu = gr_dl("nvcuda.dll");
#else
    g->lcu = gr_dl("libcuda.so.1");
#endif
    if (!g->lcu) { snprintf(why, wl, "no CUDA driver"); goto fail; }
    GR_LOAD(g->lcu, cuInit); GR_LOAD(g->lcu, cuDeviceGet); GR_LOAD(g->lcu, cuDeviceGetName);
    GR_LOAD(g->lcu, cuDeviceGetAttribute); GR_LOAD(g->lcu, cuDevicePrimaryCtxRetain);
    GR_LOADN(g->lcu, cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2"); GR_LOAD(g->lcu, cuCtxSetCurrent);
    GR_LOAD(g->lcu, cuCtxSynchronize); GR_LOADN(g->lcu, cuMemGetInfo, "cuMemGetInfo_v2");
    GR_LOADN(g->lcu, cuMemAlloc, "cuMemAlloc_v2"); GR_LOADN(g->lcu, cuMemFree, "cuMemFree_v2");
    GR_LOADN(g->lcu, cuMemcpyHtoD, "cuMemcpyHtoD_v2"); GR_LOADN(g->lcu, cuMemcpyDtoH, "cuMemcpyDtoH_v2");
    GR_LOAD(g->lcu, cuModuleLoadData); GR_LOAD(g->lcu, cuModuleGetFunction); GR_LOAD(g->lcu, cuLaunchKernel);
    g->lrtc = gr_open_nvrtc();
    if (!g->lrtc) { snprintf(why, wl, "no NVRTC (set CUDA_PATH or NTSE_NVRTC_DLL)"); goto fail; }
    GR_LOAD(g->lrtc, nvrtcCreateProgram); GR_LOAD(g->lrtc, nvrtcCompileProgram); GR_LOAD(g->lrtc, nvrtcGetCUBINSize);
    GR_LOAD(g->lrtc, nvrtcGetCUBIN); GR_LOAD(g->lrtc, nvrtcGetProgramLogSize); GR_LOAD(g->lrtc, nvrtcGetProgramLog);
    GR_LOAD(g->lrtc, nvrtcDestroyProgram);
    if (g->cuInit(0) || g->cuDeviceGet(&g->dev, 0)) { snprintf(why, wl, "no CUDA device"); goto fail; }
    g->cuDeviceGetName(g->name, sizeof g->name, g->dev);
    int maj = 0, mnr = 0;
    g->cuDeviceGetAttribute(&maj, 75, g->dev); g->cuDeviceGetAttribute(&mnr, 76, g->dev);
    if (g->cuDevicePrimaryCtxRetain(&g->ctx, g->dev) || g->cuCtxSetCurrent(g->ctx)) { snprintf(why, wl, "no CUDA context"); goto fail; }
    nvrtcProgram p = NULL;
    size_t bl = strlen(gr_body), al = strlen(gr_head_a), cl = strlen(gr_head_b);
    char *full_src = (char *)malloc(al + bl + cl + bl + 1);
    if (!full_src) { snprintf(why, wl, "out of memory"); goto fail; }
    memcpy(full_src, gr_head_a, al); memcpy(full_src + al, gr_body, bl); memcpy(full_src + al + bl, gr_head_b, cl); memcpy(full_src + al + bl + cl, gr_body, bl); full_src[al + bl + cl + bl] = 0;
    int cr = g->nvrtcCreateProgram(&p, full_src, "glimmer_resident.cu", 0, NULL, NULL); free(full_src);
    if (cr) { snprintf(why, wl, "nvrtcCreateProgram failed"); goto fail; }
    char arch[64]; snprintf(arch, sizeof arch, "--gpu-architecture=sm_%d%d", maj, mnr);
    const char *opts[] = { arch, "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true" };
    if (g->nvrtcCompileProgram(p, 5, opts)) {
        size_t ls = 0; char log[400] = "";
        g->nvrtcGetProgramLogSize(p, &ls);
        if (ls > 1 && ls < (1u << 20)) { char *full = (char *)malloc(ls); if (full && !g->nvrtcGetProgramLog(p, full)) snprintf(log, sizeof log, "%s", full); free(full); }
        snprintf(why, wl, "NVRTC compile failed: %.300s", log); g->nvrtcDestroyProgram(&p); goto fail;
    }
    size_t sz = 0; char *img = NULL;
    if (g->nvrtcGetCUBINSize(p, &sz) || !sz || !(img = (char *)malloc(sz)) || g->nvrtcGetCUBIN(p, img)) {
        free(img); g->nvrtcDestroyProgram(&p); snprintf(why, wl, "NVRTC gave no cubin"); goto fail;
    }
    g->nvrtcDestroyProgram(&p);
    CUresult r = g->cuModuleLoadData(&g->mod, img); free(img);
    if (r || g->cuModuleGetFunction(&g->fn, g->mod, "k_u8dot") || g->cuModuleGetFunction(&g->fn_t, g->mod, "k_u8dot_t")) { snprintf(why, wl, "cubin load failed (%d)", r); goto fail; }
    *out = g;
    return 0;
fail:
    gr_close(g);
    return -1;
}

void gr_close(gr_ctx *g) {
    if (!g) return;
    if (g->ctx && g->cuCtxSetCurrent) {
        g->cuCtxSetCurrent(g->ctx);
        for (int i = 0; i < g->nm; i++) { g->cuMemFree(g->m[i].codes); g->cuMemFree(g->m[i].sc); }
        if (g->X) g->cuMemFree(g->X);
        if (g->Y) g->cuMemFree(g->Y);
        g->cuDevicePrimaryCtxRelease(g->dev);
    }
    free(g->hy);
    free(g);
}
const char *gr_device(const gr_ctx *g) { return g ? g->name : "none"; }
size_t gr_free_bytes(gr_ctx *g) { size_t f = 0, t = 0; if (!g || g->cuMemGetInfo(&f, &t)) return 0; return f; }
size_t gr_bytes(const gr_ctx *g, int h) {
    if (!g || h < 0 || h >= g->nm) return 0;
    return (size_t)g->m[h].rows * g->m[h].cols + (size_t)g->m[h].rows * (g->m[h].cols / 128) * 4;
}

int gr_alloc(gr_ctx *g, int rows, int cols) {
    if (!g || g->nm >= GR_MAXM || rows <= 0 || cols <= 0 || cols % 128) return -1;
    gr_mat *M = &g->m[g->nm];
    size_t cb = (size_t)rows * cols, sb = (size_t)rows * (cols / 128) * 4;
    if (g->cuMemAlloc(&M->codes, cb)) return -1;
    if (g->cuMemAlloc(&M->sc, sb)) { g->cuMemFree(M->codes); return -1; }
    M->rows = rows; M->cols = cols;
    return g->nm++;
}
int gr_upload(gr_ctx *g, int h, int r0, int n, const uint8_t *codes, const float *scales) {
    if (!g || h < 0 || h >= g->nm || r0 < 0 || n < 0 || n > g->m[h].rows - r0) return -1;
    gr_mat *M = &g->m[h];
    size_t ng = (size_t)(M->cols / 128);
    if (g->cuMemcpyHtoD(M->codes + (size_t)r0 * M->cols, codes, (size_t)n * M->cols)) return -1;
    if (g->cuMemcpyHtoD(M->sc + (size_t)r0 * ng * 4, scales, (size_t)n * ng * 4)) return -1;
    return 0;
}
static int gr_grow(gr_ctx *g, CUdeviceptr *p, size_t *cap, size_t need) {
    if (*cap >= need) return 0;
    if (*p) g->cuMemFree(*p);
    *p = 0; *cap = 0;
    if (g->cuMemAlloc(p, need)) { *p = 0; return -1; }
    *cap = need; return 0;
}
int gr_set_dtc(gr_ctx *g, int on) {
    if (!g || (on != 0 && on != 1)) return -1;
    g->dtc = on; return 0;
}

int gr_gemv(gr_ctx *g, int h, const float *const *xs, int nv, float *const *ys) {
    if (!g || h < 0 || h >= g->nm || nv < 0) return -1;
    gr_mat *M = &g->m[h];
    for (int v0 = 0; v0 < nv; v0 += GR_MAXV) {
        int n = nv - v0 < GR_MAXV ? nv - v0 : GR_MAXV;
        size_t xb = (size_t)n * M->cols * 4, yb = (size_t)n * M->rows * 4;
        if (gr_grow(g, &g->X, &g->xcap, xb) || gr_grow(g, &g->Y, &g->ycap, yb)) return -1;
        if (g->hycap < yb) { free(g->hy); g->hy = (float *)malloc(yb); g->hycap = g->hy ? yb : 0; if (!g->hy) return -1; }
        for (int v = 0; v < n; v++)
            if (g->cuMemcpyHtoD(g->X + (size_t)v * M->cols * 4, xs[v0 + v], (size_t)M->cols * 4)) return -1;
        int rows = M->rows, cols = M->cols;
        void *args[] = { &M->codes, &M->sc, &rows, &cols, &g->X, &n, &g->Y };
        unsigned threads = 256, blocks = (unsigned)(((size_t)rows * 8 + threads - 1) / threads);
        if (g->cuLaunchKernel(g->dtc ? g->fn_t : g->fn, blocks, 1, 1, threads, 1, 1, 0, NULL, args, NULL)) return -1;
        if (g->cuCtxSynchronize()) return -1;
        if (g->cuMemcpyDtoH(g->hy, g->Y, yb)) return -1;
        for (int v = 0; v < n; v++) memcpy(ys[v0 + v], g->hy + (size_t)v * rows, (size_t)rows * 4);
    }
    return 0;
}
