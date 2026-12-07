/* glimmer_stream.c - see glimmer_stream.h. */
#define _FILE_OFFSET_BITS 64
#include "glimmer_stream.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include <pthread.h>
#include <fcntl.h>
#ifdef _WIN32
#include <windows.h>
#include "win_pread.h"
static void *gs_dl(const char *n) { return (void *)LoadLibraryA(n); }
static void *gs_sym(void *l, const char *n) { return l ? (void *)GetProcAddress((HMODULE)l, n) : NULL; }
static void gs_relax(int *spins) { if (++*spins < 20000) SwitchToThread(); else Sleep(1); }
#else
#include <dlfcn.h>
#include <unistd.h>
#include <sched.h>
#include <time.h>
static void *gs_dl(const char *n) { return dlopen(n, RTLD_NOW); }
static void *gs_sym(void *l, const char *n) { return l ? dlsym(l, n) : NULL; }
static void gs_relax(int *spins) { if (++*spins < 20000) sched_yield(); else { struct timespec t = { 0, 1000000 }; nanosleep(&t, NULL); } }
#endif
#include "plusone/u_fused.h"
#include "u8_dtc.h"
#ifdef NQ2_GREADER
#include "glimmer_reader.h"
#endif

typedef int CUresult;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef struct CUevent_st *CUevent;
typedef struct _nvrtcProgram *nvrtcProgram;

/* The kernels. Thread j of a row's 8 owns elements k+j of every 8-wide step,
 * as AVX2 lane j does in uf_dot_avx2 and part[j] in uf_dot_c; the body of
 * k_u8dot_h is k_u8dot (glimmer_resident.c) with the scale load changed. */
static const char *gs_src =
"#ifdef GS_CANARY\n"
"#define GS_TREE(a0,a1,a2,a3,a4,a5,a6,a7) __fadd_rn(__fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3)), __fadd_rn(__fadd_rn(a4, a5), __fadd_rn(a6, a7)))\n"
"#else\n"
"#define GS_TREE(a0,a1,a2,a3,a4,a5,a6,a7) __fadd_rn(__fadd_rn(__fadd_rn(a0, a4), __fadd_rn(a2, a6)), __fadd_rn(__fadd_rn(a1, a5), __fadd_rn(a3, a7)))\n"
"#endif\n"
"/* exact copy of up_h2f in integer form (no hardware half conversion) */\n"
"__device__ __forceinline__ float gs_h2f(unsigned int h) {\n"
"    unsigned int s = (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u; float v;\n"
"    if (e == 0u) v = __fmul_rn((float)m, 5.9604644775390625e-8f);\n"
"    else if (e == 31u) return __uint_as_float(s | 0x7f800000u | (m << 13));\n"
"    else v = __uint_as_float(((e + 112u) << 23) | (m << 13));\n"
"    return __uint_as_float(__float_as_uint(v) | s);\n"
"}\n"
"extern \"C\" __global__ void k_h2f_all(float *out) {\n"
"    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (i < 65536u) out[i] = gs_h2f(i);\n"
"}\n"
"#define GS_CAT2(a, b) a##b\n"
"#define GS_CAT(a, b) GS_CAT2(a, b)\n";
/* The two matvec kernels, compiled twice into one module by gs_compile: first with
 * GS_SUF empty and GS_STEP the fused multiply-add (today's sequence, matches uf_dot),
 * then with GS_SUF _t and GS_STEP a rounded multiply and a rounded add (DTC Lane 1,
 * matches u8t_row_c in tools/u8_dtc.h: part[j] = part[j] + x * (float)(c - 128)). */
static const char *gs_src_k =
"extern \"C\" __global__ void GS_CAT(k_u8dot_h, GS_SUF)(const unsigned char *codes, const unsigned short *sc, int rows, int cols,\n"
"                                     const float *X, int nv, float *Y) {\n"
"    int tid = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    int r = tid >> 3, j = tid & 7, NG = cols >> 7;\n"
"    int live = r < rows;\n"
"    const unsigned char *row = codes + (size_t)(live ? r : 0) * cols;\n"
"    const unsigned short *s = sc + (size_t)(live ? r : 0) * NG;\n"
"    for (int v = 0; v < nv; v++) {\n"
"        const float *x = X + (size_t)v * cols;\n"
"        float acc = 0.0f;\n"
"        if (live) {\n"
"            for (int g = 0; g < NG; g++) {\n"
"                const unsigned char *qq = row + (size_t)g * 128; const float *xx = x + (size_t)g * 128;\n"
"                float part = 0.0f;\n"
"                for (int k = 0; k < 128; k += 8) part = GS_STEP((float)((int)qq[k + j] - 128), xx[k + j], part);\n"
"                acc = __fmaf_rn(gs_h2f(s[g]), part, acc);\n"
"            }\n"
"        }\n"
"        float a0 = __shfl_sync(0xffffffffu, acc, 0, 8), a1 = __shfl_sync(0xffffffffu, acc, 1, 8);\n"
"        float a2 = __shfl_sync(0xffffffffu, acc, 2, 8), a3 = __shfl_sync(0xffffffffu, acc, 3, 8);\n"
"        float a4 = __shfl_sync(0xffffffffu, acc, 4, 8), a5 = __shfl_sync(0xffffffffu, acc, 5, 8);\n"
"        float a6 = __shfl_sync(0xffffffffu, acc, 6, 8), a7 = __shfl_sync(0xffffffffu, acc, 7, 8);\n"
"        if (live && j == 0) Y[(size_t)v * rows + r] = GS_TREE(a0, a1, a2, a3, a4, a5, a6, a7);\n"
"    }\n"
"}\n"
"/* several vectors per pass: each code is loaded once for a tile of up to 8\n"
"   vectors; every (row, vector) sum runs the same operations in the same order */\n"
"extern \"C\" __global__ void GS_CAT(k_u8dot_hv, GS_SUF)(const unsigned char *codes, const unsigned short *sc, int rows, int cols,\n"
"                                      const float *X, int nv, float *Y) {\n"
"    int tid = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    int r = tid >> 3, j = tid & 7, NG = cols >> 7;\n"
"    int live = r < rows;\n"
"    const unsigned char *row = codes + (size_t)(live ? r : 0) * cols;\n"
"    const unsigned short *s = sc + (size_t)(live ? r : 0) * NG;\n"
"    for (int v0 = 0; v0 < nv; v0 += 8) {\n"
"        int nt = nv - v0 < 8 ? nv - v0 : 8;\n"
"        float acc[8];\n"
"#pragma unroll\n"
"        for (int t = 0; t < 8; t++) acc[t] = 0.0f;\n"
"        if (live) {\n"
"            for (int g = 0; g < NG; g++) {\n"
"                const unsigned char *qq = row + (size_t)g * 128;\n"
"                const float *xx = X + (size_t)v0 * cols + (size_t)g * 128;\n"
"                float part[8];\n"
"#pragma unroll\n"
"                for (int t = 0; t < 8; t++) part[t] = 0.0f;\n"
"                for (int k = 0; k < 128; k += 8) {\n"
"                    float w = (float)((int)qq[k + j] - 128);\n"
"#pragma unroll\n"
"                    for (int t = 0; t < 8; t++) if (t < nt) part[t] = GS_STEP(w, xx[(size_t)t * cols + k + j], part[t]);\n"
"                }\n"
"                float sg = gs_h2f(s[g]);\n"
"#pragma unroll\n"
"                for (int t = 0; t < 8; t++) if (t < nt) acc[t] = __fmaf_rn(sg, part[t], acc[t]);\n"
"            }\n"
"        }\n"
"#pragma unroll\n"
"        for (int t = 0; t < 8; t++) {\n"
"            if (t < nt) {\n"
"                float a = acc[t];\n"
"                float a0 = __shfl_sync(0xffffffffu, a, 0, 8), a1 = __shfl_sync(0xffffffffu, a, 1, 8);\n"
"                float a2 = __shfl_sync(0xffffffffu, a, 2, 8), a3 = __shfl_sync(0xffffffffu, a, 3, 8);\n"
"                float a4 = __shfl_sync(0xffffffffu, a, 4, 8), a5 = __shfl_sync(0xffffffffu, a, 5, 8);\n"
"                float a6 = __shfl_sync(0xffffffffu, a, 6, 8), a7 = __shfl_sync(0xffffffffu, a, 7, 8);\n"
"                if (live && j == 0) Y[(size_t)(v0 + t) * rows + r] = GS_TREE(a0, a1, a2, a3, a4, a5, a6, a7);\n"
"            }\n"
"        }\n"
"    }\n"
"}\n";

static const char *gs_lane_f = "#define GS_SUF\n#define GS_STEP(w, x, p) __fmaf_rn(w, x, p)\n";
static const char *gs_lane_t = "#undef GS_SUF\n#undef GS_STEP\n#define GS_SUF _t\n#define GS_STEP(w, x, p) __fadd_rn(p, __fmul_rn(x, w))\n";

#define GS_KEEP ((size_t)448 << 20)
#define GS_TV 64                 /* vectors per upload */
#define GS_MAXRES 512
#define GS_MAXSLOT 4
#define GS_MAXM 8
#define GS_RING_N 64
#define GS_CCAP ((size_t)4 << 20) /* ring chunk: one 4 MB read */
#define GS_MAXENT 1024
#define GS_AL 256

typedef struct {
    CUresult (*cuInit)(unsigned);
    CUresult (*cuDeviceGet)(CUdevice *, int);
    CUresult (*cuDeviceGetName)(char *, int, CUdevice);
    CUresult (*cuDeviceGetAttribute)(int *, int, CUdevice);
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
    CUresult (*cuDevicePrimaryCtxRelease)(CUdevice);
    CUresult (*cuCtxSetCurrent)(CUcontext);
    CUresult (*cuMemGetInfo)(size_t *, size_t *);
    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t);
    CUresult (*cuMemFree)(CUdeviceptr);
    CUresult (*cuMemHostAlloc)(void **, size_t, unsigned);
    CUresult (*cuMemFreeHost)(void *);
    CUresult (*cuMemHostRegister)(void *, size_t, unsigned);
    CUresult (*cuMemHostUnregister)(void *);
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
    CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, CUstream);
    CUresult (*cuMemcpyDtoHAsync)(void *, CUdeviceptr, size_t, CUstream);
    CUresult (*cuStreamCreate)(CUstream *, unsigned);
    CUresult (*cuStreamDestroy)(CUstream);
    CUresult (*cuStreamSynchronize)(CUstream);
    CUresult (*cuStreamWaitEvent)(CUstream, CUevent, unsigned);
    CUresult (*cuEventCreate)(CUevent *, unsigned);
    CUresult (*cuEventDestroy)(CUevent);
    CUresult (*cuEventRecord)(CUevent, CUstream);
    CUresult (*cuEventSynchronize)(CUevent);
    CUresult (*cuEventQuery)(CUevent);
    CUresult (*cuModuleLoadData)(CUmodule *, const void *);
    CUresult (*cuModuleUnload)(CUmodule);
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream);   /* optional: the read-ahead poison test only */
    CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                               CUstream, void **, void **);
    int (*nvrtcCreateProgram)(nvrtcProgram *, const char *, const char *, int, const char *const *, const char *const *);
    int (*nvrtcCompileProgram)(nvrtcProgram, int, const char *const *);
    int (*nvrtcGetCUBINSize)(nvrtcProgram, size_t *);
    int (*nvrtcGetCUBIN)(nvrtcProgram, char *);
    int (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t *);
    int (*nvrtcGetProgramLog)(nvrtcProgram, char *);
    int (*nvrtcDestroyProgram)(nvrtcProgram *);
} gs_api;

typedef struct { CUdeviceptr codes, sc; uint64_t coff; int rows, cols; } gs_res;
typedef struct { uint64_t foff; size_t len, dst; const void *host; } gs_seg;
enum { SL_FREE = 0, SL_REQ = 1, SL_LANDED = 2 };
typedef struct {
    CUdeviceptr base;
    _Atomic int state;
    int err;                 /* written by the reader before LANDED */
    long long seq;
    int nseg; gs_seg seg[2 * GS_MAXM];
    size_t chunk;
    int wait_freed, freed_recorded;
    int poison;              /* test only: fill the whole slot with 0xA5 on the copy stream before the upload */
    int nk; uint64_t kcoff[GS_MAXM]; int krows[GS_MAXM];
    size_t moff_c[GS_MAXM], moff_s[GS_MAXM];
    CUevent landed, freed;
} gs_slot;
typedef struct { int ns; gs_mat m[GS_MAXM]; int next; } gs_ent;

struct gs_ctx {
    gs_api a; void *lcu, *lrtc;
    CUdevice dev; CUcontext ctx; int maj, mnr;
    CUmodule mod, modc; CUfunction f_h, f_hv, f_h2f, fc_h, fc_hv;
    CUfunction f_t, f_tv, fc_t, fc_tv;         /* DTC Lane 1 kernels (same modules) */
    int dtc;                                   /* 0 = fma sequence (default), 1 = DTC Lane 1; see gs_set_dtc */
    int ra, poison;                            /* read-ahead on (default 1; gs_set_readahead); poison test (gs_test_set_poison) */
    long long n_ra;                            /* read-ahead loads queued before a compute */
    CUstream copy, comp;
    gs_slot sl[GS_MAXSLOT]; int nslots; size_t slot_bytes; long long seq;
    uint8_t *ring; CUevent ev_ring[GS_RING_N]; int ring_used[GS_RING_N]; int ring_next;
    gs_res res[GS_MAXRES]; int nres; int res_lm, res_layers, res_first, layers;
    CUdeviceptr dX, dY; float *hx, *hy; size_t xcap, ycap;   /* in floats */
    void *reg[64]; int nreg;
    pthread_t th; int th_on; _Atomic int run;
#ifdef _WIN32
    HANDLE fh;
#else
    int fdd;
#endif
    int fd_ref;
    const up_pack *pk;
    gs_ent ent[GS_MAXENT]; int nent, last_ent;
    long long n_sweeps, n_hits, n_res;
    size_t used, freeb;
    char name[128], desc[1024];
#ifdef NQ2_GREADER
    grd *rd;                                   /* Keyes's reader (glimmer_reader.c); reader thread only */
    int rd_bad, rd_adhoc, nact, pcur;          /* stale plan, one-shot plan, active plan length, expected plan index */
    struct gs_cseg *cp; int ncp;               /* canonical sweep order (one file range per entry) */
    int *act;                                  /* active plan index -> canonical index */
    uint64_t *hostk; int nhostk;               /* matrices known to come from the RAM tier (not in the plan) */
    grd_chunk fifo[GS_RING_N]; long long qh, qt;   /* chunks taken, copy queued, ring space not yet released */
    long long n_resync, st_reads; uint64_t st_main, st_mirror;
    _Atomic int rd_drop;                       /* set by gs_selftest: the reader thread closes its one-shot reader before the next request */
    char rd_why[256];
    char *pack_path;
#endif
};

#define GS_LD(lib, f, n) do { void *p_ = gs_sym(lib, n); if (!p_) { snprintf(why, wl, "missing %s", n); return -1; } memcpy(&s->a.f, &p_, sizeof p_); } while (0)

static void *gs_open_nvrtc(void) {
    const char *env = getenv("NTSE_NVRTC_DLL");
    if (env && *env) return gs_dl(env);
#ifdef _WIN32
    static const char *names[] = { "nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_112_0.dll" };
    const char *cp = getenv("CUDA_PATH");
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++) {
        char path[1024]; void *h = NULL;
        if (cp && *cp) {
            snprintf(path, sizeof path, "%s\\bin\\x64\\%s", cp, names[i]); h = gs_dl(path);
            if (!h) { snprintf(path, sizeof path, "%s\\bin\\%s", cp, names[i]); h = gs_dl(path); }
        }
        if (!h) h = gs_dl(names[i]);
        if (h) return h;
    }
    return NULL;
#else
    void *h = gs_dl("libnvrtc.so.13"); if (!h) h = gs_dl("libnvrtc.so.12"); if (!h) h = gs_dl("libnvrtc.so");
    return h;
#endif
}

static int gs_load_api(gs_ctx *s, char *why, size_t wl) {
#ifdef _WIN32
    s->lcu = gs_dl("nvcuda.dll");
#else
    s->lcu = gs_dl("libcuda.so.1");
#endif
    if (!s->lcu) { snprintf(why, wl, "no CUDA driver"); return -1; }
    void *l = s->lcu;
    GS_LD(l, cuInit, "cuInit"); GS_LD(l, cuDeviceGet, "cuDeviceGet"); GS_LD(l, cuDeviceGetName, "cuDeviceGetName");
    GS_LD(l, cuDeviceGetAttribute, "cuDeviceGetAttribute"); GS_LD(l, cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
    GS_LD(l, cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2"); GS_LD(l, cuCtxSetCurrent, "cuCtxSetCurrent");
    GS_LD(l, cuMemGetInfo, "cuMemGetInfo_v2"); GS_LD(l, cuMemAlloc, "cuMemAlloc_v2"); GS_LD(l, cuMemFree, "cuMemFree_v2");
    GS_LD(l, cuMemHostAlloc, "cuMemHostAlloc"); GS_LD(l, cuMemFreeHost, "cuMemFreeHost");
    GS_LD(l, cuMemHostRegister, "cuMemHostRegister_v2"); GS_LD(l, cuMemHostUnregister, "cuMemHostUnregister");
    GS_LD(l, cuMemcpyHtoD, "cuMemcpyHtoD_v2"); GS_LD(l, cuMemcpyDtoH, "cuMemcpyDtoH_v2");
    GS_LD(l, cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2"); GS_LD(l, cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2");
    GS_LD(l, cuStreamCreate, "cuStreamCreate"); GS_LD(l, cuStreamDestroy, "cuStreamDestroy_v2");
    GS_LD(l, cuStreamSynchronize, "cuStreamSynchronize"); GS_LD(l, cuStreamWaitEvent, "cuStreamWaitEvent");
    GS_LD(l, cuEventCreate, "cuEventCreate"); GS_LD(l, cuEventDestroy, "cuEventDestroy_v2");
    GS_LD(l, cuEventRecord, "cuEventRecord"); GS_LD(l, cuEventSynchronize, "cuEventSynchronize");
    GS_LD(l, cuEventQuery, "cuEventQuery");
    GS_LD(l, cuModuleLoadData, "cuModuleLoadData"); GS_LD(l, cuModuleUnload, "cuModuleUnload");
    GS_LD(l, cuModuleGetFunction, "cuModuleGetFunction"); GS_LD(l, cuLaunchKernel, "cuLaunchKernel");
    { void *p_ = gs_sym(l, "cuMemsetD8Async"); memcpy(&s->a.cuMemsetD8Async, &p_, sizeof p_); }   /* optional */
    s->lrtc = gs_open_nvrtc();
    if (!s->lrtc) { snprintf(why, wl, "no NVRTC (set CUDA_PATH or NTSE_NVRTC_DLL)"); return -1; }
    l = s->lrtc;
    GS_LD(l, nvrtcCreateProgram, "nvrtcCreateProgram"); GS_LD(l, nvrtcCompileProgram, "nvrtcCompileProgram");
    GS_LD(l, nvrtcGetCUBINSize, "nvrtcGetCUBINSize"); GS_LD(l, nvrtcGetCUBIN, "nvrtcGetCUBIN");
    GS_LD(l, nvrtcGetProgramLogSize, "nvrtcGetProgramLogSize"); GS_LD(l, nvrtcGetProgramLog, "nvrtcGetProgramLog");
    GS_LD(l, nvrtcDestroyProgram, "nvrtcDestroyProgram");
    return 0;
}

/* NVRTC with the 3718e9a options; canary adds -DGS_CANARY (swapped tree). */
static int gs_compile(gs_ctx *s, int canary, CUmodule *mod, char *why, size_t wl) {
    nvrtcProgram p = NULL;
    size_t srcn = strlen(gs_src) + strlen(gs_lane_f) + strlen(gs_src_k) + strlen(gs_lane_t) + strlen(gs_src_k) + 1;
    char *src = (char *)malloc(srcn);
    if (!src) { snprintf(why, wl, "out of memory"); return -1; }
    snprintf(src, srcn, "%s%s%s%s%s", gs_src, gs_lane_f, gs_src_k, gs_lane_t, gs_src_k);
    int rc_create = s->a.nvrtcCreateProgram(&p, src, "glimmer_stream.cu", 0, NULL, NULL);
    free(src);
    if (rc_create) { snprintf(why, wl, "nvrtcCreateProgram failed"); return -1; }
    char arch[64]; snprintf(arch, sizeof arch, "--gpu-architecture=sm_%d%d", s->maj, s->mnr);
    const char *opts[] = { arch, "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true", "-DGS_CANARY=1" };
    if (s->a.nvrtcCompileProgram(p, canary ? 6 : 5, opts)) {
        size_t ls = 0; char log[400] = "";
        s->a.nvrtcGetProgramLogSize(p, &ls);
        if (ls > 1 && ls < (1u << 20)) { char *full = (char *)malloc(ls); if (full && !s->a.nvrtcGetProgramLog(p, full)) snprintf(log, sizeof log, "%s", full); free(full); }
        snprintf(why, wl, "NVRTC compile failed: %.300s", log); s->a.nvrtcDestroyProgram(&p); return -1;
    }
    size_t sz = 0; char *img = NULL;
    if (s->a.nvrtcGetCUBINSize(p, &sz) || !sz || !(img = (char *)malloc(sz)) || s->a.nvrtcGetCUBIN(p, img)) {
        free(img); s->a.nvrtcDestroyProgram(&p); snprintf(why, wl, "NVRTC gave no cubin"); return -1;
    }
    s->a.nvrtcDestroyProgram(&p);
    CUresult r = s->a.cuModuleLoadData(mod, img); free(img);
    if (r) { snprintf(why, wl, "cubin load failed (%d)", r); return -1; }
    return 0;
}
static int gs_canary_fns(gs_ctx *s, char *why, size_t wl) {
    if (s->modc) return 0;
    if (gs_compile(s, 1, &s->modc, why, wl)) return -1;
    if (s->a.cuModuleGetFunction(&s->fc_h, s->modc, "k_u8dot_h") || s->a.cuModuleGetFunction(&s->fc_hv, s->modc, "k_u8dot_hv") ||
        s->a.cuModuleGetFunction(&s->fc_t, s->modc, "k_u8dot_h_t") || s->a.cuModuleGetFunction(&s->fc_tv, s->modc, "k_u8dot_hv_t")) {
        snprintf(why, wl, "canary kernels missing"); return -1;
    }
    return 0;
}

#ifndef NQ2_GREADER
/* ---------------- the pack file (interim reader; Keyes's I/O lane replaces it) ---------------- */
static int gs_file_open(gs_ctx *s, const char *path) {
#ifdef _WIN32
    s->fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, NULL);
    if (s->fh == INVALID_HANDLE_VALUE) return -1;
#else
    s->fdd = open(path, O_RDONLY); if (s->fdd < 0) return -1;
#endif
    s->fd_ref = open(path, O_RDONLY);
    return s->fd_ref < 0 ? -1 : 0;
}
/* aligned unbuffered read: off and n multiples of 4096, buf page-aligned */
static long long gs_file_read(gs_ctx *s, void *buf, uint64_t off, size_t n) {
#ifdef _WIN32
    size_t done = 0;
    while (done < n) {
        DWORD want = (DWORD)(n - done > (1u << 30) ? (1u << 30) : n - done), got = 0;
        OVERLAPPED ov; memset(&ov, 0, sizeof ov);
        uint64_t o = off + done; ov.Offset = (DWORD)o; ov.OffsetHigh = (DWORD)(o >> 32);
        if (!ReadFile(s->fh, (char *)buf + done, want, &got, &ov)) { if (GetLastError() == ERROR_HANDLE_EOF) break; return -1; }
        done += got;
        if (got < want) break;   /* end of file: an unaligned tail ends the read */
    }
    return (long long)done;
#else
    return (long long)pread(s->fdd, buf, n, (off_t)off);
#endif
}
/* one piece of a segment: file bytes [foff, foff+n) through ring chunk idx */
static int gs_read_piece(gs_ctx *s, int idx, uint64_t foff, size_t n, size_t *delta) {
    uint64_t ao = foff & ~4095ull; size_t d = (size_t)(foff - ao), rsz = (d + n + 4095) & ~(size_t)4095;
    long long got = gs_file_read(s, s->ring + (size_t)idx * GS_CCAP, ao, rsz);
    if (got < (long long)(d + n)) return -1;
    *delta = d; return 0;
}

/* reader thread: serves REQ slots in request order */
static int gs_load_slot(gs_ctx *s, gs_slot *L) {
    if (L->wait_freed && s->a.cuStreamWaitEvent(s->copy, L->freed, 0)) return -1;
    if (L->poison && s->a.cuMemsetD8Async(L->base, 0xA5, s->slot_bytes, s->copy)) return -1;   /* test only */
    for (int i = 0; i < L->nseg; i++) {
        const gs_seg *g = &L->seg[i];
        if (g->host) { if (s->a.cuMemcpyHtoDAsync(L->base + g->dst, g->host, g->len, s->copy)) return -1; continue; }
        size_t pos = 0;
        while (pos < g->len) {
            uint64_t fo = g->foff + pos; size_t d0 = (size_t)(fo & 4095ull);
            size_t n = (L->chunk ? L->chunk : GS_CCAP) - d0; if (n > g->len - pos) n = g->len - pos;
            int idx = s->ring_next; s->ring_next = (idx + 1) % GS_RING_N;
            if (s->ring_used[idx] && s->a.cuEventSynchronize(s->ev_ring[idx])) return -1;
            size_t d = 0;
            if (gs_read_piece(s, idx, fo, n, &d)) return -2;
            if (s->a.cuMemcpyHtoDAsync(L->base + g->dst + pos, s->ring + (size_t)idx * GS_CCAP + d, n, s->copy)) return -1;
            if (s->a.cuEventRecord(s->ev_ring[idx], s->copy)) return -1;
            s->ring_used[idx] = 1;
            pos += n;
        }
    }
    return s->a.cuEventRecord(L->landed, s->copy) ? -1 : 0;
}
#else  /* NQ2_GREADER */
/* ---------------- the pack reader (Keyes's glimmer_reader.c, local commit 46a2cae) ----------------
 * One cyclic plan: every non-resident, non-RAM-tier range of a token's sweeps in engine order (per layer
 * q,k,v,gate / o / gate,up / down; codes then scales per matrix). The reader runs on its own thread,
 * ahead of us, into the pinned ring; this thread takes chunks strictly in plan order, queues the
 * host-to-device copy, records an event and releases the chunk's ring space once that event is done.
 * A request that does not continue the plan (a prefetch hit skipped a sweep, a RAM-tier matrix showed
 * up, a test asked for something else) closes the reader and opens a new one that starts at the
 * request: slower, never wrong. All of this runs on the reader thread only. */
typedef struct gs_cseg { uint64_t foff, len, mcoff; } gs_cseg;

static int gs_file_open(gs_ctx *s, const char *path) {
    s->fd_ref = open(path, O_RDONLY);          /* the self-test's independent reference reads only */
    return s->fd_ref < 0 ? -1 : 0;
}
static size_t gs_rd_ringb(void) { return (size_t)GS_RING_N * GS_CCAP; }
static const char *gs_rd_opts(grd_opts *o, size_t chunk, int cyclic) {
    const char *mir = grd_get_engine_defaults(o);
    if (chunk) o->chunk_bytes = chunk;
    if (o->chunk_bytes > gs_rd_ringb() / 4) o->chunk_bytes = gs_rd_ringb() / 4;
    o->cyclic = cyclic;
    return mir;
}
/* synchronous copy of file bytes to the device (before the sweep reader starts): a one-range plan */
static int gs_copy_sync(gs_ctx *s, CUdeviceptr dst, uint64_t foff, size_t len) {
    grd_seg seg = { foff, len, 0, 0 }; grd_opts o; grd *r = NULL; char why[256];
    const char *mir = gs_rd_opts(&o, 0, 0);
    if (grd_open(&r, s->pack_path, mir, s->ring, gs_rd_ringb(), &seg, 1, &o, why, sizeof why)) return -1;
    int rc = 0; uint64_t got = 0;
    while (got < len) {
        grd_chunk c;
        if (grd_next(r, &c, -1) != 1 || c.pos != got) { rc = -1; break; }
        if (s->a.cuMemcpyHtoD(dst + got, s->ring + c.ring_off + c.delta, c.n)) { rc = -1; break; }
        grd_release(r, &c); got += c.n;
    }
    grd_close(r);
    return rc;
}
static int gs_hk_find(const gs_ctx *s, uint64_t k) {
    for (int i = 0; i < s->nhostk; i++) if (s->hostk[i] == k) return i;
    return -1;
}
/* matrices that arrive from the RAM tier are not read from the pack: keep them out of the plan */
static void gs_rd_learn(gs_ctx *s, const gs_slot *L) {
    for (int i = 0; i + 1 < L->nseg; i += 2) {
        uint64_t mc = L->kcoff[i / 2]; int at = gs_hk_find(s, mc), host = L->seg[i].host != NULL;
        if (host && at < 0 && s->nhostk < s->ncp) { s->hostk[s->nhostk++] = mc; s->rd_bad = 1; }
        else if (!host && at >= 0) { s->hostk[at] = s->hostk[--s->nhostk]; s->rd_bad = 1; }
    }
}
/* the reader can be closed only when no copy still reads the ring and every taken chunk is released */
static void gs_rd_stop(gs_ctx *s) {
    if (!s->rd) return;
    s->a.cuStreamSynchronize(s->copy);
    while (s->qh != s->qt) { grd_release(s->rd, &s->fifo[s->qh % GS_RING_N]); s->qh++; }
    uint64_t bm = 0, bx = 0, rn = 0; grd_stats(s->rd, &bm, &bx, &rn);
    s->st_main += bm; s->st_mirror += bx; s->st_reads += (long long)rn;
    grd_close(s->rd); s->rd = NULL; s->rd_bad = 0; s->rd_adhoc = 0; s->nact = 0; s->pcur = 0;
}
/* give back the ring space of every chunk whose copy has finished */
static void gs_rd_reap(gs_ctx *s) {
    while (s->rd && s->qh != s->qt && s->a.cuEventQuery(s->ev_ring[s->qh % GS_RING_N]) == 0) {
        grd_release(s->rd, &s->fifo[s->qh % GS_RING_N]); s->qh++;
    }
}
#define GS_REAP(s) gs_rd_reap(s)
/* does the active plan continue with exactly this request's non-host ranges? */
static int gs_rd_matches(const gs_ctx *s, const gs_slot *L) {
    if (!s->rd || s->rd_bad || s->rd_adhoc || s->nact < 1) return 0;
    int p = s->pcur;
    for (int i = 0; i < L->nseg; i++) {
        if (L->seg[i].host) continue;
        const gs_cseg *c = &s->cp[s->act[p]];
        if (c->foff != L->seg[i].foff || c->len != L->seg[i].len) return 0;
        p = (p + 1) % s->nact;
    }
    return 1;
}
/* open a reader for request L: canon = the cyclic plan starting at the request, else only its ranges, once */
static int gs_rd_open_for(gs_ctx *s, const gs_slot *L, int first, int canon) {
    int c0 = -1;
    if (canon) for (int k = 0; k < s->ncp; k++) if (s->cp[k].foff == L->seg[first].foff && s->cp[k].len == L->seg[first].len) { c0 = k; break; }
    if (canon && c0 < 0) return -1;
    grd_seg *plan = (grd_seg *)malloc(sizeof *plan * (size_t)(canon ? s->ncp : L->nseg));
    if (!plan) return -1;
    int n = 0;
    if (canon) {
        for (int k = 0; k < s->ncp; k++) {
            int i = (c0 + k) % s->ncp;
            if (gs_hk_find(s, s->cp[i].mcoff) >= 0) continue;
            plan[n].off = s->cp[i].foff; plan[n].len = s->cp[i].len; plan[n].tag = i; plan[n].dst = 0; s->act[n++] = i;
        }
    } else {
        for (int i = 0; i < L->nseg; i++) if (!L->seg[i].host) { plan[n].off = L->seg[i].foff; plan[n].len = L->seg[i].len; plan[n].tag = i; plan[n].dst = 0; n++; }
    }
    grd_opts o; const char *mir = gs_rd_opts(&o, canon ? 0 : L->chunk, canon);
    int r = n < 1 ? -1 : grd_open(&s->rd, s->pack_path, mir, s->ring, gs_rd_ringb(), plan, n, &o, s->rd_why, sizeof s->rd_why);
    free(plan);
    if (r) { s->rd = NULL; return -1; }
    s->nact = n; s->pcur = 0; s->rd_bad = 0; s->rd_adhoc = !canon;
    return 0;
}
static int gs_rd_align(gs_ctx *s, const gs_slot *L) {
    int first = -1;
    for (int i = 0; i < L->nseg; i++) if (!L->seg[i].host) { first = i; break; }
    if (first < 0 || (!L->chunk && gs_rd_matches(s, L))) return 0;
    if (s->rd) s->n_resync++;
    gs_rd_stop(s);
    if (!L->chunk && gs_rd_open_for(s, L, first, 1) == 0) { if (gs_rd_matches(s, L)) return 0; gs_rd_stop(s); }
    return gs_rd_open_for(s, L, first, 0);
}
/* next chunk in plan order; while none is ready, wait for the oldest copy and free its ring space */
static int gs_rd_take(gs_ctx *s, grd_chunk *c) {
    for (;;) {
        gs_rd_reap(s);
        int k = grd_next(s->rd, c, 0);
        if (k == 1) return 0;
        if (k < 0) { snprintf(s->rd_why, sizeof s->rd_why, "%s", grd_error(s->rd)); return -1; }
        if (s->qh == s->qt) { k = grd_next(s->rd, c, -1); if (k == 1) return 0; snprintf(s->rd_why, sizeof s->rd_why, "%s", k < 0 ? grd_error(s->rd) : "reader ended"); return -1; }
        if (s->a.cuEventSynchronize(s->ev_ring[s->qh % GS_RING_N])) return -1;
        grd_release(s->rd, &s->fifo[s->qh % GS_RING_N]); s->qh++;
    }
}
static int gs_rd_push(gs_ctx *s, const grd_chunk *c) {
    if (s->qt - s->qh == GS_RING_N) {
        if (s->a.cuEventSynchronize(s->ev_ring[s->qh % GS_RING_N])) return -1;
        grd_release(s->rd, &s->fifo[s->qh % GS_RING_N]); s->qh++;
    }
    int e = (int)(s->qt % GS_RING_N);
    if (s->a.cuEventRecord(s->ev_ring[e], s->copy)) return -1;
    s->fifo[e] = *c; s->qt++;
    return 0;
}

/* reader thread: serves REQ slots in request order. Returns 0, -1 for a CUDA error, -2 for a read error. */
static int gs_load_slot(gs_ctx *s, gs_slot *L) {
    if (L->wait_freed && s->a.cuStreamWaitEvent(s->copy, L->freed, 0)) return -1;
    if (L->poison && s->a.cuMemsetD8Async(L->base, 0xA5, s->slot_bytes, s->copy)) return -1;   /* test only */
    gs_rd_learn(s, L);
    int nr = 0;
    for (int i = 0; i < L->nseg; i++) {
        const gs_seg *g = &L->seg[i];
        if (g->host) { if (s->a.cuMemcpyHtoDAsync(L->base + g->dst, g->host, g->len, s->copy)) return -1; }
        else nr++;
    }
    if (nr) {
        if (gs_rd_align(s, L)) { s->rd_bad = 1; return -2; }
        for (int i = 0; i < L->nseg; i++) {
            const gs_seg *g = &L->seg[i];
            if (g->host) continue;
            uint64_t pos = 0;
            while (pos < g->len) {
                grd_chunk c;
                if (gs_rd_take(s, &c)) { s->rd_bad = 1; return -2; }
                if (c.seg != s->pcur || c.pos != pos) { snprintf(s->rd_why, sizeof s->rd_why, "reader out of step"); s->rd_bad = 1; return -2; }
                if (s->a.cuMemcpyHtoDAsync(L->base + g->dst + pos, s->ring + c.ring_off + c.delta, c.n, s->copy)) { s->rd_bad = 1; return -1; }
                if (gs_rd_push(s, &c)) { s->rd_bad = 1; return -1; }
                pos += c.n;
            }
            s->pcur = (s->pcur + 1) % s->nact;
        }
    }
    return s->a.cuEventRecord(L->landed, s->copy) ? -1 : 0;
}
#endif /* NQ2_GREADER */
#ifndef NQ2_GREADER
#define GS_REAP(s) ((void)0)
#endif

static void *gs_reader(void *arg) {
    gs_ctx *s = (gs_ctx *)arg;
    s->a.cuCtxSetCurrent(s->ctx);
    int spins = 0;
    while (atomic_load_explicit(&s->run, memory_order_acquire)) {
        int pick = -1; long long best = 0;
        for (int i = 0; i < s->nslots; i++)
            if (atomic_load_explicit(&s->sl[i].state, memory_order_acquire) == SL_REQ && (pick < 0 || s->sl[i].seq < best)) { pick = i; best = s->sl[i].seq; }
        if (pick < 0) { GS_REAP(s); gs_relax(&spins); continue; }
        spins = 0;
        gs_slot *L = &s->sl[pick];
#ifdef NQ2_GREADER
        /* after a self-test, start the engine's plan fresh: close the self-test's one-shot reader here,
         * on the thread that owns it, so the first real sweep opens the cyclic plan without a re-sync
         * (Keyes's review L2). The flag is stored before the request, so it is seen here first. */
        if (atomic_exchange_explicit(&s->rd_drop, 0, memory_order_acq_rel)) gs_rd_stop(s);
#endif
        L->err = gs_load_slot(s, L);
        atomic_store_explicit(&L->state, SL_LANDED, memory_order_release);
    }
    return NULL;
}

/* ---------------- slots ---------------- */
static size_t gs_al(size_t x) { return (x + GS_AL - 1) & ~(size_t)(GS_AL - 1); }
static size_t gs_layout(const gs_mat *m, int n, size_t *oc, size_t *os) {
    size_t off = 0;
    for (int i = 0; i < n; i++) {
        size_t cb = (size_t)m[i].rows * m[i].cols, sb = (size_t)m[i].rows * (m[i].cols / UP_G) * 2;
        if (oc) oc[i] = off;
        off = gs_al(off + cb);
        if (os) os[i] = off;
        off = gs_al(off + sb);
    }
    return off;
}
static int gs_key_eq(const gs_slot *L, const gs_mat *m, int n) {
    if (L->nk != n) return 0;
    for (int i = 0; i < n; i++) if (L->kcoff[i] != m[i].coff || L->krows[i] != m[i].rows) return 0;
    return 1;
}
static int gs_wait_not_req(gs_ctx *s, gs_slot *L) {
    int spins = 0;
    while (atomic_load_explicit(&L->state, memory_order_acquire) == SL_REQ) gs_relax(&spins);
    (void)s; return L->err ? -1 : 0;
}
/* main thread: ask the reader to fill slot L with matrices m (L not in REQ) */
static int gs_request(gs_ctx *s, gs_slot *L, const gs_mat *m, int n, size_t chunk) {
    if (gs_layout(m, n, L->moff_c, L->moff_s) > s->slot_bytes) return -2;
    L->nk = n; L->nseg = 0;
    for (int i = 0; i < n; i++) {
        size_t cb = (size_t)m[i].rows * m[i].cols, sb = (size_t)m[i].rows * (m[i].cols / UP_G) * 2;
        L->kcoff[i] = m[i].coff; L->krows[i] = m[i].rows;
        gs_seg *c = &L->seg[L->nseg++], *g = &L->seg[L->nseg++];
        c->foff = m[i].coff; c->len = cb; c->dst = L->moff_c[i]; c->host = m[i].ramc;
        g->foff = m[i].soff; g->len = sb; g->dst = L->moff_s[i]; g->host = m[i].rams;
        if (!m[i].ramc || !m[i].rams) c->host = g->host = NULL;
    }
    L->chunk = chunk; L->wait_freed = L->freed_recorded; L->err = 0; L->poison = s->poison;
    L->seq = ++s->seq;
    atomic_store_explicit(&L->state, SL_REQ, memory_order_release);
    return 0;
}
static int gs_wait_landed(gs_ctx *s, gs_slot *L) {
    if (gs_wait_not_req(s, L)) return -1;
    return s->a.cuStreamWaitEvent(s->comp, L->landed, 0) ? -1 : 0;
}
static gs_slot *gs_victim(gs_ctx *s, const gs_slot *avoid, int may_wait) {
    gs_slot *v = NULL;
    for (int i = 0; i < s->nslots; i++) {
        gs_slot *L = &s->sl[i];
        if (L == avoid) continue;
        int st = atomic_load_explicit(&L->state, memory_order_acquire);
        if (st == SL_REQ) continue;
        if (st == SL_FREE || L->nk == 0) return L;
        if (!v || L->seq < v->seq) v = L;
    }
    if (v || !may_wait) return v;
    for (int i = 0; i < s->nslots; i++) {                  /* all busy: wait for the oldest */
        gs_slot *L = &s->sl[i];
        if (L == avoid) continue;
        if (!v || L->seq < v->seq) v = L;
    }
    if (v) gs_wait_not_req(s, v);
    return v;
}
static gs_slot *gs_victim_keep(gs_ctx *s, gs_slot *const *keep, int nkeep) {
    gs_slot *v = NULL;
    for (int i = 0; i < s->nslots; i++) {
        gs_slot *L = &s->sl[i]; int kept = 0;
        for (int k = 0; k < nkeep; k++) kept |= keep[k] == L;
        if (kept || atomic_load_explicit(&L->state, memory_order_acquire) == SL_REQ) continue;
        if (atomic_load_explicit(&L->state, memory_order_acquire) == SL_FREE || L->nk == 0) return L;
        if (!v || L->seq < v->seq) v = L;
    }
    return v;
}
static int gs_ent_find(gs_ctx *s, const gs_mat *m, int n, int add) {
    for (int e = 0; e < s->nent; e++) {
        gs_ent *E = &s->ent[e];
        if (E->ns != n) continue;
        int ok = 1; for (int i = 0; i < n && ok; i++) ok = E->m[i].coff == m[i].coff && E->m[i].rows == m[i].rows;
        if (ok) return e;
    }
    if (!add || s->nent >= GS_MAXENT) return -1;
    gs_ent *E = &s->ent[s->nent]; E->ns = n; E->next = -1;
    for (int i = 0; i < n; i++) { E->m[i] = m[i]; E->m[i].ys = NULL; }
    return s->nent++;
}

/* Read-ahead (gs_set_readahead): before sweep cur computes in slot L, queue the loads of the
 * sweeps that followed it last time, up to nslots - 1 of them, each into a slot other than L
 * and the ones already claimed. The copy stream waits on each victim's freed event (recorded
 * on the compute stream after that slot's last kernel), so no slot is written while a kernel
 * still reads it; the compute stream waits on the landed event before it reads. Only CUDA
 * events order the two streams; the hand-off to the reader thread is the existing slot state. */
static void gs_readahead(gs_ctx *s, int cur, gs_slot *L) {
    gs_slot *keep[GS_MAXSLOT]; int nkeep = 0; keep[nkeep++] = L;
    int e = s->ent[cur].next;
    for (int d = 0; d < s->nslots - 1 && e >= 0 && e != cur; d++) {
        gs_ent *N = &s->ent[e]; gs_slot *H = NULL;
        for (int i = 0; i < s->nslots && !H; i++) if (s->sl[i].nk && gs_key_eq(&s->sl[i], N->m, N->ns)) H = &s->sl[i];
        if (!H) {
            H = gs_victim_keep(s, keep, nkeep);
            if (!H || gs_request(s, H, N->m, N->ns, 0)) break;
            s->n_ra++;
        }
        keep[nkeep++] = H;
        e = N->next;
    }
}
/* ---------------- compute ---------------- */
static int gs_run(gs_ctx *s, int n, const CUdeviceptr *cp, const CUdeviceptr *sp, const int *rows, float **const *ys,
                  int cols, const float *const *xs, int nv, int canary) {
    size_t R = 0; for (int m = 0; m < n; m++) R += (size_t)rows[m];
    if (!R || nv < 1) return 0;
    int tile = GS_TV; while (tile > 1 && (size_t)tile * R > s->ycap) tile--;
    if ((size_t)tile * R > s->ycap || (size_t)tile * cols > s->xcap) return -2;
    CUfunction f1 = s->dtc ? (canary ? s->fc_t : s->f_t) : (canary ? s->fc_h : s->f_h);
    CUfunction fv = s->dtc ? (canary ? s->fc_tv : s->f_tv) : (canary ? s->fc_hv : s->f_hv);
    for (int v0 = 0; v0 < nv; v0 += tile) {
        int k = nv - v0 < tile ? nv - v0 : tile;
        for (int v = 0; v < k; v++) memcpy(s->hx + (size_t)v * cols, xs[v0 + v], (size_t)cols * 4);
        if (s->a.cuMemcpyHtoDAsync(s->dX, s->hx, (size_t)k * cols * 4, s->comp)) return -1;
        size_t off = 0;
        for (int m = 0; m < n; m++) {
            CUdeviceptr c = cp[m], sc = sp[m], Y = s->dY + off * 4; int r = rows[m], cc = cols, kk = k;
            void *args[] = { &c, &sc, &r, &cc, &s->dX, &kk, &Y };
            unsigned threads = 256, blocks = (unsigned)(((size_t)r * 8 + threads - 1) / threads);
            if (s->a.cuLaunchKernel(k == 1 ? f1 : fv, blocks, 1, 1, threads, 1, 1, 0, s->comp, args, NULL)) return -1;
            off += (size_t)k * r;
        }
        if (s->a.cuMemcpyDtoHAsync(s->hy, s->dY, off * 4, s->comp) || s->a.cuStreamSynchronize(s->comp)) return -1;
        off = 0;
        for (int m = 0; m < n; m++) {
            for (int v = 0; v < k; v++) memcpy(ys[m][v0 + v], s->hy + off + (size_t)v * rows[m], (size_t)rows[m] * 4);
            off += (size_t)k * rows[m];
        }
    }
    return 0;
}
static int gs_find_res(const gs_ctx *s, const gs_mat *m) {
    for (int i = 0; i < s->nres; i++)
        if (s->res[i].coff == m->coff && s->res[i].rows == m->rows && s->res[i].cols == m->cols) return i;
    return -1;
}
static int gs_sweep_impl(gs_ctx *s, const gs_mat *mats, int nm, const float *const *xs, int nv, int canary, int learn, int force) {
    if (!s || nm < 1 || nm > GS_MAXM) return -1;
    int cols = mats[0].cols;
    for (int m = 0; m < nm; m++) if (mats[m].cols != cols || cols % UP_G || mats[m].rows < 1) return -2;
    {   /* refuse what gs_run cannot take (its tile-of-1 test) before anything is streamed (Keyes's review M2) */
        size_t R = 0; for (int m = 0; m < nm; m++) if (mats[m].ys) R += (size_t)mats[m].rows;
        if (R && nv >= 1 && (R > s->ycap || (size_t)cols > s->xcap)) return -2;
    }
    int ri[GS_MAXM]; gs_mat st[GS_MAXM]; int ns = 0;
    for (int m = 0; m < nm; m++) { ri[m] = force ? -1 : gs_find_res(s, &mats[m]); if (ri[m] < 0) st[ns++] = mats[m]; }
    gs_slot *L = NULL; int cur = -1;
    if (ns) {
        if (gs_layout(st, ns, NULL, NULL) > s->slot_bytes) return -2;
        for (int i = 0; i < s->nslots && !L; i++) if (s->sl[i].nk && gs_key_eq(&s->sl[i], st, ns) && atomic_load_explicit(&s->sl[i].state, memory_order_acquire) != SL_FREE) L = &s->sl[i];
        if (L) s->n_hits++;
        else {
            L = gs_victim(s, NULL, 1);
            if (!L) return -1;
            int r = gs_request(s, L, st, ns, 0); if (r) return r;
        }
        if (gs_wait_landed(s, L)) return -1;
        if (learn) {
            cur = gs_ent_find(s, st, ns, 1);
            if (cur >= 0 && s->last_ent >= 0) s->ent[s->last_ent].next = cur;
            s->last_ent = cur;
        }
        if (s->ra && learn && cur >= 0) gs_readahead(s, cur, L);   /* overlap the next loads with this compute */
    }
    CUdeviceptr cp[GS_MAXM], sp[GS_MAXM]; int rows[GS_MAXM]; float **ys[GS_MAXM]; int n = 0, j = 0;
    for (int m = 0; m < nm; m++) {
        int sidx = -1;
        if (ri[m] < 0) sidx = j++;
        if (!mats[m].ys) continue;
        if (ri[m] >= 0) { cp[n] = s->res[ri[m]].codes; sp[n] = s->res[ri[m]].sc; s->n_res++; }
        else { cp[n] = L->base + L->moff_c[sidx]; sp[n] = L->base + L->moff_s[sidx]; }
        rows[n] = mats[m].rows; ys[n] = mats[m].ys; n++;
    }
    int r = gs_run(s, n, cp, sp, rows, ys, cols, xs, nv, canary);
    if (L && s->poison) {          /* test only: the used slot is spoiled and forgotten before it is freed */
        if (s->a.cuMemsetD8Async(L->base, 0x5A, s->slot_bytes, s->comp) && !r) r = -1;
        L->nk = 0;
    }
    if (L) { s->a.cuEventRecord(L->freed, s->comp); L->freed_recorded = 1; }
    if (r) return r;
    s->n_sweeps++;
    /* read-ahead off: prefetch the sweep that came after this one last time, after this compute (3671d65) */
    if (!s->ra && learn && cur >= 0 && s->ent[cur].next >= 0) {
        gs_ent *N = &s->ent[s->ent[cur].next]; int have = 0;
        for (int i = 0; i < s->nslots && !have; i++) have = s->sl[i].nk && gs_key_eq(&s->sl[i], N->m, N->ns);
        if (!have) { gs_slot *V = gs_victim(s, L, 0); if (V) gs_request(s, V, N->m, N->ns, 0); }
    }
    return 0;
}
int gs_sweep(gs_ctx *s, const gs_mat *mats, int nm, const float *const *xs, int nv) {
    return gs_sweep_impl(s, mats, nm, xs, nv, 0, 1, 0);
}

/* ---------------- residency ---------------- */
static const char *const GS_LAYER_MATS[8] = { "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                              "self_attn.gate_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" };
static const up_tensor *gs_lt(const up_pack *P, int L, int k) {
    char nm[160]; snprintf(nm, sizeof nm, "model.language_model.layers.%d.%s.weight", L, GS_LAYER_MATS[k]);
    return up_find(P, nm);
}
static size_t gs_tbytes(const up_tensor *u) { return (size_t)u->rows * u->cols + (size_t)u->rows * (u->cols / UP_G) * 2; }
#ifndef NQ2_GREADER
/* synchronous copy of file bytes to the device (before the reader starts) */
static int gs_copy_sync(gs_ctx *s, CUdeviceptr dst, uint64_t foff, size_t len) {
    size_t pos = 0;
    while (pos < len) {
        uint64_t fo = foff + pos; size_t d0 = (size_t)(fo & 4095ull), n = GS_CCAP - d0, d = 0;
        if (n > len - pos) n = len - pos;
        if (gs_read_piece(s, 0, fo, n, &d) || s->a.cuMemcpyHtoD(dst + pos, s->ring + d, n)) return -1;
        pos += n;
    }
    return 0;
}
#endif
static int gs_put(gs_ctx *s, const up_tensor *u) {
    if (s->nres >= GS_MAXRES) return -1;
    gs_res *R = &s->res[s->nres];
    size_t cb = (size_t)u->rows * u->cols, sb = (size_t)u->rows * (u->cols / UP_G) * 2;
    if (s->a.cuMemAlloc(&R->codes, cb)) return -1;
    if (s->a.cuMemAlloc(&R->sc, sb)) { s->a.cuMemFree(R->codes); return -1; }
    if (gs_copy_sync(s, R->codes, u->coff, cb) || gs_copy_sync(s, R->sc, u->soff, sb)) { s->a.cuMemFree(R->codes); s->a.cuMemFree(R->sc); return -2; }
    R->coff = u->coff; R->rows = (int)u->rows; R->cols = (int)u->cols;
    s->nres++;
    return 0;
}

int gs_host_register(gs_ctx *s, void *p, size_t n) {
    if (!s || !p || !n || s->nreg >= (int)(sizeof s->reg / sizeof s->reg[0])) return -1;
    if (s->a.cuMemHostRegister(p, n, 0)) return -1;
    s->reg[s->nreg++] = p;
    return 0;
}

void gs_close(gs_ctx *s) {
    if (!s) return;
    if (s->th_on) { atomic_store_explicit(&s->run, 0, memory_order_release); pthread_join(s->th, NULL); }
    if (s->ctx && s->a.cuCtxSetCurrent) {
        s->a.cuCtxSetCurrent(s->ctx);
        if (s->copy) s->a.cuStreamSynchronize(s->copy);
        if (s->comp) s->a.cuStreamSynchronize(s->comp);
#ifdef NQ2_GREADER
        gs_rd_stop(s);                                  /* before the ring goes */
#endif
        for (int i = 0; i < s->nreg; i++) s->a.cuMemHostUnregister(s->reg[i]);
        for (int i = 0; i < s->nres; i++) { s->a.cuMemFree(s->res[i].codes); s->a.cuMemFree(s->res[i].sc); }
        for (int i = 0; i < s->nslots; i++) {
            if (s->sl[i].base) s->a.cuMemFree(s->sl[i].base);
            if (s->sl[i].landed) s->a.cuEventDestroy(s->sl[i].landed);
            if (s->sl[i].freed) s->a.cuEventDestroy(s->sl[i].freed);
        }
        for (int i = 0; i < GS_RING_N; i++) if (s->ev_ring[i]) s->a.cuEventDestroy(s->ev_ring[i]);
        if (s->ring) s->a.cuMemFreeHost(s->ring);
        if (s->hx) s->a.cuMemFreeHost(s->hx);
        if (s->hy) s->a.cuMemFreeHost(s->hy);
        if (s->dX) s->a.cuMemFree(s->dX);
        if (s->dY) s->a.cuMemFree(s->dY);
        if (s->copy) s->a.cuStreamDestroy(s->copy);
        if (s->comp) s->a.cuStreamDestroy(s->comp);
        if (s->mod) s->a.cuModuleUnload(s->mod);
        if (s->modc) s->a.cuModuleUnload(s->modc);
        s->a.cuDevicePrimaryCtxRelease(s->dev);
    }
#ifdef _WIN32
    if (s->fh && s->fh != INVALID_HANDLE_VALUE) CloseHandle(s->fh);
#else
    if (s->fdd > 0) close(s->fdd);
#endif
    if (s->fd_ref > 0) close(s->fd_ref);
#ifdef NQ2_GREADER
    free(s->cp); free(s->act); free(s->hostk); free(s->pack_path);
#endif
    free(s);
}

const char *gs_describe(const gs_ctx *s) { return s ? s->desc : "gpu-stream: off"; }

/* reader counters for a report; call when no sweep is in flight */
int gs_reader_stats(const gs_ctx *s, char *buf, size_t n) {
#ifdef NQ2_GREADER
    uint64_t bm = 0, bx = 0, rn = 0;
    if (s->rd) grd_stats(s->rd, &bm, &bx, &rn);
    return snprintf(buf, n, "reader: %.1f MB from the pack, %.1f MB from the mirror, %lld reads, %lld re-syncs%s%s",
                    (double)(s->st_main + bm) / 1e6, (double)(s->st_mirror + bx) / 1e6, s->st_reads + (long long)rn, s->n_resync,
                    s->rd_why[0] ? ", last error: " : "", s->rd_why);
#else
    (void)s; return snprintf(buf, n, "reader: interim (no counters)");
#endif
}

#ifdef NQ2_GREADER
/* the canonical order of a token's sweeps, from the pack and the residency decision */
static int gs_cplan_build(gs_ctx *s) {
    static const int groups[4][4] = { { 0, 1, 2, 4 }, { 3, -1, -1, -1 }, { 5, 6, -1, -1 }, { 7, -1, -1, -1 } };
    size_t cap = (size_t)s->layers * 16;
    s->cp = (gs_cseg *)calloc(cap, sizeof *s->cp); s->act = (int *)calloc(cap, sizeof *s->act); s->hostk = (uint64_t *)calloc(cap, sizeof *s->hostk);
    if (!s->cp || !s->act || !s->hostk) return -1;
    for (int L = 0; L < s->layers; L++)
        for (int g = 0; g < 4; g++)
            for (int i = 0; i < 4 && groups[g][i] >= 0; i++) {
                const up_tensor *t = gs_lt(s->pk, L, groups[g][i]);
                gs_mat tm; memset(&tm, 0, sizeof tm); tm.coff = t->coff; tm.rows = (int)t->rows; tm.cols = (int)t->cols;
                if (gs_find_res(s, &tm) >= 0) continue;
                s->cp[s->ncp].foff = t->coff; s->cp[s->ncp].len = (uint64_t)t->rows * t->cols; s->cp[s->ncp++].mcoff = t->coff;
                s->cp[s->ncp].foff = t->soff; s->cp[s->ncp].len = (uint64_t)t->rows * (t->cols / UP_G) * 2; s->cp[s->ncp++].mcoff = t->coff;
            }
    return 0;
}
#endif

int gs_setup(gs_ctx **out, const void *pkv, const char *pack_path, int nslots, long long vram_mb, int canary, char *why, size_t wl) {
    *out = NULL;
    const up_pack *P = (const up_pack *)pkv;
    if (!P || P->bits != 8) { snprintf(why, wl, "needs a U8 pack"); return -1; }
    if (nslots < 2) nslots = 2;
    if (nslots > GS_MAXSLOT) nslots = GS_MAXSLOT;
    gs_ctx *s = (gs_ctx *)calloc(1, sizeof *s);
    if (!s) { snprintf(why, wl, "out of memory"); return -1; }
#ifdef _WIN32
    s->fh = INVALID_HANDLE_VALUE;
#else
    s->fdd = -1;
#endif
    s->fd_ref = -1; s->pk = P; s->last_ent = -1; s->ra = 1;
#ifdef NQ2_GREADER
    s->pack_path = (char *)malloc(strlen(pack_path) + 1);
    if (!s->pack_path) { snprintf(why, wl, "out of memory"); goto fail; }
    memcpy(s->pack_path, pack_path, strlen(pack_path) + 1);
#endif
    if (gs_load_api(s, why, wl)) goto fail;
    if (s->a.cuInit(0) || s->a.cuDeviceGet(&s->dev, 0)) { snprintf(why, wl, "no CUDA device"); goto fail; }
    s->a.cuDeviceGetName(s->name, sizeof s->name, s->dev);
    s->a.cuDeviceGetAttribute(&s->maj, 75, s->dev); s->a.cuDeviceGetAttribute(&s->mnr, 76, s->dev);
    if (s->a.cuDevicePrimaryCtxRetain(&s->ctx, s->dev) || s->a.cuCtxSetCurrent(s->ctx)) { s->ctx = NULL; snprintf(why, wl, "no CUDA context"); goto fail; }
    if (gs_compile(s, 0, &s->mod, why, wl)) goto fail;
    if (s->a.cuModuleGetFunction(&s->f_h, s->mod, "k_u8dot_h") || s->a.cuModuleGetFunction(&s->f_hv, s->mod, "k_u8dot_hv") ||
        s->a.cuModuleGetFunction(&s->f_h2f, s->mod, "k_h2f_all") ||
        s->a.cuModuleGetFunction(&s->f_t, s->mod, "k_u8dot_h_t") || s->a.cuModuleGetFunction(&s->f_tv, s->mod, "k_u8dot_hv_t")) { snprintf(why, wl, "kernels missing"); goto fail; }
    if (canary && gs_canary_fns(s, why, wl)) goto fail;
    if (s->a.cuStreamCreate(&s->copy, 1) || s->a.cuStreamCreate(&s->comp, 1)) { snprintf(why, wl, "no CUDA streams"); goto fail; }
    for (int i = 0; i < GS_RING_N; i++) if (s->a.cuEventCreate(&s->ev_ring[i], 2)) { snprintf(why, wl, "no CUDA events"); goto fail; }
    if (gs_file_open(s, pack_path)) { snprintf(why, wl, "cannot open %s", pack_path); goto fail; }

    /* sizes from the pack: layers, the largest sweep, buffer caps */
    int layers = 0; while (gs_lt(P, layers, 7)) layers++;
    if (!layers) { snprintf(why, wl, "no Glimmer layers in the pack"); goto fail; }
    s->layers = layers;
    size_t slot = 0, maxcols = 0, sumrows_max = 0;
    for (int L = 0; L < layers; L++) {
        const up_tensor *u[8]; size_t sumrows = 0;
        for (int k = 0; k < 8; k++) { u[k] = gs_lt(P, L, k); if (!u[k] || u[k]->cols % UP_G) { snprintf(why, wl, "layer %d incomplete", L); goto fail; } sumrows += u[k]->rows; if (u[k]->cols > maxcols) maxcols = u[k]->cols; }
        if (sumrows > sumrows_max) sumrows_max = sumrows;
        int groups[4][4] = { { 0, 1, 2, 4 }, { 3, -1, -1, -1 }, { 5, 6, -1, -1 }, { 7, -1, -1, -1 } };
        for (int g = 0; g < 4; g++) {
            gs_mat m[4]; int n = 0;
            for (int i = 0; i < 4 && groups[g][i] >= 0; i++) { const up_tensor *t = u[groups[g][i]]; m[n].rows = (int)t->rows; m[n].cols = (int)t->cols; n++; }
            size_t b = gs_layout(m, n, NULL, NULL); if (b > slot) slot = b;
        }
    }
    s->slot_bytes = (slot + 4 * 4096 + ((size_t)1 << 20) - 1) & ~(((size_t)1 << 20) - 1);
    const up_tensor *lm = up_find(P, "lm_head.weight");
    if (lm && lm->rows > sumrows_max) sumrows_max = lm->rows;
    s->xcap = (size_t)GS_TV * maxcols; s->ycap = (size_t)GS_TV * sumrows_max;
    if (s->ycap < 65536) s->ycap = 65536;

    size_t total = 0; s->a.cuMemGetInfo(&s->freeb, &total);
    size_t budget = vram_mb >= 0 ? (size_t)vram_mb << 20 : (s->freeb > GS_KEEP ? s->freeb - GS_KEEP : 0);
    size_t need0 = s->xcap * 4 + s->ycap * 4 + (size_t)nslots * s->slot_bytes;
    if (need0 > budget) { snprintf(why, wl, "VRAM short: %.2f GB needed for slots and buffers, %.2f GB budget", need0 / 1e9, budget / 1e9); goto fail; }
    if (s->a.cuMemAlloc(&s->dX, s->xcap * 4) || s->a.cuMemAlloc(&s->dY, s->ycap * 4)) { snprintf(why, wl, "VRAM alloc failed (buffers)"); goto fail; }
    if (s->a.cuMemHostAlloc((void **)&s->hx, s->xcap * 4, 0) || s->a.cuMemHostAlloc((void **)&s->hy, s->ycap * 4, 0)) { snprintf(why, wl, "pinned alloc failed (buffers)"); goto fail; }
    if (s->a.cuMemHostAlloc((void **)&s->ring, (size_t)GS_RING_N * GS_CCAP, 0)) { s->ring = NULL; snprintf(why, wl, "pinned alloc failed (ring)"); goto fail; }
    for (int i = 0; i < nslots; i++) {
        gs_slot *L = &s->sl[i];
        if (s->a.cuMemAlloc(&L->base, s->slot_bytes)) { L->base = 0; snprintf(why, wl, "VRAM alloc failed (slot %d)", i); goto fail; }
        if (s->a.cuEventCreate(&L->landed, 2) || s->a.cuEventCreate(&L->freed, 2)) { snprintf(why, wl, "no CUDA events"); goto fail; }
        atomic_init(&L->state, SL_FREE);
        s->nslots++;
    }
    s->used = need0;
    /* residency: lm_head first, then whole layers from the last one down */
    if (lm && lm->cols % UP_G == 0 && s->used + gs_tbytes(lm) <= budget) {
        int r = gs_put(s, lm); if (r == -2) { snprintf(why, wl, "pack read failed (lm_head)"); goto fail; }
        if (!r) { s->used += gs_tbytes(lm); s->res_lm = 1; }
    }
    s->res_first = layers;
    for (int L = layers - 1; L >= 0; L--) {
        size_t lb = 0; for (int k = 0; k < 8; k++) lb += gs_tbytes(gs_lt(P, L, k));
        if (s->used + lb > budget) break;
        int ok = 1;
        for (int k = 0; k < 8 && ok; k++) { int r = gs_put(s, gs_lt(P, L, k)); if (r == -2) { snprintf(why, wl, "pack read failed (layer %d)", L); goto fail; } ok = r == 0; }
        if (!ok) break;           /* a part-resident layer is still correct: its other matrices stream */
        s->used += lb; s->res_layers++; s->res_first = L;
    }
#ifdef NQ2_GREADER
    if (gs_cplan_build(s)) { snprintf(why, wl, "out of memory (reader plan)"); goto fail; }
#endif
    atomic_init(&s->run, 1);
    if (pthread_create(&s->th, NULL, gs_reader, s)) { snprintf(why, wl, "no reader thread"); goto fail; }
    s->th_on = 1;
    char st[300];
    int mis = gs_selftest(s, canary, st, sizeof st);
    if (mis != 0) { snprintf(why, wl, "%s", st); goto fail; }
    char lr[48] = "none";
    if (s->res_layers) snprintf(lr, sizeof lr, "%d-%d", s->res_first, layers - 1);
    snprintf(s->desc, sizeof s->desc, "gpu-stream: %s, lm_head %s, %d whole layers resident (%s), %d slots x %.1f MB, ring %d MB pinned, %.2f GB VRAM used of %.2f GB free; %s",
             s->name, s->res_lm ? "resident" : "streamed", s->res_layers, lr, s->nslots, s->slot_bytes / 1e6,
             (int)(((size_t)GS_RING_N * GS_CCAP) >> 20), s->used / 1e9, s->freeb / 1e9, st);
#ifdef NQ2_GREADER
    {
        grd_opts o; const char *mir = grd_get_engine_defaults(&o); size_t n = strlen(s->desc);
        snprintf(s->desc + n, sizeof s->desc - n, "; reader: glimmer_reader, %d MiB reads, %d main + %d mirror in flight, mirror %s",
                 (int)(o.chunk_bytes >> 20), o.qd_main, o.qd_mirror, !mir ? "none" : o.mirror_mode == GRD_MIRROR_AUTO ? "auto" : o.mirror_mode == GRD_MIRROR_SHARE ? "share" : "off");
    }
#else
    { size_t n = strlen(s->desc); snprintf(s->desc + n, sizeof s->desc - n, "; reader: interim (one read at a time)"); }
#endif
    *out = s;
    return 0;
fail:
    gs_close(s);
    return -1;
}

/* ---------------- tests ---------------- */
static uint32_t gs_rng_next(uint32_t *r) { *r = *r * 1664525u + 1013904223u; return *r; }
static int gs_scratch(gs_ctx *s, gs_slot **out) {
    gs_slot *L = &s->sl[0];
    if (gs_wait_not_req(s, L)) { L->err = 0; }
    L->nk = 0; atomic_store_explicit(&L->state, SL_FREE, memory_order_release);
    *out = L; return 0;
}
int gs_test_gemv_host(gs_ctx *s, const uint8_t *codes, const uint16_t *sc, int rows, int cols,
                      const float *const *xs, int nv, float *const *ys, int canary) {
    char why[200];
    if (canary && gs_canary_fns(s, why, sizeof why)) return -1;
    gs_slot *L; gs_scratch(s, &L);
    size_t cb = (size_t)rows * cols, so = gs_al(cb), sb = (size_t)rows * (cols / UP_G) * 2;
    if (so + sb > s->slot_bytes) return -2;
    if (s->a.cuMemcpyHtoD(L->base, codes, cb) || s->a.cuMemcpyHtoD(L->base + so, sc, sb)) return -1;
    CUdeviceptr cp = L->base, sp = L->base + so; float **yy = (float **)ys;
    int r = gs_run(s, 1, &cp, &sp, &rows, &yy, cols, xs, nv, canary);
    s->a.cuEventRecord(L->freed, s->comp); L->freed_recorded = 1;
    return r;
}
int gs_test_roundtrip(gs_ctx *s, const gs_mat *m, size_t chunk_bytes, uint8_t *codes_out, uint16_t *sc_out) {
    if (chunk_bytes < 4096 || chunk_bytes > GS_CCAP || chunk_bytes % 4096) return -1;
    gs_slot *L; gs_scratch(s, &L);
    gs_mat mm = *m; mm.ramc = NULL; mm.rams = NULL;
    int r = gs_request(s, L, &mm, 1, chunk_bytes); if (r) return r;
    if (gs_wait_not_req(s, L)) return -1;
    if (s->a.cuEventSynchronize(L->landed)) return -1;
    size_t cb = (size_t)m->rows * m->cols, sb = (size_t)m->rows * (m->cols / UP_G) * 2;
    if (s->a.cuMemcpyDtoH(codes_out, L->base + L->moff_c[0], cb) || s->a.cuMemcpyDtoH(sc_out, L->base + L->moff_s[0], sb)) return -1;
    return 0;
}
void gs_test_counters(const gs_ctx *s, long long *sweeps, long long *hits, long long *resident) {
    *sweeps = s->n_sweeps; *hits = s->n_hits; *resident = s->n_res;
}

/* compare GPU outputs with uf_dot (C and AVX2): returns mismatching values */
static long long gs_check(const uint8_t *codes, const uint16_t *sc, int rows, int cols, const float *const *xs, int nv,
                          float *const *yg, int *fr, int *fv, uint32_t *gbits, uint32_t *cbits, int dtc) {
    int ng = cols / UP_G, avx2 = uf_have_avx2(); long long bad = 0;
    if (dtc) {                                 /* DTC Lane 1: the engine's own u8t_row_c and u8t_row, one table per vector */
        float *T = (float *)malloc(u8t_floats(cols) * 4);
        if (!T) return (long long)rows * nv;
        for (int v = 0; v < nv; v++) {
            const float *tp[1] = { T }; u8t_build(xs[v], 0, cols, T);
            for (int r = 0; r < rows; r++) {
                float o1, o2;
                u8t_row_c(codes + (size_t)r * cols, sc + (size_t)r * ng, cols, tp, 1, &o1);
                u8t_row(avx2, codes + (size_t)r * cols, sc + (size_t)r * ng, cols, tp, 1, &o2);
                if (memcmp(&o1, &yg[v][r], 4) || memcmp(&o2, &yg[v][r], 4)) {
                    if (!bad) { *fr = r; *fv = v; memcpy(gbits, &yg[v][r], 4); memcpy(cbits, &o1, 4); }
                    bad++;
                }
            }
        }
        free(T);
        return bad;
    }
    int8_t *q = (int8_t *)malloc((size_t)cols); float *sd = (float *)malloc((size_t)ng * 4), *o1 = (float *)malloc((size_t)nv * 4), *o2 = (float *)malloc((size_t)nv * 4);
    for (int r = 0; r < rows; r++) {
        uf_unpack_row(codes + (size_t)r * cols, sc + (size_t)r * ng, cols, 8, q, sd);
        uf_dot(0, q, sd, cols, xs, nv, o1);
        uf_dot(avx2, q, sd, cols, xs, nv, o2);
        for (int v = 0; v < nv; v++) {
            if (memcmp(&o1[v], &yg[v][r], 4) || memcmp(&o2[v], &yg[v][r], 4)) {
                if (!bad) { *fr = r; *fv = v; memcpy(gbits, &yg[v][r], 4); memcpy(cbits, &o1[v], 4); }
                bad++;
            }
        }
    }
    free(q); free(sd); free(o1); free(o2);
    return bad;
}

int gs_set_dtc(gs_ctx *s, int on) {
    if (!s || on < 0 || on > 1) return -1;
    s->dtc = on; return 0;
}
int gs_get_dtc(const gs_ctx *s) { return s ? s->dtc : 0; }
int gs_set_readahead(gs_ctx *s, int on) {
    if (!s || on < 0 || on > 1) return -1;
    s->ra = on; return 0;
}
int gs_get_readahead(const gs_ctx *s) { return s ? s->ra : 0; }
int gs_test_set_poison(gs_ctx *s, int on) {
    if (!s || on < 0 || on > 1 || (on && !s->a.cuMemsetD8Async)) return -1;
    s->poison = on; return 0;
}
long long gs_test_readahead_count(const gs_ctx *s) { return s ? s->n_ra : 0; }

int gs_selftest(gs_ctx *s, int canary, char *why, size_t wl) {
    if (canary && gs_canary_fns(s, why, wl)) return -1;
    /* 1: all 65,536 fp16 patterns against up_h2f */
    long long h2f_bad = 0;
    {
        CUdeviceptr Y = s->dY; void *args[] = { &Y };
        if (s->a.cuLaunchKernel(s->f_h2f, 256, 1, 1, 256, 1, 1, 0, s->comp, args, NULL) ||
            s->a.cuMemcpyDtoHAsync(s->hy, s->dY, 65536 * 4, s->comp) || s->a.cuStreamSynchronize(s->comp)) { snprintf(why, wl, "self-test: CUDA error (h2f)"); return -1; }
        for (uint32_t i = 0; i < 65536u; i++) { float c = up_h2f((uint16_t)i); if (memcmp(&c, &s->hy[i], 4)) h2f_bad++; }
    }
    /* 2: edge matrices and vectors */
    long long edge_bad = 0, edge_n = 0; int er = -1, ev = -1; uint32_t eg = 0, ec = 0; const char *eshape = "";
    {
        static const int shp[5][2] = { { 200, 6656 }, { 64, 4096 }, { 24, 19968 }, { 37, 128 }, { 9, 256 } };
        static const int nvs[4] = { 1, 4, 39, 64 };
        static const uint16_t special_sc[6] = { 0x0000, 0x8000, 0x0001, 0x7BFF, 0x0400, 0x83FF };
        static const float special_x[6] = { 0.0f, -0.0f, 1e-40f, -1e-41f, 1e20f, -1e20f };
        uint32_t rng = 0x5EED5EEDu;
        for (int si = 0; si < 5; si++) {
            int rows = shp[si][0], cols = shp[si][1], ng = cols / UP_G;
            uint8_t *cb = (uint8_t *)malloc((size_t)rows * cols); uint16_t *sb = (uint16_t *)malloc((size_t)rows * ng * 2);
            for (size_t i = 0; i < (size_t)rows * cols; i++) cb[i] = (uint8_t)(gs_rng_next(&rng) >> 24);
            for (int c = 0; c < cols; c++) { cb[c] = 0; if (rows > 1) cb[(size_t)cols + c] = 255; if (rows > 2) cb[(size_t)2 * cols + c] = 128; }
            for (size_t i = 0; i < (size_t)rows * ng; i++) {
                uint32_t z = gs_rng_next(&rng); uint16_t e = (uint16_t)(1 + (z >> 8) % 30), m = (uint16_t)((z >> 16) & 1023u);
                sb[i] = (uint16_t)(((z & 1u) << 15) | (e << 10) | m);
                if ((z >> 27) == 0) sb[i] = special_sc[(z >> 3) % 6];
            }
            for (int g = 0; g < ng && rows > 3; g++) sb[(size_t)3 * ng + g] = special_sc[g % 6];
            for (int vi = 0; vi < 4; vi++) {
                int nv = nvs[vi];
                float **x = (float **)malloc(sizeof(float *) * nv), **y = (float **)malloc(sizeof(float *) * nv);
                for (int v = 0; v < nv; v++) {
                    x[v] = (float *)malloc((size_t)cols * 4); y[v] = (float *)malloc((size_t)rows * 4);
                    for (int k = 0; k < cols; k++) {
                        uint32_t z = gs_rng_next(&rng);
                        x[v][k] = ((int)(z >> 8) - (1 << 23)) / (float)(1 << 23) * 3.0f;
                        if ((z & 63u) == 0) x[v][k] = special_x[(z >> 6) % 6];
                    }
                }
                int r = gs_test_gemv_host(s, cb, sb, rows, cols, (const float *const *)x, nv, y, canary);
                if (r) { snprintf(why, wl, "self-test: kernel run failed (%d)", r); return -1; }
                int fr = -1, fv = -1; uint32_t g = 0, c = 0;
                long long b = gs_check(cb, sb, rows, cols, (const float *const *)x, nv, y, &fr, &fv, &g, &c, s->dtc);
                if (b && !edge_bad) { er = fr; ev = fv; eg = g; ec = c; eshape = si == 0 ? "200x6656" : si == 1 ? "64x4096" : si == 2 ? "24x19968" : si == 3 ? "37x128" : "9x256"; }
                edge_bad += b; edge_n += (long long)rows * nv;
                for (int v = 0; v < nv; v++) { free(x[v]); free(y[v]); }
                free(x); free(y);
            }
            free(cb); free(sb);
        }
    }
    /* 3: a real chunk (first rows of layer 0 q_proj) through reader, ring, copy stream and slot */
    long long real_bad = 0, real_n = 0;
    {
        const up_tensor *u = gs_lt(s->pk, 0, 0);
        if (!u) { snprintf(why, wl, "self-test: layer 0 q_proj missing"); return -1; }
        int rows = u->rows < 256 ? (int)u->rows : 256, cols = (int)u->cols, ng = cols / UP_G, nv = 3;
        uint8_t *cb = (uint8_t *)malloc((size_t)rows * cols); uint16_t *sb = (uint16_t *)malloc((size_t)rows * ng * 2);
        if (pread(s->fd_ref, cb, (size_t)rows * cols, (off_t)u->coff) != (long long)((size_t)rows * cols) ||
            pread(s->fd_ref, sb, (size_t)rows * ng * 2, (off_t)u->soff) != (long long)((size_t)rows * ng * 2)) { snprintf(why, wl, "self-test: pack read failed"); return -1; }
        float *x[3], *y[3]; uint32_t rng = 0xC0FFEEu;
        for (int v = 0; v < nv; v++) {
            x[v] = (float *)malloc((size_t)cols * 4); y[v] = (float *)malloc((size_t)rows * 4);
            for (int k = 0; k < cols; k++) x[v][k] = ((int)(gs_rng_next(&rng) >> 8) - (1 << 23)) / (float)(1 << 23) * 3.0f;
        }
        gs_mat m = { u->coff, u->soff, rows, cols, NULL, NULL, y };
        for (int pass = 0; pass < 2; pass++) {              /* nv = 1 (single-vector kernel), then nv = 3 */
            int n = pass ? nv : 1;
            int r = gs_sweep_impl(s, &m, 1, (const float *const *)x, n, canary, 0, 1);
            if (r) { snprintf(why, wl, "self-test: async path failed (%d)", r); return -1; }
            int fr, fv; uint32_t g, c;
            real_bad += gs_check(cb, sb, rows, cols, (const float *const *)x, n, y, &fr, &fv, &g, &c, s->dtc); real_n += (long long)rows * n;
        }
        for (int v = 0; v < nv; v++) { free(x[v]); free(y[v]); }
        free(cb); free(sb);
    }
    long long mis = h2f_bad + edge_bad + real_bad;
#ifdef NQ2_GREADER
    atomic_store_explicit(&s->rd_drop, 1, memory_order_release);   /* L2: see gs_reader */
#endif
    if (mis)
        snprintf(why, wl, "self-test FAIL%s%s: fp16 %lld of 65536 differ, edge %lld of %lld differ (first %s row %d vec %d: gpu %08x c %08x), real chunk %lld of %lld differ",
                 canary ? " (canary tree)" : "", s->dtc ? " [DTC Lane 1]" : "", h2f_bad, edge_bad, edge_n, eshape, er, ev, eg, ec, real_bad, real_n);
    else
        snprintf(why, wl, "self-test PASS%s%s: fp16 65536 of 65536 equal, edge %lld outputs equal, real chunk %lld outputs equal (async path)",
                 canary ? " (canary tree)" : "", s->dtc ? " [DTC Lane 1]" : "", edge_n, real_n);
    return mis > 0x7fffffff ? 0x7fffffff : (int)mis;
}
