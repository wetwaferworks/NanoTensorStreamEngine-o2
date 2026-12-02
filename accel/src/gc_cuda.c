/* gc_cuda.c - CUDA lane for the Ozaki II scale search (see gc_cuda.h, gc_kernels.cu). Research, scratch.
 * Loader as in gq_cuda.c (driver API + NVRTC at run time); one calling thread, one stream, no locks; the upload's
 * bf16 packing forks gc_set_threads() workers over disjoint slices and joins them before it returns.
 * Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#include <pthread.h>
#endif
#include "gc_cuda.h"
#include "gc_kernels_cuda.h"

typedef int CUresult;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef int nvrtcResult;
typedef struct _nvrtcProgram *nvrtcProgram;
#define CUDA_SUCCESS 0
#define CU_ATTR_CC_MAJOR 75
#define CU_ATTR_CC_MINOR 76
#define CU_STREAM_NON_BLOCKING 1

static struct {
    CUresult (*cuInit)(unsigned);
    CUresult (*cuDeviceGetCount)(int *);
    CUresult (*cuDeviceGet)(CUdevice *, int);
    CUresult (*cuDeviceGetName)(char *, int, CUdevice);
    CUresult (*cuDeviceGetAttribute)(int *, int, CUdevice);
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
    CUresult (*cuDevicePrimaryCtxRelease)(CUdevice);
    CUresult (*cuCtxSetCurrent)(CUcontext);
    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t);
    CUresult (*cuMemFree)(CUdeviceptr);
    CUresult (*cuMemAllocHost)(void **, size_t);
    CUresult (*cuMemFreeHost)(void *);
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, CUstream);
    CUresult (*cuMemcpyDtoHAsync)(void *, CUdeviceptr, size_t, CUstream);
    CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream);
    CUresult (*cuStreamCreate)(CUstream *, unsigned);
    CUresult (*cuStreamDestroy)(CUstream);
    CUresult (*cuStreamSynchronize)(CUstream);
    CUresult (*cuModuleLoadData)(CUmodule *, const void *);
    CUresult (*cuModuleUnload)(CUmodule);
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void **, void **);
    CUresult (*cuGetErrorString)(CUresult, const char **);
} cu;
static struct {
    nvrtcResult (*nvrtcCreateProgram)(nvrtcProgram *, const char *, const char *, int, const char *const *, const char *const *);
    nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram, int, const char *const *);
    nvrtcResult (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t *);
    nvrtcResult (*nvrtcGetProgramLog)(nvrtcProgram, char *);
    nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram, size_t *);
    nvrtcResult (*nvrtcGetPTX)(nvrtcProgram, char *);
    nvrtcResult (*nvrtcGetCUBINSize)(nvrtcProgram, size_t *);
    nvrtcResult (*nvrtcGetCUBIN)(nvrtcProgram, char *);
    nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram *);
} rtc;

static void *g_lib_cu, *g_lib_rtc;
static CUdevice g_dev;
static CUcontext g_ctx;
static int g_ctx_retained, g_ready;
static CUmodule g_mod;
static CUfunction g_fu, g_fp;
static CUstream g_st;
static char g_name[128];
/* device buffers and the pinned staging buffer, grown on demand */
static CUdeviceptr d_w, d_h0, d_out, d_tele, d_sv;
static size_t c_w, c_h0, c_out;
static void *h_stage; static size_t c_stage;
static int g_rows, g_cols, g_bf16;
static gc_tele g_t;

static double now_s(void) { struct timespec t; timespec_get(&t, TIME_UTC); return t.tv_sec + 1e-9 * t.tv_nsec; }

static void *dl_open(const char *name)
{
#ifdef _WIN32
    if (strchr(name, '\\') || strchr(name, '/')) return (void *)LoadLibraryExA(name, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    return (void *)LoadLibraryA(name);
#else
    return dlopen(name, RTLD_NOW | RTLD_LOCAL);
#endif
}
static void *dl_sym(void *lib, const char *sym)
{
    if (!lib) return NULL;
#ifdef _WIN32
    FARPROC p = GetProcAddress((HMODULE)lib, sym); void *v; memcpy(&v, &p, sizeof v); return v;
#else
    return dlsym(lib, sym);
#endif
}
static void dl_close(void *lib)
{
    if (!lib) return;
#ifdef _WIN32
    FreeLibrary((HMODULE)lib);
#else
    dlclose(lib);
#endif
}
static int load_sym(void *lib, const char *name, void *slot) { void *p = dl_sym(lib, name); if (!p) return -1; memcpy(slot, &p, sizeof p); return 0; }

static int load_cu(char *why, size_t wl)
{
#ifdef _WIN32
    g_lib_cu = dl_open("nvcuda.dll");
#else
    g_lib_cu = dl_open("libcuda.so.1");
#endif
    if (!g_lib_cu) { snprintf(why, wl, "CUDA driver library not found"); return -1; }
    struct { const char *n; void *slot; } t[] = {
        {"cuInit", &cu.cuInit}, {"cuDeviceGetCount", &cu.cuDeviceGetCount}, {"cuDeviceGet", &cu.cuDeviceGet},
        {"cuDeviceGetName", &cu.cuDeviceGetName}, {"cuDeviceGetAttribute", &cu.cuDeviceGetAttribute},
        {"cuDevicePrimaryCtxRetain", &cu.cuDevicePrimaryCtxRetain}, {"cuDevicePrimaryCtxRelease_v2", &cu.cuDevicePrimaryCtxRelease},
        {"cuCtxSetCurrent", &cu.cuCtxSetCurrent}, {"cuMemAlloc_v2", &cu.cuMemAlloc}, {"cuMemFree_v2", &cu.cuMemFree},
        {"cuMemAllocHost_v2", &cu.cuMemAllocHost}, {"cuMemFreeHost", &cu.cuMemFreeHost},
        {"cuMemcpyHtoDAsync_v2", &cu.cuMemcpyHtoDAsync}, {"cuMemcpyDtoHAsync_v2", &cu.cuMemcpyDtoHAsync},
        {"cuMemsetD8Async", &cu.cuMemsetD8Async},
        {"cuStreamCreate", &cu.cuStreamCreate}, {"cuStreamDestroy_v2", &cu.cuStreamDestroy}, {"cuStreamSynchronize", &cu.cuStreamSynchronize},
        {"cuModuleLoadData", &cu.cuModuleLoadData}, {"cuModuleUnload", &cu.cuModuleUnload}, {"cuModuleGetFunction", &cu.cuModuleGetFunction},
        {"cuLaunchKernel", &cu.cuLaunchKernel}, {"cuGetErrorString", &cu.cuGetErrorString},
    };
    for (size_t i = 0; i < sizeof t / sizeof t[0]; i++)
        if (load_sym(g_lib_cu, t[i].n, t[i].slot)) { snprintf(why, wl, "CUDA driver lacks %s", t[i].n); return -1; }
    return 0;
}
static void *open_nvrtc(void)
{
    const char *env = getenv("NTSE_NVRTC_DLL");
    if (env && *env) return dl_open(env);
#ifdef _WIN32
    static const char *names[] = {"nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_112_0.dll", "nvrtc64_111_0.dll"};
    const char *cp = getenv("CUDA_PATH");
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++) {
        void *h = NULL;
        if (cp && *cp) { char path[1024]; snprintf(path, sizeof path, "%s\\bin\\%s", cp, names[i]); h = dl_open(path);
            if (!h) { snprintf(path, sizeof path, "%s\\bin\\x64\\%s", cp, names[i]); h = dl_open(path); } }
        if (!h) h = dl_open(names[i]);
        if (h) return h;
    }
    return NULL;
#else
    static const char *names[] = {"libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"};
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++) { void *h = dl_open(names[i]); if (h) return h; }
    return NULL;
#endif
}
static int load_rtc(char *why, size_t wl)
{
    g_lib_rtc = open_nvrtc();
    if (!g_lib_rtc) { snprintf(why, wl, "NVRTC library not found (set NTSE_NVRTC_DLL or CUDA_PATH)"); return -1; }
    struct { const char *n; void *slot; int need; } t[] = {
        {"nvrtcCreateProgram", &rtc.nvrtcCreateProgram, 1}, {"nvrtcCompileProgram", &rtc.nvrtcCompileProgram, 1},
        {"nvrtcGetProgramLogSize", &rtc.nvrtcGetProgramLogSize, 1}, {"nvrtcGetProgramLog", &rtc.nvrtcGetProgramLog, 1},
        {"nvrtcGetPTXSize", &rtc.nvrtcGetPTXSize, 1}, {"nvrtcGetPTX", &rtc.nvrtcGetPTX, 1},
        {"nvrtcGetCUBINSize", &rtc.nvrtcGetCUBINSize, 0}, {"nvrtcGetCUBIN", &rtc.nvrtcGetCUBIN, 0},
        {"nvrtcDestroyProgram", &rtc.nvrtcDestroyProgram, 1},
    };
    for (size_t i = 0; i < sizeof t / sizeof t[0]; i++)
        if (load_sym(g_lib_rtc, t[i].n, t[i].slot) && t[i].need) { snprintf(why, wl, "NVRTC lacks %s", t[i].n); return -1; }
    return 0;
}
static void cu_err(CUresult r, const char *what, char *why, size_t wl)
{
    const char *s = NULL;
    if (cu.cuGetErrorString && cu.cuGetErrorString(r, &s) == CUDA_SUCCESS && s) snprintf(why, wl, "%s: %s (%d)", what, s, r);
    else snprintf(why, wl, "%s: CUresult %d", what, r);
}
static char *rtc_build(int major, int minor, int real, char *why, size_t wl)
{
    nvrtcProgram p = NULL;
    if (rtc.nvrtcCreateProgram(&p, gc_cuda_src, "gc_kernels.cu", 0, NULL, NULL)) { snprintf(why, wl, "nvrtcCreateProgram failed"); return NULL; }
    char arch[64]; snprintf(arch, sizeof arch, "--gpu-architecture=%s_%d%d", real ? "sm" : "compute", major, minor);
    const char *opts[] = {arch, "--fmad=false", "--std=c++11", "--ftz=false", "--prec-div=true", "--prec-sqrt=true"};
    if (rtc.nvrtcCompileProgram(p, 6, opts)) {
        size_t ls = 0; rtc.nvrtcGetProgramLogSize(p, &ls); char log[900] = "";
        if (ls > 1 && ls < 1u << 20) { char *full = malloc(ls); if (full && !rtc.nvrtcGetProgramLog(p, full)) snprintf(log, sizeof log, "%s", full); free(full); }
        snprintf(why, wl, "NVRTC compile for %s failed: %.700s", arch + 19, log); rtc.nvrtcDestroyProgram(&p); return NULL;
    }
    size_t sz = 0; char *img = NULL; nvrtcResult gr = (nvrtcResult)1;
    if (real) {
        if (!rtc.nvrtcGetCUBINSize || !rtc.nvrtcGetCUBIN) { rtc.nvrtcDestroyProgram(&p); snprintf(why, wl, "NVRTC has no cubin output"); return NULL; }
        gr = rtc.nvrtcGetCUBINSize(p, &sz); if (!gr && sz && (img = malloc(sz))) gr = rtc.nvrtcGetCUBIN(p, img);
    } else { gr = rtc.nvrtcGetPTXSize(p, &sz); if (!gr && sz && (img = malloc(sz))) gr = rtc.nvrtcGetPTX(p, img); }
    rtc.nvrtcDestroyProgram(&p);
    if (gr || !img) { free(img); snprintf(why, wl, "NVRTC output retrieval failed"); return NULL; }
    return img;
}

int gc_init(int device, char *why, size_t wl)
{
    if (g_ready) return 0;
    double t0 = now_s();
    if (load_cu(why, wl) || load_rtc(why, wl)) { gc_shutdown(); return -1; }
    CUresult r; int n = 0;
    if ((r = cu.cuInit(0))) { cu_err(r, "cuInit", why, wl); gc_shutdown(); return -1; }
    if (cu.cuDeviceGetCount(&n) || n <= device) { snprintf(why, wl, "no CUDA device %d (%d found)", device, n); gc_shutdown(); return -1; }
    if ((r = cu.cuDeviceGet(&g_dev, device))) { cu_err(r, "cuDeviceGet", why, wl); gc_shutdown(); return -1; }
    cu.cuDeviceGetName(g_name, (int)sizeof g_name - 1, g_dev);
    int major = 0, minor = 0; cu.cuDeviceGetAttribute(&major, CU_ATTR_CC_MAJOR, g_dev); cu.cuDeviceGetAttribute(&minor, CU_ATTR_CC_MINOR, g_dev);
    if ((r = cu.cuDevicePrimaryCtxRetain(&g_ctx, g_dev))) { cu_err(r, "context", why, wl); gc_shutdown(); return -1; }
    g_ctx_retained = 1;
    if ((r = cu.cuCtxSetCurrent(g_ctx))) { cu_err(r, "cuCtxSetCurrent", why, wl); gc_shutdown(); return -1; }
    char why2[1000] = ""; int used_cubin = 1; char *img = rtc_build(major, minor, 1, why2, sizeof why2);
    if (!img) { used_cubin = 0; img = rtc_build(major, minor, 0, why, wl); }
    if (!img) { gc_shutdown(); return -1; }
    r = cu.cuModuleLoadData(&g_mod, img); free(img); img = NULL;
    if (r && used_cubin) {
        img = rtc_build(major, minor, 0, why, wl);
        if (img) { r = cu.cuModuleLoadData(&g_mod, img); free(img); img = NULL; }
    }
    if (r) { cu_err(r, "cuModuleLoadData", why, wl); gc_shutdown(); return -1; }
    if ((r = cu.cuModuleGetFunction(&g_fu, g_mod, "k_upick")) || (r = cu.cuModuleGetFunction(&g_fp, g_mod, "k_ppick"))) { cu_err(r, "cuModuleGetFunction", why, wl); gc_shutdown(); return -1; }
    if ((r = cu.cuStreamCreate(&g_st, CU_STREAM_NON_BLOCKING))) { cu_err(r, "cuStreamCreate", why, wl); gc_shutdown(); return -1; }
    if ((r = cu.cuMemAlloc(&d_tele, 8 * 8)) || (r = cu.cuMemAlloc(&d_sv, 512 * 4))) { cu_err(r, "cuMemAlloc", why, wl); gc_shutdown(); return -1; }
    memset(&g_t, 0, sizeof g_t);
    g_t.t_init = now_s() - t0;
    g_ready = 1;
    return 0;
}
const char *gc_device_name(void) { return g_name; }
void gc_shutdown(void)
{
    if (g_ctx_retained && cu.cuCtxSetCurrent && !cu.cuCtxSetCurrent(g_ctx)) {
        if (g_st) cu.cuStreamSynchronize(g_st);
        if (d_w) cu.cuMemFree(d_w);
        if (d_h0) cu.cuMemFree(d_h0);
        if (d_out) cu.cuMemFree(d_out);
        if (d_tele) cu.cuMemFree(d_tele);
        if (d_sv) cu.cuMemFree(d_sv);
        if (h_stage) cu.cuMemFreeHost(h_stage);
        if (g_st) cu.cuStreamDestroy(g_st);
        if (g_mod) cu.cuModuleUnload(g_mod);
        cu.cuDevicePrimaryCtxRelease(g_dev);
    }
    d_w = d_h0 = d_out = d_tele = d_sv = 0; c_w = c_h0 = c_out = 0; h_stage = NULL; c_stage = 0; g_st = NULL; g_mod = NULL;
    g_ctx_retained = 0; g_ctx = NULL;
    dl_close(g_lib_rtc); g_lib_rtc = NULL; dl_close(g_lib_cu); g_lib_cu = NULL;
    memset(&cu, 0, sizeof cu); memset(&rtc, 0, sizeof rtc);
    g_ready = 0;
}
static int grow(CUdeviceptr *p, size_t *cap, size_t want)
{
    if (want <= *cap && *p) return 0;
    if (*p) { cu.cuMemFree(*p); *p = 0; *cap = 0; }
    if (cu.cuMemAlloc(p, want)) { *p = 0; return -1; }
    *cap = want; return 0;
}
static int grow_stage(size_t want)
{
    if (want <= c_stage && h_stage) return 0;
    if (h_stage) { cu.cuMemFreeHost(h_stage); h_stage = NULL; c_stage = 0; }
    if (cu.cuMemAllocHost(&h_stage, want)) { h_stage = NULL; return -1; }
    c_stage = want; return 0;
}

/* the host side of the upload: bf16 packing on gc_set_threads() threads (fork/join over disjoint slices, no
 * mutexes), chunk by chunk, each chunk's copy queued while the next one packs */
static int g_nt = 1;
void gc_set_threads(int nt) { g_nt = nt < 1 ? 1 : nt > 64 ? 64 : nt; }
typedef struct { const uint32_t *u; uint16_t *s; size_t lo, hi; uint32_t low; } packjob;
static void pack_slice(packjob *j) { uint32_t a = 0; const uint32_t *u = j->u; uint16_t *s = j->s; for (size_t k = j->lo; k < j->hi; k++) { uint32_t uk; memcpy(&uk, u + k, sizeof uk); a |= uk; s[k] = (uint16_t)(uk >> 16); } j->low = a & 0xffffu; }
#ifdef _WIN32
static DWORD WINAPI pack_run(LPVOID p) { pack_slice((packjob *)p); return 0; }
#else
static void *pack_run(void *p) { pack_slice((packjob *)p); return NULL; }
#endif
/* packs u[lo, hi) into s on nt threads; returns the OR of the low halves (0: every value was a bf16) */
static uint32_t pack_par(const uint32_t *u, uint16_t *s, size_t lo, size_t hi, int nt)
{
    size_t n = hi - lo; if (n < ((size_t)1 << 16)) nt = 1;
    packjob J[64]; for (int t = 0; t < nt; t++) { J[t].u = u; J[t].s = s; J[t].lo = lo + n * t / nt; J[t].hi = lo + n * (t + 1) / nt; J[t].low = 0; }
    if (nt == 1) { pack_slice(&J[0]); return J[0].low; }
#ifdef _WIN32
    HANDLE H[64]; int ok[64]; for (int t = 1; t < nt; t++) { H[t] = CreateThread(NULL, 0, pack_run, &J[t], 0, NULL); ok[t] = H[t] != NULL; }
    pack_slice(&J[0]); for (int t = 1; t < nt; t++) { if (ok[t]) { WaitForSingleObject(H[t], INFINITE); CloseHandle(H[t]); } else pack_slice(&J[t]); }
#else
    pthread_t H[64]; int ok[64]; for (int t = 1; t < nt; t++) ok[t] = pthread_create(&H[t], NULL, pack_run, &J[t]) == 0;
    pack_slice(&J[0]); for (int t = 1; t < nt; t++) { if (ok[t]) pthread_join(H[t], NULL); else pack_slice(&J[t]); }
#endif
    uint32_t a = 0; for (int t = 0; t < nt; t++) a |= J[t].low; return a;
}
static size_t g_chunk = (size_t)16 << 20;   /* weights per packed chunk (32 MB of bf16) */
void gc_set_chunk(size_t nw) { g_chunk = nw ? nw : ((size_t)16 << 20); }
int gc_set_tensor(const float *w, int rows, int cols)
{
    if (!g_ready || cu.cuCtxSetCurrent(g_ctx)) return -1;
    double t0 = now_s(); size_t nw = (size_t)rows * cols;
    /* bf16 when every value is a bf16 (low 16 bits zero): exact, and half the bytes over PCIe. Packed optimistically;
     * the first chunk with a low half set sends the whole tensor as fp32 instead. */
    int bf = 1; const uint32_t *u = (const uint32_t *)(const void *)w;
    if (grow(&d_w, &c_w, nw ? nw * 2 : 4) || grow_stage(nw ? nw * 2 : 4)) return -1;
    uint16_t *s = h_stage;
    for (size_t k = 0; k < nw && bf; k += g_chunk) {
        size_t e = k + g_chunk < nw ? k + g_chunk : nw;
        if (pack_par(u, s, k, e, g_nt)) { bf = 0; break; }
        if (cu.cuMemcpyHtoDAsync(d_w + k * 2, s + k, (e - k) * 2, g_st)) { cu.cuStreamSynchronize(g_st); return -1; }
    }
    if (cu.cuStreamSynchronize(g_st)) return -1;
    if (!bf) { size_t bytes = nw * 4;
        if (grow(&d_w, &c_w, bytes) || grow_stage(bytes)) return -1;
        memcpy(h_stage, w, bytes);
        if (cu.cuMemcpyHtoDAsync(d_w, h_stage, bytes, g_st) || cu.cuStreamSynchronize(g_st)) return -1; }
    g_rows = rows; g_cols = cols; g_bf16 = bf;
    if (bf) g_t.bf16_tensors++; else g_t.fp32_tensors++;
    g_t.t_up += now_s() - t0;
    return 0;
}

/* the kernels' argument block (gc_kernels.cu gc_args), field for field */
typedef struct { int nval; float top, bot, est, inv_unit, vtop; } fmt_h;
typedef struct {
    CUdeviceptr w; int bf16, rows, cols, NG;
    int qmax, lo_n, search, lattice, neg_alone, clip_n; float clip_s, win_lo, win_hi;
    CUdeviceptr h0p; fmt_h F;
    CUdeviceptr out, tele;
} args_h;
_Static_assert(sizeof(args_h) == 112, "gc_args layout");
_Static_assert(sizeof(gc_pick) == 8, "gc_pick layout");

static int launch(CUfunction fn, args_h *A, gc_pick *out, int p)
{
    double t0 = now_s();
    uint64_t groups = (uint64_t)A->rows * A->NG;
    size_t ob = (size_t)groups * sizeof(gc_pick);
    if (grow(&d_out, &c_out, ob ? ob : 8)) return -1;
    A->out = d_out; A->tele = d_tele;
    uint64_t tz[8] = {0};
    if (cu.cuMemcpyHtoDAsync(d_tele, tz, sizeof tz, g_st)) return -1;
    unsigned nb = (unsigned)((groups + 3) / 4);
    void *a1[] = {A}, *a2[] = {A, &d_sv};
    if (groups && cu.cuLaunchKernel(fn, nb, 1, 1, 128, 1, 1, 0, g_st, p ? a2 : a1, NULL)) return -1;
    if (cu.cuStreamSynchronize(g_st)) return -1;
    double t1 = now_s();
    uint64_t tl[8];
    if (cu.cuMemcpyDtoHAsync(out, d_out, ob, g_st) || cu.cuMemcpyDtoHAsync(tl, d_tele, sizeof tl, g_st) || cu.cuStreamSynchronize(g_st)) return -1;
    g_t.groups += tl[0]; g_t.cands += tl[1]; g_t.blocks += tl[2]; g_t.exact += tl[3]; g_t.cpu += tl[4];
    g_t.t_kern += t1 - t0; g_t.t_down += now_s() - t1;
    return 0;
}

int gc_upick(const gc_uopt *o, gc_pick *out)
{
    if (!g_ready || cu.cuCtxSetCurrent(g_ctx)) return -1;
    args_h A; memset(&A, 0, sizeof A);
    A.w = d_w; A.bf16 = g_bf16; A.rows = g_rows; A.cols = g_cols; A.NG = (g_cols + 127) / 128;
    A.qmax = o->qmax; A.lo_n = o->lo_n; A.search = o->search; A.lattice = o->lattice; A.neg_alone = o->neg_alone;
    A.clip_n = o->clip_n; A.clip_s = o->clip_s; A.win_lo = o->win_lo; A.win_hi = o->win_hi;
    return launch(g_fu, &A, out, 0);
}

int gc_ppick(const gc_popt *o, const uint16_t *h0, gc_pick *out)
{
    if (!g_ready || cu.cuCtxSetCurrent(g_ctx) || o->nval < 2 || o->nval > 512) return -1;
    args_h A; memset(&A, 0, sizeof A);
    A.w = d_w; A.bf16 = g_bf16; A.rows = g_rows; A.cols = g_cols; A.NG = (g_cols + 127) / 128;
    A.clip_n = o->clip_n; A.clip_s = o->clip_s; A.win_lo = o->win_lo; A.win_hi = o->win_hi;
    A.F.nval = o->nval; A.F.top = o->top; A.F.bot = o->bot; A.F.est = o->est; A.F.inv_unit = o->inv_unit; A.F.vtop = o->vtop;
    float sv[512]; for (int i = 0; i < o->nval; i++) sv[i] = (float)o->sv[i];
    size_t hb = (size_t)g_rows * A.NG * 2;
    if (grow(&d_h0, &c_h0, hb ? hb : 2)) return -1;
    if (cu.cuMemcpyHtoDAsync(d_sv, sv, (size_t)o->nval * 4, g_st) || (hb && cu.cuMemcpyHtoDAsync(d_h0, h0, hb, g_st))) return -1;
    if (cu.cuStreamSynchronize(g_st)) return -1;   /* sv lives on this stack frame */
    A.h0p = d_h0;
    return launch(g_fp, &A, out, 1);
}

void gc_telemetry(gc_tele *t) { *t = g_t; }
