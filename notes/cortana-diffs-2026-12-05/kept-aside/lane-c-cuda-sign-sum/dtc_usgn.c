/* dtc_usgn.c - Lane C (scratch): the sign-sum decomposition on the CUDA DTC lane for a U8 .nq2 pack, measured against
 * the current register-decode kernel k_u8_b<B> (ukern2.cu, unchanged), every projection tensor, the pack opened read-only.
 * Sign-sum (usgn_kern.cu): code c = 2j + s, x*q = TB[k][j] + s*x; TB is K x 128 floats per activation vector in global
 * memory, QN holds nibble partial sums of x, built by k_sgn_tab once per vector. Controls as in dtc_upar: an fp32 dense
 * GEMV on the matrix decoded by u_pack.h up_decode_row, and an fp64 host reference.
 * Pass per tensor and lane: rel L2 vs fp64 <= 1e-6, vs dense <= 1e-6, B = 8 / 5 / 3 passes bit-identical to B = 1, and the
 * 128-thread launch bit-identical to the 256-thread launch. Timing: median of 7, B = 1, real-world (cuEvent), table build
 * and apply reported apart. Also prints registers, static shared memory and resident blocks per SM for both kernels.
 * usage: dtc_usgn --pack U8.nq2 [--tensor i]
 * Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <windows.h>
#include "u_pack.h"
#include "ukern2.h"
#include "usgn_kern.h"
typedef int CUresult; typedef int CUdevice; typedef unsigned long long CUdeviceptr; typedef void *CUcontext, *CUmodule, *CUfunction, *CUstream, *CUevent;
typedef int nvrtcResult; typedef void *nvrtcProgram;
static struct { CUresult (*Init)(unsigned); CUresult (*DeviceGet)(CUdevice *, int); CUresult (*DeviceGetName)(char *, int, CUdevice); CUresult (*DeviceGetAttribute)(int *, int, CUdevice);
    CUresult (*PrimaryCtxRetain)(CUcontext *, CUdevice); CUresult (*CtxSetCurrent)(CUcontext); CUresult (*MemAlloc)(CUdeviceptr *, size_t); CUresult (*MemFree)(CUdeviceptr);
    CUresult (*MemcpyHtoD)(CUdeviceptr, const void *, size_t); CUresult (*MemcpyDtoH)(void *, CUdeviceptr, size_t); CUresult (*MemGetInfo)(size_t *, size_t *);
    CUresult (*ModuleLoadData)(CUmodule *, const void *); CUresult (*ModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*LaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void **, void **);
    CUresult (*CtxSynchronize)(void); CUresult (*EventCreate)(CUevent *, unsigned); CUresult (*EventRecord)(CUevent, CUstream); CUresult (*EventSynchronize)(CUevent);
    CUresult (*EventElapsedTime)(float *, CUevent, CUevent); CUresult (*FuncGetAttribute)(int *, int, CUfunction); CUresult (*Occ)(int *, CUfunction, int, size_t); } cu;
static struct { nvrtcResult (*Create)(nvrtcProgram *, const char *, const char *, int, const char *const *, const char *const *); nvrtcResult (*Compile)(nvrtcProgram, int, const char *const *);
    nvrtcResult (*LogSize)(nvrtcProgram, size_t *); nvrtcResult (*Log)(nvrtcProgram, char *); nvrtcResult (*CubinSize)(nvrtcProgram, size_t *); nvrtcResult (*Cubin)(nvrtcProgram, char *); } rtc;
#define CK(x) do { CUresult r_ = (x); if (r_) { fprintf(stderr, "CUDA error %d at %s:%d (%s)\n", r_, __FILE__, __LINE__, #x); exit(2); } } while (0)
static void *sym(HMODULE h, const char *n) { FARPROC p = GetProcAddress(h, n); if (!p) { fprintf(stderr, "missing %s\n", n); exit(2); } void *v; memcpy(&v, &p, sizeof v); return v; }
#define LD(h, slot, name) do { void *p_ = sym(h, name); memcpy(&slot, &p_, sizeof p_); } while (0)
static int cmpf(const void *a, const void *b) { float x = *(const float *)a, y = *(const float *)b; return x < y ? -1 : x > y; }
static double rel(const float *a, const double *r, size_t n) { double e = 0, d = 0; for (size_t i = 0; i < n; i++) { double t = a[i] - r[i]; e += t * t; d += r[i] * r[i]; } return sqrt(e / (d > 0 ? d : 1)); }
static double relf(const float *a, const float *b, size_t n) { double e = 0, d = 0; for (size_t i = 0; i < n; i++) { double t = (double)a[i] - b[i]; e += t * t; d += (double)b[i] * b[i]; } return sqrt(e / (d > 0 ? d : 1)); }
int main(int argc, char **argv) {
    const char *pk = NULL; int only = -1;
    for (int i = 1; i < argc; i++) { if (!strcmp(argv[i], "--pack") && i + 1 < argc) pk = argv[++i]; else if (!strcmp(argv[i], "--tensor") && i + 1 < argc) only = atoi(argv[++i]); }
    if (!pk) { fprintf(stderr, "usage: dtc_usgn --pack U8.nq2 [--tensor i]\n"); return 2; }
    up_pack P; char why[512]; if (up_open(&P, pk, why, sizeof why)) { fprintf(stderr, "%s\n", why); return 1; }
    if (P.bits != 8) { fprintf(stderr, "dtc_usgn: the sign-sum CUDA lane is written for U8 packs only (got U%d)\n", P.bits); return 2; }
    HMODULE hc = LoadLibraryA("nvcuda.dll"); char rp[1024]; snprintf(rp, sizeof rp, "%s\\bin\\x64\\nvrtc64_130_0.dll", getenv("CUDA_PATH") ? getenv("CUDA_PATH") : "."); HMODULE hr = LoadLibraryExA(rp, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!hc || !hr) { fprintf(stderr, "no CUDA driver / NVRTC\n"); return 2; }
    LD(hc, cu.Init, "cuInit"); LD(hc, cu.DeviceGet, "cuDeviceGet"); LD(hc, cu.DeviceGetName, "cuDeviceGetName"); LD(hc, cu.DeviceGetAttribute, "cuDeviceGetAttribute");
    LD(hc, cu.PrimaryCtxRetain, "cuDevicePrimaryCtxRetain"); LD(hc, cu.CtxSetCurrent, "cuCtxSetCurrent"); LD(hc, cu.MemAlloc, "cuMemAlloc_v2"); LD(hc, cu.MemFree, "cuMemFree_v2");
    LD(hc, cu.MemcpyHtoD, "cuMemcpyHtoD_v2"); LD(hc, cu.MemcpyDtoH, "cuMemcpyDtoH_v2"); LD(hc, cu.MemGetInfo, "cuMemGetInfo_v2"); LD(hc, cu.ModuleLoadData, "cuModuleLoadData");
    LD(hc, cu.ModuleGetFunction, "cuModuleGetFunction"); LD(hc, cu.LaunchKernel, "cuLaunchKernel"); LD(hc, cu.CtxSynchronize, "cuCtxSynchronize"); LD(hc, cu.EventCreate, "cuEventCreate");
    LD(hc, cu.EventRecord, "cuEventRecord"); LD(hc, cu.EventSynchronize, "cuEventSynchronize"); LD(hc, cu.EventElapsedTime, "cuEventElapsedTime"); LD(hc, cu.FuncGetAttribute, "cuFuncGetAttribute"); LD(hc, cu.Occ, "cuOccupancyMaxActiveBlocksPerMultiprocessor");
    LD(hr, rtc.Create, "nvrtcCreateProgram"); LD(hr, rtc.Compile, "nvrtcCompileProgram"); LD(hr, rtc.LogSize, "nvrtcGetProgramLogSize"); LD(hr, rtc.Log, "nvrtcGetProgramLog");
    LD(hr, rtc.CubinSize, "nvrtcGetCUBINSize"); LD(hr, rtc.Cubin, "nvrtcGetCUBIN");
    CUdevice dev; CUcontext ctx; char name[128]; int maj, min; CUevent e0, e1; CK(cu.Init(0)); CK(cu.DeviceGet(&dev, 0)); CK(cu.DeviceGetName(name, 128, dev));
    CK(cu.DeviceGetAttribute(&maj, 75, dev)); CK(cu.DeviceGetAttribute(&min, 76, dev)); CK(cu.PrimaryCtxRetain(&ctx, dev)); CK(cu.CtxSetCurrent(ctx)); CK(cu.EventCreate(&e0, 0)); CK(cu.EventCreate(&e1, 0));
    nvrtcProgram pg; rtc.Create(&pg, nemo_u2_src, "ukern2.cu", 0, NULL, NULL); char arch[48]; snprintf(arch, sizeof arch, "--gpu-architecture=sm_%d%d", maj, min); const char *op[] = { arch, "--std=c++11" };
    if (rtc.Compile(pg, 2, op)) { size_t ls; rtc.LogSize(pg, &ls); char *lg = malloc(ls + 1); rtc.Log(pg, lg); fprintf(stderr, "NVRTC: %s\n", lg); return 2; }
    size_t cs; rtc.CubinSize(pg, &cs); char *cb = malloc(cs); rtc.Cubin(pg, cb); CUmodule mod; CK(cu.ModuleLoadData(&mod, cb));
    CUfunction fk[9], fd; for (int b = 1; b <= 8; b++) { char n[32]; snprintf(n, sizeof n, "k_u%d_b%d", P.bits, b); CK(cu.ModuleGetFunction(&fk[b], mod, n)); } CK(cu.ModuleGetFunction(&fd, mod, "k_dense"));
    nvrtcProgram pg2; rtc.Create(&pg2, nemo_usgn_src, "usgn_kern.cu", 0, NULL, NULL);
    if (rtc.Compile(pg2, 2, op)) { size_t ls; rtc.LogSize(pg2, &ls); char *lg = malloc(ls + 1); rtc.Log(pg2, lg); fprintf(stderr, "NVRTC (sign-sum): %s\n", lg); return 2; }
    size_t cs2; rtc.CubinSize(pg2, &cs2); char *cb2 = malloc(cs2); rtc.Cubin(pg2, cb2); CUmodule mod2; CK(cu.ModuleLoadData(&mod2, cb2));
    CUfunction fs[9], ft; for (int b = 1; b <= 8; b++) { char n[32]; snprintf(n, sizeof n, "k_sgn8_b%d", b); CK(cu.ModuleGetFunction(&fs[b], mod2, n)); } CK(cu.ModuleGetFunction(&ft, mod2, "k_sgn_tab"));
    { int nsm, l2, shsm, shbo; CK(cu.DeviceGetAttribute(&nsm, 16, dev)); CK(cu.DeviceGetAttribute(&l2, 38, dev)); CK(cu.DeviceGetAttribute(&shsm, 81, dev)); CK(cu.DeviceGetAttribute(&shbo, 97, dev));
      printf("device: %d SMs, L2 %d KiB, shared memory %d KiB per SM, %d KiB per block (opt-in)\n", nsm, l2 / 1024, shsm / 1024, shbo / 1024);
      CUfunction fx[3] = {fk[1], fs[1], ft}; const char *nx[3] = {"k_u8_b1 (current)", "k_sgn8_b1 (sign-sum)", "k_sgn_tab (tables)"};
      for (int q = 0; q < 3; q++) { int rg, sh, nb; CK(cu.FuncGetAttribute(&rg, 4, fx[q])); CK(cu.FuncGetAttribute(&sh, 1, fx[q])); CK(cu.Occ(&nb, fx[q], 256, 0));
        printf("occupancy %-22s: %d registers/thread, %d B static shared, %d blocks of 256 per SM = %d warps per SM\n", nx[q], rg, sh, nb, nb * 8); } }
    size_t fr, tot; CK(cu.MemGetInfo(&fr, &tot));
    printf("dtc_upar: U%d pack, generation %016llx, %u tensors; device %s sm_%d%d, card free %.0f / %.0f MiB\n", P.bits, (unsigned long long)P.gen, P.n, name, maj, min, fr / 1048576.0, tot / 1048576.0);
    FILE *f = fopen(pk, "rb"); int pass = 0, ran = 0, spass = 0; uint64_t hall = UP_FNV0, hs = UP_FNV0; double worst_ref = 0, worst_den = 0, tb = 0, tbd = 0, td = 0, tdd = 0, sw_ref = 0, sw_den = 0, tsa = 0, tst = 0;
    for (uint32_t ti = 0; ti < P.n; ti++) {
        if (only >= 0 && (int)ti != only) continue;
        const up_tensor *T = &P.t[ti]; int N = (int)T->rows, K = (int)T->cols, NG = (int)T->ngr, Bm = 8;
        uint8_t *codes = malloc(T->cbytes); uint16_t *sc = malloc(T->sbytes); float *Wd = malloc((size_t)N * K * 4), *X = malloc((size_t)Bm * K * 4);
        _fseeki64(f, (long long)T->coff, SEEK_SET); if (fread(codes, 1, T->cbytes, f) != T->cbytes) { fprintf(stderr, "read\n"); return 1; }
        _fseeki64(f, (long long)T->soff, SEEK_SET); if (fread(sc, 1, T->sbytes, f) != T->sbytes) { fprintf(stderr, "read\n"); return 1; }
        for (int r = 0; r < N; r++) up_decode_row(codes + (size_t)r * NG * 16 * P.bits, sc + (size_t)r * NG, K, P.bits, Wd + (size_t)r * K);
        uint64_t s = 0x9E3779B97F4A7C15ull ^ ti; for (size_t i = 0; i < (size_t)Bm * K; i++) { s = s * 6364136223846793005ull + 1442695040888963407ull; X[i] = (float)((double)(s >> 11) / 9007199254740992.0 * 2.0 - 1.0); }
        double *ref = malloc((size_t)Bm * N * 8);
        for (int b = 0; b < Bm; b++) for (int r = 0; r < N; r++) { double a = 0; const float *w = Wd + (size_t)r * K, *x = X + (size_t)b * K; for (int k = 0; k < K; k++) a += (double)w[k] * x[k]; ref[(size_t)b * N + r] = a; }
        CUdeviceptr dW, dS, dX, dY, dD; CK(cu.MemAlloc(&dW, T->cbytes)); CK(cu.MemAlloc(&dS, T->sbytes)); CK(cu.MemAlloc(&dX, (size_t)Bm * K * 4)); CK(cu.MemAlloc(&dY, (size_t)Bm * N * 4)); CK(cu.MemAlloc(&dD, (size_t)N * K * 4));
        CK(cu.MemcpyHtoD(dW, codes, T->cbytes)); CK(cu.MemcpyHtoD(dS, sc, T->sbytes)); CK(cu.MemcpyHtoD(dX, X, (size_t)Bm * K * 4)); CK(cu.MemcpyHtoD(dD, Wd, (size_t)N * K * 4));
        unsigned grid = (unsigned)(((size_t)N * 32 + 255) / 256);
        float *y1 = malloc((size_t)Bm * N * 4), *yb = malloc((size_t)Bm * N * 4), *yd = malloc((size_t)Bm * N * 4); int inv = 1;
        for (int b = 0; b < Bm; b++) { CUdeviceptr xb = dX + (CUdeviceptr)b * K * 4, yy = dY + (CUdeviceptr)b * N * 4; void *a[] = {&dW, &dS, &xb, &N, &NG, &K, &yy}; CK(cu.LaunchKernel(fk[1], grid, 1, 1, 256, 1, 1, 0, NULL, a, NULL)); }
        CK(cu.CtxSynchronize()); CK(cu.MemcpyDtoH(y1, dY, (size_t)Bm * N * 4));
        int Bs[3] = {8, 5, 3};
        for (int q = 0; q < 3; q++) { int B = Bs[q]; for (int t0 = 0; t0 < Bm; t0 += B) { int bb = Bm - t0 < B ? Bm - t0 : B; CUdeviceptr xb = dX + (CUdeviceptr)t0 * K * 4, yy = dY + (CUdeviceptr)t0 * N * 4; void *a[] = {&dW, &dS, &xb, &N, &NG, &K, &yy}; CK(cu.LaunchKernel(fk[bb], grid, 1, 1, 256, 1, 1, 0, NULL, a, NULL)); }
            CK(cu.CtxSynchronize()); CK(cu.MemcpyDtoH(yb, dY, (size_t)Bm * N * 4)); if (memcmp(yb, y1, (size_t)Bm * N * 4)) inv = 0; }
        { int B = Bm; void *a[] = {&dD, &dX, &N, &K, &B, &dY}; CK(cu.LaunchKernel(fd, grid, 1, 1, 256, 1, 1, 0, NULL, a, NULL)); CK(cu.CtxSynchronize()); CK(cu.MemcpyDtoH(yd, dY, (size_t)Bm * N * 4)); }
        double r_ref = rel(y1, ref, (size_t)Bm * N), r_den = relf(y1, yd, (size_t)Bm * N), r_dref = rel(yd, ref, (size_t)Bm * N);
        /* ---- sign-sum lane ---- */
        int K4 = (K + 3) / 4; CUdeviceptr dTB, dQN; CK(cu.MemAlloc(&dTB, (size_t)Bm * K * 128 * 4)); CK(cu.MemAlloc(&dQN, (size_t)Bm * K4 * 16 * 4));
        { long long nt = (long long)Bm * K * 128; unsigned tg = (unsigned)((nt + 255) / 256); void *a[] = {&dX, &K, &Bm, &dTB, &dQN}; CK(cu.LaunchKernel(ft, tg, 1, 1, 256, 1, 1, 0, NULL, a, NULL)); CK(cu.CtxSynchronize()); }
        float *s1 = malloc((size_t)Bm * N * 4); int sinv = 1;
        for (int b = 0; b < Bm; b++) { CUdeviceptr tbp = dTB + (CUdeviceptr)b * K * 128 * 4, qnp = dQN + (CUdeviceptr)b * K4 * 16 * 4, yy = dY + (CUdeviceptr)b * N * 4; void *a[] = {&dW, &dS, &tbp, &qnp, &N, &NG, &K, &yy}; CK(cu.LaunchKernel(fs[1], grid, 1, 1, 256, 1, 1, 0, NULL, a, NULL)); }
        CK(cu.CtxSynchronize()); CK(cu.MemcpyDtoH(s1, dY, (size_t)Bm * N * 4));
        for (int q = 0; q < 3; q++) { int B = Bs[q]; for (int t0 = 0; t0 < Bm; t0 += B) { int bb = Bm - t0 < B ? Bm - t0 : B; CUdeviceptr tbp = dTB + (CUdeviceptr)t0 * K * 128 * 4, qnp = dQN + (CUdeviceptr)t0 * K4 * 16 * 4, yy = dY + (CUdeviceptr)t0 * N * 4; void *a[] = {&dW, &dS, &tbp, &qnp, &N, &NG, &K, &yy}; CK(cu.LaunchKernel(fs[bb], grid, 1, 1, 256, 1, 1, 0, NULL, a, NULL)); }
            CK(cu.CtxSynchronize()); CK(cu.MemcpyDtoH(yb, dY, (size_t)Bm * N * 4)); if (memcmp(yb, s1, (size_t)Bm * N * 4)) sinv = 0; }
        int slc = 1; { unsigned g128 = (unsigned)(((size_t)N * 32 + 127) / 128); for (int b = 0; b < Bm; b++) { CUdeviceptr tbp = dTB + (CUdeviceptr)b * K * 128 * 4, qnp = dQN + (CUdeviceptr)b * K4 * 16 * 4, yy = dY + (CUdeviceptr)b * N * 4; void *a[] = {&dW, &dS, &tbp, &qnp, &N, &NG, &K, &yy}; CK(cu.LaunchKernel(fs[1], g128, 1, 1, 128, 1, 1, 0, NULL, a, NULL)); }
            CK(cu.CtxSynchronize()); CK(cu.MemcpyDtoH(yb, dY, (size_t)Bm * N * 4)); if (memcmp(yb, s1, (size_t)Bm * N * 4)) slc = 0; }
        double s_ref = rel(s1, ref, (size_t)Bm * N), s_den = relf(s1, yd, (size_t)Bm * N);
        float tsm[7], ttm[7];
        for (int it = 0; it < 7; it++) { void *a[] = {&dW, &dS, &dTB, &dQN, &N, &NG, &K, &dY}; CK(cu.EventRecord(e0, NULL)); CK(cu.LaunchKernel(fs[1], grid, 1, 1, 256, 1, 1, 0, NULL, a, NULL)); CK(cu.EventRecord(e1, NULL)); CK(cu.EventSynchronize(e1)); CK(cu.EventElapsedTime(&tsm[it], e0, e1)); }
        for (int it = 0; it < 7; it++) { int one = 1; long long nt = (long long)K * 128; unsigned tg = (unsigned)((nt + 255) / 256); void *a[] = {&dX, &K, &one, &dTB, &dQN}; CK(cu.EventRecord(e0, NULL)); CK(cu.LaunchKernel(ft, tg, 1, 1, 256, 1, 1, 0, NULL, a, NULL)); CK(cu.EventRecord(e1, NULL)); CK(cu.EventSynchronize(e1)); CK(cu.EventElapsedTime(&ttm[it], e0, e1)); }
        qsort(tsm, 7, 4, cmpf); qsort(ttm, 7, 4, cmpf);
        int sok = sinv && slc && s_ref <= 1e-6 && s_den <= 1e-6; spass += sok; hs = up_fnv(hs, s1, (size_t)Bm * N * 4);
        if (s_ref > sw_ref) sw_ref = s_ref; if (s_den > sw_den) sw_den = s_den; tsa += tsm[3]; tst += ttm[3];
        printf("    sign-sum %s  B-inv %s  128-thread launch %s  rel L2 vs fp64 %.2e  vs dense %.2e  apply %.4f ms  tables %.4f ms (%.1f MiB per vector)\n", sok ? "PASS" : "FAIL", sinv ? "bit-identical" : "DIFFERS", slc ? "bit-identical" : "DIFFERS", s_ref, s_den, tsm[3], ttm[3], (double)K * 128 * 4 / 1048576.0);
        cu.MemFree(dTB); cu.MemFree(dQN); free(s1);
        float tm[7], tdm[7];
        for (int it = 0; it < 7; it++) { void *a[] = {&dW, &dS, &dX, &N, &NG, &K, &dY}; CK(cu.EventRecord(e0, NULL)); CK(cu.LaunchKernel(fk[1], grid, 1, 1, 256, 1, 1, 0, NULL, a, NULL)); CK(cu.EventRecord(e1, NULL)); CK(cu.EventSynchronize(e1)); CK(cu.EventElapsedTime(&tm[it], e0, e1)); }
        for (int it = 0; it < 7; it++) { int B = 1; void *a[] = {&dD, &dX, &N, &K, &B, &dY}; CK(cu.EventRecord(e0, NULL)); CK(cu.LaunchKernel(fd, grid, 1, 1, 256, 1, 1, 0, NULL, a, NULL)); CK(cu.EventRecord(e1, NULL)); CK(cu.EventSynchronize(e1)); CK(cu.EventElapsedTime(&tdm[it], e0, e1)); }
        qsort(tm, 7, 4, cmpf); qsort(tdm, 7, 4, cmpf);
        int ok = inv && r_ref <= 1e-6 && r_den <= 1e-6; pass += ok; ran++; hall = up_fnv(hall, y1, (size_t)Bm * N * 4);
        if (r_ref > worst_ref) worst_ref = r_ref; if (r_den > worst_den) worst_den = r_den;
        tb += (double)(T->cbytes + T->sbytes); td += tm[3]; tbd += (double)N * K * 4; tdd += tdm[3];
        printf("%3u %-44s %5dx%-5d %s  B-inv %s  rel L2 vs fp64 %.2e  vs dense %.2e (dense vs fp64 %.2e)  DTC %.4f ms %.1f GB/s  dense %.4f ms %.1f GB/s\n", ti, T->name, N, K, ok ? "PASS" : "FAIL", inv ? "bit-identical" : "DIFFERS",
            r_ref, r_den, r_dref, tm[3], (T->cbytes + T->sbytes) / (tm[3] * 1e6), tdm[3], (double)N * K * 4 / (tdm[3] * 1e6));
        fflush(stdout);
        cu.MemFree(dW); cu.MemFree(dS); cu.MemFree(dX); cu.MemFree(dY); cu.MemFree(dD); free(codes); free(sc); free(Wd); free(X); free(ref); free(y1); free(yb); free(yd);
    }
    printf("PARITY U%d: %d / %d tensors pass ; worst rel L2 DTC vs fp64 %.2e, DTC vs dense %.2e ; DTC output hash %016llx\n", P.bits, pass, ran, worst_ref, worst_den, (unsigned long long)hall);
    printf("SIGN-SUM U8: %d / %d tensors pass ; worst rel L2 vs fp64 %.2e, vs dense %.2e ; output hash %016llx\n", spass, ran, sw_ref, sw_den, (unsigned long long)hs);
    printf("TOTAL sign-sum B=1 over all tensors: apply %.1f ms + tables %.1f ms = %.1f ms against the current kernel's %.1f ms (%.2fx) ; apply alone %.2fx\n", tsa, tst, tsa + tst, td, (tsa + tst) / td, tsa / td);
    printf("TOTAL DTC B=1 over all tensors: %.1f ms, %.1f GB/s on packed bytes ; dense fp32 GEMV: %.1f ms, %.1f GB/s ; DTC is %.2fx faster\n", td, tb / (td * 1e6), tdd, tbd / (tdd * 1e6), tdd / td);
    return pass == ran && spass == ran ? 0 : 3;
}
