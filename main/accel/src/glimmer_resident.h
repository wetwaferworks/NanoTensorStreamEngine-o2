/* glimmer_resident.h - keep some U8 weight matrices of the Glimmer engine in
 * GPU memory and take their dot products there (CUDA, research lane).
 *
 * Why a new lane: the existing accel lanes compute dictionary-coded (DTC)
 * tensors, expanded weights with a 256-wide tree sum, bf16 projections and
 * exact int8 x int8 sums. The Glimmer U8 pack is a uniform U-pack (one fp16
 * scale per 128-wide group) with fp32 activations, and the engine's CPU
 * kernel (plusone/u_fused.h) sums in one fixed order. None of the existing
 * kernels sums in that order, so none can give the same bits. This lane
 * repeats u_fused.h's order exactly: per row, 8 lanes, a fused multiply-add
 * per element, one fused scale multiply-add per group, then the same fixed
 * 8-way reduction, compiled with --fmad=false so nothing else is fused.
 * NaN results match by class, not by bit pattern.
 *
 * Nothing links against CUDA: nvcuda.dll and NVRTC are loaded at run time.
 * When either is missing, or VRAM is short, gr_open or gr_alloc fail and the
 * engine keeps those matrices on its pure C path. Only one thread (the
 * engine's main thread) calls into this lane. No locks.
 *
 * Direction: JD. Co-implemented by Cortana, on Elfie's engine and pack format. */
#ifndef GLIMMER_RESIDENT_H
#define GLIMMER_RESIDENT_H
#include <stddef.h>
#include <stdint.h>

typedef struct gr_ctx gr_ctx;

/* 0 on success; otherwise *out is NULL and why says what was missing. */
int gr_open(gr_ctx **out, char *why, size_t wl);
void gr_close(gr_ctx *g);
const char *gr_device(const gr_ctx *g);
size_t gr_free_bytes(gr_ctx *g);

/* Reserve a rows x cols U8 matrix (cols a multiple of 128). Returns a
 * handle >= 0, or -1 when it does not fit (the caller keeps it on the CPU). */
int gr_alloc(gr_ctx *g, int rows, int cols);
/* Copy rows [r0, r0+n): codes as stored in the pack (cols bytes a row) and
 * the group scales already widened to fp32 (cols/128 a row). */
int gr_upload(gr_ctx *g, int h, int r0, int n, const uint8_t *codes, const float *scales);
/* 1 = DTC Lane 1: every weight is "part + (x * level)" (product rounded on its own, then added; no fma),
 * the same sequence as the engine's u8_dtc_free.h; 0 = the default fused multiply-add. Set once per run,
 * before the first gr_gemv. Returns 0, or -1 for a NULL context or another value. */
int gr_set_dtc(gr_ctx *g, int on);
/* ys[v][r] = dot(row r, xs[v]) for every row, v < nv (nv <= GR_MAXV). */
#define GR_MAXV 64
int gr_gemv(gr_ctx *g, int h, const float *const *xs, int nv, float *const *ys);
size_t gr_bytes(const gr_ctx *g, int h);
#endif
