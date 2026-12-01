/* gc_cuda.h - CUDA lane for the Ozaki II scale search (nq2_uconv, pk_mconv). Research, scratch.
 *
 * The GPU answers one question per 128-weight group: which candidate scale the CPU search would keep as the
 * best unclipped scale, and which as the best clipped one (gc_kernels.cu says why the answer is exact). The
 * host then finishes every group with the CPU's own code (u_conv.h uc_quant_row_pk, pk_mconv quant_row), so
 * the packs and logs are the CPU's bytes. A group the kernel cannot settle comes back flagged GC_CPU and the
 * host runs the CPU search for it.
 *
 * The CUDA driver and NVRTC are loaded at run time (no CUDA SDK at build time). Single host thread: every call
 * comes from the converter's main thread, between its parallel CPU phases; nothing is locked.
 * Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX. */
#ifndef GC_CUDA_H
#define GC_CUDA_H
#include <stddef.h>
#include <stdint.h>

/* one group's answer; the layout matches uc_pick in u_conv.h and gc_pick in gc_kernels.cu */
typedef struct { uint16_t hnc, hc; uint8_t snc, sc, flags, pad; } gc_pick;
#define GC_PICK_CLIP 1   /* hc / sc hold a clipped candidate that passed the bound */
#define GC_PICK_CPU 2    /* run the CPU search for this group */

/* U packs (u_conv.h): the fields of uc_opts the search reads */
typedef struct { int qmax, lo_n, search, lattice, neg_alone, clip_n; float clip_s, win_lo, win_hi; } gc_uopt;
/* plus-one packs (pk1.h pk_fmt + pk_mconv mopt) */
typedef struct { int nval; float top, bot, est, inv_unit, vtop; const int *sv; int clip_n; float clip_s, win_lo, win_hi; } gc_popt;

int gc_init(int device, char *why, size_t wl);
const char *gc_device_name(void);
void gc_shutdown(void);
/* upload one tensor (rows x cols fp32, row-major). Sent as bf16 when every value is bf16 (exact), else fp32. */
int gc_set_tensor(const float *w, int rows, int cols);
/* host threads for the upload's bf16 packing (default 1; the converters pass --threads) */
void gc_set_threads(int nt);
/* weights per packed upload chunk (default 16 Mi; the test shrinks it to cross chunk edges; 0 = default) */
void gc_set_chunk(size_t nw);
/* picks for every group of the resident tensor, out[row * NG + group] */
int gc_upick(const gc_uopt *o, gc_pick *out);
int gc_ppick(const gc_popt *o, const uint16_t *h0, gc_pick *out);

/* telemetry, summed since gc_init: groups, candidates screened, 16-weight blocks screened, groups settled by the
 * exact recompute, groups left to the CPU; and seconds in init (driver, NVRTC compile, module load), upload, kernels, download */
typedef struct { uint64_t groups, cands, blocks, exact, cpu, bf16_tensors, fp32_tensors; double t_init, t_up, t_kern, t_down; } gc_tele;
void gc_telemetry(gc_tele *t);
#endif
