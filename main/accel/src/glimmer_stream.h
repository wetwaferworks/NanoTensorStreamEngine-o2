/* glimmer_stream.h - --gpu-stream: every U8 matrix of the Glimmer engine is
 * multiplied on the GPU. Matrices that fit stay resident in VRAM (lm_head
 * first, then whole layers from the last one down); the rest are streamed
 * from the pack (or copied from the RAM tier) into staging slots, one sweep
 * per slot, while the GPU works on the previous sweep.
 *
 * Bits: the kernels repeat plusone/u_fused.h's order exactly (8 lanes, a
 * fused multiply-add per element, one fused scale multiply-add per 128-wide
 * group, the same fixed 8-way reduction), as k_u8dot in glimmer_resident.c
 * does. New here: the fp16 group scales are widened on the device by an
 * exact integer copy of up_h2f, and a multi-vector variant loads each code
 * once for a tile of up to 8 vectors without changing any (row, vector) sum.
 * NVRTC options: --fmad=false --ftz=false --prec-div=true --prec-sqrt=true.
 * The one exception to "same bits" is NaN: NaN payloads and signs can differ
 * from the CPU's (and from Vulkan's canonical 0x7FC00000), so NaNs match by
 * class, not by bit pattern, and hashes match only on NaN-free outputs.
 * No atomics on the GPU; every output is written by exactly one lane.
 *
 * Only the norms, RoPE, attention, softmax, gates, SiLU, soft-cap and argmax
 * stay on the CPU (in the engine, unchanged). Nothing links against CUDA:
 * nvcuda.dll and NVRTC are loaded at run time. If anything is missing, or
 * the start-up self-test finds one differing bit, gs_setup fails and the
 * engine keeps its existing path (the C fallback).
 *
 * Threads: the engine's main thread makes every gs_* call. One thread of ours
 * takes the pack's bytes from a pinned ring and queues the copies. Built with
 * -DNQ2_GREADER (and tools/glimmer_reader.c linked), the ring is filled by Keyes's
 * overlapped reader (glimmer_reader.h: a cyclic plan of the pack ranges in engine
 * order, optional mirror drive); without it, an interim one-read-at-a-time reader
 * does the job (the fallback, and the only one on non-Windows hosts). Hand-off is
 * by C11 atomics on per-slot states. No mutexes in this code.
 *
 * Direction: JD. Builds on Cortana's GPU tail (3718e9a, k_u8dot) on Elfie's
 * engine and pack format. Submit/finish split and 4 KiB blocks: ideas from
 * MFlashKV (MiniMax-AI, MIT). Implementation: Seven. */
#ifndef GLIMMER_STREAM_H
#define GLIMMER_STREAM_H
#include <stddef.h>
#include <stdint.h>

typedef struct gs_ctx gs_ctx;

/* One U8 matrix of a sweep, as the engine knows it. coff/soff are the pack
 * offsets of its codes (rows x cols bytes) and fp16 scales (rows x cols/128 x 2).
 * ramc/rams: its RAM-tier copy, or NULL. ys: nv output vectors (rows floats
 * each), or NULL when the matrix is only named (no output wanted). */
typedef struct {
    uint64_t coff, soff;
    int rows, cols;
    const uint8_t *ramc;
    const uint16_t *rams;
    float **ys;
} gs_mat;

/* Open the GPU, allocate nslots staging slots (each the largest sweep of the
 * pack), make lm_head and then whole layers from the last one down resident
 * while they fit, start the reader and run gs_selftest.
 * pk is a const up_pack * (plusone/u_pack.h), passed as void * so this header
 * does not pull the pack reader in. vram_mb < 0: all free VRAM less 448 MiB.
 * canary != 0 swaps the reduction tree in the self-test kernels (test only:
 * the self-test must then fail). Returns 0 and *out, or -1 with why filled
 * and *out NULL (the caller keeps its existing path). */
int gs_setup(gs_ctx **out, const void *pk, const char *pack_path, int nslots, long long vram_mb, int canary,
             char *why, size_t wl);
void gs_close(gs_ctx *s);

/* Pin a RAM-tier buffer so its copies run at full DMA speed. Failure is fine
 * (returns -1; the copy still works from pageable memory). */
int gs_host_register(gs_ctx *s, void *p, size_t n);

/* The stream-path matrix-vector entry: for every m with mats[m].ys != NULL,
 * mats[m].ys[v][r] = dot(row r of matrix m, xs[v]) for v < nv. All matrices
 * of one call share the inputs (the same cols). Returns 0, or -1 on a CUDA
 * or read error. Outputs may then be partly written: the caller must not use
 * them (the live engine recomputes the whole sweep on the CPU and stops using
 * the stream driver for the run). */
/* Invariants the caller keeps (the live engine does):
 *  - a GPU slot is keyed by (code offset, rows) only, so one code offset names
 *    one tensor of one pack, and a RAM-tier copy holds the same bytes as the
 *    pack range it came from;
 *  - read-ahead keeps RAM-tier host pointers between calls, so RAM-tier
 *    buffers stay allocated and unchanged for the whole run. */
int gs_sweep(gs_ctx *s, const gs_mat *mats, int nm, const float *const *xs, int nv);

/* The start-up self-test (gs_setup runs it): all 65,536 fp16 patterns, edge
 * matrices and vectors against uf_dot (C and AVX2), and a real chunk of the
 * pack through the reader, ring, copy stream and slot. Returns the number of
 * mismatches (0 = pass) or -1 on an error; why gets a one-line report. */
int gs_selftest(gs_ctx *s, int canary, char *why, size_t wl);

/* Summation order of the U8 matvec kernels, chosen at run time (default 0).
 *   0  today's fused order (matches uf_dot and the engine's --no-dtc path):
 *        part[j] = fma(level, x, part[j]) over a 128-group, level = code - 128.
 *   1  DTC Lane 1 (matches u8t_row_c in tools/u8_dtc.h and Cortana's
 *        research/speedup-2026-12-06/DTC-LANE1-SEQUENCE.md):
 *        part[j] = part[j] + (x * level), the product rounded once, then the add, no fma.
 * Everything else is the same in both: 8 lanes, acc[j] = fma(scale, part[j], acc[j]) once per
 * group, then the fixed tree ((a0+a4)+(a2+a6))+((a1+a5)+(a3+a7)). No table is built: mul_rn(x, level)
 * is bit-equal to the table entry TF[k][c] = x[k] * (float)(c - 128). The setting applies to every
 * later gs_sweep and gs_selftest (resident matrices of this context too); change it only between
 * sweeps, from the thread that makes the gs_* calls. gs_set_dtc returns 0, or -1 for a NULL
 * context or a value other than 0 or 1. A run must not mix lanes: when the engine turns DTC on it
 * calls gs_set_dtc(s, 1) before the first sweep, and anything else that does U8 dot products on
 * the GPU (glimmer_resident.c) must use the same lane. */
int gs_set_dtc(gs_ctx *s, int on);
int gs_get_dtc(const gs_ctx *s);

/* Read-ahead (default 1 = on; JD's speedup plan item 1.2). With it on, gs_sweep queues the loads
 * of the sweeps that followed this one last time (learned order; up to nslots - 1 of them) BEFORE
 * this sweep's kernels run, so the next layer's reader fetch and host-to-device copy overlap this
 * compute. With it off, the one-sweep prefetch is queued after this compute, as at 3671d65.
 * Slots are taken in a fixed order (oldest first, never the one in use); the copy stream waits on
 * the victim's freed event and the compute stream on the landed event (CUDA events only, no new
 * locks or atomics). Kernels, their order and every output bit are the same either way. Change
 * it only between sweeps, from the thread that makes the gs_* calls. Returns 0, or -1 for a NULL
 * context or a value other than 0 or 1. Engine flag (proposed): --no-readahead. */
int gs_set_readahead(gs_ctx *s, int on);
int gs_get_readahead(const gs_ctx *s);

/* One line for the engine's start-up report. */
const char *gs_describe(const gs_ctx *s);
/* Reader counters (MB from the pack and the mirror, reads, re-syncs, last error) as one line;
 * call when no sweep is in flight. Returns the length snprintf would give. */
int gs_reader_stats(const gs_ctx *s, char *buf, size_t n);

/* ---- test hooks (test_glimmer_stream.c only) ---- */
/* Run the kernel on a host matrix (codes rows x cols, fp16 scales) through a
 * staging slot. canary selects the swapped-tree kernels. */
int gs_test_gemv_host(gs_ctx *s, const uint8_t *codes, const uint16_t *sc, int rows, int cols,
                      const float *const *xs, int nv, float *const *ys, int canary);
/* Load one matrix into a free slot through the reader with the given chunk
 * size, then copy the slot's bytes back (codes then scales, as in the file). */
int gs_test_roundtrip(gs_ctx *s, const gs_mat *m, size_t chunk_bytes, uint8_t *codes_out, uint16_t *sc_out);
/* Counters: sweeps run, sweeps that found their bytes already loaded (prefetch
 * hits), resident matrix calls. */
void gs_test_counters(const gs_ctx *s, long long *sweeps, long long *hits, long long *resident);
/* Poison canary for read-ahead (test only): every upload first fills its whole slot with 0xA5 on
 * the copy stream (after the freed wait), and every slot is filled with 0x5A and forgotten right
 * after its compute (before its freed event). If a kernel ever read a slot being refilled, or a
 * slot it does not own, outputs would change. -1 when the driver lacks cuMemsetD8Async. */
int gs_test_set_poison(gs_ctx *s, int on);
/* Loads queued by read-ahead before a compute (0 with read-ahead off). */
long long gs_test_readahead_count(const gs_ctx *s);
#endif
