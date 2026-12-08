/* glimmer_stream_vk.h - --gpu-stream-vk: the Vulkan twin of glimmer_stream.h,
 * for every GPU with Vulkan 1.2 and 64-bit shader integers. Same plan: lm_head
 * and then whole layers from the last one down stay resident in VRAM; the
 * rest stream from the pack (or the RAM tier) through a host-visible staging
 * ring into device slots, one sweep per slot, on a transfer queue when the
 * device has a second queue, while the compute queue works on the previous
 * sweep. Hand-off is timeline semaphores on the GPU side and C11 atomics on
 * per-slot states on the host side. No mutexes.
 *
 * Bits: the shader (accel/shaders/glimmer_stream_vk.comp) has no float
 * arithmetic at all. It keeps every value as its binary32 bit pattern and
 * does the CPU's fmaf and add in integer arithmetic with one correct
 * round-to-nearest-even, denormals kept, so it repeats plusone/u_fused.h's
 * uf_dot_c order and bits on any driver, whatever its float modes (no
 * contraction, rounding-mode or denormal-flush question can arise; the
 * build checks the SPIR-V declares no float type). NaN results compare by
 * class, not by bit pattern (the shader always returns 0x7FC00000), so hashes
 * match the CPU's only on NaN-free outputs. The start-up self-test (fp16 table, edge shapes, a denormal stress
 * matrix and a real chunk through the async path) refuses on one differing
 * value, and the engine keeps its existing path (the C fallback).
 *
 * Nothing links against Vulkan: vulkan-1.dll / libvulkan.so.1 is loaded at
 * run time through volk (zeux/volk, MIT). Threads: the engine's main thread
 * makes every gsv_* call; one interim reader thread (Keyes's I/O lane
 * replaces it) reads the pack into the ring and submits the copies.
 *
 * Direction: JD (CUDA first, then Vulkan for all GPUs). Builds on the CUDA
 * driver (glimmer_stream.c) and Cortana's k_u8dot order (3718e9a) on Elfie's
 * engine and pack format. Implementation: Seven. */
#ifndef GLIMMER_STREAM_VK_H
#define GLIMMER_STREAM_VK_H
#include <stddef.h>
#include <stdint.h>
#include "glimmer_stream.h"   /* gs_mat: the same matrix description as the CUDA driver */

typedef struct gsv_ctx gsv_ctx;

/* As gs_setup. Device: the first discrete GPU that qualifies (else the first
 * that qualifies), or NTSE_VK_DEVICE=<index>. vram_mb < 0: the device-local
 * heap's free budget less 448 MiB. canary != 0: the self-test runs the
 * swapped-tree pipeline and must fail (test only). Returns 0 and *out, or
 * -1 with why filled and *out NULL (the caller keeps its existing path). */
int gsv_setup(gsv_ctx **out, const void *pk, const char *pack_path, int nslots, long long vram_mb, int canary,
              char *why, size_t wl);
void gsv_close(gsv_ctx *s);

/* RAM-tier buffers: accepted and ignored (returns -1; the copy goes through
 * the staging ring, which is correct, only a memcpy slower). */
int gsv_host_register(gsv_ctx *s, void *p, size_t n);

/* As gs_sweep: 0, -1 on a Vulkan or read error, -2 when the sweep does not
 * fit a slot or the input buffers (the engine keeps its own path for it).
 * The same caller invariants as gs_sweep apply (slot key, RAM-tier lifetime).
 * Poison state is per context, and read-ahead is off on single-queue devices,
 * so the poison-with-read-ahead test mode checks nothing there. */
int gsv_sweep(gsv_ctx *s, const gs_mat *mats, int nm, const float *const *xs, int nv);

/* As gs_selftest, plus a denormal stress matrix. Returns mismatches (0 =
 * pass) or -1 on an error; why gets a one-line report. */
int gsv_selftest(gsv_ctx *s, int canary, char *why, size_t wl);

const char *gsv_describe(const gsv_ctx *s);

/* Summation order of the U8 matvec, chosen at run time (default 0), exactly
 * as gs_set_dtc / gs_get_dtc in glimmer_stream.h:
 *   0  today's fused order (uf_dot, the engine's --no-dtc path):
 *        part[j] = fma(level, x, part[j]).
 *   1  DTC Lane 1 (u8t_row_c in tools/u8_dtc.h, the CUDA _t kernels):
 *        part[j] = part[j] + (x * level), an integer RNE multiply, then the RNE add.
 * Both keep acc[j] = fma(scale, part[j], acc[j]) per group and the tree
 * ((a0+a4)+(a2+a6))+((a1+a5)+(a3+a7)). Each mode is its own pipeline (a
 * specialization constant), so mode 0 runs the same code as before. The
 * setting applies to every later gsv_sweep and gsv_selftest (resident
 * matrices too); change it only between sweeps, from the thread that makes
 * the gsv_* calls. A run must not mix lanes: the engine calls
 * gsv_set_dtc(s, 1) before the first sweep and then gsv_selftest(s, 0, ...),
 * and on a nonzero result uses its other path. Returns 0, or -1 for a NULL
 * context or a value other than 0 or 1. */
int gsv_set_dtc(gsv_ctx *s, int on);
int gsv_get_dtc(const gsv_ctx *s);

/* Read-ahead (default 1 = on), exactly as gs_set_readahead: the loads of the sweeps that followed
 * this one last time are queued before this sweep's compute (off: after it, as at 3671d65). Only
 * when copies have their own queue (gsv_test_threaded); with one queue the loads stay inline and
 * the setting has no effect. Ordering is by the compute and transfer timeline semaphores alone.
 * Bits never change. Returns 0, or -1 for a NULL context or a value other than 0 or 1.
 * Engine flag (proposed): --no-readahead, shared with the CUDA path. */
int gsv_set_readahead(gsv_ctx *s, int on);
int gsv_get_readahead(const gsv_ctx *s);

/* ---- test hooks (test_glimmer_stream_vk.c only) ---- */
int gsv_test_gemv_host(gsv_ctx *s, const uint8_t *codes, const uint16_t *sc, int rows, int cols,
                       const float *const *xs, int nv, float *const *ys, int canary);
int gsv_test_roundtrip(gsv_ctx *s, const gs_mat *m, size_t chunk_bytes, uint8_t *codes_out, uint16_t *sc_out);
void gsv_test_counters(const gsv_ctx *s, long long *sweeps, long long *hits, long long *resident);
/* 1 when copies run on their own queue (reader thread), 0 when inline. */
int gsv_test_threaded(const gsv_ctx *s);
/* As gs_test_set_poison / gs_test_readahead_count: uploads first fill their slot with 0xA5 (ordered
 * after the victim's last use, and before every copy piece by a transfer barrier); used slots are
 * filled with 0x5A and forgotten right after their compute. */
int gsv_test_set_poison(gsv_ctx *s, int on);
long long gsv_test_readahead_count(const gsv_ctx *s);
#endif