
/* ---- GPU-resident matrices (accel/src/glimmer_resident.c) ----
 * The pack is 28 GB and this machine has a 4 GB GPU, so the GPU cannot hold
 * the model. It can hold lm_head and a few whole layers. Those are read from
 * disk once, at start, and every later sweep over them runs on the GPU with
 * the same bits as the C kernel, so each token reads that much less from
 * disk. --no-gpu keeps every matrix on the C path. */
#include "glimmer_resident.h"
static gr_ctx *g_gr = NULL;
static int g_gpu = 1;
static long long g_gpu_mb = -1;      /* --gpu-mb N: VRAM to use; default: all free less 448 MB */
#define GRMAP_MAX 160
static const void *g_grmap_ut[GRMAP_MAX]; static int g_grmap_h[GRMAP_MAX]; static int g_ngrmap = 0;
static int gr_handle_of(const void *ut) {
    for (int i = 0; i < g_ngrmap; i++) if (g_grmap_ut[i] == ut) return g_grmap_h[i];
    return -1;
}
/* drafted-token checking (see generate) and the sealed-block KV file */
#define SPEC_MAX 8
static int g_spec = 4;               /* --spec K: draft up to K tokens from the chat itself; --no-spec = 0 */
static int g_all_logits = 0;         /* forward_pass: logits for every processed position */
static float *g_spec_logits[SPEC_MAX + 1];
static long long g_spec_tried = 0, g_spec_taken = 0, g_spec_passes = 0;
static int g_kv_seal = 0;            /* --kv-seal 8|4: lossy sealed-block KV file; 0 = exact */
