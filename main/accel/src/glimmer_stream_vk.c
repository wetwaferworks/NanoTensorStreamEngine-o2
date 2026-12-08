/* glimmer_stream_vk.c - see glimmer_stream_vk.h. */
#define _FILE_OFFSET_BITS 64
#include "glimmer_stream_vk.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include <pthread.h>
#include <fcntl.h>
#ifdef _WIN32
#include <windows.h>
#include "win_pread.h"
static void gv_relax(int *spins) { if (++*spins < 20000) SwitchToThread(); else Sleep(1); }
#else
#include <unistd.h>
#include <sched.h>
#include <time.h>
static void gv_relax(int *spins) { if (++*spins < 20000) sched_yield(); else { struct timespec t = { 0, 1000000 }; nanosleep(&t, NULL); } }
#endif
#include "volk.h"
#include "plusone/u_fused.h"
#include "u8_dtc.h"            /* DTC Lane 1 reference: the engine's u8t_row_c / u8t_row */
#include "glimmer_stream_vk_spv.h"   /* gsv_spv[]: SPIR-V of shaders/glimmer_stream_vk.comp, made by the build */

#define GV_KEEP ((size_t)448 << 20)
#define GV_TV 64                 /* vectors per upload */
#define GV_MAXRES 512
#define GV_MAXSLOT 4
#define GV_MAXM 8
#define GV_RING_N 64
#define GV_CCAP ((size_t)4 << 20) /* ring chunk: one 4 MB read */
#define GV_MAXENT 1024
#define GV_AL 256
#define GV_WG 256                /* shader local_size_x: 32 rows x 8 lanes */

typedef struct { VkBuffer b; VkDeviceMemory m; VkDeviceSize size; uint8_t *map; VkDescriptorSet ds; } gv_buf;
typedef struct { gv_buf buf; size_t soff; uint64_t coff; int rows, cols; } gv_res;
typedef struct { uint64_t foff; size_t len, dst; const void *host; } gv_seg;
enum { SL_FREE = 0, SL_REQ = 1, SL_LANDED = 2 };
typedef struct {
    gv_buf buf;
    _Atomic int state;
    int err;                  /* written by the reader before LANDED */
    long long seq;
    int nseg; gv_seg seg[2 * GV_MAXM];
    size_t chunk;
    uint64_t freed_val;       /* compute timeline value of the last use (0: none) */
    uint64_t wait_val;        /* freed_val when the load was requested */
    uint64_t landed_val;      /* transfer timeline value when the bytes are in */
    int poison;               /* test only: fill the whole slot with 0xA5 before the upload */
    int nk; uint64_t kcoff[GV_MAXM]; int krows[GV_MAXM];
    size_t moff_c[GV_MAXM], moff_s[GV_MAXM];
} gv_slot;
typedef struct { int ns; gs_mat m[GV_MAXM]; int next; } gv_ent;
typedef struct { uint32_t coff_w, soff_w, rows, cols, nv, y_off; } gv_pc;

struct gsv_ctx {
    VkInstance inst; VkPhysicalDevice pd; VkDevice dev;
    uint32_t qf_c, qf_x; VkQueue qc, qx; int threaded;
    VkCommandPool pool_c, pool_x; VkCommandBuffer cb_c, cb_ring[GV_RING_N];
    VkSemaphore tl_c, tl_x; uint64_t v_c, v_x, ring_val[GV_RING_N]; int ring_next;
    VkShaderModule sm; VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline p_dot, p_dotc, p_h2f, p_dot_t, p_dotc_t;   /* _t: DTC Lane 1 */
    int dtc;                                                /* 0 = fma sequence (default), 1 = DTC Lane 1; gsv_set_dtc */
    int ra, poison, pz_next;                                /* read-ahead (default 1); poison test; pz_next: loader-side poison step (2 fill, 1 barrier) */
    long long n_ra;                                         /* read-ahead loads queued before a compute */
    VkDescriptorPool dp;
    gv_buf ring, dX, dY, hX, hY; uint8_t *ringp; VkDeviceSize ring_off; size_t xcap, ycap;  /* caps in floats */
    gv_slot sl[GV_MAXSLOT]; int nslots; size_t slot_bytes; long long seq;
    gv_res res[GV_MAXRES]; int nres, res_lm, res_layers, res_first, layers;
    pthread_t th; int th_on; _Atomic int run;
#ifdef _WIN32
    HANDLE fh;
#else
    int fdd;
#endif
    int fd_ref;
    const up_pack *pk;
    gv_ent ent[GV_MAXENT]; int nent, last_ent;
    long long n_sweeps, n_hits, n_res;
    size_t used, freeb; int have_budget;
    VkDeviceSize max_range, max_alloc; uint32_t max_groups;
    char name[256], desc[1024];
};

/* ---------------- Vulkan basics ---------------- */
static int gv_mtype(gsv_ctx *s, uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) {
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(s->pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((bits >> i & 1u) && (mp.memoryTypes[i].propertyFlags & want) == want && !(mp.memoryTypes[i].propertyFlags & avoid)) return (int)i;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((bits >> i & 1u) && (mp.memoryTypes[i].propertyFlags & want) == want) return (int)i;
    return -1;
}
static void gv_buf_free(gsv_ctx *s, gv_buf *B) {
    if (B->map) vkUnmapMemory(s->dev, B->m);
    if (B->b) vkDestroyBuffer(s->dev, B->b, NULL);
    if (B->m) vkFreeMemory(s->dev, B->m, NULL);
    memset(B, 0, sizeof *B);
}
/* kind 0: device-local; 1: host-visible upload; 2: host-visible readback */
static int gv_buf_make(gsv_ctx *s, gv_buf *B, VkDeviceSize size, VkBufferUsageFlags use, int kind) {
    memset(B, 0, sizeof *B);
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    uint32_t fam[2] = { s->qf_c, s->qf_x };
    bi.size = size; bi.usage = use;
    if (s->qf_c != s->qf_x) { bi.sharingMode = VK_SHARING_MODE_CONCURRENT; bi.queueFamilyIndexCount = 2; bi.pQueueFamilyIndices = fam; }
    else bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(s->dev, &bi, NULL, &B->b) != VK_SUCCESS) { B->b = VK_NULL_HANDLE; return -1; }
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(s->dev, B->b, &mr);
    int t;
    if (kind == 0) t = gv_mtype(s, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    else if (kind == 1) t = gv_mtype(s, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    else {
        t = gv_mtype(s, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (t < 0) t = gv_mtype(s, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }
    if (t < 0) { gv_buf_free(s, B); return -1; }
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = mr.size; ai.memoryTypeIndex = (uint32_t)t;
    if (vkAllocateMemory(s->dev, &ai, NULL, &B->m) != VK_SUCCESS) { B->m = VK_NULL_HANDLE; gv_buf_free(s, B); return -1; }
    if (vkBindBufferMemory(s->dev, B->b, B->m, 0) != VK_SUCCESS) { gv_buf_free(s, B); return -1; }
    if (kind) { void *p = NULL; if (vkMapMemory(s->dev, B->m, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) { gv_buf_free(s, B); return -1; } B->map = (uint8_t *)p; }
    B->size = size;
    return 0;
}
/* one descriptor set per weight buffer: weights, the input vectors, the outputs */
static int gv_ds(gsv_ctx *s, gv_buf *B) {
    VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    ai.descriptorPool = s->dp; ai.descriptorSetCount = 1; ai.pSetLayouts = &s->dsl;
    if (vkAllocateDescriptorSets(s->dev, &ai, &B->ds) != VK_SUCCESS) { B->ds = VK_NULL_HANDLE; return -1; }
    VkDescriptorBufferInfo bi[3] = { { B->b, 0, VK_WHOLE_SIZE }, { s->dX.b, 0, VK_WHOLE_SIZE }, { s->dY.b, 0, VK_WHOLE_SIZE } };
    VkWriteDescriptorSet w[3]; memset(w, 0, sizeof w);
    for (int i = 0; i < 3; i++) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[i].dstSet = B->ds; w[i].dstBinding = (uint32_t)i;
        w[i].descriptorCount = 1; w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(s->dev, 3, w, 0, NULL);
    return 0;
}
static int gv_wait(gsv_ctx *s, VkSemaphore sem, uint64_t val) {
    VkSemaphoreWaitInfo wi = { VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
    wi.semaphoreCount = 1; wi.pSemaphores = &sem; wi.pValues = &val;
    return vkWaitSemaphores(s->dev, &wi, UINT64_MAX) == VK_SUCCESS ? 0 : -1;
}
/* submit cb to queue q: wait on wsem >= wval (when wval), signal ssem = ++*sval */
static int gv_submit(VkQueue q, VkCommandBuffer cb, VkSemaphore wsem, uint64_t wval, VkSemaphore ssem, uint64_t *sval) {
    uint64_t sig = *sval + 1;
    VkTimelineSemaphoreSubmitInfo ti = { VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO };
    ti.waitSemaphoreValueCount = wval ? 1u : 0u; ti.pWaitSemaphoreValues = &wval;
    ti.signalSemaphoreValueCount = 1; ti.pSignalSemaphoreValues = &sig;
    VkPipelineStageFlags ws = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.pNext = &ti;
    si.waitSemaphoreCount = wval ? 1u : 0u; si.pWaitSemaphores = &wsem; si.pWaitDstStageMask = &ws;
    si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    si.signalSemaphoreCount = 1; si.pSignalSemaphores = &ssem;
    if (vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) return -1;
    *sval = sig;
    return 0;
}
static void gv_barrier(VkCommandBuffer cb, VkPipelineStageFlags src, VkAccessFlags sa, VkPipelineStageFlags dst, VkAccessFlags da) {
    VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    mb.srcAccessMask = sa; mb.dstAccessMask = da;
    vkCmdPipelineBarrier(cb, src, dst, 0, 1, &mb, 0, NULL, 0, NULL);
}

/* ---------------- the pack file (interim reader; Keyes's I/O lane replaces it) ---------------- */
static int gv_file_open(gsv_ctx *s, const char *path) {
#ifdef _WIN32
    s->fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, NULL);
    if (s->fh == INVALID_HANDLE_VALUE) return -1;
#else
    s->fdd = open(path, O_RDONLY); if (s->fdd < 0) return -1;
#endif
    s->fd_ref = open(path, O_RDONLY);
    return s->fd_ref < 0 ? -1 : 0;
}
/* aligned unbuffered read: off and n multiples of 4096, buf 4096-aligned */
static long long gv_file_read(gsv_ctx *s, void *buf, uint64_t off, size_t n) {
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
static int gv_read_piece(gsv_ctx *s, int idx, uint64_t foff, size_t n, size_t *delta) {
    uint64_t ao = foff & ~4095ull; size_t d = (size_t)(foff - ao), rsz = (d + n + 4095) & ~(size_t)4095;
    long long got = gv_file_read(s, s->ringp + (size_t)idx * GV_CCAP, ao, rsz);
    if (got < (long long)(d + n)) return -1;
    *delta = d; return 0;
}
/* one piece through ring chunk idx: n bytes of the file at foff (or of host
 * memory) to dst+doff on the transfer queue, after compute value wait_c */
static int gv_piece(gsv_ctx *s, VkBuffer dst, VkDeviceSize doff, const void *host, uint64_t foff, size_t n, uint64_t wait_c) {
    int idx = s->ring_next; s->ring_next = (idx + 1) % GV_RING_N;
    if (s->ring_val[idx] && gv_wait(s, s->tl_x, s->ring_val[idx])) return -1;
    size_t d = 0;
    if (host) memcpy(s->ringp + (size_t)idx * GV_CCAP, host, n);
    else if (gv_read_piece(s, idx, foff, n, &d)) return -2;
    VkCommandBuffer cb = s->cb_ring[idx];
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) return -1;
    if (s->pz_next) {   /* poison test: the first piece of a load fills the slot; every piece is ordered after it */
        if (s->pz_next == 2) {
            gv_barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            vkCmdFillBuffer(cb, dst, 0, VK_WHOLE_SIZE, 0xA5A5A5A5u);
            s->pz_next = 1;
        }
        gv_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    VkBufferCopy c = { s->ring_off + (VkDeviceSize)idx * GV_CCAP + d, doff, n };
    vkCmdCopyBuffer(cb, s->ring.b, dst, 1, &c);
    if (vkEndCommandBuffer(cb) != VK_SUCCESS) return -1;
    if (gv_submit(s->qx, cb, s->tl_c, wait_c, s->tl_x, &s->v_x)) return -1;
    s->ring_val[idx] = s->v_x;
    return 0;
}
/* a whole range; every piece waits on wait_c (submissions on one queue are not ordered) */
static int gv_copy_range(gsv_ctx *s, VkBuffer dst, size_t dpos, const void *host, uint64_t foff, size_t len, size_t chunk, uint64_t wait_c) {
    size_t pos = 0;
    while (pos < len) {
        size_t n; int r;
        if (host) {
            n = len - pos; if (n > GV_CCAP) n = GV_CCAP;
            r = gv_piece(s, dst, dpos + pos, (const uint8_t *)host + pos, 0, n, wait_c);
        } else {
            uint64_t fo = foff + pos; size_t d0 = (size_t)(fo & 4095ull);
            n = chunk - d0; if (n > len - pos) n = len - pos;
            r = gv_piece(s, dst, dpos + pos, NULL, fo, n, wait_c);
        }
        if (r) return r;
        pos += n;
    }
    return 0;
}
static int gv_load_slot(gsv_ctx *s, gv_slot *L) {
    s->pz_next = L->poison ? 2 : 0;
    for (int i = 0; i < L->nseg; i++) {
        const gv_seg *g = &L->seg[i];
        int r = gv_copy_range(s, L->buf.b, g->dst, g->host, g->foff, g->len, L->chunk, L->wait_val);
        if (r) { s->pz_next = 0; return r; }
    }
    s->pz_next = 0;
    L->landed_val = s->v_x;   /* a signal covers every earlier submission on the queue */
    return 0;
}
static void *gv_reader(void *arg) {
    gsv_ctx *s = (gsv_ctx *)arg;
    int spins = 0;
    while (atomic_load_explicit(&s->run, memory_order_acquire)) {
        int pick = -1; long long best = 0;
        for (int i = 0; i < s->nslots; i++)
            if (atomic_load_explicit(&s->sl[i].state, memory_order_acquire) == SL_REQ && (pick < 0 || s->sl[i].seq < best)) { pick = i; best = s->sl[i].seq; }
        if (pick < 0) { gv_relax(&spins); continue; }
        spins = 0;
        gv_slot *L = &s->sl[pick];
        L->err = gv_load_slot(s, L);
        atomic_store_explicit(&L->state, SL_LANDED, memory_order_release);
    }
    return NULL;
}

/* ---------------- slots ---------------- */
static size_t gv_al(size_t x) { return (x + GV_AL - 1) & ~(size_t)(GV_AL - 1); }
static size_t gv_layout(const gs_mat *m, int n, size_t *oc, size_t *os) {
    size_t off = 0;
    for (int i = 0; i < n; i++) {
        size_t cb = (size_t)m[i].rows * m[i].cols, sb = (size_t)m[i].rows * (m[i].cols / UP_G) * 2;
        if (oc) oc[i] = off;
        off = gv_al(off + cb);
        if (os) os[i] = off;
        off = gv_al(off + sb);
    }
    return off;
}
static int gv_key_eq(const gv_slot *L, const gs_mat *m, int n) {
    if (L->nk != n) return 0;
    for (int i = 0; i < n; i++) if (L->kcoff[i] != m[i].coff || L->krows[i] != m[i].rows) return 0;
    return 1;
}
static int gv_wait_not_req(gv_slot *L) {
    int spins = 0;
    while (atomic_load_explicit(&L->state, memory_order_acquire) == SL_REQ) gv_relax(&spins);
    return L->err ? -1 : 0;
}
/* the main thread may use the transfer queue and ring itself only while no slot is requested */
static void gv_reader_idle(gsv_ctx *s) { for (int i = 0; i < s->nslots; i++) gv_wait_not_req(&s->sl[i]); }
static int gv_request(gsv_ctx *s, gv_slot *L, const gs_mat *m, int n, size_t chunk) {
    if (gv_layout(m, n, L->moff_c, L->moff_s) > s->slot_bytes) return -2;
    L->nk = n; L->nseg = 0;
    for (int i = 0; i < n; i++) {
        size_t cb = (size_t)m[i].rows * m[i].cols, sb = (size_t)m[i].rows * (m[i].cols / UP_G) * 2;
        L->kcoff[i] = m[i].coff; L->krows[i] = m[i].rows;
        gv_seg *c = &L->seg[L->nseg++], *g = &L->seg[L->nseg++];
        c->foff = m[i].coff; c->len = cb; c->dst = L->moff_c[i]; c->host = m[i].ramc;
        g->foff = m[i].soff; g->len = sb; g->dst = L->moff_s[i]; g->host = m[i].rams;
        if (!m[i].ramc || !m[i].rams) c->host = g->host = NULL;
    }
    L->chunk = chunk; L->wait_val = L->freed_val; L->err = 0; L->poison = s->poison;
    L->seq = ++s->seq;
    if (!s->threaded) {            /* one queue only: load inline */
        L->err = gv_load_slot(s, L);
        atomic_store_explicit(&L->state, SL_LANDED, memory_order_release);
        return L->err ? -1 : 0;
    }
    atomic_store_explicit(&L->state, SL_REQ, memory_order_release);
    return 0;
}
static gv_slot *gv_victim(gsv_ctx *s, const gv_slot *avoid, int may_wait) {
    gv_slot *v = NULL;
    for (int i = 0; i < s->nslots; i++) {
        gv_slot *L = &s->sl[i];
        if (L == avoid) continue;
        int st = atomic_load_explicit(&L->state, memory_order_acquire);
        if (st == SL_REQ) continue;
        if (st == SL_FREE || L->nk == 0) return L;
        if (!v || L->seq < v->seq) v = L;
    }
    if (v || !may_wait) return v;
    for (int i = 0; i < s->nslots; i++) {
        gv_slot *L = &s->sl[i];
        if (L == avoid) continue;
        if (!v || L->seq < v->seq) v = L;
    }
    if (v) gv_wait_not_req(v);
    return v;
}
static gv_slot *gv_victim_keep(gsv_ctx *s, gv_slot *const *keep, int nkeep) {
    gv_slot *v = NULL;
    for (int i = 0; i < s->nslots; i++) {
        gv_slot *L = &s->sl[i]; int kept = 0;
        for (int k = 0; k < nkeep; k++) kept |= keep[k] == L;
        if (kept || atomic_load_explicit(&L->state, memory_order_acquire) == SL_REQ) continue;
        if (atomic_load_explicit(&L->state, memory_order_acquire) == SL_FREE || L->nk == 0) return L;
        if (!v || L->seq < v->seq) v = L;
    }
    return v;
}
/* Read-ahead (gsv_set_readahead; only with a copy queue of its own): before sweep cur computes in
 * slot L, queue the loads of the sweeps that followed it last time, up to nslots - 1, into slots
 * other than L. Each load's transfer submissions wait on the compute timeline value of the victim's
 * last use (freed_val), and the compute submission waits on the transfer value that covers its
 * bytes (landed_val): timeline semaphores only, no new locks or atomics. */
static void gv_readahead(gsv_ctx *s, int cur, gv_slot *L);
static int gv_ent_find(gsv_ctx *s, const gs_mat *m, int n, int add) {
    for (int e = 0; e < s->nent; e++) {
        gv_ent *E = &s->ent[e];
        if (E->ns != n) continue;
        int ok = 1; for (int i = 0; i < n && ok; i++) ok = E->m[i].coff == m[i].coff && E->m[i].rows == m[i].rows;
        if (ok) return e;
    }
    if (!add || s->nent >= GV_MAXENT) return -1;
    gv_ent *E = &s->ent[s->nent]; E->ns = n; E->next = -1;
    for (int i = 0; i < n; i++) { E->m[i] = m[i]; E->m[i].ys = NULL; }
    return s->nent++;
}
static void gv_readahead(gsv_ctx *s, int cur, gv_slot *L) {
    gv_slot *keep[GV_MAXSLOT]; int nkeep = 0; keep[nkeep++] = L;
    int e = s->ent[cur].next;
    for (int d = 0; d < s->nslots - 1 && e >= 0 && e != cur; d++) {
        gv_ent *N = &s->ent[e]; gv_slot *H = NULL;
        for (int i = 0; i < s->nslots && !H; i++) if (s->sl[i].nk && gv_key_eq(&s->sl[i], N->m, N->ns)) H = &s->sl[i];
        if (!H) {
            H = gv_victim_keep(s, keep, nkeep);
            if (!H || gv_request(s, H, N->m, N->ns, GV_CCAP)) break;
            s->n_ra++;
        }
        keep[nkeep++] = H;
        e = N->next;
    }
}
/* ---------------- compute ---------------- */
static int gv_begin(VkCommandBuffer cb) {
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    return vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS ? 0 : -1;
}
static int gv_run(gsv_ctx *s, int n, gv_buf *const *bufs, const size_t *co, const size_t *so, const int *rows, float **const *ys,
                  int cols, const float *const *xs, int nv, int canary, uint64_t wait_x) {
    size_t R = 0; for (int m = 0; m < n; m++) R += (size_t)rows[m];
    if (!R || nv < 1) return 0;
    int tile = GV_TV; while (tile > 1 && (size_t)tile * R > s->ycap) tile--;
    if ((size_t)tile * R > s->ycap || (size_t)tile * cols > s->xcap) return -2;
    for (int m = 0; m < n; m++) if (((size_t)rows[m] * 8 + GV_WG - 1) / GV_WG > s->max_groups) return -2;
    for (int m = 0; m < n; m++) if ((uint64_t)co[m] / 4 > UINT32_MAX || (uint64_t)so[m] / 4 > UINT32_MAX) return -2;   /* push constants are 32-bit word offsets */
    VkPipeline pp = s->dtc ? (canary ? s->p_dotc_t : s->p_dot_t) : (canary ? s->p_dotc : s->p_dot);
    VkCommandBuffer cb = s->cb_c;
    for (int v0 = 0; v0 < nv; v0 += tile) {
        int k = nv - v0 < tile ? nv - v0 : tile;
        for (int v = 0; v < k; v++) memcpy(s->hX.map + (size_t)v * cols * 4, xs[v0 + v], (size_t)cols * 4);
        if (gv_begin(cb)) return -1;
        VkBufferCopy cx = { 0, 0, (VkDeviceSize)k * cols * 4 };
        vkCmdCopyBuffer(cb, s->hX.b, s->dX.b, 1, &cx);
        gv_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pp);
        size_t off = 0;
        for (int m = 0; m < n; m++) {
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl, 0, 1, &bufs[m]->ds, 0, NULL);
            gv_pc pc = { (uint32_t)(co[m] / 4), (uint32_t)(so[m] / 4), (uint32_t)rows[m], (uint32_t)cols, (uint32_t)k, (uint32_t)off };
            vkCmdPushConstants(cb, s->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            vkCmdDispatch(cb, (uint32_t)(((size_t)rows[m] * 8 + GV_WG - 1) / GV_WG), 1, 1);
            off += (size_t)k * rows[m];
        }
        gv_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy cy = { 0, 0, (VkDeviceSize)off * 4 };
        vkCmdCopyBuffer(cb, s->dY.b, s->hY.b, 1, &cy);
        gv_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        if (vkEndCommandBuffer(cb) != VK_SUCCESS) return -1;
        if (gv_submit(s->qc, cb, s->tl_x, wait_x, s->tl_c, &s->v_c) || gv_wait(s, s->tl_c, s->v_c)) return -1;
        off = 0;
        for (int m = 0; m < n; m++) {
            for (int v = 0; v < k; v++) memcpy(ys[m][v0 + v], s->hY.map + (off + (size_t)v * rows[m]) * 4, (size_t)rows[m] * 4);
            off += (size_t)k * rows[m];
        }
    }
    return 0;
}
/* device bytes back to the host through the readback buffer (tests) */
static int gv_readback(gsv_ctx *s, gv_buf *B, size_t off, size_t len, void *dst, uint64_t wait_x) {
    size_t cap = s->ycap * 4, pos = 0;
    while (pos < len) {
        size_t n = len - pos < cap ? len - pos : cap;
        if (gv_begin(s->cb_c)) return -1;
        VkBufferCopy c = { off + pos, 0, n };
        vkCmdCopyBuffer(s->cb_c, B->b, s->hY.b, 1, &c);
        gv_barrier(s->cb_c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        if (vkEndCommandBuffer(s->cb_c) != VK_SUCCESS) return -1;
        if (gv_submit(s->qc, s->cb_c, s->tl_x, wait_x, s->tl_c, &s->v_c) || gv_wait(s, s->tl_c, s->v_c)) return -1;
        memcpy((uint8_t *)dst + pos, s->hY.map, n);
        pos += n;
    }
    return 0;
}
static int gv_find_res(const gsv_ctx *s, const gs_mat *m) {
    for (int i = 0; i < s->nres; i++)
        if (s->res[i].coff == m->coff && s->res[i].rows == m->rows && s->res[i].cols == m->cols) return i;
    return -1;
}
static int gv_sweep_impl(gsv_ctx *s, const gs_mat *mats, int nm, const float *const *xs, int nv, int canary, int learn, int force) {
    if (!s || nm < 1 || nm > GV_MAXM) return -1;
    int cols = mats[0].cols;
    for (int m = 0; m < nm; m++) if (mats[m].cols != cols || cols % UP_G || mats[m].rows < 1) return -2;
    {   /* refuse what gv_run cannot take (its tile-of-1 and group-count tests) before anything is streamed (Keyes's review M2) */
        size_t R = 0;
        for (int m = 0; m < nm; m++) if (mats[m].ys) {
            R += (size_t)mats[m].rows;
            if (((size_t)mats[m].rows * 8 + GV_WG - 1) / GV_WG > s->max_groups) return -2;
        }
        if (R && nv >= 1 && (R > s->ycap || (size_t)cols > s->xcap)) return -2;
    }
    int ri[GV_MAXM]; gs_mat st[GV_MAXM]; int ns = 0;
    for (int m = 0; m < nm; m++) { ri[m] = force ? -1 : gv_find_res(s, &mats[m]); if (ri[m] < 0) st[ns++] = mats[m]; }
    gv_slot *L = NULL; int cur = -1;
    if (ns) {
        if (gv_layout(st, ns, NULL, NULL) > s->slot_bytes) return -2;
        for (int i = 0; i < s->nslots && !L; i++) if (s->sl[i].nk && gv_key_eq(&s->sl[i], st, ns) && atomic_load_explicit(&s->sl[i].state, memory_order_acquire) != SL_FREE) L = &s->sl[i];
        if (L) s->n_hits++;
        else {
            L = gv_victim(s, NULL, 1);
            if (!L) return -1;
            int r = gv_request(s, L, st, ns, GV_CCAP); if (r) return r;
        }
        if (gv_wait_not_req(L)) return -1;
        if (learn) {
            cur = gv_ent_find(s, st, ns, 1);
            if (cur >= 0 && s->last_ent >= 0) s->ent[s->last_ent].next = cur;
            s->last_ent = cur;
        }
        if (s->ra && s->threaded && learn && cur >= 0) gv_readahead(s, cur, L);   /* overlap the next loads with this compute */
    }
    gv_buf *bp[GV_MAXM]; size_t co[GV_MAXM], so[GV_MAXM]; int rows[GV_MAXM]; float **ys[GV_MAXM]; int n = 0, j = 0;
    for (int m = 0; m < nm; m++) {
        int sidx = -1;
        if (ri[m] < 0) sidx = j++;
        if (!mats[m].ys) continue;
        if (ri[m] >= 0) { bp[n] = &s->res[ri[m]].buf; co[n] = 0; so[n] = s->res[ri[m]].soff; s->n_res++; }
        else { bp[n] = &L->buf; co[n] = L->moff_c[sidx]; so[n] = L->moff_s[sidx]; }
        rows[n] = mats[m].rows; ys[n] = mats[m].ys; n++;
    }
    int r = gv_run(s, n, bp, co, so, rows, ys, cols, xs, nv, canary, L ? L->landed_val : 0);
    if (L && s->poison && !r) {    /* test only: the used slot is spoiled and forgotten before it is freed */
        if (gv_begin(s->cb_c)) r = -1;
        else {
            vkCmdFillBuffer(s->cb_c, L->buf.b, 0, VK_WHOLE_SIZE, 0x5A5A5A5Au);
            if (vkEndCommandBuffer(s->cb_c) != VK_SUCCESS || gv_submit(s->qc, s->cb_c, s->tl_c, s->v_c, s->tl_c, &s->v_c) || gv_wait(s, s->tl_c, s->v_c)) r = -1;
        }
        L->nk = 0;
    }
    if (L) L->freed_val = s->v_c;
    if (r) return r;
    s->n_sweeps++;
    /* read-ahead off: prefetch the sweep that came after this one last time, after this compute (3671d65) */
    if (!s->ra && s->threaded && learn && cur >= 0 && s->ent[cur].next >= 0) {
        gv_ent *N = &s->ent[s->ent[cur].next]; int have = 0;
        for (int i = 0; i < s->nslots && !have; i++) have = s->sl[i].nk && gv_key_eq(&s->sl[i], N->m, N->ns);
        if (!have) { gv_slot *V = gv_victim(s, L, 0); if (V) gv_request(s, V, N->m, N->ns, GV_CCAP); }
    }
    return 0;
}
int gsv_sweep(gsv_ctx *s, const gs_mat *mats, int nm, const float *const *xs, int nv) {
    return gv_sweep_impl(s, mats, nm, xs, nv, 0, 1, 0);
}

/* ---------------- residency ---------------- */
static const char *const GV_LAYER_MATS[8] = { "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                              "self_attn.gate_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" };
static const up_tensor *gv_lt(const up_pack *P, int L, int k) {
    char nm[160]; snprintf(nm, sizeof nm, "model.language_model.layers.%d.%s.weight", L, GV_LAYER_MATS[k]);
    return up_find(P, nm);
}
static size_t gv_tbytes(const up_tensor *u) { return gv_al((size_t)u->rows * u->cols) + (size_t)u->rows * (u->cols / UP_G) * 2; }
static int gv_put(gsv_ctx *s, const up_tensor *u) {
    if (s->nres >= GV_MAXRES) return -1;
    gv_res *R = &s->res[s->nres];
    size_t cb = (size_t)u->rows * u->cols, so = gv_al(cb), sb = (size_t)u->rows * (u->cols / UP_G) * 2, tot = so + sb;
    if (tot > s->max_range || tot > s->max_alloc) return -1;
    if (gv_buf_make(s, &R->buf, tot, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0)) return -1;
    if (gv_ds(s, &R->buf)) { gv_buf_free(s, &R->buf); return -1; }
    if (gv_copy_range(s, R->buf.b, 0, NULL, u->coff, cb, GV_CCAP, 0) || gv_copy_range(s, R->buf.b, so, NULL, u->soff, sb, GV_CCAP, 0) ||
        gv_wait(s, s->tl_x, s->v_x)) { gv_buf_free(s, &R->buf); return -2; }
    R->soff = so; R->coff = u->coff; R->rows = (int)u->rows; R->cols = (int)u->cols;
    s->nres++;
    return 0;
}

int gsv_host_register(gsv_ctx *s, void *p, size_t n) { (void)s; (void)p; (void)n; return -1; }

void gsv_close(gsv_ctx *s) {
    if (!s) return;
    if (s->th_on) { atomic_store_explicit(&s->run, 0, memory_order_release); pthread_join(s->th, NULL); }
    if (s->dev) {
        vkDeviceWaitIdle(s->dev);
        for (int i = 0; i < s->nres; i++) gv_buf_free(s, &s->res[i].buf);
        for (int i = 0; i < s->nslots; i++) gv_buf_free(s, &s->sl[i].buf);
        gv_buf_free(s, &s->ring); gv_buf_free(s, &s->dX); gv_buf_free(s, &s->dY); gv_buf_free(s, &s->hX); gv_buf_free(s, &s->hY);
        if (s->dp) vkDestroyDescriptorPool(s->dev, s->dp, NULL);
        if (s->p_dot) vkDestroyPipeline(s->dev, s->p_dot, NULL);
        if (s->p_dotc) vkDestroyPipeline(s->dev, s->p_dotc, NULL);
        if (s->p_h2f) vkDestroyPipeline(s->dev, s->p_h2f, NULL);
        if (s->p_dot_t) vkDestroyPipeline(s->dev, s->p_dot_t, NULL);
        if (s->p_dotc_t) vkDestroyPipeline(s->dev, s->p_dotc_t, NULL);
        if (s->pl) vkDestroyPipelineLayout(s->dev, s->pl, NULL);
        if (s->dsl) vkDestroyDescriptorSetLayout(s->dev, s->dsl, NULL);
        if (s->sm) vkDestroyShaderModule(s->dev, s->sm, NULL);
        if (s->tl_c) vkDestroySemaphore(s->dev, s->tl_c, NULL);
        if (s->tl_x) vkDestroySemaphore(s->dev, s->tl_x, NULL);
        if (s->pool_c) vkDestroyCommandPool(s->dev, s->pool_c, NULL);
        if (s->pool_x) vkDestroyCommandPool(s->dev, s->pool_x, NULL);
        vkDestroyDevice(s->dev, NULL);
    }
    if (s->inst) vkDestroyInstance(s->inst, NULL);
#ifdef _WIN32
    if (s->fh && s->fh != INVALID_HANDLE_VALUE) CloseHandle(s->fh);
#else
    if (s->fdd > 0) close(s->fdd);
#endif
    if (s->fd_ref > 0) close(s->fd_ref);
    free(s);
}

const char *gsv_describe(const gsv_ctx *s) { return s ? s->desc : "gpu-stream-vk: off"; }

/* instance, device, queues, pipelines */
static int gv_open(gsv_ctx *s, char *why, size_t wl) {
    if (volkInitialize() != VK_SUCCESS) { snprintf(why, wl, "no Vulkan loader"); return -1; }
    if (volkGetInstanceVersion() < VK_API_VERSION_1_2) { snprintf(why, wl, "Vulkan loader older than 1.2"); return -1; }
    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "ntse-gpu-stream-vk"; app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, NULL, &s->inst) != VK_SUCCESS) { s->inst = VK_NULL_HANDLE; snprintf(why, wl, "vkCreateInstance failed"); return -1; }
    volkLoadInstance(s->inst);
    uint32_t n = 0; vkEnumeratePhysicalDevices(s->inst, &n, NULL);
    if (!n) { snprintf(why, wl, "no Vulkan device"); return -1; }
    VkPhysicalDevice pds[16]; if (n > 16) n = 16; vkEnumeratePhysicalDevices(s->inst, &n, pds);
    const char *env = getenv("NTSE_VK_DEVICE"); int want = env && *env ? atoi(env) : -1, pick = -1, best = 0;
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pds[i], &p);
        int ok = p.apiVersion >= VK_API_VERSION_1_2;
        if (ok) {
            VkPhysicalDeviceVulkan12Features f12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
            VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 }; f2.pNext = &f12;
            vkGetPhysicalDeviceFeatures2(pds[i], &f2);
            ok = f2.features.shaderInt64 && f12.timelineSemaphore;
        }
        if (want >= 0) {
            if ((int)i == want) { if (!ok) { snprintf(why, wl, "Vulkan device %d (%s) lacks 1.2, shaderInt64 or timeline semaphores", want, p.deviceName); return -1; } pick = (int)i; }
            continue;
        }
        int rank = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 3 : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2 : 1;
        if (ok && rank > best) { best = rank; pick = (int)i; }
    }
    if (pick < 0) { snprintf(why, wl, "no Vulkan 1.2 device with shaderInt64 and timeline semaphores"); return -1; }
    s->pd = pds[pick];

    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(s->pd, &nq, NULL);
    VkQueueFamilyProperties qp[32]; if (nq > 32) nq = 32; vkGetPhysicalDeviceQueueFamilyProperties(s->pd, &nq, qp);
    int fc = -1, fx = -1; uint32_t xi = 0;
    for (uint32_t i = 0; i < nq; i++) if ((qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && qp[i].queueCount) { fc = (int)i; break; }
    if (fc < 0) for (uint32_t i = 0; i < nq; i++) if ((qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qp[i].queueCount) { fc = (int)i; break; }
    if (fc < 0) { snprintf(why, wl, "no compute queue"); return -1; }
    for (uint32_t i = 0; i < nq; i++)
        if ((int)i != fc && (qp[i].queueFlags & VK_QUEUE_TRANSFER_BIT) && !(qp[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) && qp[i].queueCount) { fx = (int)i; break; }
    if (fx < 0) { fx = fc; xi = qp[fc].queueCount >= 2 ? 1u : 0u; }
    s->qf_c = (uint32_t)fc; s->qf_x = (uint32_t)fx;
    s->threaded = !(fx == fc && xi == 0);

    uint32_t ne = 0; vkEnumerateDeviceExtensionProperties(s->pd, NULL, &ne, NULL);
    VkExtensionProperties *ep = (VkExtensionProperties *)calloc(ne ? ne : 1, sizeof *ep);
    vkEnumerateDeviceExtensionProperties(s->pd, NULL, &ne, ep);
    for (uint32_t i = 0; i < ne; i++) if (!strcmp(ep[i].extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) s->have_budget = 1;
    free(ep);
    const char *exts[1] = { VK_EXT_MEMORY_BUDGET_EXTENSION_NAME };

    float prio[2] = { 1.0f, 1.0f };
    VkDeviceQueueCreateInfo qci[2]; memset(qci, 0, sizeof qci); uint32_t nqci = 1;
    qci[0].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO; qci[0].queueFamilyIndex = (uint32_t)fc; qci[0].queueCount = (fx == fc && xi == 1) ? 2u : 1u; qci[0].pQueuePriorities = prio;
    if (fx != fc) { qci[1].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO; qci[1].queueFamilyIndex = (uint32_t)fx; qci[1].queueCount = 1; qci[1].pQueuePriorities = prio; nqci = 2; }
    VkPhysicalDeviceVulkan12Features e12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES }; e12.timelineSemaphore = VK_TRUE;
    VkPhysicalDeviceFeatures2 ef = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 }; ef.pNext = &e12; ef.features.shaderInt64 = VK_TRUE;
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.pNext = &ef; dci.queueCreateInfoCount = nqci; dci.pQueueCreateInfos = qci;
    dci.enabledExtensionCount = s->have_budget ? 1u : 0u; dci.ppEnabledExtensionNames = exts;
    if (vkCreateDevice(s->pd, &dci, NULL, &s->dev) != VK_SUCCESS) { s->dev = VK_NULL_HANDLE; snprintf(why, wl, "vkCreateDevice failed"); return -1; }
    volkLoadDevice(s->dev);
    vkGetDeviceQueue(s->dev, (uint32_t)fc, 0, &s->qc);
    vkGetDeviceQueue(s->dev, (uint32_t)fx, xi, &s->qx);

    VkPhysicalDeviceVulkan12Properties p12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES };
    VkPhysicalDeviceMaintenance3Properties m3 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES }; m3.pNext = &p12;
    VkPhysicalDeviceProperties2 pp = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 }; pp.pNext = &m3;
    vkGetPhysicalDeviceProperties2(s->pd, &pp);
    s->max_range = pp.properties.limits.maxStorageBufferRange; s->max_alloc = m3.maxMemoryAllocationSize;
    s->max_groups = pp.properties.limits.maxComputeWorkGroupCount[0];
    snprintf(s->name, sizeof s->name, "%.120s (Vulkan %u.%u, %.40s %.60s)", pp.properties.deviceName, VK_API_VERSION_MAJOR(pp.properties.apiVersion),
             VK_API_VERSION_MINOR(pp.properties.apiVersion), p12.driverName, p12.driverInfo);

    VkShaderModuleCreateInfo smi = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smi.codeSize = sizeof gsv_spv; smi.pCode = gsv_spv;
    if (vkCreateShaderModule(s->dev, &smi, NULL, &s->sm) != VK_SUCCESS) { s->sm = VK_NULL_HANDLE; snprintf(why, wl, "shader module rejected"); return -1; }
    VkDescriptorSetLayoutBinding lb[3]; memset(lb, 0, sizeof lb);
    for (int i = 0; i < 3; i++) { lb[i].binding = (uint32_t)i; lb[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; lb[i].descriptorCount = 1; lb[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
    VkDescriptorSetLayoutCreateInfo dli = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO }; dli.bindingCount = 3; dli.pBindings = lb;
    if (vkCreateDescriptorSetLayout(s->dev, &dli, NULL, &s->dsl) != VK_SUCCESS) { s->dsl = VK_NULL_HANDLE; snprintf(why, wl, "descriptor layout failed"); return -1; }
    VkPushConstantRange pr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gv_pc) };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pli.setLayoutCount = 1; pli.pSetLayouts = &s->dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pr;
    if (vkCreatePipelineLayout(s->dev, &pli, NULL, &s->pl) != VK_SUCCESS) { s->pl = VK_NULL_HANDLE; snprintf(why, wl, "pipeline layout failed"); return -1; }
    static const VkSpecializationMapEntry me[3] = { { 0, 0, 4 }, { 1, 4, 4 }, { 2, 8, 4 } };   /* MODE, CANARY, DTC */
    static const uint32_t spec[5][3] = { { 0, 0, 0 }, { 0, 1, 0 }, { 1, 0, 0 }, { 0, 0, 1 }, { 0, 1, 1 } };
    /* dot, dot with the canary tree, fp16 table, then the same two dots in DTC Lane 1 */
    VkPipeline *dst[5] = { &s->p_dot, &s->p_dotc, &s->p_h2f, &s->p_dot_t, &s->p_dotc_t };
    for (int i = 0; i < 5; i++) {
        VkSpecializationInfo si = { 3, me, sizeof spec[i], spec[i] };
        VkComputePipelineCreateInfo pci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pci.stage.module = s->sm; pci.stage.pName = "main"; pci.stage.pSpecializationInfo = &si; pci.layout = s->pl;
        if (vkCreateComputePipelines(s->dev, VK_NULL_HANDLE, 1, &pci, NULL, dst[i]) != VK_SUCCESS) { *dst[i] = VK_NULL_HANDLE; snprintf(why, wl, "compute pipeline %d failed", i); return -1; }
    }
    VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO }; cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = s->qf_c;
    if (vkCreateCommandPool(s->dev, &cpi, NULL, &s->pool_c) != VK_SUCCESS) { s->pool_c = VK_NULL_HANDLE; snprintf(why, wl, "command pool failed"); return -1; }
    cpi.queueFamilyIndex = s->qf_x;
    if (vkCreateCommandPool(s->dev, &cpi, NULL, &s->pool_x) != VK_SUCCESS) { s->pool_x = VK_NULL_HANDLE; snprintf(why, wl, "command pool failed"); return -1; }
    VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO }; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandPool = s->pool_c; cai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(s->dev, &cai, &s->cb_c) != VK_SUCCESS) { snprintf(why, wl, "command buffer failed"); return -1; }
    cai.commandPool = s->pool_x; cai.commandBufferCount = GV_RING_N;
    if (vkAllocateCommandBuffers(s->dev, &cai, s->cb_ring) != VK_SUCCESS) { snprintf(why, wl, "command buffers failed"); return -1; }
    VkSemaphoreTypeCreateInfo sti = { VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO }; sti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo sci = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO }; sci.pNext = &sti;
    if (vkCreateSemaphore(s->dev, &sci, NULL, &s->tl_c) != VK_SUCCESS || vkCreateSemaphore(s->dev, &sci, NULL, &s->tl_x) != VK_SUCCESS) { snprintf(why, wl, "timeline semaphores failed"); return -1; }
    return 0;
}
static size_t gv_free_vram(gsv_ctx *s) {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT bp = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT };
    VkPhysicalDeviceMemoryProperties2 mp = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2 }; mp.pNext = s->have_budget ? &bp : NULL;
    vkGetPhysicalDeviceMemoryProperties2(s->pd, &mp);
    int h = -1; VkDeviceSize hs = 0;
    for (uint32_t i = 0; i < mp.memoryProperties.memoryHeapCount; i++)
        if ((mp.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && mp.memoryProperties.memoryHeaps[i].size > hs) { hs = mp.memoryProperties.memoryHeaps[i].size; h = (int)i; }
    if (h < 0) return 0;
    if (s->have_budget) return bp.heapBudget[h] > bp.heapUsage[h] ? (size_t)(bp.heapBudget[h] - bp.heapUsage[h]) : 0;
    return (size_t)(hs / 8 * 7);
}

int gsv_setup(gsv_ctx **out, const void *pkv, const char *pack_path, int nslots, long long vram_mb, int canary, char *why, size_t wl) {
    *out = NULL;
    const up_pack *P = (const up_pack *)pkv;
    if (!P || P->bits != 8) { snprintf(why, wl, "needs a U8 pack"); return -1; }
    if (nslots < 2) nslots = 2;
    if (nslots > GV_MAXSLOT) nslots = GV_MAXSLOT;
    gsv_ctx *s = (gsv_ctx *)calloc(1, sizeof *s);
    if (!s) { snprintf(why, wl, "out of memory"); return -1; }
#ifdef _WIN32
    s->fh = INVALID_HANDLE_VALUE;
#else
    s->fdd = -1;
#endif
    s->fd_ref = -1; s->pk = P; s->last_ent = -1; s->ra = 1;
    if (gv_open(s, why, wl)) goto fail;
    if (gv_file_open(s, pack_path)) { snprintf(why, wl, "cannot open %s", pack_path); goto fail; }

    int layers = 0; while (gv_lt(P, layers, 7)) layers++;
    if (!layers) { snprintf(why, wl, "no Glimmer layers in the pack"); goto fail; }
    s->layers = layers;
    size_t slot = 0, maxcols = 0, sumrows_max = 0;
    for (int L = 0; L < layers; L++) {
        const up_tensor *u[8]; size_t sumrows = 0;
        for (int k = 0; k < 8; k++) { u[k] = gv_lt(P, L, k); if (!u[k] || u[k]->cols % UP_G) { snprintf(why, wl, "layer %d incomplete", L); goto fail; } sumrows += u[k]->rows; if (u[k]->cols > maxcols) maxcols = u[k]->cols; }
        if (sumrows > sumrows_max) sumrows_max = sumrows;
        int groups[4][4] = { { 0, 1, 2, 4 }, { 3, -1, -1, -1 }, { 5, 6, -1, -1 }, { 7, -1, -1, -1 } };
        for (int g = 0; g < 4; g++) {
            gs_mat m[4]; int n = 0;
            for (int i = 0; i < 4 && groups[g][i] >= 0; i++) { const up_tensor *t = u[groups[g][i]]; m[n].rows = (int)t->rows; m[n].cols = (int)t->cols; n++; }
            size_t b = gv_layout(m, n, NULL, NULL); if (b > slot) slot = b;
        }
    }
    s->slot_bytes = (slot + 4 * 4096 + ((size_t)1 << 20) - 1) & ~(((size_t)1 << 20) - 1);
    if (s->slot_bytes > s->max_range || s->slot_bytes > s->max_alloc) { snprintf(why, wl, "a slot (%.1f MB) exceeds the device's storage buffer range", s->slot_bytes / 1e6); goto fail; }
    const up_tensor *lm = up_find(P, "lm_head.weight");
    if (lm && lm->rows > sumrows_max) sumrows_max = lm->rows;
    s->xcap = (size_t)GV_TV * maxcols; s->ycap = (size_t)GV_TV * sumrows_max;
    if (s->ycap < 65536) s->ycap = 65536;

    s->freeb = gv_free_vram(s);
    size_t budget = vram_mb >= 0 ? (size_t)vram_mb << 20 : (s->freeb > GV_KEEP ? s->freeb - GV_KEEP : 0);
    size_t need0 = s->xcap * 4 + s->ycap * 4 + (size_t)nslots * s->slot_bytes;
    if (need0 > budget) { snprintf(why, wl, "VRAM short: %.2f GB needed for slots and buffers, %.2f GB budget", need0 / 1e9, budget / 1e9); goto fail; }
    if ((VkDeviceSize)s->xcap * 4 > s->max_range || (VkDeviceSize)s->ycap * 4 > s->max_range) { snprintf(why, wl, "activation buffers exceed this device's maxStorageBufferRange"); goto fail; }
    if (gv_buf_make(s, &s->dX, s->xcap * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0) ||
        gv_buf_make(s, &s->dY, s->ycap * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0)) { snprintf(why, wl, "VRAM alloc failed (buffers)"); goto fail; }
    if (gv_buf_make(s, &s->hX, s->xcap * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 1) ||
        gv_buf_make(s, &s->hY, s->ycap * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 2)) { snprintf(why, wl, "host-visible alloc failed (buffers)"); goto fail; }
    if (gv_buf_make(s, &s->ring, (VkDeviceSize)GV_RING_N * GV_CCAP + 4096, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 1)) { snprintf(why, wl, "host-visible alloc failed (ring)"); goto fail; }
    s->ring_off = (VkDeviceSize)((4096 - ((uintptr_t)s->ring.map & 4095u)) & 4095u);
    s->ringp = s->ring.map + s->ring_off;
    {
        VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 * (GV_MAXSLOT + GV_MAXRES + 4) };
        VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        dpi.maxSets = GV_MAXSLOT + GV_MAXRES + 4; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
        if (vkCreateDescriptorPool(s->dev, &dpi, NULL, &s->dp) != VK_SUCCESS) { s->dp = VK_NULL_HANDLE; snprintf(why, wl, "descriptor pool failed"); goto fail; }
    }
    for (int i = 0; i < nslots; i++) {
        gv_slot *L = &s->sl[i];
        if (gv_buf_make(s, &L->buf, s->slot_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0) ||
            gv_ds(s, &L->buf)) { snprintf(why, wl, "VRAM alloc failed (slot %d)", i); goto fail; }
        atomic_init(&L->state, SL_FREE);
        s->nslots++;
    }
    s->used = need0;
    /* residency: lm_head first, then whole layers from the last one down */
    if (lm && lm->cols % UP_G == 0 && s->used + gv_tbytes(lm) <= budget) {
        int r = gv_put(s, lm); if (r == -2) { snprintf(why, wl, "pack read failed (lm_head)"); goto fail; }
        if (!r) { s->used += gv_tbytes(lm); s->res_lm = 1; }
    }
    s->res_first = layers;
    for (int L = layers - 1; L >= 0; L--) {
        size_t lb = 0; for (int k = 0; k < 8; k++) lb += gv_tbytes(gv_lt(P, L, k));
        if (s->used + lb > budget) break;
        int ok = 1;
        for (int k = 0; k < 8 && ok; k++) { int r = gv_put(s, gv_lt(P, L, k)); if (r == -2) { snprintf(why, wl, "pack read failed (layer %d)", L); goto fail; } ok = r == 0; }
        if (!ok) break;           /* a part-resident layer is still correct: its other matrices stream */
        s->used += lb; s->res_layers++; s->res_first = L;
    }
    atomic_init(&s->run, 1);
    if (s->threaded) {
        if (pthread_create(&s->th, NULL, gv_reader, s)) { snprintf(why, wl, "no reader thread"); goto fail; }
        s->th_on = 1;
    }
    char st[400];
    int mis = gsv_selftest(s, canary, st, sizeof st);
    if (mis != 0) { snprintf(why, wl, "%s", st); goto fail; }
    char lr[48] = "none";
    if (s->res_layers) snprintf(lr, sizeof lr, "%d-%d", s->res_first, layers - 1);
    snprintf(s->desc, sizeof s->desc, "gpu-stream-vk: %s, copies %s, lm_head %s, %d whole layers resident (%s), %d slots x %.1f MB, ring %d MB host-visible, %.2f GB VRAM used of %.2f GB %s; %s",
             s->name, s->threaded ? (s->qf_x != s->qf_c ? "on a transfer queue (reader thread)" : "on a second compute-family queue (reader thread)") : "inline (one queue)",
             s->res_lm ? "resident" : "streamed", s->res_layers, lr, s->nslots, s->slot_bytes / 1e6,
             (int)(((size_t)GV_RING_N * GV_CCAP) >> 20), s->used / 1e9, s->freeb / 1e9, s->have_budget ? "free (budget)" : "free (estimate)", st);
    *out = s;
    return 0;
fail:
    gsv_close(s);
    return -1;
}
/* ---------------- tests ---------------- */
static uint32_t gv_rng_next(uint32_t *r) { *r = *r * 1664525u + 1013904223u; return *r; }
static gv_slot *gv_scratch(gsv_ctx *s) {
    gv_reader_idle(s);
    gv_slot *L = &s->sl[0];
    L->err = 0; L->nk = 0; atomic_store_explicit(&L->state, SL_FREE, memory_order_release);
    return L;
}
int gsv_test_gemv_host(gsv_ctx *s, const uint8_t *codes, const uint16_t *sc, int rows, int cols,
                       const float *const *xs, int nv, float *const *ys, int canary) {
    gv_slot *L = gv_scratch(s);
    size_t cb = (size_t)rows * cols, so = gv_al(cb), sb = (size_t)rows * (cols / UP_G) * 2;
    if (so + sb > s->slot_bytes) return -2;
    if (gv_copy_range(s, L->buf.b, 0, codes, 0, cb, GV_CCAP, L->freed_val) ||
        gv_copy_range(s, L->buf.b, so, sc, 0, sb, GV_CCAP, L->freed_val)) return -1;
    gv_buf *bp = &L->buf; size_t co = 0; float **yy = (float **)ys;
    int r = gv_run(s, 1, &bp, &co, &so, &rows, &yy, cols, xs, nv, canary, s->v_x);
    L->freed_val = s->v_c;
    return r;
}
int gsv_test_roundtrip(gsv_ctx *s, const gs_mat *m, size_t chunk_bytes, uint8_t *codes_out, uint16_t *sc_out) {
    if (chunk_bytes < 4096 || chunk_bytes > GV_CCAP || chunk_bytes % 4096) return -1;
    gv_slot *L = gv_scratch(s);
    gs_mat mm = *m; mm.ramc = NULL; mm.rams = NULL;
    int r = gv_request(s, L, &mm, 1, chunk_bytes); if (r) return r;
    if (gv_wait_not_req(L)) return -1;
    size_t cb = (size_t)m->rows * m->cols, sb = (size_t)m->rows * (m->cols / UP_G) * 2;
    if (gv_readback(s, &L->buf, L->moff_c[0], cb, codes_out, L->landed_val) ||
        gv_readback(s, &L->buf, L->moff_s[0], sb, sc_out, L->landed_val)) return -1;
    L->freed_val = s->v_c;
    return 0;
}
void gsv_test_counters(const gsv_ctx *s, long long *sweeps, long long *hits, long long *resident) {
    *sweeps = s->n_sweeps; *hits = s->n_hits; *resident = s->n_res;
}
int gsv_test_threaded(const gsv_ctx *s) { return s ? s->threaded : 0; }

static int gv_isnan(uint32_t u) { return (u & 0x7f800000u) == 0x7f800000u && (u & 0x7fffffu); }
static int gv_isden(uint32_t u) { return (u & 0x7f800000u) == 0 && (u & 0x7fffffu); }
/* compare GPU outputs with uf_dot (C and AVX2); NaN results compare by class.
 * Returns mismatching values; *nden counts CPU outputs that are denormal. */
static long long gv_check(const uint8_t *codes, const uint16_t *sc, int rows, int cols, const float *const *xs, int nv,
                          float *const *yg, int *fr, int *fv, uint32_t *gbits, uint32_t *cbits, long long *nden, int dtc) {
    int ng = cols / UP_G, avx2 = uf_have_avx2(); long long bad = 0;
    if (dtc) {                                 /* DTC Lane 1: the engine's own u8t_row_c and u8t_row, one table per vector */
        float *T = (float *)malloc(u8t_floats(cols) * 4);
        if (!T) return (long long)rows * nv;
        for (int v = 0; v < nv; v++) {
            const float *tp[1] = { T }; u8t_build(xs[v], 0, cols, T);
            for (int r = 0; r < rows; r++) {
                float o1, o2; uint32_t g, c1, c2;
                u8t_row_c(codes + (size_t)r * cols, sc + (size_t)r * ng, cols, tp, 1, &o1);
                u8t_row(avx2, codes + (size_t)r * cols, sc + (size_t)r * ng, cols, tp, 1, &o2);
                memcpy(&g, &yg[v][r], 4); memcpy(&c1, &o1, 4); memcpy(&c2, &o2, 4);
                int same = (g == c1 && g == c2) || (gv_isnan(g) && gv_isnan(c1) && gv_isnan(c2));
                if (!same) {
                    if (!bad) { *fr = r; *fv = v; *gbits = g; *cbits = c1; }
                    bad++;
                }
                if (nden && gv_isden(c1)) (*nden)++;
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
            uint32_t g, c1, c2; memcpy(&g, &yg[v][r], 4); memcpy(&c1, &o1[v], 4); memcpy(&c2, &o2[v], 4);
            int same = (g == c1 && g == c2) || (gv_isnan(g) && gv_isnan(c1) && gv_isnan(c2));
            if (!same) {
                if (!bad) { *fr = r; *fv = v; *gbits = g; *cbits = c1; }
                bad++;
            }
            if (nden && gv_isden(c1)) (*nden)++;
        }
    }
    free(q); free(sd); free(o1); free(o2);
    return bad;
}

int gsv_set_dtc(gsv_ctx *s, int on) {
    if (!s || on < 0 || on > 1) return -1;
    s->dtc = on; return 0;
}
int gsv_get_dtc(const gsv_ctx *s) { return s ? s->dtc : 0; }
int gsv_set_readahead(gsv_ctx *s, int on) {
    if (!s || on < 0 || on > 1) return -1;
    s->ra = on; return 0;
}
int gsv_get_readahead(const gsv_ctx *s) { return s ? s->ra : 0; }
int gsv_test_set_poison(gsv_ctx *s, int on) {
    if (!s || on < 0 || on > 1) return -1;
    s->poison = on; return 0;
}
long long gsv_test_readahead_count(const gsv_ctx *s) { return s ? s->n_ra : 0; }

int gsv_selftest(gsv_ctx *s, int canary, char *why, size_t wl) {
    /* 1: all 65,536 fp16 patterns against up_h2f */
    long long h2f_bad = 0;
    {
        VkCommandBuffer cb = s->cb_c;
        if (gv_begin(cb)) { snprintf(why, wl, "self-test: Vulkan error (h2f)"); return -1; }
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->p_h2f);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl, 0, 1, &s->sl[0].buf.ds, 0, NULL);
        gv_pc pc = { 0, 0, 0, 0, 0, 0 };
        vkCmdPushConstants(cb, s->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        vkCmdDispatch(cb, 65536 / GV_WG, 1, 1);
        gv_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy cy = { 0, 0, 65536 * 4 };
        vkCmdCopyBuffer(cb, s->dY.b, s->hY.b, 1, &cy);
        gv_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        if (vkEndCommandBuffer(cb) != VK_SUCCESS || gv_submit(s->qc, cb, s->tl_x, 0, s->tl_c, &s->v_c) || gv_wait(s, s->tl_c, s->v_c)) {
            snprintf(why, wl, "self-test: Vulkan error (h2f)"); return -1;
        }
        for (uint32_t i = 0; i < 65536u; i++) { float c = up_h2f((uint16_t)i); if (memcmp(&c, s->hY.map + (size_t)i * 4, 4)) h2f_bad++; }
    }
    /* 2: edge matrices and vectors, and a denormal stress matrix (shape 5) */
    long long edge_bad = 0, edge_n = 0, den_bad = 0, den_n = 0, den_out = 0, shape_bad[6] = { 0 }; int er = -1, ev = -1; uint32_t eg = 0, ec = 0; const char *eshape = "";
    {
        static const int shp[6][2] = { { 200, 6656 }, { 64, 4096 }, { 24, 19968 }, { 37, 128 }, { 9, 256 }, { 48, 2048 } };
        static const char *const shn[6] = { "200x6656", "64x4096", "24x19968", "37x128", "9x256", "48x2048 denormal" };
        static const int nvs[4] = { 1, 4, 39, 64 };
        static const uint16_t special_sc[6] = { 0x0000, 0x8000, 0x0001, 0x7BFF, 0x0400, 0x83FF };
        static const float special_x[6] = { 0.0f, -0.0f, 1e-40f, -1e-41f, 1e20f, -1e20f };
        uint32_t rng = 0x5EED5EEDu;
        for (int si = 0; si < 6; si++) {
            int rows = shp[si][0], cols = shp[si][1], ng = cols / UP_G, den = si == 5;
            uint8_t *cb = (uint8_t *)malloc((size_t)rows * cols); uint16_t *sb = (uint16_t *)malloc((size_t)rows * ng * 2);
            for (size_t i = 0; i < (size_t)rows * cols; i++) cb[i] = (uint8_t)(gv_rng_next(&rng) >> 24);
            for (int c = 0; c < cols; c++) { cb[c] = 0; if (rows > 1) cb[(size_t)cols + c] = 255; if (rows > 2) cb[(size_t)2 * cols + c] = 128; }
            for (size_t i = 0; i < (size_t)rows * ng; i++) {
                uint32_t z = gv_rng_next(&rng); uint16_t sg = (uint16_t)((z & 1u) << 15), m = (uint16_t)((z >> 16) & 1023u);
                if (!den) {
                    uint16_t e = (uint16_t)(1 + (z >> 8) % 30);
                    sb[i] = (uint16_t)(sg | (e << 10) | m);
                    if ((z >> 27) == 0) sb[i] = special_sc[(z >> 3) % 6];
                } else {
                    uint32_t k = (z >> 8) % 10;   /* fp16 subnormal, tiny normal, a few ordinary */
                    uint16_t e = k < 4 ? 0 : k < 8 ? (uint16_t)(1 + (z >> 12) % 4) : (uint16_t)(10 + (z >> 12) % 8);
                    if (k < 4 && !m) m = 1;
                    sb[i] = (uint16_t)(sg | (e << 10) | m);
                }
            }
            if (!den) for (int g = 0; g < ng && rows > 3; g++) sb[(size_t)3 * ng + g] = special_sc[g % 6];
            for (int vi = 0; vi < 4; vi++) {
                int nv = nvs[vi];
                float **x = (float **)malloc(sizeof(float *) * nv), **y = (float **)malloc(sizeof(float *) * nv);
                for (int v = 0; v < nv; v++) {
                    x[v] = (float *)malloc((size_t)cols * 4); y[v] = (float *)malloc((size_t)rows * 4);
                    for (int k = 0; k < cols; k++) {
                        uint32_t z = gv_rng_next(&rng);
                        if (!den) {
                            x[v][k] = ((int)(z >> 8) - (1 << 23)) / (float)(1 << 23) * 3.0f;
                            /* the huge values only in vector 0, so the other vectors keep sums
                             * that depend on the order (the canary then fires on every shape) */
                            if ((z & 63u) == 0) { int w = (int)((z >> 6) % 6); if (w < 4 || v == 0) x[v][k] = special_x[w]; }
                        } else {
                            uint32_t k2 = (z >> 28) % 16, b = gv_rng_next(&rng);
                            if (k2 < 9) b &= 0x807FFFFFu;                                                 /* denormal */
                            else if (k2 < 14) b = (b & 0x807FFFFFu) | ((1u + (z >> 4) % 3u) << 23);        /* tiny normal */
                            else b &= 0x80000000u;                                                         /* signed zero */
                            memcpy(&x[v][k], &b, 4);
                        }
                    }
                }
                int r = gsv_test_gemv_host(s, cb, sb, rows, cols, (const float *const *)x, nv, y, canary);
                if (r) { snprintf(why, wl, "self-test: kernel run failed (%d)", r); return -1; }
                int fr = -1, fv = -1; uint32_t g = 0, c = 0;
                long long b = gv_check(cb, sb, rows, cols, (const float *const *)x, nv, y, &fr, &fv, &g, &c, den ? &den_out : NULL, s->dtc);
                if (b && !edge_bad && !den_bad) { er = fr; ev = fv; eg = g; ec = c; eshape = shn[si]; }
                shape_bad[si] += b;
                if (den) { den_bad += b; den_n += (long long)rows * nv; } else { edge_bad += b; edge_n += (long long)rows * nv; }
                for (int v = 0; v < nv; v++) { free(x[v]); free(y[v]); }
                free(x); free(y);
            }
            free(cb); free(sb);
        }
    }
    /* 3: a real chunk (first rows of layer 0 q_proj) through reader, ring, copy queue and slot */
    long long real_bad = 0, real_n = 0;
    {
        const up_tensor *u = gv_lt(s->pk, 0, 0);
        if (!u) { snprintf(why, wl, "self-test: layer 0 q_proj missing"); return -1; }
        int rows = u->rows < 256 ? (int)u->rows : 256, cols = (int)u->cols, ng = cols / UP_G, nv = 3;
        uint8_t *cb = (uint8_t *)malloc((size_t)rows * cols); uint16_t *sb = (uint16_t *)malloc((size_t)rows * ng * 2);
        if (pread(s->fd_ref, cb, (size_t)rows * cols, (off_t)u->coff) != (long long)((size_t)rows * cols) ||
            pread(s->fd_ref, sb, (size_t)rows * ng * 2, (off_t)u->soff) != (long long)((size_t)rows * ng * 2)) { snprintf(why, wl, "self-test: pack read failed"); return -1; }
        float *x[3], *y[3]; uint32_t rng = 0xC0FFEEu;
        for (int v = 0; v < nv; v++) {
            x[v] = (float *)malloc((size_t)cols * 4); y[v] = (float *)malloc((size_t)rows * 4);
            for (int k = 0; k < cols; k++) x[v][k] = ((int)(gv_rng_next(&rng) >> 8) - (1 << 23)) / (float)(1 << 23) * 3.0f;
        }
        gs_mat m = { u->coff, u->soff, rows, cols, NULL, NULL, y };
        for (int pass = 0; pass < 2; pass++) {              /* nv = 1, then nv = 3 */
            int n = pass ? nv : 1;
            gv_slot *L = gv_scratch(s); (void)L;
            int r = gv_sweep_impl(s, &m, 1, (const float *const *)x, n, canary, 0, 1);
            if (r) { snprintf(why, wl, "self-test: async path failed (%d)", r); return -1; }
            int fr, fv; uint32_t g, c;
            real_bad += gv_check(cb, sb, rows, cols, (const float *const *)x, n, y, &fr, &fv, &g, &c, NULL, s->dtc); real_n += (long long)rows * n;
        }
        for (int v = 0; v < nv; v++) { free(x[v]); free(y[v]); }
        free(cb); free(sb);
    }
    long long mis = h2f_bad + edge_bad + den_bad + real_bad;
    if (mis)
        snprintf(why, wl, "self-test FAIL%s%s: fp16 %lld of 65536 differ, edge %lld of %lld differ, denormal stress %lld of %lld differ (per shape %lld/%lld/%lld/%lld/%lld/%lld; first %s row %d vec %d: gpu %08x c %08x), real chunk %lld of %lld differ",
                 canary ? " (canary tree)" : "", s->dtc ? " [DTC Lane 1]" : "", h2f_bad, edge_bad, edge_n, den_bad, den_n, shape_bad[0], shape_bad[1], shape_bad[2], shape_bad[3], shape_bad[4], shape_bad[5], eshape, er, ev, eg, ec, real_bad, real_n);
    else
        snprintf(why, wl, "self-test PASS%s%s: fp16 65536 of 65536 equal, edge %lld outputs equal, denormal stress %lld outputs equal (%lld denormal), real chunk %lld outputs equal (async path)",
                 canary ? " (canary tree)" : "", s->dtc ? " [DTC Lane 1]" : "", edge_n, den_n, den_out, real_n);
    return mis > 0x7fffffff ? 0x7fffffff : (int)mis;
}