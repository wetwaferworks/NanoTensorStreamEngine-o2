/* i8_vulkan.c - Vulkan compute lane for exact int8 GEMM / GEMV
 * (research, scratch). The "base GPU compute" path for GPUs without
 * CUDA: Intel / AMD integrated GPUs, and any Vulkan 1.1 device.
 * Direction: JD. Implemented by Cortana.
 *
 * The Vulkan loader (vulkan-1.dll / libvulkan.so.1) is loaded at run
 * time; the API subset is declared in i8_vk_decl.h, so no Vulkan SDK
 * is needed to build. Shaders are GLSL (shaders/i8_dot.comp) compiled
 * offline to SPIR-V and embedded from i8_spirv.h.
 *
 * Device choice: integrated > discrete > virtual; a CPU (software)
 * device such as llvmpipe only with NTSE_I8_F_ALLOW_SOFTWARE, and it
 * is then reported as software. NTSE_I8_VK_DEVICE=<index> overrides;
 * NTSE_I8_VK_PREFER=discrete puts a discrete GPU first (for testing the
 * Vulkan lane on an NVIDIA card; AUTO uses CUDA there anyway).
 * Integer dot product (OpSDot) is used when the device reports
 * shaderIntegerDotProduct; NTSE_I8_VK_DOTEXT=0 or
 * NTSE_I8_F_NO_DOTEXT forces the plain-int shader.
 * Host-visible coherent buffers (unified memory on iGPUs).
 * One thread drives a context; no locks.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "i8_internal.h"
#include "i8_vk_decl.h"
#include "i8_spirv.h"

#define F(ret, name, args) ret (I8VKAPI *name) args
typedef struct {
    F(VkResult_, vkCreateInstance, (const VkInstanceCreateInfo_ *, const void *, VkInstance_ *));
    F(void, vkDestroyInstance, (VkInstance_, const void *));
    F(VkResult_, vkEnumeratePhysicalDevices, (VkInstance_, uint32_t *, VkPhysicalDevice_ *));
    F(void, vkGetPhysicalDeviceProperties, (VkPhysicalDevice_, void *));
    F(void, vkGetPhysicalDeviceFeatures2, (VkPhysicalDevice_, VkPhysicalDeviceFeatures2_ *));
    F(void, vkGetPhysicalDeviceQueueFamilyProperties, (VkPhysicalDevice_, uint32_t *, VkQueueFamilyProperties_ *));
    F(void, vkGetPhysicalDeviceMemoryProperties, (VkPhysicalDevice_, VkPhysicalDeviceMemoryProperties_ *));
    F(VkResult_, vkEnumerateDeviceExtensionProperties, (VkPhysicalDevice_, const char *, uint32_t *, VkExtensionProperties_ *));
    F(VkResult_, vkCreateDevice, (VkPhysicalDevice_, const VkDeviceCreateInfo_ *, const void *, VkDevice_ *));
    F(PFN_void_, vkGetDeviceProcAddr, (VkDevice_, const char *));
    /* device level */
    F(void, vkDestroyDevice, (VkDevice_, const void *));
    F(VkResult_, vkDeviceWaitIdle, (VkDevice_));
    F(void, vkGetDeviceQueue, (VkDevice_, uint32_t, uint32_t, VkQueue_ *));
    F(VkResult_, vkCreateBuffer, (VkDevice_, const VkBufferCreateInfo_ *, const void *, VkHandle_ *));
    F(void, vkDestroyBuffer, (VkDevice_, VkHandle_, const void *));
    F(void, vkGetBufferMemoryRequirements, (VkDevice_, VkHandle_, VkMemoryRequirements_ *));
    F(VkResult_, vkAllocateMemory, (VkDevice_, const VkMemoryAllocateInfo_ *, const void *, VkHandle_ *));
    F(void, vkFreeMemory, (VkDevice_, VkHandle_, const void *));
    F(VkResult_, vkBindBufferMemory, (VkDevice_, VkHandle_, VkHandle_, VkDeviceSize_));
    F(VkResult_, vkMapMemory, (VkDevice_, VkHandle_, VkDeviceSize_, VkDeviceSize_, VkFlags_, void **));
    F(void, vkUnmapMemory, (VkDevice_, VkHandle_));
    F(VkResult_, vkCreateShaderModule, (VkDevice_, const VkShaderModuleCreateInfo_ *, const void *, VkHandle_ *));
    F(void, vkDestroyShaderModule, (VkDevice_, VkHandle_, const void *));
    F(VkResult_, vkCreateDescriptorSetLayout, (VkDevice_, const VkDescriptorSetLayoutCreateInfo_ *, const void *, VkHandle_ *));
    F(void, vkDestroyDescriptorSetLayout, (VkDevice_, VkHandle_, const void *));
    F(VkResult_, vkCreatePipelineLayout, (VkDevice_, const VkPipelineLayoutCreateInfo_ *, const void *, VkHandle_ *));
    F(void, vkDestroyPipelineLayout, (VkDevice_, VkHandle_, const void *));
    F(VkResult_, vkCreateComputePipelines, (VkDevice_, VkHandle_, uint32_t, const VkComputePipelineCreateInfo_ *, const void *, VkHandle_ *));
    F(void, vkDestroyPipeline, (VkDevice_, VkHandle_, const void *));
    F(VkResult_, vkCreateDescriptorPool, (VkDevice_, const VkDescriptorPoolCreateInfo_ *, const void *, VkHandle_ *));
    F(void, vkDestroyDescriptorPool, (VkDevice_, VkHandle_, const void *));
    F(VkResult_, vkAllocateDescriptorSets, (VkDevice_, const VkDescriptorSetAllocateInfo_ *, VkHandle_ *));
    F(void, vkUpdateDescriptorSets, (VkDevice_, uint32_t, const VkWriteDescriptorSet_ *, uint32_t, const void *));
    F(VkResult_, vkCreateCommandPool, (VkDevice_, const VkCommandPoolCreateInfo_ *, const void *, VkHandle_ *));
    F(void, vkDestroyCommandPool, (VkDevice_, VkHandle_, const void *));
    F(VkResult_, vkAllocateCommandBuffers, (VkDevice_, const VkCommandBufferAllocateInfo_ *, VkCommandBuffer_ *));
    F(VkResult_, vkResetCommandBuffer, (VkCommandBuffer_, VkFlags_));
    F(VkResult_, vkBeginCommandBuffer, (VkCommandBuffer_, const VkCommandBufferBeginInfo_ *));
    F(VkResult_, vkEndCommandBuffer, (VkCommandBuffer_));
    F(void, vkCmdBindPipeline, (VkCommandBuffer_, int32_t, VkHandle_));
    F(void, vkCmdBindDescriptorSets, (VkCommandBuffer_, int32_t, VkHandle_, uint32_t, uint32_t, const VkHandle_ *, uint32_t, const uint32_t *));
    F(void, vkCmdPushConstants, (VkCommandBuffer_, VkHandle_, uint32_t, uint32_t, uint32_t, const void *));
    F(void, vkCmdDispatch, (VkCommandBuffer_, uint32_t, uint32_t, uint32_t));
    F(void, vkCmdPipelineBarrier, (VkCommandBuffer_, uint32_t, uint32_t, uint32_t, uint32_t, const VkMemoryBarrier_ *, uint32_t, const void *, uint32_t, const void *));
    F(VkResult_, vkCreateQueryPool, (VkDevice_, const VkQueryPoolCreateInfo_ *, const void *, VkHandle_ *));
    F(void, vkDestroyQueryPool, (VkDevice_, VkHandle_, const void *));
    F(void, vkCmdResetQueryPool, (VkCommandBuffer_, VkHandle_, uint32_t, uint32_t));
    F(void, vkCmdWriteTimestamp, (VkCommandBuffer_, uint32_t, VkHandle_, uint32_t));
    F(VkResult_, vkGetQueryPoolResults, (VkDevice_, VkHandle_, uint32_t, uint32_t, size_t, void *, VkDeviceSize_, VkFlags_));
    F(VkResult_, vkQueueSubmit, (VkQueue_, uint32_t, const VkSubmitInfo_ *, VkHandle_));
    F(VkResult_, vkCreateFence, (VkDevice_, const VkFenceCreateInfo_ *, const void *, VkHandle_ *));
    F(void, vkDestroyFence, (VkDevice_, VkHandle_, const void *));
    F(VkResult_, vkWaitForFences, (VkDevice_, uint32_t, const VkHandle_ *, VkBool32_, uint64_t));
    F(VkResult_, vkResetFences, (VkDevice_, uint32_t, const VkHandle_ *));
} vk_api;
#undef F

#define NBLK 6 /* gemv pipelines for 32, 64, 128, 256, 512, 1024 */

typedef struct {
    void *lib;
    vk_api f;
    VkInstance_ inst;
    VkPhysicalDevice_ pd;
    VkDevice_ dev;
    VkQueue_ q;
    uint32_t qfam, ts_bits;
    float ts_period;
    uint32_t max_wg[3], max_invoc, max_ssbo;
    int v4_min_n; /* smallest N for the x8-col GEMV on this device */
    VkPhysicalDeviceMemoryProperties_ mp;
    int dotext;
    VkHandle_ dsl, pl, dpool, ds, cpool, fence, qpool;
    VkHandle_ mod_gemv, mod_tile, mod_gemv4;
    VkHandle_ p_gemv[NBLK], p_gemv4[NBLK], p_tile;
    VkCommandBuffer_ cb;
} vk_be;

static void vk_destroy(void *vb)
{
    vk_be *b = (vk_be *)vb;
    if (!b) return;
    if (b->dev) {
        vk_api *f = &b->f;
        if (f->vkDeviceWaitIdle) f->vkDeviceWaitIdle(b->dev);
        for (int i = 0; i < NBLK; i++) if (b->p_gemv[i]) f->vkDestroyPipeline(b->dev, b->p_gemv[i], NULL);
        for (int i = 0; i < NBLK; i++) if (b->p_gemv4[i]) f->vkDestroyPipeline(b->dev, b->p_gemv4[i], NULL);
        if (b->mod_gemv4) f->vkDestroyShaderModule(b->dev, b->mod_gemv4, NULL);
        if (b->p_tile) f->vkDestroyPipeline(b->dev, b->p_tile, NULL);
        if (b->mod_gemv) f->vkDestroyShaderModule(b->dev, b->mod_gemv, NULL);
        if (b->mod_tile) f->vkDestroyShaderModule(b->dev, b->mod_tile, NULL);
        if (b->qpool) f->vkDestroyQueryPool(b->dev, b->qpool, NULL);
        if (b->fence) f->vkDestroyFence(b->dev, b->fence, NULL);
        if (b->cpool) f->vkDestroyCommandPool(b->dev, b->cpool, NULL);
        if (b->dpool) f->vkDestroyDescriptorPool(b->dev, b->dpool, NULL);
        if (b->pl) f->vkDestroyPipelineLayout(b->dev, b->pl, NULL);
        if (b->dsl) f->vkDestroyDescriptorSetLayout(b->dev, b->dsl, NULL);
        if (f->vkDestroyDevice) f->vkDestroyDevice(b->dev, NULL);
    }
    if (b->inst && b->f.vkDestroyInstance) b->f.vkDestroyInstance(b->inst, NULL);
    i8_dl_close(b->lib);
    free(b);
}

static int load_inst(vk_be *b, PFN_gipa_ gipa)
{
    struct { const char *n; void *slot; } t[] = {
        { "vkDestroyInstance", &b->f.vkDestroyInstance },
        { "vkEnumeratePhysicalDevices", &b->f.vkEnumeratePhysicalDevices },
        { "vkGetPhysicalDeviceProperties", &b->f.vkGetPhysicalDeviceProperties },
        { "vkGetPhysicalDeviceFeatures2", &b->f.vkGetPhysicalDeviceFeatures2 },
        { "vkGetPhysicalDeviceQueueFamilyProperties", &b->f.vkGetPhysicalDeviceQueueFamilyProperties },
        { "vkGetPhysicalDeviceMemoryProperties", &b->f.vkGetPhysicalDeviceMemoryProperties },
        { "vkEnumerateDeviceExtensionProperties", &b->f.vkEnumerateDeviceExtensionProperties },
        { "vkCreateDevice", &b->f.vkCreateDevice },
        { "vkGetDeviceProcAddr", &b->f.vkGetDeviceProcAddr },
    };
    for (size_t i = 0; i < sizeof t / sizeof t[0]; i++) {
        PFN_void_ p = gipa(b->inst, t[i].n);
        if (!p) return -1;
        memcpy(t[i].slot, &p, sizeof p);
    }
    return 0;
}

static int load_dev(vk_be *b)
{
    struct { const char *n; void *slot; } t[] = {
#define D(x) { #x, &b->f.x }
        D(vkDestroyDevice), D(vkDeviceWaitIdle), D(vkGetDeviceQueue), D(vkCreateBuffer),
        D(vkDestroyBuffer), D(vkGetBufferMemoryRequirements), D(vkAllocateMemory),
        D(vkFreeMemory), D(vkBindBufferMemory), D(vkMapMemory), D(vkUnmapMemory),
        D(vkCreateShaderModule), D(vkDestroyShaderModule), D(vkCreateDescriptorSetLayout),
        D(vkDestroyDescriptorSetLayout), D(vkCreatePipelineLayout), D(vkDestroyPipelineLayout),
        D(vkCreateComputePipelines), D(vkDestroyPipeline), D(vkCreateDescriptorPool),
        D(vkDestroyDescriptorPool), D(vkAllocateDescriptorSets), D(vkUpdateDescriptorSets),
        D(vkCreateCommandPool), D(vkDestroyCommandPool), D(vkAllocateCommandBuffers),
        D(vkResetCommandBuffer), D(vkBeginCommandBuffer), D(vkEndCommandBuffer),
        D(vkCmdBindPipeline), D(vkCmdBindDescriptorSets), D(vkCmdPushConstants),
        D(vkCmdDispatch), D(vkCmdPipelineBarrier), D(vkCreateQueryPool), D(vkDestroyQueryPool),
        D(vkCmdResetQueryPool), D(vkCmdWriteTimestamp), D(vkGetQueryPoolResults),
        D(vkQueueSubmit), D(vkCreateFence), D(vkDestroyFence), D(vkWaitForFences),
        D(vkResetFences),
#undef D
    };
    for (size_t i = 0; i < sizeof t / sizeof t[0]; i++) {
        PFN_void_ p = b->f.vkGetDeviceProcAddr(b->dev, t[i].n);
        if (!p) return -1;
        memcpy(t[i].slot, &p, sizeof p);
    }
    return 0;
}

static VkHandle_ make_module(vk_be *b, const uint32_t *code, size_t bytes)
{
    VkShaderModuleCreateInfo_ ci = { I8VK_ST_SHADERMOD, NULL, 0, bytes, code };
    VkHandle_ m = 0;
    if (b->f.vkCreateShaderModule(b->dev, &ci, NULL, &m) != 0) return 0;
    return m;
}

static VkHandle_ make_pipe(vk_be *b, VkHandle_ mod, int block)
{
    uint32_t bs = (uint32_t)block;
    VkSpecializationMapEntry_ me = { 0, 0, sizeof bs };
    VkSpecializationInfo_ si = { 1, &me, sizeof bs, &bs };
    VkComputePipelineCreateInfo_ ci;
    memset(&ci, 0, sizeof ci);
    ci.sType = I8VK_ST_COMPUTE;
    ci.stage.sType = I8VK_ST_STAGE;
    ci.stage.stage = I8VK_STAGE_COMPUTE;
    ci.stage.module = mod;
    ci.stage.pName = "main";
    ci.stage.pSpecializationInfo = block > 0 ? &si : NULL;
    ci.layout = b->pl;
    ci.basePipelineIndex = -1;
    VkHandle_ p = 0;
    if (b->f.vkCreateComputePipelines(b->dev, 0, 1, &ci, NULL, &p) != 0) return 0;
    return p;
}

static int blk_index(int block)
{
    for (int i = 0; i < NBLK; i++) if ((32 << i) == block) return i;
    return -1;
}

typedef struct { VkHandle_ buf, mem; void *map; VkDeviceSize_ size; } vk_buf;

/* readback = 1 for the output buffer. Uploads prefer DEVICE_LOCAL
 * (write-combined BAR memory on a dGPU is fine for one sequential
 * write). The output prefers HOST_CACHED: reading 8-32 MB back from
 * uncached device-local memory took seconds on the RTX 3050 Ti (Dec 1).
 * NTSE_I8_FAST=0 restores the old choice (DEVICE_LOCAL for all). */
static int buf_make(vk_be *b, vk_buf *o, VkDeviceSize_ size, int readback)
{
    int cached = readback && ntse_i8_fast_enabled();
    memset(o, 0, sizeof *o);
    o->size = size ? size : 4;
    VkBufferCreateInfo_ ci = { I8VK_ST_BUFFER, NULL, 0, o->size, I8VK_BUF_STORAGE, 0, 0, NULL };
    if (b->f.vkCreateBuffer(b->dev, &ci, NULL, &o->buf) != 0) return -1;
    VkMemoryRequirements_ rq;
    b->f.vkGetBufferMemoryRequirements(b->dev, o->buf, &rq);
    uint32_t want = I8VK_MEM_HOST_VISIBLE | I8VK_MEM_HOST_COHERENT;
    int best = -1;
    for (uint32_t i = 0; i < b->mp.memoryTypeCount; i++) {
        if (!(rq.memoryTypeBits & (1u << i))) continue;
        uint32_t fl = b->mp.memoryTypes[i].propertyFlags;
        if ((fl & want) != want) continue;
        if (best < 0) { best = (int)i; continue; }
        uint32_t bf = b->mp.memoryTypes[best].propertyFlags;
        if (cached) {
            /* cached first; among equals, device-local */
            int c1 = !!(fl & I8VK_MEM_HOST_CACHED), c0 = !!(bf & I8VK_MEM_HOST_CACHED);
            if (c1 > c0 || (c1 == c0 && (fl & I8VK_MEM_DEVICE_LOCAL) && !(bf & I8VK_MEM_DEVICE_LOCAL)))
                best = (int)i;
        } else if ((fl & I8VK_MEM_DEVICE_LOCAL) && !(bf & I8VK_MEM_DEVICE_LOCAL)) {
            best = (int)i;
        }
    }
    if (best < 0) return -1;
    VkMemoryAllocateInfo_ ai = { I8VK_ST_MEMALLOC, NULL, rq.size, (uint32_t)best };
    if (b->f.vkAllocateMemory(b->dev, &ai, NULL, &o->mem) != 0) return -1;
    if (b->f.vkBindBufferMemory(b->dev, o->buf, o->mem, 0) != 0) return -1;
    if (b->f.vkMapMemory(b->dev, o->mem, 0, o->size, 0, &o->map) != 0) return -1;
    return 0;
}

static void buf_free(vk_be *b, vk_buf *o)
{
    if (o->map) b->f.vkUnmapMemory(b->dev, o->mem);
    if (o->buf) b->f.vkDestroyBuffer(b->dev, o->buf, NULL);
    if (o->mem) b->f.vkFreeMemory(b->dev, o->mem, NULL);
    memset(o, 0, sizeof *o);
}

static void pack_into(void *dst, const int8_t *src, int rows, int64_t K, int64_t K4)
{
    memset(dst, 0, (size_t)rows * (size_t)K4 * 4);
    for (int r = 0; r < rows; r++)
        memcpy((char *)dst + (size_t)r * K4 * 4, src + (size_t)r * K, (size_t)K);
}

static int vk_gemm(void *vb, const int8_t *A, const int8_t *B, int64_t *Y,
                   int M, int N, int64_t K, int64_t chunk, int block,
                   int reps, double *kernel_s, const char **path)
{
    vk_be *b = (vk_be *)vb;
    vk_api *f = &b->f;
    int64_t K4 = ((K + 15) / 16) * 4; /* rows padded to 16 bytes */
    int64_t chunk4 = chunk / 4;
    int64_t chunk16 = chunk / 16;
    /* shader indexing is 32-bit: refuse (caller falls back to C) when a
     * matrix or the output would not fit */
    if ((int64_t)M * K4 >= 0x7fffffff || (int64_t)N * K4 >= 0x7fffffff ||
        (int64_t)M * N >= 0x7fffffff || chunk4 > 0x7fffffff)
        return NTSE_I8_E_NODEV;
    VkDeviceSize_ sa = (VkDeviceSize_)M * K4 * 4, sb = (VkDeviceSize_)N * K4 * 4,
                  sy = (VkDeviceSize_)M * N * 8;
    if (sa > b->max_ssbo || sb > b->max_ssbo || sy > b->max_ssbo) return NTSE_I8_E_NODEV;
    int tile_chunks = (int)(chunk4 / 16);
    int use_tile = b->p_tile && M >= 16 && N >= 16 && tile_chunks >= 1;
    int bs = block > 0 ? block : 64;
    /* as in the CUDA lane: N = 1 is faster on the baseline GEMV
     * (3050 Ti and UHD, Dec 1); x8-col from v4_min_n up */
    int use_v4 = !use_tile && N >= b->v4_min_n && chunk16 >= 1 && ntse_i8_fast_enabled() && b->mod_gemv4 && bs <= 256;
    VkHandle_ pipe;
    if (use_tile) {
        pipe = b->p_tile;
        if ((uint32_t)((N + 63) / 64) > b->max_wg[0]) return NTSE_I8_E_NODEV;
    } else if (use_v4) {
        int bi = blk_index(bs);
        if (bi < 0 || (uint32_t)bs > b->max_invoc) return NTSE_I8_E_ARG;
        if (!b->p_gemv4[bi]) b->p_gemv4[bi] = make_pipe(b, b->mod_gemv4, bs);
        if (!b->p_gemv4[bi]) return NTSE_I8_E_DEVICE;
        pipe = b->p_gemv4[bi];
        if ((uint32_t)((N + 7) / 8) > b->max_wg[0]) return NTSE_I8_E_NODEV;
    } else {
        int bi = blk_index(bs);
        if (bi < 0 || (uint32_t)bs > b->max_invoc) return NTSE_I8_E_ARG;
        if (!b->p_gemv[bi]) b->p_gemv[bi] = make_pipe(b, b->mod_gemv, bs);
        if (!b->p_gemv[bi]) return NTSE_I8_E_DEVICE;
        pipe = b->p_gemv[bi];
        if ((uint32_t)N > b->max_wg[0]) return NTSE_I8_E_NODEV;
    }
    vk_buf ba, bb, by;
    memset(&ba, 0, sizeof ba); memset(&bb, 0, sizeof bb); memset(&by, 0, sizeof by);
    int rc = NTSE_I8_E_MEM;
    if (buf_make(b, &ba, sa, 0) || buf_make(b, &bb, sb, 0) || buf_make(b, &by, sy, 1)) goto done;
    pack_into(ba.map, A, M, K, K4);
    pack_into(bb.map, B, N, K, K4);
    rc = NTSE_I8_E_DEVICE;
    {
        VkDescriptorBufferInfo_ bi[3] = { { ba.buf, 0, ba.size }, { bb.buf, 0, bb.size },
                                          { by.buf, 0, by.size } };
        VkWriteDescriptorSet_ w[3];
        for (int i = 0; i < 3; i++) {
            VkWriteDescriptorSet_ t = { I8VK_ST_WRITEDS, NULL, b->ds, (uint32_t)i, 0, 1,
                                        I8VK_DESC_STORAGE_BUFFER, NULL, &bi[i], NULL };
            w[i] = t;
        }
        f->vkUpdateDescriptorSets(b->dev, 3, w, 0, NULL);
    }
    if (f->vkResetCommandBuffer(b->cb, 0) != 0) goto done;
    {
        VkCommandBufferBeginInfo_ bi = { I8VK_ST_CBBEGIN, NULL, I8VK_CB_ONE_TIME, NULL };
        if (f->vkBeginCommandBuffer(b->cb, &bi) != 0) goto done;
    }
    {
        VkMemoryBarrier_ hb = { I8VK_ST_MEMBARRIER, NULL, I8VK_ACC_HOST_WRITE, I8VK_ACC_SHADER_READ };
        f->vkCmdPipelineBarrier(b->cb, I8VK_PS_HOST, I8VK_PS_COMPUTE, 0, 1, &hb, 0, NULL, 0, NULL);
    }
    f->vkCmdBindPipeline(b->cb, 1 /* COMPUTE */, pipe);
    f->vkCmdBindDescriptorSets(b->cb, 1, b->pl, 0, 1, &b->ds, 0, NULL);
    int use_ts = b->qpool && b->ts_bits > 0 && kernel_s;
    if (use_ts) {
        f->vkCmdResetQueryPool(b->cb, b->qpool, 0, 2);
        f->vkCmdWriteTimestamp(b->cb, I8VK_PS_TOP, b->qpool, 0);
    }
    for (int r = 0; r < reps; r++) {
        if (r) {
            VkMemoryBarrier_ cb2 = { I8VK_ST_MEMBARRIER, NULL, I8VK_ACC_SHADER_WRITE, I8VK_ACC_SHADER_WRITE };
            f->vkCmdPipelineBarrier(b->cb, I8VK_PS_COMPUTE, I8VK_PS_COMPUTE, 0, 1, &cb2, 0, NULL, 0, NULL);
        }
        if (use_tile) {
            uint32_t gx = (uint32_t)((N + 63) / 64);
            int rows_per = (int)(b->max_wg[1] > 1024 ? 1024 : b->max_wg[1]) * 64;
            for (int m0 = 0; m0 < M; m0 += rows_per) {
                int pc[5] = { M, N, (int)K4, tile_chunks, m0 };
                int mr = M - m0 < rows_per ? M - m0 : rows_per;
                f->vkCmdPushConstants(b->cb, b->pl, I8VK_STAGE_COMPUTE, 0, sizeof pc, pc);
                f->vkCmdDispatch(b->cb, gx, (uint32_t)((mr + 63) / 64), 1);
            }
        } else {
            int rows_per = (int)(b->max_wg[1] > 65535 ? 65535 : b->max_wg[1]);
            for (int m0 = 0; m0 < M; m0 += rows_per) {
                int pc[5] = { M, N, use_v4 ? (int)(K4 / 4) : (int)K4,
                              use_v4 ? (int)chunk16 : (int)chunk4, m0 };
                int mr = M - m0 < rows_per ? M - m0 : rows_per;
                f->vkCmdPushConstants(b->cb, b->pl, I8VK_STAGE_COMPUTE, 0, sizeof pc, pc);
                f->vkCmdDispatch(b->cb, use_v4 ? (uint32_t)((N + 7) / 8) : (uint32_t)N, (uint32_t)mr, 1);
            }
        }
    }
    if (use_ts) f->vkCmdWriteTimestamp(b->cb, I8VK_PS_BOTTOM, b->qpool, 1);
    {
        VkMemoryBarrier_ hb = { I8VK_ST_MEMBARRIER, NULL, I8VK_ACC_SHADER_WRITE, I8VK_ACC_HOST_READ };
        f->vkCmdPipelineBarrier(b->cb, I8VK_PS_COMPUTE, I8VK_PS_HOST, 0, 1, &hb, 0, NULL, 0, NULL);
    }
    if (f->vkEndCommandBuffer(b->cb) != 0) goto done;
    {
        if (f->vkResetFences(b->dev, 1, &b->fence) != 0) goto done;
        VkSubmitInfo_ si = { I8VK_ST_SUBMIT, NULL, 0, NULL, NULL, 1, &b->cb, 0, NULL };
        double t0 = ntse_i8_now_s();
        if (f->vkQueueSubmit(b->q, 1, &si, b->fence) != 0) goto done;
        if (f->vkWaitForFences(b->dev, 1, &b->fence, 1, 600ull * 1000000000ull) != 0) {
            if (f->vkDeviceWaitIdle) f->vkDeviceWaitIdle(b->dev);
            goto done;
        }
        double th = ntse_i8_now_s() - t0;
        if (kernel_s) {
            uint64_t ts[2] = { 0, 0 };
            if (use_ts && f->vkGetQueryPoolResults(b->dev, b->qpool, 0, 2, sizeof ts, ts, 8,
                                                   I8VK_QR_64 | I8VK_QR_WAIT) == 0 && ts[1] > ts[0]) {
                uint64_t d = ts[1] - ts[0];
                if (b->ts_bits < 64) d &= (1ull << b->ts_bits) - 1;
                *kernel_s = (double)d * b->ts_period * 1e-9 / reps;
            } else {
                *kernel_s = th / reps;
            }
        }
    }
    {
        const uint32_t *yw = (const uint32_t *)by.map;
        for (size_t i = 0; i < (size_t)M * N; i++) {
            uint64_t u = (uint64_t)yw[2 * i] | ((uint64_t)yw[2 * i + 1] << 32);
            int64_t s;
            memcpy(&s, &u, sizeof s);
            Y[i] = s;
        }
    }
    *path = use_tile ? (b->dotext ? "vulkan tile 64x64, integer-dot" : "vulkan tile 64x64, plain int")
          : use_v4 ? (b->dotext ? "vulkan gemv ivec4 x8-col, integer-dot" : "vulkan gemv ivec4 x8-col, plain int")
                   : (b->dotext ? "vulkan gemv (baseline), integer-dot" : "vulkan gemv (baseline), plain int");
    rc = NTSE_I8_OK;
done:
    buf_free(b, &ba);
    buf_free(b, &bb);
    buf_free(b, &by);
    return rc;
}

static const i8_ops vk_ops = { vk_gemm, vk_destroy };

static int has_ext(vk_be *b, VkPhysicalDevice_ pd, const char *name)
{
    uint32_t n = 0;
    if (b->f.vkEnumerateDeviceExtensionProperties(pd, NULL, &n, NULL) != 0 || !n) return 0;
    VkExtensionProperties_ *e = (VkExtensionProperties_ *)calloc(n, sizeof *e);
    if (!e) return 0;
    int found = 0;
    if (b->f.vkEnumerateDeviceExtensionProperties(pd, NULL, &n, e) == 0)
        for (uint32_t i = 0; i < n; i++) if (!strcmp(e[i].extensionName, name)) found = 1;
    free(e);
    return found;
}

void *i8_vk_open(const i8_ops **ops, unsigned flags, char *name, size_t nl,
                 int *software, char *why, size_t wl)
{
    vk_be *b = (vk_be *)calloc(1, sizeof *b);
    if (!b) return NULL;
#ifdef _WIN32
    b->lib = i8_dl_open("vulkan-1.dll");
#else
    b->lib = i8_dl_open("libvulkan.so.1");
#endif
    if (!b->lib) { snprintf(why, wl, "Vulkan loader not found"); goto fail; }
    PFN_gipa_ gipa;
    {
        void *p = i8_dl_sym(b->lib, "vkGetInstanceProcAddr");
        if (!p) { snprintf(why, wl, "vkGetInstanceProcAddr missing"); goto fail; }
        memcpy(&gipa, &p, sizeof p);
    }
    {
        PFN_void_ p = gipa(NULL, "vkCreateInstance");
        if (!p) { snprintf(why, wl, "vkCreateInstance missing"); goto fail; }
        memcpy(&b->f.vkCreateInstance, &p, sizeof p);
    }
    VkApplicationInfo_ ai = { I8VK_ST_APP, NULL, "ntse-int8", 1, "ntse", 1, I8VK_API_1_1 };
    VkInstanceCreateInfo_ ici = { I8VK_ST_INSTANCE, NULL, 0, &ai, 0, NULL, 0, NULL };
    if (b->f.vkCreateInstance(&ici, NULL, &b->inst) != 0) { snprintf(why, wl, "vkCreateInstance failed (Vulkan 1.1 needed)"); goto fail; }
    if (load_inst(b, gipa) != 0) { snprintf(why, wl, "Vulkan 1.1 instance entry points missing"); goto fail; }
    uint32_t n = 0;
    if (b->f.vkEnumeratePhysicalDevices(b->inst, &n, NULL) != 0 || !n) { snprintf(why, wl, "no Vulkan device"); goto fail; }
    if (n > 16) n = 16;
    VkPhysicalDevice_ pds[16];
    if (b->f.vkEnumeratePhysicalDevices(b->inst, &n, pds) < 0) { snprintf(why, wl, "device enumeration failed"); goto fail; }
    const char *de = getenv("NTSE_I8_VK_DEVICE");
    const char *pref = getenv("NTSE_I8_VK_PREFER"); /* "discrete": dGPU first */
    int pref_d = pref && !strcmp(pref, "discrete");
    int pick = -1, best = -1;
    unsigned char props[I8VK_PROPS_SIZE + 64];
    for (uint32_t i = 0; i < n; i++) {
        memset(props, 0, sizeof props);
        b->f.vkGetPhysicalDeviceProperties(pds[i], props);
        uint32_t api, type;
        memcpy(&api, props + I8VK_OFF_API, 4);
        memcpy(&type, props + I8VK_OFF_DEVTYPE, 4);
        if (api < I8VK_API_1_1) continue;
        int score = type == I8VK_DEVTYPE_INTEGRATED ? 4 : type == I8VK_DEVTYPE_DISCRETE ? 3 :
                    type == I8VK_DEVTYPE_VIRTUAL ? 2 : 0;
        if (type == I8VK_DEVTYPE_CPU && (flags & NTSE_I8_F_ALLOW_SOFTWARE)) score = 1;
        if (pref_d && type == I8VK_DEVTYPE_DISCRETE) score = 50;
        if (de && *de && atoi(de) == (int)i) score = 100;
        if (score > best && score > 0) { best = score; pick = (int)i; }
    }
    if (pick < 0) {
        snprintf(why, wl, "no hardware Vulkan 1.1 GPU (software devices need NTSE_I8_F_ALLOW_SOFTWARE)");
        goto fail;
    }
    b->pd = pds[pick];
    memset(props, 0, sizeof props);
    b->f.vkGetPhysicalDeviceProperties(b->pd, props);
    uint32_t api, type, vendor;
    memcpy(&api, props + I8VK_OFF_API, 4);
    memcpy(&type, props + I8VK_OFF_DEVTYPE, 4);
    memcpy(&vendor, props + I8VK_OFF_VENDOR, 4);
    memcpy(b->max_wg, props + I8VK_OFF_MAX_WG_COUNT, 12);
    memcpy(&b->max_invoc, props + I8VK_OFF_MAX_WG_INVOC, 4);
    memcpy(&b->max_ssbo, props + I8VK_OFF_MAX_SSBO_RANGE, 4);
    memcpy(&b->ts_period, props + I8VK_OFF_TS_PERIOD, 4);
    char dname[257];
    memcpy(dname, props + I8VK_OFF_NAME, 256);
    dname[256] = 0;
    *software = type == I8VK_DEVTYPE_CPU;
    /* profiled Dec 1 (real-world, NTSE_I8_FAST on vs off): on the UHD iGPU
     * x8-col loses at N = 2 (0.563 vs 0.493 ms, integer-dot) and wins from
     * N = 4 (0.617 vs 0.959 ms); on the RTX 3050 Ti it already wins at 2 */
    b->v4_min_n = type == I8VK_DEVTYPE_INTEGRATED ? 4 : I8_V4_MIN_N;
    b->f.vkGetPhysicalDeviceMemoryProperties(b->pd, &b->mp);

    /* integer dot product: core in 1.3, else the KHR extension */
    int ext = has_ext(b, b->pd, "VK_KHR_shader_integer_dot_product");
    int core13 = api >= ((1u << 22) | (3u << 12));
    VkPhysicalDeviceIntDotFeatures_ idf = { I8VK_ST_INTDOT, NULL, 0 };
    VkPhysicalDeviceFeatures2_ f2;
    memset(&f2, 0, sizeof f2);
    f2.sType = I8VK_ST_FEATURES2;
    if (ext || core13) f2.pNext = &idf;
    b->f.vkGetPhysicalDeviceFeatures2(b->pd, &f2);
    const char *dt = getenv("NTSE_I8_VK_DOTEXT");
    b->dotext = (ext || core13) && idf.shaderIntegerDotProduct &&
                !(flags & NTSE_I8_F_NO_DOTEXT) && !(dt && dt[0] == '0');

    uint32_t nq = 0;
    b->f.vkGetPhysicalDeviceQueueFamilyProperties(b->pd, &nq, NULL);
    if (nq > 16) nq = 16;
    VkQueueFamilyProperties_ qf[16];
    b->f.vkGetPhysicalDeviceQueueFamilyProperties(b->pd, &nq, qf);
    int fam = -1;
    for (uint32_t i = 0; i < nq; i++)
        if (qf[i].queueFlags & I8VK_QUEUE_COMPUTE) { fam = (int)i; break; }
    if (fam < 0) { snprintf(why, wl, "no compute queue"); goto fail; }
    b->qfam = (uint32_t)fam;
    b->ts_bits = qf[fam].timestampValidBits;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo_ qci = { I8VK_ST_DEVQ, NULL, 0, b->qfam, 1, &prio };
    VkPhysicalDeviceIntDotFeatures_ en = { I8VK_ST_INTDOT, NULL, 1 };
    const char *exts[1] = { "VK_KHR_shader_integer_dot_product" };
    VkDeviceCreateInfo_ dci = { I8VK_ST_DEVICE, b->dotext ? &en : NULL, 0, 1, &qci, 0, NULL,
                                b->dotext ? 1u : 0u, exts, NULL };
    if (b->f.vkCreateDevice(b->pd, &dci, NULL, &b->dev) != 0) { b->dev = NULL; snprintf(why, wl, "vkCreateDevice failed"); goto fail; }
    if (load_dev(b) != 0) { snprintf(why, wl, "device entry points missing"); goto fail; }
    b->f.vkGetDeviceQueue(b->dev, b->qfam, 0, &b->q);

    VkDescriptorSetLayoutBinding_ bind[3];
    for (int i = 0; i < 3; i++) {
        VkDescriptorSetLayoutBinding_ t = { (uint32_t)i, I8VK_DESC_STORAGE_BUFFER, 1, I8VK_STAGE_COMPUTE, NULL };
        bind[i] = t;
    }
    VkDescriptorSetLayoutCreateInfo_ dl = { I8VK_ST_DSL, NULL, 0, 3, bind };
    VkPushConstantRange_ pcr = { I8VK_STAGE_COMPUTE, 0, 5 * 4 };
    VkDescriptorPoolSize_ ps = { I8VK_DESC_STORAGE_BUFFER, 3 };
    VkDescriptorPoolCreateInfo_ dp = { I8VK_ST_DPOOL, NULL, 0, 1, 1, &ps };
    VkCommandPoolCreateInfo_ cp = { I8VK_ST_CPOOL, NULL, 2 /* RESET_COMMAND_BUFFER */, b->qfam };
    VkFenceCreateInfo_ fc = { I8VK_ST_FENCE, NULL, 0 };
    if (b->f.vkCreateDescriptorSetLayout(b->dev, &dl, NULL, &b->dsl) != 0) goto fail_obj;
    {
        VkPipelineLayoutCreateInfo_ pl = { I8VK_ST_PLAYOUT, NULL, 0, 1, &b->dsl, 1, &pcr };
        if (b->f.vkCreatePipelineLayout(b->dev, &pl, NULL, &b->pl) != 0) goto fail_obj;
    }
    if (b->f.vkCreateDescriptorPool(b->dev, &dp, NULL, &b->dpool) != 0) goto fail_obj;
    {
        VkDescriptorSetAllocateInfo_ da = { I8VK_ST_DSALLOC, NULL, b->dpool, 1, &b->dsl };
        if (b->f.vkAllocateDescriptorSets(b->dev, &da, &b->ds) != 0) goto fail_obj;
    }
    if (b->f.vkCreateCommandPool(b->dev, &cp, NULL, &b->cpool) != 0) goto fail_obj;
    {
        VkCommandBufferAllocateInfo_ ca = { I8VK_ST_CBALLOC, NULL, b->cpool, 0, 1 };
        if (b->f.vkAllocateCommandBuffers(b->dev, &ca, &b->cb) != 0) goto fail_obj;
    }
    if (b->f.vkCreateFence(b->dev, &fc, NULL, &b->fence) != 0) goto fail_obj;
    if (b->ts_bits) {
        VkQueryPoolCreateInfo_ qp = { I8VK_ST_QUERYPOOL, NULL, 0, I8VK_QUERY_TIMESTAMP, 2, 0 };
        if (b->f.vkCreateQueryPool(b->dev, &qp, NULL, &b->qpool) != 0) b->qpool = 0;
    }
    if (b->dotext) {
        b->mod_gemv = make_module(b, i8_spv_gemv_ext, sizeof i8_spv_gemv_ext);
        b->mod_tile = make_module(b, i8_spv_tile_ext, sizeof i8_spv_tile_ext);
        b->mod_gemv4 = make_module(b, i8_spv_gemv4_ext, sizeof i8_spv_gemv4_ext);
    } else {
        b->mod_gemv = make_module(b, i8_spv_gemv_plain, sizeof i8_spv_gemv_plain);
        b->mod_tile = make_module(b, i8_spv_tile_plain, sizeof i8_spv_tile_plain);
        b->mod_gemv4 = make_module(b, i8_spv_gemv4_plain, sizeof i8_spv_gemv4_plain);
    }
    if (!b->mod_gemv || !b->mod_tile || !b->mod_gemv4) goto fail_obj;
    b->p_gemv[1] = make_pipe(b, b->mod_gemv, 64);
    if (!b->p_gemv[1]) goto fail_obj;
    if (b->max_invoc >= 256) b->p_tile = make_pipe(b, b->mod_tile, 0); /* NULL -> gemv only */
    {
        static const char *tn[] = { "other", "integrated GPU", "discrete GPU", "virtual GPU", "CPU (software)" };
        snprintf(name, nl, "Vulkan %s [%s, vendor 0x%04x, api %u.%u, %s]", dname,
                 tn[type <= 4 ? type : 0], vendor, api >> 22, (api >> 12) & 1023,
                 b->dotext ? "integer-dot" : "plain int");
    }
    *ops = &vk_ops;
    return b;
fail_obj:
    snprintf(why, wl, "Vulkan object creation failed");
fail:
    vk_destroy(b);
    return NULL;
}
