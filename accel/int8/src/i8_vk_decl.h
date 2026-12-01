/* i8_vk_decl.h - the small subset of the Vulkan 1.1 C API the int8 lane
 * uses, declared by hand so the build needs no Vulkan SDK (the
 * workstation has none). Layouts follow the Vulkan registry for 64-bit
 * targets; tests/test_i8_vkdecl.c checks every size and offset here
 * against the real <vulkan/vulkan.h> wherever that header exists.
 * Direction: JD. Cortana. */
#ifndef NTSE_I8_VK_DECL_H
#define NTSE_I8_VK_DECL_H
#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define I8VKAPI __stdcall
#else
#define I8VKAPI
#endif

typedef uint32_t VkFlags_;
typedef uint32_t VkBool32_;
typedef uint64_t VkDeviceSize_;
typedef int32_t VkResult_;
typedef struct VkInstance_T *VkInstance_;
typedef struct VkPhysicalDevice_T *VkPhysicalDevice_;
typedef struct VkDevice_T *VkDevice_;
typedef struct VkQueue_T *VkQueue_;
typedef struct VkCommandBuffer_T *VkCommandBuffer_;
typedef uint64_t VkHandle_; /* every non-dispatchable handle */

typedef void (I8VKAPI *PFN_void_)(void);
typedef PFN_void_ (I8VKAPI *PFN_gipa_)(VkInstance_, const char *);

typedef struct { int32_t sType; const void *pNext; const char *pApplicationName;
    uint32_t applicationVersion; const char *pEngineName; uint32_t engineVersion;
    uint32_t apiVersion; } VkApplicationInfo_;
typedef struct { int32_t sType; const void *pNext; VkFlags_ flags;
    const VkApplicationInfo_ *pApplicationInfo; uint32_t enabledLayerCount;
    const char *const *ppEnabledLayerNames; uint32_t enabledExtensionCount;
    const char *const *ppEnabledExtensionNames; } VkInstanceCreateInfo_;
typedef struct { int32_t sType; const void *pNext; VkFlags_ flags;
    uint32_t queueFamilyIndex; uint32_t queueCount; const float *pQueuePriorities; } VkDeviceQueueCreateInfo_;
typedef struct { int32_t sType; const void *pNext; VkFlags_ flags;
    uint32_t queueCreateInfoCount; const VkDeviceQueueCreateInfo_ *pQueueCreateInfos;
    uint32_t enabledLayerCount; const char *const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char *const *ppEnabledExtensionNames;
    const void *pEnabledFeatures; } VkDeviceCreateInfo_;
typedef struct { uint32_t queueFlags; uint32_t queueCount; uint32_t timestampValidBits;
    uint32_t w, h, d; } VkQueueFamilyProperties_;
typedef struct { uint32_t propertyFlags; uint32_t heapIndex; } VkMemoryType_;
typedef struct { VkDeviceSize_ size; uint32_t flags; } VkMemoryHeap_;
typedef struct { uint32_t memoryTypeCount; VkMemoryType_ memoryTypes[32];
    uint32_t memoryHeapCount; VkMemoryHeap_ memoryHeaps[16]; } VkPhysicalDeviceMemoryProperties_;
typedef struct { VkDeviceSize_ size; VkDeviceSize_ alignment; uint32_t memoryTypeBits; } VkMemoryRequirements_;
typedef struct { char extensionName[256]; uint32_t specVersion; } VkExtensionProperties_;
typedef struct { int32_t sType; void *pNext; VkBool32_ shaderIntegerDotProduct; } VkPhysicalDeviceIntDotFeatures_;
typedef struct { int32_t sType; void *pNext; VkBool32_ features[55]; } VkPhysicalDeviceFeatures2_;
typedef struct { int32_t sType; const void *pNext; VkDeviceSize_ allocationSize;
    uint32_t memoryTypeIndex; } VkMemoryAllocateInfo_;
typedef struct { int32_t sType; const void *pNext; VkFlags_ flags; } VkFenceCreateInfo_;
typedef struct { int32_t sType; const void *pNext; VkFlags_ flags; VkDeviceSize_ size;
    VkFlags_ usage; int32_t sharingMode; uint32_t queueFamilyIndexCount;
    const uint32_t *pQueueFamilyIndices; } VkBufferCreateInfo_;
typedef struct { int32_t sType; const void *pNext; VkFlags_ flags; size_t codeSize;
    const uint32_t *pCode; } VkShaderModuleCreateInfo_;
typedef struct { uint32_t constantID; uint32_t offset; size_t size; } VkSpecializationMapEntry_;
typedef struct { uint32_t mapEntryCount; const VkSpecializationMapEntry_ *pMapEntries;
    size_t dataSize; const void *pData; } VkSpecializationInfo_;
typedef struct { int32_t sType; const void *pNext; VkFlags_ flags; uint32_t stage;
    VkHandle_ module; const char *pName; const VkSpecializationInfo_ *pSpecializationInfo; } VkPipelineShaderStageCreateInfo_;
typedef struct { int32_t sType; const void *pNext; VkFlags_ flags;
    VkPipelineShaderStageCreateInfo_ stage; VkHandle_ layout; VkHandle_ basePipelineHandle;
    int32_t basePipelineIndex; } VkComputePipelineCreateInfo_;
typedef struct { uint32_t stageFlags; uint32_t offset; uint32_t size; } VkPushConstantRange_;
typedef struct { int32_t sType; const void *pNext; VkFlags_ flags; uint32_t setLayoutCount;
    const VkHandle_ *pSetLayouts; uint32_t pushConstantRangeCount;
    const VkPushConstantRange_ *pPushConstantRanges; } VkPipelineLayoutCreateInfo_;
typedef struct { uint32_t binding; int32_t descriptorType; uint32_t descriptorCount;
    uint32_t stageFlags; const VkHandle_ *pImmutableSamplers; } VkDescriptorSetLayoutBinding_;
typedef struct { int32_t sType; const void *pNext; VkFlags_ flags; uint32_t bindingCount;
    const VkDescriptorSetLayoutBinding_ *pBindings; } VkDescriptorSetLayoutCreateInfo_;
typedef struct { int32_t type; uint32_t descriptorCount; } VkDescriptorPoolSize_;
typedef struct { int32_t sType; const void *pNext; VkFlags_ flags; uint32_t maxSets;
    uint32_t poolSizeCount; const VkDescriptorPoolSize_ *pPoolSizes; } VkDescriptorPoolCreateInfo_;
typedef struct { int32_t sType; const void *pNext; VkHandle_ descriptorPool;
    uint32_t descriptorSetCount; const VkHandle_ *pSetLayouts; } VkDescriptorSetAllocateInfo_;
typedef struct { VkHandle_ buffer; VkDeviceSize_ offset; VkDeviceSize_ range; } VkDescriptorBufferInfo_;
typedef struct { int32_t sType; const void *pNext; VkHandle_ dstSet; uint32_t dstBinding;
    uint32_t dstArrayElement; uint32_t descriptorCount; int32_t descriptorType;
    const void *pImageInfo; const VkDescriptorBufferInfo_ *pBufferInfo;
    const VkHandle_ *pTexelBufferView; } VkWriteDescriptorSet_;
typedef struct { int32_t sType; const void *pNext; VkFlags_ flags; uint32_t queueFamilyIndex; } VkCommandPoolCreateInfo_;
typedef struct { int32_t sType; const void *pNext; VkHandle_ commandPool; int32_t level;
    uint32_t commandBufferCount; } VkCommandBufferAllocateInfo_;
typedef struct { int32_t sType; const void *pNext; VkFlags_ flags; const void *pInheritanceInfo; } VkCommandBufferBeginInfo_;
typedef struct { int32_t sType; const void *pNext; uint32_t waitSemaphoreCount;
    const VkHandle_ *pWaitSemaphores; const uint32_t *pWaitDstStageMask;
    uint32_t commandBufferCount; const VkCommandBuffer_ *pCommandBuffers;
    uint32_t signalSemaphoreCount; const VkHandle_ *pSignalSemaphores; } VkSubmitInfo_;
typedef struct { int32_t sType; const void *pNext; uint32_t srcAccessMask; uint32_t dstAccessMask; } VkMemoryBarrier_;
typedef struct { int32_t sType; const void *pNext; VkFlags_ flags; int32_t queryType;
    uint32_t queryCount; uint32_t pipelineStatistics; } VkQueryPoolCreateInfo_;

/* VkPhysicalDeviceProperties is 824 bytes; read by offset. */
#define I8VK_PROPS_SIZE 824
#define I8VK_OFF_API 0
#define I8VK_OFF_VENDOR 8
#define I8VK_OFF_DEVTYPE 16
#define I8VK_OFF_NAME 20
#define I8VK_OFF_MAX_WG_COUNT 516
#define I8VK_OFF_MAX_WG_INVOC 528
#define I8VK_OFF_MAX_SSBO_RANGE 324
#define I8VK_OFF_TS_PERIOD 720
#define I8VK_FEAT_SHADER_INT64 (160 / 4)

enum {
    I8VK_ST_APP = 0, I8VK_ST_INSTANCE = 1, I8VK_ST_DEVQ = 2, I8VK_ST_DEVICE = 3,
    I8VK_ST_SUBMIT = 4, I8VK_ST_MEMALLOC = 5, I8VK_ST_FENCE = 8, I8VK_ST_QUERYPOOL = 11,
    I8VK_ST_BUFFER = 12, I8VK_ST_SHADERMOD = 16, I8VK_ST_STAGE = 18, I8VK_ST_COMPUTE = 29,
    I8VK_ST_PLAYOUT = 30, I8VK_ST_DSL = 32, I8VK_ST_DPOOL = 33, I8VK_ST_DSALLOC = 34,
    I8VK_ST_WRITEDS = 35, I8VK_ST_CPOOL = 39, I8VK_ST_CBALLOC = 40, I8VK_ST_CBBEGIN = 42,
    I8VK_ST_MEMBARRIER = 46, I8VK_ST_FEATURES2 = 1000059000, I8VK_ST_INTDOT = 1000280000
};
#define I8VK_DEVTYPE_INTEGRATED 1
#define I8VK_DEVTYPE_DISCRETE 2
#define I8VK_DEVTYPE_VIRTUAL 3
#define I8VK_DEVTYPE_CPU 4
#define I8VK_QUEUE_COMPUTE 2u
#define I8VK_STAGE_COMPUTE 32u
#define I8VK_DESC_STORAGE_BUFFER 7
#define I8VK_BUF_STORAGE 32u
#define I8VK_MEM_DEVICE_LOCAL 1u
#define I8VK_MEM_HOST_VISIBLE 2u
#define I8VK_MEM_HOST_COHERENT 4u
#define I8VK_MEM_HOST_CACHED 8u
#define I8VK_PS_TOP 1u
#define I8VK_PS_COMPUTE 2048u
#define I8VK_PS_BOTTOM 8192u
#define I8VK_PS_HOST 16384u
#define I8VK_ACC_SHADER_READ 32u
#define I8VK_ACC_SHADER_WRITE 64u
#define I8VK_ACC_HOST_READ 8192u
#define I8VK_ACC_HOST_WRITE 16384u
#define I8VK_QUERY_TIMESTAMP 2
#define I8VK_QR_64 1u
#define I8VK_QR_WAIT 2u
#define I8VK_CB_ONE_TIME 1u
#define I8VK_API_1_1 ((1u << 22) | (1u << 12))
#endif
