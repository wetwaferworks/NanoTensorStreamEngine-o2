/* test_i8_vkdecl.c - check src/i8_vk_decl.h (hand-written Vulkan
 * subset) against the real <vulkan/vulkan.h>: sizes, offsets, enum
 * values. Built only where the SDK header exists. Cortana. */
#include <stdio.h>
#include <stddef.h>
#include <vulkan/vulkan.h>
#include "../src/i8_vk_decl.h"

static int fails, passes;
#define EQ(a, b) do { if ((size_t)(a) == (size_t)(b)) passes++; else { fails++; printf("FAIL %s = %zu, real %s = %zu\n", #a, (size_t)(a), #b, (size_t)(b)); } } while (0)
#define SZ(m, r) EQ(sizeof(m), sizeof(r))
#define OF(m, r, f) EQ(offsetof(m, f), offsetof(r, f))

int main(void)
{
    SZ(VkApplicationInfo_, VkApplicationInfo); OF(VkApplicationInfo_, VkApplicationInfo, apiVersion);
    SZ(VkInstanceCreateInfo_, VkInstanceCreateInfo); OF(VkInstanceCreateInfo_, VkInstanceCreateInfo, ppEnabledExtensionNames);
    SZ(VkDeviceQueueCreateInfo_, VkDeviceQueueCreateInfo); OF(VkDeviceQueueCreateInfo_, VkDeviceQueueCreateInfo, pQueuePriorities);
    SZ(VkDeviceCreateInfo_, VkDeviceCreateInfo); OF(VkDeviceCreateInfo_, VkDeviceCreateInfo, pEnabledFeatures);
    OF(VkDeviceCreateInfo_, VkDeviceCreateInfo, ppEnabledExtensionNames);
    SZ(VkQueueFamilyProperties_, VkQueueFamilyProperties); OF(VkQueueFamilyProperties_, VkQueueFamilyProperties, timestampValidBits);
    SZ(VkPhysicalDeviceMemoryProperties_, VkPhysicalDeviceMemoryProperties);
    OF(VkPhysicalDeviceMemoryProperties_, VkPhysicalDeviceMemoryProperties, memoryHeaps);
    OF(VkPhysicalDeviceMemoryProperties_, VkPhysicalDeviceMemoryProperties, memoryHeapCount);
    SZ(VkMemoryRequirements_, VkMemoryRequirements); OF(VkMemoryRequirements_, VkMemoryRequirements, memoryTypeBits);
    SZ(VkExtensionProperties_, VkExtensionProperties);
    SZ(VkPhysicalDeviceIntDotFeatures_, VkPhysicalDeviceShaderIntegerDotProductFeatures);
    SZ(VkPhysicalDeviceFeatures2_, VkPhysicalDeviceFeatures2);
    SZ(VkMemoryAllocateInfo_, VkMemoryAllocateInfo); OF(VkMemoryAllocateInfo_, VkMemoryAllocateInfo, memoryTypeIndex);
    SZ(VkFenceCreateInfo_, VkFenceCreateInfo);
    SZ(VkBufferCreateInfo_, VkBufferCreateInfo); OF(VkBufferCreateInfo_, VkBufferCreateInfo, size); OF(VkBufferCreateInfo_, VkBufferCreateInfo, pQueueFamilyIndices);
    SZ(VkShaderModuleCreateInfo_, VkShaderModuleCreateInfo); OF(VkShaderModuleCreateInfo_, VkShaderModuleCreateInfo, pCode);
    SZ(VkSpecializationMapEntry_, VkSpecializationMapEntry); SZ(VkSpecializationInfo_, VkSpecializationInfo);
    OF(VkSpecializationInfo_, VkSpecializationInfo, pData);
    SZ(VkPipelineShaderStageCreateInfo_, VkPipelineShaderStageCreateInfo); OF(VkPipelineShaderStageCreateInfo_, VkPipelineShaderStageCreateInfo, pSpecializationInfo);
    SZ(VkComputePipelineCreateInfo_, VkComputePipelineCreateInfo); OF(VkComputePipelineCreateInfo_, VkComputePipelineCreateInfo, layout);
    OF(VkComputePipelineCreateInfo_, VkComputePipelineCreateInfo, basePipelineIndex);
    SZ(VkPushConstantRange_, VkPushConstantRange);
    SZ(VkPipelineLayoutCreateInfo_, VkPipelineLayoutCreateInfo); OF(VkPipelineLayoutCreateInfo_, VkPipelineLayoutCreateInfo, pPushConstantRanges);
    SZ(VkDescriptorSetLayoutBinding_, VkDescriptorSetLayoutBinding); OF(VkDescriptorSetLayoutBinding_, VkDescriptorSetLayoutBinding, pImmutableSamplers);
    SZ(VkDescriptorSetLayoutCreateInfo_, VkDescriptorSetLayoutCreateInfo);
    SZ(VkDescriptorPoolSize_, VkDescriptorPoolSize); SZ(VkDescriptorPoolCreateInfo_, VkDescriptorPoolCreateInfo);
    SZ(VkDescriptorSetAllocateInfo_, VkDescriptorSetAllocateInfo); OF(VkDescriptorSetAllocateInfo_, VkDescriptorSetAllocateInfo, pSetLayouts);
    SZ(VkDescriptorBufferInfo_, VkDescriptorBufferInfo);
    SZ(VkWriteDescriptorSet_, VkWriteDescriptorSet); OF(VkWriteDescriptorSet_, VkWriteDescriptorSet, pBufferInfo);
    SZ(VkCommandPoolCreateInfo_, VkCommandPoolCreateInfo); SZ(VkCommandBufferAllocateInfo_, VkCommandBufferAllocateInfo);
    SZ(VkCommandBufferBeginInfo_, VkCommandBufferBeginInfo);
    SZ(VkSubmitInfo_, VkSubmitInfo); OF(VkSubmitInfo_, VkSubmitInfo, pSignalSemaphores);
    SZ(VkMemoryBarrier_, VkMemoryBarrier); SZ(VkQueryPoolCreateInfo_, VkQueryPoolCreateInfo);
    EQ(I8VK_PROPS_SIZE, sizeof(VkPhysicalDeviceProperties));
    EQ(I8VK_OFF_API, offsetof(VkPhysicalDeviceProperties, apiVersion));
    EQ(I8VK_OFF_VENDOR, offsetof(VkPhysicalDeviceProperties, vendorID));
    EQ(I8VK_OFF_DEVTYPE, offsetof(VkPhysicalDeviceProperties, deviceType));
    EQ(I8VK_OFF_NAME, offsetof(VkPhysicalDeviceProperties, deviceName));
    size_t L = offsetof(VkPhysicalDeviceProperties, limits);
    EQ(I8VK_OFF_MAX_WG_COUNT, L + offsetof(VkPhysicalDeviceLimits, maxComputeWorkGroupCount));
    EQ(I8VK_OFF_MAX_WG_INVOC, L + offsetof(VkPhysicalDeviceLimits, maxComputeWorkGroupInvocations));
    EQ(I8VK_OFF_MAX_SSBO_RANGE, L + offsetof(VkPhysicalDeviceLimits, maxStorageBufferRange));
    EQ(I8VK_OFF_TS_PERIOD, L + offsetof(VkPhysicalDeviceLimits, timestampPeriod));
    EQ(I8VK_FEAT_SHADER_INT64 * 4, offsetof(VkPhysicalDeviceFeatures, shaderInt64));
    EQ(I8VK_ST_INSTANCE, VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO); EQ(I8VK_ST_SUBMIT, VK_STRUCTURE_TYPE_SUBMIT_INFO);
    EQ(I8VK_ST_MEMALLOC, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO); EQ(I8VK_ST_FENCE, VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
    EQ(I8VK_ST_QUERYPOOL, VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO); EQ(I8VK_ST_BUFFER, VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
    EQ(I8VK_ST_SHADERMOD, VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO); EQ(I8VK_ST_STAGE, VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
    EQ(I8VK_ST_COMPUTE, VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO); EQ(I8VK_ST_PLAYOUT, VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
    EQ(I8VK_ST_DSL, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO); EQ(I8VK_ST_DPOOL, VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
    EQ(I8VK_ST_DSALLOC, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO); EQ(I8VK_ST_WRITEDS, VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
    EQ(I8VK_ST_CPOOL, VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO); EQ(I8VK_ST_CBALLOC, VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
    EQ(I8VK_ST_CBBEGIN, VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO); EQ(I8VK_ST_MEMBARRIER, VK_STRUCTURE_TYPE_MEMORY_BARRIER);
    EQ(I8VK_ST_FEATURES2, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
    EQ(I8VK_ST_INTDOT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES);
    EQ(I8VK_PS_TOP, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT); EQ(I8VK_PS_COMPUTE, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    EQ(I8VK_PS_BOTTOM, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT); EQ(I8VK_PS_HOST, VK_PIPELINE_STAGE_HOST_BIT);
    EQ(I8VK_ACC_SHADER_READ, VK_ACCESS_SHADER_READ_BIT); EQ(I8VK_ACC_SHADER_WRITE, VK_ACCESS_SHADER_WRITE_BIT);
    EQ(I8VK_ACC_HOST_READ, VK_ACCESS_HOST_READ_BIT); EQ(I8VK_ACC_HOST_WRITE, VK_ACCESS_HOST_WRITE_BIT);
    EQ(I8VK_DESC_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); EQ(I8VK_BUF_STORAGE, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    EQ(I8VK_STAGE_COMPUTE, VK_SHADER_STAGE_COMPUTE_BIT); EQ(I8VK_QUEUE_COMPUTE, VK_QUEUE_COMPUTE_BIT);
    EQ(I8VK_MEM_DEVICE_LOCAL, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT); EQ(I8VK_MEM_HOST_VISIBLE, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    EQ(I8VK_MEM_HOST_COHERENT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT); EQ(I8VK_MEM_HOST_CACHED, VK_MEMORY_PROPERTY_HOST_CACHED_BIT); EQ(I8VK_QUERY_TIMESTAMP, VK_QUERY_TYPE_TIMESTAMP);
    EQ(I8VK_QR_64, VK_QUERY_RESULT_64_BIT); EQ(I8VK_QR_WAIT, VK_QUERY_RESULT_WAIT_BIT);
    EQ(I8VK_CB_ONE_TIME, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
    EQ(I8VK_DEVTYPE_INTEGRATED, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU); EQ(I8VK_DEVTYPE_CPU, VK_PHYSICAL_DEVICE_TYPE_CPU);
    EQ(I8VK_API_1_1, VK_API_VERSION_1_1);
    EQ(2, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT); EQ(1, VK_PIPELINE_BIND_POINT_COMPUTE);
    printf("%d PASS / %d FAIL (hand Vulkan declarations vs vulkan.h %d.%d.%d)\n", passes, fails,
           VK_API_VERSION_MAJOR(VK_HEADER_VERSION_COMPLETE), VK_API_VERSION_MINOR(VK_HEADER_VERSION_COMPLETE), VK_HEADER_VERSION);
    return fails != 0;
}
