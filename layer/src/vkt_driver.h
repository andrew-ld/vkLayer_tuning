// vkt_driver.h -- entry points of the next layer / driver in the chain.
#pragma once

#include <vulkan/vulkan.h>

#include "vkt_hook.h"

// Single source of truth for all downstream VkDevice entry points resolved via nextGDPA.
// X(Name) loads "vk<Name>"; X_FB(Name, Fallback) loads "vk<Name>" and falls back to
// "vk<Fallback>" when null (e.g. Vulkan 1.3 EXT/KHR entry points promoted to core 1.4).
#define VKT_DEVICE_DRIVER_FNS(X, X_FB)                                                             \
    X(AllocateMemory)                                                                              \
    X(FreeMemory)                                                                                  \
    X(MapMemory)                                                                                   \
    X(UnmapMemory)                                                                                 \
    X(MapMemory2)                                                                                  \
    X(UnmapMemory2)                                                                                \
    X(MapMemory2KHR)                                                                               \
    X(UnmapMemory2KHR)                                                                             \
    X(SetDeviceMemoryPriorityEXT)                                                                  \
    X(CreateImage)                                                                                 \
    X(DestroyImage)                                                                                \
    X(CreateBuffer)                                                                                \
    X(DestroyBuffer)                                                                               \
    X(GetBufferMemoryRequirements)                                                                 \
    X(GetImageMemoryRequirements)                                                                  \
    X(GetImageSparseMemoryRequirements)                                                            \
    X(QueueBindSparse)                                                                             \
    X(QueueSubmit)                                                                                 \
    X(QueueSubmit2)                                                                                \
    X(QueueSubmit2KHR)                                                                             \
    X(QueuePresentKHR)                                                                             \
    X(CreateSwapchainKHR)                                                                          \
    X(DestroySwapchainKHR)                                                                         \
    X(GetSwapchainImagesKHR)                                                                       \
    X(WaitForPresent2KHR)                                                                          \
    X(SetSwapchainPresentTimingQueueSizeEXT)                                                       \
    X(GetSwapchainTimingPropertiesEXT)                                                             \
    X(GetSwapchainTimeDomainPropertiesEXT)                                                         \
    X(GetPastPresentationTimingEXT)                                                                \
    X(GetCalibratedTimestampsKHR)                                                                  \
    X(AntiLagUpdateAMD)                                                                            \
    X(BindImageMemory)                                                                             \
    X(CreateImageView)                                                                             \
    X(DestroyImageView)                                                                            \
    X(CreateShaderModule)                                                                          \
    X(DestroyShaderModule)                                                                         \
    X(CreateDescriptorSetLayout)                                                                   \
    X(DestroyDescriptorSetLayout)                                                                  \
    X(CreatePipelineLayout)                                                                        \
    X(DestroyPipelineLayout)                                                                       \
    X(CreateGraphicsPipelines)                                                                     \
    X(DestroyPipeline)                                                                             \
    X_FB(CopyMemoryToImageEXT, CopyMemoryToImage)                                                  \
    X_FB(TransitionImageLayoutEXT, TransitionImageLayout)                                          \
    X(CreateFence)                                                                                 \
    X(DestroyFence)                                                                                \
    X(GetFenceStatus)                                                                              \
    X(ResetFences)                                                                                 \
    X(WaitForFences)                                                                               \
    X(ImportFenceFdKHR)                                                                            \
    X(CreateCommandPool)                                                                           \
    X(DestroyCommandPool)                                                                          \
    X(AllocateCommandBuffers)                                                                      \
    X(BeginCommandBuffer)                                                                          \
    X(EndCommandBuffer)                                                                            \
    X(CmdPipelineBarrier2)                                                                         \
    X(CmdBeginRendering)                                                                           \
    X(CmdEndRendering)                                                                             \
    X(CmdBindPipeline)                                                                             \
    X_FB(CmdPushDescriptorSetKHR, CmdPushDescriptorSet)                                            \
    X(CmdPushConstants)                                                                            \
    X(CmdSetViewport)                                                                              \
    X(CmdSetScissor)                                                                               \
    X(CmdDraw)                                                                                     \
    X(CmdWriteTimestamp2)                                                                          \
    X(CreateQueryPool)                                                                             \
    X(DestroyQueryPool)                                                                            \
    X(ResetQueryPool)                                                                              \
    X(GetQueryPoolResults)                                                                         \
    X(CreateSemaphore)                                                                             \
    X(DestroySemaphore)                                                                            \
    X(GetSemaphoreCounterValue)                                                                    \
    X(WaitSemaphores)                                                                              \
    X(DeviceWaitIdle)                                                                              \
    X(QueueWaitIdle)                                                                               \
    X(DestroyDevice)                                                                               \
    X(GetDeviceQueue)                                                                              \
    X(GetDeviceQueue2)

namespace vktuning {

struct DriverFns {
    VKT_DEVICE_DRIVER_FNS(VKT_DECL_PFN, VKT_DECL_PFN_FB)
};

inline DriverFns loadDriverFns(PFN_vkGetDeviceProcAddr nextGDPA, VkDevice device) {
    DriverFns fns{};
    VKT_DEVICE_DRIVER_FNS(VKT_LOAD_DEV_PFN, VKT_LOAD_DEV_PFN_FB)
    return fns;
}

} // namespace vktuning
