// vkt_sync.h -- VkFence handle pooling.
#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_set>
#include <vector>
#include <vulkan/vulkan.h>

namespace vktuning {

struct DeviceState;

struct SyncDeviceState {
    std::mutex fenceMtx;
    std::vector<VkFence> fencePool;
    std::unordered_set<uint64_t> nonPoolableFences;
    std::atomic<uint32_t> fencePoolCount{0};
    std::atomic<uint32_t> nonPoolableCount{0};
};

VkResult dCreateFence(DeviceState* ds, const VkFenceCreateInfo* pCreateInfo,
                      const VkAllocationCallbacks* pAllocator, VkFence* pFence);
void dDestroyFence(DeviceState* ds, VkFence fence, const VkAllocationCallbacks* pAllocator);
VkResult dImportFenceFdKHR(DeviceState* ds, const VkImportFenceFdInfoKHR* pImportFenceFdInfo);

void syncDeviceDestroy(DeviceState* ds);

} // namespace vktuning
