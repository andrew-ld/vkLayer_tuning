// vkt_sync.h -- VkFence handle pooling.
#pragma once

#include <atomic>
#include <cstdint>
#include <vector>
#include <vulkan/vulkan.h>

#include "vkt_util_containers.h"
#include "vkt_util_lock.h"
#include "vkt_util_vk.h"
#include "vkt_vk_raii.h"

namespace vktuning {

struct DeviceState;

struct SyncDeviceState {
    struct PoolData {
        std::vector<OwnedFence> fencePool;
        HandleSet<FenceKey> nonPoolableFences;
    };

    Guarded<PoolData> pool;
    std::atomic<uint32_t> fencePoolCount{0};
    std::atomic<uint32_t> nonPoolableCount{0};
};

VkResult dCreateFence(DeviceState& ds, const VkFenceCreateInfo* pCreateInfo,
                      const VkAllocationCallbacks* pAllocator, VkFence* pFence);
void dDestroyFence(DeviceState& ds, VkFence fence, const VkAllocationCallbacks* pAllocator);
VkResult dImportFenceFdKHR(DeviceState& ds, const VkImportFenceFdInfoKHR* pImportFenceFdInfo);

void syncDeviceDestroy(DeviceState& ds);

} // namespace vktuning
