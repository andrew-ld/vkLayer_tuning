// vkt_sync.cpp -- VkFence handle pooling via vkResetFences.
#include "vkt_sync.h"

#include "vkt_device.h"
#include "vkt_util.h"

namespace vktuning {

namespace {

void markNonPoolableFence(DeviceState& ds, VkFence fence) {
    if (fence == VK_NULL_HANDLE) return;
    auto pool = ds.sync.pool.lock();
    if (pool->nonPoolableFences.insert(keyOf(fence)).second) {
        ds.sync.nonPoolableCount.store(static_cast<uint32_t>(pool->nonPoolableFences.size()),
                                       std::memory_order_relaxed);
    }
}

} // namespace

VkResult dCreateFence(DeviceState& ds, const VkFenceCreateInfo* pCreateInfo,
                      const VkAllocationCallbacks* pAllocator, VkFence* pFence) {
    if (!ds.drv.CreateFence) return VK_ERROR_FEATURE_NOT_PRESENT;
    if (!ds.cfg.fencePool.enabled || ds.cfg.fencePool.max == 0)
        return ds.drv.CreateFence(ds.device, pCreateInfo, pAllocator, pFence);

    ds.stats.fenceCreates.fetch_add(1, std::memory_order_relaxed);
    const bool poolable =
        (pAllocator == nullptr) && (pCreateInfo != nullptr) && (pCreateInfo->pNext == nullptr) &&
        ((pCreateInfo->flags & ~static_cast<VkFenceCreateFlags>(VK_FENCE_CREATE_SIGNALED_BIT)) ==
         0);
    // Pooled fences are kept unsignaled; reuse directly for unsignaled creates (flags == 0).
    if (poolable && pCreateInfo->flags == 0 && pFence) {
        auto pool = ds.sync.pool.lock();
        if (!pool->fencePool.empty()) {
            *pFence = static_cast<VkFence>(pool->fencePool.back().release());
            pool->fencePool.pop_back();
            ds.sync.fencePoolCount.store(static_cast<uint32_t>(pool->fencePool.size()),
                                         std::memory_order_relaxed);
            ds.stats.fencePoolHits.fetch_add(1, std::memory_order_relaxed);
            return VK_SUCCESS;
        }
    }

    const VkResult r = ds.drv.CreateFence(ds.device, pCreateInfo, pAllocator, pFence);
    if (r == VK_SUCCESS && pFence && *pFence != VK_NULL_HANDLE && !poolable)
        markNonPoolableFence(ds, *pFence);
    return r;
}

void dDestroyFence(DeviceState& ds, VkFence fence, const VkAllocationCallbacks* pAllocator) {
    if (fence == VK_NULL_HANDLE) return;
    if (!ds.drv.DestroyFence) return;
    if (!ds.cfg.fencePool.enabled || ds.cfg.fencePool.max == 0 || !ds.drv.ResetFences) {
        ds.drv.DestroyFence(ds.device, fence, pAllocator);
        return;
    }

    bool nonPoolable = (pAllocator != nullptr);
    if (loadRelaxed(ds.sync.nonPoolableCount) > 0) {
        auto pool = ds.sync.pool.lock();
        if (pool->nonPoolableFences.erase(keyOf(fence)) > 0) {
            nonPoolable = true;
            ds.sync.nonPoolableCount.store(static_cast<uint32_t>(pool->nonPoolableFences.size()),
                                           std::memory_order_relaxed);
        }
    }

    const vk::Fence vkFence{fence};
    if (!nonPoolable && loadRelaxed(ds.sync.fencePoolCount) < ds.cfg.fencePool.max &&
        ds.vkDevice().resetFences(vkFence, ds.vkDisp) == vk::Result::eSuccess) {
        auto pool = ds.sync.pool.lock();
        if (pool->fencePool.size() < ds.cfg.fencePool.max) {
            pool->fencePool.push_back(adoptOwned(ds.vkDevice(), ds.vkDisp, vkFence));
            const uint64_t poolSz = pool->fencePool.size();
            ds.sync.fencePoolCount.store(static_cast<uint32_t>(poolSz), std::memory_order_relaxed);
            ds.stats.fencePooled.fetch_add(1, std::memory_order_relaxed);
            updateAtomicMax(ds.stats.fencePoolPeak, poolSz);
            return;
        }
    }

    ds.drv.DestroyFence(ds.device, fence, pAllocator);
}

VkResult dImportFenceFdKHR(DeviceState& ds, const VkImportFenceFdInfoKHR* pImportFenceFdInfo) {
    if (!ds.drv.ImportFenceFdKHR) return VK_ERROR_FEATURE_NOT_PRESENT;
    const VkResult r = ds.drv.ImportFenceFdKHR(ds.device, pImportFenceFdInfo);
    if (r == VK_SUCCESS && ds.cfg.fencePool.enabled && pImportFenceFdInfo &&
        pImportFenceFdInfo->fence != VK_NULL_HANDLE) {
        markNonPoolableFence(ds, pImportFenceFdInfo->fence);
    }
    return r;
}

void syncDeviceDestroy(DeviceState& ds) {
    std::vector<OwnedFence> toDestroy;
    {
        auto pool = ds.sync.pool.lock();
        toDestroy.swap(pool->fencePool);
        pool->nonPoolableFences.clear();
        ds.sync.fencePoolCount.store(0, std::memory_order_relaxed);
        ds.sync.nonPoolableCount.store(0, std::memory_order_relaxed);
    }
    toDestroy.clear();
}

} // namespace vktuning
