// vkt_sync.cpp -- VkFence handle pooling via vkResetFences.
#include "vkt_sync.h"

#include "vkt_device.h"
#include "vkt_util.h"

namespace vktuning {

namespace {

void markNonPoolableFence(DeviceState* ds, VkFence fence) {
    if (fence == VK_NULL_HANDLE) return;
    std::lock_guard<std::mutex> lk(ds->sync.fenceMtx);
    if (ds->sync.nonPoolableFences.insert(keyOf(fence)).second) {
        ds->sync.nonPoolableCount.store(uint32_t(ds->sync.nonPoolableFences.size()),
                                        std::memory_order_relaxed);
    }
}

} // namespace

VkResult dCreateFence(DeviceState* ds, const VkFenceCreateInfo* pCreateInfo,
                      const VkAllocationCallbacks* pAllocator, VkFence* pFence) {
    if (!ds->drv.CreateFence) return VK_ERROR_FEATURE_NOT_PRESENT;
    if (!ds->cfg.fencePool || ds->cfg.fencePoolMax == 0)
        return ds->drv.CreateFence(ds->device, pCreateInfo, pAllocator, pFence);

    ds->stats.fenceCreates.fetch_add(1, std::memory_order_relaxed);
    const bool poolable = (pAllocator == nullptr) && (pCreateInfo != nullptr) &&
                          (pCreateInfo->pNext == nullptr) &&
                          ((pCreateInfo->flags & ~VK_FENCE_CREATE_SIGNALED_BIT) == 0);
    // Pooled fences are kept unsignaled; reuse directly for unsignaled creates (flags == 0).
    if (poolable && pCreateInfo->flags == 0 && pFence) {
        std::lock_guard<std::mutex> lk(ds->sync.fenceMtx);
        if (!ds->sync.fencePool.empty()) {
            *pFence = ds->sync.fencePool.back();
            ds->sync.fencePool.pop_back();
            ds->sync.fencePoolCount.store(uint32_t(ds->sync.fencePool.size()),
                                          std::memory_order_relaxed);
            ds->stats.fencePoolHits.fetch_add(1, std::memory_order_relaxed);
            return VK_SUCCESS;
        }
    }

    const VkResult r = ds->drv.CreateFence(ds->device, pCreateInfo, pAllocator, pFence);
    if (r == VK_SUCCESS && pFence && *pFence != VK_NULL_HANDLE && !poolable)
        markNonPoolableFence(ds, *pFence);
    return r;
}

void dDestroyFence(DeviceState* ds, VkFence fence, const VkAllocationCallbacks* pAllocator) {
    if (fence == VK_NULL_HANDLE) return;
    if (!ds->drv.DestroyFence) return;
    if (!ds->cfg.fencePool || ds->cfg.fencePoolMax == 0 || !ds->drv.ResetFences) {
        ds->drv.DestroyFence(ds->device, fence, pAllocator);
        return;
    }

    bool nonPoolable = (pAllocator != nullptr);
    if (loadRelaxed(ds->sync.nonPoolableCount) > 0) {
        std::lock_guard<std::mutex> lk(ds->sync.fenceMtx);
        if (ds->sync.nonPoolableFences.erase(keyOf(fence)) > 0) {
            nonPoolable = true;
            ds->sync.nonPoolableCount.store(uint32_t(ds->sync.nonPoolableFences.size()),
                                            std::memory_order_relaxed);
        }
    }

    if (!nonPoolable && loadRelaxed(ds->sync.fencePoolCount) < ds->cfg.fencePoolMax) {
        if (ds->drv.ResetFences(ds->device, 1, &fence) == VK_SUCCESS) {
            std::lock_guard<std::mutex> lk(ds->sync.fenceMtx);
            if (ds->sync.fencePool.size() < ds->cfg.fencePoolMax) {
                ds->sync.fencePool.push_back(fence);
                const uint64_t poolSz = ds->sync.fencePool.size();
                ds->sync.fencePoolCount.store(uint32_t(poolSz), std::memory_order_relaxed);
                ds->stats.fencePooled.fetch_add(1, std::memory_order_relaxed);
                updateAtomicMax(ds->stats.fencePoolPeak, poolSz);
                return;
            }
        }
    }

    ds->drv.DestroyFence(ds->device, fence, pAllocator);
}

VkResult dImportFenceFdKHR(DeviceState* ds, const VkImportFenceFdInfoKHR* pImportFenceFdInfo) {
    if (!ds->drv.ImportFenceFdKHR) return VK_ERROR_FEATURE_NOT_PRESENT;
    const VkResult r = ds->drv.ImportFenceFdKHR(ds->device, pImportFenceFdInfo);
    if (r == VK_SUCCESS && ds->cfg.fencePool && pImportFenceFdInfo &&
        pImportFenceFdInfo->fence != VK_NULL_HANDLE) {
        markNonPoolableFence(ds, pImportFenceFdInfo->fence);
    }
    return r;
}

void syncDeviceDestroy(DeviceState* ds) {
    if (!ds) return;
    std::vector<VkFence> toDestroy;
    {
        std::lock_guard<std::mutex> lk(ds->sync.fenceMtx);
        toDestroy.swap(ds->sync.fencePool);
        ds->sync.nonPoolableFences.clear();
        ds->sync.fencePoolCount.store(0, std::memory_order_relaxed);
        ds->sync.nonPoolableCount.store(0, std::memory_order_relaxed);
    }
    if (ds->drv.DestroyFence) {
        for (VkFence f : toDestroy) {
            if (f != VK_NULL_HANDLE) ds->drv.DestroyFence(ds->device, f, nullptr);
        }
    }
}

} // namespace vktuning
