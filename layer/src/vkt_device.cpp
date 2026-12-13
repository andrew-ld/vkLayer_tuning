// vkt_device.cpp -- device lifecycle and per-memory reference counts.
#include "vkt_device.h"

#include <atomic>

#include "vkt_internal.h"
#include "vkt_util.h"

namespace vktuning {

namespace {

bool hasRequiredSparseFns(const DriverFns& drv) {
    return drv.AllocateMemory && drv.FreeMemory && drv.CreateImage && drv.DestroyImage &&
           drv.CreateBuffer && drv.DestroyBuffer && drv.QueueBindSparse && drv.QueueSubmit &&
           drv.DeviceWaitIdle && drv.CreateFence && drv.DestroyFence && drv.GetFenceStatus &&
           drv.ResetFences && drv.GetImageSparseMemoryRequirements;
}

bool isSparseBindingEnabled(const VkDeviceCreateInfo* ci) {
    if (!ci) return false;
    if (ci->pEnabledFeatures && ci->pEnabledFeatures->sparseBinding) return true;
    const auto* f2 = findPNext<VkPhysicalDeviceFeatures2>(
        ci->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
    return f2 && f2->features.sparseBinding;
}

void destroyResourceCacheLocked(DeviceState& ds, LockProof<DeviceLock>) VKT_REQUIRES(ds.mtx) {
    ds.res.cache.clear();
    ds.res.cacheIndex.clear();
    ds.res.cacheFree.clear();
    ds.res.cacheFifo.clear();
    ds.stats.resCached.store(0, std::memory_order_relaxed);
}

void destroyQuarantinedMemory(DeviceState& ds) {
    HandleMap<MemoryKey, MemoryRec> recordsToDrop;
    {
        TaggedLock memLk(ds.mem.mtx);
        recordsToDrop.swap(ds.mem.records);
        ds.mem.trackers.clear();
        ds.mem.pools.clear();
        ds.mem.quarantine.clear();
        ds.mem.hostQuarantine.clear();
        ds.mem.nonCacheableQuarantine.clear();
    }
    recordsToDrop.clear();
}

} // namespace

DevicePtr deviceCreate(DeviceInit init, const VkDeviceCreateInfo* ci) {
    if (!init.drv.AllocateMemory || !init.drv.FreeMemory || !init.drv.MapMemory ||
        !init.drv.UnmapMemory)
        init.cfg.hostPool.enabled = false;
    if (!init.drv.CreateFence || !init.drv.DestroyFence || !init.drv.ResetFences)
        init.cfg.fencePool.enabled = false;

    if (init.cfg.sparse.enabled && !hasRequiredSparseFns(init.drv)) {
        logMsg(init.cfg, "missing driver entry points, running as pass-through");
        init.cfg.sparse.enabled = false;
    } else if (init.cfg.sparse.enabled && !isSparseBindingEnabled(ci)) {
        logMsg(init.cfg, "device does not enable sparseBinding, running as pass-through");
        init.cfg.sparse.enabled = false;
    }

    auto ds = std::make_unique<DeviceState>(std::move(init));

    if (ds->cfg.anyCacheEnabled()) {
        logMsg(ds->cfg, "active (sparse {}, quarantine {} MB, hostPool {}/{} MB, fencePool {}/{})",
               ds->cfg.sparse.enabled ? 1 : 0, ds->cfg.sparse.quarantineBudget >> 20u,
               ds->cfg.hostPool.enabled ? 1 : 0, ds->cfg.hostPool.budget >> 20u,
               ds->cfg.fencePool.enabled ? 1 : 0, ds->cfg.fencePool.max);
    }
    if (ds->cfg.pacer.enabled && ds->pacer.caps.supported) {
        logMsg(ds->cfg, "frame pacer active (dynamic auto VRR, 64-bit HW GPU timestamps, "
                        "hostQueryReset, sync2)");
    }
    return ds;
}

void DeviceState::attachMemory(MemoryKey key) {
    TaggedLock lk(mem.mtx);
    mem.trackers[key]++;
}

void DeviceState::detachMemory(MemoryKey key) {
    TaggedLock lk(mem.mtx);
    auto it = mem.trackers.find(key);
    if (it != mem.trackers.end() && --it->second == 0) mem.trackers.erase(it);
}

void DeviceState::markUncacheable(MemoryKey key) {
    TaggedLock lk(mem.mtx);
    auto it = mem.records.find(key);
    if (it != mem.records.end() && it->second.cacheable) {
        it->second.cacheable = false;
        std::visit(
            [this](auto& st) {
                using T = std::decay_t<decltype(st)>;
                if constexpr (std::same_as<T, MemQuarantinedDevicePool> ||
                              std::same_as<T, MemQuarantinedHostPool>) {
                    if (st.inPool && !st.dirty) {
                        st.dirty = true;
                        mem.dirtyPoolCount.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            },
            it->second.state);
    }
}

DeviceState::~DeviceState() {
    hudDeviceDestroy(*this);
    if (!cfg.sparse.enabled) {
        if (drv.DeviceWaitIdle &&
            (loadRelaxed(mem.hostPoolBytes) > 0 || loadRelaxed(sync.fencePoolCount) > 0))
            drv.DeviceWaitIdle(device);
        syncDeviceDestroy(*this);
        destroyQuarantinedMemory(*this);
        mem.hostPoolBytes.store(0, std::memory_order_relaxed);
        if (cfg.anyStatsEnabled()) deviceReport(*this);
        pacerDeviceDestroy(*this);
        clock.destroy();
        return;
    }

    if (drv.DeviceWaitIdle) drv.DeviceWaitIdle(device);
    clock.allIdle();
    syncDeviceDestroy(*this);

    {
        std::vector<DeferredResDestroy> pendingRes;
        TaggedLock lk(mtx);
        destroyResourceCacheLocked(*this, lk.proof());
        releaseAllPendingLocked(*this, lk.proof());
        collectReadyResDestroysLocked(*this, lk.proof(), pendingRes);
        sparse.freeReleaseFences.clear();
    }
    destroyQuarantinedMemory(*this);

    mem.quarantineBytes.store(0, std::memory_order_relaxed);
    mem.hostPoolBytes.store(0, std::memory_order_relaxed);
    mem.sparseQuarantineCount.store(0, std::memory_order_relaxed);
    mem.nonCacheableCount.store(0, std::memory_order_relaxed);
    mem.dirtyPoolCount.store(0, std::memory_order_relaxed);
    sparse.pendingReleaseCount.store(0, std::memory_order_relaxed);
    sparse.releaseBusyCount.store(0, std::memory_order_relaxed);
    deferredDestroyCount.store(0, std::memory_order_relaxed);
    sparse.freePendingReleases.clear();
    sparse.releaseBusyBuffers.clear();
    sparse.releaseBusyImages.clear();
    res.deferredDestroys.clear();
    sparse.retained.clear();
    sparse.retainedBytes = 0;
    sparse.retainedBytesAtomic.store(0, std::memory_order_relaxed);
    sparse.imageTrackers.clear();
    sparse.bufferTrackers.clear();
    sparse.trackerById.clear();

    clock.destroy();
    deviceReport(*this);
    pacerDeviceDestroy(*this);
}

} // namespace vktuning
