// vkt_memory.cpp -- sparse memory: quarantine pool, reuse, eviction, host map tracking.
#include "vkt_device.h"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "vkt_constants.h"
#include "vkt_internal.h"
#include "vkt_util.h"

namespace vktuning {
namespace {

struct AllocParsed {
    uint32_t flags = 0;
    uint32_t priorityBits = kDefaultPriorityBits;
    uint32_t bdaAlignment = 0;
    bool dedicated = false;
    bool cacheable = true;
};

AllocParsed parseAlloc(const VkMemoryAllocateInfo* info, bool ignoreZeroInit) {
    AllocParsed a;
    if (!info) {
        a.cacheable = false;
        return a;
    }
    for (const auto* p = static_cast<const VkBaseInStructure*>(info->pNext); p; p = p->pNext) {
        if (p->sType == VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO) {
            a.flags = reinterpret_cast<const VkMemoryAllocateFlagsInfo*>(p)->flags;
        } else if (p->sType == VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT) {
            a.priorityBits = priorityToBits(
                reinterpret_cast<const VkMemoryPriorityAllocateInfoEXT*>(p)->priority);
        } else if (p->sType ==
                   VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_ALIGNMENT_ALLOCATE_INFO_VALVE) {
            a.bdaAlignment =
                reinterpret_cast<const VkBufferDeviceAddressAlignmentAllocateInfoVALVE*>(p)
                    ->alignment;
        } else if (p->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO) {
            a.dedicated = true;
            a.cacheable = false;
        } else {
            // Import/export, capture address, and unknown pNext chains: never recycled.
            a.cacheable = false;
        }
    }
    if (ignoreZeroInit) a.flags &= ~VK_MEMORY_ALLOCATE_ZERO_INITIALIZE_BIT_EXT;
    // Only BDA (without capture-replay, device-mask, or zero-initialize) is safe to pool.
    if ((a.flags & ~VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT) != 0) a.cacheable = false;
    return a;
}

// Non-sparse VRAM slabs (>= 1 MiB, DEVICE_LOCAL) are safe to pool without GPU sync when the app
// enabled VK_EXT_zero_initialize_device_memory (allocations needing zeros set ZERO_INITIALIZE_BIT
// and are excluded by parseAlloc unless cfg.ignoreZeroInit is enabled).
bool canPoolNonSparse(const DeviceState* ds, const MemoryRec& rec) {
    return (ds->zeroInitControlEnabled || ds->cfg.ignoreZeroInit) && rec.cacheable &&
           !rec.customAlloc && rec.size >= kNonSparsePoolMinBytes && rec.typeIndex < 32u &&
           ((ds->deviceLocalTypeMask & (1u << rec.typeIndex)) != 0);
}

// Oversize best-fit reuse is safe for any non-lazy memory type where flush/invalidate size
// alignment cannot fail (non-HOST_VISIBLE, or requestedSize aligned to nonCoherentAtomSize).
bool canOversizeReuse(const DeviceState* ds, uint32_t typeIndex, VkDeviceSize requestedSize) {
    if (requestedSize == 0 || typeIndex >= 32u) return false;
    const uint32_t bit = 1u << typeIndex;
    if ((ds->lazilyAllocatedTypeMask & bit) != 0) return false;
    if ((ds->hostVisibleTypeMask & bit) != 0)
        return ds->nonCoherentAtomSize > 0 && (requestedSize % ds->nonCoherentAtomSize) == 0;
    return true;
}

VkDeviceSize maxReuseSize(const DeviceState* ds, uint32_t typeIndex, VkDeviceSize requestedSize) {
    if (!canOversizeReuse(ds, typeIndex, requestedSize)) return requestedSize;
    const VkDeviceSize slack = requestedSize / kPoolOversizeDivisor;
    return (UINT64_MAX - requestedSize < slack) ? UINT64_MAX : requestedSize + slack;
}

// Caller holds memMtx.
bool referencedByTracker(const DeviceState* ds, VkDeviceMemory memory) {
    auto it = ds->memTrackers.find(keyOf(memory));
    return it != ds->memTrackers.end() && it->second != 0;
}

struct PendingFree {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    bool hasAlloc = false;
    VkAllocationCallbacks alloc{};
};

void pushFree(std::vector<PendingFree>& v, VkDeviceMemory memory,
              const VkAllocationCallbacks* alloc) {
    PendingFree p;
    p.memory = memory;
    p.hasAlloc = copyAlloc(alloc, &p.alloc);
    v.push_back(p);
}

void freePending(DeviceState* ds, std::vector<PendingFree>& v) {
    for (const PendingFree& p : v)
        ds->drv.FreeMemory(ds->device, p.memory, p.hasAlloc ? &p.alloc : nullptr);
    v.clear();
}

std::vector<PendingFree>& freeScratch() {
    static thread_local std::vector<PendingFree> v;
    return v;
}

// Caller holds mtx and memMtx.
void compactQuarantineLocked(DeviceState* ds) {
    if (ds->quarantineStale <= ds->quarantine.size() / 2 + 256) return;
    compactVector(ds->quarantine, [ds](VkDeviceMemory h) {
        auto it = ds->mem.find(keyOf(h));
        return it != ds->mem.end() && it->second.quarantined;
    });
    ds->quarantineStale = 0;
}

// Caller holds mtx and memMtx.
void evictOneLocked(DeviceState* ds, std::unordered_map<uint64_t, MemoryRec>::iterator it,
                    std::vector<PendingFree>& freeOut) {
    MemoryRec& rec = it->second;
    const VkDeviceMemory h = rec.handle;
    if (rec.inPool) {
        PoolKey pk{rec.typeIndex, rec.allocFlags, rec.priorityBits, rec.bdaAlignment};
        auto pit = ds->pools.find(pk);
        if (pit != ds->pools.end()) {
            auto& sizeMap = pit->second;
            auto sit = sizeMap.find(rec.size);
            if (sit != sizeMap.end()) {
                auto& deq = sit->second;
                if (!deq.empty() && deq.front() == h)
                    deq.pop_front();
                else
                    deq.erase(std::remove(deq.begin(), deq.end(), h), deq.end());
                if (deq.empty()) sizeMap.erase(sit);
            }
            if (sizeMap.empty() && ds->pools.size() > kPoolRetainKeys) ds->pools.erase(pit);
        }
        rec.inPool = false;
    }
    if (rec.dirtyPool) {
        rec.dirtyPool = false;
        ds->dirtyPoolCount.fetch_sub(1, std::memory_order_relaxed);
    }
    if (rec.sparseQuarantined) {
        rec.sparseQuarantined = false;
        ds->sparseQuarantineCount.fetch_sub(1, std::memory_order_relaxed);
    }
    if (rec.customAlloc) ds->customAllocCount.fetch_sub(1, std::memory_order_relaxed);
    ds->quarantineBytes.fetch_sub(rec.size, std::memory_order_relaxed);
    ds->stats.memEvicted++;
    ds->stats.memEvictedBytes.fetch_add(rec.size, std::memory_order_relaxed);
    freeOut.push_back(PendingFree{h, rec.hasAlloc, rec.alloc});
    ds->mem.erase(it);
}

// Sums safe unreferenced quarantine bytes up to minBatch.  Caller holds mtx and memMtx.
VkDeviceSize safeQuarantineBytesUpToLocked(const DeviceState* ds, uint64_t safeBefore,
                                           VkDeviceSize minBatch) {
    VkDeviceSize ready = 0;
    for (VkDeviceMemory h : ds->quarantine) {
        auto it = ds->mem.find(keyOf(h));
        if (it == ds->mem.end() || !it->second.quarantined) continue;
        if (it->second.stamp != 0 && it->second.stamp >= safeBefore) continue;
        if (referencedByTracker(ds, h)) continue;
        ready += it->second.size;
        if (ready >= minBatch) return ready;
    }
    return ready;
}

// Pass 1: non-cacheable quarantine (separate list so normal allocations never scan cacheable
// entries while a non-cacheable memory is pinned).  Caller holds mtx and memMtx.
void evictNonCacheableLocked(DeviceState* ds, uint64_t safeBefore,
                             std::vector<PendingFree>& freeOut) {
    if (ds->nonCacheableQuarantine.empty()) return;
    bool removed = false;
    for (VkDeviceMemory& h : ds->nonCacheableQuarantine) {
        auto it = ds->mem.find(keyOf(h));
        if (it == ds->mem.end() || !it->second.quarantined) {
            h = VK_NULL_HANDLE;
            removed = true;
            continue;
        }
        if (it->second.stamp >= safeBefore) break;
        if (referencedByTracker(ds, h)) continue;
        evictOneLocked(ds, it, freeOut);
        h = VK_NULL_HANDLE;
        removed = true;
    }
    if (removed) {
        compactVector(ds->nonCacheableQuarantine,
                      [](VkDeviceMemory h) { return h != VK_NULL_HANDLE; });
        ds->nonCacheableCount.store(uint32_t(ds->nonCacheableQuarantine.size()),
                                    std::memory_order_relaxed);
    }
}

// Pass 2: cacheable quarantine (only on force, budget overflow, or dirty pool entries).
void evictCacheableLocked(DeviceState* ds, uint64_t safeBefore, bool force,
                          std::vector<PendingFree>& freeOut) {
    const VkDeviceSize curQuarantine = loadRelaxed(ds->quarantineBytes);
    const VkDeviceSize budget = ds->cfg.quarantineBudget;
    const bool hasDirty = loadRelaxed(ds->dirtyPoolCount) != 0;
    bool budgetDrain = force || curQuarantine > budget;
    if (!budgetDrain && !hasDirty) return;

    const VkDeviceSize targetBytes = force ? VkDeviceSize{0} : pressureDrainTarget(budget);
    if (!force && budgetDrain && curQuarantine <= pressureHardCeiling(budget)) {
        const VkDeviceSize minBatch = pressureMinBatch(budget);
        if (minBatch > 0) {
            const VkDeviceSize ready = safeQuarantineBytesUpToLocked(ds, safeBefore, minBatch);
            if (ready < minBatch) {
                if (ready > 0) ds->stats.memEvictDeferred.fetch_add(1, std::memory_order_relaxed);
                budgetDrain = false;
                if (!hasDirty) return;
            }
        }
    }

    bool removed = false;
    for (VkDeviceMemory& h : ds->quarantine) {
        const bool drainingBudget =
            force || (budgetDrain && loadRelaxed(ds->quarantineBytes) > targetBytes);
        if (!drainingBudget && loadRelaxed(ds->dirtyPoolCount) == 0) break;

        auto it = ds->mem.find(keyOf(h));
        if (it == ds->mem.end() || !it->second.quarantined) {
            h = VK_NULL_HANDLE;
            removed = true;
            continue;
        }
        const MemoryRec& rec = it->second;
        // Non-sparse pooled slabs have stamp == 0 (already GPU-idle at vkFreeMemory).
        if (rec.stamp != 0 && rec.stamp >= safeBefore) continue;
        if ((rec.cacheable && !drainingBudget) || referencedByTracker(ds, h)) continue;
        evictOneLocked(ds, it, freeOut);
        h = VK_NULL_HANDLE;
        removed = true;
    }
    if (removed) {
        compactVector(ds->quarantine, [](VkDeviceMemory h) { return h != VK_NULL_HANDLE; });
        ds->quarantineStale = 0;
    }
}

void collectEvictLocked(DeviceState* ds, std::vector<PendingFree>& freeOut, bool force) {
    const uint64_t safeBefore = ds->clock.safeBound();
    const size_t freeStart = freeOut.size();
    evictNonCacheableLocked(ds, safeBefore, freeOut);
    evictCacheableLocked(ds, safeBefore, force, freeOut);

    const uint64_t batch = uint64_t(freeOut.size() - freeStart);
    if (batch == 0) return;
    ds->stats.memEvictBatches.fetch_add(1, std::memory_order_relaxed);
    if (batch >= 2) ds->stats.memEvictMulti.fetch_add(1, std::memory_order_relaxed);
    updateAtomicMax(ds->stats.memEvictMaxBatch, batch);
}

bool needsEvictLocked(const DeviceState* ds) {
    return !ds->nonCacheableQuarantine.empty() || loadRelaxed(ds->dirtyPoolCount) > 0 ||
           loadRelaxed(ds->quarantineBytes) > ds->cfg.quarantineBudget;
}

// Caller holds mtx and memMtx.
VkDeviceMemory tryPopReusableMemoryLocked(DeviceState* ds, const PoolKey& key,
                                          VkDeviceSize requestedSize, bool* needEvict) {
    auto pit = ds->pools.find(key);
    if (pit == ds->pools.end()) return VK_NULL_HANDLE;

    auto& sizeMap = pit->second;
    const VkDeviceSize maxSize = maxReuseSize(ds, key.typeIndex, requestedSize);
    const uint64_t safeBefore = ds->clock.safeBound();
    VkDeviceMemory reused = VK_NULL_HANDLE;
    for (auto sit = sizeMap.lower_bound(requestedSize);
         sit != sizeMap.end() && sit->first <= maxSize;) {
        auto& deq = sit->second;
        for (size_t i = 0; i < deq.size();) {
            const VkDeviceMemory h = deq[i];
            auto it = ds->mem.find(keyOf(h));
            if (it == ds->mem.end() || !it->second.quarantined || !it->second.cacheable) {
                if (it != ds->mem.end() && it->second.inPool) {
                    it->second.inPool = false;
                    *needEvict = true;
                }
                deq.erase(deq.begin() + ptrdiff_t(i));
                continue;
            }
            if (it->second.stamp != 0 && it->second.stamp >= safeBefore) break;
            if (referencedByTracker(ds, h)) {
                ++i;
                continue;
            }
            deq.erase(deq.begin() + ptrdiff_t(i));
            it->second.quarantined = false;
            it->second.inPool = false;
            if (it->second.sparseQuarantined) {
                it->second.sparseQuarantined = false;
                ds->sparseQuarantineCount.fetch_sub(1, std::memory_order_relaxed);
            }
            if (ds->pageableMemoryEnabled && ds->drv.SetDeviceMemoryPriorityEXT &&
                it->second.priorityBits != 0)
                ds->drv.SetDeviceMemoryPriorityEXT(ds->device, h,
                                                   bitsToPriority(it->second.priorityBits));
            ds->quarantineBytes.fetch_sub(it->second.size, std::memory_order_relaxed);
            ds->stats.memPoolHits++;
            if (sit->first > requestedSize) ds->stats.memPoolBestFit++;
            ds->stats.memPoolHitBytes.fetch_add(it->second.size, std::memory_order_relaxed);
            ds->quarantineStale++;
            compactQuarantineLocked(ds);
            reused = h;
            break;
        }
        if (deq.empty())
            sit = sizeMap.erase(sit);
        else
            ++sit;
        if (reused != VK_NULL_HANDLE) break;
    }
    if (sizeMap.empty() && ds->pools.size() > kPoolRetainKeys) ds->pools.erase(pit);
    return reused;
}

// Caller holds mtx and memMtx.
void holdLocked(DeviceState* ds, VkDeviceMemory memory, MemoryRec& rec, bool pool,
                std::vector<PendingFree>& freeOut) {
    const bool needsGpuSync = rec.sparse || referencedByTracker(ds, memory);
    rec.quarantined = true;
    rec.sparseQuarantined = needsGpuSync;
    rec.stamp = needsGpuSync ? ds->clock.index() : 0;
    rec.inPool = pool;
    rec.dirtyPool = false;
    if (needsGpuSync) ds->sparseQuarantineCount.fetch_add(1, std::memory_order_relaxed);
    if (pool) {
        if (ds->pageableMemoryEnabled && ds->drv.SetDeviceMemoryPriorityEXT &&
            rec.priorityBits != 0)
            ds->drv.SetDeviceMemoryPriorityEXT(ds->device, memory, 0.0f);
        ds->quarantine.push_back(memory);
        PoolKey key{rec.typeIndex, rec.allocFlags, rec.priorityBits, rec.bdaAlignment};
        auto& deq = ds->pools[key][rec.size];
        // Keep immediately-reusable non-sparse slabs (stamp == 0) ahead of stamped sparse entries.
        if (rec.stamp == 0)
            deq.push_front(memory);
        else
            deq.push_back(memory);
    } else {
        rec.cacheable = false;
        ds->nonCacheableQuarantine.push_back(memory);
        ds->nonCacheableCount.store(uint32_t(ds->nonCacheableQuarantine.size()),
                                    std::memory_order_relaxed);
    }
    const VkDeviceSize held =
        ds->quarantineBytes.fetch_add(rec.size, std::memory_order_relaxed) + rec.size;
    ds->stats.memPooled++;
    updateAtomicMax(ds->stats.memPoolPeakBytes, held);
    if (needsEvictLocked(ds)) collectEvictLocked(ds, freeOut, false);
}

void setHostMapped(DeviceState* ds, VkDeviceMemory memory, bool mapped) {
    if (!ds->cfg.enabled || memory == VK_NULL_HANDLE) return;
    std::lock_guard<std::mutex> lk(ds->memMtx);
    auto it = ds->mem.find(keyOf(memory));
    if (it != ds->mem.end()) it->second.hostMapped = mapped;
}

bool tryFastFreeUnreferenced(DeviceState* ds, VkDeviceMemory memory, bool* needUnmap) {
    std::lock_guard<std::mutex> memLk(ds->memMtx);
    auto it = ds->mem.find(keyOf(memory));
    const bool mapped = referencedByTracker(ds, memory);
    if (it == ds->mem.end()) return !mapped;
    if (!it->second.sparse && !mapped && !canPoolNonSparse(ds, it->second)) {
        if (it->second.customAlloc) ds->customAllocCount.fetch_sub(1, std::memory_order_relaxed);
        ds->mem.erase(it);
        return true;
    }
    if (it->second.hostMapped) {
        *needUnmap = true;
        it->second.hostMapped = false;
    }
    return false;
}

} // namespace

// Caller holds memMtx.
void markSparseLocked(DeviceState* ds, VkDeviceMemory memory) {
    if (memory == VK_NULL_HANDLE) return;
    const uint64_t key = keyOf(memory);
    auto it = ds->mem.find(key);
    if (it != ds->mem.end()) {
        it->second.sparse = true;
        return;
    }
    MemoryRec rec;
    rec.handle = memory;
    rec.sparse = true;
    rec.cacheable = false;
    ds->mem[key] = rec;
}

bool isCustomAllocMemory(DeviceState* ds, VkDeviceMemory memory) {
    if (memory == VK_NULL_HANDLE || loadRelaxed(ds->customAllocCount) == 0) return false;
    std::lock_guard<std::mutex> lk(ds->memMtx);
    auto it = ds->mem.find(keyOf(memory));
    return it != ds->mem.end() && it->second.customAlloc;
}

VkResult dAllocateMemory(DeviceState* ds, const VkMemoryAllocateInfo* info,
                         const VkAllocationCallbacks* alloc, VkDeviceMemory* out) {
    if (!ds->cfg.enabled) return ds->drv.AllocateMemory(ds->device, info, alloc, out);

    const AllocParsed parsed = parseAlloc(info, ds->cfg.ignoreZeroInit);
    // Pooled handles have no application allocation callbacks.
    const bool allowReuse = parsed.cacheable && (alloc == nullptr);
    VkDeviceMemory reused = VK_NULL_HANDLE;
    std::vector<PendingFree>& freeOut = freeScratch();
    freeOut.clear();
    std::vector<DeferredResDestroy> resReady;
    ds->stats.local().memAllocs.fetch_add(1, std::memory_order_relaxed);

    const bool mayHaveWork =
        loadRelaxed(ds->quarantineBytes) > 0 || loadRelaxed(ds->pendingReleaseCount) > 0 ||
        loadRelaxed(ds->deferredDestroyCount) > 0 || loadRelaxed(ds->nonCacheableCount) > 0 ||
        loadRelaxed(ds->dirtyPoolCount) > 0;
    if (mayHaveWork) {
        std::lock_guard<std::mutex> lk(ds->mtx);
        ds->clock.poll();
        sweepPendingReleasesLocked(ds);
        collectReadyResDestroysLocked(ds, resReady);
        bool needEvict = needsEvictLocked(ds);
        if (allowReuse || needEvict) {
            std::lock_guard<std::mutex> memLk(ds->memMtx);
            if (allowReuse) {
                const PoolKey key{info->memoryTypeIndex, parsed.flags, parsed.priorityBits,
                                  parsed.bdaAlignment};
                reused = tryPopReusableMemoryLocked(ds, key, info->allocationSize, &needEvict);
            }
            if (needEvict) collectEvictLocked(ds, freeOut, false);
        }
    }
    destroyDeferredResources(ds, resReady);
    if (!freeOut.empty()) freePending(ds, freeOut);
    if (reused != VK_NULL_HANDLE) {
        *out = reused;
        return VK_SUCCESS;
    }

    VkResult r = ds->drv.AllocateMemory(ds->device, info, alloc, out);
    if (r == VK_ERROR_OUT_OF_DEVICE_MEMORY || r == VK_ERROR_OUT_OF_HOST_MEMORY) {
        ds->stats.memOomRetries.fetch_add(1, std::memory_order_relaxed);
        freeOut.clear();
        resReady.clear();
        {
            std::lock_guard<std::mutex> lk(ds->mtx);
            ds->clock.poll();
            sweepPendingReleasesLocked(ds);
            collectReadyResDestroysLocked(ds, resReady);
            std::lock_guard<std::mutex> memLk(ds->memMtx);
            collectEvictLocked(ds, freeOut, true);
        }
        destroyDeferredResources(ds, resReady);
        if (!freeOut.empty()) {
            freePending(ds, freeOut);
            r = ds->drv.AllocateMemory(ds->device, info, alloc, out);
        }
    }
    if (r != VK_SUCCESS) return r;

    std::lock_guard<std::mutex> memLk(ds->memMtx);
    MemoryRec rec;
    rec.handle = *out;
    rec.size = info->allocationSize;
    rec.typeIndex = info->memoryTypeIndex;
    rec.allocFlags = parsed.flags;
    rec.priorityBits = parsed.priorityBits;
    rec.bdaAlignment = parsed.bdaAlignment;
    rec.customAlloc = (alloc != nullptr);
    rec.cacheable = parsed.cacheable && !parsed.dedicated && !rec.customAlloc;
    rec.hasAlloc = copyAlloc(alloc, &rec.alloc);
    if (!rec.cacheable) ds->stats.memUncacheable.fetch_add(1, std::memory_order_relaxed);
    if (rec.customAlloc) ds->customAllocCount.fetch_add(1, std::memory_order_relaxed);
    ds->mem[keyOf(*out)] = rec;
    return r;
}

VkResult dMapMemory(DeviceState* ds, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size,
                    VkMemoryMapFlags flags, void** ppData) {
    const VkResult r = ds->drv.MapMemory(ds->device, memory, offset, size, flags, ppData);
    if (r == VK_SUCCESS) setHostMapped(ds, memory, true);
    return r;
}

void dUnmapMemory(DeviceState* ds, VkDeviceMemory memory) {
    setHostMapped(ds, memory, false);
    ds->drv.UnmapMemory(ds->device, memory);
}

VkResult dMapMemory2(DeviceState* ds, const VkMemoryMapInfoKHR* info, void** ppData,
                     bool preferKHR) {
    PFN_vkMapMemory2KHR fn = pickCoreOrExt(ds->drv.MapMemory2, ds->drv.MapMemory2KHR, preferKHR);
    if (!fn) return VK_ERROR_FEATURE_NOT_PRESENT;
    const VkResult r = fn(ds->device, info, ppData);
    if (r == VK_SUCCESS && info) setHostMapped(ds, info->memory, true);
    return r;
}

VkResult dUnmapMemory2(DeviceState* ds, const VkMemoryUnmapInfoKHR* info, bool preferKHR) {
    PFN_vkUnmapMemory2KHR fn =
        pickCoreOrExt(ds->drv.UnmapMemory2, ds->drv.UnmapMemory2KHR, preferKHR);
    if (!fn) return VK_ERROR_FEATURE_NOT_PRESENT;
    const VkResult r = fn(ds->device, info);
    if (r == VK_SUCCESS && info) setHostMapped(ds, info->memory, false);
    return r;
}

void dSetDeviceMemoryPriorityEXT(DeviceState* ds, VkDeviceMemory memory, float priority) {
    if (!ds->drv.SetDeviceMemoryPriorityEXT) return;
    ds->drv.SetDeviceMemoryPriorityEXT(ds->device, memory, priority);
    if (!ds->cfg.enabled || memory == VK_NULL_HANDLE) return;
    std::lock_guard<std::mutex> lk(ds->memMtx);
    auto it = ds->mem.find(keyOf(memory));
    if (it != ds->mem.end() && !it->second.quarantined)
        it->second.priorityBits = priorityToBits(priority);
}

void dFreeMemory(DeviceState* ds, VkDeviceMemory memory, const VkAllocationCallbacks* alloc) {
    if (memory == VK_NULL_HANDLE) return;
    if (!ds->cfg.enabled) {
        ds->drv.FreeMemory(ds->device, memory, alloc);
        return;
    }
    ds->stats.local().memFrees.fetch_add(1, std::memory_order_relaxed);

    // Fast path for non-sparse, unreferenced frees: bypass ds->mtx and clock.poll().
    bool needUnmap = false;
    if (tryFastFreeUnreferenced(ds, memory, &needUnmap)) {
        ds->drv.FreeMemory(ds->device, memory, alloc);
        return;
    }
    if (needUnmap && ds->drv.UnmapMemory) ds->drv.UnmapMemory(ds->device, memory);

    std::vector<PendingFree>& freeOut = freeScratch();
    freeOut.clear();
    std::vector<DeferredResDestroy> resReady;
    {
        std::lock_guard<std::mutex> lk(ds->mtx);
        ds->clock.poll();
        sweepPendingReleasesLocked(ds);
        collectReadyResDestroysLocked(ds, resReady);
        std::lock_guard<std::mutex> memLk(ds->memMtx);
        auto it = ds->mem.find(keyOf(memory));
        const bool mapped = referencedByTracker(ds, memory);
        if (it == ds->mem.end()) {
            if (!mapped) {
                pushFree(freeOut, memory, alloc);
            } else {
                MemoryRec& stored = ds->mem[keyOf(memory)];
                stored.handle = memory;
                stored.sparse = true;
                stored.cacheable = false;
                stored.customAlloc = (alloc != nullptr);
                stored.hasAlloc = copyAlloc(alloc, &stored.alloc);
                if (stored.customAlloc)
                    ds->customAllocCount.fetch_add(1, std::memory_order_relaxed);
                holdLocked(ds, memory, stored, false, freeOut);
            }
        } else {
            MemoryRec& rec = it->second;
            const bool canPool =
                (rec.sparse && rec.cacheable && (alloc == nullptr)) ||
                (!rec.sparse && !mapped && canPoolNonSparse(ds, rec) && (alloc == nullptr));
            if (!canPool && !mapped) {
                if (rec.customAlloc) ds->customAllocCount.fetch_sub(1, std::memory_order_relaxed);
                pushFree(freeOut, memory, alloc);
                ds->mem.erase(it);
            } else {
                if (alloc != nullptr) rec.hasAlloc = copyAlloc(alloc, &rec.alloc);
                holdLocked(ds, memory, rec, canPool, freeOut);
            }
        }
    }
    destroyDeferredResources(ds, resReady);
    freePending(ds, freeOut);
}

void deviceWaitIdle(DeviceState* ds) {
    if (!ds || !ds->cfg.enabled) return;
    std::vector<PendingFree>& freeOut = freeScratch();
    freeOut.clear();
    std::vector<DeferredResDestroy> resReady;
    {
        std::lock_guard<std::mutex> lk(ds->mtx);
        ds->clock.allIdle();
        releaseAllPendingLocked(ds);
        collectReadyResDestroysLocked(ds, resReady);
        std::lock_guard<std::mutex> memLk(ds->memMtx);
        collectEvictLocked(ds, freeOut, false);
    }
    destroyDeferredResources(ds, resReady);
    freePending(ds, freeOut);
}

void deviceQueueWaitIdle(DeviceState* ds, int clockSlot) {
    if (!ds || !ds->cfg.enabled) return;
    std::vector<PendingFree>& freeOut = freeScratch();
    freeOut.clear();
    std::vector<DeferredResDestroy> resReady;
    {
        std::lock_guard<std::mutex> lk(ds->mtx);
        ds->clock.queueIdle(clockSlot);
        releasePendingForQueueLocked(ds, clockSlot);
        collectReadyResDestroysLocked(ds, resReady);
        if (needsEvictLocked(ds)) {
            std::lock_guard<std::mutex> memLk(ds->memMtx);
            collectEvictLocked(ds, freeOut, false);
        }
    }
    destroyDeferredResources(ds, resReady);
    freePending(ds, freeOut);
}

} // namespace vktuning
