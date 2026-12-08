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

bool isHostVisibleType(const DeviceState* ds, uint32_t typeIndex) {
    return typeIndex < 32u && ((ds->hostVisibleTypeMask & (1u << typeIndex)) != 0);
}

bool isPureHostType(const DeviceState* ds, uint32_t typeIndex) {
    if (typeIndex >= 32u) return false;
    const uint32_t bit = 1u << typeIndex;
    return ((ds->hostVisibleTypeMask & bit) != 0) && ((ds->deviceLocalTypeMask & bit) == 0);
}

void noteHostMappedLocked(DeviceState* ds, MemoryRec& rec) {
    rec.hostMapped = true;
    rec.everHostMapped = true;
    if (!rec.countedAsHostAlloc && isHostVisibleType(ds, rec.typeIndex)) {
        rec.countedAsHostAlloc = true;
        ds->stats.memHostAllocs.fetch_add(1, std::memory_order_relaxed);
    }
}

bool canUsePersistentMap(const DeviceState* ds, const MemoryRec& rec) {
    return ds->cfg.hostPool && rec.cacheable && !rec.customAlloc && !rec.noPersistentMap &&
           isHostVisibleType(ds, rec.typeIndex);
}

// Host-visible staging allocations are pooled under hostPoolBudget with persistent CPU mappings.
// On ReBAR heaps (DEVICE_LOCAL | HOST_VISIBLE), only allocations actually mapped by the CPU are
// routed to the staging pool so large unmapped VRAM blocks stay in the VRAM quarantine budget.
bool canPoolHostStaging(const DeviceState* ds, const MemoryRec& rec) {
    if (!ds->cfg.hostPool || ds->cfg.hostPoolBudget == 0 || !rec.cacheable || rec.customAlloc)
        return false;
    if (!isHostVisibleType(ds, rec.typeIndex)) return false;
    if (rec.size < kHostPoolMinBytes || rec.size > ds->cfg.hostPoolBudget) return false;
    const bool isDeviceLocal = (ds->deviceLocalTypeMask & (1u << rec.typeIndex)) != 0;
    return rec.everHostMapped || !isDeviceLocal;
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
    bool unmapBeforeFree = false;
    bool hasAlloc = false;
    VkAllocationCallbacks alloc{};
};

void pushFree(std::vector<PendingFree>& v, VkDeviceMemory memory,
              const VkAllocationCallbacks* alloc, bool unmapBeforeFree = false) {
    PendingFree p;
    p.memory = memory;
    p.unmapBeforeFree = unmapBeforeFree;
    p.hasAlloc = copyAlloc(alloc, &p.alloc);
    v.push_back(p);
}

void freePending(DeviceState* ds, std::vector<PendingFree>& v) {
    for (const PendingFree& p : v) {
        if (p.unmapBeforeFree && ds->drv.UnmapMemory) ds->drv.UnmapMemory(ds->device, p.memory);
        ds->drv.FreeMemory(ds->device, p.memory, p.hasAlloc ? &p.alloc : nullptr);
    }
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
        return it != ds->mem.end() && it->second.quarantined && !it->second.inHostPool;
    });
    ds->quarantineStale = 0;
}

// Caller holds mtx and memMtx.
void compactHostQuarantineLocked(DeviceState* ds) {
    if (ds->hostQuarantineStale <= ds->hostQuarantine.size() / 2 + 256) return;
    compactVector(ds->hostQuarantine, [ds](VkDeviceMemory h) {
        auto it = ds->mem.find(keyOf(h));
        return it != ds->mem.end() && it->second.quarantined && it->second.inHostPool;
    });
    ds->hostQuarantineStale = 0;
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
    if (rec.inHostPool) {
        rec.inHostPool = false;
        ds->hostPoolBytes.fetch_sub(rec.size, std::memory_order_relaxed);
    } else {
        ds->quarantineBytes.fetch_sub(rec.size, std::memory_order_relaxed);
    }
    const bool unmapBeforeFree = (rec.persistentBase != nullptr);
    rec.persistentBase = nullptr;
    ds->stats.memEvicted++;
    ds->stats.memEvictedBytes.fetch_add(rec.size, std::memory_order_relaxed);
    freeOut.push_back(PendingFree{h, unmapBeforeFree, rec.hasAlloc, rec.alloc});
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

// Pass 3: host-visible staging quarantine (bounded by hostPoolBudget, or drained on OOM).
void evictHostPoolLocked(DeviceState* ds, bool force, std::vector<PendingFree>& freeOut) {
    const VkDeviceSize curHost = loadRelaxed(ds->hostPoolBytes);
    const VkDeviceSize budget = ds->cfg.hostPoolBudget;
    if (!force && curHost <= budget) return;

    const VkDeviceSize targetBytes = force ? VkDeviceSize{0} : pressureDrainTarget(budget);
    bool removed = false;
    for (VkDeviceMemory& h : ds->hostQuarantine) {
        if (!force && loadRelaxed(ds->hostPoolBytes) <= targetBytes) break;
        auto it = ds->mem.find(keyOf(h));
        if (it == ds->mem.end() || !it->second.quarantined || !it->second.inHostPool) {
            h = VK_NULL_HANDLE;
            removed = true;
            continue;
        }
        if (referencedByTracker(ds, h)) continue;
        evictOneLocked(ds, it, freeOut);
        h = VK_NULL_HANDLE;
        removed = true;
    }
    if (removed) {
        compactVector(ds->hostQuarantine, [](VkDeviceMemory h) { return h != VK_NULL_HANDLE; });
        ds->hostQuarantineStale = 0;
    }
}

void collectEvictLocked(DeviceState* ds, std::vector<PendingFree>& freeOut, bool force) {
    const uint64_t safeBefore = ds->clock.safeBound();
    const size_t freeStart = freeOut.size();
    evictNonCacheableLocked(ds, safeBefore, freeOut);
    evictCacheableLocked(ds, safeBefore, force, freeOut);
    evictHostPoolLocked(ds, force, freeOut);

    const uint64_t batch = uint64_t(freeOut.size() - freeStart);
    if (batch == 0) return;
    ds->stats.memEvictBatches.fetch_add(1, std::memory_order_relaxed);
    if (batch >= 2) ds->stats.memEvictMulti.fetch_add(1, std::memory_order_relaxed);
    updateAtomicMax(ds->stats.memEvictMaxBatch, batch);
}

bool needsEvictLocked(const DeviceState* ds) {
    return !ds->nonCacheableQuarantine.empty() || loadRelaxed(ds->dirtyPoolCount) > 0 ||
           loadRelaxed(ds->quarantineBytes) > ds->cfg.quarantineBudget ||
           loadRelaxed(ds->hostPoolBytes) > ds->cfg.hostPoolBudget;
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
            if (it->second.inHostPool) {
                it->second.inHostPool = false;
                it->second.countedAsHostAlloc = true;
                ds->hostPoolBytes.fetch_sub(it->second.size, std::memory_order_relaxed);
                ds->stats.memHostAllocs.fetch_add(1, std::memory_order_relaxed);
                ds->stats.memHostPoolHits.fetch_add(1, std::memory_order_relaxed);
                ds->hostQuarantineStale++;
                compactHostQuarantineLocked(ds);
            } else {
                it->second.countedAsHostAlloc = isPureHostType(ds, it->second.typeIndex);
                if (it->second.countedAsHostAlloc)
                    ds->stats.memHostAllocs.fetch_add(1, std::memory_order_relaxed);
                ds->quarantineBytes.fetch_sub(it->second.size, std::memory_order_relaxed);
                ds->quarantineStale++;
                compactQuarantineLocked(ds);
            }
            ds->stats.memPoolHits++;
            if (sit->first > requestedSize) ds->stats.memPoolBestFit++;
            ds->stats.memPoolHitBytes.fetch_add(it->second.size, std::memory_order_relaxed);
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
void holdLocked(DeviceState* ds, VkDeviceMemory memory, MemoryRec& rec, bool pool, bool hostPool,
                std::vector<PendingFree>& freeOut) {
    const bool needsGpuSync = rec.sparse || referencedByTracker(ds, memory);
    rec.quarantined = true;
    rec.sparseQuarantined = needsGpuSync;
    rec.stamp = needsGpuSync ? ds->clock.index() : 0;
    rec.inPool = pool;
    rec.inHostPool = pool && hostPool && !needsGpuSync;
    rec.dirtyPool = false;
    if (needsGpuSync) ds->sparseQuarantineCount.fetch_add(1, std::memory_order_relaxed);
    if (pool) {
        if (ds->pageableMemoryEnabled && ds->drv.SetDeviceMemoryPriorityEXT &&
            rec.priorityBits != 0)
            ds->drv.SetDeviceMemoryPriorityEXT(ds->device, memory, 0.0f);
        if (rec.inHostPool)
            ds->hostQuarantine.push_back(memory);
        else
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
    if (rec.inHostPool) {
        const VkDeviceSize heldHost =
            ds->hostPoolBytes.fetch_add(rec.size, std::memory_order_relaxed) + rec.size;
        ds->stats.memHostPooled.fetch_add(1, std::memory_order_relaxed);
        updateAtomicMax(ds->stats.memHostPeakBytes, heldHost);
    } else {
        const VkDeviceSize held =
            ds->quarantineBytes.fetch_add(rec.size, std::memory_order_relaxed) + rec.size;
        updateAtomicMax(ds->stats.memPoolPeakBytes, held);
    }
    ds->stats.memPooled++;
    if (needsEvictLocked(ds)) collectEvictLocked(ds, freeOut, false);
}

void setHostMapped(DeviceState* ds, VkDeviceMemory memory, bool mapped) {
    if ((!ds->cfg.enabled && !ds->cfg.hostPool) || memory == VK_NULL_HANDLE) return;
    std::lock_guard<std::mutex> lk(ds->memMtx);
    auto it = ds->mem.find(keyOf(memory));
    if (it != ds->mem.end()) {
        if (mapped)
            noteHostMappedLocked(ds, it->second);
        else
            it->second.hostMapped = false;
    }
}

bool tryFastFreeUnreferenced(DeviceState* ds, VkDeviceMemory memory, bool* needUnmap) {
    std::lock_guard<std::mutex> memLk(ds->memMtx);
    auto it = ds->mem.find(keyOf(memory));
    const bool mapped = ds->cfg.enabled && referencedByTracker(ds, memory);
    if (it == ds->mem.end()) return !mapped;
    const bool poolNonSparse = ds->cfg.enabled && canPoolNonSparse(ds, it->second);
    const bool poolHost = canPoolHostStaging(ds, it->second);
    if (!it->second.sparse && !mapped && !poolNonSparse && !poolHost) {
        if (it->second.persistentBase != nullptr) {
            *needUnmap = true;
            it->second.persistentBase = nullptr;
            it->second.hostMapped = false;
        }
        if (it->second.customAlloc) ds->customAllocCount.fetch_sub(1, std::memory_order_relaxed);
        ds->mem.erase(it);
        return true;
    }
    if (it->second.persistentBase != nullptr) {
        // Keep persistent CPU mapping hot across pool quarantine; only clear app-visible state.
        it->second.hostMapped = false;
    } else if (it->second.hostMapped) {
        *needUnmap = true;
        it->second.hostMapped = false;
    }
    return false;
}

enum class PersistentMapAction { PassThrough, Served, Establish, UnmapThenPassThrough };

PersistentMapAction beginPersistentMap(DeviceState* ds, VkDeviceMemory memory, VkDeviceSize offset,
                                       bool plainMap, void** ppData) {
    std::lock_guard<std::mutex> lk(ds->memMtx);
    auto it = ds->mem.find(keyOf(memory));
    if (it == ds->mem.end()) return PersistentMapAction::PassThrough;
    MemoryRec& rec = it->second;
    if (!plainMap) {
        rec.noPersistentMap = true;
        if (rec.persistentBase != nullptr) {
            rec.persistentBase = nullptr;
            return PersistentMapAction::UnmapThenPassThrough;
        }
        return PersistentMapAction::PassThrough;
    }
    if (rec.size > 0 && offset >= rec.size) return PersistentMapAction::PassThrough;
    if (rec.persistentBase != nullptr) {
        noteHostMappedLocked(ds, rec);
        if (ppData) *ppData = static_cast<uint8_t*>(rec.persistentBase) + offset;
        ds->stats.memMaps.fetch_add(1, std::memory_order_relaxed);
        ds->stats.memMapHits.fetch_add(1, std::memory_order_relaxed);
        return PersistentMapAction::Served;
    }
    return canUsePersistentMap(ds, rec) ? PersistentMapAction::Establish
                                        : PersistentMapAction::PassThrough;
}

bool tryEstablishPersistentMap(DeviceState* ds, VkDeviceMemory memory, VkDeviceSize offset,
                               void** ppData) {
    void* base = nullptr;
    if (ds->drv.MapMemory(ds->device, memory, 0, VK_WHOLE_SIZE, 0, &base) == VK_SUCCESS &&
        base != nullptr) {
        std::lock_guard<std::mutex> lk(ds->memMtx);
        auto it = ds->mem.find(keyOf(memory));
        if (it != ds->mem.end()) {
            it->second.persistentBase = base;
            noteHostMappedLocked(ds, it->second);
        }
        ds->stats.memMaps.fetch_add(1, std::memory_order_relaxed);
        if (ppData) *ppData = static_cast<uint8_t*>(base) + offset;
        return true;
    }
    std::lock_guard<std::mutex> lk(ds->memMtx);
    auto it = ds->mem.find(keyOf(memory));
    if (it != ds->mem.end()) it->second.noPersistentMap = true;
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
    if (!ds->cfg.enabled && !ds->cfg.hostPool)
        return ds->drv.AllocateMemory(ds->device, info, alloc, out);
    if (!ds->cfg.enabled && (!info || !isHostVisibleType(ds, info->memoryTypeIndex)))
        return ds->drv.AllocateMemory(ds->device, info, alloc, out);

    const AllocParsed parsed = parseAlloc(info, ds->cfg.ignoreZeroInit);
    // Pooled handles have no application allocation callbacks.
    const bool allowReuse = parsed.cacheable && (alloc == nullptr);
    VkDeviceMemory reused = VK_NULL_HANDLE;
    std::vector<PendingFree>& freeOut = freeScratch();
    freeOut.clear();
    std::vector<DeferredResDestroy> resReady;
    ds->stats.local().memAllocs.fetch_add(1, std::memory_order_relaxed);

    const bool mayHaveWork =
        loadRelaxed(ds->quarantineBytes) > 0 || loadRelaxed(ds->hostPoolBytes) > 0 ||
        loadRelaxed(ds->pendingReleaseCount) > 0 || loadRelaxed(ds->deferredDestroyCount) > 0 ||
        loadRelaxed(ds->nonCacheableCount) > 0 || loadRelaxed(ds->dirtyPoolCount) > 0;
    if (mayHaveWork) {
        std::lock_guard<std::mutex> lk(ds->mtx);
        if (ds->cfg.enabled) {
            ds->clock.poll();
            sweepPendingReleasesLocked(ds);
            collectReadyResDestroysLocked(ds, resReady);
        }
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
            if (ds->cfg.enabled) {
                ds->clock.poll();
                sweepPendingReleasesLocked(ds);
                collectReadyResDestroysLocked(ds, resReady);
            }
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
    rec.countedAsHostAlloc = isPureHostType(ds, rec.typeIndex);
    rec.hasAlloc = copyAlloc(alloc, &rec.alloc);
    if (rec.countedAsHostAlloc) ds->stats.memHostAllocs.fetch_add(1, std::memory_order_relaxed);
    if (!rec.cacheable) ds->stats.memUncacheable.fetch_add(1, std::memory_order_relaxed);
    if (rec.customAlloc) ds->customAllocCount.fetch_add(1, std::memory_order_relaxed);
    ds->mem[keyOf(*out)] = rec;
    return r;
}

VkResult dMapMemory(DeviceState* ds, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size,
                    VkMemoryMapFlags flags, void** ppData) {
    if (ds->cfg.hostPool && memory != VK_NULL_HANDLE) {
        const PersistentMapAction act = beginPersistentMap(ds, memory, offset, flags == 0, ppData);
        if (act == PersistentMapAction::Served) return VK_SUCCESS;
        if (act == PersistentMapAction::Establish &&
            tryEstablishPersistentMap(ds, memory, offset, ppData))
            return VK_SUCCESS;
        if (act == PersistentMapAction::UnmapThenPassThrough && ds->drv.UnmapMemory)
            ds->drv.UnmapMemory(ds->device, memory);
    }
    const VkResult r = ds->drv.MapMemory(ds->device, memory, offset, size, flags, ppData);
    if (r == VK_SUCCESS) {
        if (ds->cfg.hostPool) ds->stats.memMaps.fetch_add(1, std::memory_order_relaxed);
        setHostMapped(ds, memory, true);
    }
    return r;
}

void dUnmapMemory(DeviceState* ds, VkDeviceMemory memory) {
    if (ds->cfg.hostPool && memory != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lk(ds->memMtx);
        auto it = ds->mem.find(keyOf(memory));
        if (it != ds->mem.end() && it->second.persistentBase != nullptr) {
            it->second.hostMapped = false;
            ds->stats.memUnmapSkipped.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (it != ds->mem.end()) it->second.hostMapped = false;
    } else {
        setHostMapped(ds, memory, false);
    }
    ds->drv.UnmapMemory(ds->device, memory);
}

VkResult dMapMemory2(DeviceState* ds, const VkMemoryMapInfoKHR* info, void** ppData,
                     bool preferKHR) {
    PFN_vkMapMemory2KHR fn = pickCoreOrExt(ds->drv.MapMemory2, ds->drv.MapMemory2KHR, preferKHR);
    if (!fn) return VK_ERROR_FEATURE_NOT_PRESENT;
    if (ds->cfg.hostPool && info && info->memory != VK_NULL_HANDLE) {
        const bool plain = (info->pNext == nullptr && info->flags == 0);
        const PersistentMapAction act =
            beginPersistentMap(ds, info->memory, info->offset, plain, ppData);
        if (act == PersistentMapAction::Served) return VK_SUCCESS;
        if (act == PersistentMapAction::Establish &&
            tryEstablishPersistentMap(ds, info->memory, info->offset, ppData))
            return VK_SUCCESS;
        if (act == PersistentMapAction::UnmapThenPassThrough && ds->drv.UnmapMemory)
            ds->drv.UnmapMemory(ds->device, info->memory);
    }
    const VkResult r = fn(ds->device, info, ppData);
    if (r == VK_SUCCESS && info) {
        if (ds->cfg.hostPool) ds->stats.memMaps.fetch_add(1, std::memory_order_relaxed);
        setHostMapped(ds, info->memory, true);
    }
    return r;
}

VkResult dUnmapMemory2(DeviceState* ds, const VkMemoryUnmapInfoKHR* info, bool preferKHR) {
    PFN_vkUnmapMemory2KHR fn =
        pickCoreOrExt(ds->drv.UnmapMemory2, ds->drv.UnmapMemory2KHR, preferKHR);
    if (!fn) return VK_ERROR_FEATURE_NOT_PRESENT;
    if (ds->cfg.hostPool && info && info->memory != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lk(ds->memMtx);
        auto it = ds->mem.find(keyOf(info->memory));
        if (it != ds->mem.end() && it->second.persistentBase != nullptr) {
            if (info->pNext == nullptr && info->flags == 0) {
                it->second.hostMapped = false;
                ds->stats.memUnmapSkipped.fetch_add(1, std::memory_order_relaxed);
                return VK_SUCCESS;
            }
            // Special unmap flags (e.g. VK_MEMORY_UNMAP_RESERVE_BIT_EXT): release persistent cache
            // and let the driver unmap with the caller's exact flags.
            it->second.persistentBase = nullptr;
            it->second.noPersistentMap = true;
            it->second.hostMapped = false;
        }
    }
    const VkResult r = fn(ds->device, info);
    if (r == VK_SUCCESS && info) setHostMapped(ds, info->memory, false);
    return r;
}

void dSetDeviceMemoryPriorityEXT(DeviceState* ds, VkDeviceMemory memory, float priority) {
    if (!ds->drv.SetDeviceMemoryPriorityEXT) return;
    ds->drv.SetDeviceMemoryPriorityEXT(ds->device, memory, priority);
    if ((!ds->cfg.enabled && !ds->cfg.hostPool) || memory == VK_NULL_HANDLE) return;
    std::lock_guard<std::mutex> lk(ds->memMtx);
    auto it = ds->mem.find(keyOf(memory));
    if (it != ds->mem.end() && !it->second.quarantined)
        it->second.priorityBits = priorityToBits(priority);
}

void dFreeMemory(DeviceState* ds, VkDeviceMemory memory, const VkAllocationCallbacks* alloc) {
    if (memory == VK_NULL_HANDLE) return;
    if (!ds->cfg.enabled && !ds->cfg.hostPool) {
        ds->drv.FreeMemory(ds->device, memory, alloc);
        return;
    }
    ds->stats.local().memFrees.fetch_add(1, std::memory_order_relaxed);

    // Fast path for non-sparse, unreferenced frees: bypass ds->mtx and clock.poll().
    bool needUnmap = false;
    if (tryFastFreeUnreferenced(ds, memory, &needUnmap)) {
        if (needUnmap && ds->drv.UnmapMemory) ds->drv.UnmapMemory(ds->device, memory);
        ds->drv.FreeMemory(ds->device, memory, alloc);
        return;
    }
    if (needUnmap && ds->drv.UnmapMemory) ds->drv.UnmapMemory(ds->device, memory);

    std::vector<PendingFree>& freeOut = freeScratch();
    freeOut.clear();
    std::vector<DeferredResDestroy> resReady;
    {
        std::lock_guard<std::mutex> lk(ds->mtx);
        if (ds->cfg.enabled) {
            ds->clock.poll();
            sweepPendingReleasesLocked(ds);
            collectReadyResDestroysLocked(ds, resReady);
        }
        std::lock_guard<std::mutex> memLk(ds->memMtx);
        auto it = ds->mem.find(keyOf(memory));
        const bool mapped = ds->cfg.enabled && referencedByTracker(ds, memory);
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
                holdLocked(ds, memory, stored, false, false, freeOut);
            }
        } else {
            MemoryRec& rec = it->second;
            const bool poolHost =
                !rec.sparse && !mapped && canPoolHostStaging(ds, rec) && (alloc == nullptr);
            const bool poolVram =
                ds->cfg.enabled &&
                ((rec.sparse && rec.cacheable && (alloc == nullptr)) ||
                 (!rec.sparse && !mapped && canPoolNonSparse(ds, rec) && (alloc == nullptr)));
            const bool canPool = poolHost || poolVram;
            if (!canPool && !mapped) {
                const bool unmapBefore = (rec.persistentBase != nullptr || rec.hostMapped);
                rec.persistentBase = nullptr;
                if (rec.customAlloc) ds->customAllocCount.fetch_sub(1, std::memory_order_relaxed);
                pushFree(freeOut, memory, alloc, unmapBefore);
                ds->mem.erase(it);
            } else {
                if (alloc != nullptr) rec.hasAlloc = copyAlloc(alloc, &rec.alloc);
                holdLocked(ds, memory, rec, canPool, poolHost, freeOut);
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
