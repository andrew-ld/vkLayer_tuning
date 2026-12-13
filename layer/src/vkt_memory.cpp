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
    if (ignoreZeroInit)
        a.flags &= ~static_cast<VkMemoryAllocateFlags>(VK_MEMORY_ALLOCATE_ZERO_INITIALIZE_BIT_EXT);
    // Only BDA (without capture-replay, device-mask, or zero-initialize) is safe to pool.
    if ((a.flags & ~static_cast<VkMemoryAllocateFlags>(VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT)) != 0)
        a.cacheable = false;
    return a;
}

bool isHostVisibleType(const DeviceState& ds, uint32_t typeIndex) {
    return typeIndex < VK_MAX_MEMORY_TYPES && ((ds.hostVisibleTypeMask & (1u << typeIndex)) != 0);
}

bool isPureHostType(const DeviceState& ds, uint32_t typeIndex) {
    if (typeIndex >= VK_MAX_MEMORY_TYPES) return false;
    const uint32_t bit = 1u << typeIndex;
    return ((ds.hostVisibleTypeMask & bit) != 0) && ((ds.deviceLocalTypeMask & bit) == 0);
}

void noteHostMappedLocked(DeviceState& ds, LockProof<MemoryLock>, MemoryRec& rec) {
    rec.hostMapped = true;
    rec.everHostMapped = true;
    if (!rec.countedAsHostAlloc && isHostVisibleType(ds, rec.typeIndex)) {
        rec.countedAsHostAlloc = true;
        ds.stats.memHostAllocs.fetch_add(1, std::memory_order_relaxed);
    }
}

bool canUsePersistentMap(const DeviceState& ds, const MemoryRec& rec) {
    return ds.cfg.hostPool.enabled && rec.cacheable && !rec.hasCustomAlloc() &&
           !rec.noPersistentMap && isHostVisibleType(ds, rec.typeIndex);
}

// Host-visible staging allocations are pooled under hostPool.budget with persistent CPU mappings.
// On ReBAR heaps (DEVICE_LOCAL | HOST_VISIBLE), only allocations actually mapped by the CPU are
// routed to the staging pool so large unmapped VRAM blocks stay in the VRAM quarantine budget.
bool canPoolHostStaging(const DeviceState& ds, const MemoryRec& rec) {
    if (!ds.cfg.hostPool.enabled || ds.cfg.hostPool.budget == 0 || !rec.cacheable ||
        rec.hasCustomAlloc())
        return false;
    if (!isHostVisibleType(ds, rec.typeIndex)) return false;
    if (rec.size < kHostPoolMinBytes || rec.size > ds.cfg.hostPool.budget) return false;
    const bool isDeviceLocal = (ds.deviceLocalTypeMask & (1u << rec.typeIndex)) != 0;
    return rec.everHostMapped || !isDeviceLocal;
}

// Non-sparse VRAM slabs (>= 1 MiB, DEVICE_LOCAL) are safe to pool without GPU sync when the app
// enabled VK_EXT_zero_initialize_device_memory (allocations needing zeros set ZERO_INITIALIZE_BIT
// and are excluded by parseAlloc unless cfg.sparse.ignoreZeroInit is enabled).
bool canPoolNonSparse(const DeviceState& ds, const MemoryRec& rec) {
    return (ds.zeroInitControlEnabled || ds.cfg.sparse.ignoreZeroInit) && rec.cacheable &&
           !rec.hasCustomAlloc() && rec.size >= kNonSparsePoolMinBytes &&
           rec.typeIndex < VK_MAX_MEMORY_TYPES &&
           ((ds.deviceLocalTypeMask & (1u << rec.typeIndex)) != 0);
}

// Oversize best-fit reuse is safe for any non-lazy memory type where flush/invalidate size
// alignment cannot fail (non-HOST_VISIBLE, or requestedSize aligned to nonCoherentAtomSize).
bool canOversizeReuse(const DeviceState& ds, uint32_t typeIndex, VkDeviceSize requestedSize) {
    if (requestedSize == 0 || typeIndex >= VK_MAX_MEMORY_TYPES) return false;
    const uint32_t bit = 1u << typeIndex;
    if ((ds.lazilyAllocatedTypeMask & bit) != 0) return false;
    if ((ds.hostVisibleTypeMask & bit) != 0)
        return ds.nonCoherentAtomSize > 0 && (requestedSize % ds.nonCoherentAtomSize) == 0;
    return true;
}

VkDeviceSize maxReuseSize(const DeviceState& ds, uint32_t typeIndex, VkDeviceSize requestedSize) {
    if (!canOversizeReuse(ds, typeIndex, requestedSize)) return requestedSize;
    const VkDeviceSize slack = requestedSize / kPoolOversizeDivisor;
    return (UINT64_MAX - requestedSize < slack) ? UINT64_MAX : requestedSize + slack;
}

bool referencedByTracker(const DeviceState& ds, LockProof<MemoryLock>, VkDeviceMemory memory)
    VKT_REQUIRES(ds.mem.mtx) {
    auto it = ds.mem.trackers.find(keyOf(memory));
    return it != ds.mem.trackers.end() && it->second != 0;
}

using PendingFreeList = std::vector<OwnedQuarantinedMemory>;

enum class PoolKind : uint8_t { Device, Host };
enum class EvictMode : uint8_t { Budget, ForceAll };

void compactQuarantineListLocked(const DeviceState& ds, LockProof<DeviceLock>,
                                 LockProof<MemoryLock>, std::vector<VkDeviceMemory>& list,
                                 uint32_t& staleCount, PoolKind poolKind)
    VKT_REQUIRES(ds.mtx, ds.mem.mtx) {
    if (staleCount <= list.size() / 2 + kQuarantineCompactMinStale) return;
    const bool wantHost = (poolKind == PoolKind::Host);
    size_t kept = 0;
    for (VkDeviceMemory h : list) {
        auto it = ds.mem.records.find(keyOf(h));
        if (it == ds.mem.records.end()) continue;
        const bool matches =
            wantHost ? std::holds_alternative<MemQuarantinedHostPool>(it->second.state)
                     : std::holds_alternative<MemQuarantinedDevicePool>(it->second.state);
        if (!matches) continue;
        list[kept++] = h;
    }
    list.resize(kept);
    staleCount = 0;
}

void removeFromPoolIndexLocked(DeviceState& ds, const MemoryRec& rec)
    VKT_REQUIRES(ds.mtx, ds.mem.mtx) {
    const PoolKey pk{rec.typeIndex, rec.allocFlags, rec.priorityBits, rec.bdaAlignment};
    auto pit = ds.mem.pools.find(pk);
    if (pit == ds.mem.pools.end()) return;
    auto& sizeMap = pit->second;
    auto sit = sizeMap.find(rec.size);
    if (sit != sizeMap.end()) {
        auto& deq = sit->second;
        if (!deq.empty() && deq.front() == rec.handle)
            deq.pop_front();
        else
            std::erase(deq, rec.handle);
        if (deq.empty()) sizeMap.erase(sit);
    }
    if (sizeMap.empty() && ds.mem.pools.size() > kPoolRetainKeys) ds.mem.pools.erase(pit);
}

void evictOneLocked(DeviceState& ds, LockProof<DeviceLock>, LockProof<MemoryLock>,
                    HandleMap<MemoryKey, MemoryRec>::iterator it, PendingFreeList& freeOut)
    VKT_REQUIRES(ds.mtx, ds.mem.mtx) {
    MemoryRec& rec = it->second;
    const bool unmapBeforeFree = (rec.persistentBase != nullptr);
    rec.persistentBase = nullptr;
    if (rec.hasCustomAlloc()) ds.mem.customAllocCount.fetch_sub(1, std::memory_order_relaxed);

    OwnedQuarantinedMemory owned;
    std::visit(
        [&](auto& st) VKT_REQUIRES(ds.mtx, ds.mem.mtx) {
            using T = std::decay_t<decltype(st)>;
            if constexpr (std::same_as<T, MemLive>) {
                return;
            } else {
                if constexpr (std::same_as<T, MemQuarantinedDevicePool> ||
                              std::same_as<T, MemQuarantinedHostPool>) {
                    if (st.inPool) removeFromPoolIndexLocked(ds, rec);
                    if (st.dirty) ds.mem.dirtyPoolCount.fetch_sub(1, std::memory_order_relaxed);
                }
                if constexpr (std::same_as<T, MemQuarantinedDevicePool> ||
                              std::same_as<T, MemQuarantinedNonCacheable>) {
                    if (st.sparseQuarantined)
                        ds.mem.sparseQuarantineCount.fetch_sub(1, std::memory_order_relaxed);
                }
                if constexpr (std::same_as<T, MemQuarantinedHostPool>)
                    ds.mem.hostPoolBytes.fetch_sub(rec.size, std::memory_order_relaxed);
                else
                    ds.mem.quarantineBytes.fetch_sub(rec.size, std::memory_order_relaxed);
                owned = std::move(st.owned);
            }
        },
        rec.state);

    ds.stats.memEvicted++;
    ds.stats.memEvictedBytes.fetch_add(rec.size, std::memory_order_relaxed);
    owned.setUnmapBeforeFree(unmapBeforeFree);
    freeOut.push_back(std::move(owned));
    ds.mem.records.erase(it);
}

// Sums safe unreferenced quarantine bytes up to minBatch.
VkDeviceSize safeQuarantineBytesUpToLocked(const DeviceState& ds, LockProof<DeviceLock>,
                                           LockProof<MemoryLock> memProof, uint64_t safeBefore,
                                           VkDeviceSize minBatch) VKT_REQUIRES(ds.mtx, ds.mem.mtx) {
    VkDeviceSize ready = 0;
    for (VkDeviceMemory h : ds.mem.quarantine) {
        auto it = ds.mem.records.find(keyOf(h));
        const auto* dp = (it != ds.mem.records.end())
                             ? std::get_if<MemQuarantinedDevicePool>(&it->second.state)
                             : nullptr;
        if (!dp) continue;
        if (dp->stamp != 0 && dp->stamp >= safeBefore) continue;
        if (referencedByTracker(ds, memProof, h)) continue;
        ready += it->second.size;
        if (ready >= minBatch) return ready;
    }
    return ready;
}

// Pass 1: non-cacheable quarantine (separate list so normal allocations never scan cacheable
// entries while a non-cacheable memory is pinned).
void evictNonCacheableLocked(DeviceState& ds, LockProof<DeviceLock> devProof,
                             LockProof<MemoryLock> memProof, uint64_t safeBefore,
                             PendingFreeList& freeOut) VKT_REQUIRES(ds.mtx, ds.mem.mtx) {
    if (ds.mem.nonCacheableQuarantine.empty()) return;
    bool removed = false;
    for (VkDeviceMemory& h : ds.mem.nonCacheableQuarantine) {
        auto it = ds.mem.records.find(keyOf(h));
        const auto* nc = (it != ds.mem.records.end())
                             ? std::get_if<MemQuarantinedNonCacheable>(&it->second.state)
                             : nullptr;
        if (!nc) {
            h = VK_NULL_HANDLE;
            removed = true;
            continue;
        }
        if (nc->stamp >= safeBefore) break;
        if (referencedByTracker(ds, memProof, h)) continue;
        evictOneLocked(ds, devProof, memProof, it, freeOut);
        h = VK_NULL_HANDLE;
        removed = true;
    }
    if (removed) {
        compactVector(ds.mem.nonCacheableQuarantine,
                      [](VkDeviceMemory h) { return h != VK_NULL_HANDLE; });
        ds.mem.nonCacheableCount.store(static_cast<uint32_t>(ds.mem.nonCacheableQuarantine.size()),
                                       std::memory_order_relaxed);
    }
}

// Pass 2: cacheable quarantine (only on force, budget overflow, or dirty pool entries).
void evictCacheableLocked(DeviceState& ds, LockProof<DeviceLock> devProof,
                          LockProof<MemoryLock> memProof, uint64_t safeBefore, EvictMode mode,
                          PendingFreeList& freeOut) VKT_REQUIRES(ds.mtx, ds.mem.mtx) {
    const bool force = (mode == EvictMode::ForceAll);
    const VkDeviceSize curQuarantine = loadRelaxed(ds.mem.quarantineBytes);
    const VkDeviceSize budget = ds.cfg.sparse.quarantineBudget;
    const bool hasDirty = loadRelaxed(ds.mem.dirtyPoolCount) != 0;
    bool budgetDrain = force || curQuarantine > budget;
    if (!budgetDrain && !hasDirty) return;

    const VkDeviceSize targetBytes = force ? VkDeviceSize{0} : pressureDrainTarget(budget);
    if (!force && budgetDrain && curQuarantine <= pressureHardCeiling(budget)) {
        const VkDeviceSize minBatch = pressureMinBatch(budget);
        if (minBatch > 0) {
            const VkDeviceSize ready =
                safeQuarantineBytesUpToLocked(ds, devProof, memProof, safeBefore, minBatch);
            if (ready < minBatch) {
                if (ready > 0) ds.stats.memEvictDeferred.fetch_add(1, std::memory_order_relaxed);
                budgetDrain = false;
                if (!hasDirty) return;
            }
        }
    }

    bool removed = false;
    for (VkDeviceMemory& h : ds.mem.quarantine) {
        const bool drainingBudget =
            force || (budgetDrain && loadRelaxed(ds.mem.quarantineBytes) > targetBytes);
        if (!drainingBudget && loadRelaxed(ds.mem.dirtyPoolCount) == 0) break;

        auto it = ds.mem.records.find(keyOf(h));
        const auto* dp = (it != ds.mem.records.end())
                             ? std::get_if<MemQuarantinedDevicePool>(&it->second.state)
                             : nullptr;
        if (!dp) {
            h = VK_NULL_HANDLE;
            removed = true;
            continue;
        }
        const MemoryRec& rec = it->second;
        // Non-sparse pooled slabs have stamp == 0 (already GPU-idle at vkFreeMemory).
        if (dp->stamp != 0 && dp->stamp >= safeBefore) continue;
        if ((rec.cacheable && !drainingBudget) || referencedByTracker(ds, memProof, h)) continue;
        evictOneLocked(ds, devProof, memProof, it, freeOut);
        h = VK_NULL_HANDLE;
        removed = true;
    }
    if (removed) {
        compactVector(ds.mem.quarantine, [](VkDeviceMemory h) { return h != VK_NULL_HANDLE; });
        ds.mem.quarantineStale = 0;
    }
}

// Pass 3: host-visible staging quarantine (bounded by hostPool.budget, or drained on OOM).
void evictHostPoolLocked(DeviceState& ds, LockProof<DeviceLock> devProof,
                         LockProof<MemoryLock> memProof, EvictMode mode, PendingFreeList& freeOut)
    VKT_REQUIRES(ds.mtx, ds.mem.mtx) {
    const bool force = (mode == EvictMode::ForceAll);
    const VkDeviceSize curHost = loadRelaxed(ds.mem.hostPoolBytes);
    const VkDeviceSize budget = ds.cfg.hostPool.budget;
    if (!force && curHost <= budget) return;

    const VkDeviceSize targetBytes = force ? VkDeviceSize{0} : pressureDrainTarget(budget);
    bool removed = false;
    for (VkDeviceMemory& h : ds.mem.hostQuarantine) {
        if (!force && loadRelaxed(ds.mem.hostPoolBytes) <= targetBytes) break;
        auto it = ds.mem.records.find(keyOf(h));
        if (it == ds.mem.records.end() || !it->second.inHostPool()) {
            h = VK_NULL_HANDLE;
            removed = true;
            continue;
        }
        if (referencedByTracker(ds, memProof, h)) continue;
        evictOneLocked(ds, devProof, memProof, it, freeOut);
        h = VK_NULL_HANDLE;
        removed = true;
    }
    if (removed) {
        compactVector(ds.mem.hostQuarantine, [](VkDeviceMemory h) { return h != VK_NULL_HANDLE; });
        ds.mem.hostQuarantineStale = 0;
    }
}

void collectEvictLocked(DeviceState& ds, LockProof<DeviceLock> devProof,
                        LockProof<MemoryLock> memProof, PendingFreeList& freeOut, EvictMode mode)
    VKT_REQUIRES(ds.mtx, ds.mem.mtx) {
    const uint64_t safeBefore = ds.clock.safeBound();
    const size_t freeStart = freeOut.size();
    evictNonCacheableLocked(ds, devProof, memProof, safeBefore, freeOut);
    evictCacheableLocked(ds, devProof, memProof, safeBefore, mode, freeOut);
    evictHostPoolLocked(ds, devProof, memProof, mode, freeOut);

    const uint64_t batch = freeOut.size() - freeStart;
    if (batch == 0) return;
    ds.stats.memEvictBatches.fetch_add(1, std::memory_order_relaxed);
    if (batch >= 2) ds.stats.memEvictMulti.fetch_add(1, std::memory_order_relaxed);
    updateAtomicMax(ds.stats.memEvictMaxBatch, batch);
}

bool needsEvictLocked(const DeviceState& ds, LockProof<DeviceLock>) VKT_REQUIRES(ds.mtx) {
    return loadRelaxed(ds.mem.nonCacheableCount) > 0 || loadRelaxed(ds.mem.dirtyPoolCount) > 0 ||
           loadRelaxed(ds.mem.quarantineBytes) > ds.cfg.sparse.quarantineBudget ||
           loadRelaxed(ds.mem.hostPoolBytes) > ds.cfg.hostPool.budget;
}

struct PopMemoryResult {
    VkDeviceMemory handle = VK_NULL_HANDLE;
    bool needEvict = false;
};

[[nodiscard]] PopMemoryResult
tryPopReusableMemoryLocked(DeviceState& ds, LockProof<DeviceLock> devProof,
                           LockProof<MemoryLock> memProof, const PoolKey& key,
                           VkDeviceSize requestedSize) VKT_REQUIRES(ds.mtx, ds.mem.mtx) {
    PopMemoryResult res{};
    auto pit = ds.mem.pools.find(key);
    if (pit == ds.mem.pools.end()) return res;

    auto& sizeMap = pit->second;
    const VkDeviceSize maxSize = maxReuseSize(ds, key.typeIndex, requestedSize);
    const uint64_t safeBefore = ds.clock.safeBound();
    for (auto sit = sizeMap.lower_bound(requestedSize);
         sit != sizeMap.end() && sit->first <= maxSize;) {
        auto& deq = sit->second;
        for (size_t i = 0; i < deq.size();) {
            const VkDeviceMemory h = deq[i];
            auto it = ds.mem.records.find(keyOf(h));
            if (it == ds.mem.records.end() || !it->second.isQuarantined() ||
                !it->second.cacheable) {
                if (it != ds.mem.records.end()) {
                    std::visit(
                        [&](auto& st) {
                            using T = std::decay_t<decltype(st)>;
                            if constexpr (std::same_as<T, MemQuarantinedDevicePool> ||
                                          std::same_as<T, MemQuarantinedHostPool>) {
                                if (st.inPool) {
                                    st.inPool = false;
                                    res.needEvict = true;
                                }
                            }
                        },
                        it->second.state);
                }
                deq.erase(deq.begin() + static_cast<ptrdiff_t>(i));
                continue;
            }
            const uint64_t stamp = it->second.quarantineStamp();
            if (stamp != 0 && stamp >= safeBefore) break;
            if (referencedByTracker(ds, memProof, h)) {
                ++i;
                continue;
            }
            deq.erase(deq.begin() + static_cast<ptrdiff_t>(i));

            MemoryRec& rec = it->second;
            const bool fromHostPool = rec.inHostPool();
            std::visit(
                [&](auto& st) {
                    using T = std::decay_t<decltype(st)>;
                    if constexpr (!std::same_as<T, MemLive>) {
                        (void)st.owned.release();
                        if constexpr (std::same_as<T, MemQuarantinedDevicePool> ||
                                      std::same_as<T, MemQuarantinedNonCacheable>) {
                            if (st.sparseQuarantined)
                                ds.mem.sparseQuarantineCount.fetch_sub(1,
                                                                       std::memory_order_relaxed);
                        }
                    }
                },
                rec.state);
            rec.state.emplace<MemLive>();

            if (ds.pageableMemoryEnabled && ds.drv.SetDeviceMemoryPriorityEXT &&
                rec.priorityBits != 0)
                ds.drv.SetDeviceMemoryPriorityEXT(ds.device, h, bitsToPriority(rec.priorityBits));
            if (fromHostPool) {
                rec.countedAsHostAlloc = true;
                ds.mem.hostPoolBytes.fetch_sub(rec.size, std::memory_order_relaxed);
                ds.stats.memHostAllocs.fetch_add(1, std::memory_order_relaxed);
                ds.stats.memHostPoolHits.fetch_add(1, std::memory_order_relaxed);
                ds.mem.hostQuarantineStale++;
                compactQuarantineListLocked(ds, devProof, memProof, ds.mem.hostQuarantine,
                                            ds.mem.hostQuarantineStale, PoolKind::Host);
            } else {
                rec.countedAsHostAlloc = isPureHostType(ds, rec.typeIndex);
                if (rec.countedAsHostAlloc)
                    ds.stats.memHostAllocs.fetch_add(1, std::memory_order_relaxed);
                ds.mem.quarantineBytes.fetch_sub(rec.size, std::memory_order_relaxed);
                ds.mem.quarantineStale++;
                compactQuarantineListLocked(ds, devProof, memProof, ds.mem.quarantine,
                                            ds.mem.quarantineStale, PoolKind::Device);
            }
            ds.stats.memPoolHits++;
            if (sit->first > requestedSize) ds.stats.memPoolBestFit++;
            ds.stats.memPoolHitBytes.fetch_add(rec.size, std::memory_order_relaxed);
            res.handle = h;
            break;
        }
        if (deq.empty())
            sit = sizeMap.erase(sit);
        else
            ++sit;
        if (res.handle != VK_NULL_HANDLE) break;
    }
    if (sizeMap.empty() && ds.mem.pools.size() > kPoolRetainKeys) ds.mem.pools.erase(pit);
    return res;
}

enum class QuarantineKind : uint8_t { NonCacheable, DevicePool, HostPool };

void holdLocked(DeviceState& ds, LockProof<DeviceLock> devProof, LockProof<MemoryLock> memProof,
                VkDeviceMemory memory, MemoryRec& rec, QuarantineKind kind,
                PendingFreeList& freeOut) VKT_REQUIRES(ds.mtx, ds.mem.mtx) {
    const bool needsGpuSync = rec.sparse || referencedByTracker(ds, memProof, memory);
    const uint64_t stamp = needsGpuSync ? ds.clock.index() : 0;
    OwnedQuarantinedMemory owned(ds.vkDevice(), ds.vkDisp, vk::DeviceMemory{memory}, rec.alloc,
                                 rec.persistentBase != nullptr);
    if (needsGpuSync) ds.mem.sparseQuarantineCount.fetch_add(1, std::memory_order_relaxed);

    const bool useHostPool = (kind == QuarantineKind::HostPool && !needsGpuSync);
    if (kind == QuarantineKind::NonCacheable) {
        rec.cacheable = false;
        rec.state.emplace<MemQuarantinedNonCacheable>(
            MemQuarantinedNonCacheable{std::move(owned), stamp, needsGpuSync});
        ds.mem.nonCacheableQuarantine.push_back(memory);
        ds.mem.nonCacheableCount.store(static_cast<uint32_t>(ds.mem.nonCacheableQuarantine.size()),
                                       std::memory_order_relaxed);
    } else if (useHostPool) {
        rec.state.emplace<MemQuarantinedHostPool>(MemQuarantinedHostPool{std::move(owned)});
        if (ds.pageableMemoryEnabled && ds.drv.SetDeviceMemoryPriorityEXT && rec.priorityBits != 0)
            ds.drv.SetDeviceMemoryPriorityEXT(ds.device, memory, 0.0f);
        ds.mem.hostQuarantine.push_back(memory);
        PoolKey key{rec.typeIndex, rec.allocFlags, rec.priorityBits, rec.bdaAlignment};
        ds.mem.pools[key][rec.size].push_front(memory);
    } else {
        rec.state.emplace<MemQuarantinedDevicePool>(
            MemQuarantinedDevicePool{std::move(owned), stamp, needsGpuSync});
        if (ds.pageableMemoryEnabled && ds.drv.SetDeviceMemoryPriorityEXT && rec.priorityBits != 0)
            ds.drv.SetDeviceMemoryPriorityEXT(ds.device, memory, 0.0f);
        ds.mem.quarantine.push_back(memory);
        PoolKey key{rec.typeIndex, rec.allocFlags, rec.priorityBits, rec.bdaAlignment};
        auto& deq = ds.mem.pools[key][rec.size];
        // Keep immediately-reusable non-sparse slabs (stamp == 0) ahead of stamped sparse entries.
        if (stamp == 0)
            deq.push_front(memory);
        else
            deq.push_back(memory);
    }

    if (useHostPool) {
        const VkDeviceSize heldHost =
            ds.mem.hostPoolBytes.fetch_add(rec.size, std::memory_order_relaxed) + rec.size;
        ds.stats.memHostPooled.fetch_add(1, std::memory_order_relaxed);
        updateAtomicMax(ds.stats.memHostPeakBytes, heldHost);
    } else {
        const VkDeviceSize held =
            ds.mem.quarantineBytes.fetch_add(rec.size, std::memory_order_relaxed) + rec.size;
        updateAtomicMax(ds.stats.memPoolPeakBytes, held);
    }
    ds.stats.memPooled++;
    if (needsEvictLocked(ds, devProof))
        collectEvictLocked(ds, devProof, memProof, freeOut, EvictMode::Budget);
}

void setHostMapped(DeviceState& ds, VkDeviceMemory memory, bool mapped) {
    if ((!ds.cfg.sparse.enabled && !ds.cfg.hostPool.enabled) || memory == VK_NULL_HANDLE) return;
    TaggedLock lk(ds.mem.mtx);
    auto it = ds.mem.records.find(keyOf(memory));
    if (it != ds.mem.records.end()) {
        if (mapped)
            noteHostMappedLocked(ds, lk.proof(), it->second);
        else
            it->second.hostMapped = false;
    }
}

struct FastFreeResult {
    bool freed = false;
    bool needUnmap = false;
};

[[nodiscard]] FastFreeResult tryFastFreeUnreferenced(DeviceState& ds, VkDeviceMemory memory) {
    TaggedLock memLk(ds.mem.mtx);
    auto it = ds.mem.records.find(keyOf(memory));
    const bool mapped = ds.cfg.sparse.enabled && referencedByTracker(ds, memLk.proof(), memory);
    if (it == ds.mem.records.end()) return {!mapped, false};
    const bool poolNonSparse = ds.cfg.sparse.enabled && canPoolNonSparse(ds, it->second);
    const bool poolHost = canPoolHostStaging(ds, it->second);
    if (!it->second.sparse && !mapped && !poolNonSparse && !poolHost) {
        bool needUnmap = false;
        if (it->second.persistentBase != nullptr) {
            needUnmap = true;
            it->second.persistentBase = nullptr;
            it->second.hostMapped = false;
        }
        if (it->second.hasCustomAlloc())
            ds.mem.customAllocCount.fetch_sub(1, std::memory_order_relaxed);
        ds.mem.records.erase(it);
        return {true, needUnmap};
    }
    if (it->second.persistentBase != nullptr) {
        // Keep persistent CPU mapping hot across pool quarantine; only clear app-visible state.
        it->second.hostMapped = false;
        return {false, false};
    }
    if (it->second.hostMapped) {
        it->second.hostMapped = false;
        return {false, true};
    }
    return {false, false};
}

enum class PersistentMapAction : uint8_t { PassThrough, Served, Establish, UnmapThenPassThrough };

PersistentMapAction beginPersistentMap(DeviceState& ds, VkDeviceMemory memory, VkDeviceSize offset,
                                       bool plainMap, void** ppData) {
    TaggedLock lk(ds.mem.mtx);
    auto it = ds.mem.records.find(keyOf(memory));
    if (it == ds.mem.records.end()) return PersistentMapAction::PassThrough;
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
        noteHostMappedLocked(ds, lk.proof(), rec);
        if (ppData) *ppData = static_cast<uint8_t*>(rec.persistentBase) + offset;
        ds.stats.memMaps.fetch_add(1, std::memory_order_relaxed);
        ds.stats.memMapHits.fetch_add(1, std::memory_order_relaxed);
        return PersistentMapAction::Served;
    }
    return canUsePersistentMap(ds, rec) ? PersistentMapAction::Establish
                                        : PersistentMapAction::PassThrough;
}

bool tryEstablishPersistentMap(DeviceState& ds, VkDeviceMemory memory, VkDeviceSize offset,
                               void** ppData) {
    void* base = nullptr;
    if (ds.drv.MapMemory(ds.device, memory, 0, VK_WHOLE_SIZE, 0, &base) == VK_SUCCESS &&
        base != nullptr) {
        TaggedLock lk(ds.mem.mtx);
        auto it = ds.mem.records.find(keyOf(memory));
        if (it != ds.mem.records.end()) {
            it->second.persistentBase = base;
            noteHostMappedLocked(ds, lk.proof(), it->second);
        }
        ds.stats.memMaps.fetch_add(1, std::memory_order_relaxed);
        if (ppData) *ppData = static_cast<uint8_t*>(base) + offset;
        return true;
    }
    TaggedLock lk(ds.mem.mtx);
    auto it = ds.mem.records.find(keyOf(memory));
    if (it != ds.mem.records.end()) it->second.noPersistentMap = true;
    return false;
}

} // namespace

void markSparseLocked(DeviceState& ds, LockProof<MemoryLock>, VkDeviceMemory memory) {
    if (memory == VK_NULL_HANDLE) return;
    const MemoryKey key = keyOf(memory);
    auto it = ds.mem.records.find(key);
    if (it != ds.mem.records.end()) {
        it->second.sparse = true;
        return;
    }
    MemoryRec rec;
    rec.handle = memory;
    rec.sparse = true;
    rec.cacheable = false;
    ds.mem.records[key] = std::move(rec);
}

bool isCustomAllocMemory(DeviceState& ds, VkDeviceMemory memory) {
    if (memory == VK_NULL_HANDLE || loadRelaxed(ds.mem.customAllocCount) == 0) return false;
    TaggedLock lk(ds.mem.mtx);
    auto it = ds.mem.records.find(keyOf(memory));
    return it != ds.mem.records.end() && it->second.hasCustomAlloc();
}

VkResult dAllocateMemory(DeviceState& ds, const VkMemoryAllocateInfo* info,
                         const VkAllocationCallbacks* alloc, VkDeviceMemory* out) {
    if (!ds.cfg.sparse.enabled && !ds.cfg.hostPool.enabled)
        return ds.drv.AllocateMemory(ds.device, info, alloc, out);
    if (!ds.cfg.sparse.enabled && (!info || !isHostVisibleType(ds, info->memoryTypeIndex)))
        return ds.drv.AllocateMemory(ds.device, info, alloc, out);

    const AllocParsed parsed = parseAlloc(info, ds.cfg.sparse.ignoreZeroInit);
    // Pooled handles have no application allocation callbacks.
    const bool allowReuse = parsed.cacheable && (alloc == nullptr);
    VkDeviceMemory reused = VK_NULL_HANDLE;
    ds.stats.local().memAllocs.fetch_add(1, std::memory_order_relaxed);

    const bool mayHaveWork =
        loadRelaxed(ds.mem.quarantineBytes) > 0 || loadRelaxed(ds.mem.hostPoolBytes) > 0 ||
        loadRelaxed(ds.sparse.pendingReleaseCount) > 0 ||
        loadRelaxed(ds.deferredDestroyCount) > 0 || loadRelaxed(ds.mem.nonCacheableCount) > 0 ||
        loadRelaxed(ds.mem.dirtyPoolCount) > 0;
    if (mayHaveWork) {
        PendingFreeList freeOut;
        std::vector<DeferredResDestroy> resReady;
        {
            TaggedLock lk(ds.mtx);
            if (ds.cfg.sparse.enabled) {
                ds.clock.poll();
                sweepPendingReleasesLocked(ds, lk.proof());
                collectReadyResDestroysLocked(ds, lk.proof(), resReady);
            }
            bool needEvict = needsEvictLocked(ds, lk.proof());
            if (allowReuse || needEvict) {
                TaggedLock memLk(ds.mem.mtx, lk.proof());
                if (allowReuse) {
                    const PoolKey key{info->memoryTypeIndex, parsed.flags, parsed.priorityBits,
                                      parsed.bdaAlignment};
                    const PopMemoryResult pop = tryPopReusableMemoryLocked(
                        ds, lk.proof(), memLk.proof(), key, info->allocationSize);
                    reused = pop.handle;
                    needEvict = needEvict || pop.needEvict;
                }
                if (needEvict)
                    collectEvictLocked(ds, lk.proof(), memLk.proof(), freeOut, EvictMode::Budget);
            }
        }
        resReady.clear();
        freeOut.clear();
    }
    if (reused != VK_NULL_HANDLE) {
        *out = reused;
        return VK_SUCCESS;
    }

    VkResult r = ds.drv.AllocateMemory(ds.device, info, alloc, out);
    if (r == VK_ERROR_OUT_OF_DEVICE_MEMORY || r == VK_ERROR_OUT_OF_HOST_MEMORY) {
        ds.stats.memOomRetries.fetch_add(1, std::memory_order_relaxed);
        bool evictedAny = false;
        {
            PendingFreeList freeOut;
            std::vector<DeferredResDestroy> resReady;
            {
                TaggedLock lk(ds.mtx);
                if (ds.cfg.sparse.enabled) {
                    ds.clock.poll();
                    sweepPendingReleasesLocked(ds, lk.proof());
                    collectReadyResDestroysLocked(ds, lk.proof(), resReady);
                }
                TaggedLock memLk(ds.mem.mtx, lk.proof());
                collectEvictLocked(ds, lk.proof(), memLk.proof(), freeOut, EvictMode::ForceAll);
                evictedAny = !freeOut.empty();
            }
            resReady.clear();
            freeOut.clear();
        }
        if (evictedAny) r = ds.drv.AllocateMemory(ds.device, info, alloc, out);
    }
    if (r != VK_SUCCESS) return r;

    TaggedLock memLk(ds.mem.mtx);
    MemoryRec rec;
    rec.handle = *out;
    rec.size = info->allocationSize;
    rec.typeIndex = info->memoryTypeIndex;
    rec.allocFlags = parsed.flags;
    rec.priorityBits = parsed.priorityBits;
    rec.bdaAlignment = parsed.bdaAlignment;
    rec.alloc = copyVkAlloc(alloc);
    rec.cacheable = parsed.cacheable && !parsed.dedicated && !rec.hasCustomAlloc();
    rec.countedAsHostAlloc = isPureHostType(ds, rec.typeIndex);
    if (rec.countedAsHostAlloc) ds.stats.memHostAllocs.fetch_add(1, std::memory_order_relaxed);
    if (!rec.cacheable) ds.stats.memUncacheable.fetch_add(1, std::memory_order_relaxed);
    if (rec.hasCustomAlloc()) ds.mem.customAllocCount.fetch_add(1, std::memory_order_relaxed);
    ds.mem.records[keyOf(*out)] = std::move(rec);
    return r;
}

VkResult dMapMemory(DeviceState& ds, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size,
                    VkMemoryMapFlags flags, void** ppData) {
    if (ds.cfg.hostPool.enabled && memory != VK_NULL_HANDLE) {
        const PersistentMapAction act = beginPersistentMap(ds, memory, offset, flags == 0, ppData);
        if (act == PersistentMapAction::Served) return VK_SUCCESS;
        if (act == PersistentMapAction::Establish &&
            tryEstablishPersistentMap(ds, memory, offset, ppData))
            return VK_SUCCESS;
        if (act == PersistentMapAction::UnmapThenPassThrough && ds.drv.UnmapMemory)
            ds.drv.UnmapMemory(ds.device, memory);
    }
    const VkResult r = ds.drv.MapMemory(ds.device, memory, offset, size, flags, ppData);
    if (r == VK_SUCCESS) {
        if (ds.cfg.hostPool.enabled) ds.stats.memMaps.fetch_add(1, std::memory_order_relaxed);
        setHostMapped(ds, memory, true);
    }
    return r;
}

void dUnmapMemory(DeviceState& ds, VkDeviceMemory memory) {
    if (ds.cfg.hostPool.enabled && memory != VK_NULL_HANDLE) {
        TaggedLock lk(ds.mem.mtx);
        auto it = ds.mem.records.find(keyOf(memory));
        if (it != ds.mem.records.end() && it->second.persistentBase != nullptr) {
            it->second.hostMapped = false;
            ds.stats.memUnmapSkipped.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (it != ds.mem.records.end()) it->second.hostMapped = false;
    } else {
        setHostMapped(ds, memory, false);
    }
    ds.drv.UnmapMemory(ds.device, memory);
}

VkResult dMapMemory2(DeviceState& ds, const VkMemoryMapInfoKHR* info, void** ppData,
                     ExtPreference pref) {
    PFN_vkMapMemory2KHR fn = pickCoreOrExt(ds.drv.MapMemory2, ds.drv.MapMemory2KHR, pref);
    if (!fn) return VK_ERROR_FEATURE_NOT_PRESENT;
    if (ds.cfg.hostPool.enabled && info && info->memory != VK_NULL_HANDLE) {
        const bool plain = (info->pNext == nullptr && info->flags == 0);
        const PersistentMapAction act =
            beginPersistentMap(ds, info->memory, info->offset, plain, ppData);
        if (act == PersistentMapAction::Served) return VK_SUCCESS;
        if (act == PersistentMapAction::Establish &&
            tryEstablishPersistentMap(ds, info->memory, info->offset, ppData))
            return VK_SUCCESS;
        if (act == PersistentMapAction::UnmapThenPassThrough && ds.drv.UnmapMemory)
            ds.drv.UnmapMemory(ds.device, info->memory);
    }
    const VkResult r = fn(ds.device, info, ppData);
    if (r == VK_SUCCESS && info) {
        if (ds.cfg.hostPool.enabled) ds.stats.memMaps.fetch_add(1, std::memory_order_relaxed);
        setHostMapped(ds, info->memory, true);
    }
    return r;
}

VkResult dUnmapMemory2(DeviceState& ds, const VkMemoryUnmapInfoKHR* info, ExtPreference pref) {
    PFN_vkUnmapMemory2KHR fn = pickCoreOrExt(ds.drv.UnmapMemory2, ds.drv.UnmapMemory2KHR, pref);
    if (!fn) return VK_ERROR_FEATURE_NOT_PRESENT;
    if (ds.cfg.hostPool.enabled && info && info->memory != VK_NULL_HANDLE) {
        TaggedLock lk(ds.mem.mtx);
        auto it = ds.mem.records.find(keyOf(info->memory));
        if (it != ds.mem.records.end() && it->second.persistentBase != nullptr) {
            if (info->pNext == nullptr && info->flags == 0) {
                it->second.hostMapped = false;
                ds.stats.memUnmapSkipped.fetch_add(1, std::memory_order_relaxed);
                return VK_SUCCESS;
            }
            // Special unmap flags (e.g. VK_MEMORY_UNMAP_RESERVE_BIT_EXT): release persistent cache
            // and let the driver unmap with the caller's exact flags.
            it->second.persistentBase = nullptr;
            it->second.noPersistentMap = true;
            it->second.hostMapped = false;
        }
    }
    const VkResult r = fn(ds.device, info);
    if (r == VK_SUCCESS && info) setHostMapped(ds, info->memory, false);
    return r;
}

void dSetDeviceMemoryPriorityEXT(DeviceState& ds, VkDeviceMemory memory, float priority) {
    if (!ds.drv.SetDeviceMemoryPriorityEXT) return;
    ds.drv.SetDeviceMemoryPriorityEXT(ds.device, memory, priority);
    if ((!ds.cfg.sparse.enabled && !ds.cfg.hostPool.enabled) || memory == VK_NULL_HANDLE) return;
    TaggedLock lk(ds.mem.mtx);
    auto it = ds.mem.records.find(keyOf(memory));
    if (it != ds.mem.records.end() && it->second.isLive())
        it->second.priorityBits = priorityToBits(priority);
}

void dFreeMemory(DeviceState& ds, VkDeviceMemory memory, const VkAllocationCallbacks* alloc) {
    if (memory == VK_NULL_HANDLE) return;
    if (!ds.cfg.sparse.enabled && !ds.cfg.hostPool.enabled) {
        ds.drv.FreeMemory(ds.device, memory, alloc);
        return;
    }
    ds.stats.local().memFrees.fetch_add(1, std::memory_order_relaxed);

    // Fast path for non-sparse, unreferenced frees: bypass ds.mtx and clock.poll().
    const auto [fastFreed, needUnmap] = tryFastFreeUnreferenced(ds, memory);
    if (needUnmap && ds.drv.UnmapMemory) ds.drv.UnmapMemory(ds.device, memory);
    if (fastFreed) {
        ds.drv.FreeMemory(ds.device, memory, alloc);
        return;
    }

    PendingFreeList freeOut;
    std::vector<DeferredResDestroy> resReady;
    {
        TaggedLock lk(ds.mtx);
        if (ds.cfg.sparse.enabled) {
            ds.clock.poll();
            sweepPendingReleasesLocked(ds, lk.proof());
            collectReadyResDestroysLocked(ds, lk.proof(), resReady);
        }
        TaggedLock memLk(ds.mem.mtx, lk.proof());
        auto it = ds.mem.records.find(keyOf(memory));
        const bool mapped = ds.cfg.sparse.enabled && referencedByTracker(ds, memLk.proof(), memory);
        if (it == ds.mem.records.end()) {
            if (!mapped) {
                freeOut.emplace_back(ds.vkDevice(), ds.vkDisp, vk::DeviceMemory{memory},
                                     copyVkAlloc(alloc), false);
            } else {
                MemoryRec& stored = ds.mem.records[keyOf(memory)];
                stored.handle = memory;
                stored.sparse = true;
                stored.cacheable = false;
                stored.alloc = copyVkAlloc(alloc);
                if (stored.hasCustomAlloc())
                    ds.mem.customAllocCount.fetch_add(1, std::memory_order_relaxed);
                holdLocked(ds, lk.proof(), memLk.proof(), memory, stored,
                           QuarantineKind::NonCacheable, freeOut);
            }
        } else {
            MemoryRec& rec = it->second;
            const bool poolHost =
                !rec.sparse && !mapped && canPoolHostStaging(ds, rec) && (alloc == nullptr);
            const bool poolVram =
                ds.cfg.sparse.enabled &&
                ((rec.sparse && rec.cacheable && (alloc == nullptr)) ||
                 (!rec.sparse && !mapped && canPoolNonSparse(ds, rec) && (alloc == nullptr)));
            const bool canPool = poolHost || poolVram;
            if (!canPool && !mapped) {
                const bool unmapBefore = (rec.persistentBase != nullptr || rec.hostMapped);
                rec.persistentBase = nullptr;
                if (rec.hasCustomAlloc())
                    ds.mem.customAllocCount.fetch_sub(1, std::memory_order_relaxed);
                freeOut.emplace_back(ds.vkDevice(), ds.vkDisp, vk::DeviceMemory{memory},
                                     copyVkAlloc(alloc), unmapBefore);
                ds.mem.records.erase(it);
            } else {
                if (alloc != nullptr) {
                    const bool wasCustom = rec.hasCustomAlloc();
                    rec.alloc = copyVkAlloc(alloc);
                    if (!wasCustom) ds.mem.customAllocCount.fetch_add(1, std::memory_order_relaxed);
                }
                const QuarantineKind kind = poolHost   ? QuarantineKind::HostPool
                                            : poolVram ? QuarantineKind::DevicePool
                                                       : QuarantineKind::NonCacheable;
                holdLocked(ds, lk.proof(), memLk.proof(), memory, rec, kind, freeOut);
            }
        }
    }
    resReady.clear();
    freeOut.clear();
}

void deviceWaitIdle(DeviceState& ds) {
    if (!ds.cfg.sparse.enabled) return;
    PendingFreeList freeOut;
    std::vector<DeferredResDestroy> resReady;
    TaggedLock lk(ds.mtx);
    ds.clock.allIdle();
    releaseAllPendingLocked(ds, lk.proof());
    collectReadyResDestroysLocked(ds, lk.proof(), resReady);
    TaggedLock memLk(ds.mem.mtx, lk.proof());
    collectEvictLocked(ds, lk.proof(), memLk.proof(), freeOut, EvictMode::Budget);
}

void deviceQueueWaitIdle(DeviceState& ds, ClockSlot clockSlot) {
    if (!ds.cfg.sparse.enabled) return;
    PendingFreeList freeOut;
    std::vector<DeferredResDestroy> resReady;
    TaggedLock lk(ds.mtx);
    ds.clock.queueIdle(clockSlot);
    releasePendingForQueueLocked(ds, lk.proof(), clockSlot);
    collectReadyResDestroysLocked(ds, lk.proof(), resReady);
    if (needsEvictLocked(ds, lk.proof())) {
        TaggedLock memLk(ds.mem.mtx, lk.proof());
        collectEvictLocked(ds, lk.proof(), memLk.proof(), freeOut, EvictMode::Budget);
    }
}

} // namespace vktuning
