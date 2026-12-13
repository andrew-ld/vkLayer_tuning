// vkt_resource.cpp -- sparse images and buffers, trackers, resurrection cache.
#include "vkt_device.h"

#include <algorithm>
#include <array>
#include <iterator>
#include <memory>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "vkt_constants.h"
#include "vkt_internal.h"
#include "vkt_util.h"

namespace vktuning {
namespace {

// Capture-replay handles cannot be held across destroy+recreate without failing
// with VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS.
bool identityIsObservable(const VkImageCreateInfo* ci) {
    return (ci->flags & VK_IMAGE_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT) != 0;
}

bool identityIsObservable(const VkBufferCreateInfo* ci) {
    constexpr VkBufferCreateFlags kMask = VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT |
                                          VK_BUFFER_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT;
    return (ci->flags & kMask) != 0;
}

// Per Vulkan spec, queueFamilyIndexCount/pQueueFamilyIndices are ignored unless
// sharingMode is VK_SHARING_MODE_CONCURRENT.
void copyQueueFamilies(VkSharingMode mode, std::span<const uint32_t> indices, uint32_t& storedCount,
                       std::vector<uint32_t>& out) {
    if (mode == VK_SHARING_MODE_CONCURRENT && !indices.empty())
        out.assign(indices.begin(), indices.end());
    else
        storedCount = 0;
}

ImageDesc makeImageDesc(const VkImageCreateInfo* ci) {
    ImageDesc d;
    d.ci = *ci;
    d.ci.pNext = nullptr;
    d.ci.pQueueFamilyIndices = nullptr;
    bool pNextCacheable = true;
    for (const auto* p = static_cast<const VkBaseInStructure*>(ci->pNext); p; p = p->pNext) {
        if (p->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
            const auto* fl = reinterpret_cast<const VkImageFormatListCreateInfo*>(p);
            if (fl->viewFormatCount && fl->pViewFormats) {
                d.viewFormats.assign(fl->pViewFormats, fl->pViewFormats + fl->viewFormatCount);
                std::ranges::sort(d.viewFormats);
                const auto dup = std::ranges::unique(d.viewFormats);
                d.viewFormats.erase(dup.begin(), dup.end());
            }
        } else if (p->sType == VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_CONTROL_EXT) {
            const auto* cc = reinterpret_cast<const VkImageCompressionControlEXT*>(p);
            d.hasCompressionControl = true;
            d.compressionFlags = cc->flags;
            if (cc->compressionControlPlaneCount && cc->pFixedRateFlags) {
                d.compressionFixedRateFlags.assign(
                    cc->pFixedRateFlags, cc->pFixedRateFlags + cc->compressionControlPlaneCount);
            }
        } else {
            pNextCacheable = false;
        }
    }
    // A resurrected image keeps its last layout, so only UNDEFINED is safe.
    d.cacheable = pNextCacheable && (ci->initialLayout == VK_IMAGE_LAYOUT_UNDEFINED) &&
                  !identityIsObservable(ci);
    const std::span<const uint32_t> qfSpan =
        ci->pQueueFamilyIndices ? std::span(ci->pQueueFamilyIndices, ci->queueFamilyIndexCount)
                                : std::span<const uint32_t>{};
    copyQueueFamilies(ci->sharingMode, qfSpan, d.ci.queueFamilyIndexCount, d.queueFamilies);
    // Hash explicit fields rather than struct bytes to skip padding garbage.
    const std::array<uint32_t, 15> key = {ci->flags,
                                          static_cast<uint32_t>(ci->imageType),
                                          static_cast<uint32_t>(ci->format),
                                          ci->extent.width,
                                          ci->extent.height,
                                          ci->extent.depth,
                                          ci->mipLevels,
                                          ci->arrayLayers,
                                          static_cast<uint32_t>(ci->samples),
                                          static_cast<uint32_t>(ci->tiling),
                                          ci->usage,
                                          static_cast<uint32_t>(ci->sharingMode),
                                          static_cast<uint32_t>(ci->initialLayout),
                                          d.hasCompressionControl ? 1u : 0u,
                                          d.compressionFlags};
    uint64_t h = hashBytes(kFnvHashSeed, key.data(), sizeof(key));
    if (!d.queueFamilies.empty())
        h = hashBytes(h, d.queueFamilies.data(), d.queueFamilies.size() * sizeof(uint32_t));
    if (!d.viewFormats.empty())
        h = hashBytes(h, d.viewFormats.data(), d.viewFormats.size() * sizeof(VkFormat));
    if (!d.compressionFixedRateFlags.empty()) {
        h = hashBytes(h, d.compressionFixedRateFlags.data(),
                      d.compressionFixedRateFlags.size() * sizeof(uint32_t));
    }
    d.hash = h;
    return d;
}

bool sameImage(const ImageDesc& a, const ImageDesc& b) {
    const VkImageCreateInfo& x = a.ci;
    const VkImageCreateInfo& y = b.ci;
    if (x.flags != y.flags || x.imageType != y.imageType || x.format != y.format) return false;
    if (x.extent.width != y.extent.width || x.extent.height != y.extent.height ||
        x.extent.depth != y.extent.depth) {
        return false;
    }
    if (x.mipLevels != y.mipLevels || x.arrayLayers != y.arrayLayers || x.samples != y.samples ||
        x.tiling != y.tiling || x.usage != y.usage || x.sharingMode != y.sharingMode ||
        x.initialLayout != y.initialLayout) {
        return false;
    }
    if (a.hasCompressionControl != b.hasCompressionControl ||
        a.compressionFlags != b.compressionFlags ||
        a.compressionFixedRateFlags != b.compressionFixedRateFlags) {
        return false;
    }
    return a.viewFormats == b.viewFormats && a.queueFamilies == b.queueFamilies;
}

BufferDesc makeBufferDesc(const VkBufferCreateInfo* ci) {
    BufferDesc d;
    d.ci = *ci;
    d.ci.pNext = nullptr;
    d.ci.pQueueFamilyIndices = nullptr;
    bool pNextCacheable = true;
    for (const auto* p = static_cast<const VkBaseInStructure*>(ci->pNext); p; p = p->pNext) {
        if (p->sType == VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_ALIGNMENT_ALLOCATE_INFO_VALVE) {
            d.bdaAlignment =
                reinterpret_cast<const VkBufferDeviceAddressAlignmentAllocateInfoVALVE*>(p)
                    ->alignment;
        } else {
            pNextCacheable = false;
        }
    }
    d.cacheable = pNextCacheable && !identityIsObservable(ci);
    const std::span<const uint32_t> qfSpan =
        ci->pQueueFamilyIndices ? std::span(ci->pQueueFamilyIndices, ci->queueFamilyIndexCount)
                                : std::span<const uint32_t>{};
    copyQueueFamilies(ci->sharingMode, qfSpan, d.ci.queueFamilyIndexCount, d.queueFamilies);
    const std::array<uint32_t, 6> key = {
        ci->flags, static_cast<uint32_t>(ci->size),        static_cast<uint32_t>(ci->size >> 32u),
        ci->usage, static_cast<uint32_t>(ci->sharingMode), d.bdaAlignment};
    uint64_t h = hashBytes(kFnvHashSeed, key.data(), sizeof(key));
    if (!d.queueFamilies.empty())
        h = hashBytes(h, d.queueFamilies.data(), d.queueFamilies.size() * sizeof(uint32_t));
    d.hash = h;
    return d;
}

bool sameBuffer(const BufferDesc& a, const BufferDesc& b) {
    const VkBufferCreateInfo& x = a.ci;
    const VkBufferCreateInfo& y = b.ci;
    return x.flags == y.flags && x.size == y.size && x.usage == y.usage &&
           x.sharingMode == y.sharingMode && a.bdaAlignment == b.bdaAlignment &&
           a.queueFamilies == b.queueFamilies;
}

bool cacheFifoEntryLive(const DeviceState& ds, size_t slot, uint64_t seq) VKT_REQUIRES(ds.mtx) {
    if (slot >= ds.res.cache.size()) return false;
    const CachedRes& c = ds.res.cache[slot];
    return c.seq == seq && c.live();
}

void trimCacheFifoLocked(DeviceState& ds, LockProof<DeviceLock>) VKT_REQUIRES(ds.mtx) {
    while (!ds.res.cacheFifo.empty()) {
        const auto [slot, seq] = ds.res.cacheFifo.front();
        if (cacheFifoEntryLive(ds, slot, seq)) break;
        ds.res.cacheFifo.pop_front();
    }
    const size_t limit = static_cast<size_t>(ds.cfg.sparse.resourceCacheMax) * 2 + 64;
    if (ds.res.cacheFifo.size() <= limit) return;
    std::deque<std::pair<size_t, uint64_t>> live;
    std::ranges::copy_if(ds.res.cacheFifo, std::back_inserter(live),
                         [&ds](const auto& entry) VKT_REQUIRES(ds.mtx) {
                             return cacheFifoEntryLive(ds, entry.first, entry.second);
                         });
    ds.res.cacheFifo.swap(live);
}

// Retires an unmapped resource into the cache with FIFO eviction capped at resourceCacheMax.
bool cacheRetireLocked(DeviceState& ds, LockProof<DeviceLock> devProof, CachedRes& e,
                       std::vector<CachedRes>& evicted) VKT_REQUIRES(ds.mtx) {
    if (ds.cfg.sparse.resourceCacheMax == 0) return false;

    auto& rc = ds.res;
    const size_t live = rc.cache.size() - rc.cacheFree.size();
    if (live >= ds.cfg.sparse.resourceCacheMax) {
        size_t victim = rc.cache.size();
        while (!rc.cacheFifo.empty()) {
            const auto [slot, seq] = rc.cacheFifo.front();
            rc.cacheFifo.pop_front();
            if (!cacheFifoEntryLive(ds, slot, seq)) continue;
            victim = slot;
            break;
        }
        if (victim == rc.cache.size()) return false;

        CachedRes& c = rc.cache[victim];
        const uint64_t hash = c.hash();
        auto range = rc.cacheIndex.equal_range(hash);
        for (auto it = range.first; it != range.second; ++it) {
            if (it->second != victim) continue;
            rc.cacheIndex.erase(it);
            break;
        }
        evicted.push_back(std::move(c));
        c = CachedRes{};
        rc.cacheFree.push_back(victim);
    }

    trimCacheFifoLocked(ds, devProof);
    e.seq = ++rc.nextCacheSeq;
    size_t slot;
    if (!rc.cacheFree.empty()) {
        slot = rc.cacheFree.back();
        rc.cacheFree.pop_back();
        rc.cache[slot] = std::move(e);
    } else {
        slot = rc.cache.size();
        rc.cache.push_back(std::move(e));
    }
    const CachedRes& stored = rc.cache[slot];
    rc.cacheIndex.emplace(stored.hash(), slot);
    rc.cacheFifo.emplace_back(slot, stored.seq);
    ds.stats.resDestroyDeferred++;
    const uint64_t liveAfter = rc.cache.size() - rc.cacheFree.size();
    ds.stats.resCached.store(liveAfter, std::memory_order_relaxed);
    updateAtomicMax(ds.stats.resCachedPeak, liveAfter);
    return true;
}

template <typename CachedT, VkHandle HandleT, typename DescMapT,
          std::predicate<const CachedT&> MatchFn>
[[nodiscard]] std::optional<HandleT> tryResurrectCached(DeviceState& ds, uint64_t hash,
                                                        DescMapT ResourceCacheState::* descMember,
                                                        MatchFn&& match) {
    TaggedLock lk(ds.mtx);
    auto& rc = ds.res;
    auto& descMap = rc.*descMember;
    auto range = rc.cacheIndex.equal_range(hash);
    for (auto it = range.first; it != range.second; ++it) {
        CachedRes& c = rc.cache[it->second];
        auto* entry = std::get_if<CachedT>(&c.payload);
        if (!entry || !entry->handle || !match(*entry)) continue;
        const size_t slot = it->second;
        const auto hit = static_cast<HandleT>(entry->handle.release());
        descMap[keyOf(hit)] = std::move(entry->desc);
        ds.stats.resCreates++;
        ds.stats.resCacheHits++;
        c = CachedRes{};
        rc.cacheIndex.erase(it);
        rc.cacheFree.push_back(slot);
        ds.stats.resCached.store(rc.cache.size() - rc.cacheFree.size(), std::memory_order_relaxed);
        return hit;
    }
    return std::nullopt;
}

void queryImageSparseLayout(DeviceState& ds, VkImage image, ImageDesc& desc) {
    if (ds.drv.GetImageMemoryRequirements) {
        VkMemoryRequirements memReq{};
        ds.drv.GetImageMemoryRequirements(ds.device, image, &memReq);
        if (memReq.alignment != 0) desc.tileByteSize = memReq.alignment;
    }
    uint32_t count = 0;
    ds.drv.GetImageSparseMemoryRequirements(ds.device, image, &count, nullptr);
    if (count == 0) return;

    constexpr uint32_t kStackReqs = 4;
    std::array<VkSparseImageMemoryRequirements, kStackReqs> stackReqs{};
    std::vector<VkSparseImageMemoryRequirements> heapReqs;
    VkSparseImageMemoryRequirements* reqs = stackReqs.data();
    if (count > kStackReqs) {
        heapReqs.resize(count);
        reqs = heapReqs.data();
    }
    ds.drv.GetImageSparseMemoryRequirements(ds.device, image, &count, reqs);
    uint32_t aspectEntries = 0;
    auto nonMetadata =
        std::span(reqs, count) | std::views::filter([](const VkSparseImageMemoryRequirements& req) {
            return (req.formatProperties.aspectMask & VK_IMAGE_ASPECT_METADATA_BIT) == 0;
        });
    for (const auto& req : nonMetadata) {
        aspectEntries++;
        if (aspectEntries == 1) {
            desc.gran = req.formatProperties.imageGranularity;
            desc.aspectMask = req.formatProperties.aspectMask;
        }
    }
    desc.trackable =
        (aspectEntries == 1) && desc.gran.width > 0 && desc.gran.height > 0 && desc.gran.depth > 0;
}

template <typename KeyT>
Tracker* publishTrackerLocked(DeviceState& ds, LockProof<DeviceLock> devProof, KeyT handleKey,
                              std::unique_ptr<Tracker> t) VKT_REQUIRES(ds.mtx) {
    Tracker* raw = t.get();
    {
        TaggedLock tlk(ds.sparse.trackerMtx, devProof);
        if constexpr (std::same_as<KeyT, ImageKey>)
            ds.sparse.imageTrackers[handleKey] = std::move(t);
        else
            ds.sparse.bufferTrackers[handleKey] = std::move(t);
    }
    ds.sparse.trackerById[raw->id] = raw;
    return raw;
}

template <typename KeyT>
bool dropTrackerImpl(DeviceState& ds, LockProof<DeviceLock> devProof, KeyT key)
    VKT_REQUIRES(ds.mtx) {
    std::unique_ptr<Tracker> owned;
    {
        TaggedLock tlk(ds.sparse.trackerMtx, devProof);
        auto takeFrom = [&](auto& map) {
            auto it = map.find(key);
            if (it == map.end()) return;
            owned = std::move(it->second);
            map.erase(it);
        };
        if constexpr (std::same_as<KeyT, ImageKey>)
            takeFrom(ds.sparse.imageTrackers);
        else
            takeFrom(ds.sparse.bufferTrackers);
        if (!owned) return false;
    }
    const TrackerId id = owned->id;
    ds.sparse.trackerById.erase(id);
    bool mapped = false;
    VkDeviceSize trackerRetained = 0;
    {
        TaggedLock rlk(owned->mtx, devProof);
        mapped = owned->hasLivePages();
        trackerRetained = owned->retainedBytes;
        owned->releaseMemRefs();
    }
    owned.reset();

    if (trackerRetained == 0) return mapped;

    ds.sparse.retainedBytes = subSat(ds.sparse.retainedBytes, trackerRetained);
    ds.sparse.retainedBytesAtomic.store(ds.sparse.retainedBytes, std::memory_order_relaxed);
    compactVector(ds.sparse.retained, [id](const RetainedRange& r) { return r.trackerId != id; });
    return mapped;
}

template <typename CachedT, VkHandle HandleT, typename DescMapT, typename BusyMapT>
[[nodiscard]] bool
destroyResourceLocked(DeviceState& ds, HandleT handle, const VkAllocationCallbacks* alloc,
                      DescMapT ResourceCacheState::* descMember, const BusyMapT& busyMap,
                      std::vector<CachedRes>& evicted, std::vector<DeferredResDestroy>& resReady) {
    TaggedLock lk(ds.mtx);
    sweepPendingReleasesLocked(ds, lk.proof());
    collectReadyResDestroysLocked(ds, lk.proof(), resReady);

    const auto key = keyOf(handle);
    bool found = false;
    bool mapped = false;
    typename DescMapT::mapped_type desc{};
    auto& descMap = ds.res.*descMember;
    auto it = descMap.find(key);
    if (it != descMap.end()) {
        found = true;
        ds.stats.resDestroys++;
        desc = std::move(it->second);
        descMap.erase(it);
        mapped = dropTracker(ds, lk.proof(), key);
    }

    if (busyMap.contains(key)) {
        // An in-flight releaseRetained bind still references this resource.
        using VkHppHandleT =
            std::conditional_t<std::same_as<HandleT, VkImage>, vk::Image, vk::Buffer>;
        ds.res.deferredDestroys.emplace_back(AllocOwnedHandle<VkHppHandleT>{
            ds.vkDevice(), ds.vkDisp, VkHppHandleT{handle}, copyVkAlloc(alloc)});
        ds.deferredDestroyCount.store(static_cast<uint32_t>(ds.res.deferredDestroys.size()),
                                      std::memory_order_relaxed);
        return false;
    }

    if (found && !mapped && alloc == nullptr && ds.cfg.sparse.resourceCache &&
        ds.cfg.sparse.resourceCacheMax > 0 && desc.cacheable) {
        using VkHppHandleT =
            std::conditional_t<std::same_as<HandleT, VkImage>, vk::Image, vk::Buffer>;
        CachedRes e;
        e.payload.template emplace<CachedT>(
            CachedT{adoptOwned(ds.vkDevice(), ds.vkDisp, VkHppHandleT{handle}), std::move(desc)});
        if (cacheRetireLocked(ds, lk.proof(), e, evicted)) return false;
        std::get<CachedT>(e.payload).handle.release();
    }
    return true;
}

} // namespace

void collectReadyResDestroysLocked(DeviceState& ds, LockProof<DeviceLock>,
                                   std::vector<DeferredResDestroy>& out) {
    auto& deferred = ds.res.deferredDestroys;
    if (deferred.empty()) return;
    size_t kept = 0;
    for (size_t i = 0; i < deferred.size(); ++i) {
        const bool busy = std::visit(
            [&](const auto& owned) {
                using T = std::decay_t<decltype(owned)>;
                if constexpr (std::same_as<T, AllocOwnedImage>)
                    return ds.sparse.releaseBusyImages.contains(keyOf(owned.get()));
                else
                    return ds.sparse.releaseBusyBuffers.contains(keyOf(owned.get()));
            },
            deferred[i]);
        if (busy) {
            if (kept != i) deferred[kept] = std::move(deferred[i]);
            ++kept;
        } else {
            out.push_back(std::move(deferred[i]));
        }
    }
    deferred.resize(kept);
    ds.deferredDestroyCount.store(static_cast<uint32_t>(deferred.size()),
                                  std::memory_order_relaxed);
}

Tracker* bufferTracker(DeviceState& ds, LockProof<DeviceLock> devProof, VkBuffer buffer) {
    const BufferKey key = keyOf(buffer);
    {
        TaggedSharedLock tlk(ds.sparse.trackerMtx, devProof);
        auto it = ds.sparse.bufferTrackers.find(key);
        if (it != ds.sparse.bufferTrackers.end()) return it->second.get();
    }
    auto dit = ds.res.buffers.find(key);
    if (dit == ds.res.buffers.end()) {
        ds.stats.resTrackerMissing++;
        return nullptr;
    }
    auto t = std::make_unique<Tracker>();
    t->id = TrackerId{++ds.sparse.nextTrackerId};
    t->deferUnbind = ds.cfg.sparse.deferUnbind;
    t->setSink(&ds);
    const VkDeviceSize trackSize = dit->second.memSize ? dit->second.memSize : dit->second.ci.size;
    t->initBuffer(buffer, trackSize, dit->second.alignment);
    return publishTrackerLocked(ds, devProof, key, std::move(t));
}

Tracker* imageTracker(DeviceState& ds, LockProof<DeviceLock> devProof, VkImage image) {
    const ImageKey key = keyOf(image);
    {
        TaggedSharedLock tlk(ds.sparse.trackerMtx, devProof);
        auto it = ds.sparse.imageTrackers.find(key);
        if (it != ds.sparse.imageTrackers.end()) return it->second.get();
    }
    auto dit = ds.res.images.find(key);
    if (dit == ds.res.images.end()) {
        ds.stats.resTrackerMissing++;
        return nullptr;
    }
    const ImageDesc& d = dit->second;
    auto t = std::make_unique<Tracker>();
    t->id = TrackerId{++ds.sparse.nextTrackerId};
    t->deferUnbind = ds.cfg.sparse.deferUnbind;
    t->setSink(&ds);
    t->initImage(image, d.ci.extent, d.ci.mipLevels, d.ci.arrayLayers, d.gran, d.aspectMask,
                 d.trackable, d.tileByteSize);
    return publishTrackerLocked(ds, devProof, key, std::move(t));
}

// Returns true while the resource still maps memory; such handles are destroyed
// outright instead of cached with stale driver bindings.
bool dropTracker(DeviceState& ds, LockProof<DeviceLock> devProof, ImageKey key) {
    return dropTrackerImpl(ds, devProof, key);
}

bool dropTracker(DeviceState& ds, LockProof<DeviceLock> devProof, BufferKey key) {
    return dropTrackerImpl(ds, devProof, key);
}

VkResult dCreateImage(DeviceState& ds, const VkImageCreateInfo* ci,
                      const VkAllocationCallbacks* alloc, VkImage* out) {
    constexpr VkImageCreateFlags kSparseMask =
        vkFlags(VK_IMAGE_CREATE_SPARSE_BINDING_BIT, VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT,
                VK_IMAGE_CREATE_SPARSE_ALIASED_BIT);
    if (!ds.cfg.sparse.enabled || !ci || (ci->flags & kSparseMask) == 0)
        return ds.drv.CreateImage(ds.device, ci, alloc, out);

    ImageDesc desc = makeImageDesc(ci);
    if (ds.cfg.sparse.resourceCache && desc.cacheable && alloc == nullptr) {
        if (const auto hit = tryResurrectCached<CachedImage, VkImage>(
                ds, desc.hash, &ResourceCacheState::images,
                [&](const CachedImage& c) { return sameImage(c.desc, desc); })) {
            *out = *hit;
            return VK_SUCCESS;
        }
    }

    const VkResult r = ds.drv.CreateImage(ds.device, ci, alloc, out);
    if (r != VK_SUCCESS) return r;

    // Only single-aspect resident images are tile-tracked; others stay identity-only.
    if (ci->flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT) queryImageSparseLayout(ds, *out, desc);

    TaggedLock lk(ds.mtx);
    ds.res.images[keyOf(*out)] = std::move(desc);
    ds.stats.resCreates++;
    return r;
}

void dDestroyImage(DeviceState& ds, VkImage image, const VkAllocationCallbacks* alloc) {
    if (image == VK_NULL_HANDLE) return;
    if (!ds.cfg.sparse.enabled) {
        ds.drv.DestroyImage(ds.device, image, alloc);
        return;
    }
    std::vector<CachedRes> evicted;
    std::vector<DeferredResDestroy> resReady;
    const bool destroyNow =
        destroyResourceLocked<CachedImage>(ds, image, alloc, &ResourceCacheState::images,
                                           ds.sparse.releaseBusyImages, evicted, resReady);
    resReady.clear();
    evicted.clear();
    if (destroyNow) ds.drv.DestroyImage(ds.device, image, alloc);
}

VkResult dCreateBuffer(DeviceState& ds, const VkBufferCreateInfo* ci,
                       const VkAllocationCallbacks* alloc, VkBuffer* out) {
    constexpr VkBufferCreateFlags kSparseMask =
        vkFlags(VK_BUFFER_CREATE_SPARSE_BINDING_BIT, VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT,
                VK_BUFFER_CREATE_SPARSE_ALIASED_BIT);
    if (!ds.cfg.sparse.enabled || !ci || (ci->flags & kSparseMask) == 0)
        return ds.drv.CreateBuffer(ds.device, ci, alloc, out);

    BufferDesc desc = makeBufferDesc(ci);
    if (ds.cfg.sparse.resourceCache && desc.cacheable && alloc == nullptr) {
        if (const auto hit = tryResurrectCached<CachedBuffer, VkBuffer>(
                ds, desc.hash, &ResourceCacheState::buffers,
                [&](const CachedBuffer& c) { return sameBuffer(c.desc, desc); })) {
            *out = *hit;
            return VK_SUCCESS;
        }
    }

    const VkResult r = ds.drv.CreateBuffer(ds.device, ci, alloc, out);
    if (r != VK_SUCCESS) return r;

    desc.memSize = ci->size;
    if (ds.drv.GetBufferMemoryRequirements) {
        VkMemoryRequirements req{};
        ds.drv.GetBufferMemoryRequirements(ds.device, *out, &req);
        if (req.alignment != 0) desc.alignment = req.alignment;
        if (req.size > desc.memSize) desc.memSize = req.size;
    }

    TaggedLock lk(ds.mtx);
    ds.res.buffers[keyOf(*out)] = std::move(desc);
    ds.stats.resCreates++;
    return r;
}

void dDestroyBuffer(DeviceState& ds, VkBuffer buffer, const VkAllocationCallbacks* alloc) {
    if (buffer == VK_NULL_HANDLE) return;
    if (!ds.cfg.sparse.enabled) {
        ds.drv.DestroyBuffer(ds.device, buffer, alloc);
        return;
    }
    std::vector<CachedRes> evicted;
    std::vector<DeferredResDestroy> resReady;
    const bool destroyNow =
        destroyResourceLocked<CachedBuffer>(ds, buffer, alloc, &ResourceCacheState::buffers,
                                            ds.sparse.releaseBusyBuffers, evicted, resReady);
    resReady.clear();
    evicted.clear();
    if (destroyNow) ds.drv.DestroyBuffer(ds.device, buffer, alloc);
}

} // namespace vktuning
