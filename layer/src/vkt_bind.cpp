// vkt_bind.cpp -- vkQueueBindSparse: filtering, deferred unbinds, fence-gated release.
#include "vkt_device.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <ranges>
#include <span>
#include <vector>

#include "vkt_constants.h"
#include "vkt_internal.h"
#include "vkt_util.h"

namespace vktuning {
namespace {

template <VkHandle HandleT> struct BindGroup {
    HandleT handle = VK_NULL_HANDLE;
    uint32_t first = 0;
    uint32_t count = 0;
};

struct TouchedTracker {
    TrackerId trackerId{};
    VkDeviceSize prevRetained = 0;
};

struct Scratch {
    std::vector<VkBindSparseInfo> infos;
    std::vector<VkSparseBufferMemoryBindInfo> bufferInfos;
    std::vector<VkSparseMemoryBind> bufferBinds;
    std::vector<VkSparseImageMemoryBindInfo> imageInfos;
    std::vector<VkSparseImageMemoryBind> imageBinds;
    std::vector<VkSparseImageOpaqueMemoryBindInfo> opaqueInfos;
    std::vector<VkSparseMemoryBind> opaqueBinds;
    std::vector<Tracker*> bufTrackers;
    std::vector<Tracker*> imgTrackers;
    std::vector<Tracker*> opaqueTrackers;
    std::vector<RetainEvent> retains;
    std::vector<TouchedTracker> touchedTrackers;
    TimelineSignalScratch tlScratch;
    TrackerId lastTouchedId{};
    int64_t retainedDelta = 0;
    uint64_t filtered = 0;

    void clear() {
        infos.clear();
        bufferInfos.clear();
        bufferBinds.clear();
        imageInfos.clear();
        imageBinds.clear();
        opaqueInfos.clear();
        opaqueBinds.clear();
        bufTrackers.clear();
        imgTrackers.clear();
        opaqueTrackers.clear();
        retains.clear();
        touchedTrackers.clear();
        tlScratch.clear();
        lastTouchedId = {};
        retainedDelta = 0;
        filtered = 0;
    }
};

Scratch& tls() {
    static thread_local Scratch s;
    return s;
}

struct PendingBufUnbind {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
};

struct PendingImgUnbind {
    VkImage image = VK_NULL_HANDLE;
    VkExtent3D gran{1, 1, 1};
    uint32_t aspect = 0;
    uint32_t mip = 0;
    uint32_t layer = 0;
    VkOffset3D off{};
    VkExtent3D ext{};
};

struct ReleaseScratch {
    std::vector<PendingBufUnbind> rawBufUnbinds;
    std::vector<PendingImgUnbind> rawImgUnbinds;
    std::vector<VkSparseMemoryBind> bufferBinds;
    std::vector<VkSparseImageMemoryBind> imageBinds;
    std::vector<BindGroup<VkBuffer>> bufferGroups;
    std::vector<BindGroup<VkImage>> imageGroups;
    std::vector<VkSparseBufferMemoryBindInfo> bufferInfos;
    std::vector<VkSparseImageMemoryBindInfo> imageInfos;
    std::vector<MemoryKey> memKeys;
    std::vector<BufferKey> bufferKeys;
    std::vector<ImageKey> imageKeys;
    std::vector<TrackerId> trackerIds;
    SmallKeySet<MemoryKey> seenMems;
    SmallKeySet<BufferKey> seenBufs;
    SmallKeySet<ImageKey> seenImgs;
    SmallKeySet<TrackerId> seenTrackers;

    void clear() {
        rawBufUnbinds.clear();
        rawImgUnbinds.clear();
        bufferBinds.clear();
        imageBinds.clear();
        bufferGroups.clear();
        imageGroups.clear();
        bufferInfos.clear();
        imageInfos.clear();
        memKeys.clear();
        bufferKeys.clear();
        imageKeys.clear();
        trackerIds.clear();
        seenMems.clear();
        seenBufs.clear();
        seenImgs.clear();
        seenTrackers.clear();
    }
};

ReleaseScratch& releaseTls() {
    static thread_local ReleaseScratch r;
    return r;
}

template <typename KeyT>
void addBusyHandlesLocked(HandleMap<KeyT, uint32_t>& map, const std::vector<KeyT>& keys) {
    for (KeyT k : keys)
        map[k]++;
}

template <typename KeyT>
void subBusyHandlesLocked(HandleMap<KeyT, uint32_t>& map, const std::vector<KeyT>& keys) {
    for (KeyT k : keys) {
        auto it = map.find(k);
        if (it != map.end() && --it->second == 0) map.erase(it);
    }
}

void syncReleaseBusyCountLocked(DeviceState& ds, LockProof<DeviceLock>, uint32_t extra = 0) {
    const auto busy = static_cast<uint32_t>(ds.sparse.releaseBusyBuffers.size() +
                                            ds.sparse.releaseBusyImages.size()) +
                      ds.sparse.activeReleaseSubmits + extra;
    ds.sparse.releaseBusyCount.store(busy, std::memory_order_release);
}

void recyclePendingReleaseLocked(DeviceState& ds, LockProof<DeviceLock>, PendingRelease& pr) {
    if (ds.sparse.freePendingReleases.size() >= kMaxFreePendingReleases) return;
    pr.fence.reset();
    pr.queueSlot.reset();
    pr.stamp = 0;
    pr.fenceSignaled = false;
    pr.memKeys.clear();
    pr.bufferKeys.clear();
    pr.imageKeys.clear();
    pr.trackerIds.clear();
    ds.sparse.freePendingReleases.push_back(std::move(pr));
}

bool adjacentSpan(int32_t offA, uint32_t extA, int32_t offB) {
    return static_cast<int64_t>(offA) + extA == offB;
}

int64_t retainedDiff(VkDeviceSize after, VkDeviceSize before) {
    return static_cast<int64_t>(after) - static_cast<int64_t>(before);
}

uint64_t imageBindTileBytes(const VkSparseImageMemoryBind& b, VkExtent3D gran,
                            VkDeviceSize tileBytes) {
    return divCeilU64(b.extent.width, gran.width) * divCeilU64(b.extent.height, gran.height) *
           divCeilU64(b.extent.depth, gran.depth) * tileBytes;
}

bool canCoalesceImageTracker(const Tracker* t) {
    return t && t->trackingEnabled && t->gran.width > 0 && t->gran.height > 0 && t->gran.depth > 0;
}

bool tryMergeMemoryBind(VkSparseMemoryBind& prev, const VkSparseMemoryBind& cur,
                        bool allowMetadata) {
    if (prev.memory != cur.memory || prev.flags != cur.flags) return false;
    if (!allowMetadata && (prev.flags & VK_SPARSE_MEMORY_BIND_METADATA_BIT) != 0) return false;
    if (prev.size == 0 || cur.size == 0) return false;
    if (prev.resourceOffset + prev.size != cur.resourceOffset) return false;
    if (prev.memory != VK_NULL_HANDLE && prev.memoryOffset + prev.size != cur.memoryOffset)
        return false;
    prev.size += cur.size;
    return true;
}

bool sameImageBindHeader(const VkSparseImageMemoryBind& prev, const VkSparseImageMemoryBind& cur) {
    return prev.memory == cur.memory && prev.flags == cur.flags &&
           prev.subresource.aspectMask == cur.subresource.aspectMask &&
           prev.subresource.mipLevel == cur.subresource.mipLevel &&
           prev.subresource.arrayLayer == cur.subresource.arrayLayer && prev.offset.x >= 0 &&
           prev.offset.y >= 0 && prev.offset.z >= 0 && cur.offset.x >= 0 && cur.offset.y >= 0 &&
           cur.offset.z >= 0 && prev.extent.width > 0 && prev.extent.height > 0 &&
           prev.extent.depth > 0 && cur.extent.width > 0 && cur.extent.height > 0 &&
           cur.extent.depth > 0;
}

bool contiguousImageMem(const VkSparseImageMemoryBind& prev, const VkSparseImageMemoryBind& cur,
                        VkExtent3D gran, VkDeviceSize tileBytes) {
    return prev.memory == VK_NULL_HANDLE ||
           prev.memoryOffset + imageBindTileBytes(prev, gran, tileBytes) == cur.memoryOffset;
}

bool tryMergeImageX(VkSparseImageMemoryBind& prev, const VkSparseImageMemoryBind& cur,
                    VkExtent3D gran, VkDeviceSize tileBytes) {
    if (!sameImageBindHeader(prev, cur)) return false;
    if (prev.offset.y != cur.offset.y || prev.offset.z != cur.offset.z ||
        prev.extent.height != cur.extent.height || prev.extent.depth != cur.extent.depth)
        return false;
    if ((static_cast<uint32_t>(prev.offset.x) % gran.width) != 0 ||
        (prev.extent.width % gran.width) != 0)
        return false;
    if (!adjacentSpan(prev.offset.x, prev.extent.width, cur.offset.x)) return false;
    if (prev.memory != VK_NULL_HANDLE &&
        (prev.extent.height > gran.height || prev.extent.depth > gran.depth))
        return false; // row-major memoryOffset along X requires a 1-tile-tall/deep strip
    if (!contiguousImageMem(prev, cur, gran, tileBytes)) return false;
    prev.extent.width += cur.extent.width;
    return true;
}

bool tryMergeImageY(VkSparseImageMemoryBind& prev, const VkSparseImageMemoryBind& cur,
                    VkExtent3D gran, VkDeviceSize tileBytes) {
    if (!sameImageBindHeader(prev, cur)) return false;
    if (prev.offset.x != cur.offset.x || prev.offset.z != cur.offset.z ||
        prev.extent.width != cur.extent.width || prev.extent.depth != cur.extent.depth)
        return false;
    if ((static_cast<uint32_t>(prev.offset.y) % gran.height) != 0 ||
        (prev.extent.height % gran.height) != 0)
        return false;
    if (!adjacentSpan(prev.offset.y, prev.extent.height, cur.offset.y)) return false;
    if (prev.memory != VK_NULL_HANDLE && prev.extent.depth > gran.depth)
        return false; // row-major memoryOffset along Y requires a 1-tile-deep slice
    if (!contiguousImageMem(prev, cur, gran, tileBytes)) return false;
    prev.extent.height += cur.extent.height;
    return true;
}

bool tryMergeImageZ(VkSparseImageMemoryBind& prev, const VkSparseImageMemoryBind& cur,
                    VkExtent3D gran, VkDeviceSize tileBytes) {
    if (!sameImageBindHeader(prev, cur)) return false;
    if (prev.offset.x != cur.offset.x || prev.offset.y != cur.offset.y ||
        prev.extent.width != cur.extent.width || prev.extent.height != cur.extent.height)
        return false;
    if ((static_cast<uint32_t>(prev.offset.z) % gran.depth) != 0 ||
        (prev.extent.depth % gran.depth) != 0)
        return false;
    if (!adjacentSpan(prev.offset.z, prev.extent.depth, cur.offset.z)) return false;
    if (!contiguousImageMem(prev, cur, gran, tileBytes)) return false;
    prev.extent.depth += cur.extent.depth;
    return true;
}

// Collapses consecutive Y-adjacent rows into 2D rects and Z-adjacent rects into 3D boxes in place.
uint64_t coalesceImageSliceYZ(std::vector<VkSparseImageMemoryBind>& binds, size_t start,
                              VkExtent3D gran, VkDeviceSize tileBytes) {
    uint64_t merged = compactAdjacent(binds, start, [&](auto& prev, const auto& cur) {
        return tryMergeImageY(prev, cur, gran, tileBytes);
    });
    merged += compactAdjacent(binds, start, [&](auto& prev, const auto& cur) {
        return tryMergeImageZ(prev, cur, gran, tileBytes);
    });
    return merged;
}

int cmpImgSubres(const PendingImgUnbind& a, const PendingImgUnbind& b) {
    const ImageKey ka = keyOf(a.image), kb = keyOf(b.image);
    if (ka != kb) return ka < kb ? -1 : 1;
    if (a.aspect != b.aspect) return a.aspect < b.aspect ? -1 : 1;
    if (a.mip != b.mip) return a.mip < b.mip ? -1 : 1;
    if (a.layer != b.layer) return a.layer < b.layer ? -1 : 1;
    return 0;
}

bool sameImgSubres(const PendingImgUnbind& a, const PendingImgUnbind& b) {
    return a.image == b.image && a.aspect == b.aspect && a.mip == b.mip && a.layer == b.layer;
}

void coalesceReleaseBuffers(ReleaseScratch& out) {
    if (out.rawBufUnbinds.empty()) return;
    std::ranges::sort(out.rawBufUnbinds, [](const PendingBufUnbind& a, const PendingBufUnbind& b) {
        const BufferKey ka = keyOf(a.buffer);
        const BufferKey kb = keyOf(b.buffer);
        if (ka != kb) return ka < kb;
        if (a.offset != b.offset) return a.offset < b.offset;
        return a.size < b.size;
    });
    out.bufferBinds.reserve(out.rawBufUnbinds.size());
    for (const PendingBufUnbind& u : out.rawBufUnbinds) {
        if (!out.bufferGroups.empty() && out.bufferGroups.back().handle == u.buffer) {
            VkSparseMemoryBind& prev = out.bufferBinds.back();
            if (u.offset <= prev.resourceOffset + prev.size) {
                const VkDeviceSize end =
                    std::max(prev.resourceOffset + prev.size, u.offset + u.size);
                prev.size = end - prev.resourceOffset;
                continue;
            }
        } else {
            out.bufferGroups.push_back(
                BindGroup<VkBuffer>{u.buffer, static_cast<uint32_t>(out.bufferBinds.size()), 0});
        }
        VkSparseMemoryBind b{};
        b.resourceOffset = u.offset;
        b.size = u.size;
        b.memory = VK_NULL_HANDLE;
        out.bufferBinds.push_back(b);
        out.bufferGroups.back().count++;
    }
}

void coalesceReleaseImages(ReleaseScratch& out) {
    auto& raw = out.rawImgUnbinds;
    if (raw.empty()) return;

    auto mergePass = [&](auto sortCmp, auto tryMerge) {
        std::ranges::sort(raw, sortCmp);
        compactAdjacent(raw, 0, [&](PendingImgUnbind& p, const PendingImgUnbind& c) {
            return sameImgSubres(p, c) && tryMerge(p, c);
        });
    };

    // Pass 1: merge horizontally along X.
    mergePass(
        [](const PendingImgUnbind& a, const PendingImgUnbind& b) {
            if (const int c = cmpImgSubres(a, b); c != 0) return c < 0;
            if (a.off.z != b.off.z) return a.off.z < b.off.z;
            if (a.off.y != b.off.y) return a.off.y < b.off.y;
            return a.off.x < b.off.x;
        },
        [](PendingImgUnbind& p, const PendingImgUnbind& c) {
            if (p.off.z != c.off.z || p.off.y != c.off.y || p.ext.height != c.ext.height ||
                p.ext.depth != c.ext.depth || (p.ext.width % p.gran.width) != 0 ||
                !adjacentSpan(p.off.x, p.ext.width, c.off.x))
                return false;
            p.ext.width += c.ext.width;
            return true;
        });

    // Pass 2: merge vertically along Y into 2D unmaps.
    if (raw.size() >= 2) {
        mergePass(
            [](const PendingImgUnbind& a, const PendingImgUnbind& b) {
                if (const int c = cmpImgSubres(a, b); c != 0) return c < 0;
                if (a.off.z != b.off.z) return a.off.z < b.off.z;
                if (a.off.x != b.off.x) return a.off.x < b.off.x;
                if (a.ext.width != b.ext.width) return a.ext.width < b.ext.width;
                return a.off.y < b.off.y;
            },
            [](PendingImgUnbind& p, const PendingImgUnbind& c) {
                if (p.off.z != c.off.z || p.off.x != c.off.x || p.ext.width != c.ext.width ||
                    p.ext.depth != c.ext.depth || (p.ext.height % p.gran.height) != 0 ||
                    !adjacentSpan(p.off.y, p.ext.height, c.off.y))
                    return false;
                p.ext.height += c.ext.height;
                return true;
            });
    }

    // Pass 3: merge 3D slices along Z when any slice has z > 0.
    const bool has3d =
        std::ranges::any_of(raw, [](const PendingImgUnbind& u) { return u.off.z != 0; });
    if (has3d && raw.size() >= 2) {
        mergePass(
            [](const PendingImgUnbind& a, const PendingImgUnbind& b) {
                if (const int c = cmpImgSubres(a, b); c != 0) return c < 0;
                if (a.off.x != b.off.x) return a.off.x < b.off.x;
                if (a.ext.width != b.ext.width) return a.ext.width < b.ext.width;
                if (a.off.y != b.off.y) return a.off.y < b.off.y;
                if (a.ext.height != b.ext.height) return a.ext.height < b.ext.height;
                return a.off.z < b.off.z;
            },
            [](PendingImgUnbind& p, const PendingImgUnbind& c) {
                if (p.off.x != c.off.x || p.ext.width != c.ext.width || p.off.y != c.off.y ||
                    p.ext.height != c.ext.height || (p.ext.depth % p.gran.depth) != 0 ||
                    !adjacentSpan(p.off.z, p.ext.depth, c.off.z))
                    return false;
                p.ext.depth += c.ext.depth;
                return true;
            });
    }

    out.imageBinds.reserve(raw.size());
    for (const PendingImgUnbind& u : raw) {
        VkSparseImageMemoryBind b{};
        b.subresource.aspectMask = u.aspect;
        b.subresource.mipLevel = u.mip;
        b.subresource.arrayLayer = u.layer;
        b.offset = u.off;
        b.extent = u.ext;
        b.memory = VK_NULL_HANDLE;
        if (out.imageGroups.empty() || out.imageGroups.back().handle != u.image) {
            out.imageGroups.push_back(
                BindGroup<VkImage>{u.image, static_cast<uint32_t>(out.imageBinds.size()), 0});
        }
        out.imageBinds.push_back(b);
        out.imageGroups.back().count++;
    }
}

OwnedFence acquireReleaseFenceLocked(DeviceState& ds, LockProof<DeviceLock>) {
    if (!ds.sparse.freeReleaseFences.empty()) {
        OwnedFence& f = ds.sparse.freeReleaseFences.back();
        if (ds.vkDevice().resetFences(*f, ds.vkDisp) != vk::Result::eSuccess) return {};
        OwnedFence out = std::move(f);
        ds.sparse.freeReleaseFences.pop_back();
        return out;
    }
    auto res = ds.vkDevice().createFenceUnique(vk::FenceCreateInfo{}, nullptr, ds.vkDisp);
    return (res.result == vk::Result::eSuccess) ? std::move(res.value) : OwnedFence{};
}

bool rangeHasLiveMatch(const Tracker& t, LockProof<TrackerLock>, const BindRecord& expected,
                       uint32_t firstPage, uint32_t pageCount) {
    const uint32_t end = firstPage + pageCount;
    for (uint32_t p = firstPage; p < end; ++p) {
        if (t.matches(expected, p)) return true;
    }
    return false;
}

// Removes dead entries from ds.sparse.retained while another tile keeps retainedBytes > 0.
void compactRetainedLocked(DeviceState& ds, LockProof<DeviceLock> devProof) {
    ds.stats.sparseCompactions.fetch_add(1, std::memory_order_relaxed);
    compactVector(ds.sparse.retained, [&ds, devProof](const RetainedRange& r) {
        auto tit = ds.sparse.trackerById.find(r.trackerId);
        if (tit == ds.sparse.trackerById.end()) return false;
        Tracker& t = *tit->second;
        TaggedLock tlk(t.mtx, devProof);
        return rangeHasLiveMatch(t, tlk.proof(), r.expected, r.firstPage, r.pageCount);
    });
}

// Estimates GPU-safe live retained bytes up to minBatch.
VkDeviceSize safeRetainedBytesUpToLocked(const DeviceState& ds, LockProof<DeviceLock>,
                                         uint64_t safeBefore, VkDeviceSize minBatch) {
    VkDeviceSize est = 0;
    for (const RetainedRange& r : ds.sparse.retained) {
        if (r.pageCount == 0) continue;
        if (r.stamp >= safeBefore) break;
        auto tit = ds.sparse.trackerById.find(r.trackerId);
        if (tit == ds.sparse.trackerById.end()) continue;
        est += static_cast<VkDeviceSize>(r.pageCount) * tit->second->pageByteSize();
        if (est >= minBatch) return est;
    }
    return est;
}

struct ReleaseTotals {
    VkDeviceSize bytes = 0;
    uint64_t tiles = 0;
};

void pinMemoryForRelease(DeviceState& ds, ReleaseScratch& out, VkDeviceMemory mem) {
    if (mem == VK_NULL_HANDLE) return;
    const MemoryKey key = keyOf(mem);
    if (out.seenMems.insert(key)) {
        ds.attachMemory(key);
        out.memKeys.push_back(key);
    }
}

bool noteReleaseResource(ReleaseScratch& out, const Tracker& t) {
    const bool first = out.seenTrackers.insert(t.id);
    if (first) out.trackerIds.push_back(t.id);
    if (t.isImage) {
        const ImageKey k = keyOf(t.image);
        if (out.seenImgs.insert(k)) out.imageKeys.push_back(k);
    } else {
        const BufferKey k = keyOf(t.buffer);
        if (out.seenBufs.insert(k)) out.bufferKeys.push_back(k);
    }
    return first;
}

bool releaseBufferRangeLocked(DeviceState& ds, Tracker& t, LockProof<TrackerLock>,
                              const RetainedRange& r, ReleaseScratch& out, uint64_t& tiles) {
    const uint32_t end = r.firstPage + r.pageCount;
    uint32_t runStart = 0;
    uint32_t runLen = 0;
    auto flush = [&] {
        if (!runLen) return;
        pinMemoryForRelease(ds, out, r.expected.memory);
        out.rawBufUnbinds.push_back(
            PendingBufUnbind{t.buffer, static_cast<VkDeviceSize>(runStart) * t.pageSize,
                             static_cast<VkDeviceSize>(runLen) * t.pageSize});
        for (uint32_t rp = runStart; rp < runStart + runLen; ++rp)
            t.markReleased(rp);
        tiles += runLen;
        runLen = 0;
    };

    for (uint32_t p = r.firstPage; p < end; ++p) {
        if (!t.matches(r.expected, p)) {
            flush();
            continue;
        }
        if (tiles + runLen >= kMaxTilesPerRelease) {
            flush();
            return false;
        }
        if (runLen && runStart + runLen != p) flush();
        if (!runLen) runStart = p;
        runLen++;
    }
    flush();
    return true;
}

bool releaseImageRangeLocked(DeviceState& ds, Tracker& t, LockProof<TrackerLock>,
                             const RetainedRange& r, ReleaseScratch& out, uint64_t& tiles) {
    const uint32_t end = r.firstPage + r.pageCount;
    const uint32_t aspect = r.expected.aspectMask ? r.expected.aspectMask : t.aspectMask;
    bool hasRun = false;
    uint32_t runMip = 0, runLayer = 0, runY = 0, runZ = 0, runNextX = 0;
    VkOffset3D runOff{};
    VkExtent3D runExt{};
    auto flushRun = [&] {
        if (!hasRun) return;
        pinMemoryForRelease(ds, out, r.expected.memory);
        out.rawImgUnbinds.push_back(
            PendingImgUnbind{t.image, t.gran, aspect, runMip, runLayer, runOff, runExt});
        hasRun = false;
    };

    for (uint32_t p = r.firstPage; p < end; ++p) {
        if (!t.matches(r.expected, p)) {
            flushRun();
            continue;
        }
        if (tiles >= kMaxTilesPerRelease) {
            flushRun();
            return false;
        }
        const auto tile = t.decodeTile(p);
        if (!tile) {
            flushRun();
            continue;
        }
        const auto [off, ext] = t.tileGeometry(*tile);
        const bool contiguous = hasRun && tile->mip == runMip && tile->layer == runLayer &&
                                tile->y == runY && tile->z == runZ && tile->x == runNextX &&
                                ext.height == runExt.height && ext.depth == runExt.depth &&
                                (runExt.width % t.gran.width) == 0;
        if (!contiguous) {
            flushRun();
            hasRun = true;
            runMip = tile->mip;
            runLayer = tile->layer;
            runY = tile->y;
            runZ = tile->z;
            runOff = off;
            runExt = ext;
        } else {
            runExt.width += ext.width;
        }
        runNextX = tile->x + 1;
        t.markReleasedTile(p, tile->mip, tile->layer);
        tiles++;
    }
    flushRun();
    return true;
}

ReleaseTotals releaseRetainedLocked(DeviceState& ds, LockProof<DeviceLock> devProof,
                                    ClockSlot clockSlot, VkDeviceSize targetBytes,
                                    uint64_t safeBefore, ReleaseScratch& out) {
    bool tombstoned = false;
    ReleaseTotals totals;

    enum class ReleaseQueueFilter : uint8_t { SameQueueOnly, AnyQueue };
    auto scanPass = [&](ReleaseQueueFilter filter) {
        for (RetainedRange& r : ds.sparse.retained) {
            if (ds.sparse.retainedBytes <= targetBytes || totals.tiles >= kMaxTilesPerRelease)
                break;
            if (r.pageCount == 0) continue;
            if (r.stamp >= safeBefore) break; // stamps only grow: later entries are newer
            if (filter == ReleaseQueueFilter::SameQueueOnly && r.queueSlot &&
                *r.queueSlot != clockSlot)
                continue;

            auto tit = ds.sparse.trackerById.find(r.trackerId);
            Tracker* t = tit == ds.sparse.trackerById.end() ? nullptr : tit->second;
            if (!t) {
                r.pageCount = 0;
                tombstoned = true;
                continue;
            }
            TaggedLock tlk(t->mtx, devProof);
            const VkDeviceSize beforeRetained = t->retainedBytes;
            const uint64_t tilesBefore = totals.tiles;
            const bool complete =
                t->isImage ? releaseImageRangeLocked(ds, *t, tlk.proof(), r, out, totals.tiles)
                           : releaseBufferRangeLocked(ds, *t, tlk.proof(), r, out, totals.tiles);
            if (totals.tiles > tilesBefore && noteReleaseResource(out, *t)) t->releaseSubmitting++;
            const VkDeviceSize released = subSat(beforeRetained, t->retainedBytes);
            totals.bytes += released;
            ds.sparse.retainedBytes = subSat(ds.sparse.retainedBytes, released);

            if (!complete) break;
            r.pageCount = 0;
            tombstoned = true;
        }
    };

    // Prefer releasing entries originally unbound on this queue so queue order
    // serializes against future binds without cross-queue fence waits.
    scanPass(ReleaseQueueFilter::SameQueueOnly);
    if (ds.sparse.retainedBytes > targetBytes && totals.tiles < kMaxTilesPerRelease)
        scanPass(ReleaseQueueFilter::AnyQueue);

    ds.sparse.retainedBytesAtomic.store(ds.sparse.retainedBytes, std::memory_order_relaxed);
    if (tombstoned) {
        compactVector(ds.sparse.retained, [](const RetainedRange& r) { return r.pageCount != 0; });
    }
    return totals;
}

void recordTouched(Scratch& s, TrackerId trackerId, VkDeviceSize prevRetained) {
    if (trackerId == s.lastTouchedId) return;
    s.lastTouchedId = trackerId;
    s.touchedTrackers.push_back(TouchedTracker{trackerId, prevRetained});
}

// Prunes RetainEvents superseded within the same batch.
void pruneCancelledRetains(const Tracker& t, LockProof<TrackerLock> tProof,
                           std::vector<RetainEvent>& retains, size_t start) {
    size_t out = start;
    for (size_t i = start; i < retains.size(); ++i) {
        const RetainEvent& ev = retains[i];
        if (rangeHasLiveMatch(t, tProof, ev.expected, ev.firstPage, ev.pageCount)) {
            if (out != i) retains[out] = retains[i];
            ++out;
        }
    }
    retains.resize(out);
}

bool hasDeviceGroupBindInfo(const VkBindSparseInfo& in) {
    return findPNext(in.pNext, VK_STRUCTURE_TYPE_DEVICE_GROUP_BIND_SPARSE_INFO) != nullptr;
}

size_t knownBindSparsePNextSize(VkStructureType st) {
    switch (st) {
    case VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO:
        return sizeof(VkTimelineSemaphoreSubmitInfo);
    case VK_STRUCTURE_TYPE_DEVICE_GROUP_BIND_SPARSE_INFO:
        return sizeof(VkDeviceGroupBindSparseInfo);
    case VK_STRUCTURE_TYPE_FRAME_BOUNDARY_EXT:
        return sizeof(VkFrameBoundaryEXT);
    default:
        return 0;
    }
}

bool batchUsesKey(BufferKey key, std::span<const VkBindSparseInfo> infos) {
    return std::ranges::any_of(infos, [key](const VkBindSparseInfo& in) {
        return std::ranges::any_of(
            std::span(in.pBufferBinds, in.bufferBindCount),
            [key](const VkSparseBufferMemoryBindInfo& b) { return keyOf(b.buffer) == key; });
    });
}

bool batchUsesKey(ImageKey key, std::span<const VkBindSparseInfo> infos) {
    return std::ranges::any_of(infos, [key](const VkBindSparseInfo& in) {
        return std::ranges::any_of(
                   std::span(in.pImageBinds, in.imageBindCount),
                   [key](const VkSparseImageMemoryBindInfo& b) { return keyOf(b.image) == key; }) ||
               std::ranges::any_of(std::span(in.pImageOpaqueBinds, in.imageOpaqueBindCount),
                                   [key](const VkSparseImageOpaqueMemoryBindInfo& b) {
                                       return keyOf(b.image) == key;
                                   });
    });
}

bool batchHitsBusyLocked(const DeviceState& ds, LockProof<DeviceLock>,
                         std::span<const VkBindSparseInfo> infos) {
    if (ds.sparse.releaseBusyBuffers.empty() && ds.sparse.releaseBusyImages.empty()) return false;
    for (const VkBindSparseInfo& in : infos) {
        if (!ds.sparse.releaseBusyBuffers.empty()) {
            for (uint32_t j = 0; j < in.bufferBindCount; ++j)
                if (ds.sparse.releaseBusyBuffers.count(keyOf(in.pBufferBinds[j].buffer)) != 0)
                    return true;
        }
        if (!ds.sparse.releaseBusyImages.empty()) {
            for (uint32_t j = 0; j < in.imageBindCount; ++j)
                if (ds.sparse.releaseBusyImages.count(keyOf(in.pImageBinds[j].image)) != 0)
                    return true;
            for (uint32_t j = 0; j < in.imageOpaqueBindCount; ++j)
                if (ds.sparse.releaseBusyImages.count(keyOf(in.pImageOpaqueBinds[j].image)) != 0)
                    return true;
        }
    }
    return false;
}

// Collects fences for any in-flight releaseRetained unbind on another queue touching this
// batch's resources so cross-queue binds cannot race ahead of it.
bool collectCrossQueueWaitFencesLocked(DeviceState& ds, LockProof<DeviceLock> devProof,
                                       ClockSlot clockSlot, std::span<const VkBindSparseInfo> infos,
                                       std::vector<vk::Fence>& waitFences) VKT_REQUIRES(ds.mtx) {
    sweepPendingReleasesLocked(ds, devProof);
    waitFences.clear();
    for (const PendingRelease& pr : ds.sparse.pendingReleases) {
        if (pr.fenceSignaled || pr.queueSlot == clockSlot || !pr.fence) continue;
        const bool overlap =
            std::ranges::any_of(pr.bufferKeys,
                                [&](BufferKey k) { return batchUsesKey(k, infos); }) ||
            std::ranges::any_of(pr.imageKeys, [&](ImageKey k) { return batchUsesKey(k, infos); });
        if (overlap) waitFences.push_back(*pr.fence);
    }
    return !waitFences.empty() && ds.vkDisp.vkWaitForFences != nullptr;
}

bool trackerBusyLocked(const DeviceState& ds, LockProof<DeviceLock>, const Tracker& t)
    VKT_REQUIRES(ds.mtx) {
    return t.isImage ? ds.sparse.releaseBusyImages.count(keyOf(t.image)) != 0
                     : ds.sparse.releaseBusyBuffers.count(keyOf(t.buffer)) != 0;
}

bool waitForTrackerRelease(DeviceState& ds, ClockSlot clockSlot, Tracker& t)
    VKT_EXCLUDES(ds.mtx, t.mtx) {
    std::vector<vk::Fence> waitFences;
    TaggedLock lk(ds.mtx);
    while (true) {
        if (ds.sparse.activeReleaseSubmits > 0 && trackerBusyLocked(ds, lk.proof(), t)) {
            lk.wait(ds.sparse.releaseCv);
            continue;
        }
        sweepPendingReleasesLocked(ds, lk.proof());
        waitFences.clear();
        for (const PendingRelease& pr : ds.sparse.pendingReleases) {
            if (pr.fenceSignaled || pr.queueSlot == clockSlot || !pr.fence) continue;
            if (std::ranges::contains(pr.trackerIds, t.id)) waitFences.push_back(*pr.fence);
        }
        if (waitFences.empty()) {
            // No active submit and no cross-queue pending release touches `t`; any remaining
            // pending release on `t` belongs solely to `clockSlot`.
            TaggedLock tlk(t.mtx, lk.proof());
            if (t.releaseSubmitting == 0 && t.releasePending > 0) t.releasePendingQueue = clockSlot;
            return true;
        }
        if (!ds.vkDisp.vkWaitForFences) return false;
        ds.stats.sparseRelWaits.fetch_add(1, std::memory_order_relaxed);
        lk.unlock();
        const vk::Result wr =
            ds.vkDevice().waitForFences(waitFences, vk::True, UINT64_MAX, ds.vkDisp);
        lk.lock();
        sweepPendingReleasesLocked(ds, lk.proof());
        if (wr != vk::Result::eSuccess) return false;
    }
}

template <std::invocable<LockProof<TrackerLock>> Fn>
void withTrackerForBind(DeviceState& ds, ClockSlot clockSlot, Tracker& t, Fn&& fn)
    VKT_EXCLUDES(ds.mtx, t.mtx) {
    TaggedLock resourceLock(t.mtx);
    while (t.needsReleaseWait(clockSlot)) {
        resourceLock.unlock();
        const bool ok = waitForTrackerRelease(ds, clockSlot, t);
        resourceLock.lock();
        if (!ok) break;
    }
    fn(resourceLock.proof());
}

// filtering
//
// The rebuilt batch points into scratch vectors reserved for the full bind count
// first, so its pointers stay valid.

struct FilterCounts {
    uint64_t dropped = 0;
    uint64_t coalesced = 0;
    bool infoMerged = false;
};

FilterCounts filterBufferBinds(DeviceState& ds, ClockSlot clockSlot, const VkBindSparseInfo& in,
                               VkBindSparseInfo& out, Scratch& s, size_t trackerBase) {
    FilterCounts res;
    if (in.bufferBindCount == 0) return res;
    const auto infoStart = static_cast<uint32_t>(s.bufferInfos.size());
    const bool checkCustom = loadRelaxed(ds.mem.customAllocCount) != 0;
    for (uint32_t j = 0; j < in.bufferBindCount; ++j) {
        const VkSparseBufferMemoryBindInfo& bi = in.pBufferBinds[j];
        Tracker* t = s.bufTrackers[trackerBase + j];
        const bool sameAsPrev =
            s.bufferInfos.size() > infoStart && s.bufferInfos.back().buffer == bi.buffer;
        const size_t blockStart =
            sameAsPrev ? static_cast<size_t>(s.bufferInfos.back().pBinds - s.bufferBinds.data())
                       : s.bufferBinds.size();
        const size_t retainStart = s.retains.size();
        uint32_t kept = sameAsPrev ? s.bufferInfos.back().bindCount : 0;
        auto filterLoop = [&](Tracker* lockedT) {
            for (uint32_t k = 0; k < bi.bindCount; ++k) {
                const VkSparseMemoryBind& b = bi.pBinds[k];
                const bool noDefer = checkCustom && isCustomAllocMemory(ds, b.memory);
                if (lockedT) s.filtered++;
                if (lockedT && lockedT->filterBuffer(b, s.retains, noDefer)) {
                    res.dropped++;
                    continue;
                }
                if (kept > 0 && tryMergeMemoryBind(s.bufferBinds.back(), b, true)) {
                    res.coalesced++;
                    continue;
                }
                s.bufferBinds.push_back(b);
                kept++;
            }
        };
        if (t) {
            withTrackerForBind(ds, clockSlot, *t, [&](LockProof<TrackerLock> tProof) {
                const VkDeviceSize beforeRetained = t->retainedBytes;
                recordTouched(s, t->id, beforeRetained);
                filterLoop(t);
                pruneCancelledRetains(*t, tProof, s.retains, retainStart);
                s.retainedDelta += retainedDiff(t->retainedBytes, beforeRetained);
            });
        } else {
            filterLoop(nullptr);
        }
        if (sameAsPrev) {
            s.bufferInfos.back().bindCount = kept;
            res.infoMerged = true;
        } else if (kept != 0) {
            VkSparseBufferMemoryBindInfo oi{};
            oi.buffer = bi.buffer;
            oi.bindCount = kept;
            oi.pBinds = s.bufferBinds.data() + blockStart;
            s.bufferInfos.push_back(oi);
        }
    }
    const uint32_t added = static_cast<uint32_t>(s.bufferInfos.size()) - infoStart;
    if (added != in.bufferBindCount || res.dropped != 0 || res.coalesced != 0 || res.infoMerged) {
        out.bufferBindCount = added;
        out.pBufferBinds = added ? s.bufferInfos.data() + infoStart : nullptr;
    }
    return res;
}

FilterCounts filterImageBinds(DeviceState& ds, ClockSlot clockSlot, const VkBindSparseInfo& in,
                              VkBindSparseInfo& out, Scratch& s, size_t trackerBase) {
    FilterCounts res;
    if (in.imageBindCount == 0) return res;
    const auto infoStart = static_cast<uint32_t>(s.imageInfos.size());
    const bool checkCustom = loadRelaxed(ds.mem.customAllocCount) != 0;
    Tracker* openTracker = nullptr;
    size_t openBlockStart = 0;
    bool hasOpen = false;

    auto finalizeOpenImage = [&] {
        if (!hasOpen) return;
        if (canCoalesceImageTracker(openTracker)) {
            res.coalesced += coalesceImageSliceYZ(s.imageBinds, openBlockStart, openTracker->gran,
                                                  openTracker->tileByteSize);
            s.imageInfos.back().bindCount =
                static_cast<uint32_t>(s.imageBinds.size() - openBlockStart);
        }
        openTracker = nullptr;
        hasOpen = false;
    };

    for (uint32_t j = 0; j < in.imageBindCount; ++j) {
        const VkSparseImageMemoryBindInfo& bi = in.pImageBinds[j];
        Tracker* t = s.imgTrackers[trackerBase + j];
        const bool sameAsPrev = hasOpen && s.imageInfos.back().image == bi.image;
        if (!sameAsPrev) finalizeOpenImage();
        const size_t blockStart = sameAsPrev ? openBlockStart : s.imageBinds.size();
        const size_t retainStart = s.retains.size();
        uint32_t kept =
            sameAsPrev ? static_cast<uint32_t>(s.imageBinds.size() - openBlockStart) : 0;
        const bool canMerge = canCoalesceImageTracker(t);
        auto filterLoop = [&](Tracker* lockedT) {
            for (uint32_t k = 0; k < bi.bindCount; ++k) {
                const VkSparseImageMemoryBind& b = bi.pBinds[k];
                const bool noDefer = checkCustom && isCustomAllocMemory(ds, b.memory);
                if (lockedT) s.filtered++;
                if (lockedT && lockedT->filterImage(b, s.retains, noDefer)) {
                    res.dropped++;
                    continue;
                }
                if (canMerge && kept > 0 &&
                    tryMergeImageX(s.imageBinds.back(), b, lockedT->gran, lockedT->tileByteSize)) {
                    res.coalesced++;
                    continue;
                }
                s.imageBinds.push_back(b);
                kept++;
            }
        };
        if (t) {
            withTrackerForBind(ds, clockSlot, *t, [&](LockProof<TrackerLock> tProof) {
                const VkDeviceSize beforeRetained = t->retainedBytes;
                recordTouched(s, t->id, beforeRetained);
                filterLoop(t);
                pruneCancelledRetains(*t, tProof, s.retains, retainStart);
                s.retainedDelta += retainedDiff(t->retainedBytes, beforeRetained);
            });
        } else {
            filterLoop(nullptr);
        }
        if (sameAsPrev) {
            s.imageInfos.back().bindCount = kept;
            res.infoMerged = true;
        } else if (kept != 0) {
            VkSparseImageMemoryBindInfo oi{};
            oi.image = bi.image;
            oi.bindCount = kept;
            oi.pBinds = s.imageBinds.data() + blockStart;
            s.imageInfos.push_back(oi);
            openTracker = t;
            openBlockStart = blockStart;
            hasOpen = true;
        }
    }
    finalizeOpenImage();

    const uint32_t added = static_cast<uint32_t>(s.imageInfos.size()) - infoStart;
    if (added != in.imageBindCount || res.dropped != 0 || res.coalesced != 0 || res.infoMerged) {
        out.imageBindCount = added;
        out.pImageBinds = added ? s.imageInfos.data() + infoStart : nullptr;
    }
    return res;
}

FilterCounts filterOpaqueBinds(DeviceState& ds, ClockSlot clockSlot, const VkBindSparseInfo& in,
                               VkBindSparseInfo& out, Scratch& s, size_t trackerBase) {
    FilterCounts res;
    if (in.imageOpaqueBindCount == 0) return res;
    const auto infoStart = static_cast<uint32_t>(s.opaqueInfos.size());
    for (uint32_t j = 0; j < in.imageOpaqueBindCount; ++j) {
        const VkSparseImageOpaqueMemoryBindInfo& bi = in.pImageOpaqueBinds[j];
        Tracker* t = s.opaqueTrackers[trackerBase + j];
        const bool sameAsPrev =
            s.opaqueInfos.size() > infoStart && s.opaqueInfos.back().image == bi.image;
        const size_t blockStart =
            sameAsPrev ? static_cast<size_t>(s.opaqueInfos.back().pBinds - s.opaqueBinds.data())
                       : s.opaqueBinds.size();
        uint32_t kept = sameAsPrev ? s.opaqueInfos.back().bindCount : 0;
        auto filterLoop = [&](Tracker* lockedT) {
            for (uint32_t k = 0; k < bi.bindCount; ++k) {
                const VkSparseMemoryBind& b = bi.pBinds[k];
                if (lockedT) {
                    s.filtered++;
                    if (lockedT->filterOpaque(b)) {
                        res.dropped++;
                        continue;
                    }
                }
                // Never merge METADATA binds (resourceOffset need not be a linear VA offset).
                if (kept > 0 && tryMergeMemoryBind(s.opaqueBinds.back(), b, false)) {
                    res.coalesced++;
                    continue;
                }
                s.opaqueBinds.push_back(b);
                kept++;
            }
        };
        if (t && bi.bindCount != 0) {
            withTrackerForBind(ds, clockSlot, *t, [&](LockProof<TrackerLock>) {
                recordTouched(s, t->id, t->retainedBytes);
                filterLoop(t);
            });
        } else {
            filterLoop(t);
        }
        if (sameAsPrev) {
            s.opaqueInfos.back().bindCount = kept;
            res.infoMerged = true;
        } else if (kept != 0) {
            VkSparseImageOpaqueMemoryBindInfo oi{};
            oi.image = bi.image;
            oi.bindCount = kept;
            oi.pBinds = s.opaqueBinds.data() + blockStart;
            s.opaqueInfos.push_back(oi);
        }
    }
    const uint32_t added = static_cast<uint32_t>(s.opaqueInfos.size()) - infoStart;
    if (added != in.imageOpaqueBindCount || res.dropped != 0 || res.coalesced != 0 ||
        res.infoMerged) {
        out.imageOpaqueBindCount = added;
        out.pImageOpaqueBinds = added ? s.opaqueInfos.data() + infoStart : nullptr;
    }
    return res;
}

void noteOpaqueBinds(DeviceState& ds, ClockSlot clockSlot, const VkBindSparseInfo& in,
                     const Scratch& s, size_t trackerBase) {
    for (uint32_t j = 0; j < in.imageOpaqueBindCount; ++j) {
        const VkSparseImageOpaqueMemoryBindInfo& bi = in.pImageOpaqueBinds[j];
        if (bi.bindCount == 0) continue;
        Tracker* t = s.opaqueTrackers[trackerBase + j];
        if (!t) continue;
        withTrackerForBind(ds, clockSlot, *t, [&](LockProof<TrackerLock>) {
            for (uint32_t k = 0; k < bi.bindCount; ++k)
                t->noteOpaqueBind(bi.pBinds[k].memory);
        });
    }
}

void invalidateDeviceGroupBatch(DeviceState& ds, ClockSlot clockSlot, const VkBindSparseInfo& in,
                                Scratch& s, size_t bufBase, size_t imgBase, size_t opaqueBase) {
    auto invalidateWithBinds = [&]<typename BindT>(Tracker* t, std::span<const BindT> binds) {
        if (!t) return;
        withTrackerForBind(ds, clockSlot, *t, [&](LockProof<TrackerLock>) {
            const VkDeviceSize before = t->retainedBytes;
            recordTouched(s, t->id, before);
            t->invalidateAll();
            ds.stats.resTrackerInvalidations.fetch_add(1, std::memory_order_relaxed);
            s.retainedDelta += retainedDiff(t->retainedBytes, before);
            for (const BindT& b : binds)
                t->noteUntrackedBind(b.memory);
        });
    };
    for (uint32_t j = 0; j < in.bufferBindCount; ++j)
        invalidateWithBinds(s.bufTrackers[bufBase + j],
                            std::span<const VkSparseMemoryBind>{in.pBufferBinds[j].pBinds,
                                                                in.pBufferBinds[j].bindCount});
    for (uint32_t j = 0; j < in.imageBindCount; ++j)
        invalidateWithBinds(s.imgTrackers[imgBase + j],
                            std::span<const VkSparseImageMemoryBind>{in.pImageBinds[j].pBinds,
                                                                     in.pImageBinds[j].bindCount});
    noteOpaqueBinds(ds, clockSlot, in, s, opaqueBase);
}

// Marks every distinct memory the batch touches so a later free is quarantined,
// locking once per 16 handles.
void markBatchMemories(DeviceState& ds, std::span<const VkBindSparseInfo> infos)
    VKT_EXCLUDES(ds.mem.mtx) {
    VkDeviceMemory last = VK_NULL_HANDLE;
    std::array<VkDeviceMemory, kMemoryMarkBatchSize> batch{};
    size_t batchCount = 0;
    auto flush = [&] {
        if (!batchCount) return;
        TaggedLock lk(ds.mem.mtx);
        for (size_t i = 0; i < batchCount; ++i)
            markSparseLocked(ds, lk.proof(), batch[i]);
        batchCount = 0;
    };
    auto note = [&](VkDeviceMemory m) {
        if (m == VK_NULL_HANDLE || m == last) return;
        last = m;
        if (std::ranges::contains(std::span(batch.data(), batchCount), m)) return;
        batch[batchCount++] = m;
        if (batchCount == batch.size()) flush();
    };
    for (const VkBindSparseInfo& in : infos) {
        for (uint32_t j = 0; j < in.bufferBindCount; ++j)
            for (uint32_t k = 0; k < in.pBufferBinds[j].bindCount; ++k)
                note(in.pBufferBinds[j].pBinds[k].memory);
        for (uint32_t j = 0; j < in.imageBindCount; ++j)
            for (uint32_t k = 0; k < in.pImageBinds[j].bindCount; ++k)
                note(in.pImageBinds[j].pBinds[k].memory);
        for (uint32_t j = 0; j < in.imageOpaqueBindCount; ++j)
            for (uint32_t k = 0; k < in.pImageOpaqueBinds[j].bindCount; ++k)
                note(in.pImageOpaqueBinds[j].pBinds[k].memory);
    }
    flush();
}

void recycleReleaseFenceLocked(DeviceState& ds, LockProof<DeviceLock> devProof, PendingRelease& pr)
    VKT_REQUIRES(ds.mtx) {
    if (pr.fence) ds.sparse.freeReleaseFences.push_back(std::move(pr.fence));
    if (!pr.fenceSignaled) {
        for (TrackerId tid : pr.trackerIds) {
            auto tit = ds.sparse.trackerById.find(tid);
            if (tit == ds.sparse.trackerById.end()) continue;
            Tracker& t = *tit->second;
            TaggedLock tlk(t.mtx, devProof);
            if (t.releasePending > 0 && --t.releasePending == 0) t.releasePendingQueue.reset();
        }
        subBusyHandlesLocked(ds.sparse.releaseBusyBuffers, pr.bufferKeys);
        subBusyHandlesLocked(ds.sparse.releaseBusyImages, pr.imageKeys);
        pr.bufferKeys.clear();
        pr.imageKeys.clear();
        pr.trackerIds.clear();
        pr.fenceSignaled = true;
        syncReleaseBusyCountLocked(ds, devProof);
    }
}

// Resolves already-created trackers under a shared reader lock when no release
// unbind or deferred destroy is pending; returns false to fall back to ds.mtx.
bool resolveTrackersFast(DeviceState& ds, std::span<const VkBindSparseInfo> infos, bool hasTrackers,
                         Scratch& s) VKT_EXCLUDES(ds.sparse.trackerMtx) {
    if (ds.sparse.releaseBusyCount.load(std::memory_order_acquire) != 0 ||
        loadRelaxed(ds.deferredDestroyCount) != 0)
        return false;
    if (!hasTrackers) return true;

    TaggedSharedLock tlk(ds.sparse.trackerMtx);
    for (const VkBindSparseInfo& in : infos) {
        for (uint32_t j = 0; j < in.bufferBindCount; ++j) {
            auto it = ds.sparse.bufferTrackers.find(keyOf(in.pBufferBinds[j].buffer));
            if (it == ds.sparse.bufferTrackers.end()) return false;
            s.bufTrackers.push_back(it->second.get());
        }
        for (uint32_t j = 0; j < in.imageBindCount; ++j) {
            auto it = ds.sparse.imageTrackers.find(keyOf(in.pImageBinds[j].image));
            if (it == ds.sparse.imageTrackers.end()) return false;
            s.imgTrackers.push_back(it->second.get());
        }
        for (uint32_t j = 0; j < in.imageOpaqueBindCount; ++j) {
            auto it = ds.sparse.imageTrackers.find(keyOf(in.pImageOpaqueBinds[j].image));
            if (it == ds.sparse.imageTrackers.end()) return false;
            s.opaqueTrackers.push_back(it->second.get());
        }
    }
    return true;
}

bool prepareAndReserveScratch(std::span<const VkBindSparseInfo> infos, Scratch& s) {
    size_t totalBufferInfos = 0, totalBufferBinds = 0;
    size_t totalImageInfos = 0, totalImageBinds = 0;
    size_t totalOpaqueInfos = 0, totalOpaqueBinds = 0;
    for (const VkBindSparseInfo& in : infos) {
        totalBufferInfos += in.bufferBindCount;
        for (uint32_t j = 0; j < in.bufferBindCount; ++j)
            totalBufferBinds += in.pBufferBinds[j].bindCount;
        totalImageInfos += in.imageBindCount;
        for (uint32_t j = 0; j < in.imageBindCount; ++j)
            totalImageBinds += in.pImageBinds[j].bindCount;
        totalOpaqueInfos += in.imageOpaqueBindCount;
        for (uint32_t j = 0; j < in.imageOpaqueBindCount; ++j)
            totalOpaqueBinds += in.pImageOpaqueBinds[j].bindCount;
    }

    s.clear();
    s.infos.reserve(infos.size() + 1);
    s.infos.resize(infos.size());
    s.bufferInfos.reserve(totalBufferInfos);
    s.bufferBinds.reserve(totalBufferBinds);
    s.imageInfos.reserve(totalImageInfos);
    s.imageBinds.reserve(totalImageBinds);
    s.opaqueInfos.reserve(totalOpaqueInfos);
    s.opaqueBinds.reserve(totalOpaqueBinds);
    s.bufTrackers.reserve(totalBufferInfos);
    s.imgTrackers.reserve(totalImageInfos);
    s.opaqueTrackers.reserve(totalOpaqueInfos);
    return (totalBufferInfos | totalImageInfos | totalOpaqueInfos) != 0;
}

bool resolveBatchTrackers(DeviceState& ds, ClockSlot clockSlot,
                          std::span<const VkBindSparseInfo> infos, bool hasTrackers, Scratch& s)
    VKT_EXCLUDES(ds.mtx, ds.sparse.trackerMtx) {
    if (resolveTrackersFast(ds, infos, hasTrackers, s)) return true;

    s.bufTrackers.clear();
    s.imgTrackers.clear();
    s.opaqueTrackers.clear();
    std::vector<DeferredResDestroy> resReady;
    {
        TaggedLock lk(ds.mtx);
        if (!ds.sparse.releaseBusyBuffers.empty() || !ds.sparse.releaseBusyImages.empty()) {
            std::vector<vk::Fence> waitFences;
            while (batchHitsBusyLocked(ds, lk.proof(), infos)) {
                if (ds.sparse.activeReleaseSubmits > 0) {
                    lk.wait(ds.sparse.releaseCv);
                    continue;
                }
                if (!collectCrossQueueWaitFencesLocked(ds, lk.proof(), clockSlot, infos,
                                                       waitFences))
                    break;
                ds.stats.sparseRelWaits.fetch_add(1, std::memory_order_relaxed);
                lk.unlock();
                const vk::Result wr =
                    ds.vkDevice().waitForFences(waitFences, vk::True, UINT64_MAX, ds.vkDisp);
                lk.lock();
                sweepPendingReleasesLocked(ds, lk.proof());
                if (wr != vk::Result::eSuccess) break;
            }
        }
        collectReadyResDestroysLocked(ds, lk.proof(), resReady);
        for (const VkBindSparseInfo& in : infos) {
            for (uint32_t j = 0; j < in.bufferBindCount; ++j)
                s.bufTrackers.push_back(bufferTracker(ds, lk.proof(), in.pBufferBinds[j].buffer));
            for (uint32_t j = 0; j < in.imageBindCount; ++j)
                s.imgTrackers.push_back(imageTracker(ds, lk.proof(), in.pImageBinds[j].image));
            for (uint32_t j = 0; j < in.imageOpaqueBindCount; ++j)
                s.opaqueTrackers.push_back(
                    imageTracker(ds, lk.proof(), in.pImageOpaqueBinds[j].image));
        }
    }
    resReady.clear();
    return false;
}

bool isBatchEmpty(std::span<const VkBindSparseInfo> infos) {
    return std::ranges::all_of(infos, [](const VkBindSparseInfo& b) {
        return !b.bufferBindCount && !b.imageBindCount && !b.imageOpaqueBindCount &&
               !b.waitSemaphoreCount && !b.signalSemaphoreCount && b.pNext == nullptr;
    });
}

void invalidateFailedBatchLocked(DeviceState& ds, LockProof<DeviceLock> devProof,
                                 const std::vector<TouchedTracker>& touched) {
    SmallKeySet<TrackerId> seen;
    for (const TouchedTracker& tt : touched) {
        if (!seen.insert(tt.trackerId)) continue;
        auto tit = ds.sparse.trackerById.find(tt.trackerId);
        if (tit == ds.sparse.trackerById.end()) continue;
        Tracker* t = tit->second;
        TaggedLock tlk(t->mtx, devProof);
        t->invalidateAll();
        ds.stats.resTrackerInvalidations.fetch_add(1, std::memory_order_relaxed);
        ds.sparse.retainedBytes = subSat(ds.sparse.retainedBytes, tt.prevRetained);
    }
    if (ds.sparse.retainedBytes == 0) ds.sparse.retained.clear();
    ds.sparse.retainedBytesAtomic.store(ds.sparse.retainedBytes, std::memory_order_relaxed);
}

void commitBatchRetainsLocked(DeviceState& ds, LockProof<DeviceLock> devProof, ClockSlot clockSlot,
                              const Scratch& s) {
    if (s.retainedDelta > 0)
        ds.sparse.retainedBytes += static_cast<VkDeviceSize>(s.retainedDelta);
    else if (s.retainedDelta < 0)
        ds.sparse.retainedBytes =
            subSat(ds.sparse.retainedBytes, static_cast<VkDeviceSize>(-s.retainedDelta));

    if (!s.retains.empty()) {
        const uint64_t stamp = ds.clock.index();
        for (const RetainEvent& ev : s.retains) {
            ds.sparse.retained.push_back(RetainedRange{ev.trackerId, ev.expected, ev.firstPage,
                                                       ev.pageCount, stamp, clockSlot});
            ds.stats.sparseUnbindsDeferred++;
        }
    }
    if (ds.sparse.retainedBytes == 0) {
        ds.sparse.retained.clear();
    } else if (ds.sparse.retained.size() > kRetainedCompactMin &&
               ds.sparse.retained.size() >
                   (ds.sparse.retainedBytes / kBufferPageSize) * 4 + kRetainedCompactMin) {
        compactRetainedLocked(ds, devProof);
    }
    ds.sparse.retainedBytesAtomic.store(ds.sparse.retainedBytes, std::memory_order_relaxed);
    updateAtomicMax(ds.stats.sparseRetainedPeakBytes, ds.sparse.retainedBytes);
}

VkBindSparseInfo buildReleaseBindInfo(ReleaseScratch& r) {
    coalesceReleaseBuffers(r);
    coalesceReleaseImages(r);

    r.bufferInfos.reserve(r.bufferGroups.size());
    for (const auto& g : r.bufferGroups) {
        VkSparseBufferMemoryBindInfo bi{};
        bi.buffer = g.handle;
        bi.bindCount = g.count;
        bi.pBinds = r.bufferBinds.data() + g.first;
        r.bufferInfos.push_back(bi);
    }
    r.imageInfos.reserve(r.imageGroups.size());
    for (const auto& g : r.imageGroups) {
        VkSparseImageMemoryBindInfo bi{};
        bi.image = g.handle;
        bi.bindCount = g.count;
        bi.pBinds = r.imageBinds.data() + g.first;
        r.imageInfos.push_back(bi);
    }

    VkBindSparseInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
    info.bufferBindCount = static_cast<uint32_t>(r.bufferInfos.size());
    info.pBufferBinds = r.bufferInfos.empty() ? nullptr : r.bufferInfos.data();
    info.imageBindCount = static_cast<uint32_t>(r.imageInfos.size());
    info.pImageBinds = r.imageInfos.empty() ? nullptr : r.imageInfos.data();
    return info;
}

void finalizeReleaseSubmitLocked(DeviceState& ds, LockProof<DeviceLock> devProof,
                                 ClockSlot clockSlot, OwnedFence releaseFence, VkResult res,
                                 const ReleaseTotals& released, uint64_t releaseOpCount,
                                 ReleaseScratch& r, std::vector<DeferredResDestroy>& resReady)
    VKT_REQUIRES(ds.mtx) {
    if (ds.sparse.activeReleaseSubmits > 0) ds.sparse.activeReleaseSubmits--;
    if (res == VK_SUCCESS) {
        for (TrackerId tid : r.trackerIds) {
            auto tit = ds.sparse.trackerById.find(tid);
            if (tit == ds.sparse.trackerById.end()) continue;
            Tracker& t = *tit->second;
            TaggedLock tlk(t.mtx, devProof);
            if (t.releaseSubmitting > 0) t.releaseSubmitting--;
            if (t.releasePending == 0)
                t.releasePendingQueue = clockSlot;
            else if (t.releasePendingQueue != clockSlot)
                t.releasePendingQueue.reset();
            t.releasePending++;
        }
        PendingRelease pr;
        if (!ds.sparse.freePendingReleases.empty()) {
            pr = std::move(ds.sparse.freePendingReleases.back());
            ds.sparse.freePendingReleases.pop_back();
        }
        pr.fence = std::move(releaseFence);
        pr.queueSlot = clockSlot;
        pr.stamp = ds.clock.index();
        pr.fenceSignaled = false;
        pr.memKeys.swap(r.memKeys);
        pr.bufferKeys.swap(r.bufferKeys);
        pr.imageKeys.swap(r.imageKeys);
        pr.trackerIds.swap(r.trackerIds);
        ds.sparse.pendingReleases.push_back(std::move(pr));
        ds.sparse.pendingReleaseCount.store(static_cast<uint32_t>(ds.sparse.pendingReleases.size()),
                                            std::memory_order_relaxed);
        ds.stats.sparseRelBatches++;
        ds.stats.sparseRelOps.fetch_add(releaseOpCount, std::memory_order_relaxed);
        ds.stats.sparseRelTiles.fetch_add(released.tiles, std::memory_order_relaxed);
        ds.stats.sparseRelBytes.fetch_add(released.bytes, std::memory_order_relaxed);
    } else {
        // Submit failed: release handle busy marks and fence, keep r.memKeys attached in
        // mem.trackers, and invalidate touched trackers so future unbinds are never dropped.
        subBusyHandlesLocked(ds.sparse.releaseBusyBuffers, r.bufferKeys);
        subBusyHandlesLocked(ds.sparse.releaseBusyImages, r.imageKeys);
        ds.sparse.freeReleaseFences.push_back(std::move(releaseFence));
        for (TrackerId tid : r.trackerIds) {
            auto tit = ds.sparse.trackerById.find(tid);
            if (tit == ds.sparse.trackerById.end()) continue;
            Tracker* t = tit->second;
            TaggedLock tlk(t->mtx, devProof);
            if (t->releaseSubmitting > 0) t->releaseSubmitting--;
            const VkDeviceSize prev = t->retainedBytes;
            t->invalidateAll();
            ds.stats.resTrackerInvalidations.fetch_add(1, std::memory_order_relaxed);
            ds.sparse.retainedBytes = subSat(ds.sparse.retainedBytes, prev);
        }
        if (ds.sparse.retainedBytes == 0) ds.sparse.retained.clear();
        ds.sparse.retainedBytesAtomic.store(ds.sparse.retainedBytes, std::memory_order_relaxed);
        collectReadyResDestroysLocked(ds, devProof, resReady);
    }
    syncReleaseBusyCountLocked(ds, devProof);
    ds.sparse.releaseCv.notify_all();
}

} // namespace

void sweepPendingReleasesLocked(DeviceState& ds, LockProof<DeviceLock> devProof) {
    if (ds.sparse.pendingReleases.empty()) return;
    const uint64_t safeBefore = ds.clock.safeBound();
    size_t i = 0;
    while (i < ds.sparse.pendingReleases.size()) {
        PendingRelease& pr = ds.sparse.pendingReleases[i];
        if (!pr.fenceSignaled && pr.fence && ds.drv.GetFenceStatus &&
            ds.vkDevice().getFenceStatus(*pr.fence, ds.vkDisp) == vk::Result::eSuccess) {
            recycleReleaseFenceLocked(ds, devProof, pr);
        }
        // Detach only once both the release unbind finished and every submit
        // issued before the release (<= pr.stamp) has completed on all queues.
        if (pr.fenceSignaled && pr.stamp < safeBefore) {
            for (MemoryKey key : pr.memKeys)
                ds.detachMemory(key);
            recyclePendingReleaseLocked(ds, devProof, pr);
            if (i + 1 < ds.sparse.pendingReleases.size())
                ds.sparse.pendingReleases[i] = std::move(ds.sparse.pendingReleases.back());
            ds.sparse.pendingReleases.pop_back();
        } else {
            ++i;
        }
    }
    ds.sparse.pendingReleaseCount.store(static_cast<uint32_t>(ds.sparse.pendingReleases.size()),
                                        std::memory_order_relaxed);
}

void releasePendingForQueueLocked(DeviceState& ds, LockProof<DeviceLock> devProof,
                                  ClockSlot clockSlot) {
    for (PendingRelease& pr : ds.sparse.pendingReleases) {
        if (pr.queueSlot == clockSlot && !pr.fenceSignaled)
            recycleReleaseFenceLocked(ds, devProof, pr);
    }
    sweepPendingReleasesLocked(ds, devProof);
}

void releaseAllPendingLocked(DeviceState& ds, LockProof<DeviceLock> devProof) {
    for (PendingRelease& pr : ds.sparse.pendingReleases) {
        recycleReleaseFenceLocked(ds, devProof, pr);
        for (MemoryKey key : pr.memKeys)
            ds.detachMemory(key);
        recyclePendingReleaseLocked(ds, devProof, pr);
    }
    ds.sparse.pendingReleases.clear();
    ds.sparse.pendingReleaseCount.store(0, std::memory_order_relaxed);
}

VkResult dQueueBindSparse(DeviceState& ds, VkQueue queue, ClockSlot clockSlot,
                          uint32_t bindInfoCount, const VkBindSparseInfo* pBindInfo,
                          VkFence fence) {
    if (!ds.cfg.sparse.enabled || bindInfoCount == 0 || !pBindInfo)
        return ds.drv.QueueBindSparse(queue, bindInfoCount, pBindInfo, fence);

    if (!loadRelaxed(ds.sparse.active)) ds.sparse.active.store(true, std::memory_order_release);

    const std::span<const VkBindSparseInfo> inputInfos{pBindInfo, bindInfoCount};
    Scratch& s = tls();
    const bool hasTrackers = prepareAndReserveScratch(inputInfos, s);
    const bool fastPath = resolveBatchTrackers(ds, clockSlot, inputInfos, hasTrackers, s);

    uint64_t dropped = 0;
    uint64_t coalesced = 0;
    bool infoMerged = false;
    size_t bufBase = 0;
    size_t imgBase = 0;
    size_t opaqueBase = 0;
    // Filtering runs without mtx; each resource has its own lock.
    for (size_t i = 0; i < inputInfos.size(); ++i) {
        const VkBindSparseInfo& in = inputInfos[i];
        VkBindSparseInfo& out = s.infos[i];
        out = in;
        if (hasDeviceGroupBindInfo(in)) {
            invalidateDeviceGroupBatch(ds, clockSlot, in, s, bufBase, imgBase, opaqueBase);
        } else {
            const FilterCounts bf = filterBufferBinds(ds, clockSlot, in, out, s, bufBase);
            const FilterCounts imf = filterImageBinds(ds, clockSlot, in, out, s, imgBase);
            const FilterCounts opf = filterOpaqueBinds(ds, clockSlot, in, out, s, opaqueBase);
            dropped += bf.dropped + imf.dropped + opf.dropped;
            coalesced += bf.coalesced + imf.coalesced + opf.coalesced;
            infoMerged = infoMerged || bf.infoMerged || imf.infoMerged || opf.infoMerged;
        }
        bufBase += in.bufferBindCount;
        imgBase += in.imageBindCount;
        opaqueBase += in.imageOpaqueBindCount;
    }
    // Only surviving binds can make a memory sparse for the first time.
    markBatchMemories(ds, s.infos);

    const bool rebuilt = dropped != 0 || coalesced != 0 || infoMerged;
    const VkBindSparseInfo* callInfos = rebuilt ? s.infos.data() : pBindInfo;
    // An empty batch is skipped only when nothing observes it (fence/semaphores/pNext).
    const bool skipDriver = rebuilt && fence == VK_NULL_HANDLE && isBatchEmpty(s.infos);

    VkResult r = VK_SUCCESS;
    if (!skipDriver) {
        const SafetySignal sig = ds.clock.beginSubmit(clockSlot, true, SubmitLane::SparseBind);
        uint32_t callCount = bindInfoCount;
        if (sig.semaphore != VK_NULL_HANDLE) {
            appendTimelineSignalToBatch<VkBindSparseInfo, VK_STRUCTURE_TYPE_BIND_SPARSE_INFO>(
                s.infos, sig.semaphore, sig.value, knownBindSparsePNextSize, s.tlScratch);
            callCount = static_cast<uint32_t>(s.infos.size());
            callInfos = s.infos.data();
        }
        r = ds.drv.QueueBindSparse(queue, callCount, callInfos, fence);
        ds.clock.endSubmit(clockSlot, sig.value, r == VK_SUCCESS, SubmitLane::SparseBind);
    }

    HotStatStripe& hs = ds.stats.local();
    hs.sparseCalls.fetch_add(1, std::memory_order_relaxed);
    hs.sparseOpsIn.fetch_add(s.filtered, std::memory_order_relaxed);
    if (fastPath) hs.sparseFastPath.fetch_add(1, std::memory_order_relaxed);

    if (r != VK_SUCCESS) {
        hs.sparseSubmitted.fetch_add(1, std::memory_order_relaxed);
        TaggedLock lk(ds.mtx);
        invalidateFailedBatchLocked(ds, lk.proof(), s.touchedTrackers);
        return r;
    }

    if (s.retainedDelta != 0 || !s.retains.empty()) {
        TaggedLock lk(ds.mtx);
        commitBatchRetainsLocked(ds, lk.proof(), clockSlot, s);
    }

    if (skipDriver)
        hs.sparseSkipped.fetch_add(1, std::memory_order_relaxed);
    else
        hs.sparseSubmitted.fetch_add(1, std::memory_order_relaxed);
    if (dropped != 0) hs.sparseOpsDropped.fetch_add(dropped, std::memory_order_relaxed);
    if (coalesced != 0) ds.stats.sparseOpsCoalesced.fetch_add(coalesced, std::memory_order_relaxed);

    releaseRetained(ds, queue, clockSlot);
    return r;
}

void releaseRetained(DeviceState& ds, VkQueue queue, ClockSlot clockSlot) {
    if (queue == VK_NULL_HANDLE) return;
    const bool overBudget =
        ds.cfg.sparse.deferUnbind &&
        loadRelaxed(ds.sparse.retainedBytesAtomic) > ds.cfg.sparse.retainedBudget;
    if (!overBudget && loadRelaxed(ds.sparse.pendingReleaseCount) == 0 &&
        loadRelaxed(ds.deferredDestroyCount) == 0)
        return;

    ReleaseScratch& r = releaseTls();
    r.clear();
    OwnedFence releaseFence;
    ReleaseTotals released;
    std::vector<DeferredResDestroy> resReady;
    {
        TaggedLock lk(ds.mtx);
        ds.clock.poll();
        sweepPendingReleasesLocked(ds, lk.proof());
        collectReadyResDestroysLocked(ds, lk.proof(), resReady);
        if (!ds.cfg.sparse.deferUnbind || ds.sparse.retainedBytes <= ds.cfg.sparse.retainedBudget) {
            if (resReady.empty()) return;
        } else {
            const VkDeviceSize budget = ds.cfg.sparse.retainedBudget;
            const VkDeviceSize target = pressureDrainTarget(budget);
            const VkDeviceSize minBatch = ds.sparse.retainedBytes > pressureHardCeiling(budget)
                                              ? VkDeviceSize{1}
                                              : pressureMinBatch(budget);
            const uint64_t safeBefore = ds.clock.safeBound();
            const VkDeviceSize safeEst =
                safeRetainedBytesUpToLocked(ds, lk.proof(), safeBefore, minBatch);
            if (safeEst >= minBatch && safeEst > 0) {
                releaseFence = acquireReleaseFenceLocked(ds, lk.proof());
                if (releaseFence) {
                    syncReleaseBusyCountLocked(ds, lk.proof(), 1);
                    released =
                        releaseRetainedLocked(ds, lk.proof(), clockSlot, target, safeBefore, r);
                    if (r.rawBufUnbinds.empty() && r.rawImgUnbinds.empty()) {
                        ds.sparse.freeReleaseFences.push_back(std::move(releaseFence));
                        releaseFence.reset();
                    } else {
                        addBusyHandlesLocked(ds.sparse.releaseBusyBuffers, r.bufferKeys);
                        addBusyHandlesLocked(ds.sparse.releaseBusyImages, r.imageKeys);
                        ds.sparse.activeReleaseSubmits++;
                    }
                    syncReleaseBusyCountLocked(ds, lk.proof());
                }
            } else if (safeEst > 0) {
                ds.stats.sparseRelDeferred.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    resReady.clear();
    if (!releaseFence) return;

    // Sort and coalesce released unbinds globally outside ds.mtx into minimal 1D/2D/3D ops.
    const VkBindSparseInfo info = buildReleaseBindInfo(r);
    const uint64_t releaseOpCount = r.bufferBinds.size() + r.imageBinds.size();
    const VkResult res =
        ds.drv.QueueBindSparse(queue, 1, &info, static_cast<VkFence>(*releaseFence));
    {
        TaggedLock lk(ds.mtx);
        finalizeReleaseSubmitLocked(ds, lk.proof(), clockSlot, std::move(releaseFence), res,
                                    released, releaseOpCount, r, resReady);
    }
}

} // namespace vktuning
