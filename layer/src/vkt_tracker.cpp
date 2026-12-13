// vkt_tracker.cpp -- per-resource sparse binding tracker with record compaction.
#include "vkt_tracker.h"

#include <algorithm>
#include <array>

#include "vkt_constants.h"

namespace vktuning {

namespace {

uint32_t mipDim(uint32_t base, uint32_t mip) {
    if (mip >= 32) return 1u;
    const uint32_t v = base >> mip;
    return v ? v : 1u;
}

struct TileBox {
    uint32_t layerBase = 0;
    uint32_t tilesX = 0;
    uint32_t plane = 0;
    uint32_t tx0 = 0, ty0 = 0, tz0 = 0;
    uint32_t tx1 = 0, ty1 = 0, tz1 = 0;

    uint32_t rowBase(uint32_t ty, uint32_t tz) const {
        return layerBase + tz * plane + ty * tilesX;
    }

    template <std::invocable<uint32_t, uint32_t, uint32_t, uint32_t> Fn>
    void forEach(Fn&& fn) const {
        for (uint32_t tz = tz0; tz < tz1; ++tz) {
            for (uint32_t ty = ty0; ty < ty1; ++ty) {
                const uint32_t row = rowBase(ty, tz);
                for (uint32_t tx = tx0; tx < tx1; ++tx)
                    fn(row + tx, tx, ty, tz);
            }
        }
    }

    template <std::predicate<uint32_t, uint32_t, uint32_t, uint32_t> Pred>
    [[nodiscard]] bool allOf(Pred&& pred) const {
        for (uint32_t tz = tz0; tz < tz1; ++tz) {
            for (uint32_t ty = ty0; ty < ty1; ++ty) {
                const uint32_t row = rowBase(ty, tz);
                for (uint32_t tx = tx0; tx < tx1; ++tx) {
                    if (!pred(row + tx, tx, ty, tz)) return false;
                }
            }
        }
        return true;
    }
};

bool tileFullyCovered(const MipLayout& ml, VkExtent3D gran, uint64_t x0, uint64_t y0, uint64_t z0,
                      uint64_t x1, uint64_t y1, uint64_t z1, uint32_t tx, uint32_t ty,
                      uint32_t tz) {
    const uint64_t px0 = static_cast<uint64_t>(tx) * gran.width;
    const uint64_t px1 = std::min<uint64_t>(ml.width, px0 + gran.width);
    const uint64_t py0 = static_cast<uint64_t>(ty) * gran.height;
    const uint64_t py1 = std::min<uint64_t>(ml.height, py0 + gran.height);
    const uint64_t pz0 = static_cast<uint64_t>(tz) * gran.depth;
    const uint64_t pz1 = std::min<uint64_t>(ml.depth, pz0 + gran.depth);
    return px0 >= x0 && px1 <= x1 && py0 >= y0 && py1 <= y1 && pz0 >= z0 && pz1 <= z1;
}

} // namespace

void Tracker::initBuffer(VkBuffer b, VkDeviceSize size, VkDeviceSize alignment) {
    releaseMemRefs();
    isImage = false;
    hasUntrackedBinds = false;
    buffer = b;
    image = VK_NULL_HANDLE;
    bufferSize = size;
    pageSize = alignment != 0 ? alignment : kBufferPageSize;
    records.clear();
    table.clear();
    tableMask = 0;
    opaquePages.clear();
    retainedBytes = 0;

    uint64_t numPages = divCeilU64(size, pageSize);
    // On drivers with small buffer alignment (e.g. 4 KiB), fall back to 64 KiB
    // pages for huge virtual buffers rather than disabling tracking outright.
    if (numPages > kMaxTrackedPages && pageSize < kBufferPageSize) {
        pageSize = kBufferPageSize;
        numPages = divCeilU64(size, pageSize);
    }
    if (numPages == 0 || numPages > kMaxTrackedPages) {
        trackingEnabled = false;
        pages.clear();
        return;
    }
    trackingEnabled = true;
    pages.assign(static_cast<size_t>(numPages), PageState{});
}

void Tracker::initImage(VkImage img, VkExtent3D extent, uint32_t mipLevels, uint32_t layers,
                        VkExtent3D granularity, uint32_t aspect, bool trackable,
                        VkDeviceSize tileBytes) {
    releaseMemRefs();
    isImage = true;
    hasUntrackedBinds = false;
    image = img;
    buffer = VK_NULL_HANDLE;
    tileByteSize = tileBytes != 0 ? tileBytes : kImageTileEstimate;
    gran = granularity;
    aspectMask = aspect;
    layerCount = layers ? layers : 1;
    records.clear();
    table.clear();
    tableMask = 0;
    mips.clear();
    opaquePages.clear();
    perLayerTiles = 0;
    retainedBytes = 0;

    if (!trackable || mipLevels == 0 || layers == 0 || gran.width == 0 || gran.height == 0 ||
        gran.depth == 0 || extent.width == 0 || extent.height == 0 || extent.depth == 0) {
        trackingEnabled = false;
        pages.clear();
        return;
    }

    mips.reserve(mipLevels);
    uint64_t base = 0;
    for (uint32_t m = 0; m < mipLevels; ++m) {
        MipLayout l;
        l.width = mipDim(extent.width, m);
        l.height = mipDim(extent.height, m);
        l.depth = mipDim(extent.depth, m);
        l.tilesX = static_cast<uint32_t>(divCeilU64(l.width, gran.width));
        l.tilesY = static_cast<uint32_t>(divCeilU64(l.height, gran.height));
        l.tilesZ = static_cast<uint32_t>(divCeilU64(l.depth, gran.depth));
        const uint64_t mipTiles = static_cast<uint64_t>(l.tilesX) * l.tilesY * l.tilesZ;
        if (mipTiles == 0 || base + mipTiles > kMaxTrackedPages) {
            trackingEnabled = false;
            mips.clear();
            pages.clear();
            return;
        }
        l.pageBase = static_cast<uint32_t>(base);
        base += mipTiles;
        mips.push_back(l);
    }

    const uint64_t totalTiles = base * layerCount;
    if (totalTiles == 0 || totalTiles > kMaxTrackedPages) {
        trackingEnabled = false;
        mips.clear();
        pages.clear();
        return;
    }
    perLayerTiles = static_cast<uint32_t>(base);
    trackingEnabled = true;
    pages.assign(static_cast<size_t>(totalTiles), PageState{});
}

size_t Tracker::recordCap() const {
    static_assert(kTrackerRecordHardCap < kRecUnknown,
                  "kTrackerRecordHardCap must fit in packed PageState");
    return std::clamp<size_t>(pages.size() * 2 + 256, 8192, kTrackerRecordHardCap);
}

uint64_t Tracker::hashRecord(const BindRecord& r) {
    const uint64_t mem = keyOf(r.memory).raw;
    const std::array<uint64_t, 10> key = {
        mem,
        r.memoryOffset,
        r.resourceOffset,
        r.size,
        (static_cast<uint64_t>(static_cast<uint32_t>(r.ox)) << 32u) | static_cast<uint32_t>(r.oy),
        (static_cast<uint64_t>(static_cast<uint32_t>(r.oz)) << 32u) | r.ew,
        (static_cast<uint64_t>(r.eh) << 32u) | r.ed,
        (static_cast<uint64_t>(r.aspectMask) << 32u) | r.mipLevel,
        (static_cast<uint64_t>(r.arrayLayer) << 32u) | r.flags,
        r.isImageRegion ? 1ull : 0ull};
    return hashBytes(kGoldenHashSeed, key.data(), sizeof(key));
}

void Tracker::tableGrow(size_t expected) {
    size_t cap = 64;
    while (cap < expected * 4)
        cap <<= 1u;
    table.assign(cap, 0);
    tableMask = static_cast<uint32_t>(cap - 1);
    for (size_t s = 0; s < records.size(); ++s) {
        uint32_t i = static_cast<uint32_t>(hashRecord(records[s])) & tableMask;
        while (table[i] != 0)
            i = (i + 1) & tableMask;
        table[i] = static_cast<uint32_t>(s) + 1;
    }
}

void Tracker::compactRecords() {
    std::vector<uint32_t> remap(records.size(), kRecUnknown);
    std::vector<BindRecord> live;
    live.reserve(std::min(records.size(), pages.size()));

    for (PageState& ps : pages) {
        const uint32_t old = ps.record();
        if (old == kRecUnknown) continue;
        uint32_t mapped = remap[old];
        if (mapped == kRecUnknown) {
            mapped = static_cast<uint32_t>(live.size());
            remap[old] = mapped;
            live.push_back(records[old]);
        }
        ps.setRecord(mapped);
    }

    records.swap(live);
    tableGrow(records.size() + 1);
}

uint32_t Tracker::intern(const BindRecord& r) {
    const uint64_t h = hashRecord(r);
    if (tableMask != 0) {
        uint32_t i = static_cast<uint32_t>(h) & tableMask;
        for (;;) {
            const uint32_t entry = table[i];
            if (entry == 0) break;
            if (records[entry - 1] == r) return entry - 1;
            i = (i + 1) & tableMask;
        }
    }
    if (records.size() >= recordCap()) {
        compactRecords();
        if (records.size() >= recordCap()) return kRecUnknown;
    }
    // Load factor at most 0.5.
    if (tableMask == 0 || (records.size() + 1) * 2 > table.size()) tableGrow(records.size() + 1);

    const auto slot = static_cast<uint32_t>(records.size());
    records.push_back(r);
    uint32_t i = static_cast<uint32_t>(h) & tableMask;
    while (table[i] != 0)
        i = (i + 1) & tableMask;
    table[i] = slot + 1;
    return slot;
}

uint32_t Tracker::internUnboundBuffer(VkDeviceSize resourceOffset, VkDeviceSize size,
                                      uint32_t flags) {
    BindRecord r{};
    r.resourceOffset = resourceOffset;
    r.size = size;
    r.flags = flags;
    r.memory = VK_NULL_HANDLE;
    r.isImageRegion = false;
    return intern(r);
}

uint32_t Tracker::internUnboundTile(uint32_t mip, uint32_t layer) {
    BindRecord r{};
    r.memory = VK_NULL_HANDLE;
    r.isImageRegion = true;
    r.mipLevel = mip;
    r.arrayLayer = layer;
    r.aspectMask = aspectMask;
    return intern(r);
}

bool Tracker::imageMatches(const BindRecord& rec, const BindRecord& cand, uint32_t tx0,
                           uint32_t ty0, uint32_t tz0, uint32_t cTilesX, uint32_t cTilesY,
                           uint32_t tx, uint32_t ty, uint32_t tz) const {
    if (!rec.isImageRegion || rec.memory != cand.memory || rec.flags != cand.flags ||
        rec.aspectMask != cand.aspectMask || rec.mipLevel != cand.mipLevel ||
        rec.arrayLayer != cand.arrayLayer) {
        return false;
    }
    if (cand.memory == VK_NULL_HANDLE) return true;
    if (rec.ew == 0 || rec.eh == 0 || rec.ed == 0 || rec.ox < 0 || rec.oy < 0 || rec.oz < 0)
        return false;
    const auto rox = static_cast<uint32_t>(rec.ox);
    const auto roy = static_cast<uint32_t>(rec.oy);
    const auto roz = static_cast<uint32_t>(rec.oz);
    if ((rox % gran.width) != 0 || (roy % gran.height) != 0 || (roz % gran.depth) != 0) {
        return false;
    }
    const uint32_t rtx0 = rox / gran.width;
    const uint32_t rty0 = roy / gran.height;
    const uint32_t rtz0 = roz / gran.depth;
    const auto rTilesX = static_cast<uint32_t>(divCeilU64(rec.ew, gran.width));
    const auto rTilesY = static_cast<uint32_t>(divCeilU64(rec.eh, gran.height));
    const auto rTilesZ = static_cast<uint32_t>(divCeilU64(rec.ed, gran.depth));
    if (tx < rtx0 || tx - rtx0 >= rTilesX || ty < rty0 || ty - rty0 >= rTilesY || tz < rtz0 ||
        tz - rtz0 >= rTilesZ) {
        return false;
    }
    const uint64_t rIdx = static_cast<uint64_t>(tz - rtz0) * rTilesX * rTilesY +
                          static_cast<uint64_t>(ty - rty0) * rTilesX + (tx - rtx0);
    const uint64_t cIdx = static_cast<uint64_t>(tz - tz0) * cTilesX * cTilesY +
                          static_cast<uint64_t>(ty - ty0) * cTilesX + (tx - tx0);
    return (rec.memoryOffset + rIdx * tileByteSize) == (cand.memoryOffset + cIdx * tileByteSize);
}

bool Tracker::bufferMatches(const BindRecord& rec, const VkSparseMemoryBind& bind,
                            uint32_t page) const {
    if (rec.memory != bind.memory || rec.flags != bind.flags) return false;
    const VkDeviceSize pageStart = static_cast<VkDeviceSize>(page) * pageSize;
    if (pageStart < rec.resourceOffset) return false;
    if (rec.size < pageSize || pageStart - rec.resourceOffset > rec.size - pageSize) return false;
    if (rec.memory == VK_NULL_HANDLE) return true;
    return (rec.memoryOffset + (pageStart - rec.resourceOffset)) ==
           (bind.memoryOffset + (pageStart - bind.resourceOffset));
}

void Tracker::emitRetains(uint32_t p0, uint32_t p1, std::vector<RetainEvent>& out) {
    uint32_t p = p0;
    while (p < p1) {
        if (pages[p].pendingUnbind() || pages[p].record() == kRecUnknown) {
            p++;
            continue;
        }
        const uint32_t rec = pages[p].record();
        uint32_t q = p + 1;
        while (q < p1 && !pages[q].pendingUnbind() && pages[q].record() == rec)
            q++;
        if (records[rec].memory != VK_NULL_HANDLE) {
            out.push_back(RetainEvent{id, records[rec], p, q - p});
        }
        p = q;
    }
}

bool Tracker::filterBuffer(const VkSparseMemoryBind& bind, std::vector<RetainEvent>& retainOut,
                           bool noDefer) {
    if (bind.size == 0) return false;
    if (!trackingEnabled || pages.empty() || bind.resourceOffset >= bufferSize) {
        noteUntrackedBind(bind.memory);
        return false;
    }

    const VkDeviceSize start = bind.resourceOffset;
    const VkDeviceSize end = start + std::min(bind.size, bufferSize - start);
    if (end <= start) return false;

    const auto p0 = static_cast<uint32_t>(start / pageSize);
    const uint32_t p1 = std::min<uint32_t>(static_cast<uint32_t>(divCeilU64(end, pageSize)),
                                           static_cast<uint32_t>(pages.size()));
    if (p0 >= p1) {
        noteUntrackedBind(bind.memory);
        return false;
    }

    const bool pageAligned = (start % pageSize) == 0 && (end % pageSize) == 0;
    if (pageAligned) {
        bool redundant = true;
        for (uint32_t p = p0; p < p1; ++p) {
            const uint32_t r = pages[p].record();
            if (r == kRecUnknown || !bufferMatches(records[r], bind, p)) {
                redundant = false;
                break;
            }
        }
        if (redundant) {
            if (retainedBytes != 0 || noDefer) {
                for (uint32_t p = p0; p < p1; ++p) {
                    setPendingUnbind(p, false);
                    if (noDefer) pages[p].setNoDefer(true);
                }
            }
            return true;
        }

        if (deferUnbind && bind.memory == VK_NULL_HANDLE) {
            bool canRetain = true;
            for (uint32_t p = p0; p < p1; ++p) {
                const uint32_t r = pages[p].record();
                if (r == kRecUnknown || records[r].memory == VK_NULL_HANDLE || pages[p].noDefer()) {
                    canRetain = false;
                    break;
                }
            }
            if (canRetain) {
                emitRetains(p0, p1, retainOut);
                for (uint32_t p = p0; p < p1; ++p)
                    setPendingUnbind(p, true);
                return true;
            }
        }

        const uint32_t rec = internBindRecord(bind);
        if (rec == kRecUnknown) noteUntrackedBind(bind.memory);
        for (uint32_t p = p0; p < p1; ++p)
            setRecord(p, rec, noDefer);
        return false;
    }

    const uint32_t rec = internBindRecord(bind);
    bool notedUntracked = false;
    for (uint32_t p = p0; p < p1; ++p) {
        const VkDeviceSize pageStart = static_cast<VkDeviceSize>(p) * pageSize;
        const bool fullyInside = (pageStart >= start) && (pageStart + pageSize <= end);
        const uint32_t targetRec = fullyInside ? rec : kRecUnknown;
        if (targetRec == kRecUnknown && !notedUntracked) {
            noteUntrackedBind(bind.memory);
            notedUntracked = true;
        }
        setRecord(p, targetRec, noDefer);
    }
    return false;
}

uint32_t Tracker::internBindRecord(const VkSparseMemoryBind& bind) {
    BindRecord r{};
    r.memory = bind.memory;
    r.memoryOffset = bind.memory ? bind.memoryOffset : 0;
    r.resourceOffset = bind.resourceOffset;
    r.size = bind.size;
    r.flags = bind.flags;
    r.isImageRegion = false;
    return intern(r);
}

std::optional<TileCoord> Tracker::decodeTile(uint32_t page) const {
    if (perLayerTiles == 0 || page >= pages.size()) return std::nullopt;
    const uint32_t l = page / perLayerTiles;
    const uint32_t rem = page % perLayerTiles;
    for (uint32_t m = 0; m < mips.size(); ++m) {
        const MipLayout& ml = mips[m];
        const uint32_t count = ml.tilesX * ml.tilesY * ml.tilesZ;
        if (rem < ml.pageBase + count) {
            const uint32_t idx = rem - ml.pageBase;
            return TileCoord{m, l, idx % ml.tilesX, (idx / ml.tilesX) % ml.tilesY,
                             idx / (ml.tilesX * ml.tilesY)};
        }
    }
    return std::nullopt;
}

TileGeometry Tracker::tileGeometry(const TileCoord& tile) const {
    const MipLayout& ml = mips[tile.mip];
    const uint32_t ox = tile.x * gran.width;
    const uint32_t oy = tile.y * gran.height;
    const uint32_t oz = tile.z * gran.depth;
    return TileGeometry{
        VkOffset3D{static_cast<int32_t>(ox), static_cast<int32_t>(oy), static_cast<int32_t>(oz)},
        VkExtent3D{std::max(1u, std::min(gran.width, ml.width - ox)),
                   std::max(1u, std::min(gran.height, ml.height - oy)),
                   std::max(1u, std::min(gran.depth, ml.depth - oz))}};
}

bool Tracker::filterImage(const VkSparseImageMemoryBind& bind, std::vector<RetainEvent>& retainOut,
                          bool noDefer) {
    if (!isImage || !trackingEnabled || pages.empty()) {
        noteUntrackedBind(bind.memory);
        return false;
    }
    const uint32_t mip = bind.subresource.mipLevel;
    const uint32_t layer = bind.subresource.arrayLayer;
    if (mip >= mips.size() || layer >= layerCount || bind.extent.width == 0 ||
        bind.extent.height == 0 || bind.extent.depth == 0 || bind.offset.x < 0 ||
        bind.offset.y < 0 || bind.offset.z < 0) {
        noteUntrackedBind(bind.memory);
        return false;
    }

    const MipLayout& ml = mips[mip];
    const auto x0 = static_cast<uint64_t>(bind.offset.x);
    const auto y0 = static_cast<uint64_t>(bind.offset.y);
    const auto z0 = static_cast<uint64_t>(bind.offset.z);
    const uint64_t x1 = x0 + bind.extent.width;
    const uint64_t y1 = y0 + bind.extent.height;
    const uint64_t z1 = z0 + bind.extent.depth;

    TileBox box{};
    box.layerBase = layer * perLayerTiles + ml.pageBase;
    box.tilesX = ml.tilesX;
    box.plane = ml.tilesX * ml.tilesY;
    box.tx0 = static_cast<uint32_t>(std::min<uint64_t>(ml.tilesX, x0 / gran.width));
    box.ty0 = static_cast<uint32_t>(std::min<uint64_t>(ml.tilesY, y0 / gran.height));
    box.tz0 = static_cast<uint32_t>(std::min<uint64_t>(ml.tilesZ, z0 / gran.depth));
    box.tx1 = static_cast<uint32_t>(std::min<uint64_t>(ml.tilesX, divCeilU64(x1, gran.width)));
    box.ty1 = static_cast<uint32_t>(std::min<uint64_t>(ml.tilesY, divCeilU64(y1, gran.height)));
    box.tz1 = static_cast<uint32_t>(std::min<uint64_t>(ml.tilesZ, divCeilU64(z1, gran.depth)));
    if (box.tx0 >= box.tx1 || box.ty0 >= box.ty1 || box.tz0 >= box.tz1) {
        noteUntrackedBind(bind.memory);
        return false;
    }

    BindRecord cand{};
    cand.memory = bind.memory;
    cand.memoryOffset = bind.memory ? bind.memoryOffset : 0;
    cand.isImageRegion = true;
    cand.aspectMask = bind.subresource.aspectMask ? bind.subresource.aspectMask : aspectMask;
    cand.mipLevel = mip;
    cand.arrayLayer = layer;
    cand.ox = bind.offset.x;
    cand.oy = bind.offset.y;
    cand.oz = bind.offset.z;
    cand.ew = bind.extent.width;
    cand.eh = bind.extent.height;
    cand.ed = bind.extent.depth;
    cand.flags = bind.flags;

    // Exact condition for every tile in box to be completely covered (including clamped edges).
    const bool allFull =
        (static_cast<uint64_t>(box.tx0) * gran.width >= x0) &&
        (std::min<uint64_t>(ml.width, static_cast<uint64_t>(box.tx1) * gran.width) <= x1) &&
        (static_cast<uint64_t>(box.ty0) * gran.height >= y0) &&
        (std::min<uint64_t>(ml.height, static_cast<uint64_t>(box.ty1) * gran.height) <= y1) &&
        (static_cast<uint64_t>(box.tz0) * gran.depth >= z0) &&
        (std::min<uint64_t>(ml.depth, static_cast<uint64_t>(box.tz1) * gran.depth) <= z1);

    const uint32_t cTilesX = box.tx1 - box.tx0;
    const uint32_t cTilesY = box.ty1 - box.ty0;
    if (allFull && box.allOf([&](uint32_t idx, uint32_t tx, uint32_t ty, uint32_t tz) {
            const uint32_t r = pages[idx].record();
            return r != kRecUnknown &&
                   (records[r] == cand || imageMatches(records[r], cand, box.tx0, box.ty0, box.tz0,
                                                       cTilesX, cTilesY, tx, ty, tz));
        })) {
        if (retainedBytes != 0 || noDefer) {
            box.forEach([&](uint32_t idx, uint32_t, uint32_t, uint32_t) {
                setPendingUnbind(idx, false);
                if (noDefer) pages[idx].setNoDefer(true);
            });
        }
        return true;
    }

    if (deferUnbind && bind.memory == VK_NULL_HANDLE && allFull) {
        const bool canRetain = box.allOf([&](uint32_t idx, uint32_t, uint32_t, uint32_t) {
            const PageState ps = pages[idx];
            const uint32_t r = ps.record();
            return r != kRecUnknown && records[r].memory != VK_NULL_HANDLE && !ps.noDefer();
        });
        if (canRetain) {
            for (uint32_t tz = box.tz0; tz < box.tz1; ++tz) {
                for (uint32_t ty = box.ty0; ty < box.ty1; ++ty) {
                    const uint32_t rowStart = box.rowBase(ty, tz) + box.tx0;
                    emitRetains(rowStart, rowStart + cTilesX, retainOut);
                }
            }
            box.forEach(
                [&](uint32_t idx, uint32_t, uint32_t, uint32_t) { setPendingUnbind(idx, true); });
            return true;
        }
    }

    const uint32_t rec = intern(cand);
    if (allFull) {
        if (rec == kRecUnknown) noteUntrackedBind(bind.memory);
        box.forEach(
            [&](uint32_t idx, uint32_t, uint32_t, uint32_t) { setRecord(idx, rec, noDefer); });
    } else {
        bool notedUntracked = false;
        box.forEach([&](uint32_t idx, uint32_t tx, uint32_t ty, uint32_t tz) {
            const uint32_t targetRec =
                tileFullyCovered(ml, gran, x0, y0, z0, x1, y1, z1, tx, ty, tz) ? rec : kRecUnknown;
            if (targetRec == kRecUnknown && !notedUntracked) {
                noteUntrackedBind(bind.memory);
                notedUntracked = true;
            }
            setRecord(idx, targetRec, noDefer);
        });
    }
    return false;
}

bool Tracker::filterOpaque(const VkSparseMemoryBind& bind) {
    if (bind.size == 0) return false;
    if (!isImage || !trackingEnabled || tileByteSize == 0 ||
        (bind.flags & VK_SPARSE_MEMORY_BIND_METADATA_BIT) != 0 ||
        (bind.resourceOffset % tileByteSize) != 0 || (bind.size % tileByteSize) != 0) {
        noteUntrackedBind(bind.memory);
        return false;
    }
    const uint64_t pageCount = bind.size / tileByteSize;
    if (pageCount == 0 || pageCount > kMaxOpaqueBindPages ||
        opaquePages.size() + pageCount > kMaxOpaquePages) {
        noteUntrackedBind(bind.memory);
        return false;
    }

    const uint64_t basePage = bind.resourceOffset / tileByteSize;
    const VkDeviceSize memBase = bind.memory ? bind.memoryOffset : 0;
    bool redundant = true;
    for (uint64_t k = 0; k < pageCount; ++k) {
        auto it = opaquePages.find(basePage + k);
        if (it == opaquePages.end() || it->second.memory != bind.memory ||
            it->second.flags != bind.flags ||
            (bind.memory != VK_NULL_HANDLE &&
             it->second.memoryOffset != memBase + k * tileByteSize)) {
            redundant = false;
            break;
        }
    }
    if (redundant) return true;

    for (uint64_t k = 0; k < pageCount; ++k) {
        OpaquePage& op = opaquePages[basePage + k];
        const VkDeviceMemory oldMem = op.memory;
        const VkDeviceMemory newMem = bind.memory;
        if (oldMem != newMem) {
            if (newMem != VK_NULL_HANDLE) addMemRef(keyOf(newMem));
            if (oldMem != VK_NULL_HANDLE) subMemRef(keyOf(oldMem));
        }
        op.memory = newMem;
        op.memoryOffset = newMem ? (memBase + k * tileByteSize) : 0;
        op.flags = bind.flags;
    }
    return false;
}

void Tracker::markReleasedTile(uint32_t page, uint32_t mip, uint32_t layer) {
    if (page >= pages.size()) return;
    setRecord(page, internUnboundTile(mip, layer), false);
}

void Tracker::markReleased(uint32_t page) {
    if (page >= pages.size()) return;
    if (isImage) {
        if (const auto tile = decodeTile(page)) markReleasedTile(page, tile->mip, tile->layer);
        return;
    }
    const VkDeviceSize fullSize = std::max(bufferSize, pages.size() * pageSize);
    setRecord(page, internUnboundBuffer(0, fullSize, 0), false);
}

void Tracker::setPendingUnbind(uint32_t page, bool val) {
    if (pages[page].pendingUnbind() == val) return;
    pages[page].setPendingUnbind(val);
    if (val)
        retainedBytes += pageByteSize();
    else
        retainedBytes -= pageByteSize();
}

void Tracker::addMemRef(MemoryKey key) {
    uint32_t& count = memPages[key];
    if (count++ == 0 && sink) sink->attachMemory(key);
}

void Tracker::subMemRef(MemoryKey key) {
    auto it = memPages.find(key);
    if (it == memPages.end()) return;
    if (--it->second == 0) {
        memPages.erase(it);
        if (sink) sink->detachMemory(key);
    }
}

void Tracker::noteUntrackedBind(VkDeviceMemory memory) {
    hasUntrackedBinds = true;
    if (memory != VK_NULL_HANDLE && sink) sink->markUncacheable(keyOf(memory));
}

void Tracker::invalidateAll() {
    hasUntrackedBinds = true;
    // Pin memories from pages that already had a deferred unbind: the app
    // considers them unbound and may free them before this resource dies.
    if (sink) {
        for (const PageState& ps : pages) {
            const uint32_t r = ps.record();
            if (!ps.pendingUnbind() || r == kRecUnknown) continue;
            const VkDeviceMemory mem = records[r].memory;
            if (mem == VK_NULL_HANDLE) continue;
            const MemoryKey key = keyOf(mem);
            if (!std::ranges::contains(errorPinnedMems, key)) {
                errorPinnedMems.push_back(key);
                sink->attachMemory(key);
            }
        }
        for (const auto& entry : memPages)
            sink->markUncacheable(entry.first);
    }
    for (uint32_t p = 0; p < pages.size(); ++p)
        setRecord(p, kRecUnknown, false);
    for (const auto& entry : opaquePages) {
        if (entry.second.memory != VK_NULL_HANDLE) subMemRef(keyOf(entry.second.memory));
    }
    opaquePages.clear();
}

// Only writer of a page's record, so memory counts and retainedBytes stay exact.
void Tracker::setRecord(uint32_t page, uint32_t rec, bool noDefer) {
    if (page >= pages.size()) return;
    const PageState prev = pages[page];
    const uint32_t old = prev.record();
    const VkDeviceMemory oldMem = old == kRecUnknown ? VK_NULL_HANDLE : records[old].memory;
    const VkDeviceMemory newMem = rec == kRecUnknown ? VK_NULL_HANDLE : records[rec].memory;
    if (oldMem != newMem) {
        if (newMem != VK_NULL_HANDLE) addMemRef(keyOf(newMem));
        if (oldMem != VK_NULL_HANDLE) subMemRef(keyOf(oldMem));
    }
    pages[page].packed = (rec & kRecMask) | (noDefer ? kPageFlagNoDefer : 0u);
    if (prev.pendingUnbind()) retainedBytes -= pageByteSize();
}

void Tracker::releaseMemRefs() {
    if (sink) {
        for (const auto& entry : memPages)
            sink->detachMemory(entry.first);
        for (MemoryKey key : errorPinnedMems)
            sink->detachMemory(key);
    }
    memPages.clear();
    errorPinnedMems.clear();
}

uint32_t Tracker::pagesFor(MemoryKey key) const {
    auto it = memPages.find(key);
    return it == memPages.end() ? 0 : it->second;
}

} // namespace vktuning
