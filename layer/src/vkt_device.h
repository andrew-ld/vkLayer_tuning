// vkt_device.h -- per-device state and the deferred deallocation policy.
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <shared_mutex>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include "vkt_clock.h"
#include "vkt_config.h"
#include "vkt_constants.h"
#include "vkt_driver.h"
#include "vkt_hud_gpu.h"
#include "vkt_swapchain.h"
#include "vkt_sync.h"
#include "vkt_tracker.h"
#include "vkt_util.h"
#include "vkt_util_containers.h"
#include "vkt_util_lock.h"
#include "vkt_util_vk.h"
#include "vkt_vk_raii.h"

namespace vktuning {

struct MemLive {};

struct MemQuarantinedDevicePool {
    OwnedQuarantinedMemory owned;
    uint64_t stamp = 0;
    bool sparseQuarantined = false;
    bool inPool = true;
    bool dirty = false;
};

struct MemQuarantinedHostPool {
    OwnedQuarantinedMemory owned;
    bool inPool = true;
    bool dirty = false;
};

struct MemQuarantinedNonCacheable {
    OwnedQuarantinedMemory owned;
    uint64_t stamp = 0;
    bool sparseQuarantined = false;
};

using MemoryState = std::variant<MemLive, MemQuarantinedDevicePool, MemQuarantinedHostPool,
                                 MemQuarantinedNonCacheable>;

struct MemoryRec {
    VkDeviceMemory handle = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    uint32_t typeIndex = 0;
    uint32_t allocFlags = 0;
    uint32_t priorityBits = kDefaultPriorityBits;
    uint32_t bdaAlignment = 0;
    bool sparse = false;             // has been referenced by a sparse bind
    bool cacheable = false;          // may be handed back out from the reuse pool
    bool hostMapped = false;         // currently host-mapped from app's perspective
    bool everHostMapped = false;     // mapped at least once by the app (CPU staging indicator)
    bool countedAsHostAlloc = false; // included in stats.memHostAllocs for this allocation lifetime
    bool noPersistentMap = false;    // opted out of persistent map (placed/special flags or failed)
    void* persistentBase = nullptr;  // layer-held full-range (0, VK_WHOLE_SIZE) CPU mapping
    std::optional<vk::AllocationCallbacks> alloc;
    MemoryState state{MemLive{}};

    [[nodiscard]] bool isLive() const noexcept { return std::holds_alternative<MemLive>(state); }
    [[nodiscard]] bool isQuarantined() const noexcept { return !isLive(); }
    [[nodiscard]] bool inHostPool() const noexcept {
        return std::holds_alternative<MemQuarantinedHostPool>(state);
    }
    [[nodiscard]] bool hasCustomAlloc() const noexcept { return alloc.has_value(); }
    [[nodiscard]] uint64_t quarantineStamp() const noexcept {
        if (const auto* d = std::get_if<MemQuarantinedDevicePool>(&state)) return d->stamp;
        if (const auto* n = std::get_if<MemQuarantinedNonCacheable>(&state)) return n->stamp;
        return 0;
    }
};

struct PoolKey {
    uint32_t typeIndex = 0;
    uint32_t flags = 0;
    uint32_t priorityBits = kDefaultPriorityBits;
    uint32_t bdaAlignment = 0;
    bool operator==(const PoolKey&) const = default;
};

struct PoolKeyHash {
    size_t operator()(const PoolKey& k) const {
        uint64_t h = static_cast<uint64_t>(k.typeIndex) * 0xC2B2AE3D27D4EB4Full;
        h ^= static_cast<uint64_t>(k.flags) * 0x165667B19E3779F9ull;
        h ^= static_cast<uint64_t>(k.priorityBits) * 0x85EBCA77C2B2AE63ull;
        h ^= static_cast<uint64_t>(k.bdaAlignment) * 0x27D4EB2F165667C5ull;
        return mix64(h);
    }
};

using PoolSizeMap = std::map<VkDeviceSize, std::deque<VkDeviceMemory>>;

struct ImageDesc {
    VkImageCreateInfo ci{};
    VkExtent3D gran{0, 0, 0};
    VkDeviceSize tileByteSize = kImageTileEstimate;
    uint32_t aspectMask = 0;
    uint64_t hash = 0;
    bool cacheable = false;
    bool trackable = false;
    bool hasCompressionControl = false;
    uint32_t compressionFlags = 0;
    std::vector<uint32_t> queueFamilies;
    std::vector<VkFormat> viewFormats;
    std::vector<uint32_t> compressionFixedRateFlags;
};

struct BufferDesc {
    VkBufferCreateInfo ci{};
    VkDeviceSize alignment = kBufferPageSize;
    VkDeviceSize memSize = 0;
    uint32_t bdaAlignment = 0;
    uint64_t hash = 0;
    bool cacheable = false;
    std::vector<uint32_t> queueFamilies;
};

struct CachedImage {
    OwnedImage handle;
    ImageDesc desc;
};

struct CachedBuffer {
    OwnedBuffer handle;
    BufferDesc desc;
};

struct CachedRes {
    uint64_t seq = 0;
    std::variant<std::monostate, CachedImage, CachedBuffer> payload;

    [[nodiscard]] bool live() const noexcept {
        return !std::holds_alternative<std::monostate>(payload);
    }
    [[nodiscard]] uint64_t hash() const noexcept {
        if (const auto* img = std::get_if<CachedImage>(&payload)) return img->desc.hash;
        if (const auto* buf = std::get_if<CachedBuffer>(&payload)) return buf->desc.hash;
        return 0;
    }
};

struct RetainedRange {
    TrackerId trackerId{};
    BindRecord expected;
    uint32_t firstPage = 0;
    uint32_t pageCount = 0;
    uint64_t stamp = 0;
    std::optional<ClockSlot> queueSlot;
};

// Keeps memory and resource handles alive until the release vkQueueBindSparse
// fence has signaled (and for memory, every submit <= stamp completed).
struct PendingRelease {
    OwnedFence fence;
    std::optional<ClockSlot> queueSlot;
    uint64_t stamp = 0;
    bool fenceSignaled = false;
    std::vector<MemoryKey> memKeys;
    std::vector<BufferKey> bufferKeys;
    std::vector<ImageKey> imageKeys;
    std::vector<TrackerId> trackerIds;
};

using DeferredResDestroy = std::variant<AllocOwnedImage, AllocOwnedBuffer>;

// Per-thread stripe for hot-path counters so concurrent threads do not bounce
// one shared cache line on every bind or allocation.
struct alignas(64) HotStatStripe {
    std::atomic<uint64_t> memAllocs{0};
    std::atomic<uint64_t> memFrees{0};
    std::atomic<uint64_t> sparseCalls{0};
    std::atomic<uint64_t> sparseSubmitted{0};
    std::atomic<uint64_t> sparseSkipped{0};
    std::atomic<uint64_t> sparseFastPath{0};
    std::atomic<uint64_t> sparseOpsDropped{0};
    std::atomic<uint64_t> sparseOpsIn{0};
};
static_assert(sizeof(HotStatStripe) == 64, "HotStatStripe must fit in one cache line");

// Atomics: the statistics line is written from the present thread.
struct Stats {
    static constexpr uint32_t kStripes = 16;
    std::array<HotStatStripe, kStripes> hot{};

    static uint32_t stripeIndex() {
        static std::atomic<uint32_t> nextId{0};
        thread_local const uint32_t id =
            nextId.fetch_add(1, std::memory_order_relaxed) & (kStripes - 1);
        return id;
    }
    HotStatStripe& local() { return hot[stripeIndex()]; }

    // Memory pool & quarantine (mem.*)
    std::atomic<uint64_t> memUncacheable{0};
    std::atomic<uint64_t> memPoolHits{0};
    std::atomic<uint64_t> memPoolBestFit{0};
    std::atomic<VkDeviceSize> memPoolHitBytes{0};
    std::atomic<uint64_t> memPooled{0};
    std::atomic<uint64_t> memEvicted{0};
    std::atomic<VkDeviceSize> memEvictedBytes{0};
    std::atomic<uint64_t> memEvictBatches{0};
    std::atomic<uint64_t> memEvictMulti{0};
    std::atomic<uint64_t> memEvictMaxBatch{0};
    std::atomic<uint64_t> memEvictDeferred{0};
    std::atomic<uint64_t> memOomRetries{0};
    std::atomic<VkDeviceSize> memPoolPeakBytes{0};
    std::atomic<uint64_t> memMaps{0};
    std::atomic<uint64_t> memMapHits{0};
    std::atomic<uint64_t> memUnmapSkipped{0};
    std::atomic<uint64_t> memHostAllocs{0};
    std::atomic<uint64_t> memHostPoolHits{0};
    std::atomic<uint64_t> memHostPooled{0};
    std::atomic<VkDeviceSize> memHostPeakBytes{0};

    // Fence handle pooling (sync.*)
    std::atomic<uint64_t> fenceCreates{0};
    std::atomic<uint64_t> fencePoolHits{0};
    std::atomic<uint64_t> fencePooled{0};
    std::atomic<uint64_t> fencePoolPeak{0};

    // Sparse bind filtering, coalescing & deferred unbinds (sparse.*)
    std::atomic<uint64_t> sparseOpsCoalesced{0};
    std::atomic<uint64_t> sparseUnbindsDeferred{0};
    std::atomic<uint64_t> sparseRelBatches{0};
    std::atomic<uint64_t> sparseRelOps{0};
    std::atomic<uint64_t> sparseRelTiles{0};
    std::atomic<VkDeviceSize> sparseRelBytes{0};
    std::atomic<uint64_t> sparseRelDeferred{0};
    std::atomic<uint64_t> sparseRelWaits{0};
    std::atomic<uint64_t> sparseCompactions{0};
    std::atomic<VkDeviceSize> sparseRetainedPeakBytes{0};

    // Sparse resource cache & tracker health (res.*)
    std::atomic<uint64_t> resCreates{0};
    std::atomic<uint64_t> resDestroys{0};
    std::atomic<uint64_t> resCacheHits{0};
    std::atomic<uint64_t> resDestroyDeferred{0};
    std::atomic<uint64_t> resCached{0};
    std::atomic<uint64_t> resCachedPeak{0};
    std::atomic<uint64_t> resTrackerMissing{0};
    std::atomic<uint64_t> resTrackerInvalidations{0};
};

// Compile-time lock hierarchy tags for DeviceState:
//   DeviceLock(1) -> TrackerMapLock(2) -> TrackerLock(3) -> MemoryLock(4).
struct DeviceLock {
    static constexpr uint32_t kLevel = 1;
};
struct TrackerMapLock {
    static constexpr uint32_t kLevel = 2;
};
struct MemoryLock {
    static constexpr uint32_t kLevel = 4;
};

// Memory pool, host staging pool, and quarantine tracking (guarded by mem.mtx;
// pool/quarantine mutations also hold ds.mtx).
struct MemoryPoolState {
    // Lock-free atomic mirrors read before acquiring ds.mtx or mem.mtx.
    alignas(64) std::atomic<VkDeviceSize> quarantineBytes{0};
    std::atomic<VkDeviceSize> hostPoolBytes{0};
    std::atomic<uint32_t> sparseQuarantineCount{0};
    std::atomic<uint32_t> customAllocCount{0};
    std::atomic<uint32_t> nonCacheableCount{0};
    std::atomic<uint32_t> dirtyPoolCount{0}; // pooled quarantined memories flipped non-cacheable

    // Separate from ds.mtx so bind filtering never blocks on device coordination.
    alignas(64) TaggedMutex<MemoryLock> mtx;

    // Live and quarantined allocations, kept alive until provably unused.
    HandleMap<MemoryKey, MemoryRec> records VKT_GUARDED_BY(mtx);
    // Trackers + in-flight release batches holding at least one ref per memory.
    HandleMap<MemoryKey, uint32_t> trackers VKT_GUARDED_BY(mtx);
    std::unordered_map<PoolKey, PoolSizeMap, PoolKeyHash> pools VKT_GUARDED_BY(mtx);
    std::vector<VkDeviceMemory> quarantine VKT_GUARDED_BY(mtx);
    // Host-visible staging allocations kept mapped in CPU VA space under hostPool.budget.
    std::vector<VkDeviceMemory> hostQuarantine VKT_GUARDED_BY(mtx);
    // Non-cacheable quarantined memories waiting solely to be freed, kept
    // separate so eviction does not scan cacheable quarantine entries.
    std::vector<VkDeviceMemory> nonCacheableQuarantine VKT_GUARDED_BY(mtx);
    // Tombstones in `quarantine` / `hostQuarantine` left by reused handles; drives compaction.
    uint32_t quarantineStale VKT_GUARDED_BY(mtx) = 0;
    uint32_t hostQuarantineStale VKT_GUARDED_BY(mtx) = 0;
};

// Sparse bind trackers, deferred unbinds, and fence-gated release batches.
struct SparseBindState {
    // Read-mostly flag isolated from mutable locks and counters.
    alignas(64) std::atomic<bool> active{false};

    // Lock-free atomic mirrors read before acquiring ds.mtx.
    alignas(64) std::atomic<VkDeviceSize> retainedBytesAtomic{0};
    std::atomic<uint32_t> pendingReleaseCount{0};
    std::atomic<uint32_t> releaseBusyCount{0};

    // Shared-read lock for imageTrackers/bufferTrackers so concurrent binds
    // resolve trackers without taking ds.mtx.
    alignas(64) TaggedMutex<TrackerMapLock, std::shared_mutex> trackerMtx;

    // Binding state: one tracker per live sparse resource.
    HandleMap<ImageKey, std::unique_ptr<Tracker>> imageTrackers VKT_GUARDED_BY(trackerMtx);
    HandleMap<BufferKey, std::unique_ptr<Tracker>> bufferTrackers VKT_GUARDED_BY(trackerMtx);
    HandleMap<TrackerId, Tracker*> trackerById;
    // Tiles the application unbound but the layer kept mapped.
    std::vector<RetainedRange> retained;
    // In-flight release unbinds whose memories and handles stay pinned until safe.
    std::vector<PendingRelease> pendingReleases;
    std::vector<PendingRelease> freePendingReleases;
    std::vector<OwnedFence> freeReleaseFences;
    HandleMap<BufferKey, uint32_t> releaseBusyBuffers;
    HandleMap<ImageKey, uint32_t> releaseBusyImages;
    std::condition_variable releaseCv;
    uint32_t activeReleaseSubmits = 0;
    uint64_t nextTrackerId = 0;
    VkDeviceSize retainedBytes = 0;
};

// Sparse image/buffer descriptors, deferred destroys, and resurrection cache.
// Guarded by DeviceState::mtx.
struct ResourceCacheState {
    HandleMap<ImageKey, ImageDesc> images;
    HandleMap<BufferKey, BufferDesc> buffers;
    std::vector<DeferredResDestroy> deferredDestroys;

    // Destroyed sparse resources, kept for an identical recreate.
    std::vector<CachedRes> cache;
    HandleMultiMap<uint64_t, size_t> cacheIndex; // create-info hash -> slot
    std::vector<size_t> cacheFree;
    std::deque<std::pair<size_t, uint64_t>> cacheFifo; // (slot, seq) FIFO eviction queue
    uint64_t nextCacheSeq = 0;
};

struct DeviceInit {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    Config cfg{};
    DriverFns drv{};
    PFN_vkGetDeviceProcAddr nextGDPA = nullptr;
    PFN_vkSetDeviceLoaderData setDeviceLoaderData = nullptr;
    std::vector<QueueKind> queueFamilyKinds;
    std::vector<VkQueueFlags> queueFamilyFlags;
    std::vector<bool> queueFamilyCanTimestamp;
    uint32_t deviceLocalTypeMask = 0;
    uint32_t hostVisibleTypeMask = 0;
    uint32_t lazilyAllocatedTypeMask = 0;
    VkDeviceSize nonCoherentAtomSize = 0;
    bool pageableMemoryEnabled = false;
    bool zeroInitControlEnabled = false;
    PacerDeviceCaps pacerCaps{};
};

struct DeviceState : public MemRefSink {
    explicit DeviceState(DeviceInit init = {})
        : instance(init.instance), phys(init.phys), device(init.device), cfg(std::move(init.cfg)),
          drv(init.drv), vkDisp(VkLayerDispatch::fromDriver(drv)), nextGDPA(init.nextGDPA),
          setDeviceLoaderData(init.setDeviceLoaderData),
          queueFamilyKinds(std::move(init.queueFamilyKinds)),
          queueFamilyFlags(std::move(init.queueFamilyFlags)),
          queueFamilyCanTimestamp(std::move(init.queueFamilyCanTimestamp)),
          deviceLocalTypeMask(init.deviceLocalTypeMask),
          hostVisibleTypeMask(init.hostVisibleTypeMask),
          lazilyAllocatedTypeMask(init.lazilyAllocatedTypeMask),
          nonCoherentAtomSize(init.nonCoherentAtomSize),
          pageableMemoryEnabled(init.pageableMemoryEnabled),
          zeroInitControlEnabled(init.zeroInitControlEnabled), pacer(init.pacerCaps) {
        clock.init(&drv, device);
        if (cfg.pacer.enabled && pacer.caps.supported) pacer.gpuTracker.setEnabled(true);
    }
    ~DeviceState() override;

    const VkInstance instance;
    const VkPhysicalDevice phys;
    const VkDevice device;
    const Config cfg;
    const DriverFns drv;
    const VkLayerDispatch vkDisp;
    const PFN_vkGetDeviceProcAddr nextGDPA;
    const PFN_vkSetDeviceLoaderData setDeviceLoaderData;
    const std::vector<QueueKind> queueFamilyKinds;
    const std::vector<VkQueueFlags> queueFamilyFlags;
    const std::vector<bool> queueFamilyCanTimestamp;
    const uint32_t deviceLocalTypeMask;
    const uint32_t hostVisibleTypeMask;
    const uint32_t lazilyAllocatedTypeMask;
    const VkDeviceSize nonCoherentAtomSize;
    const bool pageableMemoryEnabled;
    const bool zeroInitControlEnabled;

    SafetyClock clock;
    // Device-wide coordination lock (level 1 in lock hierarchy above).
    alignas(64) TaggedMutex<DeviceLock> mtx VKT_ACQUIRED_BEFORE(sparse.trackerMtx, mem.mtx);

    // Presents seen, one per frame; drives the periodic statistics line.
    std::atomic<uint64_t> frames{0};
    // Lock-free mirror of res.deferredDestroys.size().
    std::atomic<uint32_t> deferredDestroyCount{0};
    Stats stats;
    MemoryPoolState mem;
    SparseBindState sparse;
    ResourceCacheState res VKT_GUARDED_BY(mtx);
    SyncDeviceState sync;
    PacerDeviceState pacer;
    std::unique_ptr<HudDeviceState> hud;

    void attachMemory(MemoryKey key) override VKT_EXCLUDES(mem.mtx);
    void detachMemory(MemoryKey key) override VKT_EXCLUDES(mem.mtx);
    void markUncacheable(MemoryKey key) override VKT_EXCLUDES(mem.mtx);

    [[nodiscard]] vk::Device vkDevice() const noexcept { return vk::Device{device}; }
};

using DevicePtr = std::unique_ptr<DeviceState>;

[[nodiscard]] DevicePtr deviceCreate(DeviceInit init, const VkDeviceCreateInfo* ci);
void deviceReport(DeviceState& ds);
void deviceWaitIdle(DeviceState& ds) VKT_EXCLUDES(ds.mtx, ds.mem.mtx);
void deviceQueueWaitIdle(DeviceState& ds, ClockSlot clockSlot) VKT_EXCLUDES(ds.mtx, ds.mem.mtx);

VkResult dAllocateMemory(DeviceState& ds, const VkMemoryAllocateInfo* info,
                         const VkAllocationCallbacks* alloc, VkDeviceMemory* out)
    VKT_EXCLUDES(ds.mtx, ds.mem.mtx);
void dFreeMemory(DeviceState& ds, VkDeviceMemory memory, const VkAllocationCallbacks* alloc)
    VKT_EXCLUDES(ds.mtx, ds.mem.mtx);
VkResult dMapMemory(DeviceState& ds, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size,
                    VkMemoryMapFlags flags, void** ppData) VKT_EXCLUDES(ds.mem.mtx);
void dUnmapMemory(DeviceState& ds, VkDeviceMemory memory) VKT_EXCLUDES(ds.mem.mtx);
VkResult dMapMemory2(DeviceState& ds, const VkMemoryMapInfoKHR* info, void** ppData,
                     ExtPreference pref) VKT_EXCLUDES(ds.mem.mtx);
VkResult dUnmapMemory2(DeviceState& ds, const VkMemoryUnmapInfoKHR* info, ExtPreference pref)
    VKT_EXCLUDES(ds.mem.mtx);
void dSetDeviceMemoryPriorityEXT(DeviceState& ds, VkDeviceMemory memory, float priority)
    VKT_EXCLUDES(ds.mem.mtx);
VkResult dCreateImage(DeviceState& ds, const VkImageCreateInfo* ci,
                      const VkAllocationCallbacks* alloc, VkImage* out)
    VKT_EXCLUDES(ds.mtx, ds.sparse.trackerMtx);
void dDestroyImage(DeviceState& ds, VkImage image, const VkAllocationCallbacks* alloc)
    VKT_EXCLUDES(ds.mtx, ds.sparse.trackerMtx);
VkResult dCreateBuffer(DeviceState& ds, const VkBufferCreateInfo* ci,
                       const VkAllocationCallbacks* alloc, VkBuffer* out)
    VKT_EXCLUDES(ds.mtx, ds.sparse.trackerMtx);
void dDestroyBuffer(DeviceState& ds, VkBuffer buffer, const VkAllocationCallbacks* alloc)
    VKT_EXCLUDES(ds.mtx, ds.sparse.trackerMtx);
VkResult dQueueBindSparse(DeviceState& ds, VkQueue queue, ClockSlot clockSlot,
                          uint32_t bindInfoCount, const VkBindSparseInfo* pBindInfo, VkFence fence)
    VKT_EXCLUDES(ds.mtx, ds.sparse.trackerMtx, ds.mem.mtx);
// Submits the retained unbinds the budget can no longer hold, on `queue`.
void releaseRetained(DeviceState& ds, VkQueue queue, ClockSlot clockSlot)
    VKT_EXCLUDES(ds.mtx, ds.sparse.trackerMtx, ds.mem.mtx);

} // namespace vktuning
