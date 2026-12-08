// vkt_device.h -- per-device state and the deferred deallocation policy.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <utility>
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

namespace vktuning {

struct MemoryRec {
    VkDeviceMemory handle = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    uint32_t typeIndex = 0;
    uint32_t allocFlags = 0;
    uint32_t priorityBits = kDefaultPriorityBits;
    uint32_t bdaAlignment = 0;
    bool sparse = false;             // has been referenced by a sparse bind
    bool quarantined = false;        // freed by app, still owned by the layer
    bool sparseQuarantined = false;  // quarantined entry awaiting GPU safety clock
    bool cacheable = false;          // may be handed back out from the reuse pool
    bool inPool = false;             // currently indexed in ds->pools
    bool dirtyPool = false;          // flipped to !cacheable while quarantined in ds->quarantine
    bool customAlloc = false;        // allocated with application VkAllocationCallbacks
    bool hostMapped = false;         // currently host-mapped from app's perspective
    bool everHostMapped = false;     // mapped at least once by the app (CPU staging indicator)
    bool countedAsHostAlloc = false; // included in stats.memHostAllocs for this allocation lifetime
    bool noPersistentMap = false;    // opted out of persistent map (placed/special flags or failed)
    bool inHostPool = false;         // quarantined inside host-visible staging pool
    void* persistentBase = nullptr;  // layer-held full-range (0, VK_WHOLE_SIZE) CPU mapping
    uint64_t stamp = 0;
    bool hasAlloc = false;
    VkAllocationCallbacks alloc{};
};

struct PoolKey {
    uint32_t typeIndex = 0;
    uint32_t flags = 0;
    uint32_t priorityBits = kDefaultPriorityBits;
    uint32_t bdaAlignment = 0;
    bool operator==(const PoolKey& o) const {
        return typeIndex == o.typeIndex && flags == o.flags && priorityBits == o.priorityBits &&
               bdaAlignment == o.bdaAlignment;
    }
};

struct PoolKeyHash {
    size_t operator()(const PoolKey& k) const {
        uint64_t h = uint64_t(k.typeIndex) * 0xC2B2AE3D27D4EB4Full;
        h ^= uint64_t(k.flags) * 0x165667B19E3779F9ull;
        h ^= uint64_t(k.priorityBits) * 0x85EBCA77C2B2AE63ull;
        h ^= uint64_t(k.bdaAlignment) * 0x27D4EB2F165667C5ull;
        return size_t(mix64(h));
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

struct CachedRes {
    bool isImage = false;
    VkImage image = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    uint64_t seq = 0;
    ImageDesc imageDesc;
    BufferDesc bufferDesc;
};

struct RetainedRange {
    uint64_t trackerId = 0;
    BindRecord expected;
    uint32_t firstPage = 0;
    uint32_t pageCount = 0;
    uint64_t stamp = 0;
    int queueSlot = -1;
};

// Keeps memory and resource handles alive until the release vkQueueBindSparse
// fence has signaled (and for memory, every submit <= stamp completed).
struct PendingRelease {
    VkFence fence = VK_NULL_HANDLE;
    int queueSlot = -1;
    uint64_t stamp = 0;
    bool fenceSignaled = false;
    std::vector<uint64_t> memKeys;
    std::vector<uint64_t> bufferKeys;
    std::vector<uint64_t> imageKeys;
    std::vector<uint64_t> trackerIds;
};

struct DeferredResDestroy {
    bool isImage = false;
    VkImage image = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    bool hasAlloc = false;
    VkAllocationCallbacks alloc{};
};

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
    HotStatStripe hot[kStripes];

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

struct DeviceState : public MemRefSink {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    Config cfg;
    DriverFns drv;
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

    // Read-mostly flags isolated from mutable locks and counters.
    alignas(64) std::atomic<bool> sparseActive{false};
    std::atomic<uint32_t> customAllocCount{0};

    // Fast-path atomic mirrors read lock-free before acquiring ds->mtx.
    alignas(64) std::atomic<VkDeviceSize> quarantineBytes{0};
    std::atomic<VkDeviceSize> hostPoolBytes{0};
    std::atomic<uint32_t> sparseQuarantineCount{0};
    std::atomic<VkDeviceSize> retainedBytesAtomic{0};
    std::atomic<uint32_t> pendingReleaseCount{0};
    std::atomic<uint32_t> releaseBusyCount{0};
    std::atomic<uint32_t> deferredDestroyCount{0};
    std::atomic<uint32_t> nonCacheableCount{0};
    std::atomic<uint32_t> dirtyPoolCount{0}; // pooled quarantined memories flipped non-cacheable

    SafetyClock clock;
    alignas(64) std::mutex mtx;
    // Shared-read lock for imageTrackers/bufferTrackers so concurrent binds
    // resolve trackers without taking ds->mtx.  Lock order: mtx -> trackerMtx -> t->mtx -> memMtx.
    alignas(64) std::shared_mutex trackerMtx;
    // Guards `mem` and `memTrackers`, so bind filtering never holds mtx.
    alignas(64) std::mutex memMtx;

    // Freed sparse memory, kept alive until it is provably unused.
    std::unordered_map<uint64_t, MemoryRec> mem;
    // Trackers + in-flight release batches holding at least one ref per memory.
    std::unordered_map<uint64_t, uint32_t> memTrackers;
    std::unordered_map<PoolKey, PoolSizeMap, PoolKeyHash> pools;
    std::vector<VkDeviceMemory> quarantine;
    // Host-visible staging allocations kept mapped in CPU VA space under hostPoolBudget.
    std::vector<VkDeviceMemory> hostQuarantine;
    // Non-cacheable quarantined memories waiting solely to be freed, kept
    // separate so eviction does not scan cacheable quarantine entries.
    std::vector<VkDeviceMemory> nonCacheableQuarantine;

    // Binding state: one tracker per live sparse resource.
    std::unordered_map<uint64_t, std::unique_ptr<Tracker>> imageTrackers;
    std::unordered_map<uint64_t, std::unique_ptr<Tracker>> bufferTrackers;
    std::unordered_map<uint64_t, Tracker*> trackerById;
    std::unordered_map<uint64_t, ImageDesc> images;
    std::unordered_map<uint64_t, BufferDesc> buffers;
    // Tiles the application unbound but the layer kept mapped.
    std::vector<RetainedRange> retained;
    // In-flight release unbinds whose memories and handles stay pinned until safe.
    std::vector<PendingRelease> pendingReleases;
    std::vector<PendingRelease> freePendingReleases;
    std::vector<VkFence> freeReleaseFences;
    std::unordered_map<uint64_t, uint32_t> releaseBusyBuffers;
    std::unordered_map<uint64_t, uint32_t> releaseBusyImages;
    std::vector<DeferredResDestroy> deferredResDestroys;
    std::condition_variable releaseCv;
    uint32_t activeReleaseSubmits = 0;

    // Destroyed sparse resources, kept for an identical recreate.
    std::vector<CachedRes> cache;
    std::unordered_multimap<uint64_t, size_t> cacheIndex; // create-info hash -> slot
    std::vector<size_t> cacheFree;
    std::deque<std::pair<size_t, uint64_t>> cacheFifo; // (slot, seq) FIFO eviction queue
    uint64_t nextCacheSeq = 0;

    uint64_t nextTrackerId = 0;
    // Tombstones in `quarantine` / `hostQuarantine` left by reused handles; drives compaction.
    uint32_t quarantineStale = 0;
    uint32_t hostQuarantineStale = 0;
    VkDeviceSize retainedBytes = 0;
    // Presents seen, one per frame; drives the periodic statistics line.
    std::atomic<uint64_t> frames{0};
    Stats stats;
    SyncDeviceState sync;
    PacerDeviceState pacer;
    std::unique_ptr<HudDeviceState> hud;

    void attachMemory(uint64_t key) override;
    void detachMemory(uint64_t key) override;
    void markUncacheable(uint64_t key) override;
};

void deviceDestroy(DeviceState* ds);

// Runs the layer-side teardown, so no path can drop the state without it.
struct DeviceStateDeleter {
    void operator()(DeviceState* ds) const { deviceDestroy(ds); }
};
using DevicePtr = std::unique_ptr<DeviceState, DeviceStateDeleter>;

DevicePtr deviceCreate(VkInstance instance, VkPhysicalDevice phys, VkDevice device,
                       const VkDeviceCreateInfo* ci, const DriverFns* fns,
                       const Config* cfg = nullptr);
void deviceReport(DeviceState* ds);
void deviceWaitIdle(DeviceState* ds);
void deviceQueueWaitIdle(DeviceState* ds, int clockSlot);

VkResult dAllocateMemory(DeviceState* ds, const VkMemoryAllocateInfo* info,
                         const VkAllocationCallbacks* alloc, VkDeviceMemory* out);
void dFreeMemory(DeviceState* ds, VkDeviceMemory memory, const VkAllocationCallbacks* alloc);
VkResult dMapMemory(DeviceState* ds, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size,
                    VkMemoryMapFlags flags, void** ppData);
void dUnmapMemory(DeviceState* ds, VkDeviceMemory memory);
VkResult dMapMemory2(DeviceState* ds, const VkMemoryMapInfoKHR* info, void** ppData,
                     bool preferKHR);
VkResult dUnmapMemory2(DeviceState* ds, const VkMemoryUnmapInfoKHR* info, bool preferKHR);
void dSetDeviceMemoryPriorityEXT(DeviceState* ds, VkDeviceMemory memory, float priority);
VkResult dCreateImage(DeviceState* ds, const VkImageCreateInfo* ci,
                      const VkAllocationCallbacks* alloc, VkImage* out);
void dDestroyImage(DeviceState* ds, VkImage image, const VkAllocationCallbacks* alloc);
VkResult dCreateBuffer(DeviceState* ds, const VkBufferCreateInfo* ci,
                       const VkAllocationCallbacks* alloc, VkBuffer* out);
void dDestroyBuffer(DeviceState* ds, VkBuffer buffer, const VkAllocationCallbacks* alloc);
VkResult dQueueBindSparse(DeviceState* ds, VkQueue queue, int clockSlot, uint32_t bindInfoCount,
                          const VkBindSparseInfo* pBindInfo, VkFence fence);
// Submits the retained unbinds the budget can no longer hold, on `queue`.
void releaseRetained(DeviceState* ds, VkQueue queue, int clockSlot);

} // namespace vktuning
