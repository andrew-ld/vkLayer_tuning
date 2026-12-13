// vkt_swapchain.h -- per-device and per-swapchain Vulkan pacer state and hooks.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <vulkan/vulkan.h>

#include "vkt_drm_vrr.h"
#include "vkt_gpu_busy.h"
#include "vkt_pacer.h"
#include "vkt_util_containers.h"
#include "vkt_util_lock.h"
#include "vkt_util_vk.h"

namespace vktuning {

struct DeviceState;
struct LayerInstance;

struct PacerDeviceCaps {
    bool supported = false;
    double timestampPeriod = 1.0;
    uint32_t timestampBits = 64;
    std::optional<DrmNode> drmNode; // from VK_EXT_physical_device_drm, if reported
};

struct ReplayTimingRecord {
    uint64_t appPresentId = 0;
    uint64_t targetTime = 0;
    VkTimeDomainKHR timeDomain = VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT;
    uint64_t timeDomainId = 0;
    VkBool32 reportComplete = VK_TRUE;
    uint32_t stageCount = 0;
    std::array<VkPresentStageTimeEXT, kMaxTimingStages> stages{};
};

struct IdMapEntry {
    uint64_t appId = 0;
    uint64_t driverId = 0;
};

struct SwapchainState {
    struct SwapchainLock {};
    static constexpr uint32_t kIdMapSize = 64;

    AdaptiveSleeper sleeper;
    VkSwapchainKHR handle = VK_NULL_HANDLE;
    uint64_t localTimeDomainId = 0;
    std::atomic<bool> shuttingDown{false};

    TaggedMutex<SwapchainLock> mtx;
    MonoTime lastDrmVrrPoll VKT_GUARDED_BY(mtx){};
    uint64_t lastDriverPresentId VKT_GUARDED_BY(mtx) = 0;
    uint64_t lastTimingPropertiesCounter VKT_GUARDED_BY(mtx) = 0;
    uint64_t cachedTimingPropertiesCounter VKT_GUARDED_BY(mtx) = 0;
    uint64_t lastTimeDomainsCounter VKT_GUARDED_BY(mtx) = 0;
    Nanos cachedRefreshDuration VKT_GUARDED_BY(mtx){0};
    uint64_t cachedRefreshIntervalNs VKT_GUARDED_BY(mtx) = 0;

    std::vector<GpuSubmitSample> harvestScratch VKT_GUARDED_BY(mtx);
    CalibratedClock calibClock VKT_GUARDED_BY(mtx);
    DisplayVrrInfo vrrInfo VKT_GUARDED_BY(mtx);
    std::deque<ReplayTimingRecord> appReplayRing VKT_GUARDED_BY(mtx);
    std::array<IdMapEntry, kIdMapSize> idMap VKT_GUARDED_BY(mtx){};
    PacerCore pacer VKT_GUARDED_BY(mtx);
    GpuBusyAccumulator gpuBusy VKT_GUARDED_BY(mtx);

    uint32_t appTimingQueueSize VKT_GUARDED_BY(mtx) = 0;
    uint32_t driverTimingQueueSize VKT_GUARDED_BY(mtx) = 0;
    uint32_t idMapPos VKT_GUARDED_BY(mtx) = 0;
    bool probedVrr VKT_GUARDED_BY(mtx) = false;
    bool drmVrrAuthoritative VKT_GUARDED_BY(mtx) = false;
    bool vrrCounted VKT_GUARDED_BY(mtx) = false;
};

struct PacerDeviceState {
    struct SwapchainTable {
        HandleMap<SwapchainKey, std::shared_ptr<SwapchainState>> swapchains;
        std::weak_ptr<SwapchainState> activeSwapchain;
        PacerStatsSnapshot lastSnapshot{};
        bool hasLastSnapshot = false;
    };

    explicit PacerDeviceState(const PacerDeviceCaps& c = {}) : caps(c) {}

    const PacerDeviceCaps caps;
    GpuTimestampTracker gpuTracker;
    Guarded<SwapchainTable> state;
};

// Strict hardware/surface capability checks for dynamic VRR pacing.
[[nodiscard]] bool pacerPhysSupported(LayerInstance& li, VkPhysicalDevice phys);
[[nodiscard]] bool pacerSurfaceSupported(LayerInstance& li, VkPhysicalDevice phys,
                                         VkSurfaceKHR surface);

VkResult dCreateSwapchainKHR(DeviceState& ds, LayerInstance* li,
                             const VkSwapchainCreateInfoKHR* pCreateInfo,
                             const VkAllocationCallbacks* pAllocator, VkSwapchainKHR* pSwapchain);
void dDestroySwapchainKHR(DeviceState& ds, VkSwapchainKHR swapchain,
                          const VkAllocationCallbacks* pAllocator);
VkResult dQueuePresentKHR(DeviceState& ds, VkQueue queue, uint32_t queueFamily,
                          const VkPresentInfoKHR* pPresentInfo);
VkResult dWaitForPresent2KHR(DeviceState& ds, VkSwapchainKHR swapchain,
                             const VkPresentWait2InfoKHR* pPresentWait2Info);
VkResult dSetSwapchainPresentTimingQueueSizeEXT(DeviceState& ds, VkSwapchainKHR swapchain,
                                                uint32_t size);
VkResult
dGetSwapchainTimingPropertiesEXT(DeviceState& ds, VkSwapchainKHR swapchain,
                                 VkSwapchainTimingPropertiesEXT* pSwapchainTimingProperties,
                                 uint64_t* pSwapchainTimingPropertiesCounter);
VkResult dGetPastPresentationTimingEXT(
    DeviceState& ds, const VkPastPresentationTimingInfoEXT* pPastPresentationTimingInfo,
    VkPastPresentationTimingPropertiesEXT* pPastPresentationTimingProperties);
void dAntiLagUpdateAMD(DeviceState& ds, const VkAntiLagDataAMD* pData);

// Reads the active swapchain's pacer metrics for the periodic statistics line.
[[nodiscard]] std::optional<PacerStatsSnapshot> dGetPacerStats(DeviceState& ds);

// Signals shutdown on any live swapchains before device teardown.
void pacerDeviceDestroy(DeviceState& ds);

} // namespace vktuning
