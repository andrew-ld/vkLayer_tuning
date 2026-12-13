// vkt_constants.h -- centralized configuration defaults, timing units, sparse & pacer constants.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vulkan/vulkan.h>

#include "vkt_util_time.h"

namespace vktuning {

// --------------------------------------------------------------- hash & memory

inline constexpr uint64_t kFnvHashSeed = 1469598103934665603ull;
inline constexpr uint64_t kGoldenHashSeed = 0x9e3779b97f4a7c15ull;

// Default VkMemoryPriorityAllocateInfoEXT::priority when omitted is 0.5f.
inline constexpr uint32_t kDefaultPriorityBits = 0x3F000000u;

// ------------------------------------------------------------- config defaults

inline constexpr const char* kDefaultStatsFile = "/tmp/vkLayer_tuning_stats.log";
inline constexpr uint32_t kDefaultStatsEveryFrames = 100;
inline constexpr uint32_t kDefaultResourceCacheMax = 512;
inline constexpr uint64_t kDefaultBudgetMb = 2048;
inline constexpr uint64_t kDefaultHostPoolMb = 256;
inline constexpr uint32_t kDefaultFencePoolMax = 256;
inline constexpr Micros kDefaultPaceSpin{350};
inline constexpr Micros kMaxPaceSpin{5000};
inline constexpr Micros kMaxPaceHeadroom{20000};
inline constexpr double kMinVrrHzBound = 1.0;
inline constexpr double kMaxVrrHzBound = 1000.0;
inline constexpr Millis kDefaultHudRefresh{200};
inline constexpr Millis kMinHudRefresh{33};
inline constexpr Millis kMaxHudRefresh{2000};
inline constexpr float kDefaultHudOpacity = 1.00f;
inline constexpr uint32_t kDefaultHudToggleKey = 87; // F11 keycode

// ------------------------------------------------------ sparse tracker & cache

inline constexpr VkDeviceSize kBufferPageSize = 64ull * 1024ull;
inline constexpr VkDeviceSize kImageTileEstimate = 64ull * 1024ull;
inline constexpr VkDeviceSize kNonSparsePoolMinBytes = 1ull << 20u; // 1 MiB non-sparse VRAM slab
inline constexpr VkDeviceSize kHostPoolMinBytes = 4096ull; // 4 KiB host-visible staging slab
inline constexpr uint64_t kPoolOversizeDivisor = 4;        // allow up to +25% best-fit slack
inline constexpr uint32_t kRecMask = 0x3FFFFFFFu;
inline constexpr uint32_t kRecUnknown = kRecMask;
inline constexpr uint32_t kPageFlagNoDefer = 1u << 30u;
inline constexpr uint32_t kPageFlagPendingUnbind = 1u << 31u;
inline constexpr uint64_t kMaxTrackedPages = 1ull << 20u; // 1M pages max per resource
inline constexpr size_t kTrackerRecordHardCap = size_t{1} << 18u;
inline constexpr uint64_t kMaxOpaqueBindPages = 4096;
inline constexpr size_t kMaxOpaquePages = 65536;
inline constexpr size_t kPoolRetainKeys = 64;
inline constexpr size_t kMaxFreePendingReleases = 64;
inline constexpr uint64_t kMaxTilesPerRelease = 65536;
inline constexpr size_t kRetainedCompactMin = 1024;
inline constexpr size_t kClockFastSlots = 64;
inline constexpr uint32_t kQuarantineCompactMinStale = 256;
inline constexpr size_t kMemoryMarkBatchSize = 16;

// ------------------------------------------------------------ swapchain / sync

inline constexpr VkPresentStageFlagsEXT kRequiredPresentStages =
    VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT | VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT;
inline constexpr uint64_t kVrrRefreshIntervalSentinel = UINT64_MAX;
inline constexpr uint32_t kMaxPastTimingDrainIters = 4;
inline constexpr uint64_t kDrmNominalToleranceDivisor = 50; // +/-2% nominal refresh match
inline constexpr uint32_t kMinDriverTimingQueue = 64;
inline constexpr uint32_t kPastTimingBatchSize = 32;
inline constexpr uint32_t kMaxTimingStages = 4;
inline constexpr uint32_t kTsRingSlots = 1024;
inline constexpr size_t kMaxTsStash = 4096;
inline constexpr Millis kDrmVrrPollInterval{250};
inline constexpr Millis kDrmVrrBypassPollInterval{100};
inline constexpr Secs kCalibRefreshInterval{1};
inline constexpr Millis kMaxCalibDeviation{5};
inline constexpr Secs kMaxCalibDelta{60};

// -------------------------------------------------------- DRM / EDID / VRR BTR

// Kernel VRR BTR maximum margin (2500 us).
inline constexpr Micros kBtrMaxMargin{2500};
inline constexpr size_t kMaxDrmBlobBytes = 65536;
inline constexpr uint32_t kDrmModeConnected = 1;
inline constexpr double kMinVrrSpanHz = 10.0;
inline constexpr uint32_t kEdidMaxHdmiVrrMinHz = 48;
inline constexpr uint32_t kEdidMinHdmiVrrMaxHz = 100;

inline constexpr size_t kEdidBlockSize = 128;
inline constexpr uint8_t kEdidExtTagCta = 0x02;
inline constexpr uint8_t kEdidExtTagDisplayId = 0x70;
inline constexpr uint8_t kEdidDescTagRangeLimits = 0xFD;
inline constexpr uint8_t kCtaTagVendor = 3;
inline constexpr uint8_t kCtaTagExtended = 7;
inline constexpr uint8_t kCtaExtTagHfScdb = 0x79;
inline constexpr uint32_t kOuiVendorVrr = 0x00001Au;
inline constexpr uint32_t kOuiHdmiForum = 0xC45DD8u;
inline constexpr uint8_t kDisplayIdTagRangeLimits = 0x25;

// ------------------------------------------------------- GPU busy & timestamps

inline constexpr Millis kTargetBusyWindow{180};
inline constexpr Millis kMaxBusyWindow{350};
inline constexpr Millis kMaxSingleInterval{500};
inline constexpr Millis kMaxQueueDelay{250};
inline constexpr Micros kMaxQueuedGpuGap{850};
inline constexpr Micros kQueuedSubmitSlack{50};

// ----------------------------------------------------- pacer & auto JIT tuning

// Compositor early commit bias bounds (also caps outlier rejection).
inline constexpr Micros kMaxCompositorBias{4500};
inline constexpr int64_t kBiasIntegralGainPct = 12;
inline constexpr Micros kMinPresentLead{500};

// Auto JIT headroom & wake-offset bounds before target scanout.
inline constexpr Micros kAutoHeadroomFloor{2500};
inline constexpr Micros kMaxAutoHeadroom{7000};
inline constexpr uint32_t kHeadroomDecayShift = 5;
inline constexpr Micros kMinWaitGap{2000};
inline constexpr Micros kCompositorBiasHeadroomPad{1000};
inline constexpr Micros kWorkEnvelopePad{400};
inline constexpr Micros kJitEarlyWakeTol{150};

// Adaptive sleeper & hardware timed-wait limits.
inline constexpr Micros kSleeperDefaultOvershoot{80};
inline constexpr Micros kSleeperSpikePad{150};
inline constexpr Micros kSleeperFloorPad{100};
inline constexpr Micros kMaxAdaptiveSpin{1500};
inline constexpr Millis kMaxSleepSlice{50};
inline constexpr Micros kTscCalibSleep{300};
inline constexpr Millis kTscRefineMinElapsed{2};
inline constexpr Micros kCpuTimedWaitMin{3};
inline constexpr Micros kCpuTimedWaitGuard{2};
inline constexpr uint64_t kMaxMwaitxTicks = 0x3FFFFFFFull;
inline constexpr uint64_t kMaxTpauseTicks = 0x3FFFFFFFull;

// HUD frametime telemetry thresholds.
inline constexpr Millis kHudMaxValidFrametime{500};
inline constexpr Millis kHudMinMetricsPush{50};
inline constexpr Millis kHudJitterWarnThreshold{1};
inline constexpr uint32_t kHudFrametimeAvgWindow = 16;
inline constexpr uint32_t kP99Percentile = 99;

// Dynamic VRR ceiling guard band (~300 us floor).
inline constexpr Micros kMinVrrCeilingMargin{300};
inline constexpr Micros kMaxVrrCeilingMargin{650};
inline constexpr Millis kMaxTargetPeriod{50}; // 20 FPS safety floor
inline constexpr Millis kMaxWakeAge{500};
inline constexpr Millis kMaxFrametimeSample{2000};
inline constexpr uint64_t kStartupWarmupFrames = 8;

// 91-96% GPU-busy Robbins-Monro ceiling, CoDel standing-delay target & shared confirmation horizon.
inline constexpr double kGpuTargetBusy = 0.96;
inline constexpr double kGpuTargetFloor = 0.91;
inline constexpr Micros kTargetQueueDelay{400};
inline constexpr uint32_t kConfirmFrames = 30;

// Symmetric period-space slew-rate limits (period change per second) & integration dt bounds.
inline constexpr Millis kPeriodSlewPerSec{4};
inline constexpr Millis kFastSlewPerSec{25};
inline constexpr Millis kMinSlewStep{2};
inline constexpr Millis kMaxSlewStep{50};
inline constexpr Millis kMaxStepRefDt{100};

// Kernel BTR Schmitt relay guard & entry confirmation.
inline constexpr Micros kBtrGuard{500};
inline constexpr uint32_t kBtrEnterConfirmFrames = 3;

} // namespace vktuning
