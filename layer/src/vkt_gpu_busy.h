// vkt_gpu_busy.h -- GFX+Compute hardware timestamp interval-union GPU busy & queue-delay tracker.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>
#include <vulkan/vulkan.h>

#include "vkt_clock.h"
#include "vkt_pacer.h"
#include "vkt_util_containers.h"
#include "vkt_util_lock.h"
#include "vkt_util_vk.h"

namespace vktuning {

struct DeviceState;

struct GpuSubmitSample {
    MonoTime beginMono{};
    MonoTime endMono{};
    MonoTime submitMono{};
    bool hasExternalWaits = false;
};

struct GpuBusyTelemetry {
    double busyFraction = 0.0; // exact interval-union active GPU ratio in [0, 1]
    Nanos frameActive{0};      // active GPU union time in the latest frame
    Nanos activeEnvelope{0};   // fast-attack / smooth-decay P50 active GPU frame time
    Nanos queueDelay{0};       // damped anti-ping-pong queuing delay
    bool valid = false;
};

// Pure deterministic interval-union GPU utilization and queuing-delay calculator.
// Zero syscalls and zero Vulkan calls so host unit tests can verify exact math.
class GpuBusyAccumulator {
public:
    static constexpr uint32_t kMaxIntervals = 4096;
    static constexpr uint32_t kFrameWindow = 32;
    static constexpr uint32_t kBusyWindow = 16;

    GpuBusyAccumulator();
    void reset();

    // Adds a harvested hardware [beginMono, endMono] execution interval.
    void addSubmitSample(const GpuSubmitSample& s);

    // Commits a completed frame boundary at frameGpuEndMono (e.g. QUEUE_OPERATIONS_END).
    // Returns updated telemetry integrating over the completed multi-frame window.
    GpuBusyTelemetry onFrameCompleted(MonoTime frameGpuEndMono);

    // Pure interval-union length of intervals clipped to [winStart, winEnd].
    Nanos unionDurationInWindow(MonoTime winStart, MonoTime winEnd) const;

private:
    struct Interval {
        MonoTime begin{};
        MonoTime end{};
        MonoTime submit{};
        Nanos queueDelay{0};
        bool hasQueueDelay = false;
    };

    void updateDampedQueueDelay(MonoTime prevEnd, MonoTime frameEnd);
    MonoTime selectBusyWindowStart(MonoTime prevEnd, MonoTime frameEnd) const;

    RollingRing<Interval, kMaxIntervals> intervals_{};
    mutable std::vector<Interval> clipScratch_;
    RollingRing<MonoTime, kFrameWindow> frameEnds_{};
    MonoTime lastFrameEnd_{};
    EnvelopeTracker<kBusyWindow, Nanos> activeEnvelope_{};
    Nanos dampedQueueDelay_{0};
    GpuBusyTelemetry lastTelemetry_{};
};

// Per-device hardware timestamp injector for GFX + Compute queues (VK_TIME_DOMAIN_DEVICE_KHR).
struct QueueTsContext;

class GpuTimestampTracker {
public:
    GpuTimestampTracker();
    ~GpuTimestampTracker();
    GpuTimestampTracker(const GpuTimestampTracker&) = delete;
    GpuTimestampTracker& operator=(const GpuTimestampTracker&) = delete;

    void setEnabled(bool enabled) { enabled_.store(enabled, std::memory_order_release); }
    void onVrrSwapchainActivated() { activeVrrSwapchains_.fetch_add(1, std::memory_order_acq_rel); }
    void onVrrSwapchainDeactivated() {
        activeVrrSwapchains_.fetch_sub(1, std::memory_order_acq_rel);
    }

    bool isActive() const {
        return enabled_.load(std::memory_order_acquire) &&
               activeVrrSwapchains_.load(std::memory_order_acquire) > 0;
    }

    VkResult submitV1(DeviceState& ds, VkQueue queue, uint32_t queueFamily, uint32_t submitCount,
                      const VkSubmitInfo* pSubmits, VkFence fence,
                      const SafetySignal& safetySig = {}) VKT_EXCLUDES(mtx_);

    VkResult submitV2(DeviceState& ds, VkQueue queue, uint32_t queueFamily, uint32_t submitCount,
                      const VkSubmitInfo2* pSubmits, VkFence fence, PFN_vkQueueSubmit2 fn,
                      const SafetySignal& safetySig = {}) VKT_EXCLUDES(mtx_);

    // Non-blocking userspace poll of all tracked queues via GetQueryPoolResults(WITH_AVAILABILITY).
    void harvest(DeviceState& ds, const CalibratedClock& clock, std::vector<GpuSubmitSample>& out)
        VKT_EXCLUDES(mtx_);

    // Waits device idle (if any queues were instrumented) and destroys all Vulkan objects.
    void destroy(DeviceState& ds) VKT_EXCLUDES(mtx_);

    uint64_t droppedSubmits() const { return droppedSubmits_.load(std::memory_order_relaxed); }

private:
    struct QueueTsSlot {
        std::atomic<QueueTsContext*> ctx{nullptr};
    };

    QueueTsContext* findQueueCtx(VkQueue queue) const;
    QueueTsContext* getOrCreateQueueCtx(DeviceState& ds, VkQueue queue, uint32_t queueFamily)
        VKT_EXCLUDES(mtx_);

    std::atomic<bool> enabled_{false};
    std::atomic<uint32_t> activeVrrSwapchains_{0};
    std::atomic<uint64_t> droppedSubmits_{0};

    struct GpuTrackerLock {};

    HandleRegistry<QueueKey, QueueTsSlot, 16> queueReg_;
    TaggedMutex<GpuTrackerLock> mtx_;
    bool destroyed_ VKT_GUARDED_BY(mtx_) = false;
    std::vector<std::unique_ptr<QueueTsContext>> ownedCtxs_ VKT_GUARDED_BY(mtx_);
};

} // namespace vktuning
