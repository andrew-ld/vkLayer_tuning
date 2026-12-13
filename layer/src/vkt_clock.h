// vkt_clock.h -- tracks when submitted GPU work has completed.
//
// Command submits (vkQueueSubmit/2) and sparse binds (vkQueueBindSparse) run on
// independent timelines per queue, so each lane carries a single Vulkan 1.2
// timeline semaphore signaled directly on the application's own submit/bind.
// Each queue probe has its own mutex so multi-queue submits never serialize.
#pragma once

#include <array>
#include <atomic>
#include <concepts>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <vector>
#include <vulkan/vulkan.h>

#include "vkt_constants.h"
#include "vkt_util_lock.h"
#include "vkt_util_vk.h"
#include "vkt_vk_raii.h"

namespace vktuning {

struct DriverFns;

enum class QueueKind : uint8_t {
    Unknown = 0,    // queue family flags unavailable; submit tracking still attempted
    Submit = 1,     // supports vkQueueSubmit / vkQueueSubmit2
    SparseOnly = 2, // supports vkQueueBindSparse only
};

enum class SubmitLane : uint8_t {
    Command = 0,
    SparseBind = 1,
};

struct SafetySignal {
    VkSemaphore semaphore = VK_NULL_HANDLE;
    uint64_t value = 0;
    explicit operator bool() const { return value != 0; }
};

struct QueueLane {
    OwnedSemaphore timelineSem;
    uint64_t safeIndex = 0;       // tracked submits <= safeIndex completed
    uint64_t lastSubmitIndex = 0; // highest succeeded submit index on this lane
    uint32_t pendingCalls = 0;    // active calls between beginSubmit and endSubmit
    uint64_t pendingIndex = 0;    // lowest index among active pendingCalls
    bool inFlight = false;        // safeIndex < lastSubmitIndex
    bool broken = false;
};

struct QueueProbeData {
    QueueKind kind = QueueKind::Unknown;
    QueueLane submit;
    QueueLane sparse;
};

struct alignas(64) QueueProbe {
    VkQueue queue = VK_NULL_HANDLE;
    Guarded<QueueProbeData> state;
};

class SafetyClock {
public:
    void init(const DriverFns* drv, VkDevice device);
    void destroy() VKT_EXCLUDES(queuesMtx_);

    [[nodiscard]] ClockSlot slot(VkQueue queue, QueueKind kind) VKT_EXCLUDES(queuesMtx_);
    // Reserve a monotonic index and obtain the lane's timeline semaphore before
    // calling into the driver so concurrent release/free paths cannot race ahead
    // of an in-progress submit.  Returns {} when inactive.
    [[nodiscard]] SafetySignal beginSubmit(ClockSlot qi, bool sparseActive,
                                           SubmitLane lane = SubmitLane::Command)
        VKT_EXCLUDES(queuesMtx_);
    void endSubmit(ClockSlot qi, uint64_t submitIndex, bool succeeded,
                   SubmitLane lane = SubmitLane::Command) VKT_EXCLUDES(queuesMtx_);
    void poll() VKT_EXCLUDES(queuesMtx_);
    // Exclusive bound: work stamped strictly below it has completed.
    [[nodiscard]] uint64_t safeBound() VKT_EXCLUDES(queuesMtx_);
    void allIdle() VKT_EXCLUDES(queuesMtx_);
    void queueIdle(ClockSlot qi) VKT_EXCLUDES(queuesMtx_);
    [[nodiscard]] uint64_t index() const { return index_.load(std::memory_order_relaxed); }

private:
    struct ClockQueuesLock {};
    static constexpr size_t kFastSlots = kClockFastSlots;

    void clearFastSlots();
    static void destroyLaneLocked(QueueLane& lane);
    void ensureLaneSemaphoreLocked(QueueLane& lane);
    void pollLaneLocked(QueueLane& lane);
    void idleLaneLocked(QueueLane& lane);

    template <std::invocable<QueueProbeData&> Fn>
    bool withProbe(ClockSlot qi, Fn&& fn) VKT_EXCLUDES(queuesMtx_);
    template <std::predicate<QueueProbeData&> Fn>
    bool forEachProbe(Fn&& fn) VKT_EXCLUDES(queuesMtx_);

    vk::Device device_;
    VkLayerDispatch vkDisp_{};
    alignas(64) std::atomic<uint64_t> index_{0};
    alignas(64) std::atomic<uint32_t> inFlight_{0};
    alignas(64) std::atomic<uint32_t> queueCount_{0};
    std::array<std::atomic<QueueProbe*>, kFastSlots> fastSlots_{};
    mutable TaggedMutex<ClockQueuesLock, std::shared_mutex> queuesMtx_;
    std::vector<std::unique_ptr<QueueProbe>> queues_ VKT_GUARDED_BY(queuesMtx_);
};

} // namespace vktuning
