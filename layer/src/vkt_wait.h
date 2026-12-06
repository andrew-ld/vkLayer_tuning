// vkt_wait.h -- low-level monotonic/TSC timing, calibrated device clocks, and hardware waits.
#pragma once

#include <atomic>
#include <cstdint>
#include <vulkan/vulkan.h>

#include "vkt_constants.h"

namespace vktuning {

// Monotonic host clock in nanoseconds (CLOCK_MONOTONIC).
uint64_t monoNowNs();

struct CpuWaitInfo {
    bool hasRdtscp = false;
    bool hasInvariantTsc = false;
    bool hasMwaitx = false;
    bool hasTpause = false;
};

inline void cpuPause() {
    __builtin_ia32_pause();
}

// Serializing hardware timestamp counter read (requires CpuWaitInfo::hasRdtscp).
inline uint64_t readTscP() {
    uint32_t lo = 0;
    uint32_t hi = 0;
    uint32_t aux = 0;
    asm volatile("rdtscp" : "=a"(lo), "=d"(hi), "=c"(aux) : : "memory");
    (void)aux;
    return (uint64_t(hi) << 32) | uint64_t(lo);
}

inline uint64_t nsToTscTicks(uint64_t ns, uint64_t scaleQ32) {
    return static_cast<uint64_t>((static_cast<unsigned __int128>(ns) * scaleQ32) >> 32);
}

const CpuWaitInfo& cpuWaitInfo();
uint64_t tscScaleQ32();

// Converts 64-bit device timestamp ticks and QUEUE_OPERATIONS_END timestamps into
// CLOCK_MONOTONIC nanoseconds using signed deltas (zero unsigned underflow on recalibration).
struct CalibratedClock {
    float timestampPeriod = 1.0f;
    uint64_t refDevTick = 0;
    uint64_t refDevNs = 0;
    uint64_t refMonoNs = 0;
    uint64_t lastCalibNs = 0;
    bool valid = false;

    void init(float period) {
        timestampPeriod = period > 0.0f ? period : 1.0f;
        refDevTick = 0;
        refDevNs = 0;
        refMonoNs = 0;
        valid = false;
        lastCalibNs = 0;
    }

    bool needsRefresh(uint64_t nowNs) const {
        return !valid || nowNs < lastCalibNs || (nowNs - lastCalibNs) >= kCalibRefreshIntervalNs;
    }

    // devTick = raw VK_TIME_DOMAIN_DEVICE_KHR sample; monoNs = CLOCK_MONOTONIC sample.
    void update(uint64_t devTick, uint64_t monoNs, uint64_t maxDeviationNs, uint64_t nowNs);

    // Converts a raw GPU timestamp query tick (VK_TIME_DOMAIN_DEVICE_KHR) to CLOCK_MONOTONIC ns.
    uint64_t deviceTickToMono(uint64_t devTick) const;

    // Converts a VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT timestamp to CLOCK_MONOTONIC ns.
    uint64_t queueEndToMono(uint64_t rawQueueEndNs, VkTimeDomainKHR domain) const;
};

// Hybrid absolute-time sleeper: clock_nanosleep(TIMER_ABSTIME) with 1 ns timer slack for the
// coarse wait, followed by a hardware timed wait (MONITORX/MWAITX or TPAUSE) and an invariant
// RDTSCP precision tail for sub-microsecond accuracy with minimal SMT contention.
// Lock-free: all tuning state uses relaxed atomics on a single isolated cache line.
class alignas(64) AdaptiveSleeper {
public:
    void configure(uint64_t spinUs);
    void sleepUntil(uint64_t targetNs, const std::atomic<bool>* cancel = nullptr);

    // Pure math helper exposed for deterministic host unit tests.
    void recordSleepOvershoot(uint64_t overshootNs);

    uint64_t observedSpinNs() const { return currentSpinNs_.load(std::memory_order_relaxed); }

private:
    std::atomic<uint64_t> baseSpinNs_{kDefaultPaceSpinUs * kUs};
    std::atomic<uint64_t> currentSpinNs_{kDefaultPaceSpinUs * kUs};
    std::atomic<uint64_t> emaOvershootNs_{kSleeperDefaultOvershootNs};
};

} // namespace vktuning
