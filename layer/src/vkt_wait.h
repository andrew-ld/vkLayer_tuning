// vkt_wait.h -- low-level monotonic/TSC timing, calibrated device clocks, and hardware waits.
#pragma once

#include <atomic>
#include <cstdint>
#include <optional>
#include <vulkan/vulkan.h>

#include "vkt_constants.h"

namespace vktuning {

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
[[nodiscard]] inline uint64_t readTscP() {
    uint32_t lo = 0;
    uint32_t hi = 0;
    uint32_t aux = 0;
    asm volatile("rdtscp" : "=a"(lo), "=d"(hi), "=c"(aux) : : "memory");
    (void)aux;
    return (static_cast<uint64_t>(hi) << 32u) | lo;
}

__extension__ using u128 = unsigned __int128;

[[nodiscard]] inline uint64_t nsToTscTicks(Nanos dur, uint64_t scaleQ32) {
    const uint64_t ns = toNsU64(dur);
    return static_cast<uint64_t>((static_cast<u128>(ns) * scaleQ32) >> 32u);
}

[[nodiscard]] const CpuWaitInfo& cpuWaitInfo();
[[nodiscard]] uint64_t tscScaleQ32();

// Converts 64-bit device timestamp ticks and QUEUE_OPERATIONS_END timestamps into
// CLOCK_MONOTONIC timestamps using signed deltas (zero unsigned underflow on recalibration).
struct CalibratedClock {
    double timestampPeriod = 1.0;
    uint64_t refDevTick = 0;
    uint64_t refDevNs = 0;
    MonoTime refMono{};
    MonoTime lastCalib{};
    bool valid = false;

    void init(double period) {
        timestampPeriod = period > 0.0 ? period : 1.0;
        refDevTick = 0;
        refDevNs = 0;
        refMono = MonoTime{};
        valid = false;
        lastCalib = MonoTime{};
    }

    [[nodiscard]] bool needsRefresh(MonoTime now) const {
        return !valid || now < lastCalib || (now - lastCalib) >= kCalibRefreshInterval;
    }

    // devTick = raw VK_TIME_DOMAIN_DEVICE_KHR sample; mono = CLOCK_MONOTONIC sample.
    void update(uint64_t devTick, MonoTime mono, Nanos maxDeviation, MonoTime now);

    // Converts a raw GPU timestamp query tick (VK_TIME_DOMAIN_DEVICE_KHR) to CLOCK_MONOTONIC.
    [[nodiscard]] std::optional<MonoTime> deviceTickToMono(uint64_t devTick) const;

    // Converts a VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT timestamp to CLOCK_MONOTONIC.
    [[nodiscard]] std::optional<MonoTime> queueEndToMono(uint64_t rawQueueEndNs,
                                                         VkTimeDomainKHR domain) const;
};

// Hybrid absolute-time sleeper: clock_nanosleep(TIMER_ABSTIME) with 1 ns timer slack for the
// coarse wait, followed by a hardware timed wait (MONITORX/MWAITX or TPAUSE) and an invariant
// RDTSCP precision tail for sub-microsecond accuracy with minimal SMT contention.
// Lock-free: all tuning state uses relaxed atomics on a single isolated cache line.
class alignas(64) AdaptiveSleeper {
public:
    void configure(Micros spin);
    void sleepUntil(MonoTime target, const std::atomic<bool>* cancel = nullptr);

    // Pure math helper exposed for deterministic host unit tests.
    void recordSleepOvershoot(Nanos overshoot);

    [[nodiscard]] Nanos observedSpin() const {
        return currentSpin_.load(std::memory_order_relaxed);
    }

private:
    static_assert(std::atomic<Nanos>::is_always_lock_free);

    std::atomic<Nanos> baseSpin_{kDefaultPaceSpin};
    std::atomic<Nanos> currentSpin_{kDefaultPaceSpin};
    std::atomic<Nanos> emaOvershoot_{kSleeperDefaultOvershoot};
};

} // namespace vktuning
