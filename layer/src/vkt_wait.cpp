// vkt_wait.cpp -- low-level monotonic/TSC timing, calibrated device clocks, and hardware waits.
#include "vkt_wait.h"

#include <algorithm>
#include <cerrno>
#include <cpuid.h>
#include <ctime>
#include <sys/prctl.h>

#include "vkt_util.h"

namespace vktuning {

namespace {

constexpr uint64_t kMinTscScaleQ32 = 1ull << 31;  // 0.5 GHz floor
constexpr uint64_t kMaxTscScaleQ32 = 10ull << 32; // 10.0 GHz ceiling

std::atomic<uint64_t> gTscScaleQ32{0};
std::atomic<uint32_t> gTscRefineCount{0};
std::once_flag gTscInitOnce;

CpuWaitInfo detectCpuWaitInfo() {
    CpuWaitInfo info{};
    unsigned a = 0;
    unsigned b = 0;
    unsigned c = 0;
    unsigned d = 0;

    if (__get_cpuid_max(0x80000000u, nullptr) >= 0x80000007u) {
        if (__get_cpuid(0x80000001u, &a, &b, &c, &d)) {
            info.hasMwaitx = (c & (1u << 29)) != 0;
            info.hasRdtscp = (d & (1u << 27)) != 0;
        }
        if (__get_cpuid(0x80000007u, &a, &b, &c, &d)) {
            info.hasInvariantTsc = (d & (1u << 8)) != 0;
        }
    }
    if (__get_cpuid_max(0u, nullptr) >= 7u) {
        if (__get_cpuid_count(7u, 0u, &a, &b, &c, &d)) {
            info.hasTpause = (c & (1u << 5)) != 0;
        }
    }

    if (!info.hasRdtscp || !info.hasInvariantTsc) {
        info.hasMwaitx = false;
        info.hasTpause = false;
    }
    return info;
}

uint64_t computeScaleQ32(uint64_t tscDelta, uint64_t nsDelta) {
    if (tscDelta == 0 || nsDelta == 0) return 0;
    const unsigned __int128 num = static_cast<unsigned __int128>(tscDelta) << 32;
    const uint64_t scale = static_cast<uint64_t>(num / nsDelta);
    if (scale < kMinTscScaleQ32 || scale > kMaxTscScaleQ32) return 0;
    return scale;
}

inline void cpuMonitorX(const void* addr) {
    asm volatile("monitorx" : : "a"(addr), "c"(0u), "d"(0u) : "memory");
}

inline void cpuMwaitX(uint32_t maxTicks) {
    // EAX=0: shallow C0.1 hint; ECX=2: enable EBX TSC-cycle timeout counter.
    asm volatile("mwaitx" : : "a"(0u), "b"(maxTicks), "c"(2u) : "memory");
}

inline void cpuTpauseC01(uint64_t targetTsc) {
    const uint32_t lo = static_cast<uint32_t>(targetTsc);
    const uint32_t hi = static_cast<uint32_t>(targetTsc >> 32);
    const uint32_t ctrl = 1u; // C0.1 lowest wake latency
    asm volatile("tpause %0" : : "r"(ctrl), "a"(lo), "d"(hi) : "cc", "memory");
}

void setThreadMinTimerSlack() {
    thread_local bool configured = false;
    if (configured) return;
    prctl(PR_SET_TIMERSLACK, 1ul, 0ul, 0ul, 0ul);
    configured = true;
}

void refineTscTicksPerNs(uint64_t tscDelta, uint64_t nsDelta) {
    if (gTscRefineCount.load(std::memory_order_relaxed) >= 4) return;
    const uint64_t scale = computeScaleQ32(tscDelta, nsDelta);
    if (scale == 0) return;
    gTscScaleQ32.store(scale, std::memory_order_relaxed);
    gTscRefineCount.fetch_add(1, std::memory_order_relaxed);
}

void cpuTimedWait(uint64_t remainingNs, uint64_t nowTsc, const std::atomic<bool>* cancel) {
    if (remainingNs <= kCpuTimedWaitMinNs) {
        cpuPause();
        return;
    }
    const uint64_t scale = tscScaleQ32();
    if (scale == 0) {
        cpuPause();
        return;
    }

    const CpuWaitInfo& info = cpuWaitInfo();
    const uint64_t waitNs = remainingNs - kCpuTimedWaitGuardNs;
    const uint64_t ticks = nsToTscTicks(waitNs, scale);
    if (ticks == 0) {
        cpuPause();
        return;
    }

    if (info.hasMwaitx) {
        const uint32_t maxTicks = static_cast<uint32_t>(std::min<uint64_t>(ticks, kMaxMwaitxTicks));
        alignas(64) uint64_t localWatch = 0;
        const void* watchAddr =
            cancel ? static_cast<const void*>(cancel) : static_cast<const void*>(&localWatch);
        cpuMonitorX(watchAddr);
        // Check cancel after arming MONITORX so a concurrent store cannot be missed.
        if (cancel && cancel->load(std::memory_order_acquire)) return;
        cpuMwaitX(maxTicks);
        return;
    }

    if (info.hasTpause) {
        if (cancel && cancel->load(std::memory_order_acquire)) return;
        const uint64_t maxTicks = std::min<uint64_t>(ticks, kMaxTpauseTicks);
        cpuTpauseC01(nowTsc + maxTicks);
        return;
    }

    cpuPause();
}

} // namespace

// ------------------------------------------------------------- monotonic & TSC

uint64_t monoNowNs() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * kSec + uint64_t(ts.tv_nsec);
}

const CpuWaitInfo& cpuWaitInfo() {
    static const CpuWaitInfo info = detectCpuWaitInfo();
    return info;
}

uint64_t tscScaleQ32() {
    uint64_t scale = gTscScaleQ32.load(std::memory_order_relaxed);
    if (scale != 0) return scale;

    const CpuWaitInfo& info = cpuWaitInfo();
    if (!info.hasRdtscp || !info.hasInvariantTsc) return 0;

    std::call_once(gTscInitOnce, []() {
        setThreadMinTimerSlack();
        const uint64_t t0 = monoNowNs();
        const uint64_t c0 = readTscP();
        struct timespec req{};
        req.tv_nsec = static_cast<long>(300 * kUs);
        int rc = 0;
        do {
            rc = clock_nanosleep(CLOCK_MONOTONIC, 0, &req, &req);
        } while (rc == EINTR);
        const uint64_t t1 = monoNowNs();
        const uint64_t c1 = readTscP();
        if (t1 > t0 && c1 > c0) {
            const uint64_t initScale = computeScaleQ32(c1 - c0, t1 - t0);
            if (initScale != 0) gTscScaleQ32.store(initScale, std::memory_order_relaxed);
        }
    });
    return gTscScaleQ32.load(std::memory_order_relaxed);
}

// ------------------------------------------------------------- CalibratedClock

void CalibratedClock::update(uint64_t devTick, uint64_t monoNs, uint64_t maxDeviationNs,
                             uint64_t nowNs) {
    if (monoNs == 0 || maxDeviationNs > kMaxCalibDeviationNs) return;
    refDevTick = devTick;
    refDevNs = static_cast<uint64_t>(double(devTick) * double(timestampPeriod));
    refMonoNs = monoNs;
    lastCalibNs = nowNs;
    valid = true;
}

uint64_t CalibratedClock::deviceTickToMono(uint64_t devTick) const {
    if (devTick == 0 || !valid) return 0;
    const int64_t tickDelta = static_cast<int64_t>(devTick - refDevTick);
    const double deltaDouble = double(tickDelta) * double(timestampPeriod);
    const double deltaLimit = double(kMaxCalibDeltaNs);
    if (deltaDouble < -deltaLimit || deltaDouble > deltaLimit) return 0;
    const int64_t mono = static_cast<int64_t>(refMonoNs) + static_cast<int64_t>(deltaDouble);
    return mono > 0 ? static_cast<uint64_t>(mono) : 0;
}

uint64_t CalibratedClock::queueEndToMono(uint64_t rawQueueEndNs, VkTimeDomainKHR domain) const {
    if (rawQueueEndNs == 0) return 0;
    if (domain == VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR ||
        domain == VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR)
        return rawQueueEndNs;
    if (!valid) return 0;
    const int64_t deltaNs = static_cast<int64_t>(rawQueueEndNs - refDevNs);
    if (deltaNs < -kMaxCalibDeltaNs || deltaNs > kMaxCalibDeltaNs) return 0;
    const int64_t mono = static_cast<int64_t>(refMonoNs) + deltaNs;
    return mono > 0 ? static_cast<uint64_t>(mono) : 0;
}

// ------------------------------------------------------------- AdaptiveSleeper

void AdaptiveSleeper::configure(uint64_t spinUs) {
    const uint64_t base = spinUs * kUs;
    baseSpinNs_.store(base, std::memory_order_relaxed);
    currentSpinNs_.store(base, std::memory_order_relaxed);
    emaOvershootNs_.store(base > 0 ? std::min<uint64_t>(kSleeperDefaultOvershootNs, base) : 0,
                          std::memory_order_relaxed);
}

void AdaptiveSleeper::recordSleepOvershoot(uint64_t overshootNs) {
    const uint64_t base = baseSpinNs_.load(std::memory_order_relaxed);
    if (base == 0) return;
    // Clamp extreme preemption spikes (e.g. debugger/suspend) so one stall does not pin spin high.
    const uint64_t clamped = std::min<uint64_t>(overshootNs, kMaxAdaptiveSpinNs);

    uint64_t prevEma = emaOvershootNs_.load(std::memory_order_relaxed);
    uint64_t nextEma = 0;
    do {
        nextEma = emaUpdate(prevEma, clamped, 3);
    } while (!emaOvershootNs_.compare_exchange_weak(prevEma, nextEma, std::memory_order_relaxed));

    uint64_t cur = currentSpinNs_.load(std::memory_order_relaxed);
    uint64_t nextCur = 0;
    do {
        if (clamped > cur) {
            nextCur = std::min<uint64_t>(kMaxAdaptiveSpinNs, clamped + kSleeperSpikePadNs);
        } else {
            const uint64_t floor = std::max(base, nextEma + kSleeperFloorPadNs);
            nextCur = decayToward(cur, floor, 4);
        }
    } while (!currentSpinNs_.compare_exchange_weak(cur, nextCur, std::memory_order_relaxed));
}

void AdaptiveSleeper::sleepUntil(uint64_t targetNs, const std::atomic<bool>* cancel) {
    uint64_t now = monoNowNs();
    if (now >= targetNs) return;

    setThreadMinTimerSlack();

    const uint64_t spinNs = observedSpinNs();
    const CpuWaitInfo& cpu = cpuWaitInfo();
    const bool canTsc = cpu.hasRdtscp && cpu.hasInvariantTsc;

    while (now + spinNs < targetNs) {
        if (cancel && cancel->load(std::memory_order_acquire)) return;
        const uint64_t coarseDeadline = targetNs - spinNs;
        const uint64_t sliceDeadline =
            (coarseDeadline - now > kMaxSleepSliceNs) ? (now + kMaxSleepSliceNs) : coarseDeadline;
        struct timespec ts{};
        ts.tv_sec = static_cast<time_t>(sliceDeadline / kSec);
        ts.tv_nsec = static_cast<long>(sliceDeadline % kSec);

        const uint64_t tBefore = now;
        const uint64_t tscBefore = canTsc ? readTscP() : 0;
        int rc = 0;
        do {
            if (cancel && cancel->load(std::memory_order_acquire)) return;
            rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
        } while (rc == EINTR);
        now = monoNowNs();
        if (canTsc && now > tBefore && (now - tBefore) >= 2 * kMs) {
            const uint64_t tscAfter = readTscP();
            if (tscAfter > tscBefore) refineTscTicksPerNs(tscAfter - tscBefore, now - tBefore);
        }
        if (sliceDeadline == coarseDeadline) {
            recordSleepOvershoot(subSat(now, coarseDeadline));
            break;
        }
    }

    if (spinNs == 0) return;

    // Hardware C0.1 timed wait tail (MWAITX / TPAUSE) until ~2 us before targetNs.
    if (canTsc && (cpu.hasMwaitx || cpu.hasTpause)) {
        while (now + kCpuTimedWaitMinNs < targetNs) {
            if (cancel && cancel->load(std::memory_order_acquire)) return;
            cpuTimedWait(targetNs - now, readTscP(), cancel);
            now = monoNowNs();
        }
    }

    // Sub-microsecond finish using invariant RDTSCP, confirmed against CLOCK_MONOTONIC.
    if (canTsc && now < targetNs) {
        const uint64_t scale = tscScaleQ32();
        if (scale > 0) {
            const uint64_t targetTsc = readTscP() + nsToTscTicks(targetNs - now, scale);
            while (readTscP() < targetTsc) {
                if (cancel && cancel->load(std::memory_order_acquire)) return;
                cpuPause();
            }
            now = monoNowNs();
        }
    }

    while (now < targetNs) {
        if (cancel && cancel->load(std::memory_order_acquire)) return;
        cpuPause();
        now = monoNowNs();
    }
}

} // namespace vktuning
