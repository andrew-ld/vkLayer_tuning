// vkt_wait.cpp -- low-level monotonic/TSC timing, calibrated device clocks, and hardware waits.
#include "vkt_wait.h"

#include <algorithm>
#include <cerrno>
#include <cpuid.h>
#include <ctime>
#include <mutex>
#include <sys/prctl.h>

#include "vkt_util.h"

namespace vktuning {

namespace {

constexpr uint64_t kMinTscScaleQ32 = 1ull << 31u;  // 0.5 GHz floor
constexpr uint64_t kMaxTscScaleQ32 = 10ull << 32u; // 10.0 GHz ceiling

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
            info.hasMwaitx = (c & (1u << 29u)) != 0;
            info.hasRdtscp = (d & (1u << 27u)) != 0;
        }
        if (__get_cpuid(0x80000007u, &a, &b, &c, &d)) {
            info.hasInvariantTsc = (d & (1u << 8u)) != 0;
        }
    }
    if (__get_cpuid_max(0u, nullptr) >= 7u && __get_cpuid_count(7u, 0u, &a, &b, &c, &d)) {
        info.hasTpause = (c & (1u << 5u)) != 0;
    }

    if (!info.hasRdtscp || !info.hasInvariantTsc) {
        info.hasMwaitx = false;
        info.hasTpause = false;
    }
    return info;
}

uint64_t computeScaleQ32(uint64_t tscDelta, uint64_t nsDelta) {
    if (tscDelta == 0 || nsDelta == 0) return 0;
    const u128 num = static_cast<u128>(tscDelta) << 32u;
    const auto scale = static_cast<uint64_t>(num / nsDelta);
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
    const auto lo = static_cast<uint32_t>(targetTsc);
    const auto hi = static_cast<uint32_t>(targetTsc >> 32u);
    const uint32_t ctrl = 1u; // C0.1 lowest wake latency
    asm volatile("tpause %0" : : "r"(ctrl), "a"(lo), "d"(hi) : "cc", "memory");
}

void setThreadMinTimerSlack() {
    thread_local bool configured = false;
    if (configured) return;
    prctl(PR_SET_TIMERSLACK, 1ul, 0ul, 0ul, 0ul);
    configured = true;
}

void refineTscTicksPerNs(uint64_t tscDelta, Nanos elapsed) {
    if (gTscRefineCount.load(std::memory_order_relaxed) >= 4 || elapsed <= Nanos::zero()) return;
    const uint64_t scale = computeScaleQ32(tscDelta, toNsU64(elapsed));
    if (scale == 0) return;
    gTscScaleQ32.store(scale, std::memory_order_relaxed);
    gTscRefineCount.fetch_add(1, std::memory_order_relaxed);
}

void cpuTimedWait(Nanos remaining, uint64_t nowTsc, const std::atomic<bool>* cancel) {
    if (remaining <= kCpuTimedWaitMin) {
        cpuPause();
        return;
    }
    const uint64_t scale = tscScaleQ32();
    if (scale == 0) {
        cpuPause();
        return;
    }

    const CpuWaitInfo& info = cpuWaitInfo();
    const Nanos waitDur = remaining - kCpuTimedWaitGuard;
    const uint64_t ticks = nsToTscTicks(waitDur, scale);
    if (ticks == 0) {
        cpuPause();
        return;
    }

    if (info.hasMwaitx) {
        const auto maxTicks = static_cast<uint32_t>(std::min<uint64_t>(ticks, kMaxMwaitxTicks));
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

MonoTime MonoClock::now() noexcept {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return MonoTime{Secs{ts.tv_sec} + Nanos{ts.tv_nsec}};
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

    std::call_once(gTscInitOnce, [] {
        setThreadMinTimerSlack();
        const MonoTime t0 = MonoClock::now();
        const uint64_t c0 = readTscP();
        struct timespec req{};
        req.tv_nsec = Nanos{kTscCalibSleep}.count();
        int rc = 0;
        do {
            rc = clock_nanosleep(CLOCK_MONOTONIC, 0, &req, &req);
        } while (rc == EINTR);
        const MonoTime t1 = MonoClock::now();
        const uint64_t c1 = readTscP();
        if (t1 > t0 && c1 > c0) {
            const uint64_t initScale = computeScaleQ32(c1 - c0, toNsU64(t1 - t0));
            if (initScale != 0) gTscScaleQ32.store(initScale, std::memory_order_relaxed);
        }
    });
    return gTscScaleQ32.load(std::memory_order_relaxed);
}

// ------------------------------------------------------------- CalibratedClock

void CalibratedClock::update(uint64_t devTick, MonoTime mono, Nanos maxDeviation, MonoTime now) {
    if (mono == MonoTime{} || maxDeviation > kMaxCalibDeviation) return;
    refDevTick = devTick;
    refDevNs = static_cast<uint64_t>(static_cast<double>(devTick) * timestampPeriod);
    refMono = mono;
    lastCalib = now;
    valid = true;
}

std::optional<MonoTime> CalibratedClock::deviceTickToMono(uint64_t devTick) const {
    if (devTick == 0 || !valid) return std::nullopt;
    const auto tickDelta = static_cast<int64_t>(devTick - refDevTick);
    const NanosF delta{static_cast<double>(tickDelta) * timestampPeriod};
    if (delta < -kMaxCalibDelta || delta > kMaxCalibDelta) return std::nullopt;
    const MonoTime mono = refMono + std::chrono::duration_cast<Nanos>(delta);
    return mono > MonoTime{} ? std::optional<MonoTime>{mono} : std::nullopt;
}

std::optional<MonoTime> CalibratedClock::queueEndToMono(uint64_t rawQueueEndNs,
                                                        VkTimeDomainKHR domain) const {
    if (rawQueueEndNs == 0) return std::nullopt;
    if (domain == VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR ||
        domain == VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR)
        return fromRawMonoNs(rawQueueEndNs);
    if (!valid) return std::nullopt;
    const Nanos delta{static_cast<int64_t>(rawQueueEndNs - refDevNs)};
    if (delta < -kMaxCalibDelta || delta > kMaxCalibDelta) return std::nullopt;
    const MonoTime mono = refMono + delta;
    return mono > MonoTime{} ? std::optional<MonoTime>{mono} : std::nullopt;
}

// ------------------------------------------------------------- AdaptiveSleeper

void AdaptiveSleeper::configure(Micros spin) {
    const Nanos base = clampNonNeg(spin);
    baseSpin_.store(base, std::memory_order_relaxed);
    currentSpin_.store(base, std::memory_order_relaxed);
    emaOvershoot_.store(base > Nanos::zero() ? std::min<Nanos>(kSleeperDefaultOvershoot, base)
                                             : Nanos::zero(),
                        std::memory_order_relaxed);
}

void AdaptiveSleeper::recordSleepOvershoot(Nanos overshoot) {
    const Nanos base = baseSpin_.load(std::memory_order_relaxed);
    if (base <= Nanos::zero()) return;
    // Clamp extreme preemption spikes (e.g. debugger/suspend) so one stall does not pin spin high.
    const Nanos clamped = std::min<Nanos>(clampNonNeg(overshoot), kMaxAdaptiveSpin);

    Nanos prevEma = emaOvershoot_.load(std::memory_order_relaxed);
    Nanos nextEma{0};
    do {
        nextEma = emaUpdate(prevEma, clamped, 3);
    } while (!emaOvershoot_.compare_exchange_weak(prevEma, nextEma, std::memory_order_relaxed));

    Nanos cur = currentSpin_.load(std::memory_order_relaxed);
    Nanos nextCur{0};
    do {
        if (clamped > cur) {
            nextCur = std::min<Nanos>(kMaxAdaptiveSpin, clamped + kSleeperSpikePad);
        } else {
            const Nanos floor = std::max<Nanos>(base, nextEma + kSleeperFloorPad);
            nextCur = decayToward(cur, floor, 4);
        }
    } while (!currentSpin_.compare_exchange_weak(cur, nextCur, std::memory_order_relaxed));
}

void AdaptiveSleeper::sleepUntil(MonoTime target, const std::atomic<bool>* cancel) {
    MonoTime now = MonoClock::now();
    if (now >= target) return;

    setThreadMinTimerSlack();

    const Nanos spin = observedSpin();
    const CpuWaitInfo& cpu = cpuWaitInfo();
    const bool canTsc = cpu.hasRdtscp && cpu.hasInvariantTsc;

    while (now + spin < target) {
        if (cancel && cancel->load(std::memory_order_acquire)) return;
        const MonoTime coarseDeadline = target - spin;
        const MonoTime sliceDeadline =
            (coarseDeadline - now > kMaxSleepSlice) ? (now + kMaxSleepSlice) : coarseDeadline;
        const Secs sec = std::chrono::duration_cast<Secs>(sliceDeadline.time_since_epoch());
        const Nanos rem = sliceDeadline.time_since_epoch() - sec;
        struct timespec ts{};
        ts.tv_sec = sec.count();
        ts.tv_nsec = rem.count();

        const MonoTime tBefore = now;
        const uint64_t tscBefore = canTsc ? readTscP() : 0;
        int rc = 0;
        do {
            if (cancel && cancel->load(std::memory_order_acquire)) return;
            rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
        } while (rc == EINTR);
        now = MonoClock::now();
        if (canTsc && (now - tBefore) >= kTscRefineMinElapsed) {
            const uint64_t tscAfter = readTscP();
            if (tscAfter > tscBefore) refineTscTicksPerNs(tscAfter - tscBefore, now - tBefore);
        }
        if (sliceDeadline == coarseDeadline) {
            recordSleepOvershoot(clampNonNeg(now - coarseDeadline));
            break;
        }
    }

    if (spin <= Nanos::zero()) return;

    // Hardware C0.1 timed wait tail (MWAITX / TPAUSE) until ~2 us before target.
    if (canTsc && (cpu.hasMwaitx || cpu.hasTpause)) {
        while (now + kCpuTimedWaitMin < target) {
            if (cancel && cancel->load(std::memory_order_acquire)) return;
            cpuTimedWait(target - now, readTscP(), cancel);
            now = MonoClock::now();
        }
    }

    // Sub-microsecond finish using invariant RDTSCP, confirmed against CLOCK_MONOTONIC.
    if (canTsc && now < target) {
        const uint64_t scale = tscScaleQ32();
        if (scale > 0) {
            const uint64_t targetTsc = readTscP() + nsToTscTicks(target - now, scale);
            while (readTscP() < targetTsc) {
                if (cancel && cancel->load(std::memory_order_acquire)) return;
                cpuPause();
            }
            now = MonoClock::now();
        }
    }

    while (now < target) {
        if (cancel && cancel->load(std::memory_order_acquire)) return;
        cpuPause();
        now = MonoClock::now();
    }
}

} // namespace vktuning
