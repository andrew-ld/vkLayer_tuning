// vkt_util_time.h -- type-safe std::chrono duration/clock types and timing helpers.
#pragma once

#include <algorithm>
#include <chrono>
#include <concepts>
#include <cstdint>
#include <type_traits>

namespace vktuning {

using Nanos = std::chrono::nanoseconds;
using Micros = std::chrono::microseconds;
using Millis = std::chrono::milliseconds;
using Secs = std::chrono::seconds;

using NanosF = std::chrono::duration<double, std::nano>;
using MillisF = std::chrono::duration<double, std::milli>;
using SecsF = std::chrono::duration<double>;

template <typename T> struct IsChronoDuration : std::false_type {};
template <typename Rep, typename Period>
struct IsChronoDuration<std::chrono::duration<Rep, Period>> : std::true_type {};

template <typename T>
concept ChronoDuration = IsChronoDuration<std::remove_cvref_t<T>>::value;

// Monotonic host clock backed directly by CLOCK_MONOTONIC (matching Vulkan
// VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR and clock_nanosleep TIMER_ABSTIME).
struct MonoClock {
    using rep = int64_t;
    using period = std::nano;
    using duration = Nanos;
    using time_point = std::chrono::time_point<MonoClock>;
    static constexpr bool is_steady = true;

    [[nodiscard]] static time_point now() noexcept;
};
using MonoTime = MonoClock::time_point;

template <ChronoDuration D> [[nodiscard]] constexpr D clampNonNeg(D d) noexcept {
    return d > D::zero() ? d : D::zero();
}

[[nodiscard]] constexpr Nanos emaUpdate(Nanos prev, Nanos sample, uint32_t shift) noexcept {
    const int64_t weight = int64_t{1} << shift;
    return (prev * (weight - 1) + sample) / weight;
}

constexpr void emaInitOrUpdate(Nanos& ema, bool& initialized, Nanos sample,
                               uint32_t shift) noexcept {
    if (!initialized) {
        ema = sample;
        initialized = true;
    } else {
        ema = emaUpdate(ema, sample, shift);
    }
}

[[nodiscard]] constexpr Nanos decayToward(Nanos cur, Nanos target, uint32_t shift) noexcept {
    if (cur <= target) return target;
    const Nanos diff = cur - target;
    return cur - std::max(diff / (int64_t{1} << shift), Nanos{1});
}

[[nodiscard]] constexpr double periodToHz(NanosF period) noexcept {
    return period > NanosF::zero() ? (1.0 / SecsF{period}.count()) : 0.0;
}

[[nodiscard]] constexpr Nanos hzToPeriod(double hz) noexcept {
    return hz > 0.0 ? std::chrono::duration_cast<Nanos>(SecsF{1.0 / hz}) : Nanos::zero();
}

// Boundary conversions for Vulkan raw uint64_t timestamps/timeouts and human-readable formatting.

[[nodiscard]] constexpr uint64_t toNsU64(Nanos d) noexcept {
    return d > Nanos::zero() ? static_cast<uint64_t>(d.count()) : 0ull;
}

[[nodiscard]] constexpr uint64_t toRawMonoNs(MonoTime t) noexcept {
    return toNsU64(t.time_since_epoch());
}

[[nodiscard]] constexpr MonoTime fromRawMonoNs(uint64_t rawNs) noexcept {
    return MonoTime{Nanos{static_cast<int64_t>(rawNs)}};
}

[[nodiscard]] constexpr double toMsF64(Nanos d) noexcept {
    return MillisF{d}.count();
}

[[nodiscard]] constexpr int64_t toUsI64(Nanos d) noexcept {
    return std::chrono::duration_cast<Micros>(d).count();
}

} // namespace vktuning
