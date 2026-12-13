// vkt_util.h -- logging, OS/ioctl helpers, hashing, and math utilities.
#pragma once

// XXH3 is compiled in rather than linked: the record hash runs once per bind
// and has to inline.
#define XXH_INLINE_ALL
#include <xxhash.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <format>
#include <print>
#include <ranges>
#include <span>
#include <string_view>
#include <sys/ioctl.h>
#include <type_traits>
#include <unistd.h>
#include <utility>

#include "vkt_config.h"

namespace vktuning {

// -------------------------------------------------------------------- concepts

template <typename T>
concept Arithmetic = std::integral<T> || std::floating_point<T>;
template <typename T>
concept FunctionPointer = std::is_pointer_v<T> && std::is_function_v<std::remove_pointer_t<T>>;

// ------------------------------------------------------------------ logging/os

// Gated by VK_TUNING_LOG; only create and destroy paths log.
template <typename... Args>
inline void logMsg(const Config& cfg, std::format_string<Args...> fmt, Args&&... args) {
    if (!cfg.log.enabled) return;
    std::println(stderr, "[vkLayer_tuning] {}", std::format(fmt, std::forward<Args>(args)...));
}

[[nodiscard]] inline long currentPid() {
    return static_cast<long>(getpid());
}

// Retrying kernel ioctl wrapper (retries on EINTR / EAGAIN).
[[nodiscard]] inline bool drmIoctl(int fd, unsigned long req, void* arg) {
    int rc = 0;
    do {
        rc = ioctl(fd, req, arg);
    } while (rc == -1 && (errno == EINTR || errno == EAGAIN));
    return rc == 0;
}

// Low-watermark drain target when a budget is exceeded (12.5% band, capped at
// 256 MB) so pressure drains a contiguous batch instead of drip-evicting.
[[nodiscard]] inline uint64_t pressureDrainTarget(uint64_t budget) {
    constexpr uint64_t kMaxHysteresis = 256ull << 20u;
    uint64_t band = budget / 8;
    if (band > kMaxHysteresis) band = kMaxHysteresis;
    return budget - band;
}

// Minimum safe bytes worth draining in one batch while under soft pressure
// (between budget and budget + hysteresis band).
[[nodiscard]] inline uint64_t pressureMinBatch(uint64_t budget) {
    constexpr uint64_t kMaxMinBatch = 32ull << 20u;
    uint64_t batch = budget / 32;
    if (batch > kMaxMinBatch) batch = kMaxMinBatch;
    return batch;
}

// Hard pressure ceiling above which safe entries drain regardless of minBatch.
[[nodiscard]] inline uint64_t pressureHardCeiling(uint64_t budget) {
    const uint64_t band = budget - pressureDrainTarget(budget);
    return (UINT64_MAX - budget >= band) ? (budget + band) : UINT64_MAX;
}

// --------------------------------------------------------------- hash and math

// XXH3 over n bytes; h seeds it, so calls chain into one key.
[[nodiscard]] inline uint64_t hashBytes(uint64_t h, const void* p, size_t n) {
    return XXH3_64bits_withSeed(p, n, h);
}

// SplitMix64 avalanche for 64-bit integers and handle keys.
[[nodiscard]] inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30u;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27u;
    x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31u);
}

[[nodiscard]] inline uint16_t readBe16(const uint8_t* p) {
    return static_cast<uint16_t>((static_cast<uint32_t>(p[0]) << 8u) | static_cast<uint32_t>(p[1]));
}

[[nodiscard]] inline uint16_t readLe16(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u));
}

[[nodiscard]] inline uint32_t readLe24(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u);
}

[[nodiscard]] inline uint32_t priorityToBits(float priority) {
    const float canonical = (priority == 0.0f) ? 0.0f : priority;
    return std::bit_cast<uint32_t>(canonical);
}

[[nodiscard]] inline float bitsToPriority(uint32_t bits) {
    return std::bit_cast<float>(bits);
}

template <Arithmetic T> [[nodiscard]] inline T subSat(T a, T b) {
    return a >= b ? (a - b) : T{0};
}

[[nodiscard]] inline uint64_t divCeilU64(uint64_t a, uint64_t b) {
    return b ? (a / b + (a % b != 0 ? 1ull : 0ull)) : 0;
}

template <std::integral T> [[nodiscard]] inline T emaUpdate(T prev, T sample, uint32_t shift) {
    const T weight = static_cast<T>(1ull << shift);
    return (prev * (weight - 1) + sample) / weight;
}

template <std::integral T>
inline void emaInitOrUpdate(T& ema, bool& initialized, T sample, uint32_t shift) {
    if (!initialized) {
        ema = sample;
        initialized = true;
    } else {
        ema = emaUpdate(ema, sample, shift);
    }
}

[[nodiscard]] inline uint64_t decayToward(uint64_t cur, uint64_t target, uint32_t shift) {
    if (cur <= target) return target;
    const uint64_t diff = cur - target;
    return cur - std::max<uint64_t>(diff >> shift, 1);
}

template <typename T>
    requires std::is_trivially_copyable_v<T>
[[nodiscard]] inline T loadRelaxed(const std::atomic<T>& v) {
    return v.load(std::memory_order_relaxed);
}

template <std::totally_ordered T> inline void updateAtomicMax(std::atomic<T>& target, T value) {
    if (value > target.load(std::memory_order_relaxed))
        target.store(value, std::memory_order_relaxed);
}

template <std::totally_ordered T> [[nodiscard]] inline T median3(T a, T b, T c) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return b;
}

template <size_t kCap, std::totally_ordered T>
    requires(kCap > 0)
[[nodiscard]] inline T percentileOf(std::span<const T> samples, uint32_t pct) {
    const size_t n = std::min(samples.size(), kCap);
    if (n == 0) return T{};
    std::array<T, kCap> sorted{};
    std::copy_n(samples.data(), n, sorted.data());
    std::ranges::sort(std::span(sorted).first(n));
    const size_t idx = std::min((n * pct) / 100, n - 1);
    return sorted[idx];
}

} // namespace vktuning
