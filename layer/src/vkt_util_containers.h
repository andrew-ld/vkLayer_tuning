// vkt_util_containers.h -- handle hash maps, rolling ring buffer, open-addressed set, and wait-free
// handle registry.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <ranges>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "vkt_util.h"
#include "vkt_util_lock.h"

namespace vktuning {

// Strongly-typed 64-bit handle/ID key preventing cross-domain lookup mix-ups.
template <typename Tag> struct HandleKey {
    uint64_t raw = 0;

    constexpr bool operator==(const HandleKey&) const = default;
    constexpr auto operator<=>(const HandleKey&) const = default;
    [[nodiscard]] constexpr bool valid() const noexcept { return raw != 0; }
};

struct TrackerIdTag {};
using TrackerId = HandleKey<TrackerIdTag>;

template <typename T>
concept KeyLike = std::same_as<T, uint64_t> || requires(const T& k) {
    { k.raw } -> std::convertible_to<uint64_t>;
};

[[nodiscard]] constexpr uint64_t rawKey(uint64_t k) noexcept {
    return k;
}

template <typename Tag> [[nodiscard]] constexpr uint64_t rawKey(HandleKey<Tag> k) noexcept {
    return k.raw;
}

template <typename K> [[nodiscard]] constexpr K makeKey(uint64_t raw) noexcept {
    if constexpr (std::same_as<K, uint64_t>)
        return raw;
    else
        return K{raw};
}

// SplitMix64 hash for uint64_t, HandleKey<Tag>, and pointer keys so aligned
// Vulkan/Wayland handles do not cluster under libstdc++'s identity hash.
struct Mix64Hash {
    [[nodiscard]] size_t operator()(uint64_t k) const noexcept { return mix64(k); }
    template <typename Tag> [[nodiscard]] size_t operator()(HandleKey<Tag> k) const noexcept {
        return mix64(k.raw);
    }
    template <typename T> [[nodiscard]] size_t operator()(const T* p) const noexcept {
        return mix64(reinterpret_cast<uintptr_t>(p));
    }
};

template <typename K, typename V> using HandleMap = std::unordered_map<K, V, Mix64Hash>;
template <typename K, typename V> using HandleMultiMap = std::unordered_multimap<K, V, Mix64Hash>;
template <typename K> using HandleSet = std::unordered_set<K, Mix64Hash>;

// In-place order-preserving compaction of a std::vector.
template <typename T, std::predicate<const T&> Pred>
inline void compactVector(std::vector<T>& v, Pred&& keep) {
    size_t kept = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        if (!keep(v[i])) continue;
        if (kept != i) v[kept] = std::move(v[i]);
        ++kept;
    }
    v.resize(kept);
}

// In-place adjacent merge over v[start..end), returning the number of merged items.
template <typename T, std::predicate<T&, const T&> MergeFn>
inline uint64_t compactAdjacent(std::vector<T>& v, size_t start, MergeFn&& tryMerge) {
    const size_t before = v.size();
    if (before <= start + 1) return 0;
    size_t out = start;
    for (size_t i = start; i < v.size(); ++i) {
        if (out > start && tryMerge(v[out - 1], v[i])) continue;
        if (out != i) v[out] = std::move(v[i]);
        ++out;
    }
    v.resize(out);
    return before - out;
}

// Fixed-capacity rolling ring buffer for sliding windows and telemetry samples.
template <typename T, uint32_t kCap>
    requires(kCap > 0)
class RollingRing {
public:
    void clear(const T& fillVal = T{}) {
        std::ranges::fill(buf_, fillVal);
        pos_ = 0;
        count_ = 0;
    }

    void push(const T& v) {
        buf_[pos_] = v;
        pos_ = (pos_ + 1) % kCap;
        if (count_ < kCap) count_++;
    }

    [[nodiscard]] uint32_t count() const { return count_; }
    [[nodiscard]] bool empty() const { return count_ == 0; }
    [[nodiscard]] const T* data() const { return buf_.data(); }
    [[nodiscard]] std::span<const T> active() const { return std::span(buf_).first(count_); }
    [[nodiscard]] const T& operator[](uint32_t i) const { return buf_[i]; }

    // 0 = most recently pushed element, 1 = previous, etc.
    [[nodiscard]] const T& fromNewest(uint32_t back) const {
        return buf_[(pos_ + kCap - 1 - back) % kCap];
    }

    [[nodiscard]] T percentile(uint32_t pct) const
        requires std::totally_ordered<T>
    {
        return percentileOf<kCap>(active(), pct);
    }

private:
    std::array<T, kCap> buf_{};
    uint32_t pos_ = 0;
    uint32_t count_ = 0;
};

// Reusable open-addressed key set (keeps storage warm across calls).
template <KeyLike K = uint64_t> struct SmallKeySet {
    std::vector<uint64_t> slots;
    size_t count = 0;
    bool hasZero = false;

    void clear() {
        if (slots.size() > 1024 && count * 8 < slots.size()) {
            slots.assign(64, 0);
        } else if (count != 0) {
            std::ranges::fill(slots, uint64_t{0});
        }
        count = 0;
        hasZero = false;
    }

    bool insert(K keyVal) {
        const uint64_t key = rawKey(keyVal);
        if (key == 0) {
            if (hasZero) return false;
            hasZero = true;
            return true;
        }
        if (slots.empty() || (count + 1) * 2 > slots.size()) grow();
        const size_t mask = slots.size() - 1;
        size_t i = mix64(key) & mask;
        for (;;) {
            const uint64_t cur = slots[i];
            if (cur == 0) {
                slots[i] = key;
                count++;
                return true;
            }
            if (cur == key) return false;
            i = (i + 1) & mask;
        }
    }

private:
    void grow() {
        const size_t newCap = slots.empty() ? 32 : slots.size() * 2;
        std::vector<uint64_t> next(newCap, 0);
        const size_t mask = newCap - 1;
        for (uint64_t k : slots) {
            if (k == 0) continue;
            size_t i = mix64(k) & mask;
            while (next[i] != 0)
                i = (i + 1) & mask;
            next[i] = k;
        }
        slots.swap(next);
    }
};

// Immortal append-only SoA chunk table for wait-free strongly-typed handle lookups.
// Keys are published last (release/acquire); highWater bounds reader scans.
template <KeyLike KeyT, typename Val, uint32_t kSlots>
    requires(kSlots > 0)
class HandleRegistry {
public:
    HandleRegistry() = default;
    HandleRegistry(const HandleRegistry&) = delete;
    HandleRegistry& operator=(const HandleRegistry&) = delete;

    ~HandleRegistry() = default;

    template <std::predicate<const Val&> Fn>
    [[nodiscard]] bool find(KeyT keyVal, Fn&& readVal) const {
        const uint64_t key = rawKey(keyVal);
        for (Chunk* c = head_.load(std::memory_order_acquire); c;
             c = c->next.load(std::memory_order_acquire)) {
            const uint32_t hw = c->highWater.load(std::memory_order_acquire);
            for (uint32_t i = 0; i < hw; ++i) {
                if (c->keys[i].load(std::memory_order_acquire) != key) continue;
                return readVal(c->vals[i]);
            }
        }
        return false;
    }

    template <std::predicate<Val&> ExistingFn, std::invocable<Val&> WriteFn>
    void insert(KeyT keyVal, ExistingFn&& onExisting, WriteFn&& writeVal) {
        const uint64_t key = rawKey(keyVal);
        TaggedLock lk(mtx_);
        Chunk* targetChunk = nullptr;
        uint32_t targetSlot = 0;
        for (Chunk* c = head_.load(std::memory_order_relaxed); c;
             c = c->next.load(std::memory_order_relaxed)) {
            const uint32_t hw = c->highWater.load(std::memory_order_relaxed);
            for (uint32_t i = 0; i < hw; ++i) {
                const uint64_t existing = c->keys[i].load(std::memory_order_relaxed);
                if (existing == key && onExisting(c->vals[i])) {
                    c->keys[i].store(key, std::memory_order_release);
                    return;
                }
                if (existing == 0 && !targetChunk) {
                    targetChunk = c;
                    targetSlot = i;
                }
            }
            if (!targetChunk && hw < kSlots) {
                targetChunk = c;
                targetSlot = hw;
            }
        }

        if (!targetChunk) {
            targetChunk = addChunkLocked();
            targetSlot = 0;
        }

        writeVal(targetChunk->vals[targetSlot]);
        targetChunk->keys[targetSlot].store(key, std::memory_order_release);
        const uint32_t hw = targetChunk->highWater.load(std::memory_order_relaxed);
        if (targetSlot >= hw)
            targetChunk->highWater.store(targetSlot + 1, std::memory_order_release);
    }

    template <std::invocable<Val&> ClearFn> void eraseKey(KeyT keyVal, ClearFn&& clearVal) {
        const uint64_t key = rawKey(keyVal);
        TaggedLock lk(mtx_);
        for (Chunk* c = head_.load(std::memory_order_relaxed); c;
             c = c->next.load(std::memory_order_relaxed)) {
            const uint32_t hw = c->highWater.load(std::memory_order_relaxed);
            for (uint32_t i = 0; i < hw; ++i) {
                if (c->keys[i].load(std::memory_order_relaxed) != key) continue;
                c->keys[i].store(0, std::memory_order_release);
                clearVal(c->vals[i]);
                return;
            }
        }
    }

    template <std::predicate<KeyT, const Val&> Pred, std::invocable<Val&> ClearFn>
    void eraseIf(Pred&& pred, ClearFn&& clearVal) {
        TaggedLock lk(mtx_);
        for (Chunk* c = head_.load(std::memory_order_relaxed); c;
             c = c->next.load(std::memory_order_relaxed)) {
            const uint32_t hw = c->highWater.load(std::memory_order_relaxed);
            for (uint32_t i = 0; i < hw; ++i) {
                const uint64_t k = c->keys[i].load(std::memory_order_relaxed);
                if (k == 0 || !pred(makeKey<KeyT>(k), c->vals[i])) continue;
                c->keys[i].store(0, std::memory_order_release);
                clearVal(c->vals[i]);
            }
        }
    }

private:
    struct RegistryLock {};

    struct Chunk {
        std::atomic<Chunk*> next{nullptr};
        std::atomic<uint32_t> highWater{0};
        std::array<std::atomic<uint64_t>, kSlots> keys{};
        std::array<Val, kSlots> vals{};
    };

    Chunk* addChunkLocked() VKT_REQUIRES(mtx_) {
        auto owned = std::make_unique<Chunk>();
        Chunk* chunk = owned.get();
        ownedChunks_.push_back(std::move(owned));
        if (tail_)
            tail_->next.store(chunk, std::memory_order_release);
        else
            head_.store(chunk, std::memory_order_release);
        tail_ = chunk;
        return chunk;
    }

    std::atomic<Chunk*> head_{nullptr};
    TaggedMutex<RegistryLock> mtx_;
    std::vector<std::unique_ptr<Chunk>> ownedChunks_ VKT_GUARDED_BY(mtx_);
    Chunk* tail_ VKT_GUARDED_BY(mtx_) = nullptr;
};

} // namespace vktuning

template <typename Tag> struct std::formatter<vktuning::HandleKey<Tag>> : std::formatter<uint64_t> {
    auto format(vktuning::HandleKey<Tag> key, auto& ctx) const {
        return std::formatter<uint64_t>::format(key.raw, ctx);
    }
};
