// vkt_util_lock.h -- spinlock, compile-time lock hierarchy proofs, Guarded<T>, and Clang TSA
// macros.
#pragma once

#include <atomic>
#include <concepts>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <stop_token>
#include <thread>

#include "vkt_wait.h"

// Compile-time thread-safety annotations expanded from CMake's VKT_TSA_ENABLED (0 or 1).
#define VKT_TSA_CAT_IMPL(a, b) a##b
#define VKT_TSA_CAT(a, b) VKT_TSA_CAT_IMPL(a, b)
#define VKT_TSA_0(...)
#define VKT_TSA_1(...) __attribute__((__VA_ARGS__))
#define VKT_TSA(...) VKT_TSA_CAT(VKT_TSA_, VKT_TSA_ENABLED)(__VA_ARGS__)

#define VKT_CAPABILITY(x) VKT_TSA(capability(x))
#define VKT_SCOPED_CAPABILITY VKT_TSA(scoped_lockable)
#define VKT_GUARDED_BY(x) VKT_TSA(guarded_by(x))
#define VKT_REQUIRES(...) VKT_TSA(requires_capability(__VA_ARGS__))
#define VKT_REQUIRES_SHARED(...) VKT_TSA(requires_shared_capability(__VA_ARGS__))
#define VKT_ACQUIRE(...) VKT_TSA(acquire_capability(__VA_ARGS__))
#define VKT_ACQUIRE_SHARED(...) VKT_TSA(acquire_shared_capability(__VA_ARGS__))
#define VKT_RELEASE(...) VKT_TSA(release_capability(__VA_ARGS__))
#define VKT_EXCLUDES(...) VKT_TSA(locks_excluded(__VA_ARGS__))
#define VKT_ACQUIRED_BEFORE(...) VKT_TSA(acquired_before(__VA_ARGS__))
#define VKT_ACQUIRED_AFTER(...) VKT_TSA(acquired_after(__VA_ARGS__))

namespace vktuning {

// Test-and-test-and-set spinlock with pause backoff for short critical sections.
class SpinLock {
public:
    void lock() {
        if (!locked_.exchange(1, std::memory_order_acquire)) return;
        uint32_t spins = 0;
        for (;;) {
            while (locked_.load(std::memory_order_relaxed)) {
                cpuPause();
                if (++spins >= 64) {
                    std::this_thread::yield();
                    spins = 0;
                }
            }
            if (!locked_.exchange(1, std::memory_order_acquire)) return;
        }
    }
    void unlock() { locked_.store(0, std::memory_order_release); }

private:
    std::atomic<uint8_t> locked_{0};
};

// Zero-cost compile-time proof that a mutex tagged with `Tag` is currently held.
template <typename Tag> class LockProof {
    template <typename, typename> friend class TaggedLock;
    template <typename, typename> friend class TaggedSharedLock;
    constexpr LockProof() = default;
};

template <typename Tag>
concept OrderedLockTag = requires {
    { Tag::kLevel } -> std::convertible_to<uint32_t>;
};

// Tagged mutex locked via TaggedLock / TaggedSharedLock for static lock ordering and Clang TSA.
template <typename Tag, typename MutexT = std::mutex> class VKT_CAPABILITY("mutex") TaggedMutex {
public:
    TaggedMutex() = default;
    TaggedMutex(const TaggedMutex&) = delete;
    TaggedMutex& operator=(const TaggedMutex&) = delete;

    [[nodiscard]] MutexT& native() noexcept { return mtx_; }

private:
    MutexT mtx_;
};

// Exclusive scoped lock issuing a LockProof<Tag> and verifying static nesting order.
template <typename Tag, typename MutexT = std::mutex> class VKT_SCOPED_CAPABILITY TaggedLock {
public:
    explicit TaggedLock(TaggedMutex<Tag, MutexT>& m) VKT_ACQUIRE(m) : lk_(m.native()) {}

    template <OrderedLockTag OuterTag>
        requires OrderedLockTag<Tag>
    TaggedLock(TaggedMutex<Tag, MutexT>& m, LockProof<OuterTag>) VKT_ACQUIRE(m) : lk_(m.native()) {
        static_assert(OuterTag::kLevel < Tag::kLevel,
                      "Lock order violation: inner lock level must exceed outer lock level");
    }

    ~TaggedLock() VKT_RELEASE() = default;

    TaggedLock(const TaggedLock&) = delete;
    TaggedLock& operator=(const TaggedLock&) = delete;

    // Non-static so callers must hold a TaggedLock instance to mint a proof.
    // cppcheck-suppress functionStatic
    [[nodiscard]] LockProof<Tag> proof() const noexcept { return {}; }
    void lock() VKT_ACQUIRE() { lk_.lock(); }
    void unlock() VKT_RELEASE() { lk_.unlock(); }
    void wait(std::condition_variable& cv)
        requires std::same_as<MutexT, std::mutex>
    {
        cv.wait(lk_);
    }

    template <typename Pred>
    bool wait(std::condition_variable_any& cv, const std::stop_token& st, Pred&& pred) {
        return cv.wait(lk_, st, std::forward<Pred>(pred));
    }

    template <typename Duration, typename Pred>
    bool wait_for(std::condition_variable_any& cv, const std::stop_token& st, const Duration& dur,
                  Pred&& pred) {
        return cv.wait_for(lk_, st, dur, std::forward<Pred>(pred));
    }

private:
    std::unique_lock<MutexT> lk_;
};

// Shared-reader scoped lock over TaggedMutex<Tag, std::shared_mutex>.
template <typename Tag, typename MutexT = std::shared_mutex>
class VKT_SCOPED_CAPABILITY TaggedSharedLock {
public:
    explicit TaggedSharedLock(TaggedMutex<Tag, MutexT>& m) VKT_ACQUIRE_SHARED(m)
        : lk_(m.native()) {}

    template <OrderedLockTag OuterTag>
        requires OrderedLockTag<Tag>
    TaggedSharedLock(TaggedMutex<Tag, MutexT>& m, LockProof<OuterTag>) VKT_ACQUIRE_SHARED(m)
        : lk_(m.native()) {
        static_assert(OuterTag::kLevel < Tag::kLevel,
                      "Lock order violation: inner lock level must exceed outer lock level");
    }

    ~TaggedSharedLock() VKT_RELEASE() = default;

    TaggedSharedLock(const TaggedSharedLock&) = delete;
    TaggedSharedLock& operator=(const TaggedSharedLock&) = delete;

    // Non-static so callers must hold a TaggedSharedLock instance to mint a proof.
    // cppcheck-suppress functionStatic
    [[nodiscard]] LockProof<Tag> proof() const noexcept { return {}; }

private:
    std::shared_lock<MutexT> lk_;
};

// Pairs state `T` with its protecting mutex so `T` cannot be accessed unlocked.
template <typename T, typename MutexT = std::mutex> class Guarded {
public:
    class Guard {
    public:
        Guard(T& data, MutexT& mtx) : lk_(mtx), data_(&data) {}
        [[nodiscard]] T* operator->() noexcept { return data_; }
        [[nodiscard]] T& operator*() noexcept { return *data_; }

    private:
        std::unique_lock<MutexT> lk_;
        T* data_;
    };

    class ConstGuard {
    public:
        ConstGuard(const T& data, MutexT& mtx) : lk_(mtx), data_(&data) {}
        [[nodiscard]] const T* operator->() const noexcept { return data_; }
        [[nodiscard]] const T& operator*() const noexcept { return *data_; }

    private:
        std::unique_lock<MutexT> lk_;
        const T* data_;
    };

    Guarded() = default;
    template <typename... Args>
        requires std::constructible_from<T, Args...>
    explicit Guarded(Args&&... args) : data_(std::forward<Args>(args)...) {}

    [[nodiscard]] Guard lock() { return Guard(data_, mtx_); }
    [[nodiscard]] ConstGuard lock() const { return ConstGuard(data_, mtx_); }

private:
    mutable MutexT mtx_;
    T data_{};
};

} // namespace vktuning
