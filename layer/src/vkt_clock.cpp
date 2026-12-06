// vkt_clock.cpp -- per-lane Vulkan 1.2 timeline semaphore GPU completion tracking.
#include "vkt_clock.h"

#include <algorithm>

#include "vkt_driver.h"

namespace vktuning {

void SafetyClock::clearFastSlots() {
    for (auto& fs : fastSlots_)
        fs.store(nullptr, std::memory_order_relaxed);
    queueCount_.store(0, std::memory_order_relaxed);
}

void SafetyClock::init(const DriverFns* drv, VkDevice device) {
    std::unique_lock<std::shared_mutex> lk(queuesMtx_);
    drv_ = drv;
    device_ = device;
    queues_.clear();
    clearFastSlots();
    index_.store(0, std::memory_order_relaxed);
    inFlight_.store(0, std::memory_order_relaxed);
}

void SafetyClock::destroyLaneLocked(QueueLane& lane) {
    if (lane.timelineSem != VK_NULL_HANDLE && drv_ && drv_->DestroySemaphore)
        drv_->DestroySemaphore(device_, lane.timelineSem, nullptr);
    lane.timelineSem = VK_NULL_HANDLE;
    lane.inFlight = false;
}

void SafetyClock::destroy() {
    std::unique_lock<std::shared_mutex> lk(queuesMtx_);
    if (!drv_) return;
    for (auto& q : queues_) {
        std::lock_guard<std::mutex> qlk(q->mtx);
        destroyLaneLocked(q->submit);
        destroyLaneLocked(q->sparse);
    }
    clearFastSlots();
    queues_.clear();
    inFlight_.store(0, std::memory_order_relaxed);
}

int SafetyClock::slot(VkQueue queue, QueueKind kind) {
    std::unique_lock<std::shared_mutex> lk(queuesMtx_);
    for (size_t i = 0; i < queues_.size(); ++i) {
        if (queues_[i]->queue != queue) continue;
        std::lock_guard<std::mutex> qlk(queues_[i]->mtx);
        if (queues_[i]->kind == QueueKind::Unknown && kind != QueueKind::Unknown)
            queues_[i]->kind = kind;
        return int(i);
    }
    auto q = std::make_unique<QueueProbe>();
    q->queue = queue;
    q->kind = kind;
    QueueProbe* raw = q.get();
    const size_t idx = queues_.size();
    queues_.push_back(std::move(q));
    if (idx < kFastSlots) fastSlots_[idx].store(raw, std::memory_order_release);
    queueCount_.store(uint32_t(queues_.size()), std::memory_order_release);
    return int(idx);
}

void SafetyClock::ensureLaneSemaphoreLocked(QueueLane& lane) {
    if (lane.broken || lane.timelineSem != VK_NULL_HANDLE) return;
    if (!drv_ || !drv_->CreateSemaphore || !drv_->GetSemaphoreCounterValue) {
        lane.broken = true;
        return;
    }
    VkSemaphoreTypeCreateInfo stci{};
    stci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    stci.initialValue = 0;
    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sci.pNext = &stci;
    VkSemaphore sem = VK_NULL_HANDLE;
    if (drv_->CreateSemaphore(device_, &sci, nullptr, &sem) != VK_SUCCESS ||
        sem == VK_NULL_HANDLE) {
        lane.broken = true;
        return;
    }
    lane.timelineSem = sem;
}

void SafetyClock::pollLaneLocked(QueueLane& lane) {
    if (!lane.inFlight || lane.broken || lane.timelineSem == VK_NULL_HANDLE || !drv_ ||
        !drv_->GetSemaphoreCounterValue)
        return;
    uint64_t doneVal = 0;
    if (drv_->GetSemaphoreCounterValue(device_, lane.timelineSem, &doneVal) != VK_SUCCESS) return;
    lane.safeIndex = std::max(lane.safeIndex, doneVal);
    if (lane.safeIndex >= lane.lastSubmitIndex) {
        lane.inFlight = false;
        inFlight_.fetch_sub(1, std::memory_order_release);
    }
}

void SafetyClock::idleLaneLocked(QueueLane& lane) {
    lane.safeIndex = std::max(lane.safeIndex, lane.lastSubmitIndex);
    if (lane.inFlight) {
        lane.inFlight = false;
        inFlight_.fetch_sub(1, std::memory_order_release);
    }
}

template <typename Fn> bool SafetyClock::withProbe(int qi, Fn&& fn) {
    if (qi < 0) return false;
    if (size_t(qi) < kFastSlots) {
        QueueProbe* q = fastSlots_[size_t(qi)].load(std::memory_order_acquire);
        if (!q) return false;
        std::lock_guard<std::mutex> qlk(q->mtx);
        fn(*q);
        return true;
    }
    std::shared_lock<std::shared_mutex> slk(queuesMtx_);
    if (size_t(qi) >= queues_.size()) return false;
    QueueProbe& q = *queues_[size_t(qi)];
    std::lock_guard<std::mutex> qlk(q.mtx);
    fn(q);
    return true;
}

template <typename Fn> bool SafetyClock::forEachProbe(Fn&& fn) {
    const uint32_t n = queueCount_.load(std::memory_order_acquire);
    if (n <= kFastSlots) {
        for (uint32_t i = 0; i < n; ++i) {
            QueueProbe* q = fastSlots_[i].load(std::memory_order_acquire);
            if (!q) continue;
            std::lock_guard<std::mutex> qlk(q->mtx);
            if (!fn(*q)) return false;
        }
        return true;
    }
    std::shared_lock<std::shared_mutex> slk(queuesMtx_);
    return std::all_of(queues_.begin(), queues_.end(), [&](const auto& q) {
        std::lock_guard<std::mutex> qlk(q->mtx);
        return fn(*q);
    });
}

SafetySignal SafetyClock::beginSubmit(int qi, bool sparseActive, bool isSparseBind) {
    if (!sparseActive) return {};
    SafetySignal sig{};
    withProbe(qi, [&](QueueProbe& q) {
        QueueLane& lane = isSparseBind ? q.sparse : q.submit;
        const uint64_t idx = index_.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (lane.pendingCalls == 0) {
            // An idle lane had no in-flight work below idx; advance safeIndex so it
            // does not regress safeBound() back to a stale earlier submit.
            if (lane.safeIndex >= lane.lastSubmitIndex) lane.safeIndex = idx - 1;
            lane.pendingIndex = idx;
        }
        lane.pendingCalls++;
        if (!isSparseBind && q.kind == QueueKind::SparseOnly) lane.broken = true;
        ensureLaneSemaphoreLocked(lane);
        sig.semaphore = lane.broken ? VK_NULL_HANDLE : lane.timelineSem;
        sig.value = idx;
    });
    return sig;
}

void SafetyClock::endSubmit(int qi, uint64_t submitIndex, bool succeeded, bool isSparseBind) {
    if (submitIndex == 0) return;
    withProbe(qi, [&](QueueProbe& q) {
        QueueLane& lane = isSparseBind ? q.sparse : q.submit;
        if (lane.pendingCalls > 0 && --lane.pendingCalls == 0) lane.pendingIndex = 0;
        if (succeeded) {
            lane.lastSubmitIndex = std::max(lane.lastSubmitIndex, submitIndex);
            if (!lane.inFlight && lane.safeIndex < lane.lastSubmitIndex) {
                lane.inFlight = true;
                inFlight_.fetch_add(1, std::memory_order_release);
            }
        }
    });
}

void SafetyClock::poll() {
    if (inFlight_.load(std::memory_order_acquire) == 0) return;
    if (!drv_ || !drv_->GetSemaphoreCounterValue) return;
    forEachProbe([&](QueueProbe& q) {
        pollLaneLocked(q.submit);
        pollLaneLocked(q.sparse);
        return true;
    });
}

uint64_t SafetyClock::safeBound() {
    uint64_t bound = UINT64_MAX;
    auto checkLane = [&](const QueueLane& lane) -> bool {
        if (lane.pendingCalls > 0) bound = std::min(bound, lane.pendingIndex);
        if (lane.broken) return lane.safeIndex >= lane.lastSubmitIndex;
        if (lane.safeIndex < lane.lastSubmitIndex) bound = std::min(bound, lane.safeIndex + 1);
        return true;
    };
    const bool ok =
        forEachProbe([&](QueueProbe& q) { return checkLane(q.submit) && checkLane(q.sparse); });
    return ok ? bound : 0;
}

void SafetyClock::allIdle() {
    forEachProbe([&](QueueProbe& q) {
        idleLaneLocked(q.submit);
        idleLaneLocked(q.sparse);
        return true;
    });
}

void SafetyClock::queueIdle(int qi) {
    withProbe(qi, [&](QueueProbe& q) {
        idleLaneLocked(q.submit);
        idleLaneLocked(q.sparse);
    });
}

} // namespace vktuning
