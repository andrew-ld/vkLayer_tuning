// vkt_clock.cpp -- per-lane Vulkan 1.2 timeline semaphore GPU completion tracking.
#include "vkt_clock.h"

#include <algorithm>
#include <ranges>

#include "vkt_driver.h"

namespace vktuning {

void SafetyClock::clearFastSlots() {
    for (auto& fs : fastSlots_)
        fs.store(nullptr, std::memory_order_relaxed);
    queueCount_.store(0, std::memory_order_relaxed);
}

void SafetyClock::init(const DriverFns* drv, VkDevice device) {
    TaggedLock lk(queuesMtx_);
    queues_.clear();
    clearFastSlots();
    device_ = vk::Device{device};
    vkDisp_ = drv ? VkLayerDispatch::fromDriver(*drv) : VkLayerDispatch{};
    index_.store(0, std::memory_order_relaxed);
    inFlight_.store(0, std::memory_order_relaxed);
}

void SafetyClock::destroyLaneLocked(QueueLane& lane) {
    lane.timelineSem.reset();
    lane.inFlight = false;
}

void SafetyClock::destroy() {
    TaggedLock lk(queuesMtx_);
    if (!device_) return;
    for (auto& q : queues_) {
        auto st = q->state.lock();
        destroyLaneLocked(st->submit);
        destroyLaneLocked(st->sparse);
    }
    clearFastSlots();
    queues_.clear();
    inFlight_.store(0, std::memory_order_relaxed);
}

ClockSlot SafetyClock::slot(VkQueue queue, QueueKind kind) {
    TaggedLock lk(queuesMtx_);
    for (size_t i = 0; i < queues_.size(); ++i) {
        if (queues_[i]->queue != queue) continue;
        auto st = queues_[i]->state.lock();
        if (st->kind == QueueKind::Unknown && kind != QueueKind::Unknown) st->kind = kind;
        return ClockSlot{static_cast<uint32_t>(i)};
    }
    auto q = std::make_unique<QueueProbe>();
    q->queue = queue;
    q->state.lock()->kind = kind;
    QueueProbe* raw = q.get();
    const size_t idx = queues_.size();
    queues_.push_back(std::move(q));
    if (idx < kFastSlots) fastSlots_[idx].store(raw, std::memory_order_release);
    queueCount_.store(static_cast<uint32_t>(queues_.size()), std::memory_order_release);
    return ClockSlot{static_cast<uint32_t>(idx)};
}

void SafetyClock::ensureLaneSemaphoreLocked(QueueLane& lane) {
    if (lane.broken || lane.timelineSem) return;
    if (!device_ || !vkDisp_.vkCreateSemaphore || !vkDisp_.vkDestroySemaphore ||
        !vkDisp_.vkGetSemaphoreCounterValue) {
        lane.broken = true;
        return;
    }
    const vk::StructureChain<vk::SemaphoreCreateInfo, vk::SemaphoreTypeCreateInfo> sci{
        vk::SemaphoreCreateInfo{},
        vk::SemaphoreTypeCreateInfo{vk::SemaphoreType::eTimeline, 0},
    };
    auto res = device_.createSemaphoreUnique(sci.get<vk::SemaphoreCreateInfo>(), nullptr, vkDisp_);
    if (res.result != vk::Result::eSuccess || !res.value) {
        lane.broken = true;
        return;
    }
    lane.timelineSem = std::move(res.value);
}

void SafetyClock::pollLaneLocked(QueueLane& lane) {
    if (!lane.inFlight || lane.broken || !lane.timelineSem || !device_ ||
        !vkDisp_.vkGetSemaphoreCounterValue)
        return;
    const auto res = device_.getSemaphoreCounterValue(*lane.timelineSem, vkDisp_);
    if (res.result != vk::Result::eSuccess) return;
    lane.safeIndex = std::max(lane.safeIndex, res.value);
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

template <std::invocable<QueueProbeData&> Fn> bool SafetyClock::withProbe(ClockSlot qi, Fn&& fn) {
    if (qi.value < kFastSlots) {
        QueueProbe* q = fastSlots_[qi.value].load(std::memory_order_acquire);
        if (!q) return false;
        auto st = q->state.lock();
        fn(*st);
        return true;
    }
    TaggedSharedLock slk(queuesMtx_);
    if (qi.value >= queues_.size()) return false;
    auto st = queues_[qi.value]->state.lock();
    fn(*st);
    return true;
}

template <std::predicate<QueueProbeData&> Fn> bool SafetyClock::forEachProbe(Fn&& fn) {
    const uint32_t n = queueCount_.load(std::memory_order_acquire);
    if (n <= kFastSlots) {
        for (uint32_t i = 0; i < n; ++i) {
            QueueProbe* q = fastSlots_[i].load(std::memory_order_acquire);
            if (!q) continue;
            auto st = q->state.lock();
            if (!fn(*st)) return false;
        }
        return true;
    }
    TaggedSharedLock slk(queuesMtx_);
    return std::ranges::all_of(queues_, [&](const auto& q) {
        auto st = q->state.lock();
        return fn(*st);
    });
}

SafetySignal SafetyClock::beginSubmit(ClockSlot qi, bool sparseActive, SubmitLane submitLane) {
    if (!sparseActive) return {};
    const bool isSparseBind = (submitLane == SubmitLane::SparseBind);
    SafetySignal sig{};
    withProbe(qi, [&](QueueProbeData& q) {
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
        sig.semaphore = (lane.broken || !lane.timelineSem)
                            ? VK_NULL_HANDLE
                            : static_cast<VkSemaphore>(*lane.timelineSem);
        sig.value = idx;
    });
    return sig;
}

void SafetyClock::endSubmit(ClockSlot qi, uint64_t submitIndex, bool succeeded,
                            SubmitLane submitLane) {
    if (submitIndex == 0) return;
    const bool isSparseBind = (submitLane == SubmitLane::SparseBind);
    withProbe(qi, [&](QueueProbeData& q) {
        QueueLane& lane = isSparseBind ? q.sparse : q.submit;
        if (lane.pendingCalls > 0) {
            lane.pendingCalls--;
            if (lane.pendingCalls == 0) lane.pendingIndex = 0;
        }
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
    if (!device_ || !vkDisp_.vkGetSemaphoreCounterValue) return;
    forEachProbe([&](QueueProbeData& q) {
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
        forEachProbe([&](QueueProbeData& q) { return checkLane(q.submit) && checkLane(q.sparse); });
    return ok ? bound : 0;
}

void SafetyClock::allIdle() {
    forEachProbe([&](QueueProbeData& q) {
        idleLaneLocked(q.submit);
        idleLaneLocked(q.sparse);
        return true;
    });
}

void SafetyClock::queueIdle(ClockSlot qi) {
    withProbe(qi, [&](QueueProbeData& q) {
        idleLaneLocked(q.submit);
        idleLaneLocked(q.sparse);
    });
}

} // namespace vktuning
