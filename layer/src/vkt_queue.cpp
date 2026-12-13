// vkt_queue.cpp -- process-wide wait-free queue registry and submit bracketing.
#include "vkt_queue.h"

#include <atomic>

#include "vkt_util_containers.h"
#include "vkt_util_vk.h"

namespace vktuning {

namespace {

struct QueueMeta {
    std::atomic<DeviceState*> ds{nullptr};
    std::atomic<uint32_t> family{0};
    std::atomic<uint32_t> clockSlot{0};
};

HandleRegistry<QueueKey, QueueMeta, 256>& registry() {
    static HandleRegistry<QueueKey, QueueMeta, 256> reg;
    return reg;
}

} // namespace

std::optional<QueueInfo> findQueue(VkQueue queue) {
    if (queue == VK_NULL_HANDLE) return std::nullopt;
    QueueInfo out{};
    const bool found = registry().find(keyOf(queue), [&](const QueueMeta& m) {
        out.ds = m.ds.load(std::memory_order_relaxed);
        out.family = m.family.load(std::memory_order_relaxed);
        out.clockSlot = ClockSlot{m.clockSlot.load(std::memory_order_relaxed)};
        return out.ds != nullptr;
    });
    return found ? std::optional<QueueInfo>{out} : std::nullopt;
}

void registerQueue(VkQueue queue, DeviceState& ds, uint32_t family, QueueKind kind) {
    if (queue == VK_NULL_HANDLE) return;
    const ClockSlot clockSlot = ds.clock.slot(queue, kind);
    DeviceState* raw = &ds;
    registry().insert(
        keyOf(queue),
        [raw](const QueueMeta& m) { return m.ds.load(std::memory_order_relaxed) == raw; },
        [&](QueueMeta& m) {
            m.ds.store(raw, std::memory_order_relaxed);
            m.family.store(family, std::memory_order_relaxed);
            m.clockSlot.store(clockSlot.value, std::memory_order_relaxed);
        });
}

void releaseQueues(const DeviceState& ds) {
    const DeviceState* raw = &ds;
    registry().eraseIf(
        [raw](QueueKey, const QueueMeta& m) { return m.ds.load(std::memory_order_relaxed) == raw; },
        [](QueueMeta& m) {
            m.ds.store(nullptr, std::memory_order_relaxed);
            m.clockSlot.store(0, std::memory_order_relaxed);
        });
}

SafetySignal beginSubmitted(const QueueInfo& qi, SubmitLane lane) {
    DeviceState* ds = qi.ds;
    if (!ds || !ds->cfg.sparse.enabled) return {};
    const bool active = ds->sparse.active.load(std::memory_order_acquire) ||
                        ds->mem.sparseQuarantineCount.load(std::memory_order_relaxed) > 0 ||
                        ds->sparse.retainedBytesAtomic.load(std::memory_order_relaxed) > 0;
    return ds->clock.beginSubmit(qi.clockSlot, active, lane);
}

void endSubmitted(const QueueInfo& qi, uint64_t submitIndex, bool succeeded, SubmitLane lane) {
    if (submitIndex == 0 || !qi.ds) return;
    qi.ds->clock.endSubmit(qi.clockSlot, submitIndex, succeeded, lane);
}

} // namespace vktuning
