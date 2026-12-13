// vkt_queue.h -- queue registry: which device and clock slot a VkQueue belongs to.
#pragma once

#include <cstdint>
#include <optional>
#include <vulkan/vulkan.h>

#include "vkt_clock.h"
#include "vkt_device.h"

namespace vktuning {

struct QueueInfo {
    DeviceState* ds = nullptr;
    uint32_t family = 0;
    ClockSlot clockSlot{};
};

// Wait-free over an append-only chunk list; runs on every submit and bind.
[[nodiscard]] std::optional<QueueInfo> findQueue(VkQueue queue);
void registerQueue(VkQueue queue, DeviceState& ds, uint32_t family, QueueKind kind);
void releaseQueues(const DeviceState& ds);

// Bracket driver queue submits so SafetyClock tracks in-progress work via timeline semaphore.
[[nodiscard]] SafetySignal beginSubmitted(const QueueInfo& qi,
                                          SubmitLane lane = SubmitLane::Command);
void endSubmitted(const QueueInfo& qi, uint64_t submitIndex, bool succeeded,
                  SubmitLane lane = SubmitLane::Command);

} // namespace vktuning
