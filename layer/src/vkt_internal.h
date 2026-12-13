// vkt_internal.h -- helpers shared between implementation files.
// Lock hierarchy: DeviceLock -> TrackerMapLock -> TrackerLock -> MemoryLock;
// SafetyClock locks (queuesMtx_ -> QueueProbe::mtx) are leaf locks.
#pragma once

#include <cstdint>
#include <vector>
#include <vulkan/vulkan.h>

#include "vkt_device.h"
#include "vkt_tracker.h"

namespace vktuning {

// Records that a sparse bind uses this memory.
void markSparseLocked(DeviceState& ds, LockProof<MemoryLock> memProof, VkDeviceMemory memory)
    VKT_REQUIRES(ds.mem.mtx);

// True when `memory` was allocated with custom VkAllocationCallbacks.
[[nodiscard]] bool isCustomAllocMemory(DeviceState& ds, VkDeviceMemory memory)
    VKT_EXCLUDES(ds.mem.mtx);

// Binding state of one resource, created on first use.
[[nodiscard]] Tracker* bufferTracker(DeviceState& ds, LockProof<DeviceLock> devProof,
                                     VkBuffer buffer) VKT_REQUIRES(ds.mtx);
[[nodiscard]] Tracker* imageTracker(DeviceState& ds, LockProof<DeviceLock> devProof, VkImage image)
    VKT_REQUIRES(ds.mtx);
// Returns true when the resource still mapped memory.
[[nodiscard]] bool dropTracker(DeviceState& ds, LockProof<DeviceLock> devProof, ImageKey key)
    VKT_REQUIRES(ds.mtx);
[[nodiscard]] bool dropTracker(DeviceState& ds, LockProof<DeviceLock> devProof, BufferKey key)
    VKT_REQUIRES(ds.mtx);

// Pending release fence and deferred resource-destroy management.
void sweepPendingReleasesLocked(DeviceState& ds, LockProof<DeviceLock> devProof)
    VKT_REQUIRES(ds.mtx);
void releasePendingForQueueLocked(DeviceState& ds, LockProof<DeviceLock> devProof,
                                  ClockSlot clockSlot) VKT_REQUIRES(ds.mtx);
void releaseAllPendingLocked(DeviceState& ds, LockProof<DeviceLock> devProof) VKT_REQUIRES(ds.mtx);
void collectReadyResDestroysLocked(DeviceState& ds, LockProof<DeviceLock> devProof,
                                   std::vector<DeferredResDestroy>& out) VKT_REQUIRES(ds.mtx);

} // namespace vktuning
