// vkt_wayland_input.h -- private-queue Wayland keyboard watcher attached via VkSurfaceKHR.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <unordered_map>
#include <vulkan/vulkan.h>

#include "vkt_util_containers.h"
#include "vkt_util_lock.h"
#include "vkt_util_vk.h"

struct wl_display;

namespace vktuning {

struct WaylandKeyCallbacks {
    std::move_only_function<void(uint64_t seatId, std::span<const uint32_t> pressedKeys) const>
        onEnter;
    std::move_only_function<void(uint64_t seatId) const> onLeave;
    std::move_only_function<void(uint64_t seatId, uint32_t key, uint32_t state) const> onKey;
};

// Manages ref-counted private wl_event_queues and wl_keyboard bindings attached to wl_display
// connections observed through vkCreateWaylandSurfaceKHR.
class WaylandKeyboard {
public:
    explicit WaylandKeyboard(WaylandKeyCallbacks callbacks = {});
    ~WaylandKeyboard();
    WaylandKeyboard(const WaylandKeyboard&) = delete;
    WaylandKeyboard& operator=(const WaylandKeyboard&) = delete;

    void onSurfaceCreated(VkSurfaceKHR surface, wl_display* display);
    void onSurfaceDestroyed(VkSurfaceKHR surface);

    // Non-blocking drain of pending events on our private queues (never reads the socket fd).
    void poll();
    void destroyAll();

private:
    struct WaylandLock {};
    friend struct WaylandKeyboardCallbacks;
    struct DisplayWatcher;
    void destroyWatcherLocked(DisplayWatcher& watcher) VKT_REQUIRES(mtx_);

    TaggedMutex<WaylandLock> mtx_;
    WaylandKeyCallbacks callbacks_{};
    std::atomic<uint64_t> nextSeatId_{1};
    HandleMap<SurfaceKey, wl_display*> surfaceToDisplay_ VKT_GUARDED_BY(mtx_);
    std::unordered_map<wl_display*, std::unique_ptr<DisplayWatcher>, Mix64Hash>
        watchers_ VKT_GUARDED_BY(mtx_);
};

} // namespace vktuning
