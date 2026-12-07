// vkt_wayland_input.h -- private-queue Wayland keyboard watcher attached via VkSurfaceKHR.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vulkan/vulkan.h>

struct wl_display;

namespace vktuning {

struct WaylandKeyCallbacks {
    void (*onEnter)(void* user, uint64_t seatId, const uint32_t* pressedKeys,
                    size_t count) = nullptr;
    void (*onLeave)(void* user, uint64_t seatId) = nullptr;
    void (*onKey)(void* user, uint64_t seatId, uint32_t key, uint32_t state) = nullptr;
    void* user = nullptr;
};

// Manages ref-counted private wl_event_queues and wl_keyboard bindings attached to wl_display
// connections observed through vkCreateWaylandSurfaceKHR.
class WaylandKeyboard {
public:
    explicit WaylandKeyboard(const WaylandKeyCallbacks& callbacks = {});
    ~WaylandKeyboard();
    WaylandKeyboard(const WaylandKeyboard&) = delete;
    WaylandKeyboard& operator=(const WaylandKeyboard&) = delete;

    void onSurfaceCreated(VkSurfaceKHR surface, wl_display* display);
    void onSurfaceDestroyed(VkSurfaceKHR surface);

    // Non-blocking drain of pending events on our private queues (never reads the socket fd).
    void poll();
    void destroyAll();

private:
    friend struct WaylandKeyboardCallbacks;
    struct DisplayWatcher;
    void destroyWatcherLocked(DisplayWatcher& watcher);

    std::mutex mtx_;
    WaylandKeyCallbacks callbacks_{};
    uint64_t nextSeatId_ = 1;
    std::unordered_map<uint64_t, wl_display*> surfaceToDisplay_;
    std::unordered_map<wl_display*, std::unique_ptr<DisplayWatcher>> watchers_;
};

} // namespace vktuning
