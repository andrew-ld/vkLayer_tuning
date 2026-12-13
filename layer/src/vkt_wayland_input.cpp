// vkt_wayland_input.cpp -- private-queue Wayland wl_seat / wl_keyboard protocol client.
#include "vkt_wayland_input.h"

#include <unistd.h>
#include <wayland-client.h>

#include <algorithm>
#include <string_view>
#include <utility>
#include <vector>

#include "vkt_util_vk.h"

namespace vktuning {

namespace {

struct WlKeyboardDeleter {
    void operator()(wl_keyboard* kb) const {
        if (wl_keyboard_get_version(kb) >= WL_KEYBOARD_RELEASE_SINCE_VERSION)
            wl_keyboard_release(kb);
        else
            wl_keyboard_destroy(kb);
    }
};

struct WlSeatDeleter {
    void operator()(wl_seat* seat) const {
        if (wl_seat_get_version(seat) >= WL_SEAT_RELEASE_SINCE_VERSION)
            wl_seat_release(seat);
        else
            wl_seat_destroy(seat);
    }
};

struct WlRegistryDeleter {
    void operator()(wl_registry* reg) const { wl_registry_destroy(reg); }
};

struct WlQueueDeleter {
    void operator()(wl_event_queue* q) const { wl_event_queue_destroy(q); }
};

struct WlProxyWrapperDeleter {
    void operator()(wl_display* w) const { wl_proxy_wrapper_destroy(w); }
};

using ScopedWlKeyboard = std::unique_ptr<wl_keyboard, WlKeyboardDeleter>;
using ScopedWlSeat = std::unique_ptr<wl_seat, WlSeatDeleter>;
using ScopedWlRegistry = std::unique_ptr<wl_registry, WlRegistryDeleter>;
using ScopedWlQueue = std::unique_ptr<wl_event_queue, WlQueueDeleter>;
using ScopedWlProxyWrapper = std::unique_ptr<wl_display, WlProxyWrapperDeleter>;

void onKeyboardKeymap(void*, wl_keyboard*, uint32_t, int32_t fd, uint32_t) {
    // Compositor sends an open keymap fd; always close it to avoid leaking descriptors.
    if (fd >= 0) ::close(fd);
}

void onKeyboardModifiers(void*, wl_keyboard*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {}

void onKeyboardRepeatInfo(void*, wl_keyboard*, int32_t, int32_t) {}

void onSeatName(void*, wl_seat*, const char*) {}

} // namespace

struct WaylandKeyboard::DisplayWatcher {
    struct SeatBinding {
        uint64_t seatId = 0;
        uint32_t globalName = 0;
        // Declared before keyboard so keyboard releases before seat.
        ScopedWlSeat seat;
        ScopedWlKeyboard keyboard;
        DisplayWatcher* watcher = nullptr;
    };

    wl_display* display = nullptr;
    // Declared in Wayland teardown order: seats -> registry -> queue.
    ScopedWlQueue queue;
    ScopedWlRegistry registry;
    std::vector<std::unique_ptr<SeatBinding>> seats;
    uint32_t refCount = 0;
    WaylandKeyboard* owner = nullptr;
};

struct WaylandKeyboardCallbacks {
    using SeatBinding = WaylandKeyboard::DisplayWatcher::SeatBinding;

    static void onKeyboardEnter(void* data, wl_keyboard*, uint32_t, wl_surface*, wl_array* keys);
    static void onKeyboardLeave(void* data, wl_keyboard*, uint32_t, wl_surface*);
    static void onKeyboardKey(void* data, wl_keyboard*, uint32_t, uint32_t, uint32_t key,
                              uint32_t state);
    static void onSeatCapabilities(void* data, wl_seat* seat, uint32_t caps);
    static void onRegistryGlobal(void* data, wl_registry* registry, uint32_t name,
                                 const char* interface, uint32_t version);
    static void onRegistryGlobalRemove(void* data, wl_registry*, uint32_t name);

    static const wl_keyboard_listener kKeyboardListener;
    static const wl_seat_listener kSeatListener;
    static const wl_registry_listener kRegistryListener;
};

const wl_keyboard_listener WaylandKeyboardCallbacks::kKeyboardListener = {
    onKeyboardKeymap,
    WaylandKeyboardCallbacks::onKeyboardEnter,
    WaylandKeyboardCallbacks::onKeyboardLeave,
    WaylandKeyboardCallbacks::onKeyboardKey,
    onKeyboardModifiers,
    onKeyboardRepeatInfo,
};

const wl_seat_listener WaylandKeyboardCallbacks::kSeatListener = {
    WaylandKeyboardCallbacks::onSeatCapabilities,
    onSeatName,
};

const wl_registry_listener WaylandKeyboardCallbacks::kRegistryListener = {
    WaylandKeyboardCallbacks::onRegistryGlobal,
    WaylandKeyboardCallbacks::onRegistryGlobalRemove,
};

void WaylandKeyboardCallbacks::onKeyboardEnter(void* data, wl_keyboard*, uint32_t, wl_surface*,
                                               wl_array* keys) {
    auto* binding = static_cast<SeatBinding*>(data);
    if (!binding->watcher || !binding->watcher->owner) return;
    const WaylandKeyCallbacks& cb = binding->watcher->owner->callbacks_;
    if (!cb.onEnter) return;
    std::span<const uint32_t> pressed;
    if (keys && keys->data) {
        pressed = {static_cast<const uint32_t*>(keys->data), keys->size / sizeof(uint32_t)};
    }
    cb.onEnter(binding->seatId, pressed);
}

void WaylandKeyboardCallbacks::onKeyboardLeave(void* data, wl_keyboard*, uint32_t, wl_surface*) {
    auto* binding = static_cast<SeatBinding*>(data);
    if (!binding->watcher || !binding->watcher->owner) return;
    const WaylandKeyCallbacks& cb = binding->watcher->owner->callbacks_;
    if (cb.onLeave) cb.onLeave(binding->seatId);
}

void WaylandKeyboardCallbacks::onKeyboardKey(void* data, wl_keyboard*, uint32_t, uint32_t,
                                             uint32_t key, uint32_t state) {
    auto* binding = static_cast<SeatBinding*>(data);
    if (!binding->watcher || !binding->watcher->owner) return;
    const WaylandKeyCallbacks& cb = binding->watcher->owner->callbacks_;
    if (cb.onKey) cb.onKey(binding->seatId, key, state);
}

void WaylandKeyboardCallbacks::onSeatCapabilities(void* data, wl_seat* seat, uint32_t caps) {
    auto* binding = static_cast<SeatBinding*>(data);
    const bool hasKeyboard = (caps & WL_SEAT_CAPABILITY_KEYBOARD) != 0;
    if (hasKeyboard && !binding->keyboard) {
        binding->keyboard.reset(wl_seat_get_keyboard(seat));
        if (binding->keyboard) {
            wl_keyboard_add_listener(binding->keyboard.get(), &kKeyboardListener, binding);
            if (binding->watcher && binding->watcher->display)
                wl_display_flush(binding->watcher->display);
        }
    } else if (!hasKeyboard && binding->keyboard) {
        binding->keyboard.reset();
        if (binding->watcher && binding->watcher->owner &&
            binding->watcher->owner->callbacks_.onLeave) {
            binding->watcher->owner->callbacks_.onLeave(binding->seatId);
        }
    }
}

void WaylandKeyboardCallbacks::onRegistryGlobal(void* data, wl_registry* registry, uint32_t name,
                                                const char* interface, uint32_t version) {
    if (!interface || std::string_view(interface) != wl_seat_interface.name) return;
    auto* watcher = static_cast<WaylandKeyboard::DisplayWatcher*>(data);

    constexpr uint32_t kMaxSeatVersion = 5;
    const uint32_t bindVer = std::min<uint32_t>(version, kMaxSeatVersion);
    ScopedWlSeat seat(
        static_cast<wl_seat*>(wl_registry_bind(registry, name, &wl_seat_interface, bindVer)));
    if (!seat) return;

    auto binding = std::make_unique<SeatBinding>();
    binding->seatId =
        watcher->owner ? watcher->owner->nextSeatId_.fetch_add(1, std::memory_order_relaxed) : 0;
    binding->globalName = name;
    binding->seat = std::move(seat);
    binding->watcher = watcher;
    wl_seat_add_listener(binding->seat.get(), &kSeatListener, binding.get());
    watcher->seats.push_back(std::move(binding));
    wl_display_flush(watcher->display);
}

void WaylandKeyboardCallbacks::onRegistryGlobalRemove(void* data, wl_registry*, uint32_t name) {
    auto* watcher = static_cast<WaylandKeyboard::DisplayWatcher*>(data);
    for (auto it = watcher->seats.begin(); it != watcher->seats.end(); ++it) {
        if ((*it)->globalName != name) continue;
        if (watcher->owner && watcher->owner->callbacks_.onLeave)
            watcher->owner->callbacks_.onLeave((*it)->seatId);
        watcher->seats.erase(it);
        break;
    }
}

WaylandKeyboard::WaylandKeyboard(WaylandKeyCallbacks callbacks)
    : callbacks_(std::move(callbacks)) {}

WaylandKeyboard::~WaylandKeyboard() {
    destroyAll();
}

void WaylandKeyboard::destroyWatcherLocked(DisplayWatcher& watcher) {
    for (const auto& binding : watcher.seats) {
        if (callbacks_.onLeave) callbacks_.onLeave(binding->seatId);
    }
    watcher.seats.clear();
    watcher.registry.reset();
    if (watcher.display) wl_display_flush(watcher.display);
    watcher.queue.reset();
}

void WaylandKeyboard::onSurfaceCreated(VkSurfaceKHR surface, wl_display* display) {
    if (surface == VK_NULL_HANDLE || !display) return;
    TaggedLock lk(mtx_);

    const SurfaceKey key = keyOf(surface);
    if (surfaceToDisplay_.contains(key)) return;

    auto it = watchers_.find(display);
    if (it == watchers_.end()) {
        ScopedWlQueue queue(wl_display_create_queue(display));
        if (!queue) return;

        const ScopedWlProxyWrapper wrapped(
            static_cast<wl_display*>(wl_proxy_create_wrapper(display)));
        if (!wrapped) return;
        wl_proxy_set_queue(reinterpret_cast<wl_proxy*>(wrapped.get()), queue.get());
        ScopedWlRegistry registry(wl_display_get_registry(wrapped.get()));
        if (!registry) return;

        auto watcher = std::make_unique<DisplayWatcher>();
        watcher->display = display;
        watcher->queue = std::move(queue);
        watcher->registry = std::move(registry);
        watcher->owner = this;
        wl_registry_add_listener(watcher->registry.get(),
                                 &WaylandKeyboardCallbacks::kRegistryListener, watcher.get());
        wl_display_flush(display);

        it = watchers_.emplace(display, std::move(watcher)).first;
    }

    it->second->refCount++;
    surfaceToDisplay_[key] = display;
}

void WaylandKeyboard::onSurfaceDestroyed(VkSurfaceKHR surface) {
    if (surface == VK_NULL_HANDLE) return;
    TaggedLock lk(mtx_);

    auto sit = surfaceToDisplay_.find(keyOf(surface));
    if (sit == surfaceToDisplay_.end()) return;
    wl_display* display = sit->second;
    surfaceToDisplay_.erase(sit);

    auto wit = watchers_.find(display);
    if (wit == watchers_.end()) return;
    if (wit->second->refCount > 0) wit->second->refCount--;
    if (wit->second->refCount == 0) {
        destroyWatcherLocked(*wit->second);
        watchers_.erase(wit);
    }
}

void WaylandKeyboard::poll() {
    TaggedLock lk(mtx_);
    for (auto& kv : watchers_) {
        DisplayWatcher* w = kv.second.get();
        if (w && w->display && w->queue)
            wl_display_dispatch_queue_pending(w->display, w->queue.get());
    }
}

void WaylandKeyboard::destroyAll() {
    TaggedLock lk(mtx_);
    for (auto& kv : watchers_) {
        if (kv.second) destroyWatcherLocked(*kv.second);
    }
    watchers_.clear();
    surfaceToDisplay_.clear();
}

} // namespace vktuning
