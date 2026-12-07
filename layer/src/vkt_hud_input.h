// vkt_hud_input.h -- HUD toggle keycode state machine and visibility controller.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vulkan/vulkan.h>

#include "vkt_constants.h"
#include "vkt_wayland_input.h"

namespace vktuning {

// Pure single-key press-edge state machine for toggling HUD visibility (default: F11 = 87).
class HudKeyState {
public:
    static constexpr uint32_t kKeyStateReleased = 0;
    static constexpr uint32_t kKeyStatePressed = 1;

    explicit HudKeyState(uint32_t toggleKey = kDefaultHudToggleKey) : toggleKey_(toggleKey) {}

    void setToggleKey(uint32_t key) { toggleKey_ = key; }
    uint32_t toggleKey() const { return toggleKey_; }

    void onEnter(const uint32_t* pressedKeys, size_t count);
    void onLeave();
    // Returns true on the single press edge that should toggle HUD visibility.
    bool onKey(uint32_t key, uint32_t state);

private:
    uint32_t toggleKey_ = kDefaultHudToggleKey;
    bool held_ = false;
};

// Bridges WaylandKeyboard events into per-seat HudKeyState and atomic HUD visibility.
class HudInput {
public:
    HudInput();
    ~HudInput();
    HudInput(const HudInput&) = delete;
    HudInput& operator=(const HudInput&) = delete;

    void configure(uint32_t toggleKey, bool logEnabled);

    void onWaylandSurfaceCreated(VkSurfaceKHR surface, wl_display* display);
    void onSurfaceDestroyed(VkSurfaceKHR surface);
    void poll();
    void destroyAll();

    // Always starts hidden; toggled exclusively by keyboard input.
    bool isVisible() const { return visible_.load(std::memory_order_acquire); }
    uint32_t toggleKey() const { return toggleKey_.load(std::memory_order_relaxed); }

private:
    static void handleEnter(void* user, uint64_t seatId, const uint32_t* pressedKeys, size_t count);
    static void handleLeave(void* user, uint64_t seatId);
    static void handleKey(void* user, uint64_t seatId, uint32_t key, uint32_t state);
    void toggleVisibility();

    std::atomic<bool> visible_{false};
    std::atomic<bool> logEnabled_{false};
    std::atomic<uint32_t> toggleKey_{kDefaultHudToggleKey};

    // Accessed strictly inside WaylandKeyboard callbacks (serialized by WaylandKeyboard's mutex).
    std::unordered_map<uint64_t, HudKeyState> seats_;
    WaylandKeyboard wayland_;
};

} // namespace vktuning
