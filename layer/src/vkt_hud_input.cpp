// vkt_hud_input.cpp -- single-key HUD toggle state machine and Wayland input bridge.
#include "vkt_hud_input.h"

#include <cstdio>

namespace vktuning {

// --------------------------------------------------------------- HudKeyState

void HudKeyState::onEnter(const uint32_t* pressedKeys, size_t count) {
    held_ = false;
    if (!pressedKeys) return;
    for (size_t i = 0; i < count; ++i) {
        if (pressedKeys[i] == toggleKey_) {
            held_ = true;
            return;
        }
    }
}

void HudKeyState::onLeave() {
    held_ = false;
}

bool HudKeyState::onKey(uint32_t key, uint32_t state) {
    if (key != toggleKey_) return false;
    if (state == kKeyStatePressed) {
        if (!held_) {
            held_ = true;
            return true;
        }
        return false;
    }
    if (state == kKeyStateReleased) held_ = false;
    // Ignore repeat states so holding the toggle key never flickers the HUD.
    return false;
}

// ------------------------------------------------------------------ HudInput

HudInput::HudInput()
    : wayland_(WaylandKeyCallbacks{&HudInput::handleEnter, &HudInput::handleLeave,
                                   &HudInput::handleKey, this}) {}

HudInput::~HudInput() {
    destroyAll();
}

void HudInput::configure(uint32_t toggleKey, bool logEnabled) {
    toggleKey_.store(toggleKey > 0 ? toggleKey : kDefaultHudToggleKey, std::memory_order_relaxed);
    logEnabled_.store(logEnabled, std::memory_order_relaxed);
}

void HudInput::onWaylandSurfaceCreated(VkSurfaceKHR surface, wl_display* display) {
    wayland_.onSurfaceCreated(surface, display);
}

void HudInput::onSurfaceDestroyed(VkSurfaceKHR surface) {
    wayland_.onSurfaceDestroyed(surface);
}

void HudInput::poll() {
    wayland_.poll();
}

void HudInput::destroyAll() {
    wayland_.destroyAll();
}

void HudInput::handleEnter(void* user, uint64_t seatId, const uint32_t* pressedKeys, size_t count) {
    auto* self = static_cast<HudInput*>(user);
    HudKeyState& ks = self->seats_[seatId];
    ks.setToggleKey(self->toggleKey_.load(std::memory_order_relaxed));
    ks.onEnter(pressedKeys, count);
}

void HudInput::handleLeave(void* user, uint64_t seatId) {
    auto* self = static_cast<HudInput*>(user);
    self->seats_.erase(seatId);
}

void HudInput::handleKey(void* user, uint64_t seatId, uint32_t key, uint32_t state) {
    auto* self = static_cast<HudInput*>(user);
    HudKeyState& ks = self->seats_[seatId];
    ks.setToggleKey(self->toggleKey_.load(std::memory_order_relaxed));
    if (ks.onKey(key, state)) self->toggleVisibility();
}

void HudInput::toggleVisibility() {
    bool prev = visible_.load(std::memory_order_relaxed);
    while (!visible_.compare_exchange_weak(prev, !prev, std::memory_order_acq_rel,
                                           std::memory_order_relaxed)) {
    }
    const bool nowVisible = !prev;
    if (logEnabled_.load(std::memory_order_relaxed))
        std::fprintf(stderr, "[vkLayer_tuning] hud: %s\n", nowVisible ? "visible" : "hidden");
}

} // namespace vktuning
