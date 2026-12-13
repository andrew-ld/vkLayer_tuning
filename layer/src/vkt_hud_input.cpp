// vkt_hud_input.cpp -- single-key HUD toggle state machine and Wayland input bridge.
#include "vkt_hud_input.h"

#include <algorithm>
#include <cstdio>
#include <print>

namespace vktuning {

// --------------------------------------------------------------- HudKeyState

void HudKeyState::onEnter(std::span<const uint32_t> pressedKeys) {
    held_ = std::ranges::contains(pressedKeys, toggleKey_);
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
    : wayland_(WaylandKeyCallbacks{
          .onEnter =
              [this](uint64_t seatId, std::span<const uint32_t> pressedKeys) {
                  handleEnter(seatId, pressedKeys);
              },
          .onLeave = [this](uint64_t seatId) { handleLeave(seatId); },
          .onKey = [this](uint64_t seatId, uint32_t key,
                          uint32_t state) { handleKey(seatId, key, state); },
      }) {}

HudInput::~HudInput() {
    destroyAll();
}

void HudInput::configure(uint32_t key, bool enableLog) {
    toggleKey_.store(key > 0 ? key : kDefaultHudToggleKey, std::memory_order_relaxed);
    logEnabled_.store(enableLog, std::memory_order_relaxed);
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

void HudInput::handleEnter(uint64_t seatId, std::span<const uint32_t> pressedKeys) {
    HudKeyState& ks = seats_[seatId];
    ks.setToggleKey(toggleKey_.load(std::memory_order_relaxed));
    ks.onEnter(pressedKeys);
}

void HudInput::handleLeave(uint64_t seatId) {
    seats_.erase(seatId);
}

void HudInput::handleKey(uint64_t seatId, uint32_t key, uint32_t state) {
    HudKeyState& ks = seats_[seatId];
    ks.setToggleKey(toggleKey_.load(std::memory_order_relaxed));
    if (ks.onKey(key, state)) toggleVisibility();
}

void HudInput::toggleVisibility() {
    bool prev = visible_.load(std::memory_order_relaxed);
    while (!visible_.compare_exchange_weak(prev, !prev, std::memory_order_acq_rel,
                                           std::memory_order_relaxed)) {
    }
    const bool nowVisible = !prev;
    if (logEnabled_.load(std::memory_order_relaxed))
        std::println(stderr, "[vkLayer_tuning] hud: {}", nowVisible ? "visible" : "hidden");
}

} // namespace vktuning
