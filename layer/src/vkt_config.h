// vkt_config.h -- environment configuration.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vulkan/vulkan.h>

#include "vkt_constants.h"

namespace vktuning {

[[nodiscard]] constexpr VkDeviceSize mbToBytes(uint64_t mb) {
    constexpr uint64_t kMaxMb = UINT64_MAX >> 20u;
    return static_cast<VkDeviceSize>(mb > kMaxMb ? kMaxMb : mb) << 20u;
}

using EnvLookupFn = std::move_only_function<const char*(const char*) const>;

struct LogConfig {
    bool enabled = true;   // configuration and statistics on stderr
    bool statsFile = true; // append statistics to statsFilePath
    std::string statsFilePath = kDefaultStatsFile;
    // Presented frames between statistics lines; 0 reports only at device exit.
    uint32_t statsEveryFrames = kDefaultStatsEveryFrames;
};

struct SparseConfig {
    bool enabled = true;         // sparse bind cache active (cleared if sparseBinding unused)
    bool deferUnbind = true;     // keep unbound tiles mapped
    bool resourceCache = true;   // resurrect identical destroyed resources
    bool ignoreZeroInit = false; // ignore VK_MEMORY_ALLOCATE_ZERO_INITIALIZE_BIT_EXT for pooling
    uint32_t resourceCacheMax = kDefaultResourceCacheMax;
    VkDeviceSize quarantineBudget = mbToBytes(kDefaultBudgetMb);
    VkDeviceSize retainedBudget = mbToBytes(kDefaultBudgetMb);
};

struct HostPoolConfig {
    bool enabled = true;
    VkDeviceSize budget = mbToBytes(kDefaultHostPoolMb);
};

struct FencePoolConfig {
    bool enabled = true;
    uint32_t max = kDefaultFencePoolMax;
};

struct PacerConfig {
    bool enabled = true;
    double minVrrHz = 0.0; // 0 = auto-detected from DRM/EDID
    Micros spin = kDefaultPaceSpin;
    Micros headroom{0}; // 0 = adaptive auto headroom
};

struct HudConfig {
    bool enabled = true;
    Millis refresh = kDefaultHudRefresh;
    float opacity = kDefaultHudOpacity;
    uint32_t toggleKey = kDefaultHudToggleKey;
};

struct Config {
    LogConfig log;
    SparseConfig sparse;
    HostPoolConfig hostPool;
    FencePoolConfig fencePool;
    PacerConfig pacer;
    HudConfig hud;

    [[nodiscard]] bool anyCacheEnabled() const noexcept {
        return sparse.enabled || hostPool.enabled || fencePool.enabled;
    }
    [[nodiscard]] bool anyStatsEnabled() const noexcept {
        return anyCacheEnabled() || pacer.enabled;
    }
    [[nodiscard]] bool anyEnabled() const noexcept { return anyStatsEnabled() || hud.enabled; }

    [[nodiscard]] static Config disabled(LogConfig logCfg = {});
    [[nodiscard]] static Config fromEnv();
    [[nodiscard]] static Config fromLookup(const EnvLookupFn& lookup);
};

} // namespace vktuning
