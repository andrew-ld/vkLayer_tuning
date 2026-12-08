// vkt_config.h -- environment configuration.
#pragma once

#include <cstdint>
#include <string>
#include <vulkan/vulkan.h>

#include "vkt_constants.h"

namespace vktuning {

inline constexpr VkDeviceSize mbToBytes(uint64_t mb) {
    constexpr uint64_t kMaxMb = UINT64_MAX >> 20;
    return VkDeviceSize(mb > kMaxMb ? kMaxMb : mb) << 20;
}

using EnvLookupFn = const char* (*)(void* user, const char* name);

struct Config {
    // Logging and statistics.
    bool log = true;       // configuration and statistics on stderr
    bool statsFile = true; // append statistics to statsFilePath
    std::string statsFilePath = kDefaultStatsFile;
    // Presented frames between statistics lines; 0 reports only at device exit.
    uint32_t statsEveryFrames = kDefaultStatsEveryFrames;

    // Sparse bind cache & memory quarantine.
    bool enabled = true;         // sparse bind cache active (cleared if sparseBinding unused)
    bool deferUnbind = true;     // keep unbound tiles mapped
    bool resourceCache = true;   // resurrect identical destroyed resources
    bool ignoreZeroInit = false; // ignore VK_MEMORY_ALLOCATE_ZERO_INITIALIZE_BIT_EXT for pooling
    uint32_t resourceCacheMax = kDefaultResourceCacheMax;
    VkDeviceSize quarantineBudget = mbToBytes(kDefaultBudgetMb);
    VkDeviceSize retainedBudget = mbToBytes(kDefaultBudgetMb);

    // Host-visible staging memory pool & persistent CPU mappings.
    bool hostPool = true;
    VkDeviceSize hostPoolBudget = mbToBytes(kDefaultHostPoolMb);

    // Fence handle pooling.
    bool fencePool = true;
    uint32_t fencePoolMax = kDefaultFencePoolMax;

    // Dynamic VRR hardware frame pacer.
    bool paceEnabled = true;
    double paceMinVrrHz = 0.0; // 0 = auto-detected from DRM/EDID
    uint64_t paceSpinUs = kDefaultPaceSpinUs;
    uint64_t paceHeadroomUs = 0; // 0 = adaptive auto headroom

    // PangoCairo HUD overlay (1:1 native resolution, low-priority render thread).
    bool hudEnabled = true;
    uint32_t hudRefreshMs = kDefaultHudRefreshMs;
    float hudOpacity = kDefaultHudOpacity;
    uint32_t hudToggleKey = kDefaultHudToggleKey;

    static Config fromEnv();
    static Config fromLookup(EnvLookupFn lookup, void* user);
};

} // namespace vktuning
