// vkt_config.cpp -- environment variable parsing and configuration assembly.
#include "vkt_config.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace vktuning {

namespace {

const char* processEnvLookup(void*, const char* name) {
    return std::getenv(name);
}

std::string_view trimAscii(const char* s) {
    if (!s) return {};
    const char* begin = s;
    while (*begin && std::isspace(static_cast<unsigned char>(*begin)))
        ++begin;
    const char* end = begin + std::strlen(begin);
    while (end > begin && std::isspace(static_cast<unsigned char>(*(end - 1))))
        --end;
    return std::string_view(begin, size_t(end - begin));
}

bool equalsIgnoreCase(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i])))
            return false;
    }
    return true;
}

struct EnvReader {
    EnvLookupFn lookup = nullptr;
    void* user = nullptr;

    const char* rawPtr(const char* name) const {
        return (lookup && name) ? lookup(user, name) : nullptr;
    }

    std::string_view trimmed(const char* name) const { return trimAscii(rawPtr(name)); }

    bool flag(const char* name, bool def) const {
        const std::string_view v = trimmed(name);
        if (v == "0" || equalsIgnoreCase(v, "false")) return false;
        if (v == "1" || equalsIgnoreCase(v, "true")) return true;
        return def;
    }

    uint64_t u64(const char* name, uint64_t def) const {
        const std::string_view v = trimmed(name);
        if (v.empty()) return def;
        uint64_t out = 0;
        const char* const end = v.data() + v.size();
        const auto res = std::from_chars(v.data(), end, out, 10);
        if (res.ec != std::errc{} || res.ptr != end) return def;
        return out;
    }

    uint32_t u32(const char* name, uint32_t def) const {
        const uint64_t v = u64(name, def);
        return v > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(v);
    }

    uint32_t u32Clamped(const char* name, uint32_t def, uint32_t minVal, uint32_t maxVal) const {
        const uint64_t v = u64(name, def);
        return static_cast<uint32_t>(std::clamp<uint64_t>(v, minVal, maxVal));
    }

    double real(const char* name, double def) const {
        const std::string_view v = trimmed(name);
        if (v.empty()) return def;
        double out = 0.0;
        const char* const end = v.data() + v.size();
        const auto res = std::from_chars(v.data(), end, out);
        if (res.ec != std::errc{} || res.ptr != end || !std::isfinite(out)) return def;
        return out;
    }

    std::string str(const char* name, const char* def) const {
        const char* v = rawPtr(name);
        if (v && *v) return v;
        return def ? def : "";
    }
};

void parseCacheAndStats(const EnvReader& env, bool disabled, Config& c) {
    c.enabled = !disabled;
    c.deferUnbind = env.flag("VK_TUNING_DEFER_UNBIND", true);
    c.resourceCache = env.flag("VK_TUNING_RESOURCE_CACHE", true);
    c.ignoreZeroInit = env.flag("VK_TUNING_IGNORE_ZERO_INIT", false);
    c.log = env.flag("VK_TUNING_LOG", true);
    c.statsFile = env.flag("VK_TUNING_STATS", true);
    c.statsEveryFrames = env.u32("VK_TUNING_STATS_EVERY_FRAMES", kDefaultStatsEveryFrames);
    c.resourceCacheMax = env.u32("VK_TUNING_RESOURCE_CACHE_MAX", kDefaultResourceCacheMax);
    c.quarantineBudget = mbToBytes(env.u64("VK_TUNING_QUARANTINE_MB", kDefaultBudgetMb));
    c.retainedBudget = mbToBytes(env.u64("VK_TUNING_RETAINED_MB", kDefaultBudgetMb));
    c.hostPool = !disabled && env.flag("VK_TUNING_HOST_POOL", true);
    c.hostPoolBudget = mbToBytes(env.u64("VK_TUNING_HOST_POOL_MB", kDefaultHostPoolMb));
    c.fencePool = !disabled && env.flag("VK_TUNING_FENCE_POOL", true);
    c.fencePoolMax = env.u32("VK_TUNING_FENCE_POOL_MAX", kDefaultFencePoolMax);
    c.statsFilePath = env.str("VK_TUNING_STATS_FILE", kDefaultStatsFile);
}

void parsePacer(const EnvReader& env, bool disabled, Config& c) {
    c.paceEnabled = !disabled && env.flag("VK_TUNING_PACER", true);
    const double minVrr = env.real("VK_TUNING_PACE_MIN_VRR_HZ", 0.0);
    if (minVrr > 0.0) c.paceMinVrrHz = std::clamp(minVrr, kMinVrrHzBound, kMaxVrrHzBound);
    c.paceSpinUs =
        std::min<uint64_t>(env.u64("VK_TUNING_PACE_SPIN_US", kDefaultPaceSpinUs), kMaxPaceSpinUs);
    c.paceHeadroomUs =
        std::min<uint64_t>(env.u64("VK_TUNING_PACE_HEADROOM_US", 0), kMaxPaceHeadroomUs);
}

void parseHud(const EnvReader& env, bool disabled, Config& c) {
    c.hudEnabled = !disabled && env.flag("VK_TUNING_HUD", true);
    c.hudRefreshMs = env.u32Clamped("VK_TUNING_HUD_REFRESH_MS", kDefaultHudRefreshMs,
                                    kMinHudRefreshMs, kMaxHudRefreshMs);
    c.hudOpacity = static_cast<float>(
        std::clamp(env.real("VK_TUNING_HUD_OPACITY", double(kDefaultHudOpacity)), 0.0, 1.0));
    const uint32_t key = env.u32("VK_TUNING_HUD_KEY", kDefaultHudToggleKey);
    c.hudToggleKey = (key > 0) ? key : kDefaultHudToggleKey;
}

} // namespace

Config Config::fromLookup(EnvLookupFn lookup, void* user) {
    const EnvReader env{lookup, user};
    const bool disabled = env.flag("VK_TUNING_DISABLE", false);
    Config c;
    parseCacheAndStats(env, disabled, c);
    parsePacer(env, disabled, c);
    parseHud(env, disabled, c);
    return c;
}

Config Config::fromEnv() {
    return fromLookup(processEnvLookup, nullptr);
}

} // namespace vktuning
