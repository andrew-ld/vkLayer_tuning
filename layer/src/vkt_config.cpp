// vkt_config.cpp -- environment variable parsing and configuration assembly.
#include "vkt_config.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <string_view>

namespace vktuning {

namespace {

std::string_view trimAscii(const char* s) {
    if (!s) return {};
    std::string_view sv(s);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front())))
        sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back())))
        sv.remove_suffix(1);
    return sv;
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
    const EnvLookupFn& lookup;

    const char* rawPtr(const char* name) const { return (lookup && name) ? lookup(name) : nullptr; }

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
        const char* const begin = v.data();
        const char* const end = begin + v.size();
        const auto res = std::from_chars(begin, end, out, 10);
        if (res.ec != std::errc{} || res.ptr != end) return def;
        return out;
    }

    uint32_t u32(const char* name, uint32_t def) const {
        const uint64_t v = u64(name, def);
        return v > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(v);
    }

    template <ChronoDuration DurT>
    [[nodiscard]] DurT duration(const char* name, DurT def, DurT minVal, DurT maxVal) const {
        const uint64_t raw = u64(name, static_cast<uint64_t>(def.count()));
        const uint64_t lo = static_cast<uint64_t>(minVal.count());
        const uint64_t hi = static_cast<uint64_t>(maxVal.count());
        return DurT{static_cast<typename DurT::rep>(std::clamp(raw, lo, hi))};
    }

    double real(const char* name, double def) const {
        const std::string_view v = trimmed(name);
        if (v.empty()) return def;
        double out = 0.0;
        const char* const begin = v.data();
        const char* const end = begin + v.size();
        const auto res = std::from_chars(begin, end, out);
        if (res.ec != std::errc{} || res.ptr != end || !std::isfinite(out)) return def;
        return out;
    }

    std::string str(const char* name, const char* def) const {
        const char* v = rawPtr(name);
        if (v && *v) return v;
        return def ? def : "";
    }
};

LogConfig parseLog(const EnvReader& env) {
    LogConfig c;
    c.enabled = env.flag("VK_TUNING_LOG", true);
    c.statsFile = env.flag("VK_TUNING_STATS", true);
    c.statsEveryFrames = env.u32("VK_TUNING_STATS_EVERY_FRAMES", kDefaultStatsEveryFrames);
    c.statsFilePath = env.str("VK_TUNING_STATS_FILE", kDefaultStatsFile);
    return c;
}

SparseConfig parseSparse(const EnvReader& env) {
    SparseConfig c;
    c.enabled = env.flag("VK_TUNING_SPARSE", true);
    c.deferUnbind = env.flag("VK_TUNING_DEFER_UNBIND", true);
    c.resourceCache = env.flag("VK_TUNING_RESOURCE_CACHE", true);
    c.ignoreZeroInit = env.flag("VK_TUNING_IGNORE_ZERO_INIT", false);
    c.resourceCacheMax = env.u32("VK_TUNING_RESOURCE_CACHE_MAX", kDefaultResourceCacheMax);
    c.quarantineBudget = mbToBytes(env.u64("VK_TUNING_QUARANTINE_MB", kDefaultBudgetMb));
    c.retainedBudget = mbToBytes(env.u64("VK_TUNING_RETAINED_MB", kDefaultBudgetMb));
    return c;
}

HostPoolConfig parseHostPool(const EnvReader& env) {
    HostPoolConfig c;
    c.enabled = env.flag("VK_TUNING_HOST_POOL", true);
    c.budget = mbToBytes(env.u64("VK_TUNING_HOST_POOL_MB", kDefaultHostPoolMb));
    return c;
}

FencePoolConfig parseFencePool(const EnvReader& env) {
    FencePoolConfig c;
    c.enabled = env.flag("VK_TUNING_FENCE_POOL", true);
    c.max = env.u32("VK_TUNING_FENCE_POOL_MAX", kDefaultFencePoolMax);
    return c;
}

PacerConfig parsePacer(const EnvReader& env) {
    PacerConfig c;
    c.enabled = env.flag("VK_TUNING_PACER", true);
    const double minVrr = env.real("VK_TUNING_PACE_MIN_VRR_HZ", 0.0);
    if (minVrr > 0.0) c.minVrrHz = std::clamp(minVrr, kMinVrrHzBound, kMaxVrrHzBound);
    c.spin = env.duration("VK_TUNING_PACE_SPIN_US", kDefaultPaceSpin, Micros::zero(), kMaxPaceSpin);
    c.headroom = env.duration("VK_TUNING_PACE_HEADROOM_US", Micros::zero(), Micros::zero(),
                              kMaxPaceHeadroom);
    return c;
}

HudConfig parseHud(const EnvReader& env) {
    HudConfig c;
    c.enabled = env.flag("VK_TUNING_HUD", true);
    c.refresh = env.duration("VK_TUNING_HUD_REFRESH_MS", kDefaultHudRefresh, kMinHudRefresh,
                             kMaxHudRefresh);
    c.opacity = static_cast<float>(std::clamp(
        env.real("VK_TUNING_HUD_OPACITY", static_cast<double>(kDefaultHudOpacity)), 0.0, 1.0));
    const uint32_t key = env.u32("VK_TUNING_HUD_KEY", kDefaultHudToggleKey);
    c.toggleKey = (key > 0) ? key : kDefaultHudToggleKey;
    return c;
}

} // namespace

Config Config::disabled(LogConfig logCfg) {
    Config c;
    c.log = std::move(logCfg);
    c.sparse.enabled = false;
    c.hostPool.enabled = false;
    c.fencePool.enabled = false;
    c.pacer.enabled = false;
    c.hud.enabled = false;
    return c;
}

Config Config::fromLookup(const EnvLookupFn& lookup) {
    const EnvReader env{lookup};
    if (env.flag("VK_TUNING_DISABLE", false)) return disabled(parseLog(env));
    return Config{
        .log = parseLog(env),
        .sparse = parseSparse(env),
        .hostPool = parseHostPool(env),
        .fencePool = parseFencePool(env),
        .pacer = parsePacer(env),
        .hud = parseHud(env),
    };
}

Config Config::fromEnv() {
    return fromLookup([](const char* name) { return std::getenv(name); });
}

} // namespace vktuning
