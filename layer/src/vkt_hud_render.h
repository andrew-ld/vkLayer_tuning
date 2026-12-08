// vkt_hud_render.h -- persistent PangoCairo HUD renderer, triple-buffer mailbox.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include "vkt_constants.h"
#include "vkt_hud_format.h"
#include "vkt_pacer.h"

namespace vktuning {

struct HudCacheGroup {
    uint64_t total = 0;  // total requests (allocs / sparse bind ops / resource creates)
    uint64_t hits = 0;   // requests satisfied or eliminated by the cache
    uint64_t cached = 0; // current cached amount (MB when inMegabytes, else object count)
    uint64_t peak = 0;   // peak cached amount (MB when inMegabytes, else object count)
    bool inMegabytes = false;
};

struct HudMetricsSnapshot {
    // Frame timing (always populated from present timestamps, even when pacer is inactive).
    double fps = 0.0;
    double frametimeMs = 0.0;
    double frametimeP99Ms = 0.0;
    double frametimeMaxMs = 0.0;
    double frametimeJitterUs = 0.0;

    // Pacer telemetry (valid when hasPacer is true).
    bool hasPacer = false;
    PacerStatsSnapshot pacer{};

    // Parallel cache telemetry for memory pool, sparse bind cache, and resource cache.
    bool hasCacheStats = false;
    HudCacheGroup mem{};
    HudCacheGroup sparse{};
    HudCacheGroup resource{};

    // Host-visible staging allocation pool telemetry.
    bool hasHostStats = false;
    HudCacheGroup host{};

    // Persistent CPU mapping cache telemetry.
    bool hasMapStats = false;
    uint64_t hostMaps = 0;
    uint64_t hostMapHits = 0;
    uint64_t hostUnmapSkipped = 0;

    // Fence handle pool telemetry.
    bool hasFenceStats = false;
    HudCacheGroup fence{};
};

struct HudRenderTarget {
    uint32_t displayWidth = 0;
    uint32_t displayHeight = 0;
    HudPixelFormat format{};
    float opacity = kDefaultHudOpacity;

    bool valid() const { return displayWidth > 0 && displayHeight > 0 && format.valid; }
    bool operator==(const HudRenderTarget& o) const {
        return displayWidth == o.displayWidth && displayHeight == o.displayHeight &&
               format == o.format && opacity == o.opacity;
    }
    bool operator!=(const HudRenderTarget& o) const { return !(*this == o); }
};

struct HudRenderedFrame {
    uint64_t seq = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    int32_t offsetX = 0;
    int32_t offsetY = 0;
    uint32_t displayWidth = 0;
    uint32_t displayHeight = 0;
    HudPixelFormat format{};
    std::vector<uint8_t> pixels; // tightly packed width * height * format.gpuBytesPerPixel
};

// Persistent PangoCairo rasterizer: owns a dedicated PangoFontMap, PangoContext, PangoLayout,
// PangoFontDescriptions, and reusable cairo_surface_t / cairo_t across refreshes.
// Single-threaded: used exclusively by its owning HudRenderThread (or host unit test).
class HudCairoRenderer {
public:
    HudCairoRenderer() = default;
    ~HudCairoRenderer();
    HudCairoRenderer(const HudCairoRenderer&) = delete;
    HudCairoRenderer& operator=(const HudCairoRenderer&) = delete;

    // Renders a full transparent 1:1 native-pixel HUD image into `out`.
    bool render(const HudRenderTarget& target, const HudMetricsSnapshot& metrics,
                HudRenderedFrame* out);

    // Diagnostic counters for verifying zero Pango/Cairo re-instantiation across refreshes.
    uint64_t libraryInitCount() const { return libraryInitCount_; }
    uint64_t surfaceCreateCount() const { return surfaceCreateCount_; }
    uint64_t renderCount() const { return renderCount_; }

private:
    bool ensureLibrary();
    bool ensureSurface(uint32_t width, uint32_t height, cairo_format_t fmt);
    void updateFontSizes(double scale);
    void destroySurface();
    void destroyAll();

    void* fontMap_ = nullptr;     // PangoFontMap*
    void* pangoCtx_ = nullptr;    // PangoContext*
    void* layout_ = nullptr;      // PangoLayout*
    void* headerLabel_ = nullptr; // PangoFontDescription*
    void* headerValue_ = nullptr; // PangoFontDescription*
    void* sectionFont_ = nullptr; // PangoFontDescription*
    void* labelFont_ = nullptr;   // PangoFontDescription*
    void* valueFont_ = nullptr;   // PangoFontDescription*
    cairo_surface_t* surface_ = nullptr;
    cairo_t* cr_ = nullptr;

    uint32_t surfaceW_ = 0;
    uint32_t surfaceH_ = 0;
    cairo_format_t surfaceFmt_ = CAIRO_FORMAT_INVALID;
    int32_t lastFontScalePct_ = 0;
    int32_t headerLineH_ = 0;
    int32_t sectionLineH_ = 0;
    int32_t rowLineH_ = 0;

    uint64_t libraryInitCount_ = 0;
    uint64_t surfaceCreateCount_ = 0;
    uint64_t renderCount_ = 0;
};

// Scoped read-side view into the triple-buffer mailbox. Holding readLock prevents concurrent
// consumers from rotating readIdx_ while never blocking the producer thread.
struct HudFrameLease {
    const HudRenderedFrame* frame = nullptr;
    std::unique_lock<std::mutex> readLock;

    explicit operator bool() const { return frame != nullptr; }
    const HudRenderedFrame* operator->() const { return frame; }
};

// Triple-buffered mailbox between the per-device HUD render thread (producer) and Vulkan present
// callers (consumers). The fast path when no newer frame is ready is a single atomic load.
class HudFrameMailbox {
public:
    HudRenderedFrame& writeBuffer() { return slots_[writeIdx_]; }

    void publishWriteBuffer() {
        std::lock_guard<std::mutex> lk(swapMtx_);
        const uint64_t nextSeq = readySeq_.load(std::memory_order_relaxed) + 1;
        slots_[writeIdx_].seq = nextSeq;
        std::swap(writeIdx_, readyIdx_);
        readySeq_.store(nextSeq, std::memory_order_release);
    }

    HudFrameLease tryAcquireLatest(uint64_t lastSeenSeq) {
        if (readySeq_.load(std::memory_order_acquire) == lastSeenSeq) return {};
        std::unique_lock<std::mutex> readLk(readMtx_);
        {
            std::lock_guard<std::mutex> swapLk(swapMtx_);
            if (slots_[readyIdx_].seq > slots_[readIdx_].seq) std::swap(readIdx_, readyIdx_);
        }
        const HudRenderedFrame& cur = slots_[readIdx_];
        if (cur.seq == 0 || cur.seq == lastSeenSeq) return {};
        return HudFrameLease{&cur, std::move(readLk)};
    }

    uint64_t latestSeq() const { return readySeq_.load(std::memory_order_acquire); }

private:
    HudRenderedFrame slots_[3]{};
    uint32_t writeIdx_ = 0;
    uint32_t readyIdx_ = 1;
    uint32_t readIdx_ = 2;
    std::mutex swapMtx_; // guards writeIdx_ <-> readyIdx_ and readIdx_ <-> readyIdx_ swaps only
    std::mutex
        readMtx_; // serializes concurrent readers of slots_[readIdx_] without blocking writer
    std::atomic<uint64_t> readySeq_{0};
};

class HudRenderThread {
public:
    HudRenderThread() = default;
    ~HudRenderThread();
    HudRenderThread(const HudRenderThread&) = delete;
    HudRenderThread& operator=(const HudRenderThread&) = delete;

    void start(uint32_t refreshMs);
    void stop();
    void setActive(bool active);

    void setTarget(const HudRenderTarget& target);
    void updateMetrics(const HudMetricsSnapshot& metrics);

    HudFrameLease tryAcquireLatest(uint64_t lastSeenSeq) {
        return mailbox_.tryAcquireLatest(lastSeenSeq);
    }

    bool running() const { return running_.load(std::memory_order_acquire); }
    bool active() const { return activeAtomic_.load(std::memory_order_acquire); }
    bool schedIdleApplied() const { return schedIdleApplied_.load(std::memory_order_acquire); }

private:
    void threadMain();

    std::thread worker_;
    std::mutex stateMtx_;
    std::condition_variable cv_;

    uint32_t refreshMs_ = kDefaultHudRefreshMs;
    bool stopRequested_ = false;
    bool active_ = true;
    bool targetDirty_ = false;
    bool hasMetrics_ = false;
    HudRenderTarget target_{};
    HudMetricsSnapshot metrics_{};

    HudFrameMailbox mailbox_;
    std::atomic<bool> running_{false};
    std::atomic<bool> activeAtomic_{true};
    std::atomic<bool> schedIdleApplied_{false};
};

} // namespace vktuning
