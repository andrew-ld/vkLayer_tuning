// vkt_hud_render.h -- persistent PangoCairo HUD renderer, triple-buffer mailbox.
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

#include "vkt_constants.h"
#include "vkt_hud_format.h"
#include "vkt_pacer.h"
#include "vkt_util_lock.h"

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
    Nanos frametime{0};
    Nanos frametimeP99{0};
    Nanos frametimeMax{0};
    Nanos frametimeJitter{0};

    // Persistent CPU mapping cache telemetry (valid when hasMapStats is true).
    uint64_t hostMaps = 0;
    uint64_t hostMapHits = 0;
    uint64_t hostUnmapSkipped = 0;

    // Parallel cache telemetry for memory pool, sparse bind cache, resource cache, host pool,
    // and fence pool.
    HudCacheGroup mem{};
    HudCacheGroup sparse{};
    HudCacheGroup resource{};
    HudCacheGroup host{};
    HudCacheGroup fence{};

    // Pacer telemetry (valid when hasPacer is true).
    PacerStatsSnapshot pacer{};

    bool hasPacer = false;
    bool hasCacheStats = false;
    bool hasHostStats = false;
    bool hasMapStats = false;
    bool hasFenceStats = false;
};

struct HudRenderTarget {
    uint32_t displayWidth = 0;
    uint32_t displayHeight = 0;
    HudPixelFormat format{};
    float opacity = kDefaultHudOpacity;

    [[nodiscard]] bool valid() const {
        return displayWidth > 0 && displayHeight > 0 && format.valid;
    }
    bool operator==(const HudRenderTarget&) const = default;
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
    HudCairoRenderer();
    ~HudCairoRenderer();
    HudCairoRenderer(const HudCairoRenderer&) = delete;
    HudCairoRenderer& operator=(const HudCairoRenderer&) = delete;

    // Renders a full transparent 1:1 native-pixel HUD image into `out`.
    bool render(const HudRenderTarget& target, const HudMetricsSnapshot& metrics,
                HudRenderedFrame& out);

    // Diagnostic counters for verifying zero Pango/Cairo re-instantiation across refreshes.
    [[nodiscard]] uint64_t libraryInitCount() const { return libraryInitCount_; }
    [[nodiscard]] uint64_t surfaceCreateCount() const { return surfaceCreateCount_; }
    [[nodiscard]] uint64_t renderCount() const { return renderCount_; }

private:
    struct CairoSurfaceDeleter {
        void operator()(cairo_surface_t* p) const { cairo_surface_destroy(p); }
    };
    struct CairoDeleter {
        void operator()(cairo_t* p) const { cairo_destroy(p); }
    };
    using ScopedCairoSurface = std::unique_ptr<cairo_surface_t, CairoSurfaceDeleter>;
    using ScopedCairo = std::unique_ptr<cairo_t, CairoDeleter>;

    bool ensureLibrary();
    bool ensureSurface(uint32_t width, uint32_t height, cairo_format_t fmt);
    void updateFontSizes(double scale);
    void destroySurface();

    struct PangoState;
    std::unique_ptr<PangoState> pango_;
    // Declared before cr_ so cr_ destroys before surface_.
    ScopedCairoSurface surface_;
    ScopedCairo cr_;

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

// Scoped read-side view into the triple-buffer mailbox. Holding readGuard prevents concurrent
// consumers from rotating readIdx_ while never blocking the producer thread.
class HudFrameLease {
public:
    HudFrameLease(const HudRenderedFrame& frame, Guarded<uint32_t>::Guard readGuard)
        : frame_(&frame), readGuard_(std::move(readGuard)) {}

    [[nodiscard]] const HudRenderedFrame* operator->() const { return frame_; }
    [[nodiscard]] const HudRenderedFrame& operator*() const { return *frame_; }

private:
    const HudRenderedFrame* frame_;
    Guarded<uint32_t>::Guard readGuard_;
};

// Triple-buffered mailbox between the per-device HUD render thread (producer) and Vulkan present
// callers (consumers). The fast path when no newer frame is ready is a single atomic load.
class HudFrameMailbox {
public:
    HudRenderedFrame& writeBuffer() { return slots_[writeIdx_]; }

    void publishWriteBuffer() VKT_EXCLUDES(swapMtx_) {
        TaggedLock lk(swapMtx_);
        const uint64_t nextSeq = readySeq_.load(std::memory_order_relaxed) + 1;
        slots_[writeIdx_].seq = nextSeq;
        std::swap(writeIdx_, readyIdx_);
        readySeq_.store(nextSeq, std::memory_order_release);
    }

    [[nodiscard]] std::optional<HudFrameLease> tryAcquireLatest(uint64_t lastSeenSeq)
        VKT_EXCLUDES(swapMtx_) {
        if (readySeq_.load(std::memory_order_acquire) == lastSeenSeq) return std::nullopt;
        auto readGuard = readIdx_.lock();
        {
            TaggedLock swapLk(swapMtx_);
            if (slots_[readyIdx_].seq > slots_[*readGuard].seq) std::swap(*readGuard, readyIdx_);
        }
        const HudRenderedFrame& cur = slots_[*readGuard];
        if (cur.seq == 0 || cur.seq == lastSeenSeq) return std::nullopt;
        return std::optional<HudFrameLease>(std::in_place, cur, std::move(readGuard));
    }

    [[nodiscard]] uint64_t latestSeq() const { return readySeq_.load(std::memory_order_acquire); }

private:
    struct MailboxSwapLock {};

    std::array<HudRenderedFrame, 3> slots_{};
    uint32_t writeIdx_ = 0;
    Guarded<uint32_t> readIdx_{2}; // held across HudFrameLease lifetime to serialize readers
    TaggedMutex<MailboxSwapLock> swapMtx_;
    uint32_t readyIdx_ VKT_GUARDED_BY(swapMtx_) = 1;
    std::atomic<uint64_t> readySeq_{0};
};

class HudRenderThread {
public:
    HudRenderThread() = default;
    ~HudRenderThread();
    HudRenderThread(const HudRenderThread&) = delete;
    HudRenderThread& operator=(const HudRenderThread&) = delete;

    void start(Millis refreshInterval) VKT_EXCLUDES(stateMtx_);
    void stop() VKT_EXCLUDES(stateMtx_);
    void setActive(bool enabled) VKT_EXCLUDES(stateMtx_);

    void setTarget(const HudRenderTarget& target) VKT_EXCLUDES(stateMtx_);
    void updateMetrics(const HudMetricsSnapshot& metrics) VKT_EXCLUDES(stateMtx_);

    [[nodiscard]] std::optional<HudFrameLease> tryAcquireLatest(uint64_t lastSeenSeq) {
        return mailbox_.tryAcquireLatest(lastSeenSeq);
    }

    [[nodiscard]] bool running() const { return running_.load(std::memory_order_acquire); }
    [[nodiscard]] bool active() const { return activeAtomic_.load(std::memory_order_acquire); }
    [[nodiscard]] bool schedIdleApplied() const {
        return schedIdleApplied_.load(std::memory_order_acquire);
    }

private:
    struct HudStateLock {};
    void threadMain(const std::stop_token& st);

    TaggedMutex<HudStateLock> stateMtx_;
    std::condition_variable_any cv_;

    std::jthread worker_ VKT_GUARDED_BY(stateMtx_);
    Millis refreshInterval_ VKT_GUARDED_BY(stateMtx_) = kDefaultHudRefresh;
    bool active_ VKT_GUARDED_BY(stateMtx_) = true;
    bool targetDirty_ VKT_GUARDED_BY(stateMtx_) = false;
    bool hasMetrics_ VKT_GUARDED_BY(stateMtx_) = false;
    HudRenderTarget target_ VKT_GUARDED_BY(stateMtx_){};
    HudMetricsSnapshot metrics_ VKT_GUARDED_BY(stateMtx_){};

    HudFrameMailbox mailbox_;
    std::atomic<bool> running_{false};
    std::atomic<bool> activeAtomic_{true};
    std::atomic<bool> schedIdleApplied_{false};
};

} // namespace vktuning
