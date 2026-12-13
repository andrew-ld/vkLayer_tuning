// vkt_hud_render.cpp -- persistent PangoCairo HUD renderer.
#include "vkt_hud_render.h"

#include <pango/pangocairo.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <numbers>
#include <string>
#include <string_view>

namespace vktuning {

namespace {

struct Rgba {
    double r = 0.0;
    double g = 0.0;
    double b = 0.0;
    double a = 1.0;

    constexpr Rgba withAlpha(double alpha) const { return Rgba{r, g, b, alpha}; }
};

// High-contrast dark slate telemetry palette (sRGB channels; encoded directly into target
// swapchain transfer space on draw so GPU compositing requires zero per-pixel shader conversions).
namespace palette {
inline constexpr Rgba kCardBg{0.035, 0.048, 0.075, 1.0};        // #090C13
inline constexpr Rgba kCardBorder{0.780, 0.860, 1.000, 1.0};    // #C7DBFF
inline constexpr Rgba kCardHighlight{0.920, 0.960, 1.000, 1.0}; // #EBF5FF
inline constexpr Rgba kDivider{0.720, 0.820, 0.950, 0.36};      // subtle bright separator

inline constexpr Rgba kTextWhite{1.000, 1.000, 1.000, 1.0};   // #FFFFFF
inline constexpr Rgba kTextSection{0.360, 0.880, 1.000, 1.0}; // #5CE0FF vivid cyan

inline constexpr Rgba kAccentOk{0.240, 0.920, 0.650, 1.0};     // #3DEBA6 vivid emerald
inline constexpr Rgba kAccentSky{0.320, 0.820, 1.000, 1.0};    // #52D1FF vivid sky
inline constexpr Rgba kAccentWarn{1.000, 0.820, 0.260, 1.0};   // #FFD142 vivid amber
inline constexpr Rgba kAccentAlert{1.000, 0.420, 0.510, 1.0};  // #FF6B82 vivid coral
inline constexpr Rgba kBadgeNeutral{0.920, 0.960, 1.000, 1.0}; // #EBF5FF crisp ice-white
} // namespace palette

double srgbToLinearChan(double c) {
    return (c <= 0.04045) ? (c / 12.92) : std::pow((c + 0.055) / 1.055, 2.4);
}

double linearToPqChan(double linNitsNorm) {
    constexpr double kM1 = 0.1593017578125;
    constexpr double kM2 = 78.84375;
    constexpr double kC1 = 0.8359375;
    constexpr double kC2 = 18.8515625;
    constexpr double kC3 = 18.6875;
    const double y = std::pow(std::clamp(linNitsNorm, 0.0, 1.0), kM1);
    return std::pow((kC1 + kC2 * y) / (1.0 + kC3 * y), kM2);
}

Rgba encodeColor(HudPaintSpace space, const Rgba& c) {
    if (space == HudPaintSpace::Linear) {
        return {srgbToLinearChan(c.r), srgbToLinearChan(c.g), srgbToLinearChan(c.b), c.a};
    }
    if (space == HudPaintSpace::LinearScRgb) {
        constexpr double kScRgbScale = 203.0 / 80.0;
        return {srgbToLinearChan(c.r) * kScRgbScale, srgbToLinearChan(c.g) * kScRgbScale,
                srgbToLinearChan(c.b) * kScRgbScale, c.a};
    }
    if (space == HudPaintSpace::PqHdr10) {
        const double lr = srgbToLinearChan(c.r);
        const double lg = srgbToLinearChan(c.g);
        const double lb = srgbToLinearChan(c.b);
        constexpr double kPqScale = 203.0 / 10000.0;
        // Rec.709 -> Rec.2020 primary matrix (ITU-R BT.2087).
        const double r2020 = std::max(0.0, 0.6274040 * lr + 0.3292820 * lg + 0.0433136 * lb);
        const double g2020 = std::max(0.0, 0.0690970 * lr + 0.9195400 * lg + 0.0113612 * lb);
        const double b2020 = std::max(0.0, 0.0163916 * lr + 0.0880132 * lg + 0.8955950 * lb);
        return {linearToPqChan(r2020 * kPqScale), linearToPqChan(g2020 * kPqScale),
                linearToPqChan(b2020 * kPqScale), c.a};
    }
    return c;
}

void setColor(cairo_t* cr, HudPaintSpace space, const Rgba& c) {
    const Rgba e = encodeColor(space, c);
    cairo_set_source_rgba(cr, e.r, e.g, e.b, e.a);
}

void roundedRectPath(cairo_t* cr, double x, double y, double w, double h, double r) {
    if (w <= 0.0 || h <= 0.0) return;
    constexpr double kPi = std::numbers::pi;
    const double rad = std::clamp(r, 0.0, std::min(w, h) * 0.5);
    cairo_new_sub_path(cr);
    cairo_arc(cr, x + w - rad, y + rad, rad, -kPi * 0.5, 0.0);
    cairo_arc(cr, x + w - rad, y + h - rad, rad, 0.0, kPi * 0.5);
    cairo_arc(cr, x + rad, y + h - rad, rad, kPi * 0.5, kPi);
    cairo_arc(cr, x + rad, y + rad, rad, kPi, kPi * 1.5);
    cairo_close_path(cr);
}

void measureText(PangoLayout* layout, PangoFontDescription* font, std::string_view text, int* outW,
                 int* outH) {
    pango_layout_set_font_description(layout, font);
    pango_layout_set_text(layout, text.data(), static_cast<int>(text.size()));
    pango_layout_get_pixel_size(layout, outW, outH);
}

void drawText(cairo_t* cr, PangoLayout* layout, PangoFontDescription* font, HudPaintSpace space,
              double x, double y, const Rgba& color, std::string_view text, int* outW = nullptr,
              int* outH = nullptr) {
    const double sx = std::floor(x);
    const double sy = std::floor(y);
    pango_layout_set_font_description(layout, font);
    pango_layout_set_text(layout, text.data(), static_cast<int>(text.size()));
    pango_cairo_update_layout(cr, layout);
    if (outW || outH) pango_layout_get_pixel_size(layout, outW, outH);

    // Crisp 1 px drop shadow preserves legibility over bright translucent backgrounds.
    setColor(cr, space, Rgba{0.0, 0.0, 0.0, color.a * 0.75});
    cairo_move_to(cr, sx, sy + 1.0);
    pango_cairo_show_layout(cr, layout);
    setColor(cr, space, color);
    cairo_move_to(cr, sx, sy);
    pango_cairo_show_layout(cr, layout);
}

void applyFontOptions(cairo_font_options_t* fopts) {
    cairo_font_options_set_antialias(fopts, CAIRO_ANTIALIAS_GRAY);
    cairo_font_options_set_hint_style(fopts, CAIRO_HINT_STYLE_FULL);
    cairo_font_options_set_hint_metrics(fopts, CAIRO_HINT_METRICS_ON);
}

std::string formatMs(Nanos dur) {
    return std::format("{:.2f} ms", toMsF64(dur));
}

std::string formatUs(Nanos dur) {
    return std::format("{} \xC2\xB5s", toUsI64(clampNonNeg(dur)));
}

std::string formatSignedUs(Nanos dur) {
    return std::format("{:+} \xC2\xB5s", toUsI64(dur));
}

std::string formatPct(double pct) {
    return std::format("{:.1f}%", pct);
}

std::string formatMb(uint64_t mb) {
    return std::format("{} MB", mb);
}

std::string formatU64(uint64_t v) {
    return std::format("{}", v);
}

Rgba gpuLoadColor(double busyPct) {
    if (busyPct >= 98.5) return palette::kAccentAlert;
    if (busyPct >= 96.5) return palette::kAccentWarn;
    return palette::kAccentOk;
}

struct HudLayout {
    uint32_t width = 0;
    uint32_t height = 0;
    int32_t offsetX = 0;
    int32_t offsetY = 0;
    double scale = 1.0;

    double padX = 0.0;
    double padY = 0.0;
    double colGap = 0.0;
    double rowGap = 0.0;
    double sectionGap = 0.0;
    double dividerGap = 0.0;
    double headerH = 0.0;
    double sectionH = 0.0;
    double rowH = 0.0;

    double rowsHeight(uint32_t count) const {
        return count > 0
                   ? (static_cast<double>(count) * rowH + static_cast<double>(count - 1) * rowGap)
                   : 0.0;
    }

    double sectionBlockHeight(uint32_t rowCount) const {
        return dividerGap + 1.0 + dividerGap + sectionH + sectionGap + rowsHeight(rowCount);
    }
};

HudLayout computeHudLayout(const HudRenderTarget& target, const HudMetricsSnapshot& m, double scale,
                           int32_t headerLineH, int32_t sectionLineH, int32_t rowLineH) {
    HudLayout L{};
    L.scale = scale;
    L.padX = std::round(12.0 * scale);
    L.padY = std::round(10.0 * scale);
    L.colGap = std::round(16.0 * scale);
    L.rowGap = std::round(3.0 * scale);
    L.sectionGap = std::round(5.0 * scale);
    L.dividerGap = std::round(7.0 * scale);
    L.headerH = std::max(static_cast<double>(headerLineH), std::round(18.0 * scale));
    L.sectionH = std::max(static_cast<double>(sectionLineH), std::round(12.0 * scale));
    L.rowH = std::max(static_cast<double>(rowLineH), std::round(14.0 * scale));

    // Exact sum of rendered sections guarantees symmetric top/bottom padding and zero overflow.
    double totalH = L.padY + L.headerH;
    totalH += L.sectionBlockHeight(2);                            // FRAMETIME (2 rows)
    if (m.hasPacer) totalH += L.sectionBlockHeight(5);            // GPU & PACER (5 rows)
    if (m.hasCacheStats) totalH += 3.0 * L.sectionBlockHeight(2); // MEMORY / SPARSE / RESOURCE
    if (m.hasHostStats) totalH += L.sectionBlockHeight(2);        // HOST POOL (2 rows)
    if (m.hasMapStats) totalH += L.sectionBlockHeight(2);         // CPU MAPPING (2 rows)
    if (m.hasFenceStats) totalH += L.sectionBlockHeight(2);       // FENCE POOL (2 rows)
    totalH += L.padY;

    const uint32_t margin =
        std::min<uint32_t>(static_cast<uint32_t>(std::lround(14.0 * scale)),
                           std::min(target.displayWidth, target.displayHeight) / 8);
    const uint32_t maxW =
        target.displayWidth > 2 * margin ? (target.displayWidth - 2 * margin) : target.displayWidth;
    const uint32_t maxH = target.displayHeight > 2 * margin ? (target.displayHeight - 2 * margin)
                                                            : target.displayHeight;
    const auto wantW = static_cast<uint32_t>(std::lround(360.0 * scale));
    const auto wantH = static_cast<uint32_t>(std::ceil(totalH));

    L.width = std::max<uint32_t>(1, std::min(wantW, maxW));
    L.height = std::max<uint32_t>(1, std::min(wantH, maxH));
    L.offsetX = static_cast<int32_t>(margin);
    L.offsetY = static_cast<int32_t>(margin);
    return L;
}

struct HudPainter {
    cairo_t* cr = nullptr;
    PangoLayout* layout = nullptr;
    PangoFontDescription* headerLabelFd = nullptr;
    PangoFontDescription* headerValueFd = nullptr;
    PangoFontDescription* sectionFd = nullptr;
    PangoFontDescription* labelFd = nullptr;
    PangoFontDescription* valueFd = nullptr;
    HudPaintSpace space = HudPaintSpace::Srgb;
    HudLayout L{};
    double innerW = 0.0;
    double colW = 0.0;
    double col0X = 0.0;
    double col1X = 0.0;
    double y = 0.0;

    void beginCard(double bgAlpha) {
        const auto w = static_cast<double>(L.width);
        const auto h = static_cast<double>(L.height);
        const double cardRadius = std::round(8.0 * L.scale);

        cairo_set_operator(cr, CAIRO_OPERATOR_CLEAR);
        cairo_paint(cr);
        cairo_set_operator(cr, CAIRO_OPERATOR_OVER);

        roundedRectPath(cr, 0.5, 0.5, w - 1.0, h - 1.0, cardRadius);
        setColor(cr, space, palette::kCardBg.withAlpha(bgAlpha));
        cairo_fill_preserve(cr);
        setColor(cr, space,
                 palette::kCardBorder.withAlpha(std::clamp(bgAlpha * 0.45 + 0.28, 0.35, 0.65)));
        cairo_set_line_width(cr, 1.0);
        cairo_stroke(cr);

        // Clip all interior drawing strictly inside the card border.
        roundedRectPath(cr, 1.0, 1.0, std::max(0.0, w - 2.0), std::max(0.0, h - 2.0),
                        std::max(0.0, cardRadius - 1.0));
        cairo_clip(cr);

        // Subtle 1 px top edge highlight.
        cairo_new_path(cr);
        cairo_move_to(cr, cardRadius, 1.5);
        cairo_line_to(cr, w - cardRadius, 1.5);
        setColor(cr, space, palette::kCardHighlight.withAlpha(std::min(0.22, bgAlpha * 0.24)));
        cairo_set_line_width(cr, 1.0);
        cairo_stroke(cr);

        y = L.padY;
    }

    void beginSection(std::string_view title, std::string_view rightMeta = {}) {
        y += L.dividerGap;
        const double sy = std::floor(y) + 0.5;
        cairo_new_path(cr);
        cairo_move_to(cr, std::floor(col0X), sy);
        cairo_line_to(cr, std::floor(col0X + innerW), sy);
        setColor(cr, space, palette::kDivider);
        cairo_set_line_width(cr, 1.0);
        cairo_stroke(cr);
        y += 1.0 + L.dividerGap;

        int titleH = 0;
        drawText(cr, layout, sectionFd, space, col0X, y, palette::kTextSection, title, nullptr,
                 &titleH);
        if (!rightMeta.empty()) {
            int mw = 0;
            int mh = 0;
            measureText(layout, labelFd, rightMeta, &mw, &mh);
            const double my = y + std::round(static_cast<double>(titleH - mh) * 0.5);
            drawText(cr, layout, labelFd, space, col0X + innerW - static_cast<double>(mw), my,
                     palette::kTextWhite, rightMeta);
        }
        y += L.sectionH + L.sectionGap;
    }

    void drawCell(double x, std::string_view label, std::string_view value,
                  const Rgba& valueColor) {
        drawText(cr, layout, labelFd, space, x, y, palette::kTextWhite, label);
        int vw = 0;
        measureText(layout, valueFd, value, &vw, nullptr);
        drawText(cr, layout, valueFd, space, x + colW - static_cast<double>(vw), y, valueColor,
                 value);
    }

    void drawPairRow(std::string_view l0, std::string_view v0, const Rgba& c0, std::string_view l1,
                     std::string_view v1, const Rgba& c1, bool addGap) {
        drawCell(col0X, l0, v0, c0);
        drawCell(col1X, l1, v1, c1);
        y += L.rowH + (addGap ? L.rowGap : 0.0);
    }

    void drawHeader(const HudMetricsSnapshot& m) {
        const double displayFps =
            (m.hasPacer && m.pacer.actualFps > 0.0) ? m.pacer.actualFps : m.fps;
        const Rgba fpsColor = (m.hasPacer && m.pacer.vrrActive && m.pacer.btrActive)
                                  ? palette::kAccentWarn
                                  : palette::kAccentOk;

        // Optically center header text within L.headerH so it aligns vertically with the pill.
        pango_layout_set_font_description(layout, headerValueFd);
        pango_layout_set_text(layout, "FPS: 144.0", -1);
        PangoRectangle hdrInk{};
        pango_layout_get_pixel_extents(layout, &hdrInk, nullptr);
        const double textY =
            std::floor(y + std::round((L.headerH - static_cast<double>(hdrInk.height)) * 0.5) -
                       static_cast<double>(hdrInk.y));

        double cx = col0X;
        int segW = 0;
        drawText(cr, layout, headerLabelFd, space, cx, textY, palette::kTextWhite, "FPS: ", &segW);
        cx += static_cast<double>(segW);

        drawText(cr, layout, headerValueFd, space, cx, textY, fpsColor,
                 std::format("{:.1f}", displayFps), &segW);
        cx += static_cast<double>(segW);

        if (m.hasPacer && m.pacer.targetFps > 0.0) {
            drawText(cr, layout, headerLabelFd, space, cx, textY, palette::kTextWhite,
                     " - TARGET: ", &segW);
            cx += static_cast<double>(segW);
            drawText(cr, layout, headerValueFd, space, cx, textY, palette::kAccentSky,
                     std::format("{:.1f}", m.pacer.targetFps));
        }

        // Optically centered mode badge (right-aligned).
        std::string_view badgeText = "MON";
        Rgba badgeColor = palette::kBadgeNeutral;
        if (m.hasPacer) {
            if (m.pacer.vrrActive) {
                badgeText = m.pacer.btrActive ? "BTR" : "VRR";
                badgeColor = m.pacer.btrActive ? palette::kAccentWarn : palette::kAccentSky;
            } else {
                badgeText = "FIX";
            }
        }
        pango_layout_set_font_description(layout, sectionFd);
        pango_layout_set_text(layout, badgeText.data(), static_cast<int>(badgeText.size()));
        PangoRectangle ink{};
        pango_layout_get_pixel_extents(layout, &ink, nullptr);
        const double pillPadX = std::round(7.0 * L.scale);
        const double pillPadY = std::round(4.0 * L.scale);
        const double pillW = static_cast<double>(ink.width) + 2.0 * pillPadX;
        const double pillH = static_cast<double>(ink.height) + 2.0 * pillPadY;
        const double pillX = std::floor(static_cast<double>(L.width) - L.padX - pillW);
        const double pillY = std::floor(y + std::round((L.headerH - pillH) * 0.5));
        roundedRectPath(cr, pillX + 0.5, pillY + 0.5, pillW - 1.0, pillH - 1.0,
                        std::round(4.0 * L.scale));
        setColor(cr, space, badgeColor.withAlpha(0.26));
        cairo_fill_preserve(cr);
        setColor(cr, space, badgeColor.withAlpha(0.95));
        cairo_set_line_width(cr, 1.0);
        cairo_stroke(cr);
        drawText(cr, layout, sectionFd, space, pillX + pillPadX - static_cast<double>(ink.x),
                 pillY + pillPadY - static_cast<double>(ink.y), badgeColor, badgeText);

        y += L.headerH;
    }

    void drawFrametime(const HudMetricsSnapshot& m) {
        beginSection("FRAMETIME");

        const Nanos ftAvg =
            (m.hasPacer && m.pacer.ftAvg > Nanos::zero()) ? m.pacer.ftAvg : m.frametime;
        const Nanos ftP99 =
            (m.hasPacer && m.pacer.ftP99 > Nanos::zero()) ? m.pacer.ftP99 : m.frametimeP99;
        const Nanos ftMax =
            (m.hasPacer && m.pacer.ftMax > Nanos::zero()) ? m.pacer.ftMax : m.frametimeMax;
        const Nanos ftJitter =
            (m.hasPacer && m.pacer.ftP99 > Nanos::zero()) ? m.pacer.ftJitter : m.frametimeJitter;

        drawPairRow("Avg", formatMs(ftAvg), palette::kTextWhite, "P99", formatMs(ftP99),
                    palette::kTextWhite, true);

        const Rgba jitColor =
            (ftJitter > kHudJitterWarnThreshold) ? palette::kAccentWarn : palette::kTextWhite;
        drawPairRow("Max", formatMs(ftMax), palette::kTextWhite, "Jitter", formatUs(ftJitter),
                    jitColor, false);
    }

    void drawPacer(const PacerStatsSnapshot& ps) {
        std::string meta;
        if (ps.minVrrHz > 0.0 && ps.maxVrrHz > 0.0) {
            meta = std::format("{:.0f}\xE2\x80\x93{:.0f} Hz", ps.minVrrHz, ps.maxVrrHz);
        } else if (ps.refreshDuration > Nanos::zero()) {
            meta = std::format("{:.1f} Hz", periodToHz(ps.refreshDuration));
        }
        beginSection("GPU & PACER", meta);

        const double busy = std::clamp(ps.gpuBusyPct, 0.0, 100.0);
        drawPairRow("GPU Busy", formatPct(busy), gpuLoadColor(busy), "GPU Active",
                    formatMs(ps.gpuActiveAvg), palette::kTextWhite, true);

        const Rgba qColor = (ps.gpuQueueDelay > kHudJitterWarnThreshold) ? palette::kAccentWarn
                                                                         : palette::kTextWhite;
        drawPairRow("GPU Queue", formatUs(ps.gpuQueueDelay), qColor, "Headroom",
                    formatMs(ps.compositorHeadroom), palette::kTextWhite, true);

        drawPairRow("JIT Delay", formatMs(ps.jitDelayAvg), palette::kTextWhite, "Scan Err",
                    formatSignedUs(ps.scanErrAvg), palette::kTextWhite, true);

        drawPairRow("Comp Bias", formatSignedUs(ps.compositorBias), palette::kTextWhite, "Depth",
                    formatU64(ps.pipelineDepth), palette::kTextWhite, true);

        const Rgba missColor = (ps.missedTargets > 0) ? palette::kAccentWarn : palette::kTextWhite;
        const Rgba reanchColor = (ps.reanchors > 0) ? palette::kAccentWarn : palette::kTextWhite;
        drawPairRow("Missed", formatU64(ps.missedTargets), missColor, "Reanchor",
                    formatU64(ps.reanchors), reanchColor, false);
    }

    void drawCacheGroup(std::string_view title, const HudCacheGroup& g) {
        const std::string meta =
            g.inMegabytes ? std::format("Peak {} MB", g.peak) : std::format("Peak {}", g.peak);
        beginSection(title, meta);

        drawPairRow("Total", formatU64(g.total), palette::kTextWhite, "Hits", formatU64(g.hits),
                    palette::kTextWhite, true);

        const double hitRate =
            (g.total > 0) ? (100.0 * static_cast<double>(g.hits) / static_cast<double>(g.total))
                          : 0.0;
        const std::string cachedStr = g.inMegabytes ? formatMb(g.cached) : formatU64(g.cached);
        const Rgba rateColor = (g.total == 0)
                                   ? palette::kTextWhite
                                   : (hitRate >= 50.0 ? palette::kAccentOk : palette::kAccentSky);
        drawPairRow("Hit Rate", formatPct(hitRate), rateColor, "Cached", cachedStr,
                    palette::kTextWhite, false);
    }

    void drawCpuMapping(const HudMetricsSnapshot& m) {
        beginSection("CPU MAPPING", "Persistent");
        drawPairRow("Total", formatU64(m.hostMaps), palette::kTextWhite, "Hits",
                    formatU64(m.hostMapHits), palette::kTextWhite, true);

        const double mapRate =
            (m.hostMaps > 0)
                ? (100.0 * static_cast<double>(m.hostMapHits) / static_cast<double>(m.hostMaps))
                : 0.0;
        const Rgba rateColor = (m.hostMaps == 0)
                                   ? palette::kTextWhite
                                   : (mapRate >= 50.0 ? palette::kAccentOk : palette::kAccentSky);
        drawPairRow("Hit Rate", formatPct(mapRate), rateColor, "Kept Mapped",
                    formatU64(m.hostUnmapSkipped), palette::kTextWhite, false);
    }
};

bool copySurfacePixels(cairo_surface_t* surface, const HudLayout& L, const HudRenderTarget& target,
                       HudRenderedFrame& out) {
    const uint8_t* srcData = cairo_image_surface_get_data(surface);
    const int srcStride = cairo_image_surface_get_stride(surface);
    if (!srcData || srcStride <= 0) return false;

    const size_t dstRowBytes = static_cast<size_t>(L.width) * target.format.gpuBytesPerPixel;
    const auto srcStrideSz = static_cast<size_t>(srcStride);
    out.pixels.resize(dstRowBytes * L.height);

    if (srcStrideSz == dstRowBytes) {
        std::memcpy(out.pixels.data(), srcData, out.pixels.size());
    } else {
        for (uint32_t row = 0; row < L.height; ++row) {
            std::memcpy(out.pixels.data() + static_cast<size_t>(row) * dstRowBytes,
                        srcData + static_cast<size_t>(row) * srcStrideSz, dstRowBytes);
        }
    }

    out.width = L.width;
    out.height = L.height;
    out.offsetX = L.offsetX;
    out.offsetY = L.offsetY;
    out.displayWidth = target.displayWidth;
    out.displayHeight = target.displayHeight;
    out.format = target.format;
    return true;
}

struct GObjectDeleter {
    void operator()(void* p) const { g_object_unref(p); }
};
struct PangoFontDescDeleter {
    void operator()(PangoFontDescription* p) const { pango_font_description_free(p); }
};
struct CairoFontOptsDeleter {
    void operator()(cairo_font_options_t* p) const { cairo_font_options_destroy(p); }
};

template <typename T> using ScopedGObject = std::unique_ptr<T, GObjectDeleter>;
using ScopedPangoFontDesc = std::unique_ptr<PangoFontDescription, PangoFontDescDeleter>;
using ScopedCairoFontOpts = std::unique_ptr<cairo_font_options_t, CairoFontOptsDeleter>;

} // namespace

// ------------------------------------------------------------ HudCairoRenderer

struct HudCairoRenderer::PangoState {
    // Declared in dependency order so layout & context unref before fontMap.
    ScopedGObject<PangoFontMap> fontMap;
    ScopedGObject<PangoContext> pangoCtx;
    ScopedGObject<PangoLayout> layout;
    ScopedPangoFontDesc headerLabel;
    ScopedPangoFontDesc headerValue;
    ScopedPangoFontDesc sectionFont;
    ScopedPangoFontDesc labelFont;
    ScopedPangoFontDesc valueFont;
};

HudCairoRenderer::HudCairoRenderer() = default;
HudCairoRenderer::~HudCairoRenderer() = default;

bool HudCairoRenderer::ensureLibrary() {
    if (pango_) return true;

    ScopedGObject<PangoFontMap> fm(pango_cairo_font_map_new());
    if (!fm) return false;
    auto* cairoFm = reinterpret_cast<PangoCairoFontMap*>(g_type_check_instance_cast(
        reinterpret_cast<GTypeInstance*>(fm.get()), pango_cairo_font_map_get_type()));
    pango_cairo_font_map_set_resolution(cairoFm, 96.0);

    ScopedGObject<PangoContext> ctx(pango_font_map_create_context(fm.get()));
    if (!ctx) return false;
    pango_cairo_context_set_resolution(ctx.get(), 96.0);

    const ScopedCairoFontOpts fopts(cairo_font_options_create());
    applyFontOptions(fopts.get());
    pango_cairo_context_set_font_options(ctx.get(), fopts.get());

    ScopedGObject<PangoLayout> lay(pango_layout_new(ctx.get()));
    if (!lay) return false;

    auto makeFont = [](PangoWeight weight) {
        ScopedPangoFontDesc fd(pango_font_description_new());
        pango_font_description_set_family(fd.get(), "monospace");
        pango_font_description_set_weight(fd.get(), weight);
        return fd;
    };

    auto state = std::make_unique<PangoState>();
    state->fontMap = std::move(fm);
    state->pangoCtx = std::move(ctx);
    state->layout = std::move(lay);
    state->headerLabel = makeFont(PANGO_WEIGHT_NORMAL);
    state->headerValue = makeFont(PANGO_WEIGHT_BOLD);
    state->sectionFont = makeFont(PANGO_WEIGHT_BOLD);
    state->labelFont = makeFont(PANGO_WEIGHT_NORMAL);
    state->valueFont = makeFont(PANGO_WEIGHT_BOLD);
    pango_ = std::move(state);
    lastFontScalePct_ = 0;
    libraryInitCount_++;
    return true;
}

void HudCairoRenderer::updateFontSizes(double scale) {
    const auto scalePct = static_cast<int32_t>(std::lround(scale * 100.0));
    if (scalePct == lastFontScalePct_) return;
    lastFontScalePct_ = scalePct;

    const double headerPx = std::round(12.0 * scale) * PANGO_SCALE;
    pango_font_description_set_absolute_size(pango_->headerLabel.get(), headerPx);
    pango_font_description_set_absolute_size(pango_->headerValue.get(), headerPx);
    pango_font_description_set_absolute_size(pango_->sectionFont.get(),
                                             std::round(9.5 * scale) * PANGO_SCALE);
    const double bodyPx = std::round(10.5 * scale) * PANGO_SCALE;
    pango_font_description_set_absolute_size(pango_->labelFont.get(), bodyPx);
    pango_font_description_set_absolute_size(pango_->valueFont.get(), bodyPx);

    int hHdr = 0;
    int hSec = 0;
    int hRow = 0;
    measureText(pango_->layout.get(), pango_->headerValue.get(), "FPS: 144.0", nullptr, &hHdr);
    measureText(pango_->layout.get(), pango_->sectionFont.get(), "FRAMETIME", nullptr, &hSec);
    measureText(pango_->layout.get(), pango_->valueFont.get(), "Ag09", nullptr, &hRow);
    headerLineH_ = hHdr;
    sectionLineH_ = hSec;
    rowLineH_ = hRow;
}

bool HudCairoRenderer::ensureSurface(uint32_t width, uint32_t height, cairo_format_t fmt) {
    if (surface_ && cr_ && surfaceW_ == width && surfaceH_ == height && surfaceFmt_ == fmt)
        return true;

    destroySurface();
    surface_.reset(
        cairo_image_surface_create(fmt, static_cast<int>(width), static_cast<int>(height)));
    if (!surface_ || cairo_surface_status(surface_.get()) != CAIRO_STATUS_SUCCESS) {
        destroySurface();
        return false;
    }
    cr_.reset(cairo_create(surface_.get()));
    if (!cr_ || cairo_status(cr_.get()) != CAIRO_STATUS_SUCCESS) {
        destroySurface();
        return false;
    }

    const ScopedCairoFontOpts fopts(cairo_font_options_create());
    applyFontOptions(fopts.get());
    cairo_set_font_options(cr_.get(), fopts.get());

    surfaceW_ = width;
    surfaceH_ = height;
    surfaceFmt_ = fmt;
    surfaceCreateCount_++;
    return true;
}

void HudCairoRenderer::destroySurface() {
    cr_.reset();
    surface_.reset();
    surfaceW_ = 0;
    surfaceH_ = 0;
    surfaceFmt_ = CAIRO_FORMAT_INVALID;
}

bool HudCairoRenderer::render(const HudRenderTarget& target, const HudMetricsSnapshot& m,
                              HudRenderedFrame& out) {
    if (!target.valid()) return false;
    if (!ensureLibrary()) return false;

    const double scale =
        std::clamp(std::sqrt(static_cast<double>(target.displayHeight) / 1080.0), 0.75, 1.6) * 1.5;
    updateFontSizes(scale);

    const HudLayout L = computeHudLayout(target, m, scale, headerLineH_, sectionLineH_, rowLineH_);
    if (!ensureSurface(L.width, L.height, target.format.cairoFormat)) return false;

    const double innerW = std::max(1.0, static_cast<double>(L.width) - 2.0 * L.padX);
    const double colW = std::floor((innerW - L.colGap) * 0.5);
    HudPainter p{};
    p.cr = cr_.get();
    p.layout = pango_->layout.get();
    p.headerLabelFd = pango_->headerLabel.get();
    p.headerValueFd = pango_->headerValue.get();
    p.sectionFd = pango_->sectionFont.get();
    p.labelFd = pango_->labelFont.get();
    p.valueFd = pango_->valueFont.get();
    p.space = target.format.paintSpace;
    p.L = L;
    p.innerW = innerW;
    p.colW = colW;
    p.col0X = L.padX;
    p.col1X = L.padX + colW + L.colGap;

    cairo_save(cr_.get());
    p.beginCard(std::clamp(static_cast<double>(target.opacity), 0.0, 1.0));
    p.drawHeader(m);
    p.drawFrametime(m);
    if (m.hasPacer) p.drawPacer(m.pacer);
    if (m.hasCacheStats) {
        p.drawCacheGroup("MEMORY", m.mem);
        p.drawCacheGroup("SPARSE", m.sparse);
        p.drawCacheGroup("RESOURCE", m.resource);
    }
    if (m.hasHostStats) p.drawCacheGroup("HOST POOL", m.host);
    if (m.hasMapStats) p.drawCpuMapping(m);
    if (m.hasFenceStats) p.drawCacheGroup("FENCE POOL", m.fence);
    cairo_restore(cr_.get());
    cairo_surface_flush(surface_.get());

    if (!copySurfacePixels(surface_.get(), L, target, out)) return false;
    renderCount_++;
    return true;
}

// ------------------------------------------------------------ HudRenderThread

HudRenderThread::~HudRenderThread() {
    stop();
}

void HudRenderThread::start(Millis refreshInterval) {
    if (running_.load(std::memory_order_acquire)) return;
    {
        TaggedLock lk(stateMtx_);
        if (worker_.joinable()) return;
        refreshInterval_ = std::clamp(refreshInterval, kMinHudRefresh, kMaxHudRefresh);
        active_ = true;
        activeAtomic_.store(true, std::memory_order_release);
        running_.store(true, std::memory_order_release);
        worker_ = std::jthread([this](const std::stop_token& st) { threadMain(st); });
    }
}

void HudRenderThread::stop() {
    std::jthread toJoin;
    {
        TaggedLock lk(stateMtx_);
        toJoin = std::move(worker_);
    }
    if (toJoin.joinable()) {
        toJoin.request_stop();
        toJoin.join();
    }
    running_.store(false, std::memory_order_release);
}

void HudRenderThread::setActive(bool enabled) {
    bool notify = false;
    {
        TaggedLock lk(stateMtx_);
        if (active_ != enabled) {
            active_ = enabled;
            activeAtomic_.store(enabled, std::memory_order_release);
            if (active_) targetDirty_ = true;
            notify = true;
        }
    }
    if (notify) cv_.notify_one();
}

void HudRenderThread::setTarget(const HudRenderTarget& target) {
    bool notify = false;
    {
        TaggedLock lk(stateMtx_);
        if (target != target_) {
            target_ = target;
            targetDirty_ = true;
            notify = active_;
        }
    }
    if (notify) cv_.notify_one();
}

void HudRenderThread::updateMetrics(const HudMetricsSnapshot& metrics) {
    bool wakeFirst = false;
    {
        TaggedLock lk(stateMtx_);
        wakeFirst = active_ && !hasMetrics_;
        metrics_ = metrics;
        hasMetrics_ = true;
    }
    if (wakeFirst) cv_.notify_one();
}

void HudRenderThread::threadMain(const std::stop_token& st) {
    pthread_setname_np(pthread_self(), "vkt-hud");
    sched_param sp{};
    sp.sched_priority = 0;
    const bool idleOk = (sched_setscheduler(0, SCHED_IDLE, &sp) == 0);
    schedIdleApplied_.store(idleOk, std::memory_order_release);

    HudCairoRenderer renderer;
    while (!st.stop_requested()) {
        HudRenderTarget curTarget{};
        HudMetricsSnapshot curMetrics{};
        bool shouldRender = false;
        {
            TaggedLock lk(stateMtx_);
            if (!active_ && !lk.wait(cv_, st, [&]() VKT_REQUIRES(stateMtx_) { return active_; }))
                break;
            if (!targetDirty_) {
                lk.wait_for(cv_, st, refreshInterval_,
                            [&]() VKT_REQUIRES(stateMtx_) { return targetDirty_ || !active_; });
            }
            if (st.stop_requested()) break;
            if (!active_) continue;
            targetDirty_ = false;
            if (target_.valid() && (hasMetrics_ || mailbox_.latestSeq() == 0)) {
                curTarget = target_;
                curMetrics = metrics_;
                shouldRender = true;
            }
        }
        if (shouldRender) {
            HudRenderedFrame& dst = mailbox_.writeBuffer();
            if (renderer.render(curTarget, curMetrics, dst)) mailbox_.publishWriteBuffer();
        }
    }
}

} // namespace vktuning
