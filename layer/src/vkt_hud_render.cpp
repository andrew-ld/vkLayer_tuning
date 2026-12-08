// vkt_hud_render.cpp -- persistent PangoCairo HUD renderer.
#include "vkt_hud_render.h"

#include <pango/pangocairo.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace vktuning {

namespace {

constexpr double kPi = 3.14159265358979323846;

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
    const double rad = std::clamp(r, 0.0, std::min(w, h) * 0.5);
    cairo_new_sub_path(cr);
    cairo_arc(cr, x + w - rad, y + rad, rad, -kPi * 0.5, 0.0);
    cairo_arc(cr, x + w - rad, y + h - rad, rad, 0.0, kPi * 0.5);
    cairo_arc(cr, x + rad, y + h - rad, rad, kPi * 0.5, kPi);
    cairo_arc(cr, x + rad, y + rad, rad, kPi, kPi * 1.5);
    cairo_close_path(cr);
}

void measureText(PangoLayout* layout, PangoFontDescription* font, const char* text, int* outW,
                 int* outH) {
    pango_layout_set_font_description(layout, font);
    pango_layout_set_text(layout, text, -1);
    pango_layout_get_pixel_size(layout, outW, outH);
}

void drawText(cairo_t* cr, PangoLayout* layout, PangoFontDescription* font, HudPaintSpace space,
              double x, double y, const Rgba& color, const char* text, int* outW = nullptr,
              int* outH = nullptr) {
    const double sx = std::floor(x);
    const double sy = std::floor(y);
    pango_layout_set_font_description(layout, font);
    pango_layout_set_text(layout, text, -1);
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

void formatMs(char* buf, size_t n, double ms) {
    std::snprintf(buf, n, "%.2f ms", ms);
}

void formatUs(char* buf, size_t n, uint64_t us) {
    std::snprintf(buf, n, "%llu \xC2\xB5s", static_cast<unsigned long long>(us));
}

void formatSignedUs(char* buf, size_t n, int64_t us) {
    std::snprintf(buf, n, "%+lld \xC2\xB5s", static_cast<long long>(us));
}

void formatPct(char* buf, size_t n, double pct) {
    std::snprintf(buf, n, "%.1f%%", pct);
}

void formatMb(char* buf, size_t n, uint64_t mb) {
    std::snprintf(buf, n, "%llu MB", static_cast<unsigned long long>(mb));
}

void formatU64(char* buf, size_t n, uint64_t v) {
    std::snprintf(buf, n, "%llu", static_cast<unsigned long long>(v));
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
        return count > 0 ? (double(count) * rowH + double(count - 1) * rowGap) : 0.0;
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
    L.headerH = std::max(double(headerLineH), std::round(18.0 * scale));
    L.sectionH = std::max(double(sectionLineH), std::round(12.0 * scale));
    L.rowH = std::max(double(rowLineH), std::round(14.0 * scale));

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
    const uint32_t wantW = static_cast<uint32_t>(std::lround(360.0 * scale));
    const uint32_t wantH = static_cast<uint32_t>(std::ceil(totalH));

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
        const double w = double(L.width);
        const double h = double(L.height);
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

    void beginSection(const char* title, const char* rightMeta = nullptr) {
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
        if (rightMeta && *rightMeta) {
            int mw = 0;
            int mh = 0;
            measureText(layout, labelFd, rightMeta, &mw, &mh);
            const double my = y + std::round(double(titleH - mh) * 0.5);
            drawText(cr, layout, labelFd, space, col0X + innerW - double(mw), my,
                     palette::kTextWhite, rightMeta);
        }
        y += L.sectionH + L.sectionGap;
    }

    void drawCell(double x, const char* label, const char* value, const Rgba& valueColor) {
        drawText(cr, layout, labelFd, space, x, y, palette::kTextWhite, label);
        int vw = 0;
        measureText(layout, valueFd, value, &vw, nullptr);
        drawText(cr, layout, valueFd, space, x + colW - double(vw), y, valueColor, value);
    }

    void drawPairRow(const char* l0, const char* v0, const Rgba& c0, const char* l1, const char* v1,
                     const Rgba& c1, bool addGap) {
        drawCell(col0X, l0, v0, c0);
        drawCell(col1X, l1, v1, c1);
        y += L.rowH + (addGap ? L.rowGap : 0.0);
    }

    void drawHeader(const HudMetricsSnapshot& m) {
        char buf[64];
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
        const double textY = std::floor(y + std::round((L.headerH - double(hdrInk.height)) * 0.5) -
                                        double(hdrInk.y));

        double cx = col0X;
        int segW = 0;
        drawText(cr, layout, headerLabelFd, space, cx, textY, palette::kTextWhite, "FPS: ", &segW);
        cx += double(segW);

        std::snprintf(buf, sizeof(buf), "%.1f", displayFps);
        drawText(cr, layout, headerValueFd, space, cx, textY, fpsColor, buf, &segW);
        cx += double(segW);

        if (m.hasPacer && m.pacer.targetFps > 0.0) {
            drawText(cr, layout, headerLabelFd, space, cx, textY, palette::kTextWhite,
                     " - TARGET: ", &segW);
            cx += double(segW);
            std::snprintf(buf, sizeof(buf), "%.1f", m.pacer.targetFps);
            drawText(cr, layout, headerValueFd, space, cx, textY, palette::kAccentSky, buf);
        }

        // Optically centered mode badge (right-aligned).
        const char* badgeText = "MON";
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
        pango_layout_set_text(layout, badgeText, -1);
        PangoRectangle ink{};
        pango_layout_get_pixel_extents(layout, &ink, nullptr);
        const double pillPadX = std::round(7.0 * L.scale);
        const double pillPadY = std::round(4.0 * L.scale);
        const double pillW = double(ink.width) + 2.0 * pillPadX;
        const double pillH = double(ink.height) + 2.0 * pillPadY;
        const double pillX = std::floor(double(L.width) - L.padX - pillW);
        const double pillY = std::floor(y + std::round((L.headerH - pillH) * 0.5));
        roundedRectPath(cr, pillX + 0.5, pillY + 0.5, pillW - 1.0, pillH - 1.0,
                        std::round(4.0 * L.scale));
        setColor(cr, space, badgeColor.withAlpha(0.26));
        cairo_fill_preserve(cr);
        setColor(cr, space, badgeColor.withAlpha(0.95));
        cairo_set_line_width(cr, 1.0);
        cairo_stroke(cr);
        drawText(cr, layout, sectionFd, space, pillX + pillPadX - double(ink.x),
                 pillY + pillPadY - double(ink.y), badgeColor, badgeText);

        y += L.headerH;
    }

    void drawFrametime(const HudMetricsSnapshot& m) {
        beginSection("FRAMETIME");

        const bool usePacerFt = m.hasPacer && m.pacer.ftAvgNs > 0;
        const double ftAvgMs = usePacerFt ? (double(m.pacer.ftAvgNs) * 1e-6) : m.frametimeMs;
        const double ftP99Ms = (m.hasPacer && m.pacer.ftP99Ns > 0)
                                   ? (double(m.pacer.ftP99Ns) * 1e-6)
                                   : m.frametimeP99Ms;
        const double ftMaxMs = (m.hasPacer && m.pacer.ftMaxNs > 0)
                                   ? (double(m.pacer.ftMaxNs) * 1e-6)
                                   : m.frametimeMaxMs;
        const uint64_t ftJitterUs =
            (m.hasPacer && m.pacer.ftP99Ns > 0)
                ? (m.pacer.ftJitterNs / 1000)
                : static_cast<uint64_t>(std::llround(std::max(0.0, m.frametimeJitterUs)));

        char v0[64];
        char v1[64];
        formatMs(v0, sizeof(v0), ftAvgMs);
        formatMs(v1, sizeof(v1), ftP99Ms);
        drawPairRow("Avg", v0, palette::kTextWhite, "P99", v1, palette::kTextWhite, true);

        formatMs(v0, sizeof(v0), ftMaxMs);
        formatUs(v1, sizeof(v1), ftJitterUs);
        const Rgba jitColor = (ftJitterUs > 1000) ? palette::kAccentWarn : palette::kTextWhite;
        drawPairRow("Max", v0, palette::kTextWhite, "Jitter", v1, jitColor, false);
    }

    void drawPacer(const PacerStatsSnapshot& ps) {
        char meta[64]{};
        if (ps.minVrrHz > 0.0 && ps.maxVrrHz > 0.0) {
            std::snprintf(meta, sizeof(meta), "%.0f\xE2\x80\x93%.0f Hz", ps.minVrrHz, ps.maxVrrHz);
        } else if (ps.refreshDurationNs > 0) {
            std::snprintf(meta, sizeof(meta), "%.1f Hz", 1e9 / double(ps.refreshDurationNs));
        }
        beginSection("GPU & PACER", meta);

        char v0[64];
        char v1[64];
        const double busy = std::clamp(ps.gpuBusyPct, 0.0, 100.0);
        formatPct(v0, sizeof(v0), busy);
        formatMs(v1, sizeof(v1), double(ps.gpuActiveAvgNs) * 1e-6);
        drawPairRow("GPU Busy", v0, gpuLoadColor(busy), "GPU Active", v1, palette::kTextWhite,
                    true);

        formatUs(v0, sizeof(v0), ps.gpuQueueDelayNs / 1000);
        formatMs(v1, sizeof(v1), double(ps.compositorHeadroomNs) * 1e-6);
        const Rgba qColor =
            (ps.gpuQueueDelayNs > 1000 * kUs) ? palette::kAccentWarn : palette::kTextWhite;
        drawPairRow("GPU Queue", v0, qColor, "Headroom", v1, palette::kTextWhite, true);

        formatMs(v0, sizeof(v0), double(ps.jitDelayAvgNs) * 1e-6);
        formatSignedUs(v1, sizeof(v1), ps.scanErrAvgNs / 1000);
        drawPairRow("JIT Delay", v0, palette::kTextWhite, "Scan Err", v1, palette::kTextWhite,
                    true);

        formatSignedUs(v0, sizeof(v0), ps.compositorBiasNs / 1000);
        formatU64(v1, sizeof(v1), ps.pipelineDepth);
        drawPairRow("Comp Bias", v0, palette::kTextWhite, "Depth", v1, palette::kTextWhite, true);

        formatU64(v0, sizeof(v0), ps.missedTargets);
        formatU64(v1, sizeof(v1), ps.reanchors);
        const Rgba missColor = (ps.missedTargets > 0) ? palette::kAccentWarn : palette::kTextWhite;
        const Rgba reanchColor = (ps.reanchors > 0) ? palette::kAccentWarn : palette::kTextWhite;
        drawPairRow("Missed", v0, missColor, "Reanchor", v1, reanchColor, false);
    }

    void drawCacheGroup(const char* title, const HudCacheGroup& g) {
        char meta[64];
        if (g.inMegabytes) {
            std::snprintf(meta, sizeof(meta), "Peak %llu MB",
                          static_cast<unsigned long long>(g.peak));
        } else {
            std::snprintf(meta, sizeof(meta), "Peak %llu", static_cast<unsigned long long>(g.peak));
        }
        beginSection(title, meta);

        char v0[64];
        char v1[64];
        formatU64(v0, sizeof(v0), g.total);
        formatU64(v1, sizeof(v1), g.hits);
        drawPairRow("Total", v0, palette::kTextWhite, "Hits", v1, palette::kTextWhite, true);

        const double hitRate = (g.total > 0) ? (100.0 * double(g.hits) / double(g.total)) : 0.0;
        formatPct(v0, sizeof(v0), hitRate);
        if (g.inMegabytes)
            formatMb(v1, sizeof(v1), g.cached);
        else
            formatU64(v1, sizeof(v1), g.cached);
        const Rgba rateColor = (g.total == 0)
                                   ? palette::kTextWhite
                                   : (hitRate >= 50.0 ? palette::kAccentOk : palette::kAccentSky);
        drawPairRow("Hit Rate", v0, rateColor, "Cached", v1, palette::kTextWhite, false);
    }

    void drawCpuMapping(const HudMetricsSnapshot& m) {
        beginSection("CPU MAPPING", "Persistent");
        char v0[64];
        char v1[64];
        formatU64(v0, sizeof(v0), m.hostMaps);
        formatU64(v1, sizeof(v1), m.hostMapHits);
        drawPairRow("Total", v0, palette::kTextWhite, "Hits", v1, palette::kTextWhite, true);

        const double mapRate =
            (m.hostMaps > 0) ? (100.0 * double(m.hostMapHits) / double(m.hostMaps)) : 0.0;
        formatPct(v0, sizeof(v0), mapRate);
        formatU64(v1, sizeof(v1), m.hostUnmapSkipped);
        const Rgba rateColor = (m.hostMaps == 0)
                                   ? palette::kTextWhite
                                   : (mapRate >= 50.0 ? palette::kAccentOk : palette::kAccentSky);
        drawPairRow("Hit Rate", v0, rateColor, "Kept Mapped", v1, palette::kTextWhite, false);
    }
};

bool copySurfacePixels(cairo_surface_t* surface, const HudLayout& L, const HudRenderTarget& target,
                       HudRenderedFrame* out) {
    const uint8_t* srcData = cairo_image_surface_get_data(surface);
    const int srcStride = cairo_image_surface_get_stride(surface);
    if (!srcData || srcStride <= 0) return false;

    const size_t dstRowBytes = size_t(L.width) * target.format.gpuBytesPerPixel;
    out->pixels.resize(dstRowBytes * L.height);

    if (static_cast<size_t>(srcStride) == dstRowBytes) {
        std::memcpy(out->pixels.data(), srcData, out->pixels.size());
    } else {
        for (uint32_t row = 0; row < L.height; ++row) {
            std::memcpy(out->pixels.data() + size_t(row) * dstRowBytes,
                        srcData + size_t(row) * size_t(srcStride), dstRowBytes);
        }
    }

    out->width = L.width;
    out->height = L.height;
    out->offsetX = L.offsetX;
    out->offsetY = L.offsetY;
    out->displayWidth = target.displayWidth;
    out->displayHeight = target.displayHeight;
    out->format = target.format;
    return true;
}

} // namespace

// ------------------------------------------------------------ HudCairoRenderer

HudCairoRenderer::~HudCairoRenderer() {
    destroyAll();
}

bool HudCairoRenderer::ensureLibrary() {
    if (fontMap_ && pangoCtx_ && layout_ && headerLabel_ && headerValue_ && sectionFont_ &&
        labelFont_ && valueFont_)
        return true;

    PangoFontMap* fm = pango_cairo_font_map_new();
    if (!fm) return false;
    pango_cairo_font_map_set_resolution(PANGO_CAIRO_FONT_MAP(fm), 96.0);
    PangoContext* ctx = pango_font_map_create_context(fm);
    if (!ctx) {
        g_object_unref(fm);
        return false;
    }
    pango_cairo_context_set_resolution(ctx, 96.0);

    cairo_font_options_t* fopts = cairo_font_options_create();
    applyFontOptions(fopts);
    pango_cairo_context_set_font_options(ctx, fopts);
    cairo_font_options_destroy(fopts);

    PangoLayout* lay = pango_layout_new(ctx);
    if (!lay) {
        g_object_unref(ctx);
        g_object_unref(fm);
        return false;
    }

    auto makeFont = [](PangoWeight weight) {
        PangoFontDescription* fd = pango_font_description_new();
        pango_font_description_set_family(fd, "monospace");
        pango_font_description_set_weight(fd, weight);
        return fd;
    };

    fontMap_ = fm;
    pangoCtx_ = ctx;
    layout_ = lay;
    headerLabel_ = makeFont(PANGO_WEIGHT_NORMAL);
    headerValue_ = makeFont(PANGO_WEIGHT_BOLD);
    sectionFont_ = makeFont(PANGO_WEIGHT_BOLD);
    labelFont_ = makeFont(PANGO_WEIGHT_NORMAL);
    valueFont_ = makeFont(PANGO_WEIGHT_BOLD);
    lastFontScalePct_ = 0;
    libraryInitCount_++;
    return true;
}

void HudCairoRenderer::updateFontSizes(double scale) {
    const int32_t scalePct = static_cast<int32_t>(std::lround(scale * 100.0));
    if (scalePct == lastFontScalePct_) return;
    lastFontScalePct_ = scalePct;

    auto* headerLabelFd = static_cast<PangoFontDescription*>(headerLabel_);
    auto* headerValueFd = static_cast<PangoFontDescription*>(headerValue_);
    auto* sectionFd = static_cast<PangoFontDescription*>(sectionFont_);
    auto* labelFd = static_cast<PangoFontDescription*>(labelFont_);
    auto* valueFd = static_cast<PangoFontDescription*>(valueFont_);
    auto* layout = static_cast<PangoLayout*>(layout_);

    const double headerPx = std::round(12.0 * scale) * PANGO_SCALE;
    pango_font_description_set_absolute_size(headerLabelFd, headerPx);
    pango_font_description_set_absolute_size(headerValueFd, headerPx);
    pango_font_description_set_absolute_size(sectionFd, std::round(9.5 * scale) * PANGO_SCALE);
    const double bodyPx = std::round(10.5 * scale) * PANGO_SCALE;
    pango_font_description_set_absolute_size(labelFd, bodyPx);
    pango_font_description_set_absolute_size(valueFd, bodyPx);

    int hHdr = 0;
    int hSec = 0;
    int hRow = 0;
    measureText(layout, headerValueFd, "FPS: 144.0", nullptr, &hHdr);
    measureText(layout, sectionFd, "FRAMETIME", nullptr, &hSec);
    measureText(layout, valueFd, "Ag09", nullptr, &hRow);
    headerLineH_ = hHdr;
    sectionLineH_ = hSec;
    rowLineH_ = hRow;
}

bool HudCairoRenderer::ensureSurface(uint32_t width, uint32_t height, cairo_format_t fmt) {
    if (surface_ && cr_ && surfaceW_ == width && surfaceH_ == height && surfaceFmt_ == fmt)
        return true;

    destroySurface();
    surface_ = cairo_image_surface_create(fmt, static_cast<int>(width), static_cast<int>(height));
    if (!surface_ || cairo_surface_status(surface_) != CAIRO_STATUS_SUCCESS) {
        destroySurface();
        return false;
    }
    cr_ = cairo_create(surface_);
    if (!cr_ || cairo_status(cr_) != CAIRO_STATUS_SUCCESS) {
        destroySurface();
        return false;
    }

    cairo_font_options_t* fopts = cairo_font_options_create();
    applyFontOptions(fopts);
    cairo_set_font_options(cr_, fopts);
    cairo_font_options_destroy(fopts);

    surfaceW_ = width;
    surfaceH_ = height;
    surfaceFmt_ = fmt;
    surfaceCreateCount_++;
    return true;
}

void HudCairoRenderer::destroySurface() {
    if (cr_) {
        cairo_destroy(cr_);
        cr_ = nullptr;
    }
    if (surface_) {
        cairo_surface_destroy(surface_);
        surface_ = nullptr;
    }
    surfaceW_ = 0;
    surfaceH_ = 0;
    surfaceFmt_ = CAIRO_FORMAT_INVALID;
}

void HudCairoRenderer::destroyAll() {
    destroySurface();
    auto freeFont = [](void*& ptr) {
        if (ptr) {
            pango_font_description_free(static_cast<PangoFontDescription*>(ptr));
            ptr = nullptr;
        }
    };
    freeFont(headerLabel_);
    freeFont(headerValue_);
    freeFont(sectionFont_);
    freeFont(labelFont_);
    freeFont(valueFont_);
    if (layout_) {
        g_object_unref(layout_);
        layout_ = nullptr;
    }
    if (pangoCtx_) {
        g_object_unref(pangoCtx_);
        pangoCtx_ = nullptr;
    }
    if (fontMap_) {
        g_object_unref(fontMap_);
        fontMap_ = nullptr;
    }
}

bool HudCairoRenderer::render(const HudRenderTarget& target, const HudMetricsSnapshot& m,
                              HudRenderedFrame* out) {
    if (!out || !target.valid()) return false;
    if (!ensureLibrary()) return false;

    const double scale =
        std::clamp(std::sqrt(double(target.displayHeight) / 1080.0), 0.75, 1.6) * 1.5;
    updateFontSizes(scale);

    const HudLayout L = computeHudLayout(target, m, scale, headerLineH_, sectionLineH_, rowLineH_);
    if (!ensureSurface(L.width, L.height, target.format.cairoFormat)) return false;

    const double innerW = std::max(1.0, double(L.width) - 2.0 * L.padX);
    const double colW = std::floor((innerW - L.colGap) * 0.5);
    HudPainter p{};
    p.cr = cr_;
    p.layout = static_cast<PangoLayout*>(layout_);
    p.headerLabelFd = static_cast<PangoFontDescription*>(headerLabel_);
    p.headerValueFd = static_cast<PangoFontDescription*>(headerValue_);
    p.sectionFd = static_cast<PangoFontDescription*>(sectionFont_);
    p.labelFd = static_cast<PangoFontDescription*>(labelFont_);
    p.valueFd = static_cast<PangoFontDescription*>(valueFont_);
    p.space = target.format.paintSpace;
    p.L = L;
    p.innerW = innerW;
    p.colW = colW;
    p.col0X = L.padX;
    p.col1X = L.padX + colW + L.colGap;

    cairo_save(cr_);
    p.beginCard(std::clamp(double(target.opacity), 0.0, 1.0));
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
    cairo_restore(cr_);
    cairo_surface_flush(surface_);

    if (!copySurfacePixels(surface_, L, target, out)) return false;
    renderCount_++;
    return true;
}

// ------------------------------------------------------------ HudRenderThread

HudRenderThread::~HudRenderThread() {
    stop();
}

void HudRenderThread::start(uint32_t refreshMs) {
    if (running_.load(std::memory_order_acquire)) return;
    {
        std::lock_guard<std::mutex> lk(stateMtx_);
        if (worker_.joinable()) return;
        refreshMs_ = std::clamp<uint32_t>(refreshMs, kMinHudRefreshMs, kMaxHudRefreshMs);
        stopRequested_ = false;
        active_ = true;
        activeAtomic_.store(true, std::memory_order_release);
        running_.store(true, std::memory_order_release);
        worker_ = std::thread(&HudRenderThread::threadMain, this);
    }
}

void HudRenderThread::stop() {
    std::thread toJoin;
    {
        std::lock_guard<std::mutex> lk(stateMtx_);
        stopRequested_ = true;
        toJoin = std::move(worker_);
    }
    cv_.notify_all();
    if (toJoin.joinable()) toJoin.join();
    running_.store(false, std::memory_order_release);
}

void HudRenderThread::setActive(bool active) {
    bool notify = false;
    {
        std::lock_guard<std::mutex> lk(stateMtx_);
        if (active_ != active) {
            active_ = active;
            activeAtomic_.store(active, std::memory_order_release);
            if (active_) targetDirty_ = true;
            notify = true;
        }
    }
    if (notify) cv_.notify_one();
}

void HudRenderThread::setTarget(const HudRenderTarget& target) {
    bool notify = false;
    {
        std::lock_guard<std::mutex> lk(stateMtx_);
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
        std::lock_guard<std::mutex> lk(stateMtx_);
        wakeFirst = active_ && !hasMetrics_;
        metrics_ = metrics;
        hasMetrics_ = true;
    }
    if (wakeFirst) cv_.notify_one();
}

void HudRenderThread::threadMain() {
    pthread_setname_np(pthread_self(), "vkt-hud");
    sched_param sp{};
    sp.sched_priority = 0;
    const bool idleOk = (sched_setscheduler(0, SCHED_IDLE, &sp) == 0);
    schedIdleApplied_.store(idleOk, std::memory_order_release);

    HudCairoRenderer renderer;
    for (;;) {
        HudRenderTarget curTarget{};
        HudMetricsSnapshot curMetrics{};
        bool shouldRender = false;
        {
            std::unique_lock<std::mutex> lk(stateMtx_);
            if (!stopRequested_ && !active_) {
                cv_.wait(lk, [&]() { return stopRequested_ || active_; });
            }
            if (stopRequested_) break;
            if (!targetDirty_) {
                cv_.wait_for(lk, std::chrono::milliseconds(refreshMs_),
                             [&]() { return stopRequested_ || targetDirty_ || !active_; });
            }
            if (stopRequested_) break;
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
            if (renderer.render(curTarget, curMetrics, &dst)) mailbox_.publishWriteBuffer();
        }
    }
}

} // namespace vktuning
