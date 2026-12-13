// vkt_drm_vrr.cpp -- unprivileged DRM KMS / EDID VRR range detection matching kernel display logic.
#include "vkt_drm_vrr.h"

#include <drm/drm.h>
#include <drm/drm_mode.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "vkt_constants.h"
#include "vkt_util.h"

namespace vktuning {

using namespace std::chrono_literals;

namespace {

// ------------------------------------------------------------------ EDID types

struct VrrRange {
    uint32_t minHz = 0;
    uint32_t maxHz = 0;

    bool valid() const { return minHz > 0 && maxHz > minHz; }
    bool hasMin() const { return minHz > 0; }
};

struct EdidMinQuirk {
    uint16_t mfgId;
    uint16_t prodCode;
    uint32_t minHz;
};

constexpr uint16_t packEdidMfg(char a, char b, char c) {
    return static_cast<uint16_t>((static_cast<uint32_t>(a - '@') << 10u) |
                                 (static_cast<uint32_t>(b - '@') << 5u) |
                                 static_cast<uint32_t>(c - '@'));
}

bool hasValidEdidHeader(std::span<const uint8_t> data) {
    static constexpr std::array<uint8_t, 8> kHeader = {0x00, 0xFF, 0xFF, 0xFF,
                                                       0xFF, 0xFF, 0xFF, 0x00};
    return data.size() >= kEdidBlockSize && std::ranges::equal(data.first(kHeader.size()), kHeader);
}

// Base EDID 1.4 Monitor Range Limits descriptor (0xFD, continuous frequency).
VrrRange parseBaseRangeLimits(std::span<const uint8_t> base) {
    const bool edid14Continuous = (base[19] >= 4) && ((base[24] & 0x01u) != 0);
    if (!edid14Continuous) return {};

    for (size_t off = 54; off <= 108; off += 18) {
        const auto d = base.subspan(off, 18);
        if (d[0] == 0x00 && d[1] == 0x00 && d[2] == 0x00 && d[3] == kEdidDescTagRangeLimits &&
            d[10] == 0x01) {
            return {static_cast<uint32_t>(d[5]) + ((d[4] & 0x01u) ? 255u : 0u),
                    static_cast<uint32_t>(d[6]) + ((d[4] & 0x02u) ? 255u : 0u)};
        }
    }
    return {};
}

// CTA-861 vendor VRR VSDB (v1-v3, OUI 0x00001A).
VrrRange parseVendorVrrVsdb(std::span<const uint8_t> payload) {
    if (payload.size() < 8) return {};
    const uint8_t ver = payload[3];
    const size_t minLen = (ver == 1) ? 8 : (ver == 2 ? 13 : 15);
    if (ver == 0 || payload.size() < minLen || (payload[4] & 0x01u) == 0) return {};

    const uint32_t minHz = payload[5];
    uint32_t maxHz = payload[6];
    if (ver >= 3) {
        maxHz = static_cast<uint32_t>(payload[13]) |
                ((static_cast<uint32_t>(payload[14]) & 0x03u) << 8u);
        if (payload.size() >= 21) maxHz |= (static_cast<uint32_t>(payload[20]) & 0x03u) << 10u;
    }
    const VrrRange r{minHz, maxHz};
    return r.valid() ? r : VrrRange{};
}

// HDMI 2.1 Forum VSDB / SCDB gaming VRR fields (vmax == 0 falls back to base maxHz).
VrrRange parseHdmi21Vrr(std::span<const uint8_t> db) {
    if (db.size() < 10) return {};
    const uint32_t vmin = db[9] & 0x3Fu;
    const uint32_t vmax =
        (db.size() >= 11)
            ? (((static_cast<uint32_t>(db[9]) & 0xC0u) << 2u) | static_cast<uint32_t>(db[10]))
            : 0;
    if (vmin == 0 || vmin > kEdidMaxHdmiVrrMinHz || (vmax != 0 && vmax < kEdidMinHdmiVrrMaxHz))
        return {};
    return {vmin, vmax};
}

void parseCta861Block(std::span<const uint8_t> ext, VrrRange& vendorRange, VrrRange& hdmiRange) {
    const size_t dtdOffset = ext[2];
    if (dtdOffset <= 4 || dtdOffset >= kEdidBlockSize) return;

    size_t pos = 4;
    while (pos < dtdOffset) {
        const uint8_t hdr = ext[pos];
        const uint8_t tag = (static_cast<uint32_t>(hdr) >> 5u) & 0x07u;
        const size_t blen = hdr & 0x1Fu;
        if (pos + 1 + blen > dtdOffset) break;

        const auto db = ext.subspan(pos, 1 + blen);
        const auto payload = db.subspan(1);
        if (tag == kCtaTagVendor && payload.size() >= 3) {
            const uint32_t oui = readLe24(payload.data());
            if (oui == kOuiVendorVrr) {
                if (const VrrRange r = parseVendorVrrVsdb(payload); r.valid()) vendorRange = r;
            } else if (oui == kOuiHdmiForum) {
                if (const VrrRange r = parseHdmi21Vrr(db); r.hasMin()) hdmiRange = r;
            }
        } else if (tag == kCtaTagExtended && payload.size() >= 10 &&
                   payload[0] == kCtaExtTagHfScdb) {
            if (const VrrRange r = parseHdmi21Vrr(db); r.hasMin()) hdmiRange = r;
        }
        pos += 1 + blen;
    }
}

// DisplayID 2.0 Dynamic Video Timing Range Limits (tag 0x25).
VrrRange parseDisplayIdRange(std::span<const uint8_t> ext) {
    for (size_t j = 0; j + 13 < ext.size(); ++j) {
        if (ext[j] != kDisplayIdTagRangeLimits || (ext[j + 1] & 0xFEu) != 0 || ext[j + 2] != 9)
            continue;
        const uint32_t dmin = ext[j + 9];
        const uint32_t ext10 = ext[j + 10];
        const uint32_t dmax = (ext[j + 1] & 0x07u)
                                  ? (ext10 + ((static_cast<uint32_t>(ext[j + 11]) & 0x03u) << 8u))
                                  : ext10;
        const VrrRange r{dmin, dmax};
        if (r.valid()) return r;
    }
    return {};
}

// Kernel VRR selection precedence: Vendor VSDB > Base 0xFD > DisplayID 0x25 > HDMI 2.1.
VrrRange selectVrrRange(const VrrRange& vendor, const VrrRange& base, const VrrRange& dispId,
                        const VrrRange& hdmi) {
    if (vendor.valid()) return vendor;
    if (base.valid()) return base;
    if (dispId.valid()) return dispId;
    if (hdmi.hasMin()) return {hdmi.minHz, hdmi.maxHz > 0 ? hdmi.maxHz : base.maxHz};
    return {};
}

uint32_t applyEdidMinHzQuirks(std::span<const uint8_t> base, uint32_t minHz) {
    static constexpr std::array<EdidMinQuirk, 2> kQuirks = {{
        {packEdidMfg('A', 'C', 'R'), 0x08AFu, 55},
        {packEdidMfg('L', 'E', 'N'), 0x66F1u, 60},
    }};
    const uint16_t mfgId = readBe16(base.subspan<8, 2>().data());
    const uint16_t prodCode = readLe16(base.subspan<10, 2>().data());
    const auto it = std::ranges::find_if(kQuirks, [mfgId, prodCode](const EdidMinQuirk& q) {
        return mfgId == q.mfgId && prodCode == q.prodCode;
    });
    return (it != kQuirks.end()) ? it->minHz : minHz;
}

// ----------------------------------------------------------------- DRM helpers

class ScopedFd {
public:
    explicit ScopedFd(int fd) : fd_(fd) {}
    ~ScopedFd() {
        if (fd_ >= 0) close(fd_);
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;

    [[nodiscard]] bool valid() const { return fd_ >= 0; }
    [[nodiscard]] int get() const { return fd_; }

private:
    int fd_ = -1;
};

// Opens the DRM node by device number through the stable /dev/char/<major>:<minor> alias.
ScopedFd openDrmNode(DrmNode node) {
    const std::string path =
        "/dev/char/" + std::to_string(node.major) + ':' + std::to_string(node.minor);
    return ScopedFd(open(path.c_str(), O_RDONLY | O_CLOEXEC));
}

struct DrmPropList {
    std::vector<uint32_t> ids;
    std::vector<uint64_t> values;
};

[[nodiscard]] std::optional<DrmPropList> fetchObjectProps(int fd, uint32_t objId,
                                                          uint32_t objType) {
    drm_mode_obj_get_properties req{};
    req.obj_id = objId;
    req.obj_type = objType;
    if (!drmIoctl(fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &req) || req.count_props == 0)
        return std::nullopt;

    DrmPropList out;
    out.ids.resize(req.count_props);
    out.values.resize(req.count_props);
    req.props_ptr = reinterpret_cast<uint64_t>(out.ids.data());
    req.prop_values_ptr = reinterpret_cast<uint64_t>(out.values.data());
    if (!drmIoctl(fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &req)) return std::nullopt;
    return out;
}

struct ObjectPropMap {
    uint64_t vrrCapable = 0;
    bool hasVrrCapable = false;
    uint64_t vrrEnabled = 0;
    uint32_t vrrEnabledPropId = 0;
    bool hasVrrEnabled = false;
    uint64_t edidBlobId = 0;
    bool hasEdidBlob = false;
};

ObjectPropMap readObjectProps(int fd, uint32_t objId, uint32_t objType) {
    ObjectPropMap out{};
    const auto list = fetchObjectProps(fd, objId, objType);
    if (!list) return out;

    for (const auto [propId, propVal] : std::views::zip(list->ids, list->values)) {
        drm_mode_get_property gp{};
        gp.prop_id = propId;
        if (!drmIoctl(fd, DRM_IOCTL_MODE_GETPROPERTY, &gp)) continue;
        const std::string_view name(gp.name);
        if (name == "vrr_capable") {
            out.vrrCapable = propVal;
            out.hasVrrCapable = true;
        } else if (name == "VRR_ENABLED") {
            out.vrrEnabled = propVal;
            out.vrrEnabledPropId = propId;
            out.hasVrrEnabled = true;
        } else if (name == "EDID") {
            out.edidBlobId = propVal;
            out.hasEdidBlob = true;
        }
    }
    return out;
}

[[nodiscard]] std::optional<std::vector<uint8_t>> readBlob(int fd, uint32_t blobId) {
    if (blobId == 0) return std::nullopt;
    drm_mode_get_blob blob{};
    blob.blob_id = blobId;
    if (!drmIoctl(fd, DRM_IOCTL_MODE_GETPROPBLOB, &blob) || blob.length == 0 ||
        blob.length > kMaxDrmBlobBytes)
        return std::nullopt;
    std::vector<uint8_t> out(blob.length);
    blob.data = reinterpret_cast<uint64_t>(out.data());
    if (!drmIoctl(fd, DRM_IOCTL_MODE_GETPROPBLOB, &blob)) return std::nullopt;
    return out;
}

[[nodiscard]] std::optional<std::vector<uint32_t>> fetchConnectorIds(int fd) {
    drm_mode_card_res res{};
    if (!drmIoctl(fd, DRM_IOCTL_MODE_GETRESOURCES, &res) || res.count_connectors == 0)
        return std::nullopt;

    std::vector<uint32_t> fbs(res.count_fbs);
    std::vector<uint32_t> crtcs(res.count_crtcs);
    std::vector<uint32_t> encs(res.count_encoders);
    std::vector<uint32_t> conns(res.count_connectors);
    res.fb_id_ptr = reinterpret_cast<uint64_t>(fbs.data());
    res.crtc_id_ptr = reinterpret_cast<uint64_t>(crtcs.data());
    res.connector_id_ptr = reinterpret_cast<uint64_t>(conns.data());
    res.encoder_id_ptr = reinterpret_cast<uint64_t>(encs.data());
    if (!drmIoctl(fd, DRM_IOCTL_MODE_GETRESOURCES, &res)) return std::nullopt;
    return conns;
}

void applyModeTiming(const drm_mode_modeinfo& mode, DisplayVrrInfo* info) {
    if (mode.clock == 0 || mode.htotal == 0 || mode.vtotal == 0) return;
    const double clockHz = static_cast<double>(mode.clock) * 1000.0;
    const SecsF lineSec{static_cast<double>(mode.htotal) / clockHz};
    const SecsF frameSec = lineSec * static_cast<double>(mode.vtotal);
    if (lineSec > SecsF::zero()) info->lineTime = std::chrono::round<Nanos>(lineSec);
    if (frameSec > SecsF::zero()) info->nominalRefresh = std::chrono::round<Nanos>(frameSec);
}

[[nodiscard]] std::optional<DisplayVrrInfo> probeConnector(int fd, DrmNode node, uint32_t connId) {
    drm_mode_get_connector conn{};
    conn.connector_id = connId;
    // Skip disconnected/inactive connectors.
    if (!drmIoctl(fd, DRM_IOCTL_MODE_GETCONNECTOR, &conn) || conn.connection != kDrmModeConnected ||
        conn.encoder_id == 0)
        return std::nullopt;

    drm_mode_get_encoder enc{};
    enc.encoder_id = conn.encoder_id;
    if (!drmIoctl(fd, DRM_IOCTL_MODE_GETENCODER, &enc) || enc.crtc_id == 0) return std::nullopt;

    drm_mode_crtc crtc{};
    crtc.crtc_id = enc.crtc_id;
    if (!drmIoctl(fd, DRM_IOCTL_MODE_GETCRTC, &crtc) || !crtc.mode_valid) return std::nullopt;

    const ObjectPropMap connProps = readObjectProps(fd, connId, DRM_MODE_OBJECT_CONNECTOR);
    const ObjectPropMap crtcProps = readObjectProps(fd, enc.crtc_id, DRM_MODE_OBJECT_CRTC);

    DisplayVrrInfo info{};
    info.fromDrm = true;
    info.drmNode = node;
    info.drmCrtcId = enc.crtc_id;
    info.drmVrrPropId = crtcProps.vrrEnabledPropId;
    info.vrrCapable = connProps.hasVrrCapable && connProps.vrrCapable != 0;
    info.vrrEnabled = crtcProps.hasVrrEnabled && crtcProps.vrrEnabled != 0;
    applyModeTiming(crtc.mode, &info);

    if (connProps.hasEdidBlob && connProps.edidBlobId != 0) {
        if (const auto edid = readBlob(fd, static_cast<uint32_t>(connProps.edidBlobId))) {
            if (const auto range = parseEdidVrrRange(*edid)) {
                info.minVrrHz = range->minHz;
                info.maxVrrHz = range->maxHz;
            }
        }
    }

    // Clamp maxVrrHz to the active mode's nominal field rate (matches kernel VRR params).
    if (info.nominalRefresh > Nanos::zero()) {
        const double modeHz = periodToHz(info.nominalRefresh);
        if (info.maxVrrHz <= 0.0 || info.maxVrrHz > modeHz) info.maxVrrHz = modeHz;
    }

    return info;
}

Nanos resolveMinFrame(const DisplayVrrInfo& info, Nanos refreshDuration) {
    if (refreshDuration > Nanos::zero()) return refreshDuration;
    if (info.nominalRefresh > Nanos::zero()) return info.nominalRefresh;
    if (info.maxVrrHz > 0.0) return hzToPeriod(info.maxVrrHz);
    return Nanos::zero();
}

struct CandidateOutput {
    DisplayVrrInfo info;
    Nanos score = Nanos::max();
};

Nanos scoreCandidate(const DisplayVrrInfo& info, Nanos hintRefresh) {
    Nanos score{0};
    if (!info.vrrEnabled) score += 1ms;
    if (!info.vrrCapable) score += 10ms;
    if (hintRefresh > Nanos::zero()) {
        const Nanos cand = resolveMinFrame(info, Nanos::zero());
        score += (cand > Nanos::zero()) ? std::chrono::abs(cand - hintRefresh) : Nanos{500us};
    }
    return score;
}

std::vector<CandidateOutput> probeDrmNode(DrmNode node, Nanos hintRefresh) {
    const ScopedFd fd = openDrmNode(node);
    if (!fd.valid()) return {};

    const auto conns = fetchConnectorIds(fd.get());
    if (!conns) return {};

    return *conns | std::views::transform([&](uint32_t connId) {
        return probeConnector(fd.get(), node, connId);
    }) | std::views::filter([](const auto& opt) { return opt.has_value(); }) |
           std::views::transform([hintRefresh](const auto& opt) {
               return CandidateOutput{*opt, scoreCandidate(*opt, hintRefresh)};
           }) |
           std::ranges::to<std::vector>();
}

} // namespace

// ------------------------------------------------------------------ public API

std::optional<EdidVrrRange> parseEdidVrrRange(std::span<const uint8_t> data) {
    if (!hasValidEdidHeader(data)) return std::nullopt;

    const auto baseBlock = data.first(kEdidBlockSize);
    const size_t totalBlocks =
        std::min(data.size() / kEdidBlockSize, 1 + static_cast<size_t>(data[126]));
    const VrrRange base = parseBaseRangeLimits(baseBlock);
    VrrRange vendor{};
    VrrRange hdmi{};
    VrrRange dispId{};

    for (const size_t b : std::views::iota(size_t{1}, totalBlocks)) {
        const auto ext = data.subspan(b * kEdidBlockSize, kEdidBlockSize);
        if (ext[0] == kEdidExtTagCta)
            parseCta861Block(ext, vendor, hdmi);
        else if (ext[0] == kEdidExtTagDisplayId && !dispId.valid())
            dispId = parseDisplayIdRange(ext);
    }

    VrrRange chosen = selectVrrRange(vendor, base, dispId, hdmi);
    if (!chosen.hasMin()) return std::nullopt;

    chosen.minHz = applyEdidMinHzQuirks(baseBlock, chosen.minHz);
    const auto chosenMinHz = static_cast<double>(chosen.minHz);
    const auto chosenMaxHz = static_cast<double>(chosen.maxHz);
    if (chosen.maxHz > 0 && chosenMaxHz <= chosenMinHz + kMinVrrSpanHz) return std::nullopt;

    return EdidVrrRange{chosenMinHz, chosenMaxHz};
}

void computeVrrBtrBounds(DisplayVrrInfo& info, Nanos refreshDuration) {
    info.btrEnabled = false;
    info.btrMargin = Nanos::zero();
    info.btrEnter = Nanos::zero();
    info.btrExit = Nanos::zero();

    if (info.minVrrHz <= 0.0) return;

    const Nanos tMin = resolveMinFrame(info, refreshDuration);
    if (tMin <= Nanos::zero()) return;

    const double effectiveMaxHz = periodToHz(tMin);
    if (info.maxVrrHz <= 0.0 || info.maxVrrHz > effectiveMaxHz) info.maxVrrHz = effectiveMaxHz;
    if (info.maxVrrHz <= info.minVrrHz + kMinVrrSpanHz) return;

    const Nanos tMax = hzToPeriod(info.minVrrHz);
    // Kernel BTR eligibility check: max_refresh >= 2 * min_refresh.
    if (info.maxVrrHz + 0.05 >= 2.0 * info.minVrrHz && tMax > 2 * tMin) {
        const Nanos margin = std::min<Nanos>(tMax - 2 * tMin, kBtrMaxMargin);
        const Nanos halfMarginCeil = (margin + 1ns) / 2;
        const Nanos halfMarginFloor = margin / 2;
        info.btrEnabled = true;
        info.btrMargin = margin;
        info.btrEnter = std::max(tMin, clampNonNeg(tMax - halfMarginCeil));
        info.btrExit = std::max(tMin, clampNonNeg(tMax - (margin + halfMarginFloor)));
    }
}

DisplayVrrInfo probeDisplayVrrInfo(std::optional<DrmNode> node, Nanos hintRefreshDuration,
                                   double minVrrOverrideHz) {
    const std::vector<CandidateOutput> candidates =
        node ? probeDrmNode(*node, hintRefreshDuration) : std::vector<CandidateOutput>{};

    DisplayVrrInfo best{};
    if (!candidates.empty()) {
        auto it = std::ranges::min_element(
            candidates,
            [](const CandidateOutput& a, const CandidateOutput& b) { return a.score < b.score; });
        best = it->info;
    }

    if (minVrrOverrideHz > 0.0) {
        best.minVrrHz = minVrrOverrideHz;
        best.vrrCapable = true;
    }
    computeVrrBtrBounds(best, hintRefreshDuration);
    return best;
}

std::optional<bool> pollDrmVrrEnabled(const DisplayVrrInfo& info) {
    if (!info.fromDrm || info.drmCrtcId == 0 || info.drmVrrPropId == 0) return std::nullopt;

    const ScopedFd fd = openDrmNode(info.drmNode);
    if (!fd.valid()) return std::nullopt;

    const auto props = fetchObjectProps(fd.get(), info.drmCrtcId, DRM_MODE_OBJECT_CRTC);
    if (!props) return std::nullopt;

    for (const auto [propId, propVal] : std::views::zip(props->ids, props->values)) {
        if (propId == info.drmVrrPropId) return propVal != 0;
    }
    return std::nullopt;
}

} // namespace vktuning
