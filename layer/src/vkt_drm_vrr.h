// vkt_drm_vrr.h -- unprivileged DRM KMS / EDID VRR monitor range and kernel BTR calculator.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include "vkt_constants.h"

namespace vktuning {

// DRM primary node of the physical device (VkPhysicalDeviceDrmPropertiesEXT).
struct DrmNode {
    uint32_t major = 0;
    uint32_t minor = 0;
};

struct EdidVrrRange {
    double minHz = 0.0;
    double maxHz = 0.0;
};

struct DisplayVrrInfo {
    double minVrrHz = 0.0;     // EDID or override VRR floor (Hz)
    double maxVrrHz = 0.0;     // EDID/CRTC VRR ceiling (Hz)
    Nanos nominalRefresh{0};   // active CRTC mode period, 0 if unavailable
    Nanos lineTime{0};         // active CRTC scanline time, 0 if unavailable
    Nanos btrMargin{0};        // kernel BTR hysteresis margin
    Nanos btrEnter{0};         // kernel single-frame BTR entry period
    Nanos btrExit{0};          // kernel BTR exit period
    bool vrrCapable = false;   // connector vrr_capable property
    bool vrrEnabled = false;   // CRTC VRR_ENABLED property (if probed via DRM)
    bool btrEnabled = false;   // maxVrrHz >= 2 * minVrrHz
    bool fromDrm = false;      // true if populated via KMS ioctls on the device's DRM node
    DrmNode drmNode{};         // primary node the info was probed from (when fromDrm)
    uint32_t drmCrtcId = 0;    // active CRTC object ID
    uint32_t drmVrrPropId = 0; // CRTC VRR_ENABLED property ID
};

// Parses EDID 1.4 / CTA-861 vendor VRR VSDB / DisplayID 2.0 (0x25) /
// HDMI 2.1 HF-VSDB/SCDB using kernel display manager precedence.
[[nodiscard]] std::optional<EdidVrrRange> parseEdidVrrRange(std::span<const uint8_t> data);

// Computes kernel VRR BTR (LFC) entry/exit periods from min/max VRR bounds.
void computeVrrBtrBounds(DisplayVrrInfo& info, Nanos refreshDuration);

// Probes active VRR-capable outputs of the GPU's primary DRM node (from
// VK_EXT_physical_device_drm) via unprivileged KMS ioctls. Without a node only the override
// applies. hintRefreshDuration (from VK_EXT_present_timing) disambiguates multi-monitor setups
// when > 0.
[[nodiscard]] DisplayVrrInfo probeDisplayVrrInfo(std::optional<DrmNode> node,
                                                 Nanos hintRefreshDuration,
                                                 double minVrrOverrideHz);

// Fast unprivileged poll of the matched CRTC's live DRM VRR_ENABLED property.
// Returns std::nullopt if the property could not be read.
[[nodiscard]] std::optional<bool> pollDrmVrrEnabled(const DisplayVrrInfo& info);

} // namespace vktuning
