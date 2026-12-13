// vkt_hud_format.h -- dynamic optimal alpha-bearing pixel format selection per swapchain & GPU.
#pragma once

#include <cairo/cairo.h>
#include <vulkan/vulkan.hpp>

#include <cstdint>
#include <functional>
#include <string_view>

namespace vktuning {

// Target encoding used directly by Cairo palette draws so both CPU upload and GPU shader perform
// zero per-pixel format or color-space conversions.
enum class HudPaintSpace : uint8_t {
    Srgb = 0,        // ARGB32 -> *_UNORM or *_SRGB (hardware sampler decodes *_SRGB)
    Linear = 1,      // RGBA128F -> linear float swapchain
    LinearScRgb = 2, // RGBA128F -> scRGB FP16 (paper-white / 80 nits)
    PqHdr10 = 3,     // RGBA128F -> HDR10 ST.2084 Rec.2020 PQ
};

struct HudPixelFormat {
    bool valid = false;
    vk::Format vkFormat = vk::Format::eUndefined;
    vk::ComponentMapping swizzle{};
    cairo_format_t cairoFormat = CAIRO_FORMAT_INVALID;
    uint32_t gpuBytesPerPixel = 0;
    HudPaintSpace paintSpace = HudPaintSpace::Srgb;

    bool operator==(const HudPixelFormat&) const = default;
};

using FormatFeaturesQueryFn = std::move_only_function<vk::FormatFeatureFlags2(vk::Format) const>;

// Selects the optimal 4-channel alpha-bearing HUD format for a swapchain and physical device using
// Vulkan 1.3 optimal-tiling feature queries (VkFormatProperties3 + HOST_IMAGE_TRANSFER_BIT).
// Guarantees hardware blending on the swapchain, zero CPU/shader conversions, and no fallbacks.
[[nodiscard]] HudPixelFormat selectOptimalHudFormat(vk::Format swapchainFormat,
                                                    vk::ColorSpaceKHR swapchainColorSpace,
                                                    const FormatFeaturesQueryFn& queryFeatures);

[[nodiscard]] HudPixelFormat
selectOptimalHudFormat(PFN_vkGetPhysicalDeviceFormatProperties2 getProps2, VkPhysicalDevice phys,
                       vk::Format swapchainFormat, vk::ColorSpaceKHR swapchainColorSpace);

[[nodiscard]] std::string_view hudFormatName(vk::Format fmt);

} // namespace vktuning
