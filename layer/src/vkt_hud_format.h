// vkt_hud_format.h -- dynamic optimal alpha-bearing pixel format selection per swapchain & GPU.
#pragma once

#include <cairo/cairo.h>
#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>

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
    VkFormat vkFormat = VK_FORMAT_UNDEFINED;
    VkComponentMapping swizzle{VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                               VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
    cairo_format_t cairoFormat = CAIRO_FORMAT_INVALID;
    uint32_t gpuBytesPerPixel = 0;
    HudPaintSpace paintSpace = HudPaintSpace::Srgb;

    bool operator==(const HudPixelFormat& o) const {
        return valid == o.valid && vkFormat == o.vkFormat && swizzle.r == o.swizzle.r &&
               swizzle.g == o.swizzle.g && swizzle.b == o.swizzle.b && swizzle.a == o.swizzle.a &&
               cairoFormat == o.cairoFormat && gpuBytesPerPixel == o.gpuBytesPerPixel &&
               paintSpace == o.paintSpace;
    }
    bool operator!=(const HudPixelFormat& o) const { return !(*this == o); }
};

using FormatFeaturesQueryFn = VkFormatFeatureFlags2 (*)(void* user, VkFormat fmt);

// Selects the optimal 4-channel alpha-bearing HUD format for a swapchain and physical device using
// Vulkan 1.3 optimal-tiling feature queries (VkFormatProperties3 + HOST_IMAGE_TRANSFER_BIT).
// Guarantees hardware blending on the swapchain, zero CPU/shader conversions, and no fallbacks.
HudPixelFormat selectOptimalHudFormat(VkFormat swapchainFormat, VkColorSpaceKHR swapchainColorSpace,
                                      FormatFeaturesQueryFn queryFeatures, void* user);

HudPixelFormat selectOptimalHudFormat(PFN_vkGetPhysicalDeviceFormatProperties2 getProps2,
                                      VkPhysicalDevice phys, VkFormat swapchainFormat,
                                      VkColorSpaceKHR swapchainColorSpace);

const char* hudFormatName(VkFormat fmt);

} // namespace vktuning
