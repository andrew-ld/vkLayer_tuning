// vkt_hud_format.cpp -- Vulkan 1.3 optimal swapchain/GPU HUD pixel format negotiation.
#include "vkt_hud_format.h"

#include <array>

namespace vktuning {

namespace {

constexpr vk::FormatFeatureFlags2 kHudTexFeatures =
    vk::FormatFeatureFlagBits2::eSampledImage | vk::FormatFeatureFlagBits2::eHostImageTransfer;

constexpr vk::ComponentMapping kIdentitySwizzle{};

// Hardware BGRA-in-memory -> RGBA shader read swizzle so Cairo ARGB32 uploads with zero CPU swap.
constexpr vk::ComponentMapping kBgraToRgbaSwizzle{
    vk::ComponentSwizzle::eB, vk::ComponentSwizzle::eG, vk::ComponentSwizzle::eR,
    vk::ComponentSwizzle::eA};

bool isSrgbFormat(vk::Format fmt) {
    return fmt == vk::Format::eB8G8R8A8Srgb || fmt == vk::Format::eR8G8B8A8Srgb ||
           fmt == vk::Format::eA8B8G8R8SrgbPack32;
}

bool isFloatFormat(vk::Format fmt) {
    return fmt == vk::Format::eR16G16B16A16Sfloat || fmt == vk::Format::eR32G32B32A32Sfloat;
}

bool isHdrOrLinearSwapchain(vk::Format fmt, vk::ColorSpaceKHR cs) {
    return isFloatFormat(fmt) || cs == vk::ColorSpaceKHR::eHdr10St2084EXT ||
           cs == vk::ColorSpaceKHR::eExtendedSrgbLinearEXT;
}

bool isSupportedColorSpace(vk::ColorSpaceKHR cs) {
    return cs == vk::ColorSpaceKHR::eSrgbNonlinear || cs == vk::ColorSpaceKHR::eHdr10St2084EXT ||
           cs == vk::ColorSpaceKHR::eExtendedSrgbLinearEXT;
}

bool supportsOptimal(const FormatFeaturesQueryFn& queryFeatures, vk::Format fmt,
                     vk::FormatFeatureFlags2 required) {
    return (queryFeatures(fmt) & required) == required;
}

HudPaintSpace paintSpaceForHdrSwapchain(vk::ColorSpaceKHR cs) {
    if (cs == vk::ColorSpaceKHR::eHdr10St2084EXT) return HudPaintSpace::PqHdr10;
    if (cs == vk::ColorSpaceKHR::eExtendedSrgbLinearEXT) return HudPaintSpace::LinearScRgb;
    return HudPaintSpace::Linear;
}

} // namespace

HudPixelFormat selectOptimalHudFormat(vk::Format swapchainFormat,
                                      vk::ColorSpaceKHR swapchainColorSpace,
                                      const FormatFeaturesQueryFn& queryFeatures) {
    HudPixelFormat out{};
    if (!queryFeatures || swapchainFormat == vk::Format::eUndefined ||
        !isSupportedColorSpace(swapchainColorSpace))
        return out;

    // Require hardware color-attachment blending on the swapchain target for true transparency.
    if (!supportsOptimal(queryFeatures, swapchainFormat,
                         vk::FormatFeatureFlagBits2::eColorAttachmentBlend))
        return out;

    // HDR / linear float swapchains: require direct RGBA32F host-transfer texture (no 8-bit
    // fallback that would band PQ or clip scRGB > 1.0).
    if (isHdrOrLinearSwapchain(swapchainFormat, swapchainColorSpace)) {
        if (supportsOptimal(queryFeatures, vk::Format::eR32G32B32A32Sfloat, kHudTexFeatures)) {
            out.valid = true;
            out.vkFormat = vk::Format::eR32G32B32A32Sfloat;
            out.swizzle = kIdentitySwizzle;
            out.cairoFormat = CAIRO_FORMAT_RGBA128F;
            out.gpuBytesPerPixel = 16;
            out.paintSpace = paintSpaceForHdrSwapchain(swapchainColorSpace);
        }
        return out;
    }

    // 8-bit SDR swapchains: strictly match swapchain transfer space (SRGB -> SRGB, UNORM -> UNORM)
    // with no cross-transfer fallback, using hardware vk::ComponentMapping if only RGBA8 exists.
    struct Candidate8 {
        vk::Format fmt = vk::Format::eUndefined;
        vk::ComponentMapping swizzle{};
    };
    constexpr std::array<Candidate8, 2> kSrgbCandidates = {{
        {.fmt = vk::Format::eB8G8R8A8Srgb, .swizzle = kIdentitySwizzle},
        {.fmt = vk::Format::eR8G8B8A8Srgb, .swizzle = kBgraToRgbaSwizzle},
    }};
    constexpr std::array<Candidate8, 2> kUnormCandidates = {{
        {.fmt = vk::Format::eB8G8R8A8Unorm, .swizzle = kIdentitySwizzle},
        {.fmt = vk::Format::eR8G8B8A8Unorm, .swizzle = kBgraToRgbaSwizzle},
    }};
    const auto& candidates = isSrgbFormat(swapchainFormat) ? kSrgbCandidates : kUnormCandidates;

    for (const Candidate8& c : candidates) {
        if (!supportsOptimal(queryFeatures, c.fmt, kHudTexFeatures)) continue;
        out.valid = true;
        out.vkFormat = c.fmt;
        out.swizzle = c.swizzle;
        out.cairoFormat = CAIRO_FORMAT_ARGB32;
        out.gpuBytesPerPixel = 4;
        out.paintSpace = HudPaintSpace::Srgb;
        return out;
    }

    return out;
}

HudPixelFormat selectOptimalHudFormat(PFN_vkGetPhysicalDeviceFormatProperties2 getProps2,
                                      VkPhysicalDevice phys, vk::Format swapchainFormat,
                                      vk::ColorSpaceKHR swapchainColorSpace) {
    if (!getProps2 || phys == VK_NULL_HANDLE) return {};
    return selectOptimalHudFormat(swapchainFormat, swapchainColorSpace,
                                  [getProps2, phys](vk::Format fmt) -> vk::FormatFeatureFlags2 {
                                      VkFormatProperties3 props3{};
                                      props3.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3;
                                      VkFormatProperties2 props2{};
                                      props2.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
                                      props2.pNext = &props3;
                                      getProps2(phys, static_cast<VkFormat>(fmt), &props2);
                                      return vk::FormatFeatureFlags2{props3.optimalTilingFeatures};
                                  });
}

std::string_view hudFormatName(vk::Format fmt) {
    switch (fmt) {
    case vk::Format::eB8G8R8A8Unorm:
        return "B8G8R8A8_UNORM";
    case vk::Format::eR8G8B8A8Unorm:
        return "R8G8B8A8_UNORM";
    case vk::Format::eB8G8R8A8Srgb:
        return "B8G8R8A8_SRGB";
    case vk::Format::eR8G8B8A8Srgb:
        return "R8G8B8A8_SRGB";
    case vk::Format::eR32G32B32A32Sfloat:
        return "R32G32B32A32_SFLOAT";
    default:
        return "OTHER";
    }
}

} // namespace vktuning
