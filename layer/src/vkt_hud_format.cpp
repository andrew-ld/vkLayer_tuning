// vkt_hud_format.cpp -- Vulkan 1.3 optimal swapchain/GPU HUD pixel format negotiation.
#include "vkt_hud_format.h"

namespace vktuning {

namespace {

constexpr VkFormatFeatureFlags2 kHudTexFeatures =
    VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT;

constexpr VkComponentMapping kIdentitySwizzle{
    VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
    VK_COMPONENT_SWIZZLE_IDENTITY};

// Hardware BGRA-in-memory -> RGBA shader read swizzle so Cairo ARGB32 uploads with zero CPU swap.
constexpr VkComponentMapping kBgraToRgbaSwizzle{VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_G,
                                                VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_A};

bool isSrgbFormat(VkFormat fmt) {
    return fmt == VK_FORMAT_B8G8R8A8_SRGB || fmt == VK_FORMAT_R8G8B8A8_SRGB ||
           fmt == VK_FORMAT_A8B8G8R8_SRGB_PACK32;
}

bool isFloatFormat(VkFormat fmt) {
    return fmt == VK_FORMAT_R16G16B16A16_SFLOAT || fmt == VK_FORMAT_R32G32B32A32_SFLOAT;
}

bool isHdrOrLinearSwapchain(VkFormat fmt, VkColorSpaceKHR cs) {
    return isFloatFormat(fmt) || cs == VK_COLOR_SPACE_HDR10_ST2084_EXT ||
           cs == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT;
}

bool isSupportedColorSpace(VkColorSpaceKHR cs) {
    return cs == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR || cs == VK_COLOR_SPACE_HDR10_ST2084_EXT ||
           cs == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT;
}

bool supportsOptimal(FormatFeaturesQueryFn queryFeatures, void* user, VkFormat fmt,
                     VkFormatFeatureFlags2 required) {
    return (queryFeatures(user, fmt) & required) == required;
}

struct PhysQueryCtx {
    PFN_vkGetPhysicalDeviceFormatProperties2 fn = nullptr;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
};

VkFormatFeatureFlags2 queryPhysFormatFeatures(void* user, VkFormat fmt) {
    const auto* ctx = static_cast<const PhysQueryCtx*>(user);
    if (!ctx || !ctx->fn || ctx->phys == VK_NULL_HANDLE) return 0;
    VkFormatProperties3 props3{};
    props3.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3;
    VkFormatProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
    props2.pNext = &props3;
    ctx->fn(ctx->phys, fmt, &props2);
    return props3.optimalTilingFeatures;
}

HudPaintSpace paintSpaceForHdrSwapchain(VkColorSpaceKHR cs) {
    if (cs == VK_COLOR_SPACE_HDR10_ST2084_EXT) return HudPaintSpace::PqHdr10;
    if (cs == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT) return HudPaintSpace::LinearScRgb;
    return HudPaintSpace::Linear;
}

} // namespace

HudPixelFormat selectOptimalHudFormat(VkFormat swapchainFormat, VkColorSpaceKHR swapchainColorSpace,
                                      FormatFeaturesQueryFn queryFeatures, void* user) {
    HudPixelFormat out{};
    if (!queryFeatures || swapchainFormat == VK_FORMAT_UNDEFINED ||
        !isSupportedColorSpace(swapchainColorSpace))
        return out;

    // Require hardware color-attachment blending on the swapchain target for true transparency.
    if (!supportsOptimal(queryFeatures, user, swapchainFormat,
                         VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT))
        return out;

    // HDR / linear float swapchains: require direct RGBA32F host-transfer texture (no 8-bit
    // fallback that would band PQ or clip scRGB > 1.0).
    if (isHdrOrLinearSwapchain(swapchainFormat, swapchainColorSpace)) {
        if (supportsOptimal(queryFeatures, user, VK_FORMAT_R32G32B32A32_SFLOAT, kHudTexFeatures)) {
            out.valid = true;
            out.vkFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
            out.swizzle = kIdentitySwizzle;
            out.cairoFormat = CAIRO_FORMAT_RGBA128F;
            out.gpuBytesPerPixel = 16;
            out.paintSpace = paintSpaceForHdrSwapchain(swapchainColorSpace);
        }
        return out;
    }

    // 8-bit SDR swapchains: strictly match swapchain transfer space (SRGB -> SRGB, UNORM -> UNORM)
    // with no cross-transfer fallback, using hardware VkComponentMapping if only RGBA8 exists.
    struct Candidate8 {
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        VkComponentMapping swizzle{};
    };
    const Candidate8 kSrgbCandidates[2] = {
        {VK_FORMAT_B8G8R8A8_SRGB, kIdentitySwizzle},
        {VK_FORMAT_R8G8B8A8_SRGB, kBgraToRgbaSwizzle},
    };
    const Candidate8 kUnormCandidates[2] = {
        {VK_FORMAT_B8G8R8A8_UNORM, kIdentitySwizzle},
        {VK_FORMAT_R8G8B8A8_UNORM, kBgraToRgbaSwizzle},
    };
    const Candidate8* candidates =
        isSrgbFormat(swapchainFormat) ? kSrgbCandidates : kUnormCandidates;

    for (size_t i = 0; i < 2; ++i) {
        if (!supportsOptimal(queryFeatures, user, candidates[i].fmt, kHudTexFeatures)) continue;
        out.valid = true;
        out.vkFormat = candidates[i].fmt;
        out.swizzle = candidates[i].swizzle;
        out.cairoFormat = CAIRO_FORMAT_ARGB32;
        out.gpuBytesPerPixel = 4;
        out.paintSpace = HudPaintSpace::Srgb;
        return out;
    }

    return out;
}

HudPixelFormat selectOptimalHudFormat(PFN_vkGetPhysicalDeviceFormatProperties2 getProps2,
                                      VkPhysicalDevice phys, VkFormat swapchainFormat,
                                      VkColorSpaceKHR swapchainColorSpace) {
    if (!getProps2 || phys == VK_NULL_HANDLE) return HudPixelFormat{};
    PhysQueryCtx ctx{getProps2, phys};
    return selectOptimalHudFormat(swapchainFormat, swapchainColorSpace, queryPhysFormatFeatures,
                                  &ctx);
}

const char* hudFormatName(VkFormat fmt) {
    switch (fmt) {
    case VK_FORMAT_B8G8R8A8_UNORM:
        return "B8G8R8A8_UNORM";
    case VK_FORMAT_R8G8B8A8_UNORM:
        return "R8G8B8A8_UNORM";
    case VK_FORMAT_B8G8R8A8_SRGB:
        return "B8G8R8A8_SRGB";
    case VK_FORMAT_R8G8B8A8_SRGB:
        return "R8G8B8A8_SRGB";
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        return "R32G32B32A32_SFLOAT";
    default:
        return "OTHER";
    }
}

} // namespace vktuning
