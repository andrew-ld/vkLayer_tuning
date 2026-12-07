// vkt_shaders.h -- hardcoded runtime-compiled shader declarations and push-constant ABI.
#pragma once

#include <cstdint>

#include "vkt_shaders_macro.h"

namespace vktuning {

struct HudPushConstants {
    int32_t offsetX = 0;
    int32_t offsetY = 0;
    int32_t width = 0;
    int32_t height = 0;
    float invScreenW = 0.0f;
    float invScreenH = 0.0f;
};
static_assert(sizeof(HudPushConstants) == 24, "HudPushConstants must match GLSL push_constant");

VKT_DECLARE_SHADER(HudVert);
VKT_DECLARE_SHADER(HudFrag);

} // namespace vktuning
