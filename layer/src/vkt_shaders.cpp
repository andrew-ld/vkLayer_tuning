// vkt_shaders.cpp -- hardcoded GLSL 450 HUD shaders compiled at runtime via shaderc.
#include "vkt_shaders.h"

namespace vktuning {

VKT_DEFINE_VERT_SHADER(HudVert, R"glsl(
#version 450

layout(push_constant) uniform PushConstants {
    ivec2 offsetPx;
    ivec2 sizePx;
    vec2 invScreenPx;
} pc;

void main() {
    // 4-vertex triangle strip covering exact integer swapchain pixels [offsetPx, offsetPx + sizePx].
    vec2 corner = vec2(float(gl_VertexIndex & 1), float((gl_VertexIndex >> 1) & 1));
    vec2 px = vec2(pc.offsetPx) + corner * vec2(pc.sizePx);
    vec2 ndc = px * pc.invScreenPx * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
}
)glsl")

VKT_DEFINE_FRAG_SHADER(HudFrag, R"glsl(
#version 450
#extension GL_EXT_samplerless_texture_functions : require

layout(set = 0, binding = 0) uniform texture2D uHudTex;

layout(push_constant) uniform PushConstants {
    ivec2 offsetPx;
    ivec2 sizePx;
    vec2 invScreenPx;
} pc;

layout(location = 0) out vec4 outColor;

void main() {
    // Exact 1:1 samplerless fetch; transparent (0,0,0,0) pixels are a blend no-op, avoiding discard.
    ivec2 p = clamp(ivec2(floor(gl_FragCoord.xy)) - pc.offsetPx, ivec2(0), pc.sizePx - 1);
    outColor = texelFetch(uHudTex, p, 0);
}
)glsl")

} // namespace vktuning
