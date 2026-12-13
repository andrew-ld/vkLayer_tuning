// vkt_shaders_macro.h -- declarative runtime GLSL-to-SPIR-V shader compilation macros.
#pragma once

#include <shaderc/shaderc.h>

#include <cstdint>
#include <expected>
#include <string>
#include <vector>

namespace vktuning {

using CompiledShader = std::expected<std::vector<uint32_t>, std::string>;

// Compiles a GLSL source string into optimized Vulkan SPIR-V words at runtime via shaderc.
[[nodiscard]] CompiledShader compileGlslToSpirv(const char* name, shaderc_shader_kind stage,
                                                const char* glslSource);

} // namespace vktuning

// Declares a lazily runtime-compiled shader accessor in a header.
#define VKT_DECLARE_SHADER(Name) const ::vktuning::CompiledShader& shader##Name()

// Defines a thread-safe lazily runtime-compiled shader from hardcoded GLSL source.
#define VKT_DEFINE_SHADER(Name, Stage, GlslSource)                                                 \
    const ::vktuning::CompiledShader& shader##Name() {                                             \
        static const ::vktuning::CompiledShader kCompiled =                                        \
            ::vktuning::compileGlslToSpirv(#Name, Stage, GlslSource);                              \
        return kCompiled;                                                                          \
    }

#define VKT_DEFINE_VERT_SHADER(Name, GlslSource)                                                   \
    VKT_DEFINE_SHADER(Name, shaderc_glsl_vertex_shader, GlslSource)

#define VKT_DEFINE_FRAG_SHADER(Name, GlslSource)                                                   \
    VKT_DEFINE_SHADER(Name, shaderc_glsl_fragment_shader, GlslSource)

#define VKT_DEFINE_COMP_SHADER(Name, GlslSource)                                                   \
    VKT_DEFINE_SHADER(Name, shaderc_glsl_compute_shader, GlslSource)
