// vkt_shaders_macro.h -- declarative runtime GLSL-to-SPIR-V shader compilation macros.
#pragma once

#include <shaderc/shaderc.h>
#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>
#include <vector>

namespace vktuning {

struct CompiledShader {
    std::vector<uint32_t> spirv;
    bool valid = false;
    std::string error;
};

// Compiles a GLSL source string into optimized Vulkan SPIR-V words at runtime via shaderc.
CompiledShader compileGlslToSpirv(const char* name, shaderc_shader_kind stage,
                                  const char* glslSource);

// Creates a VkShaderModule from a precompiled runtime shader (returns VK_NULL_HANDLE on failure).
VkShaderModule createShaderModule(PFN_vkCreateShaderModule createFn, VkDevice device,
                                  const CompiledShader& compiled);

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
