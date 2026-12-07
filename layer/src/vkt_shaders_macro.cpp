// vkt_shaders_macro.cpp -- runtime shaderc GLSL-to-SPIR-V compilation helpers.
#include "vkt_shaders_macro.h"

#include <cstring>

namespace vktuning {

CompiledShader compileGlslToSpirv(const char* name, shaderc_shader_kind stage,
                                  const char* glslSource) {
    CompiledShader out{};
    if (!name || !glslSource) {
        out.error = "null shader name or source";
        return out;
    }

    shaderc_compiler_t compiler = shaderc_compiler_initialize();
    if (!compiler) {
        out.error = "shaderc_compiler_initialize failed";
        return out;
    }

    shaderc_compile_options_t options = shaderc_compile_options_initialize();
    if (!options) {
        shaderc_compiler_release(compiler);
        out.error = "shaderc_compile_options_initialize failed";
        return out;
    }

    shaderc_compile_options_set_target_env(options, shaderc_target_env_vulkan,
                                           shaderc_env_version_vulkan_1_3);
    shaderc_compile_options_set_optimization_level(options, shaderc_optimization_level_performance);

    shaderc_compilation_result_t result = shaderc_compile_into_spv(
        compiler, glslSource, std::strlen(glslSource), stage, name, "main", options);

    if (!result) {
        out.error = "shaderc_compile_into_spv returned null";
    } else if (shaderc_result_get_compilation_status(result) !=
               shaderc_compilation_status_success) {
        const char* msg = shaderc_result_get_error_message(result);
        out.error = msg ? msg : "shader compilation failed";
    } else {
        const size_t bytes = shaderc_result_get_length(result);
        const char* data = shaderc_result_get_bytes(result);
        if (data && bytes >= sizeof(uint32_t) && (bytes % sizeof(uint32_t)) == 0) {
            out.spirv.resize(bytes / sizeof(uint32_t));
            std::memcpy(out.spirv.data(), data, bytes);
            out.valid = true;
        } else {
            out.error = "invalid SPIR-V byte length";
        }
    }

    if (result) shaderc_result_release(result);
    shaderc_compile_options_release(options);
    shaderc_compiler_release(compiler);
    return out;
}

VkShaderModule createShaderModule(PFN_vkCreateShaderModule createFn, VkDevice device,
                                  const CompiledShader& compiled) {
    if (!createFn || device == VK_NULL_HANDLE || !compiled.valid || compiled.spirv.empty())
        return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = compiled.spirv.size() * sizeof(uint32_t);
    ci.pCode = compiled.spirv.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    if (createFn(device, &ci, nullptr, &mod) != VK_SUCCESS) return VK_NULL_HANDLE;
    return mod;
}

} // namespace vktuning
