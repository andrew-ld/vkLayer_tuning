// vkt_shaders_macro.cpp -- runtime shaderc GLSL-to-SPIR-V compilation helpers.
#include "vkt_shaders_macro.h"

#include <cstring>
#include <memory>
#include <string_view>

namespace vktuning {

namespace {

struct ShadercCompilerDeleter {
    void operator()(shaderc_compiler_t p) const { shaderc_compiler_release(p); }
};
struct ShadercOptionsDeleter {
    void operator()(shaderc_compile_options_t p) const { shaderc_compile_options_release(p); }
};
struct ShadercResultDeleter {
    void operator()(shaderc_compilation_result_t p) const { shaderc_result_release(p); }
};

using ScopedShadercCompiler =
    std::unique_ptr<std::remove_pointer_t<shaderc_compiler_t>, ShadercCompilerDeleter>;
using ScopedShadercOptions =
    std::unique_ptr<std::remove_pointer_t<shaderc_compile_options_t>, ShadercOptionsDeleter>;
using ScopedShadercResult =
    std::unique_ptr<std::remove_pointer_t<shaderc_compilation_result_t>, ShadercResultDeleter>;

} // namespace

CompiledShader compileGlslToSpirv(const char* name, shaderc_shader_kind stage,
                                  const char* glslSource) {
    if (!name || !glslSource) return std::unexpected("null shader name or source");

    const ScopedShadercCompiler compiler(shaderc_compiler_initialize());
    if (!compiler) return std::unexpected("shaderc_compiler_initialize failed");

    const ScopedShadercOptions options(shaderc_compile_options_initialize());
    if (!options) return std::unexpected("shaderc_compile_options_initialize failed");

    shaderc_compile_options_set_target_env(options.get(), shaderc_target_env_vulkan,
                                           shaderc_env_version_vulkan_1_3);
    shaderc_compile_options_set_optimization_level(options.get(),
                                                   shaderc_optimization_level_performance);

    const std::string_view src(glslSource);
    const ScopedShadercResult result(shaderc_compile_into_spv(
        compiler.get(), src.data(), src.size(), stage, name, "main", options.get()));
    if (!result) return std::unexpected("shaderc_compile_into_spv returned null");
    if (shaderc_result_get_compilation_status(result.get()) != shaderc_compilation_status_success) {
        const char* msg = shaderc_result_get_error_message(result.get());
        return std::unexpected(msg ? msg : "shader compilation failed");
    }

    const size_t bytes = shaderc_result_get_length(result.get());
    const char* data = shaderc_result_get_bytes(result.get());
    if (!data || bytes < sizeof(uint32_t) || (bytes % sizeof(uint32_t)) != 0)
        return std::unexpected("invalid SPIR-V byte length");

    std::vector<uint32_t> spirv(bytes / sizeof(uint32_t));
    std::memcpy(spirv.data(), data, bytes);
    return spirv;
}

} // namespace vktuning
