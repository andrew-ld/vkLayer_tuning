// vkt_device_patch.cpp -- VkDeviceCreateInfo extension and feature negotiation.
#include "vkt_device_patch.h"

#include <algorithm>
#include <cstring>
#include <ranges>
#include <utility>

#include "vkt_config.h"
#include "vkt_instance.h"
#include "vkt_swapchain.h"
#include "vkt_util.h"

namespace vktuning {

namespace {

[[nodiscard]] size_t knownDeviceCreatePNextSize(VkStructureType st) {
    switch (st) {
    case VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO:
        return sizeof(VkLayerDeviceCreateInfo);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2:
        return sizeof(VkPhysicalDeviceFeatures2);
    case VK_STRUCTURE_TYPE_DEVICE_GROUP_DEVICE_CREATE_INFO:
        return sizeof(VkDeviceGroupDeviceCreateInfo);
    case VK_STRUCTURE_TYPE_DEVICE_PRIVATE_DATA_CREATE_INFO:
        return sizeof(VkDevicePrivateDataCreateInfo);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES:
        return sizeof(VkPhysicalDeviceVulkan11Features);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES:
        return sizeof(VkPhysicalDeviceVulkan12Features);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES:
        return sizeof(VkPhysicalDeviceVulkan13Features);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES:
        return sizeof(VkPhysicalDeviceVulkan14Features);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES:
        return sizeof(VkPhysicalDevice16BitStorageFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES:
        return sizeof(VkPhysicalDeviceMultiviewFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES:
        return sizeof(VkPhysicalDeviceVariablePointersFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES:
        return sizeof(VkPhysicalDeviceProtectedMemoryFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES:
        return sizeof(VkPhysicalDeviceSamplerYcbcrConversionFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES:
        return sizeof(VkPhysicalDeviceShaderDrawParametersFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES:
        return sizeof(VkPhysicalDevice8BitStorageFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES:
        return sizeof(VkPhysicalDeviceShaderAtomicInt64Features);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES:
        return sizeof(VkPhysicalDeviceShaderFloat16Int8Features);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES:
        return sizeof(VkPhysicalDeviceDescriptorIndexingFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES:
        return sizeof(VkPhysicalDeviceScalarBlockLayoutFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES:
        return sizeof(VkPhysicalDeviceImagelessFramebufferFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES:
        return sizeof(VkPhysicalDeviceUniformBufferStandardLayoutFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES:
        return sizeof(VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES:
        return sizeof(VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES:
        return sizeof(VkPhysicalDeviceHostQueryResetFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES:
        return sizeof(VkPhysicalDeviceTimelineSemaphoreFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES:
        return sizeof(VkPhysicalDeviceBufferDeviceAddressFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES:
        return sizeof(VkPhysicalDeviceVulkanMemoryModelFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES:
        return sizeof(VkPhysicalDevicePipelineCreationCacheControlFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES:
        return sizeof(VkPhysicalDevicePrivateDataFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES:
        return sizeof(VkPhysicalDeviceSynchronization2Features);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES:
        return sizeof(VkPhysicalDeviceDynamicRenderingFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES:
        return sizeof(VkPhysicalDeviceMaintenance4Features);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES:
        return sizeof(VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES:
        return sizeof(VkPhysicalDeviceImageRobustnessFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES:
        return sizeof(VkPhysicalDeviceInlineUniformBlockFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES:
        return sizeof(VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES:
        return sizeof(VkPhysicalDeviceShaderTerminateInvocationFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES:
        return sizeof(VkPhysicalDeviceSubgroupSizeControlFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES:
        return sizeof(VkPhysicalDeviceTextureCompressionASTCHDRFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES:
        return sizeof(VkPhysicalDeviceShaderIntegerDotProductFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES:
        return sizeof(VkPhysicalDeviceGlobalPriorityQueryFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES:
        return sizeof(VkPhysicalDeviceIndexTypeUint8Features);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES:
        return sizeof(VkPhysicalDeviceLineRasterizationFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES:
        return sizeof(VkPhysicalDeviceMaintenance5Features);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES:
        return sizeof(VkPhysicalDeviceMaintenance6Features);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROTECTED_ACCESS_FEATURES:
        return sizeof(VkPhysicalDevicePipelineProtectedAccessFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES:
        return sizeof(VkPhysicalDevicePipelineRobustnessFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES:
        return sizeof(VkPhysicalDeviceHostImageCopyFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES:
        return sizeof(VkPhysicalDeviceDynamicRenderingLocalReadFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES:
        return sizeof(VkPhysicalDeviceShaderSubgroupRotateFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES:
        return sizeof(VkPhysicalDeviceShaderFloatControls2Features);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES:
        return sizeof(VkPhysicalDeviceShaderExpectAssumeFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES:
        return sizeof(VkPhysicalDeviceVertexAttributeDivisorFeatures);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR:
        return sizeof(VkPhysicalDevicePresentIdFeaturesKHR);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR:
        return sizeof(VkPhysicalDevicePresentWaitFeaturesKHR);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR:
        return sizeof(VkPhysicalDevicePresentId2FeaturesKHR);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_2_FEATURES_KHR:
        return sizeof(VkPhysicalDevicePresentWait2FeaturesKHR);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT:
        return sizeof(VkPhysicalDevicePresentTimingFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_KHR:
        return sizeof(VkPhysicalDeviceSwapchainMaintenance1FeaturesKHR);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT:
        return sizeof(VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceMemoryPriorityFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_DEVICE_MEMORY_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceZeroInitializeDeviceMemoryFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceRobustness2FeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceExtendedDynamicStateFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceExtendedDynamicState2FeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceExtendedDynamicState3FeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceColorWriteEnableFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceCustomBorderColorFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceTransformFeedbackFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceConditionalRenderingFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceDepthClipEnableFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceDepthClipControlFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceProvokingVertexFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceDescriptorBufferFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceMeshShaderFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR:
        return sizeof(VkPhysicalDeviceFragmentShadingRateFeaturesKHR);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR:
        return sizeof(VkPhysicalDeviceAccelerationStructureFeaturesKHR);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR:
        return sizeof(VkPhysicalDeviceRayTracingPipelineFeaturesKHR);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR:
        return sizeof(VkPhysicalDeviceRayQueryFeaturesKHR);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR:
        return sizeof(VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR:
        return sizeof(VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR:
        return sizeof(VkPhysicalDeviceShaderClockFeaturesKHR);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceShaderAtomicFloatFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT:
        return sizeof(VkPhysicalDevice4444FormatsFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceBorderColorSwizzleFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceMultiDrawFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT:
        return sizeof(VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVES_GENERATED_QUERY_FEATURES_EXT:
        return sizeof(VkPhysicalDevicePrimitivesGeneratedQueryFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceImageViewMinLodFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceImage2DViewOf3DFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_DYNAMIC_STATE_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR:
        return sizeof(VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR:
        return sizeof(VkPhysicalDeviceMaintenance7FeaturesKHR);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR:
        return sizeof(VkPhysicalDeviceMaintenance8FeaturesKHR);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_FEATURES_KHR:
        return sizeof(VkPhysicalDeviceMaintenance9FeaturesKHR);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PERFORMANCE_QUERY_FEATURES_KHR:
        return sizeof(VkPhysicalDevicePerformanceQueryFeaturesKHR);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR:
        return sizeof(VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceMapMemoryPlacedFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceLegacyVertexAttributesFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NESTED_COMMAND_BUFFER_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceNestedCommandBufferFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceBufferDeviceAddressFeaturesEXT);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD:
        return sizeof(VkPhysicalDeviceCoherentMemoryFeaturesAMD);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_SET_HOST_MAPPING_FEATURES_VALVE:
        return sizeof(VkPhysicalDeviceDescriptorSetHostMappingFeaturesVALVE);
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT:
        return sizeof(VkPhysicalDeviceImageCompressionControlFeaturesEXT);
    case VK_STRUCTURE_TYPE_DEVICE_MEMORY_OVERALLOCATION_CREATE_INFO_AMD:
        return sizeof(VkDeviceMemoryOverallocationCreateInfoAMD);
    case VK_STRUCTURE_TYPE_DEVICE_DEVICE_MEMORY_REPORT_CREATE_INFO_EXT:
        return sizeof(VkDeviceDeviceMemoryReportCreateInfoEXT);
    default:
        return 0;
    }
}

bool physSupportsHudHostImageCopy(LayerInstance& li, VkPhysicalDevice phys) {
    if (!li.drv.GetPhysicalDeviceProperties2) return false;
    VkPhysicalDeviceHostImageCopyProperties hicProps{};
    hicProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &hicProps;
    li.drv.GetPhysicalDeviceProperties2(phys, &props2);
    if (hicProps.copyDstLayoutCount == 0) return false;

    std::vector<VkImageLayout> dstLayouts(hicProps.copyDstLayoutCount);
    hicProps.copySrcLayoutCount = 0;
    hicProps.pCopySrcLayouts = nullptr;
    hicProps.pCopyDstLayouts = dstLayouts.data();
    li.drv.GetPhysicalDeviceProperties2(phys, &props2);
    return std::ranges::contains(dstLayouts, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

} // namespace

void DeviceCreatePatch::ensureExt(const char* extName) {
    if (exts_.ensure(extName)) modified_ = true;
}

bool DeviceCreatePatch::hasDeviceExt(LayerInstance& li, VkPhysicalDevice phys, const char* name) {
    if (!availExtsLoaded_) {
        availExtsLoaded_ = true;
        if (li.drv.EnumerateDeviceExtensionProperties) {
            if (auto exts =
                    vkEnumerate<VkExtensionProperties>([&](uint32_t* n, VkExtensionProperties* p) {
                        return li.drv.EnumerateDeviceExtensionProperties(phys, nullptr, n, p);
                    })) {
                availExts_ = std::move(*exts);
            }
        }
    }
    return hasExtProp(availExts_, name);
}

bool DeviceCreatePatch::hasAppOrDeviceExt(LayerInstance& li, VkPhysicalDevice phys,
                                          const VkDeviceCreateInfo* origCi, const char* name) {
    return hasExtName(extSpan(origCi->ppEnabledExtensionNames, origCi->enabledExtensionCount),
                      name) ||
           hasDeviceExt(li, phys, name);
}

void* DeviceCreatePatch::clonePNextUpToRaw(const void* origNode, size_t targetSize) {
    if (!origNode) return nullptr;
    if (auto it = clonedByOrig_.find(origNode); it != clonedByOrig_.end()) return it->second;

    std::vector<std::pair<const VkBaseInStructure*, size_t>> toClone;
    bool found = false;
    for (const VkBaseInStructure* p = clonedTailOrig_; p != nullptr; p = p->pNext) {
        if (p == origNode) {
            toClone.emplace_back(p, targetSize);
            found = true;
            break;
        }
        const size_t sz = knownDeviceCreatePNextSize(p->sType);
        if (sz == 0) return nullptr; // Unknown preceding struct: never mutate caller const memory.
        toClone.emplace_back(p, sz);
    }
    if (!found) return nullptr;

    const size_t firstNewIdx = pnextStorage_.size();
    pnextStorage_.reserve(firstNewIdx + toClone.size());
    for (const auto& [src, sz] : toClone) {
        const size_t words = (sz + sizeof(std::max_align_t) - 1) / sizeof(std::max_align_t);
        auto buf = std::make_unique<std::max_align_t[]>(words);
        std::memcpy(buf.get(), src, sz);
        clonedByOrig_.emplace(src, buf.get());
        pnextStorage_.push_back(std::move(buf));
    }

    for (size_t i = firstNewIdx; i < pnextStorage_.size(); ++i) {
        auto* cur = reinterpret_cast<VkBaseOutStructure*>(pnextStorage_[i].get());
        if (i + 1 < pnextStorage_.size()) {
            cur->pNext = reinterpret_cast<VkBaseOutStructure*>(pnextStorage_[i + 1].get());
        } else {
            const VkBaseInStructure* origLast = toClone.back().first;
            cur->pNext = const_cast<VkBaseOutStructure*>(
                reinterpret_cast<const VkBaseOutStructure*>(origLast->pNext));
        }
    }

    auto* firstNewNode = reinterpret_cast<VkBaseOutStructure*>(pnextStorage_[firstNewIdx].get());
    if (lastClonedNode_)
        lastClonedNode_->pNext = firstNewNode;
    else
        basePNext_ = firstNewNode;

    lastClonedNode_ = reinterpret_cast<VkBaseOutStructure*>(pnextStorage_.back().get());
    clonedTailOrig_ = toClone.back().first->pNext;
    modified_ = true;
    return lastClonedNode_;
}

template <VkStruct NodeT>
bool DeviceCreatePatch::enableOnAppStruct(const NodeT* appStruct, VkBool32 NodeT::* member,
                                          bool supported) {
    if (appStruct->*member == VK_TRUE) return true;
    if (!supported) return false;
    NodeT* copy = clonePNextUpTo(appStruct);
    if (!copy) return false;
    copy->*member = VK_TRUE;
    return true;
}

template <VkStruct QueryT>
bool DeviceCreatePatch::ensureSingleFeature(PFN_vkGetPhysicalDeviceFeatures2 getFeat2,
                                            VkPhysicalDevice phys, VkStructureType sType,
                                            const QueryT* appStruct, VkBool32 QueryT::* member,
                                            QueryT& injectStorage) {
    if (appStruct) {
        if (appStruct->*member == VK_TRUE) return true;
        if (!getFeat2) return false;
        const auto q = queryPhysicalDeviceFeature<QueryT>(getFeat2, phys, sType);
        return enableOnAppStruct(appStruct, member, q.*member == VK_TRUE);
    }
    if (!getFeat2) return false;
    const auto q = queryPhysicalDeviceFeature<QueryT>(getFeat2, phys, sType);
    if (q.*member != VK_TRUE) return false;
    injectStorage.*member = VK_TRUE;
    prependFeature(injectStorage);
    return true;
}

template <VkStruct QueryT, VkStruct AggStructT>
bool DeviceCreatePatch::ensureCoreFeature(PFN_vkGetPhysicalDeviceFeatures2 getFeat2,
                                          VkPhysicalDevice phys, VkStructureType sType,
                                          const AggStructT* aggStruct,
                                          VkBool32 AggStructT::* aggMember, const QueryT* indStruct,
                                          VkBool32 QueryT::* member, QueryT& injectStorage) {
    if (aggStruct) {
        if (aggStruct->*aggMember == VK_TRUE) return true;
        if (!getFeat2) return false;
        const auto q = queryPhysicalDeviceFeature<QueryT>(getFeat2, phys, sType);
        return enableOnAppStruct(aggStruct, aggMember, q.*member == VK_TRUE);
    }
    return ensureSingleFeature(getFeat2, phys, sType, indStruct, member, injectStorage);
}

void DeviceCreatePatch::patchPageableMemory(LayerInstance& li, VkPhysicalDevice phys,
                                            PFN_vkGetPhysicalDeviceFeatures2 getFeat2,
                                            const VkDeviceCreateInfo* origCi) {
    const auto* appPageableFeat = findPNext<VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT>(
        origCi->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT);
    if (appPageableFeat) {
        pageableMemoryEnabled = (appPageableFeat->pageableDeviceLocalMemory == VK_TRUE);
        return;
    }
    if (!getFeat2 || !hasDeviceExt(li, phys, VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME) ||
        !hasDeviceExt(li, phys, VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME))
        return;

    const auto qPage =
        queryPhysicalDeviceFeature<VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT>(
            getFeat2, phys,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT);
    if (qPage.pageableDeviceLocalMemory == VK_TRUE) {
        ensureExt(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
        ensureExt(VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME);
        injectPageable_.pageableDeviceLocalMemory = VK_TRUE;
        prependFeature(injectPageable_);
        pageableMemoryEnabled = true;
    }
}

void DeviceCreatePatch::patchPacer(PFN_vkGetPhysicalDeviceFeatures2 getFeat2, VkPhysicalDevice phys,
                                   const VkDeviceCreateInfo* origCi,
                                   const VkPhysicalDeviceVulkan12Features* appVk12Feat) {
    const auto* appId2Feat = findPNext<VkPhysicalDevicePresentId2FeaturesKHR>(
        origCi->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR);
    const auto* appWait2Feat = findPNext<VkPhysicalDevicePresentWait2FeaturesKHR>(
        origCi->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_2_FEATURES_KHR);
    const auto* appTimingFeat = findPNext<VkPhysicalDevicePresentTimingFeaturesEXT>(
        origCi->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT);

    const bool appBlocked = (appId2Feat && appId2Feat->presentId2 != VK_TRUE) ||
                            (appWait2Feat && appWait2Feat->presentWait2 != VK_TRUE) ||
                            (appTimingFeat && (appTimingFeat->presentTiming != VK_TRUE ||
                                               appTimingFeat->presentAtAbsoluteTime != VK_TRUE));
    if (appBlocked) return;

    ensureExt(VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
    if (!appId2Feat) {
        ensureExt(VK_KHR_PRESENT_ID_2_EXTENSION_NAME);
        injectId2_.presentId2 = VK_TRUE;
        prependFeature(injectId2_);
    }
    if (!appWait2Feat) {
        ensureExt(VK_KHR_PRESENT_WAIT_2_EXTENSION_NAME);
        injectWait2_.presentWait2 = VK_TRUE;
        prependFeature(injectWait2_);
    }
    if (!appTimingFeat) {
        ensureExt(VK_EXT_PRESENT_TIMING_EXTENSION_NAME);
        injectTiming_.presentTiming = VK_TRUE;
        injectTiming_.presentAtAbsoluteTime = VK_TRUE;
        prependFeature(injectTiming_);
    }

    const auto* appHqrFeat = findPNext<VkPhysicalDeviceHostQueryResetFeatures>(
        origCi->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES);
    hostQueryResetEnabled = ensureCoreFeature(
        getFeat2, phys, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES, appVk12Feat,
        &VkPhysicalDeviceVulkan12Features::hostQueryReset, appHqrFeat,
        &VkPhysicalDeviceHostQueryResetFeatures::hostQueryReset, injectHostQueryReset_);
    pacerEligible = true;
}

void DeviceCreatePatch::patchHud(LayerInstance& li, VkPhysicalDevice phys,
                                 PFN_vkGetPhysicalDeviceFeatures2 getFeat2,
                                 const VkDeviceCreateInfo* origCi,
                                 const VkPhysicalDeviceVulkan13Features* appVk13Feat,
                                 const VkPhysicalDeviceVulkan14Features* appVk14Feat,
                                 HicSource hicSource) {
    const auto* appDynRenderFeat = findPNext<VkPhysicalDeviceDynamicRenderingFeatures>(
        origCi->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES);
    dynamicRenderingEnabled = ensureCoreFeature(
        getFeat2, phys, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES, appVk13Feat,
        &VkPhysicalDeviceVulkan13Features::dynamicRendering, appDynRenderFeat,
        &VkPhysicalDeviceDynamicRenderingFeatures::dynamicRendering, injectDynRender_);

    if (appVk14Feat) {
        const bool needHic = (appVk14Feat->hostImageCopy != VK_TRUE);
        const bool needPush = (appVk14Feat->pushDescriptor != VK_TRUE);
        VkPhysicalDeviceVulkan14Features q14{};
        if (needHic || needPush) {
            q14 = queryPhysicalDeviceFeature<VkPhysicalDeviceVulkan14Features>(
                getFeat2, phys, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES);
        }
        const bool canHic = !needHic || (q14.hostImageCopy == VK_TRUE);
        const bool canPush = !needPush || (q14.pushDescriptor == VK_TRUE);
        if (canHic && canPush) {
            if (needHic || needPush) {
                auto* copy14 = clonePNextUpTo(appVk14Feat);
                if (copy14) {
                    copy14->hostImageCopy = VK_TRUE;
                    copy14->pushDescriptor = VK_TRUE;
                    hostImageCopyEnabled = true;
                    pushDescriptorEnabled = true;
                }
            } else {
                hostImageCopyEnabled = true;
                pushDescriptorEnabled = true;
            }
        }
    } else if (hicSource != HicSource::Unavailable &&
               hasAppOrDeviceExt(li, phys, origCi, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) {
        const auto* appHicFeat = findPNext<VkPhysicalDeviceHostImageCopyFeatures>(
            origCi->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES);
        hostImageCopyEnabled = ensureSingleFeature(
            getFeat2, phys, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES, appHicFeat,
            &VkPhysicalDeviceHostImageCopyFeatures::hostImageCopy, injectHostImageCopy_);
        if (hostImageCopyEnabled) {
            if (hicSource == HicSource::Extension) ensureExt(VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME);
            ensureExt(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
            pushDescriptorEnabled = true;
        }
    }

    hudEligible = dynamicRenderingEnabled && hostImageCopyEnabled && pushDescriptorEnabled;
}

const VkDeviceCreateInfo* DeviceCreatePatch::prepare(LayerInstance& li, VkPhysicalDevice phys,
                                                     uint32_t physApiVersion,
                                                     const VkDeviceCreateInfo* origCi,
                                                     const Config& devCfg, bool hasSwapchainExt) {
    modifiedCi_ = *origCi;
    basePNext_ = origCi->pNext;
    clonedTailOrig_ = static_cast<const VkBaseInStructure*>(origCi->pNext);
    lastClonedNode_ = nullptr;
    pnextStorage_.clear();
    clonedByOrig_.clear();
    prepended_.clear();
    injectId2_.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR;
    injectWait2_.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_2_FEATURES_KHR;
    injectTiming_.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT;
    injectTimeline_.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
    injectHostQueryReset_.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES;
    injectSync2_.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
    injectDynRender_.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
    injectHostImageCopy_.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES;
    injectPageable_.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT;

    exts_.init(extSpan(origCi->ppEnabledExtensionNames, origCi->enabledExtensionCount), 8);

    const auto* appVk12Feat = findPNext<VkPhysicalDeviceVulkan12Features>(
        origCi->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
    const auto* appVk13Feat = findPNext<VkPhysicalDeviceVulkan13Features>(
        origCi->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
    const auto* appVk14Feat = findPNext<VkPhysicalDeviceVulkan14Features>(
        origCi->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES);
    const auto* appTlFeat = findPNext<VkPhysicalDeviceTimelineSemaphoreFeatures>(
        origCi->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES);
    const auto* appSync2Feat = findPNext<VkPhysicalDeviceSynchronization2Features>(
        origCi->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES);
    const PFN_vkGetPhysicalDeviceFeatures2 getFeat2 = li.drv.GetPhysicalDeviceFeatures2;

    const bool api13 = li.apiVersion >= VK_API_VERSION_1_3 && physApiVersion >= VK_API_VERSION_1_3;
    const bool api14 = li.apiVersion >= VK_API_VERSION_1_4 && physApiVersion >= VK_API_VERSION_1_4;
    const bool hudBaseOk = api13 && devCfg.hud.enabled && hasSwapchainExt;
    const bool hasHicExt =
        hudBaseOk && hasAppOrDeviceExt(li, phys, origCi, VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME);
    const HicSource hicSource =
        hasHicExt ? HicSource::Extension : (api14 ? HicSource::Core14 : HicSource::Unavailable);
    hicLayoutSupported =
        hudBaseOk && hicSource != HicSource::Unavailable && physSupportsHudHostImageCopy(li, phys);
    const bool wantHud = hicLayoutSupported;
    const bool wantPacer = devCfg.pacer.enabled && hasSwapchainExt && pacerPhysSupported(li, phys);

    // Shared core Vulkan 1.2 timelineSemaphore (SafetyClock + HUD).
    if (devCfg.sparse.enabled || wantHud) {
        timelineEnabled = ensureCoreFeature(
            getFeat2, phys, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
            appVk12Feat, &VkPhysicalDeviceVulkan12Features::timelineSemaphore, appTlFeat,
            &VkPhysicalDeviceTimelineSemaphoreFeatures::timelineSemaphore, injectTimeline_);
    }

    if (devCfg.sparse.enabled) patchPageableMemory(li, phys, getFeat2, origCi);

    // Shared core Vulkan 1.3 synchronization2 (frame pacer + HUD).
    if (wantPacer || wantHud) {
        sync2Enabled = ensureCoreFeature(
            getFeat2, phys, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
            appVk13Feat, &VkPhysicalDeviceVulkan13Features::synchronization2, appSync2Feat,
            &VkPhysicalDeviceSynchronization2Features::synchronization2, injectSync2_);
    }

    if (wantPacer) patchPacer(getFeat2, phys, origCi, appVk12Feat);
    if (wantHud && timelineEnabled && sync2Enabled && getFeat2)
        patchHud(li, phys, getFeat2, origCi, appVk13Feat, appVk14Feat, hicSource);

    if (!modified_) return origCi;
    const void* head = basePNext_;
    for (VkBaseOutStructure* node : prepended_ | std::views::reverse) {
        node->pNext =
            const_cast<VkBaseOutStructure*>(reinterpret_cast<const VkBaseOutStructure*>(head));
        head = node;
    }
    modifiedCi_.pNext = head;
    exts_.applyTo(modifiedCi_);
    return &modifiedCi_;
}

} // namespace vktuning
