// vkt_device_patch.h -- VkDeviceCreateInfo extension and feature negotiation via owned pNext clone.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>
#include <vulkan/vulkan.h>

#include "vkt_hook.h"

namespace vktuning {

struct Config;
struct LayerInstance;

class DeviceCreatePatch {
public:
    bool pacerEligible = false;
    bool hudEligible = false;
    bool hicLayoutSupported = false;
    bool timelineEnabled = false;
    bool hostQueryResetEnabled = false;
    bool sync2Enabled = false;
    bool dynamicRenderingEnabled = false;
    bool hostImageCopyEnabled = false;
    bool pushDescriptorEnabled = false;
    bool pageableMemoryEnabled = false;

    DeviceCreatePatch() = default;
    DeviceCreatePatch(const DeviceCreatePatch&) = delete;
    DeviceCreatePatch& operator=(const DeviceCreatePatch&) = delete;
    ~DeviceCreatePatch() = default;

    [[nodiscard]] const VkDeviceCreateInfo* prepare(LayerInstance& li, VkPhysicalDevice phys,
                                                    uint32_t physApiVersion,
                                                    const VkDeviceCreateInfo* origCi,
                                                    const Config& devCfg, bool hasSwapchainExt);

private:
    void ensureExt(const char* extName);
    bool hasDeviceExt(LayerInstance& li, VkPhysicalDevice phys, const char* name);
    bool hasAppOrDeviceExt(LayerInstance& li, VkPhysicalDevice phys,
                           const VkDeviceCreateInfo* origCi, const char* name);

    [[nodiscard]] void* clonePNextUpToRaw(const void* origNode, size_t targetSize);

    template <VkStruct NodeT> [[nodiscard]] NodeT* clonePNextUpTo(const NodeT* origNode) {
        return static_cast<NodeT*>(clonePNextUpToRaw(origNode, sizeof(NodeT)));
    }

    template <VkStruct NodeT>
    bool enableOnAppStruct(const NodeT* appStruct, VkBool32 NodeT::* member, bool supported);

    template <VkStruct FeatT> void prependFeature(FeatT& feat) {
        prepended_.push_back(reinterpret_cast<VkBaseOutStructure*>(&feat));
        modified_ = true;
    }

    template <VkStruct QueryT>
    bool ensureSingleFeature(PFN_vkGetPhysicalDeviceFeatures2 getFeat2, VkPhysicalDevice phys,
                             VkStructureType sType, const QueryT* appStruct,
                             VkBool32 QueryT::* member, QueryT& injectStorage);

    template <VkStruct QueryT, VkStruct AggStructT>
    bool ensureCoreFeature(PFN_vkGetPhysicalDeviceFeatures2 getFeat2, VkPhysicalDevice phys,
                           VkStructureType sType, const AggStructT* aggStruct,
                           VkBool32 AggStructT::* aggMember, const QueryT* indStruct,
                           VkBool32 QueryT::* member, QueryT& injectStorage);

    void patchPageableMemory(LayerInstance& li, VkPhysicalDevice phys,
                             PFN_vkGetPhysicalDeviceFeatures2 getFeat2,
                             const VkDeviceCreateInfo* origCi);
    void patchPacer(PFN_vkGetPhysicalDeviceFeatures2 getFeat2, VkPhysicalDevice phys,
                    const VkDeviceCreateInfo* origCi,
                    const VkPhysicalDeviceVulkan12Features* appVk12Feat);
    enum class HicSource : uint8_t { Unavailable, Core14, Extension };

    void patchHud(LayerInstance& li, VkPhysicalDevice phys,
                  PFN_vkGetPhysicalDeviceFeatures2 getFeat2, const VkDeviceCreateInfo* origCi,
                  const VkPhysicalDeviceVulkan13Features* appVk13Feat,
                  const VkPhysicalDeviceVulkan14Features* appVk14Feat, HicSource hicSource);

    VkDeviceCreateInfo modifiedCi_{};
    ExtListBuilder exts_;
    std::vector<VkExtensionProperties> availExts_;
    bool availExtsLoaded_ = false;
    bool modified_ = false;

    const void* basePNext_ = nullptr;
    const VkBaseInStructure* clonedTailOrig_ = nullptr;
    VkBaseOutStructure* lastClonedNode_ = nullptr;
    std::vector<std::unique_ptr<std::max_align_t[]>> pnextStorage_;
    std::unordered_map<const void*, void*> clonedByOrig_;
    std::vector<VkBaseOutStructure*> prepended_;

    VkPhysicalDevicePresentId2FeaturesKHR injectId2_{};
    VkPhysicalDevicePresentWait2FeaturesKHR injectWait2_{};
    VkPhysicalDevicePresentTimingFeaturesEXT injectTiming_{};
    VkPhysicalDeviceTimelineSemaphoreFeatures injectTimeline_{};
    VkPhysicalDeviceHostQueryResetFeatures injectHostQueryReset_{};
    VkPhysicalDeviceSynchronization2Features injectSync2_{};
    VkPhysicalDeviceDynamicRenderingFeatures injectDynRender_{};
    VkPhysicalDeviceHostImageCopyFeatures injectHostImageCopy_{};
    VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT injectPageable_{};
};

} // namespace vktuning
