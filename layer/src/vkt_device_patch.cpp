// vkt_device_patch.cpp -- VkDeviceCreateInfo extension and feature negotiation.
#include "vkt_device_patch.h"

#include <algorithm>

#include "vkt_config.h"
#include "vkt_instance.h"
#include "vkt_swapchain.h"
#include "vkt_util.h"

namespace vktuning {

namespace {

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

DeviceCreatePatch::~DeviceCreatePatch() {
    for (const PatchedBool& p : patchedBools_)
        *p.ptr = p.orig;
}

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

bool DeviceCreatePatch::enableOnAppStruct(const VkBool32* field, bool supported) {
    if (*field == VK_TRUE) return true;
    if (!supported) return false;
    auto* mut = const_cast<VkBool32*>(field);
    patchedBools_.push_back({mut, *mut});
    *mut = VK_TRUE;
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
        return enableOnAppStruct(&(appStruct->*member), q.*member == VK_TRUE);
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
        return enableOnAppStruct(&(aggStruct->*aggMember), q.*member == VK_TRUE);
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
            hostImageCopyEnabled = enableOnAppStruct(&appVk14Feat->hostImageCopy, true);
            pushDescriptorEnabled = enableOnAppStruct(&appVk14Feat->pushDescriptor, true);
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
    exts_.applyTo(modifiedCi_);
    return &modifiedCi_;
}

} // namespace vktuning
