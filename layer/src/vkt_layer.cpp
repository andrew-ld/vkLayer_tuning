// vkt_layer.cpp -- loader entry points, Vulkan hooks, and dispatch tables.
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <ranges>
#include <vector>

#include "vkt_clock.h"
#include "vkt_device.h"
#include "vkt_device_patch.h"
#include "vkt_hook.h"
#include "vkt_instance.h"
#include "vkt_queue.h"
#include "vkt_swapchain.h"
#include "vkt_util.h"

namespace {

using namespace vktuning;

// -------------------------------------------------- device & instance setup helpers

[[nodiscard]] bool hasInstancePacerSupport(const InstanceDriverFns& drv, bool hasSurfaceAndCaps2) {
    return hasSurfaceAndCaps2 && drv.GetPhysicalDeviceProperties != nullptr &&
           drv.GetPhysicalDeviceFeatures2 != nullptr &&
           drv.EnumerateDeviceExtensionProperties != nullptr &&
           drv.GetPhysicalDeviceSurfacePresentModesKHR != nullptr &&
           drv.GetPhysicalDeviceSurfaceCapabilities2KHR != nullptr &&
           drv.GetPhysicalDeviceCalibrateableTimeDomainsKHR != nullptr;
}

struct PhysDeviceInfo {
    uint32_t apiVersion = VK_API_VERSION_1_0;
    PacerDeviceCaps pacerCaps{};
    VkDeviceSize nonCoherentAtomSize = 0;
};

[[nodiscard]] PhysDeviceInfo queryPhysDeviceInfo(LayerInstance& li, VkPhysicalDevice phys) {
    PhysDeviceInfo info{};
    if (!li.drv.GetPhysicalDeviceProperties) return info;

    VkPhysicalDeviceProperties props{};
    li.drv.GetPhysicalDeviceProperties(phys, &props);
    info.apiVersion = props.apiVersion;
    if (props.limits.timestampPeriod > 0.0f)
        info.pacerCaps.timestampPeriod = static_cast<double>(props.limits.timestampPeriod);
    info.nonCoherentAtomSize = props.limits.nonCoherentAtomSize;

    if (!li.drv.GetPhysicalDeviceProperties2 || !li.drv.EnumerateDeviceExtensionProperties)
        return info;
    const auto exts =
        vkEnumerate<VkExtensionProperties>([&](uint32_t* n, VkExtensionProperties* p) {
            return li.drv.EnumerateDeviceExtensionProperties(phys, nullptr, n, p);
        });
    if (!exts || !hasExtProp(*exts, VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME)) return info;

    VkPhysicalDeviceDrmPropertiesEXT drm{};
    drm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &drm;
    li.drv.GetPhysicalDeviceProperties2(phys, &props2);
    if (drm.hasPrimary == VK_TRUE)
        info.pacerCaps.drmNode = DrmNode{static_cast<uint32_t>(drm.primaryMajor),
                                         static_cast<uint32_t>(drm.primaryMinor)};
    return info;
}

struct QueueFamilyInfo {
    std::vector<QueueKind> kinds;
    std::vector<VkQueueFlags> flags;
    std::vector<bool> canTimestamp;
    uint32_t timestampBits = 64;
};

[[nodiscard]] QueueFamilyInfo queryQueueFamilyKinds(LayerInstance& li, VkPhysicalDevice phys) {
    QueueFamilyInfo info{};
    if (!li.nextGIPA || phys == VK_NULL_HANDLE) return info;

    auto getProps = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
        li.nextGIPA(li.instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
    if (!getProps) return info;

    uint32_t count = 0;
    getProps(phys, &count, nullptr);
    if (count == 0) return info;

    std::vector<VkQueueFamilyProperties> props(count);
    getProps(phys, &count, props.data());
    info.kinds.resize(count, QueueKind::Unknown);
    info.flags.assign(count, 0);
    info.canTimestamp.assign(count, false);

    constexpr VkQueueFlags kSubmitMask =
        vkFlags(VK_QUEUE_GRAPHICS_BIT, VK_QUEUE_COMPUTE_BIT, VK_QUEUE_TRANSFER_BIT,
                VK_QUEUE_VIDEO_DECODE_BIT_KHR, VK_QUEUE_VIDEO_ENCODE_BIT_KHR);
    constexpr VkQueueFlags kGpuBusyMask = vkFlags(VK_QUEUE_GRAPHICS_BIT, VK_QUEUE_COMPUTE_BIT);
    uint32_t tsBits = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const VkQueueFlags f = props[i].queueFlags;
        info.flags[i] = f;
        if (f & kSubmitMask)
            info.kinds[i] = QueueKind::Submit;
        else if (f & VK_QUEUE_SPARSE_BINDING_BIT)
            info.kinds[i] = QueueKind::SparseOnly;
        if ((f & VK_QUEUE_GRAPHICS_BIT) && props[i].timestampValidBits > tsBits)
            tsBits = props[i].timestampValidBits;
        if ((f & kGpuBusyMask) && props[i].timestampValidBits == 64) info.canTimestamp[i] = true;
    }
    if (tsBits > 0) info.timestampBits = tsBits;
    return info;
}

QueueKind familyKind(const DeviceState& ds, uint32_t family) {
    if (family >= ds.queueFamilyKinds.size()) return QueueKind::Unknown;
    return ds.queueFamilyKinds[family];
}

void queryDeviceMemoryMasks(const LayerInstance& li, VkPhysicalDevice phys, DeviceInit& out) {
    if (!li.drv.GetPhysicalDeviceMemoryProperties) return;
    VkPhysicalDeviceMemoryProperties memProps{};
    li.drv.GetPhysicalDeviceMemoryProperties(phys, &memProps);
    uint32_t localMask = 0;
    uint32_t hostVisMask = 0;
    uint32_t lazyMask = 0;
    const uint32_t count = std::min<uint32_t>(memProps.memoryTypeCount, VK_MAX_MEMORY_TYPES);
    for (uint32_t i = 0; i < count; ++i) {
        const VkMemoryPropertyFlags pf = memProps.memoryTypes[i].propertyFlags;
        const uint32_t bit = 1u << i;
        if ((pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) localMask |= bit;
        if ((pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0) hostVisMask |= bit;
        if ((pf & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) != 0) lazyMask |= bit;
    }
    out.deviceLocalTypeMask = localMask;
    out.hostVisibleTypeMask = hostVisMask;
    out.lazilyAllocatedTypeMask = lazyMask;
}

void registerCreatedQueues(const VkDeviceCreateInfo& ci, VkDevice device, DeviceState& ds,
                           const DriverFns& fns) {
    if (!ci.pQueueCreateInfos) return;
    // Protected queues must be retrieved via vkGetDeviceQueue2 (VUID-01841).
    for (uint32_t f = 0; f < ci.queueCreateInfoCount; ++f) {
        const VkDeviceQueueCreateInfo& qci = ci.pQueueCreateInfos[f];
        const QueueKind kind = familyKind(ds, qci.queueFamilyIndex);
        for (uint32_t i = 0; i < qci.queueCount; ++i) {
            VkQueue q = VK_NULL_HANDLE;
            if (qci.flags != 0) {
                if (!fns.GetDeviceQueue2) continue;
                VkDeviceQueueInfo2 qi2{};
                qi2.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2;
                qi2.flags = qci.flags;
                qi2.queueFamilyIndex = qci.queueFamilyIndex;
                qi2.queueIndex = i;
                fns.GetDeviceQueue2(device, &qi2, &q);
            } else if (fns.GetDeviceQueue) {
                fns.GetDeviceQueue(device, qci.queueFamilyIndex, i, &q);
            }
            if (q != VK_NULL_HANDLE) registerQueue(q, ds, qci.queueFamilyIndex, kind);
        }
    }
}

bool hasPacerAndTsDriverFns(const DriverFns& fns) {
    return fns.CreateSwapchainKHR && fns.DestroySwapchainKHR && fns.QueuePresentKHR &&
           fns.WaitForPresent2KHR && fns.SetSwapchainPresentTimingQueueSizeEXT &&
           fns.GetSwapchainTimingPropertiesEXT && fns.GetSwapchainTimeDomainPropertiesEXT &&
           fns.GetPastPresentationTimingEXT && fns.GetCalibratedTimestampsKHR &&
           fns.CreateCommandPool && fns.DestroyCommandPool && fns.AllocateCommandBuffers &&
           fns.BeginCommandBuffer && fns.EndCommandBuffer && fns.CmdWriteTimestamp2 &&
           fns.CreateQueryPool && fns.DestroyQueryPool && fns.ResetQueryPool &&
           fns.GetQueryPoolResults;
}

void resolveDeviceFeatureConfig(Config& devCfg, const LayerInstance& li, bool hasSwapchainExt,
                                uint32_t physApiVersion, const DeviceCreatePatch& patch,
                                const DriverFns& fns, const QueueFamilyInfo& qfInfo,
                                PacerDeviceCaps& pacerCaps) {
    if (devCfg.pacer.enabled) {
        const bool hasTsQueue =
            std::ranges::any_of(qfInfo.canTimestamp, [](bool ok) { return ok; });
        if (patch.pacerEligible && patch.hostQueryResetEnabled && patch.sync2Enabled &&
            hasPacerAndTsDriverFns(fns) && hasTsQueue && pacerCaps.timestampBits == 64) {
            pacerCaps.supported = true;
        } else {
            devCfg.pacer.enabled = false;
            pacerCaps.supported = false;
            if (hasSwapchainExt) {
                logMsg(devCfg, "frame pacer skipped: hardware or driver lacks required Vulkan 1.3 "
                               "presentation / 64-bit timestamp features");
            }
        }
    }

    if (devCfg.hud.enabled && hasSwapchainExt && !patch.hudEligible) {
        devCfg.hud.enabled = false;
        logMsg(devCfg,
               "hud skipped: requires Vulkan 1.3 + VK_EXT_host_image_copy + VK_KHR_push_descriptor "
               "(instApi={}.{} physApi={}.{} hicLayout={} tl={} sync2={} dynRender={} hic={} "
               "pushDesc={})",
               VK_API_VERSION_MAJOR(li.apiVersion), VK_API_VERSION_MINOR(li.apiVersion),
               VK_API_VERSION_MAJOR(physApiVersion), VK_API_VERSION_MINOR(physApiVersion),
               patch.hicLayoutSupported ? 1 : 0, patch.timelineEnabled ? 1 : 0,
               patch.sync2Enabled ? 1 : 0, patch.dynamicRenderingEnabled ? 1 : 0,
               patch.hostImageCopyEnabled ? 1 : 0, patch.pushDescriptorEnabled ? 1 : 0);
    }
}

// -------------------------------------------------- instance & physical hooks

VKT_VK_HOOK(VkResult)
hCreateInstance(const VkInstanceCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator,
                VkInstance* pInstance) {
    if (!pInstance) return VK_ERROR_INITIALIZATION_FAILED;
    const auto links = advanceInstanceLayerChain(pCreateInfo);
    if (!links) return VK_ERROR_INITIALIZATION_FAILED;
    const PFN_vkGetInstanceProcAddr nextGIPA = links->nextGIPA;
    const PFN_GetPhysicalDeviceProcAddr nextPDPA = links->nextPDPA;

    auto nextCreate = reinterpret_cast<PFN_vkCreateInstance>(nextGIPA(nullptr, "vkCreateInstance"));
    if (!nextCreate) return VK_ERROR_INITIALIZATION_FAILED;

    const Config instCfg = Config::fromEnv();
    const auto instExtList =
        extSpan(pCreateInfo->ppEnabledExtensionNames, pCreateInfo->enabledExtensionCount);
    const bool hasSurface = hasExtName(instExtList, VK_KHR_SURFACE_EXTENSION_NAME);
    bool hasSurfaceCaps2 =
        hasExtName(instExtList, VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);

    VkInstanceCreateInfo modifiedCi = *pCreateInfo;
    // cppcheck-suppress variableScope
    ExtListBuilder instExts;
    const VkInstanceCreateInfo* createCi = pCreateInfo;
    if (instCfg.pacer.enabled && hasSurface && !hasSurfaceCaps2 &&
        instanceSupportsExt(nextGIPA, VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME)) {
        instExts.init(instExtList, 1);
        instExts.ensure(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
        instExts.applyTo(modifiedCi);
        hasSurfaceCaps2 = true;
        createCi = &modifiedCi;
    }

    const VkResult r = nextCreate(createCi, pAllocator, pInstance);
    if (r != VK_SUCCESS) return r;

    LayerInstanceInit instInit{};
    instInit.instance = *pInstance;
    instInit.nextGIPA = nextGIPA;
    instInit.nextPDPA = nextPDPA;
    instInit.cfg = instCfg;
    instInit.apiVersion =
        (pCreateInfo->pApplicationInfo && pCreateInfo->pApplicationInfo->apiVersion > 0)
            ? pCreateInfo->pApplicationInfo->apiVersion
            : VK_API_VERSION_1_0;
    instInit.drv = loadInstanceDriverFns(nextGIPA, *pInstance);
    instInit.pacerSupported = instInit.cfg.pacer.enabled &&
                              hasInstancePacerSupport(instInit.drv, hasSurface && hasSurfaceCaps2);
    linkInstance(std::make_unique<LayerInstance>(std::move(instInit)));
    return r;
}

VKT_VK_HOOK(VkResult)
hGetPhysicalDeviceSurfacePresentModesKHR(VkPhysicalDevice physicalDevice, VkSurfaceKHR surface,
                                         uint32_t* pPresentModeCount,
                                         VkPresentModeKHR* pPresentModes) {
    LayerInstance* li = instanceOfPhysicalDevice(physicalDevice);
    if (!li || !li->drv.GetPhysicalDeviceSurfacePresentModesKHR)
        return VK_ERROR_INITIALIZATION_FAILED;

    if (!pacerSurfaceSupported(*li, physicalDevice, surface))
        return li->drv.GetPhysicalDeviceSurfacePresentModesKHR(physicalDevice, surface,
                                                               pPresentModeCount, pPresentModes);

    uint32_t drvCount = 0;
    const VkResult vr = li->drv.GetPhysicalDeviceSurfacePresentModesKHR(physicalDevice, surface,
                                                                        &drvCount, nullptr);
    if (vr < 0) return vr;
    if (!pPresentModeCount) return VK_SUCCESS;
    if (!pPresentModes) {
        *pPresentModeCount = 1;
        return VK_SUCCESS;
    }
    if (*pPresentModeCount == 0) return VK_INCOMPLETE;
    *pPresentModeCount = 1;
    pPresentModes[0] = VK_PRESENT_MODE_FIFO_KHR;
    return VK_SUCCESS;
}

VKT_VK_HOOK(VkResult)
hGetPhysicalDeviceSurfaceCapabilities2KHR(VkPhysicalDevice physicalDevice,
                                          const VkPhysicalDeviceSurfaceInfo2KHR* pSurfaceInfo,
                                          VkSurfaceCapabilities2KHR* pSurfaceCapabilities) {
    LayerInstance* li = instanceOfPhysicalDevice(physicalDevice);
    if (!li || !li->drv.GetPhysicalDeviceSurfaceCapabilities2KHR)
        return VK_ERROR_INITIALIZATION_FAILED;

    const VkResult vr = li->drv.GetPhysicalDeviceSurfaceCapabilities2KHR(
        physicalDevice, pSurfaceInfo, pSurfaceCapabilities);
    if (vr >= 0 && pSurfaceInfo && pSurfaceCapabilities && li->cfg.pacer.enabled) {
        for (auto* p = static_cast<VkBaseOutStructure*>(pSurfaceCapabilities->pNext); p;
             p = p->pNext) {
            if (p->sType != VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_COMPATIBILITY_KHR) continue;
            if (!pacerSurfaceSupported(*li, physicalDevice, pSurfaceInfo->surface)) break;
            auto* compat = reinterpret_cast<VkSurfacePresentModeCompatibilityKHR*>(p);
            if (!compat->pPresentModes) {
                compat->presentModeCount = 1;
            } else if (compat->presentModeCount >= 1) {
                compat->presentModeCount = 1;
                compat->pPresentModes[0] = VK_PRESENT_MODE_FIFO_KHR;
            }
        }
    }
    return vr;
}

VKT_VK_HOOK(VkResult)
hCreateWaylandSurfaceKHR(VkInstance instance, const VkWaylandSurfaceCreateInfoKHR* pCreateInfo,
                         const VkAllocationCallbacks* pAllocator, VkSurfaceKHR* pSurface) {
    LayerInstance* li = findInstance(instance);
    if (!li || !li->drv.CreateWaylandSurfaceKHR) return VK_ERROR_INITIALIZATION_FAILED;
    const VkResult r = li->drv.CreateWaylandSurfaceKHR(instance, pCreateInfo, pAllocator, pSurface);
    if (r == VK_SUCCESS && pCreateInfo && pSurface && *pSurface != VK_NULL_HANDLE &&
        li->cfg.hud.enabled) {
        li->hudInput.onWaylandSurfaceCreated(*pSurface, pCreateInfo->display);
    }
    return r;
}

VKT_VK_HOOK(void)
hDestroySurfaceKHR(VkInstance instance, VkSurfaceKHR surface,
                   const VkAllocationCallbacks* pAllocator) {
    LayerInstance* li = findInstance(instance);
    if (!li) return;
    if (li->cfg.hud.enabled) li->hudInput.onSurfaceDestroyed(surface);
    if (li->drv.DestroySurfaceKHR) li->drv.DestroySurfaceKHR(instance, surface, pAllocator);
}

VKT_VK_HOOK(void)
hDestroyInstance(VkInstance instance, const VkAllocationCallbacks* pAllocator) {
    std::unique_ptr<LayerInstance> owner = unlinkInstance(instance);
    if (!owner) return;
    PFN_vkGetInstanceProcAddr gipa = owner->nextGIPA;
    auto destroy = reinterpret_cast<PFN_vkDestroyInstance>(gipa(instance, "vkDestroyInstance"));
    // Clean up queue slots for any devices the application left undestroyed.
    for (const DevicePtr& d : *owner->devices.lock())
        releaseQueues(*d);
    owner.reset();
    if (destroy) destroy(instance, pAllocator);
}

// -------------------------------------------------- device & queue lifecycle

VKT_VK_HOOK(VkResult)
hCreateDevice(VkPhysicalDevice physicalDevice, const VkDeviceCreateInfo* pCreateInfo,
              const VkAllocationCallbacks* pAllocator, VkDevice* pDevice) {
    if (!pDevice) return VK_ERROR_INITIALIZATION_FAILED;
    const auto links = advanceDeviceLayerChain(pCreateInfo);
    if (!links) return VK_ERROR_INITIALIZATION_FAILED;
    const PFN_vkGetInstanceProcAddr nextGIPA = links->nextGIPA;
    const PFN_vkGetDeviceProcAddr nextGDPA = links->nextGDPA;

    LayerInstance* li = instanceOfPhysicalDevice(physicalDevice);
    if (!li) return VK_ERROR_INITIALIZATION_FAILED;

    auto nextCreate =
        reinterpret_cast<PFN_vkCreateDevice>(nextGIPA(li->instance, "vkCreateDevice"));
    if (!nextCreate) return VK_ERROR_INITIALIZATION_FAILED;

    Config devCfg = Config::fromEnv();
    if (!devCfg.anyEnabled()) {
        const VkResult r = nextCreate(physicalDevice, pCreateInfo, pAllocator, pDevice);
        if (r != VK_SUCCESS) return r;
        const DriverFns fns = loadDriverFns(nextGDPA, *pDevice);
        DeviceInit init{};
        init.instance = li->instance;
        init.phys = physicalDevice;
        init.device = *pDevice;
        init.cfg = std::move(devCfg);
        init.drv = fns;
        init.nextGDPA = nextGDPA;
        DevicePtr ds = deviceCreate(std::move(init), pCreateInfo);
        DeviceState& devRef = *ds;
        addDevice(*li, std::move(ds));
        registerCreatedQueues(*pCreateInfo, *pDevice, devRef, fns);
        return r;
    }

    PhysDeviceInfo physInfo = queryPhysDeviceInfo(*li, physicalDevice);

    const bool hasSwapchainExt = hasExtName(
        extSpan(pCreateInfo->ppEnabledExtensionNames, pCreateInfo->enabledExtensionCount),
        VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    DeviceCreatePatch createPatch;
    const VkDeviceCreateInfo* createCi = createPatch.prepare(
        *li, physicalDevice, physInfo.apiVersion, pCreateInfo, devCfg, hasSwapchainExt);

    const VkResult r = nextCreate(physicalDevice, createCi, pAllocator, pDevice);
    if (r != VK_SUCCESS) return r;

    const DriverFns fns = loadDriverFns(nextGDPA, *pDevice);
    QueueFamilyInfo qfInfo = queryQueueFamilyKinds(*li, physicalDevice);
    physInfo.pacerCaps.timestampBits = qfInfo.timestampBits;
    resolveDeviceFeatureConfig(devCfg, *li, hasSwapchainExt, physInfo.apiVersion, createPatch, fns,
                               qfInfo, physInfo.pacerCaps);

    const auto* appZeroInit = findPNext<VkPhysicalDeviceZeroInitializeDeviceMemoryFeaturesEXT>(
        pCreateInfo->pNext,
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_DEVICE_MEMORY_FEATURES_EXT);

    DeviceInit init{};
    init.instance = li->instance;
    init.phys = physicalDevice;
    init.device = *pDevice;
    init.cfg = std::move(devCfg);
    init.drv = fns;
    init.nextGDPA = nextGDPA;
    init.setDeviceLoaderData = findSetDeviceLoaderData(pCreateInfo);
    init.nonCoherentAtomSize = physInfo.nonCoherentAtomSize;
    queryDeviceMemoryMasks(*li, physicalDevice, init);
    init.zeroInitControlEnabled =
        appZeroInit != nullptr && appZeroInit->zeroInitializeDeviceMemory == VK_TRUE;
    init.pageableMemoryEnabled =
        createPatch.pageableMemoryEnabled && fns.SetDeviceMemoryPriorityEXT != nullptr;
    init.queueFamilyKinds = std::move(qfInfo.kinds);
    init.queueFamilyFlags = std::move(qfInfo.flags);
    init.queueFamilyCanTimestamp = std::move(qfInfo.canTimestamp);
    init.pacerCaps = physInfo.pacerCaps;

    DevicePtr ds = deviceCreate(std::move(init), pCreateInfo);
    if (ds->cfg.hud.enabled && hasSwapchainExt) hudDeviceInit(*ds, *li);

    DeviceState& devRef = *ds;
    addDevice(*li, std::move(ds));
    registerCreatedQueues(*pCreateInfo, *pDevice, devRef, fns);
    return r;
}

VKT_VK_HOOK(void) hDestroyDevice(VkDevice device, const VkAllocationCallbacks* pAllocator) {
    DevicePtr owned = takeDevice(device);
    if (!owned) return;
    PFN_vkDestroyDevice destroy = owned->drv.DestroyDevice;
    releaseQueues(*owned);
    owned.reset(); // layer objects go before the device does
    if (destroy) destroy(device, pAllocator);
}

VKT_VK_HOOK(void)
hGetDeviceQueue(VkDevice device, uint32_t queueFamilyIndex, uint32_t queueIndex, VkQueue* pQueue) {
    DeviceState* ds = findDevice(device);
    if (!ds || !ds->drv.GetDeviceQueue || !pQueue) return;
    ds->drv.GetDeviceQueue(device, queueFamilyIndex, queueIndex, pQueue);
    if (*pQueue != VK_NULL_HANDLE)
        registerQueue(*pQueue, *ds, queueFamilyIndex, familyKind(*ds, queueFamilyIndex));
}

VKT_VK_HOOK(void)
hGetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2* pQueueInfo, VkQueue* pQueue) {
    DeviceState* ds = findDevice(device);
    if (!ds || !ds->drv.GetDeviceQueue2 || !pQueueInfo || !pQueue) return;
    ds->drv.GetDeviceQueue2(device, pQueueInfo, pQueue);
    if (*pQueue != VK_NULL_HANDLE)
        registerQueue(*pQueue, *ds, pQueueInfo->queueFamilyIndex,
                      familyKind(*ds, pQueueInfo->queueFamilyIndex));
}

// -------------------------------------------------- thin device hook wrappers

VKT_DEVICE_HOOK_RESULT(AllocateMemory,
                       (VkDevice device, const VkMemoryAllocateInfo* pAllocateInfo,
                        const VkAllocationCallbacks* pAllocator, VkDeviceMemory* pMemory),
                       (*ds, pAllocateInfo, pAllocator, pMemory))
VKT_DEVICE_HOOK_VOID(FreeMemory,
                     (VkDevice device, VkDeviceMemory memory,
                      const VkAllocationCallbacks* pAllocator),
                     (*ds, memory, pAllocator))
VKT_DEVICE_HOOK_RESULT_DRV(MapMemory,
                           (VkDevice device, VkDeviceMemory memory, VkDeviceSize offset,
                            VkDeviceSize size, VkMemoryMapFlags flags, void** ppData),
                           (*ds, memory, offset, size, flags, ppData))
VKT_DEVICE_HOOK_VOID_DRV(UnmapMemory, (VkDevice device, VkDeviceMemory memory), (*ds, memory))
VKT_DEVICE_HOOK_RESULT_TO(MapMemory2, dMapMemory2,
                          (VkDevice device, const VkMemoryMapInfo* pMemoryMapInfo, void** ppData),
                          (*ds, pMemoryMapInfo, ppData, ExtPreference::CoreFirst))
VKT_DEVICE_HOOK_RESULT_TO(UnmapMemory2, dUnmapMemory2,
                          (VkDevice device, const VkMemoryUnmapInfo* pMemoryUnmapInfo),
                          (*ds, pMemoryUnmapInfo, ExtPreference::CoreFirst))
VKT_DEVICE_HOOK_RESULT_TO(MapMemory2KHR, dMapMemory2,
                          (VkDevice device, const VkMemoryMapInfoKHR* pMemoryMapInfo,
                           void** ppData),
                          (*ds, pMemoryMapInfo, ppData, ExtPreference::ExtFirst))
VKT_DEVICE_HOOK_RESULT_TO(UnmapMemory2KHR, dUnmapMemory2,
                          (VkDevice device, const VkMemoryUnmapInfoKHR* pMemoryUnmapInfo),
                          (*ds, pMemoryUnmapInfo, ExtPreference::ExtFirst))
VKT_DEVICE_HOOK_VOID(SetDeviceMemoryPriorityEXT,
                     (VkDevice device, VkDeviceMemory memory, float priority),
                     (*ds, memory, priority))
VKT_DEVICE_HOOK_RESULT(CreateImage,
                       (VkDevice device, const VkImageCreateInfo* pCreateInfo,
                        const VkAllocationCallbacks* pAllocator, VkImage* pImage),
                       (*ds, pCreateInfo, pAllocator, pImage))
VKT_DEVICE_HOOK_VOID(DestroyImage,
                     (VkDevice device, VkImage image, const VkAllocationCallbacks* pAllocator),
                     (*ds, image, pAllocator))
VKT_DEVICE_HOOK_RESULT(CreateBuffer,
                       (VkDevice device, const VkBufferCreateInfo* pCreateInfo,
                        const VkAllocationCallbacks* pAllocator, VkBuffer* pBuffer),
                       (*ds, pCreateInfo, pAllocator, pBuffer))
VKT_DEVICE_HOOK_VOID(DestroyBuffer,
                     (VkDevice device, VkBuffer buffer, const VkAllocationCallbacks* pAllocator),
                     (*ds, buffer, pAllocator))
VKT_DEVICE_HOOK_RESULT_TO(CreateSwapchainKHR, dCreateSwapchainKHR,
                          (VkDevice device, const VkSwapchainCreateInfoKHR* pCreateInfo,
                           const VkAllocationCallbacks* pAllocator, VkSwapchainKHR* pSwapchain),
                          (*ds, findInstance(ds->instance), pCreateInfo, pAllocator, pSwapchain))
VKT_DEVICE_HOOK_VOID(DestroySwapchainKHR,
                     (VkDevice device, VkSwapchainKHR swapchain,
                      const VkAllocationCallbacks* pAllocator),
                     (*ds, swapchain, pAllocator))
VKT_DEVICE_HOOK_RESULT(WaitForPresent2KHR,
                       (VkDevice device, VkSwapchainKHR swapchain,
                        const VkPresentWait2InfoKHR* pPresentWait2Info),
                       (*ds, swapchain, pPresentWait2Info))
VKT_DEVICE_HOOK_RESULT(SetSwapchainPresentTimingQueueSizeEXT,
                       (VkDevice device, VkSwapchainKHR swapchain, uint32_t size),
                       (*ds, swapchain, size))
VKT_DEVICE_HOOK_RESULT(GetSwapchainTimingPropertiesEXT,
                       (VkDevice device, VkSwapchainKHR swapchain,
                        VkSwapchainTimingPropertiesEXT* pSwapchainTimingProperties,
                        uint64_t* pSwapchainTimingPropertiesCounter),
                       (*ds, swapchain, pSwapchainTimingProperties,
                        pSwapchainTimingPropertiesCounter))
VKT_DEVICE_HOOK_RESULT(GetPastPresentationTimingEXT,
                       (VkDevice device,
                        const VkPastPresentationTimingInfoEXT* pPastPresentationTimingInfo,
                        VkPastPresentationTimingPropertiesEXT* pPastPresentationTimingProperties),
                       (*ds, pPastPresentationTimingInfo, pPastPresentationTimingProperties))
VKT_DEVICE_HOOK_VOID(AntiLagUpdateAMD, (VkDevice device, const VkAntiLagDataAMD* pData),
                     (*ds, pData))
VKT_DEVICE_HOOK_RESULT(CreateFence,
                       (VkDevice device, const VkFenceCreateInfo* pCreateInfo,
                        const VkAllocationCallbacks* pAllocator, VkFence* pFence),
                       (*ds, pCreateInfo, pAllocator, pFence))
VKT_DEVICE_HOOK_VOID(DestroyFence,
                     (VkDevice device, VkFence fence, const VkAllocationCallbacks* pAllocator),
                     (*ds, fence, pAllocator))
VKT_DEVICE_HOOK_RESULT(ImportFenceFdKHR,
                       (VkDevice device, const VkImportFenceFdInfoKHR* pImportFenceFdInfo),
                       (*ds, pImportFenceFdInfo))

// -------------------------------------------------- queue & sync hooks

VKT_VK_HOOK(VkResult)
hQueueBindSparse(VkQueue queue, uint32_t bindInfoCount, const VkBindSparseInfo* pBindInfo,
                 VkFence fence) {
    const auto qi = findQueue(queue);
    if (!qi) return VK_ERROR_INITIALIZATION_FAILED;
    return dQueueBindSparse(*qi->ds, queue, qi->clockSlot, bindInfoCount, pBindInfo, fence);
}

VKT_VK_HOOK(VkResult)
hQueueSubmit(VkQueue queue, uint32_t submitCount, const VkSubmitInfo* pSubmits, VkFence fence) {
    const auto qi = findQueue(queue);
    if (!qi) return VK_ERROR_INITIALIZATION_FAILED;
    if (!qi->ds->drv.QueueSubmit) return VK_ERROR_FEATURE_NOT_PRESENT;
    if (submitCount == 0) return qi->ds->drv.QueueSubmit(queue, 0, pSubmits, fence);
    const SafetySignal sig = beginSubmitted(*qi, SubmitLane::Command);
    const VkResult r = qi->ds->pacer.gpuTracker.submitV1(*qi->ds, queue, qi->family, submitCount,
                                                         pSubmits, fence, sig);
    endSubmitted(*qi, sig.value, r == VK_SUCCESS, SubmitLane::Command);
    return r;
}

VkResult submit2Common(VkQueue queue, uint32_t submitCount, const VkSubmitInfo2* pSubmits,
                       VkFence fence, ExtPreference pref) {
    const auto qi = findQueue(queue);
    if (!qi) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkQueueSubmit2 fn =
        pickCoreOrExt(qi->ds->drv.QueueSubmit2, qi->ds->drv.QueueSubmit2KHR, pref);
    if (!fn) return VK_ERROR_FEATURE_NOT_PRESENT;
    if (submitCount == 0) return fn(queue, 0, pSubmits, fence);
    const SafetySignal sig = beginSubmitted(*qi, SubmitLane::Command);
    const VkResult r = qi->ds->pacer.gpuTracker.submitV2(*qi->ds, queue, qi->family, submitCount,
                                                         pSubmits, fence, fn, sig);
    endSubmitted(*qi, sig.value, r == VK_SUCCESS, SubmitLane::Command);
    return r;
}

VKT_VK_HOOK(VkResult)
hQueueSubmit2(VkQueue queue, uint32_t submitCount, const VkSubmitInfo2* pSubmits, VkFence fence) {
    return submit2Common(queue, submitCount, pSubmits, fence, ExtPreference::CoreFirst);
}

VKT_VK_HOOK(VkResult)
hQueueSubmit2KHR(VkQueue queue, uint32_t submitCount, const VkSubmitInfo2* pSubmits,
                 VkFence fence) {
    return submit2Common(queue, submitCount, pSubmits, fence, ExtPreference::ExtFirst);
}

VKT_VK_HOOK(VkResult) hDeviceWaitIdle(VkDevice device) {
    DeviceState* ds = findDevice(device);
    if (!ds) return VK_ERROR_INITIALIZATION_FAILED;
    if (!ds->drv.DeviceWaitIdle) return VK_ERROR_FEATURE_NOT_PRESENT;
    const VkResult r = ds->drv.DeviceWaitIdle(device);
    if (r == VK_SUCCESS) deviceWaitIdle(*ds);
    return r;
}

VKT_VK_HOOK(VkResult) hQueueWaitIdle(VkQueue queue) {
    const auto qi = findQueue(queue);
    if (!qi) return VK_ERROR_INITIALIZATION_FAILED;
    if (!qi->ds->drv.QueueWaitIdle) return VK_ERROR_FEATURE_NOT_PRESENT;
    const VkResult r = qi->ds->drv.QueueWaitIdle(queue);
    if (r == VK_SUCCESS) deviceQueueWaitIdle(*qi->ds, qi->clockSlot);
    return r;
}

// Presents are the frame boundary for the statistics line and frame pacer.
VKT_VK_HOOK(VkResult) hQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* pPresentInfo) {
    const auto qi = findQueue(queue);
    if (!qi) return VK_ERROR_INITIALIZATION_FAILED;
    if (!qi->ds->drv.QueuePresentKHR) return VK_ERROR_FEATURE_NOT_PRESENT;
    const VkResult r = dQueuePresentKHR(*qi->ds, queue, qi->family, pPresentInfo);
    if (qi->ds->cfg.anyStatsEnabled()) {
        const uint64_t every = qi->ds->cfg.log.statsEveryFrames;
        const uint64_t frame = qi->ds->frames.fetch_add(1, std::memory_order_relaxed) + 1;
        if (every && frame % every == 0) deviceReport(*qi->ds);
    }
    return r;
}

// -------------------------------------------------- declarative hook tables

PFN_vkVoidFunction VKAPI_CALL layerGIPA(VkInstance instance, const char* pName);
PFN_vkVoidFunction VKAPI_CALL layerGDPA(VkDevice device, const char* pName);
PFN_vkVoidFunction VKAPI_CALL layerPDPA(VkInstance instance, const char* pName);

#define VKT_CORE_DEVICE_HOOKS(X)                                                                   \
    X(GetDeviceQueue)                                                                              \
    X(AllocateMemory)                                                                              \
    X(FreeMemory)                                                                                  \
    X(MapMemory)                                                                                   \
    X(UnmapMemory)                                                                                 \
    X(CreateImage)                                                                                 \
    X(DestroyImage)                                                                                \
    X(CreateBuffer)                                                                                \
    X(DestroyBuffer)                                                                               \
    X(QueueBindSparse)                                                                             \
    X(QueueSubmit)                                                                                 \
    X(CreateFence)                                                                                 \
    X(DestroyFence)                                                                                \
    X(DeviceWaitIdle)                                                                              \
    X(QueueWaitIdle)

#define VKT_OPT_DEVICE_HOOKS(X)                                                                    \
    X(GetDeviceQueue2)                                                                             \
    X(QueueSubmit2)                                                                                \
    X(QueueSubmit2KHR)                                                                             \
    X(QueuePresentKHR)                                                                             \
    X(CreateSwapchainKHR)                                                                          \
    X(DestroySwapchainKHR)                                                                         \
    X(WaitForPresent2KHR)                                                                          \
    X(SetSwapchainPresentTimingQueueSizeEXT)                                                       \
    X(GetSwapchainTimingPropertiesEXT)                                                             \
    X(GetPastPresentationTimingEXT)                                                                \
    X(AntiLagUpdateAMD)                                                                            \
    X(MapMemory2)                                                                                  \
    X(UnmapMemory2)                                                                                \
    X(MapMemory2KHR)                                                                               \
    X(UnmapMemory2KHR)                                                                             \
    X(SetDeviceMemoryPriorityEXT)                                                                  \
    X(ImportFenceFdKHR)

#define VKT_PHYS_DEVICE_HOOKS(X)                                                                   \
    X(GetPhysicalDeviceSurfacePresentModesKHR)                                                     \
    X(GetPhysicalDeviceSurfaceCapabilities2KHR)

#define VKT_CORE_ENTRY(Name) VKT_HOOK_ENTRY(Name),
#define VKT_OPT_ENTRY(Name) VKT_OPT_HOOK_ENTRY(DriverFns, Name),

const LayerDispatchTables<DriverFns>& dispatchTables() {
    static const auto kInstanceHooks = std::to_array<ProcHookEntry>({
        VKT_PROC_ENTRY("vkGetDeviceProcAddr", layerGDPA),
        VKT_PROC_ENTRY("vkGetPhysicalDeviceProcAddr", layerPDPA),
        VKT_HOOK_ENTRY(DestroyInstance),
        VKT_HOOK_ENTRY(CreateDevice),
    });
    static const auto kOptInstanceHooks = std::to_array<ProcHookEntry>({
        VKT_HOOK_ENTRY(CreateWaylandSurfaceKHR),
        VKT_HOOK_ENTRY(DestroySurfaceKHR),
    });
    static const auto kPhysHooks =
        std::to_array<ProcHookEntry>({VKT_PHYS_DEVICE_HOOKS(VKT_CORE_ENTRY)});
    static const auto kDeviceLifecycleHooks = std::to_array<ProcHookEntry>({
        VKT_PROC_ENTRY("vkGetDeviceProcAddr", layerGDPA),
        VKT_HOOK_ENTRY(DestroyDevice),
    });
    static const auto kCoreDeviceHooks =
        std::to_array<ProcHookEntry>({VKT_CORE_DEVICE_HOOKS(VKT_CORE_ENTRY)});
    static const auto kOptDeviceHooks =
        std::to_array<OptHookEntry<DriverFns>>({VKT_OPT_DEVICE_HOOKS(VKT_OPT_ENTRY)});

    static const LayerDispatchTables<DriverFns> kTables = {
        layerGIPA,  hCreateInstance,       kInstanceHooks,   kOptInstanceHooks,
        kPhysHooks, kDeviceLifecycleHooks, kCoreDeviceHooks, kOptDeviceHooks,
    };
    return kTables;
}

#undef VKT_CORE_ENTRY
#undef VKT_OPT_ENTRY
#undef VKT_CORE_DEVICE_HOOKS
#undef VKT_OPT_DEVICE_HOOKS
#undef VKT_PHYS_DEVICE_HOOKS

PFN_vkVoidFunction VKAPI_CALL layerPDPA(VkInstance instance, const char* pName) {
    const InstanceDispatch d = instanceDispatchFor(instance);
    return resolveLayerPDPA(dispatchTables(), instance, pName, d.nextPDPA, d.active);
}

PFN_vkVoidFunction VKAPI_CALL layerGIPA(VkInstance instance, const char* pName) {
    const InstanceDispatch d = instanceDispatchFor(instance);
    return resolveLayerGIPA(dispatchTables(), instance, pName, d.nextGIPA, d.active);
}

PFN_vkVoidFunction VKAPI_CALL layerGDPA(VkDevice device, const char* pName) {
    const DeviceState* ds = device != VK_NULL_HANDLE ? findDevice(device) : nullptr;
    return resolveLayerGDPA(dispatchTables(), device, pName, ds ? &ds->drv : nullptr,
                            ds ? ds->nextGDPA : nullptr, !ds || ds->cfg.anyEnabled());
}

} // namespace

VKT_LAYER_EXPORT VKT_VK_HOOK(VkResult)
    vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* pVersionStruct) {
    return vktuning::negotiateLayerInterface(pVersionStruct, layerGIPA, layerGDPA, layerPDPA);
}

VKT_LAYER_EXPORT VKT_VK_HOOK(PFN_vkVoidFunction)
    vkGetInstanceProcAddr(VkInstance instance, const char* pName) {
    return layerGIPA(instance, pName);
}

VKT_LAYER_EXPORT VKT_VK_HOOK(PFN_vkVoidFunction)
    vkGetDeviceProcAddr(VkDevice device, const char* pName) {
    return layerGDPA(device, pName);
}
