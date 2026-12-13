// vkt_hook.h -- generic Vulkan layer hooking utilities, loader chain helpers, and dispatch macros.
#pragma once

#include <dlfcn.h>
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "vkt_util_vk.h"

// Symbol export and Vulkan hook calling-convention attributes.
#define VKT_LAYER_EXPORT extern "C" __attribute__((visibility("default")))
#define VKT_VK_HOOK(RetType) VKAPI_ATTR RetType VKAPI_CALL

// X-macro helpers for declaring and loading Vulkan dispatch table function pointers.
#define VKT_DECL_PFN(Name) PFN_vk##Name Name = nullptr;
#define VKT_DECL_PFN_FB(Name, Fallback) PFN_vk##Name Name = nullptr;
#define VKT_LOAD_DEV_PFN(Name) vktuning::loadDeviceFn(nextGDPA, device, "vk" #Name, fns.Name);
#define VKT_LOAD_DEV_PFN_FB(Name, Fallback)                                                        \
    vktuning::loadDeviceFn(nextGDPA, device, "vk" #Name, "vk" #Fallback, fns.Name);
#define VKT_LOAD_INST_PFN(Name) vktuning::loadInstanceFn(nextGIPA, instance, "vk" #Name, out.Name);

// Boilerplate generators for thin VkDevice hooks forwarding to d<Name>(ds, ...).
#define VKT_DEVICE_HOOK_RESULT(Name, Params, Args)                                                 \
    VKT_VK_HOOK(VkResult) h##Name Params {                                                         \
        DeviceState* ds = findDevice(device);                                                      \
        if (!ds) return VK_ERROR_INITIALIZATION_FAILED;                                            \
        return d##Name Args;                                                                       \
    }

#define VKT_DEVICE_HOOK_VOID(Name, Params, Args)                                                   \
    VKT_VK_HOOK(void) h##Name Params {                                                             \
        DeviceState* ds = findDevice(device);                                                      \
        if (!ds) return;                                                                           \
        d##Name Args;                                                                              \
    }

#define VKT_DEVICE_HOOK_RESULT_DRV(Name, Params, Args)                                             \
    VKT_VK_HOOK(VkResult) h##Name Params {                                                         \
        DeviceState* ds = findDevice(device);                                                      \
        if (!ds || !ds->drv.Name) return VK_ERROR_INITIALIZATION_FAILED;                           \
        return d##Name Args;                                                                       \
    }

#define VKT_DEVICE_HOOK_VOID_DRV(Name, Params, Args)                                               \
    VKT_VK_HOOK(void) h##Name Params {                                                             \
        DeviceState* ds = findDevice(device);                                                      \
        if (!ds || !ds->drv.Name) return;                                                          \
        d##Name Args;                                                                              \
    }

#define VKT_DEVICE_HOOK_RESULT_TO(Name, Target, Params, Args)                                      \
    VKT_VK_HOOK(VkResult) h##Name Params {                                                         \
        DeviceState* ds = findDevice(device);                                                      \
        if (!ds) return VK_ERROR_INITIALIZATION_FAILED;                                            \
        return Target Args;                                                                        \
    }

// Proc-address table entry constructors.
#define VKT_PROC_ENTRY(VkName, Fn) {VkName, reinterpret_cast<PFN_vkVoidFunction>(Fn)}
#define VKT_HOOK_ENTRY(Name) {"vk" #Name, reinterpret_cast<PFN_vkVoidFunction>(h##Name)}
#define VKT_OPT_HOOK_ENTRY(DriverT, Name)                                                          \
    {"vk" #Name, reinterpret_cast<PFN_vkVoidFunction>(h##Name),                                    \
     [](const DriverT& d) { return d.Name != nullptr; }}

namespace vktuning {

// -------------------------------------------------- loader chain & pNext utils

template <VkStruct ChainT, VkStructureType kSType, VkLayerFunction kFn = VK_LAYER_LINK_INFO>
    requires requires(ChainT c) { c.function; }
[[nodiscard]] inline ChainT* findLayerLinkInfo(const void* pNext) {
    auto* chain = const_cast<ChainT*>(reinterpret_cast<const ChainT*>(pNext));
    while (chain && !(chain->sType == kSType && chain->function == kFn))
        chain = const_cast<ChainT*>(reinterpret_cast<const ChainT*>(chain->pNext));
    return chain;
}

// Finds VK_LOADER_DATA_CALLBACK in VkDeviceCreateInfo::pNext (used when a layer creates
// dispatchable child handles such as VkCommandBuffer via the next-layer dispatch table).
[[nodiscard]] inline PFN_vkSetDeviceLoaderData
findSetDeviceLoaderData(const VkDeviceCreateInfo* pCreateInfo) {
    if (!pCreateInfo) return nullptr;
    auto* chain =
        findLayerLinkInfo<VkLayerDeviceCreateInfo, VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO,
                          VK_LOADER_DATA_CALLBACK>(pCreateInfo->pNext);
    return chain ? chain->u.pfnSetDeviceLoaderData : nullptr;
}

struct InstanceChainLinks {
    PFN_vkGetInstanceProcAddr nextGIPA = nullptr;
    PFN_GetPhysicalDeviceProcAddr nextPDPA = nullptr;
};

struct DeviceChainLinks {
    PFN_vkGetInstanceProcAddr nextGIPA = nullptr;
    PFN_vkGetDeviceProcAddr nextGDPA = nullptr;
};

// Finds and advances VK_LAYER_LINK_INFO in VkInstanceCreateInfo::pNext in place.
[[nodiscard]] inline std::optional<InstanceChainLinks>
advanceInstanceLayerChain(const VkInstanceCreateInfo* pCreateInfo) {
    if (!pCreateInfo) return std::nullopt;
    auto* chain =
        findLayerLinkInfo<VkLayerInstanceCreateInfo, VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO>(
            pCreateInfo->pNext);
    if (!chain || !chain->u.pLayerInfo || !chain->u.pLayerInfo->pfnNextGetInstanceProcAddr)
        return std::nullopt;
    const InstanceChainLinks links{chain->u.pLayerInfo->pfnNextGetInstanceProcAddr,
                                   chain->u.pLayerInfo->pfnNextGetPhysicalDeviceProcAddr};
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;
    return links;
}

// Finds and advances VK_LAYER_LINK_INFO in VkDeviceCreateInfo::pNext in place.
[[nodiscard]] inline std::optional<DeviceChainLinks>
advanceDeviceLayerChain(const VkDeviceCreateInfo* pCreateInfo) {
    if (!pCreateInfo) return std::nullopt;
    auto* chain =
        findLayerLinkInfo<VkLayerDeviceCreateInfo, VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO>(
            pCreateInfo->pNext);
    if (!chain || !chain->u.pLayerInfo || !chain->u.pLayerInfo->pfnNextGetInstanceProcAddr ||
        !chain->u.pLayerInfo->pfnNextGetDeviceProcAddr)
        return std::nullopt;
    const DeviceChainLinks links{chain->u.pLayerInfo->pfnNextGetInstanceProcAddr,
                                 chain->u.pLayerInfo->pfnNextGetDeviceProcAddr};
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;
    return links;
}

template <FunctionPointer T>
inline void loadDeviceFn(PFN_vkGetDeviceProcAddr gdpa, VkDevice device, const char* name, T& out) {
    out = reinterpret_cast<T>(gdpa(device, name));
}

template <FunctionPointer T>
inline void loadDeviceFn(PFN_vkGetDeviceProcAddr gdpa, VkDevice device, const char* primary,
                         const char* fallback, T& out) {
    PFN_vkVoidFunction fn = gdpa(device, primary);
    if (!fn && fallback) fn = gdpa(device, fallback);
    out = reinterpret_cast<T>(fn);
}

template <FunctionPointer T>
inline void loadInstanceFn(PFN_vkGetInstanceProcAddr gipa, VkInstance instance, const char* name,
                           T& out) {
    out = reinterpret_cast<T>(gipa(instance, name));
}

template <VkStruct NodeT> inline void prependPNext(const void*& pNextHead, NodeT& node) {
    node.pNext = reinterpret_cast<decltype(node.pNext)>(const_cast<void*>(pNextHead));
    pNextHead = &node;
}

template <VkStruct FeatT>
[[nodiscard]] inline FeatT queryPhysicalDeviceFeature(PFN_vkGetPhysicalDeviceFeatures2 getFeatures2,
                                                      VkPhysicalDevice phys,
                                                      VkStructureType sType) {
    FeatT feat{};
    feat.sType = sType;
    if (!getFeatures2 || phys == VK_NULL_HANDLE) return feat;
    VkPhysicalDeviceFeatures2 qf2{};
    qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    qf2.pNext = &feat;
    getFeatures2(phys, &qf2);
    return feat;
}

[[nodiscard]] inline bool queryInstanceHasExt(PFN_vkEnumerateInstanceExtensionProperties fn,
                                              const char* extName) {
    if (!fn) return false;
    const auto avail = vkEnumerate<VkExtensionProperties>(
        [&](uint32_t* n, VkExtensionProperties* p) { return fn(nullptr, n, p); });
    return avail && hasExtProp(*avail, extName);
}

// Checks downstream GIPA enumerator and falls back to loader's global symbol (without linking
// libvulkan) because downstream layers sometimes omit loader/ICD extensions from their enumerator.
[[nodiscard]] inline bool instanceSupportsExt(PFN_vkGetInstanceProcAddr nextGIPA,
                                              const char* extName) {
    if (!nextGIPA || !extName) return false;
    auto nextEnum = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(
        nextGIPA(nullptr, "vkEnumerateInstanceExtensionProperties"));
    auto loaderEnum = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(
        dlsym(RTLD_DEFAULT, "vkEnumerateInstanceExtensionProperties"));
    return queryInstanceHasExt(nextEnum, extName) ||
           (loaderEnum != nextEnum && queryInstanceHasExt(loaderEnum, extName));
}

// Reusable extension-name list builder for patching VkInstanceCreateInfo / VkDeviceCreateInfo.
class ExtListBuilder {
public:
    void init(std::span<const char* const> origExts, uint32_t extraReserve = 4) {
        exts_.clear();
        exts_.reserve(origExts.size() + extraReserve);
        exts_.assign(origExts.begin(), origExts.end());
        modified_ = false;
    }

    bool ensure(const char* extName) {
        if (hasExtName(exts_, extName)) return false;
        exts_.push_back(extName);
        modified_ = true;
        return true;
    }

    template <VkExtCreateInfo CreateInfoT> void applyTo(CreateInfoT& ci) const {
        ci.enabledExtensionCount = static_cast<uint32_t>(exts_.size());
        ci.ppEnabledExtensionNames = exts_.data();
    }

    [[nodiscard]] bool modified() const { return modified_; }
    [[nodiscard]] uint32_t count() const { return static_cast<uint32_t>(exts_.size()); }
    [[nodiscard]] const char* const* data() const { return exts_.data(); }

private:
    std::vector<const char*> exts_;
    bool modified_ = false;
};

// ---------------------------------------------- generic proc-address dispatch

struct ProcHookEntry {
    std::string_view name;
    PFN_vkVoidFunction fn = nullptr;
};

template <typename DriverT> struct OptHookEntry {
    std::string_view name;
    PFN_vkVoidFunction fn = nullptr;
    bool (*isSupported)(const DriverT&) = nullptr;
};

[[nodiscard]] inline PFN_vkVoidFunction lookupHookTable(std::span<const ProcHookEntry> table,
                                                        std::string_view name) {
    const auto it = std::ranges::find(table, name, &ProcHookEntry::name);
    return it != table.end() ? it->fn : nullptr;
}

template <typename DriverT>
[[nodiscard]] inline std::optional<PFN_vkVoidFunction>
lookupOptHookTable(std::span<const OptHookEntry<DriverT>> table, std::string_view name,
                   const DriverT* drv, bool hasDevice) {
    const auto it = std::ranges::find(table, name, &OptHookEntry<DriverT>::name);
    if (it == table.end()) return std::nullopt;
    return (hasDevice && (!drv || !it->isSupported(*drv))) ? nullptr : it->fn;
}

template <typename DriverT> struct LayerDispatchTables {
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkCreateInstance createInstance = nullptr;
    std::span<const ProcHookEntry> instanceHooks; // always active (lifecycle/dispatch)
    std::span<const ProcHookEntry> optInstanceHooks;
    std::span<const ProcHookEntry> physHooks;
    std::span<const ProcHookEntry> deviceLifecycleHooks; // always active (GDPA, DestroyDevice)
    std::span<const ProcHookEntry> coreDeviceHooks;
    std::span<const OptHookEntry<DriverT>> optDeviceHooks;
};

template <typename DriverT>
[[nodiscard]] inline PFN_vkVoidFunction
resolveLayerPDPA(const LayerDispatchTables<DriverT>& t, VkInstance instance, const char* pName,
                 PFN_GetPhysicalDeviceProcAddr nextPDPA, bool active = true) {
    if (!pName || !nextPDPA) return nullptr;
    PFN_vkVoidFunction next = nextPDPA(instance, pName);
    if (!next || !active) return next;
    if (PFN_vkVoidFunction hook = lookupHookTable(t.physHooks, pName)) return hook;
    return next;
}

template <typename DriverT>
[[nodiscard]] inline PFN_vkVoidFunction
resolveLayerGIPA(const LayerDispatchTables<DriverT>& t, VkInstance instance, const char* pName,
                 PFN_vkGetInstanceProcAddr nextGIPA, bool active = true) {
    if (!pName) return nullptr;
    const std::string_view name(pName);
    if (name == "vkGetInstanceProcAddr") return reinterpret_cast<PFN_vkVoidFunction>(t.gipa);
    if (name == "vkCreateInstance") return reinterpret_cast<PFN_vkVoidFunction>(t.createInstance);
    if (instance == VK_NULL_HANDLE) return nullptr;

    if (PFN_vkVoidFunction inst = lookupHookTable(t.instanceHooks, name)) return inst;
    if (PFN_vkVoidFunction devLife = lookupHookTable(t.deviceLifecycleHooks, name)) return devLife;
    if (!active) return nextGIPA ? nextGIPA(instance, pName) : nullptr;
    if (PFN_vkVoidFunction core = lookupHookTable(t.coreDeviceHooks, name)) return core;

    if (!nextGIPA) return nullptr;

    if (PFN_vkVoidFunction optInst = lookupHookTable(t.optInstanceHooks, name))
        return nextGIPA(instance, pName) ? optInst : nullptr;

    if (PFN_vkVoidFunction pdHook = lookupHookTable(t.physHooks, name))
        return nextGIPA(instance, pName) ? pdHook : nullptr;

    // Only advertise optional/extension device hooks when the downstream chain exposes them.
    if (const auto opt = lookupOptHookTable(t.optDeviceHooks, name,
                                            static_cast<const DriverT*>(nullptr), false)) {
        return nextGIPA(instance, pName) ? *opt : nullptr;
    }

    return nextGIPA(instance, pName);
}

template <typename DriverT>
[[nodiscard]] inline PFN_vkVoidFunction
resolveLayerGDPA(const LayerDispatchTables<DriverT>& t, VkDevice device, const char* pName,
                 const DriverT* drv, PFN_vkGetDeviceProcAddr nextGDPA, bool active = true) {
    if (!pName) return nullptr;
    const std::string_view name(pName);
    if (PFN_vkVoidFunction devLife = lookupHookTable(t.deviceLifecycleHooks, name)) return devLife;
    if (active) {
        if (PFN_vkVoidFunction core = lookupHookTable(t.coreDeviceHooks, name)) return core;
        if (const auto opt =
                lookupOptHookTable(t.optDeviceHooks, name, drv, device != VK_NULL_HANDLE))
            return *opt;
    }
    return nextGDPA ? nextGDPA(device, pName) : nullptr;
}

[[nodiscard]] inline VkResult negotiateLayerInterface(VkNegotiateLayerInterface* pVersionStruct,
                                                      PFN_vkGetInstanceProcAddr gipa,
                                                      PFN_vkGetDeviceProcAddr gdpa,
                                                      PFN_GetPhysicalDeviceProcAddr pdpa) {
    if (!pVersionStruct || pVersionStruct->loaderLayerInterfaceVersion < 2)
        return VK_ERROR_INITIALIZATION_FAILED;
    pVersionStruct->loaderLayerInterfaceVersion = 2;
    pVersionStruct->pfnGetInstanceProcAddr = gipa;
    pVersionStruct->pfnGetDeviceProcAddr = gdpa;
    pVersionStruct->pfnGetPhysicalDeviceProcAddr = pdpa;
    return VK_SUCCESS;
}

} // namespace vktuning
