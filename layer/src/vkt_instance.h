// vkt_instance.h -- per-VkInstance layer state and synchronized handle lookups.
#pragma once

#include <memory>
#include <vector>
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include "vkt_device.h"
#include "vkt_hook.h"
#include "vkt_hud_input.h"
#include "vkt_util_lock.h"

// Single source of truth for all downstream VkInstance entry points resolved via nextGIPA.
#define VKT_INSTANCE_DRIVER_FNS(X)                                                                 \
    X(GetPhysicalDeviceProperties)                                                                 \
    X(GetPhysicalDeviceProperties2)                                                                \
    X(GetPhysicalDeviceMemoryProperties)                                                           \
    X(GetPhysicalDeviceFormatProperties2)                                                          \
    X(GetPhysicalDeviceImageFormatProperties2)                                                     \
    X(GetPhysicalDeviceFeatures2)                                                                  \
    X(EnumerateDeviceExtensionProperties)                                                          \
    X(GetPhysicalDeviceSurfacePresentModesKHR)                                                     \
    X(GetPhysicalDeviceSurfaceCapabilitiesKHR)                                                     \
    X(GetPhysicalDeviceSurfaceCapabilities2KHR)                                                    \
    X(GetPhysicalDeviceCalibrateableTimeDomainsKHR)                                                \
    X(CreateWaylandSurfaceKHR)                                                                     \
    X(DestroySurfaceKHR)

namespace vktuning {

struct InstanceDriverFns {
    VKT_INSTANCE_DRIVER_FNS(VKT_DECL_PFN)
};

[[nodiscard]] inline InstanceDriverFns loadInstanceDriverFns(PFN_vkGetInstanceProcAddr nextGIPA,
                                                             VkInstance instance) {
    InstanceDriverFns out{};
    VKT_INSTANCE_DRIVER_FNS(VKT_LOAD_INST_PFN)
    return out;
}

struct LayerInstanceInit {
    VkInstance instance = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr nextGIPA = nullptr;
    PFN_GetPhysicalDeviceProcAddr nextPDPA = nullptr;
    Config cfg{};
    uint32_t apiVersion = VK_API_VERSION_1_0;
    bool pacerSupported = false;
    InstanceDriverFns drv{};
};

struct LayerInstance {
    explicit LayerInstance(LayerInstanceInit init = {})
        : instance(init.instance), nextGIPA(init.nextGIPA), nextPDPA(init.nextPDPA),
          cfg(std::move(init.cfg)), apiVersion(init.apiVersion),
          pacerSupported(init.pacerSupported), drv(init.drv) {
        if (cfg.hud.enabled) hudInput.configure(cfg.hud.toggleKey, cfg.log.enabled);
    }

    const VkInstance instance;
    const PFN_vkGetInstanceProcAddr nextGIPA;
    const PFN_GetPhysicalDeviceProcAddr nextPDPA;

    const Config cfg;
    const uint32_t apiVersion;
    const bool pacerSupported;

    const InstanceDriverFns drv;

    // Declared before `devices` so devices (and their HUD state) tear down before `hudInput`.
    HudInput hudInput;

    Guarded<std::vector<DevicePtr>> devices;
};

void linkInstance(std::unique_ptr<LayerInstance> li);
[[nodiscard]] std::unique_ptr<LayerInstance> unlinkInstance(VkInstance instance);
[[nodiscard]] LayerInstance* findInstance(VkInstance instance);
// Return downstream proc-addr entry points and active state by value under the registry lock.
struct InstanceDispatch {
    PFN_vkGetInstanceProcAddr nextGIPA = nullptr;
    PFN_GetPhysicalDeviceProcAddr nextPDPA = nullptr;
    bool active = true;
};
[[nodiscard]] InstanceDispatch instanceDispatchFor(VkInstance instance);

void addDevice(LayerInstance& li, DevicePtr ds);
[[nodiscard]] DevicePtr takeDevice(VkDevice device);
[[nodiscard]] DeviceState* findDevice(VkDevice device);

// Device creation and physical-device hooks pass no instance handle.
[[nodiscard]] LayerInstance* instanceOfPhysicalDevice(VkPhysicalDevice physicalDevice);
void registerPhysicalDevice(VkPhysicalDevice physicalDevice, LayerInstance& li);

} // namespace vktuning
