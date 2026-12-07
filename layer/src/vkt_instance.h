// vkt_instance.h -- per-VkInstance layer state and synchronized handle lookups.
#pragma once

#include <memory>
#include <mutex>
#include <vector>
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include "vkt_device.h"
#include "vkt_hook.h"
#include "vkt_hud_input.h"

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

struct LayerInstance {
    VkInstance instance = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr nextGIPA = nullptr;
    PFN_GetPhysicalDeviceProcAddr nextPDPA = nullptr;

    Config cfg;
    uint32_t apiVersion = VK_API_VERSION_1_0;
    bool pacerSupported = false;

    VKT_INSTANCE_DRIVER_FNS(VKT_DECL_PFN)

    // Declared before `devices` so devices (and their HUD state) tear down before `hudInput`.
    HudInput hudInput;

    std::mutex mtx; // guards `devices`
    std::vector<DevicePtr> devices;
};

inline void loadInstanceDriverFns(PFN_vkGetInstanceProcAddr nextGIPA, VkInstance instance,
                                  LayerInstance& out) {
    VKT_INSTANCE_DRIVER_FNS(VKT_LOAD_INST_PFN)
}

void linkInstance(std::unique_ptr<LayerInstance> li);
std::unique_ptr<LayerInstance> unlinkInstance(VkInstance instance);
LayerInstance* findInstance(VkInstance instance);
// Return downstream proc-addr entry points by value under the registry lock.
PFN_vkGetInstanceProcAddr nextGIPAFor(VkInstance instance);
PFN_GetPhysicalDeviceProcAddr nextPDPAFor(VkInstance instance);

void addDevice(LayerInstance* li, DevicePtr ds);
DevicePtr takeDevice(VkDevice device);
DeviceState* findDevice(VkDevice device);

// Device creation and physical-device hooks pass no instance handle.
LayerInstance* instanceOfPhysicalDevice(VkPhysicalDevice physicalDevice);
void registerPhysicalDevice(VkPhysicalDevice physicalDevice, LayerInstance* li);

} // namespace vktuning
