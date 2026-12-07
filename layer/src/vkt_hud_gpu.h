// vkt_hud_gpu.h -- Vulkan 1.3 per-device and per-swapchain HUD compositor (dynamicRendering,
// synchronization2, pushDescriptor, hostImageCopy, timelineSemaphore).
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <vulkan/vulkan.h>

#include "vkt_hud_format.h"
#include "vkt_hud_render.h"
#include "vkt_util.h"

namespace vktuning {

struct DeviceState;
struct LayerInstance;
class HudInput;

struct HudFrameSlot {
    VkCommandBuffer cmdBuf = VK_NULL_HANDLE;
    VkSemaphore doneSem = VK_NULL_HANDLE; // binary semaphore waited by vkQueuePresentKHR
    uint64_t submittedTimeline = 0;
    std::vector<VkSemaphoreSubmitInfo> waitSemScratch;
};

struct HudTexture {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t width = 0;
    uint32_t height = 0;
    HudPixelFormat format{};
    uint64_t lastUsedTimeline = 0;
    bool ready = false;
};

struct HudSwapchainState {
    static constexpr uint32_t kSlots = 3;
    static constexpr uint32_t kTextures = 2; // ping-pong textures for stall-free hostImageCopy

    VkSwapchainKHR handle = VK_NULL_HANDLE;
    VkExtent2D extent{0, 0};
    VkFormat swapchainFormat = VK_FORMAT_UNDEFINED;
    VkColorSpaceKHR swapchainColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    HudPixelFormat hudFormat{};

    std::mutex mtx;
    bool destroyed = false;

    VkPipeline pipeline = VK_NULL_HANDLE;
    std::vector<VkImage> images;
    std::vector<VkImageView> imageViews;

    HudTexture textures[kTextures]{};
    uint32_t activeTex = 0;
    int32_t hudOffsetX = 0;
    int32_t hudOffsetY = 0;
    uint64_t lastUploadedSeq = 0;

    VkSemaphore timelineSem = VK_NULL_HANDLE;
    uint64_t timelineCounter = 0;
    uint32_t cmdQueueFamily = UINT32_MAX;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    HudFrameSlot slots[kSlots]{};
    uint32_t slotIndex = 0;
};

struct HudDeviceState {
    std::atomic<bool> supported{false};
    bool pipelineReady = false;
    VkPhysicalDeviceMemoryProperties memProps{};

    // Device-wide HUD pipeline primitives (lazily initialized on first HUD swapchain).
    VkShaderModule vertMod = VK_NULL_HANDLE;
    VkShaderModule fragMod = VK_NULL_HANDLE;
    VkDescriptorSetLayout descSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;

    HudRenderThread renderThread;
    HudInput* input = nullptr;
    std::atomic<bool> lastVisible{false};

    // Present-to-present frametime window used when the frame pacer is inactive.
    static constexpr uint32_t kFrametimeWindow = 64;
    std::mutex metricsMtx;
    uint64_t lastPresentNs = 0;
    RollingRing<float, kFrametimeWindow> frametimeRing;
    uint64_t lastMetricsPushNs = 0;

    std::mutex mtx;
    std::unordered_map<uint64_t, std::shared_ptr<HudSwapchainState>> swapchains;
};

void hudDeviceInit(DeviceState* ds, LayerInstance* li);
void hudDeviceDestroy(DeviceState* ds);
void hudPatchSwapchainUsage(DeviceState* ds, LayerInstance* li, VkSwapchainCreateInfoKHR& ci);
void hudSwapchainCreate(DeviceState* ds, LayerInstance* li, const VkSwapchainCreateInfoKHR* ci,
                        VkSwapchainKHR swapchain);
void hudSwapchainDestroy(DeviceState* ds, VkSwapchainKHR swapchain);
VkSemaphore hudCompositePresent(DeviceState* ds, VkQueue queue, uint32_t queueFamily,
                                const VkPresentInfoKHR* pPresentInfo);

} // namespace vktuning
