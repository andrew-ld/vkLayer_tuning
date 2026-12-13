// vkt_hud_gpu.h -- Vulkan 1.3 per-device and per-swapchain HUD compositor (dynamicRendering,
// synchronization2, pushDescriptor, hostImageCopy, timelineSemaphore).
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>
#include <vulkan/vulkan.h>

#include "vkt_hud_format.h"
#include "vkt_hud_render.h"
#include "vkt_util_containers.h"
#include "vkt_util_lock.h"
#include "vkt_util_vk.h"
#include "vkt_vk_raii.h"

namespace vktuning {

struct DeviceState;
struct LayerInstance;
class HudInput;

struct HudFrameSlot {
    vk::CommandBuffer cmdBuf;
    OwnedSemaphore doneSem; // binary semaphore waited by vkQueuePresentKHR
    uint64_t submittedTimeline = 0;
    std::vector<vk::SemaphoreSubmitInfo> waitSemScratch;
};

struct HudTexture {
    // Declared in reverse destruction order: view -> image -> mem.
    OwnedMemory mem;
    OwnedImage image;
    OwnedImageView view;
    uint32_t width = 0;
    uint32_t height = 0;
    HudPixelFormat format{};
    uint64_t lastUsedTimeline = 0;
    bool ready = false;
};

struct HudSwapchainState {
    struct SwapchainLock {};
    static constexpr uint32_t kSlots = 3;
    static constexpr uint32_t kTextures = 2; // ping-pong textures for stall-free hostImageCopy

    vk::SwapchainKHR handle;
    vk::Extent2D extent{0, 0};
    vk::Format swapchainFormat = vk::Format::eUndefined;
    vk::ColorSpaceKHR swapchainColorSpace = vk::ColorSpaceKHR::eSrgbNonlinear;
    HudPixelFormat hudFormat{};
    vk::PipelineLayout pipelineLayout; // non-owning copy from HudDeviceState

    TaggedMutex<SwapchainLock> mtx;
    bool destroyed VKT_GUARDED_BY(mtx) = false;

    OwnedPipeline pipeline VKT_GUARDED_BY(mtx);
    std::vector<vk::Image> images VKT_GUARDED_BY(mtx);
    std::vector<OwnedImageView> imageViews VKT_GUARDED_BY(mtx);

    std::array<HudTexture, kTextures> textures VKT_GUARDED_BY(mtx){};
    uint32_t activeTex VKT_GUARDED_BY(mtx) = 0;
    int32_t hudOffsetX VKT_GUARDED_BY(mtx) = 0;
    int32_t hudOffsetY VKT_GUARDED_BY(mtx) = 0;
    uint64_t lastUploadedSeq VKT_GUARDED_BY(mtx) = 0;

    OwnedSemaphore timelineSem VKT_GUARDED_BY(mtx);
    uint64_t timelineCounter VKT_GUARDED_BY(mtx) = 0;
    std::optional<uint32_t> cmdQueueFamily VKT_GUARDED_BY(mtx);
    OwnedCommandPool cmdPool VKT_GUARDED_BY(mtx);
    std::array<HudFrameSlot, kSlots> slots VKT_GUARDED_BY(mtx){};
    uint32_t slotIndex VKT_GUARDED_BY(mtx) = 0;
};

struct HudDeviceState {
    struct PipelineLock {};

    std::atomic<bool> supported{false};
    VkPhysicalDeviceMemoryProperties memProps{};

    // Device-wide HUD pipeline primitives (lazily initialized on first HUD swapchain).
    TaggedMutex<PipelineLock> pipelineMtx;
    bool pipelineReady VKT_GUARDED_BY(pipelineMtx) = false;
    OwnedShaderModule vertMod VKT_GUARDED_BY(pipelineMtx);
    OwnedShaderModule fragMod VKT_GUARDED_BY(pipelineMtx);
    OwnedDescSetLayout descSetLayout VKT_GUARDED_BY(pipelineMtx);
    OwnedPipelineLayout pipelineLayout VKT_GUARDED_BY(pipelineMtx);

    HudRenderThread renderThread;
    HudInput* input = nullptr;
    std::atomic<bool> lastVisible{false};

    // Present-to-present frametime window used when the frame pacer is inactive.
    static constexpr uint32_t kFrametimeWindow = 64;
    struct FrametimeMetrics {
        MonoTime lastPresent{};
        RollingRing<Nanos, kFrametimeWindow> frametimeRing;
        MonoTime lastMetricsPush{};
    };
    Guarded<FrametimeMetrics> metrics;
    Guarded<HandleMap<SwapchainKey, std::shared_ptr<HudSwapchainState>>> swapchains;
};

void hudDeviceInit(DeviceState& ds, LayerInstance& li);
void hudDeviceDestroy(DeviceState& ds);
void hudPatchSwapchainUsage(DeviceState& ds, LayerInstance* li, VkSwapchainCreateInfoKHR& ci);
void hudSwapchainCreate(DeviceState& ds, LayerInstance* li, const VkSwapchainCreateInfoKHR* ci,
                        VkSwapchainKHR swapchain);
void hudSwapchainDestroy(DeviceState& ds, VkSwapchainKHR swapchain);
VkSemaphore hudCompositePresent(DeviceState& ds, VkQueue queue, uint32_t queueFamily,
                                const VkPresentInfoKHR* pPresentInfo);

} // namespace vktuning
