// vkt_vk_raii.h -- Vulkan-Hpp RAII owned handles dispatched strictly through DriverFns.
#pragma once

#include <vulkan/vulkan.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

#include "vkt_driver.h"
#include "vkt_shaders_macro.h"
#include "vkt_util_vk.h"

namespace vktuning {

// Minimal Vulkan-Hpp dispatch table populated solely from the next-layer DriverFns chain
// (never touches libvulkan's static/dynamic loader).
struct VkLayerDispatch {
    PFN_vkAllocateMemory vkAllocateMemory = nullptr;
    PFN_vkFreeMemory vkFreeMemory = nullptr;
    PFN_vkUnmapMemory vkUnmapMemory = nullptr;
    PFN_vkCreateImage vkCreateImage = nullptr;
    PFN_vkDestroyImage vkDestroyImage = nullptr;
    PFN_vkBindImageMemory vkBindImageMemory = nullptr;
    PFN_vkGetImageMemoryRequirements vkGetImageMemoryRequirements = nullptr;
    PFN_vkDestroyBuffer vkDestroyBuffer = nullptr;
    PFN_vkCreateImageView vkCreateImageView = nullptr;
    PFN_vkDestroyImageView vkDestroyImageView = nullptr;
    PFN_vkCreateShaderModule vkCreateShaderModule = nullptr;
    PFN_vkDestroyShaderModule vkDestroyShaderModule = nullptr;
    PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout = nullptr;
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout = nullptr;
    PFN_vkCreateGraphicsPipelines vkCreateGraphicsPipelines = nullptr;
    PFN_vkDestroyPipeline vkDestroyPipeline = nullptr;
    PFN_vkCopyMemoryToImageEXT vkCopyMemoryToImageEXT = nullptr;
    PFN_vkTransitionImageLayoutEXT vkTransitionImageLayoutEXT = nullptr;
    PFN_vkCreateFence vkCreateFence = nullptr;
    PFN_vkDestroyFence vkDestroyFence = nullptr;
    PFN_vkResetFences vkResetFences = nullptr;
    PFN_vkWaitForFences vkWaitForFences = nullptr;
    PFN_vkGetFenceStatus vkGetFenceStatus = nullptr;
    PFN_vkCreateCommandPool vkCreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool vkDestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers = nullptr;
    PFN_vkBeginCommandBuffer vkBeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer vkEndCommandBuffer = nullptr;
    PFN_vkCmdPipelineBarrier2 vkCmdPipelineBarrier2 = nullptr;
    PFN_vkCmdBeginRendering vkCmdBeginRendering = nullptr;
    PFN_vkCmdEndRendering vkCmdEndRendering = nullptr;
    PFN_vkCmdBindPipeline vkCmdBindPipeline = nullptr;
    PFN_vkCmdPushDescriptorSetKHR vkCmdPushDescriptorSetKHR = nullptr;
    PFN_vkCmdPushConstants vkCmdPushConstants = nullptr;
    PFN_vkCmdSetViewport vkCmdSetViewport = nullptr;
    PFN_vkCmdSetScissor vkCmdSetScissor = nullptr;
    PFN_vkCmdDraw vkCmdDraw = nullptr;
    PFN_vkCmdWriteTimestamp2 vkCmdWriteTimestamp2 = nullptr;
    PFN_vkCreateQueryPool vkCreateQueryPool = nullptr;
    PFN_vkDestroyQueryPool vkDestroyQueryPool = nullptr;
    PFN_vkResetQueryPool vkResetQueryPool = nullptr;
    PFN_vkGetQueryPoolResults vkGetQueryPoolResults = nullptr;
    PFN_vkCreateSemaphore vkCreateSemaphore = nullptr;
    PFN_vkDestroySemaphore vkDestroySemaphore = nullptr;
    PFN_vkGetSemaphoreCounterValue vkGetSemaphoreCounterValue = nullptr;
    PFN_vkWaitSemaphores vkWaitSemaphores = nullptr;
    PFN_vkQueueSubmit2 vkQueueSubmit2 = nullptr;
    PFN_vkGetSwapchainImagesKHR vkGetSwapchainImagesKHR = nullptr;

    [[nodiscard]] static constexpr size_t getVkHeaderVersion() noexcept {
        return VK_HEADER_VERSION;
    }

    [[nodiscard]] static VkLayerDispatch fromDriver(const DriverFns& d) noexcept {
        VkLayerDispatch disp{};
        disp.vkAllocateMemory = d.AllocateMemory;
        disp.vkFreeMemory = d.FreeMemory;
        disp.vkUnmapMemory = d.UnmapMemory;
        disp.vkCreateImage = d.CreateImage;
        disp.vkDestroyImage = d.DestroyImage;
        disp.vkBindImageMemory = d.BindImageMemory;
        disp.vkGetImageMemoryRequirements = d.GetImageMemoryRequirements;
        disp.vkDestroyBuffer = d.DestroyBuffer;
        disp.vkCreateImageView = d.CreateImageView;
        disp.vkDestroyImageView = d.DestroyImageView;
        disp.vkCreateShaderModule = d.CreateShaderModule;
        disp.vkDestroyShaderModule = d.DestroyShaderModule;
        disp.vkCreateDescriptorSetLayout = d.CreateDescriptorSetLayout;
        disp.vkDestroyDescriptorSetLayout = d.DestroyDescriptorSetLayout;
        disp.vkCreatePipelineLayout = d.CreatePipelineLayout;
        disp.vkDestroyPipelineLayout = d.DestroyPipelineLayout;
        disp.vkCreateGraphicsPipelines = d.CreateGraphicsPipelines;
        disp.vkDestroyPipeline = d.DestroyPipeline;
        disp.vkCopyMemoryToImageEXT = d.CopyMemoryToImageEXT;
        disp.vkTransitionImageLayoutEXT = d.TransitionImageLayoutEXT;
        disp.vkCreateFence = d.CreateFence;
        disp.vkDestroyFence = d.DestroyFence;
        disp.vkResetFences = d.ResetFences;
        disp.vkWaitForFences = d.WaitForFences;
        disp.vkGetFenceStatus = d.GetFenceStatus;
        disp.vkCreateCommandPool = d.CreateCommandPool;
        disp.vkDestroyCommandPool = d.DestroyCommandPool;
        disp.vkAllocateCommandBuffers = d.AllocateCommandBuffers;
        disp.vkBeginCommandBuffer = d.BeginCommandBuffer;
        disp.vkEndCommandBuffer = d.EndCommandBuffer;
        disp.vkCmdPipelineBarrier2 = d.CmdPipelineBarrier2;
        disp.vkCmdBeginRendering = d.CmdBeginRendering;
        disp.vkCmdEndRendering = d.CmdEndRendering;
        disp.vkCmdBindPipeline = d.CmdBindPipeline;
        disp.vkCmdPushDescriptorSetKHR = d.CmdPushDescriptorSetKHR;
        disp.vkCmdPushConstants = d.CmdPushConstants;
        disp.vkCmdSetViewport = d.CmdSetViewport;
        disp.vkCmdSetScissor = d.CmdSetScissor;
        disp.vkCmdDraw = d.CmdDraw;
        disp.vkCmdWriteTimestamp2 = d.CmdWriteTimestamp2;
        disp.vkCreateQueryPool = d.CreateQueryPool;
        disp.vkDestroyQueryPool = d.DestroyQueryPool;
        disp.vkResetQueryPool = d.ResetQueryPool;
        disp.vkGetQueryPoolResults = d.GetQueryPoolResults;
        disp.vkCreateSemaphore = d.CreateSemaphore;
        disp.vkDestroySemaphore = d.DestroySemaphore;
        disp.vkGetSemaphoreCounterValue = d.GetSemaphoreCounterValue;
        disp.vkWaitSemaphores = d.WaitSemaphores;
        disp.vkQueueSubmit2 = d.QueueSubmit2;
        disp.vkGetSwapchainImagesKHR = d.GetSwapchainImagesKHR;
        return disp;
    }
};

using OwnedImage = vk::UniqueHandle<vk::Image, VkLayerDispatch>;
using OwnedBuffer = vk::UniqueHandle<vk::Buffer, VkLayerDispatch>;
using OwnedMemory = vk::UniqueHandle<vk::DeviceMemory, VkLayerDispatch>;
using OwnedImageView = vk::UniqueHandle<vk::ImageView, VkLayerDispatch>;
using OwnedShaderModule = vk::UniqueHandle<vk::ShaderModule, VkLayerDispatch>;
using OwnedDescSetLayout = vk::UniqueHandle<vk::DescriptorSetLayout, VkLayerDispatch>;
using OwnedPipelineLayout = vk::UniqueHandle<vk::PipelineLayout, VkLayerDispatch>;
using OwnedPipeline = vk::UniqueHandle<vk::Pipeline, VkLayerDispatch>;
using OwnedCommandPool = vk::UniqueHandle<vk::CommandPool, VkLayerDispatch>;
using OwnedSemaphore = vk::UniqueHandle<vk::Semaphore, VkLayerDispatch>;
using OwnedQueryPool = vk::UniqueHandle<vk::QueryPool, VkLayerDispatch>;
using OwnedFence = vk::UniqueHandle<vk::Fence, VkLayerDispatch>;

// Adopts a raw non-allocator Vulkan handle into a vk::UniqueHandle backed by `disp`.
// Caller must ensure `disp` outlives the returned handle and the matching Destroy/Free PFN is set.
template <typename VkHppHandleT>
[[nodiscard]] inline vk::UniqueHandle<VkHppHandleT, VkLayerDispatch>
adoptOwned(vk::Device dev, const VkLayerDispatch& disp, VkHppHandleT handle) noexcept {
    if (!handle) return {};
    using Deleter = typename vk::UniqueHandleTraits<VkHppHandleT, VkLayerDispatch>::deleter;
    return vk::UniqueHandle<VkHppHandleT, VkLayerDispatch>(handle, Deleter(dev, nullptr, disp));
}

template <typename VkHppHandleT>
    requires requires { typename VkHppHandleT::NativeType; }
[[nodiscard]] inline HandleKey<typename VkHppHandleT::NativeType>
keyOf(VkHppHandleT handle) noexcept {
    return keyOf(static_cast<typename VkHppHandleT::NativeType>(handle));
}

[[nodiscard]] inline std::optional<vk::AllocationCallbacks>
copyVkAlloc(const VkAllocationCallbacks* src) noexcept {
    if (!src) return std::nullopt;
    return vk::AllocationCallbacks{*src};
}

// Move-only RAII owner for deferred-destroy Vulkan resources that may carry application
// VkAllocationCallbacks by value.
template <typename VkHppHandleT>
    requires(std::same_as<VkHppHandleT, vk::Image> || std::same_as<VkHppHandleT, vk::Buffer>)
class AllocOwnedHandle {
public:
    AllocOwnedHandle() = default;
    AllocOwnedHandle(vk::Device dev, const VkLayerDispatch& disp, VkHppHandleT handle,
                     std::optional<vk::AllocationCallbacks> alloc) noexcept
        : dev_(dev), disp_(&disp), handle_(handle), alloc_(alloc) {}
    ~AllocOwnedHandle() { reset(); }

    AllocOwnedHandle(const AllocOwnedHandle&) = delete;
    AllocOwnedHandle& operator=(const AllocOwnedHandle&) = delete;

    AllocOwnedHandle(AllocOwnedHandle&& o) noexcept
        : dev_(o.dev_), disp_(o.disp_), handle_(std::exchange(o.handle_, nullptr)),
          alloc_(o.alloc_) {}
    AllocOwnedHandle& operator=(AllocOwnedHandle&& o) noexcept {
        if (this != &o) {
            reset();
            dev_ = o.dev_;
            disp_ = o.disp_;
            handle_ = std::exchange(o.handle_, nullptr);
            alloc_ = o.alloc_;
        }
        return *this;
    }

    [[nodiscard]] VkHppHandleT get() const noexcept { return handle_; }
    explicit operator bool() const noexcept { return static_cast<bool>(handle_); }

    void reset() noexcept {
        if (!handle_ || !disp_) {
            handle_ = nullptr;
            return;
        }
        const vk::Optional<const vk::AllocationCallbacks> cb =
            alloc_ ? vk::Optional<const vk::AllocationCallbacks>{*alloc_} : nullptr;
        if constexpr (std::same_as<VkHppHandleT, vk::Image>) {
            if (disp_->vkDestroyImage) dev_.destroyImage(handle_, cb, *disp_);
        } else {
            if (disp_->vkDestroyBuffer) dev_.destroyBuffer(handle_, cb, *disp_);
        }
        handle_ = nullptr;
    }

private:
    vk::Device dev_;
    const VkLayerDispatch* disp_ = nullptr;
    VkHppHandleT handle_;
    std::optional<vk::AllocationCallbacks> alloc_;
};

using AllocOwnedImage = AllocOwnedHandle<vk::Image>;
using AllocOwnedBuffer = AllocOwnedHandle<vk::Buffer>;

// Move-only RAII owner for quarantined VkDeviceMemory that may carry custom application
// VkAllocationCallbacks and a layer-held persistent CPU mapping requiring vkUnmapMemory first.
class OwnedQuarantinedMemory {
public:
    OwnedQuarantinedMemory() = default;
    OwnedQuarantinedMemory(vk::Device dev, const VkLayerDispatch& disp, vk::DeviceMemory handle,
                           std::optional<vk::AllocationCallbacks> alloc,
                           bool unmapBeforeFree) noexcept
        : dev_(dev), disp_(&disp), handle_(handle), alloc_(alloc),
          unmapBeforeFree_(unmapBeforeFree) {}
    ~OwnedQuarantinedMemory() { reset(); }

    OwnedQuarantinedMemory(const OwnedQuarantinedMemory&) = delete;
    OwnedQuarantinedMemory& operator=(const OwnedQuarantinedMemory&) = delete;

    OwnedQuarantinedMemory(OwnedQuarantinedMemory&& o) noexcept
        : dev_(o.dev_), disp_(o.disp_), handle_(std::exchange(o.handle_, nullptr)),
          alloc_(o.alloc_), unmapBeforeFree_(std::exchange(o.unmapBeforeFree_, false)) {}
    OwnedQuarantinedMemory& operator=(OwnedQuarantinedMemory&& o) noexcept {
        if (this != &o) {
            reset();
            dev_ = o.dev_;
            disp_ = o.disp_;
            handle_ = std::exchange(o.handle_, nullptr);
            alloc_ = o.alloc_;
            unmapBeforeFree_ = std::exchange(o.unmapBeforeFree_, false);
        }
        return *this;
    }

    [[nodiscard]] vk::DeviceMemory get() const noexcept { return handle_; }
    explicit operator bool() const noexcept { return static_cast<bool>(handle_); }

    void setUnmapBeforeFree(bool unmap) noexcept { unmapBeforeFree_ = unmap; }

    [[nodiscard]] vk::DeviceMemory release() noexcept {
        unmapBeforeFree_ = false;
        return std::exchange(handle_, nullptr);
    }

    void reset() noexcept {
        if (!handle_ || !disp_) {
            handle_ = nullptr;
            unmapBeforeFree_ = false;
            return;
        }
        if (unmapBeforeFree_ && disp_->vkUnmapMemory) dev_.unmapMemory(handle_, *disp_);
        if (disp_->vkFreeMemory) {
            const vk::Optional<const vk::AllocationCallbacks> cb =
                alloc_ ? vk::Optional<const vk::AllocationCallbacks>{*alloc_} : nullptr;
            dev_.freeMemory(handle_, cb, *disp_);
        }
        handle_ = nullptr;
        unmapBeforeFree_ = false;
    }

private:
    vk::Device dev_;
    const VkLayerDispatch* disp_ = nullptr;
    vk::DeviceMemory handle_;
    std::optional<vk::AllocationCallbacks> alloc_;
    bool unmapBeforeFree_ = false;
};

[[nodiscard]] inline OwnedShaderModule createOwnedShaderModule(vk::Device dev,
                                                               const VkLayerDispatch& disp,
                                                               const CompiledShader& compiled) {
    if (!compiled || compiled->empty() || !disp.vkCreateShaderModule || !disp.vkDestroyShaderModule)
        return {};
    const vk::ShaderModuleCreateInfo ci{{}, compiled->size() * sizeof(uint32_t), compiled->data()};
    auto res = dev.createShaderModuleUnique(ci, nullptr, disp);
    return (res.result == vk::Result::eSuccess) ? std::move(res.value) : OwnedShaderModule{};
}

} // namespace vktuning
