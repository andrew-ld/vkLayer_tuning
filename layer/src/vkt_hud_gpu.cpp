// vkt_hud_gpu.cpp -- Vulkan 1.3 HUD host-image-copy upload & 1:1 dynamic-rendering compositor.
#include "vkt_hud_gpu.h"

#include <algorithm>
#include <array>
#include <ranges>
#include <span>
#include <utility>

#include "vkt_device.h"
#include "vkt_instance.h"
#include "vkt_shaders.h"
#include "vkt_shaders_macro.h"
#include "vkt_util.h"

namespace vktuning {

namespace {

bool hasRequiredHudDriverFns(const DriverFns& d) {
    return d.GetSwapchainImagesKHR && d.AllocateMemory && d.FreeMemory && d.CreateImage &&
           d.DestroyImage && d.BindImageMemory && d.GetImageMemoryRequirements &&
           d.CreateImageView && d.DestroyImageView && d.CreateShaderModule &&
           d.DestroyShaderModule && d.CreateDescriptorSetLayout && d.DestroyDescriptorSetLayout &&
           d.CreatePipelineLayout && d.DestroyPipelineLayout && d.CreateGraphicsPipelines &&
           d.DestroyPipeline && d.CopyMemoryToImageEXT && d.TransitionImageLayoutEXT &&
           d.CreateCommandPool && d.DestroyCommandPool && d.AllocateCommandBuffers &&
           d.BeginCommandBuffer && d.EndCommandBuffer && d.CreateSemaphore && d.DestroySemaphore &&
           d.WaitSemaphores && d.QueueSubmit2 && d.CmdPipelineBarrier2 && d.CmdBeginRendering &&
           d.CmdEndRendering && d.CmdBindPipeline && d.CmdPushDescriptorSetKHR &&
           d.CmdPushConstants && d.CmdSetViewport && d.CmdSetScissor && d.CmdDraw;
}

[[nodiscard]] std::optional<uint32_t>
findDeviceLocalMemoryType(const VkPhysicalDeviceMemoryProperties& memProps, uint32_t typeBits) {
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((typeBits & (1u << i)) &&
            (memProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0)
            return i;
    }
    return std::nullopt;
}

bool waitTimeline(DeviceState& ds, vk::Semaphore sem, uint64_t value) {
    if (!sem || value == 0) return true;
    const vk::SemaphoreWaitInfo wi{{}, 1, &sem, &value};
    return ds.vkDevice().waitSemaphores(wi, UINT64_MAX, ds.vkDisp) == vk::Result::eSuccess;
}

void destroyDevicePipelines(HudDeviceState& hud) VKT_REQUIRES(hud.pipelineMtx) {
    hud.pipelineLayout.reset();
    hud.descSetLayout.reset();
    hud.vertMod.reset();
    hud.fragMod.reset();
    hud.pipelineReady = false;
}

bool ensureDevicePipelinesLocked(DeviceState& ds, HudDeviceState& hud)
    VKT_REQUIRES(hud.pipelineMtx) {
    if (hud.pipelineReady) return true;

    const CompiledShader& vs = shaderHudVert();
    const CompiledShader& fs = shaderHudFrag();
    if (!vs || !fs) {
        logMsg(ds.cfg, "hud: runtime shader compilation failed (vert='{}', frag='{}')",
               vs ? std::string_view{} : std::string_view(vs.error()),
               fs ? std::string_view{} : std::string_view(fs.error()));
        return false;
    }

    hud.vertMod = createOwnedShaderModule(ds.vkDevice(), ds.vkDisp, vs);
    hud.fragMod = createOwnedShaderModule(ds.vkDevice(), ds.vkDisp, fs);
    if (!hud.vertMod || !hud.fragMod) {
        destroyDevicePipelines(hud);
        return false;
    }

    // Push-descriptor sampled image binding (samplerless texelFetch, zero VkSampler).
    const vk::DescriptorSetLayoutBinding binding{0, vk::DescriptorType::eSampledImage, 1,
                                                 vk::ShaderStageFlagBits::eFragment};
    const vk::DescriptorSetLayoutCreateInfo dslCi{
        vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptor, 1, &binding};
    auto dslRes = ds.vkDevice().createDescriptorSetLayoutUnique(dslCi, nullptr, ds.vkDisp);
    if (dslRes.result != vk::Result::eSuccess) {
        destroyDevicePipelines(hud);
        return false;
    }
    hud.descSetLayout = std::move(dslRes.value);

    const vk::PushConstantRange pcRange{vk::ShaderStageFlagBits::eVertex |
                                            vk::ShaderStageFlagBits::eFragment,
                                        0, sizeof(HudPushConstants)};
    const vk::DescriptorSetLayout dsl = *hud.descSetLayout;
    const vk::PipelineLayoutCreateInfo plCi{{}, 1, &dsl, 1, &pcRange};
    auto plRes = ds.vkDevice().createPipelineLayoutUnique(plCi, nullptr, ds.vkDisp);
    if (plRes.result != vk::Result::eSuccess) {
        destroyDevicePipelines(hud);
        return false;
    }
    hud.pipelineLayout = std::move(plRes.value);

    hud.pipelineReady = true;
    return true;
}

bool ensureHudTexture(DeviceState& ds, const HudDeviceState& hud, const HudSwapchainState& hsc,
                      HudTexture& tex, uint32_t width, uint32_t height, const HudPixelFormat& fmt)
    VKT_REQUIRES(hsc.mtx) {
    if (!waitTimeline(ds, hsc.timelineSem.get(), tex.lastUsedTimeline)) return false;

    if (tex.image && tex.width == width && tex.height == height && tex.format == fmt) return true;

    tex = HudTexture{};

    const vk::ImageCreateInfo ici{{},
                                  vk::ImageType::e2D,
                                  fmt.vkFormat,
                                  vk::Extent3D{width, height, 1},
                                  1,
                                  1,
                                  vk::SampleCountFlagBits::e1,
                                  vk::ImageTiling::eOptimal,
                                  vk::ImageUsageFlagBits::eSampled |
                                      vk::ImageUsageFlagBits::eHostTransfer,
                                  vk::SharingMode::eExclusive,
                                  {},
                                  vk::ImageLayout::eUndefined};
    auto imgRes = ds.vkDevice().createImageUnique(ici, nullptr, ds.vkDisp);
    if (imgRes.result != vk::Result::eSuccess) return false;
    tex.image = std::move(imgRes.value);

    const vk::MemoryRequirements req =
        ds.vkDevice().getImageMemoryRequirements(*tex.image, ds.vkDisp);
    const std::optional<uint32_t> memType =
        findDeviceLocalMemoryType(hud.memProps, req.memoryTypeBits);
    if (!memType) {
        tex = HudTexture{};
        return false;
    }

    auto memRes = ds.vkDevice().allocateMemoryUnique(vk::MemoryAllocateInfo{req.size, *memType},
                                                     nullptr, ds.vkDisp);
    if (memRes.result != vk::Result::eSuccess) {
        tex = HudTexture{};
        return false;
    }
    tex.mem = std::move(memRes.value);
    if (ds.vkDevice().bindImageMemory(*tex.image, *tex.mem, 0, ds.vkDisp) != vk::Result::eSuccess) {
        tex = HudTexture{};
        return false;
    }

    // Transition immediately on the host into SHADER_READ_ONLY_OPTIMAL for direct hostImageCopy.
    const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
    const vk::HostImageLayoutTransitionInfo trans{*tex.image, vk::ImageLayout::eUndefined,
                                                  vk::ImageLayout::eShaderReadOnlyOptimal,
                                                  colorRange};
    if (ds.vkDevice().transitionImageLayoutEXT(trans, ds.vkDisp) != vk::Result::eSuccess) {
        tex = HudTexture{};
        return false;
    }

    const vk::ImageViewCreateInfo ivci{{},           *tex.image,  vk::ImageViewType::e2D,
                                       fmt.vkFormat, fmt.swizzle, colorRange};
    auto ivRes = ds.vkDevice().createImageViewUnique(ivci, nullptr, ds.vkDisp);
    if (ivRes.result != vk::Result::eSuccess) {
        tex = HudTexture{};
        return false;
    }
    tex.view = std::move(ivRes.value);

    tex.width = width;
    tex.height = height;
    tex.format = fmt;
    tex.ready = false;
    return true;
}

void destroyCommandSlots(DeviceState& ds, HudSwapchainState& hsc) VKT_REQUIRES(hsc.mtx) {
    waitTimeline(ds, hsc.timelineSem.get(), hsc.timelineCounter);
    for (HudFrameSlot& sl : hsc.slots) {
        sl.doneSem.reset();
        sl.cmdBuf = nullptr;
        sl.submittedTimeline = 0;
    }
    hsc.cmdPool.reset();
    hsc.cmdQueueFamily.reset();
}

bool ensureCommandSlots(DeviceState& ds, HudSwapchainState& hsc, uint32_t queueFamily)
    VKT_REQUIRES(hsc.mtx) {
    if (hsc.cmdPool && hsc.cmdQueueFamily == queueFamily) return true;
    destroyCommandSlots(ds, hsc);

    auto cpRes = ds.vkDevice().createCommandPoolUnique(
        vk::CommandPoolCreateInfo{vk::CommandPoolCreateFlagBits::eResetCommandBuffer, queueFamily},
        nullptr, ds.vkDisp);
    if (cpRes.result != vk::Result::eSuccess) return false;
    hsc.cmdPool = std::move(cpRes.value);

    auto cbRes = ds.vkDevice().allocateCommandBuffers(
        vk::CommandBufferAllocateInfo{*hsc.cmdPool, vk::CommandBufferLevel::ePrimary,
                                      HudSwapchainState::kSlots},
        ds.vkDisp);
    if (cbRes.result != vk::Result::eSuccess || cbRes.value.size() < HudSwapchainState::kSlots) {
        destroyCommandSlots(ds, hsc);
        return false;
    }

    for (uint32_t i = 0; i < HudSwapchainState::kSlots; ++i) {
        // Stamp the loader dispatch table onto layer-owned command buffers so downstream layers
        // (such as validation layers) can resolve the parent VkDevice dispatch key.
        if (ds.setDeviceLoaderData &&
            ds.setDeviceLoaderData(ds.device, static_cast<VkCommandBuffer>(cbRes.value[i])) !=
                VK_SUCCESS) {
            destroyCommandSlots(ds, hsc);
            return false;
        }
        hsc.slots[i].cmdBuf = cbRes.value[i];
        auto semRes =
            ds.vkDevice().createSemaphoreUnique(vk::SemaphoreCreateInfo{}, nullptr, ds.vkDisp);
        if (semRes.result != vk::Result::eSuccess) {
            destroyCommandSlots(ds, hsc);
            return false;
        }
        hsc.slots[i].doneSem = std::move(semRes.value);
    }
    hsc.cmdQueueFamily = queueFamily;
    return true;
}

void destroySwapchainHudResources(DeviceState& ds, HudSwapchainState& hsc) VKT_REQUIRES(hsc.mtx) {
    destroyCommandSlots(ds, hsc);
    hsc.textures = {};
    hsc.timelineSem.reset();
    hsc.imageViews.clear();
    hsc.pipeline.reset();
}

bool buildSwapchainHudResources(DeviceState& ds, HudSwapchainState& hsc, vk::ShaderModule vertMod,
                                vk::ShaderModule fragMod, vk::PipelineLayout pipelineLayout)
    VKT_REQUIRES(hsc.mtx) {
    auto imgsRes = ds.vkDevice().getSwapchainImagesKHR(hsc.handle, ds.vkDisp);
    if (imgsRes.result != vk::Result::eSuccess || imgsRes.value.empty()) return false;
    hsc.images = std::move(imgsRes.value);

    // Single timeline semaphore tracks all in-flight command slots and ping-pong HUD textures.
    const vk::StructureChain<vk::SemaphoreCreateInfo, vk::SemaphoreTypeCreateInfo> tlChain{
        vk::SemaphoreCreateInfo{},
        vk::SemaphoreTypeCreateInfo{vk::SemaphoreType::eTimeline, 0},
    };
    auto tlRes = ds.vkDevice().createSemaphoreUnique(tlChain.get<vk::SemaphoreCreateInfo>(),
                                                     nullptr, ds.vkDisp);
    if (tlRes.result != vk::Result::eSuccess) return false;
    hsc.timelineSem = std::move(tlRes.value);

    // Vulkan 1.3 dynamic rendering pipeline (zero VkRenderPass / VkFramebuffer objects).
    const std::array<vk::PipelineShaderStageCreateInfo, 2> stages = {
        vk::PipelineShaderStageCreateInfo{{}, vk::ShaderStageFlagBits::eVertex, vertMod, "main"},
        vk::PipelineShaderStageCreateInfo{{}, vk::ShaderStageFlagBits::eFragment, fragMod, "main"},
    };
    const vk::PipelineVertexInputStateCreateInfo vi{};
    const vk::PipelineInputAssemblyStateCreateInfo ia{
        {}, vk::PrimitiveTopology::eTriangleStrip, vk::False};
    const vk::PipelineViewportStateCreateInfo vp{{}, 1, nullptr, 1, nullptr};
    vk::PipelineRasterizationStateCreateInfo rast{};
    rast.polygonMode = vk::PolygonMode::eFill;
    rast.cullMode = vk::CullModeFlagBits::eNone;
    rast.frontFace = vk::FrontFace::eClockwise;
    rast.lineWidth = 1.0f;
    const vk::PipelineMultisampleStateCreateInfo ms{{}, vk::SampleCountFlagBits::e1};

    // Premultiplied alpha blend preserving destination swapchain alpha for compositor transparency.
    const vk::PipelineColorBlendAttachmentState blendAtt{
        vk::True,
        vk::BlendFactor::eOne,
        vk::BlendFactor::eOneMinusSrcAlpha,
        vk::BlendOp::eAdd,
        vk::BlendFactor::eZero,
        vk::BlendFactor::eOne,
        vk::BlendOp::eAdd,
        vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
            vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA};
    const vk::PipelineColorBlendStateCreateInfo blend{
        {}, vk::False, vk::LogicOp::eCopy, 1, &blendAtt};

    constexpr std::array<vk::DynamicState, 2> dynStates = {vk::DynamicState::eViewport,
                                                           vk::DynamicState::eScissor};
    const vk::PipelineDynamicStateCreateInfo dyn{{}, dynStates};

    vk::StructureChain<vk::GraphicsPipelineCreateInfo, vk::PipelineRenderingCreateInfo> gpChain{
        vk::GraphicsPipelineCreateInfo{},
        vk::PipelineRenderingCreateInfo{0, 1, &hsc.swapchainFormat},
    };
    auto& gpci = gpChain.get<vk::GraphicsPipelineCreateInfo>();
    gpci.setStages(stages);
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vp;
    gpci.pRasterizationState = &rast;
    gpci.pMultisampleState = &ms;
    gpci.pColorBlendState = &blend;
    gpci.pDynamicState = &dyn;
    gpci.layout = pipelineLayout;

    auto plRes = ds.vkDevice().createGraphicsPipelineUnique(nullptr, gpci, nullptr, ds.vkDisp);
    if (plRes.result != vk::Result::eSuccess) return false;
    hsc.pipeline = std::move(plRes.value);

    const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
    hsc.imageViews.reserve(hsc.images.size());
    for (vk::Image img : hsc.images) {
        const vk::ImageViewCreateInfo ivci{
            {}, img, vk::ImageViewType::e2D, hsc.swapchainFormat, {}, colorRange};
        auto ivRes = ds.vkDevice().createImageViewUnique(ivci, nullptr, ds.vkDisp);
        if (ivRes.result != vk::Result::eSuccess) return false;
        hsc.imageViews.push_back(std::move(ivRes.value));
    }
    return true;
}

void pushPresentMetrics(DeviceState& ds, HudDeviceState& hud) {
    const MonoTime now = MonoClock::now();
    bool shouldPublish = false;
    HudMetricsSnapshot snap{};

    {
        auto m = hud.metrics.lock();
        if (m->lastPresent != MonoTime{} && now > m->lastPresent) {
            const Nanos dt = now - m->lastPresent;
            if (dt < kHudMaxValidFrametime) m->frametimeRing.push(dt);
        }
        m->lastPresent = now;

        const Nanos minPush = std::min<Nanos>(kHudMinMetricsPush, ds.cfg.hud.refresh / 2);
        if (m->lastMetricsPush == MonoTime{} || (now - m->lastMetricsPush) >= minPush) {
            m->lastMetricsPush = now;
            shouldPublish = true;
            const uint32_t n = m->frametimeRing.count();
            Nanos sum{0};
            uint32_t avgCount = 0;
            std::array<Nanos, HudDeviceState::kFrametimeWindow> sorted{};
            Nanos maxDt{0};
            Nanos jitterSum{0};
            Nanos prevDt{0};
            for (uint32_t i = 0; i < n; ++i) {
                const Nanos v = m->frametimeRing.fromNewest(n - 1 - i);
                sorted[i] = v;
                if (v > maxDt) maxDt = v;
                if (i > 0) jitterSum += std::chrono::abs(v - prevDt);
                prevDt = v;
                if (i + kHudFrametimeAvgWindow >= n) {
                    sum += v;
                    avgCount++;
                }
            }
            if (avgCount > 0 && sum > Nanos::zero()) {
                snap.frametime = sum / avgCount;
                snap.fps = periodToHz(snap.frametime);
            }
            if (n > 0) {
                std::ranges::sort(std::span(sorted).first(n));
                const uint32_t p99Idx = std::min<uint32_t>((n * kP99Percentile) / 100, n - 1);
                snap.frametimeP99 = sorted[p99Idx];
                snap.frametimeMax = maxDt;
                if (n > 1) snap.frametimeJitter = jitterSum / (n - 1);
            }
        }
    }

    if (!shouldPublish) return;

    if (const auto ps = dGetPacerStats(ds)) {
        snap.hasPacer = true;
        snap.pacer = *ps;
    }

    const Stats& st = ds.stats;
    uint64_t memAllocs = 0;
    uint64_t sparseOpsIn = 0;
    uint64_t sparseOpsDropped = 0;
    for (const HotStatStripe& s : st.hot) {
        memAllocs += loadRelaxed(s.memAllocs);
        sparseOpsIn += loadRelaxed(s.sparseOpsIn);
        sparseOpsDropped += loadRelaxed(s.sparseOpsDropped);
    }

    const uint64_t hostAllocs = loadRelaxed(st.memHostAllocs);
    const uint64_t hostHits = loadRelaxed(st.memHostPoolHits);
    snap.mem.total = subSat(memAllocs, hostAllocs);
    snap.mem.hits = subSat(loadRelaxed(st.memPoolHits), hostHits);
    snap.mem.cached = loadRelaxed(ds.mem.quarantineBytes) >> 20u;
    snap.mem.peak = loadRelaxed(st.memPoolPeakBytes) >> 20u;
    snap.mem.inMegabytes = true;

    snap.sparse.total = sparseOpsIn;
    snap.sparse.hits = sparseOpsDropped;
    snap.sparse.cached = loadRelaxed(ds.sparse.retainedBytesAtomic) >> 20u;
    snap.sparse.peak = loadRelaxed(st.sparseRetainedPeakBytes) >> 20u;
    snap.sparse.inMegabytes = true;

    snap.resource.total = loadRelaxed(st.resCreates);
    snap.resource.hits = loadRelaxed(st.resCacheHits);
    snap.resource.cached = loadRelaxed(st.resCached);
    snap.resource.peak = loadRelaxed(st.resCachedPeak);
    snap.resource.inMegabytes = false;

    snap.hasCacheStats = ds.cfg.sparse.enabled &&
                         (snap.mem.total > 0 || snap.sparse.total > 0 || snap.resource.total > 0);

    snap.host.total = hostAllocs;
    snap.host.hits = hostHits;
    snap.host.cached = loadRelaxed(ds.mem.hostPoolBytes) >> 20u;
    snap.host.peak = loadRelaxed(st.memHostPeakBytes) >> 20u;
    snap.host.inMegabytes = true;
    snap.hasHostStats = ds.cfg.hostPool.enabled && (snap.host.hits > 0 || snap.host.cached > 0);

    snap.hostMaps = loadRelaxed(st.memMaps);
    snap.hostMapHits = loadRelaxed(st.memMapHits);
    snap.hostUnmapSkipped = loadRelaxed(st.memUnmapSkipped);
    snap.hasMapStats = ds.cfg.hostPool.enabled && (snap.hostMaps > 0 || snap.hostUnmapSkipped > 0);

    snap.fence.total = loadRelaxed(st.fenceCreates);
    snap.fence.hits = loadRelaxed(st.fencePoolHits);
    snap.fence.cached = loadRelaxed(ds.sync.fencePoolCount);
    snap.fence.peak = loadRelaxed(st.fencePoolPeak);
    snap.fence.inMegabytes = false;
    snap.hasFenceStats = ds.cfg.fencePool.enabled && (snap.fence.hits > 0 || snap.fence.cached > 0);

    hud.renderThread.updateMetrics(snap);
}

void cmdTransitionSwapchainImage(DeviceState& ds, vk::CommandBuffer cmdBuf, vk::Image image,
                                 vk::PipelineStageFlags2 srcStage, vk::AccessFlags2 srcAccess,
                                 vk::PipelineStageFlags2 dstStage, vk::AccessFlags2 dstAccess,
                                 vk::ImageLayout oldLayout, vk::ImageLayout newLayout) {
    const vk::ImageMemoryBarrier2 barrier{
        srcStage,
        srcAccess,
        dstStage,
        dstAccess,
        oldLayout,
        newLayout,
        vk::QueueFamilyIgnored,
        vk::QueueFamilyIgnored,
        image,
        vk::ImageSubresourceRange{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}};
    const vk::DependencyInfo dep{{}, {}, {}, barrier};
    cmdBuf.pipelineBarrier2(dep, ds.vkDisp);
}

bool hostImageCopyOptimalDeviceAccess(const LayerInstance& li, VkPhysicalDevice phys,
                                      vk::Format fmt) {
    if (!li.drv.GetPhysicalDeviceImageFormatProperties2) return false;
    VkPhysicalDeviceImageFormatInfo2 info{};
    info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
    info.format = static_cast<VkFormat>(fmt);
    info.type = VK_IMAGE_TYPE_2D;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_HOST_TRANSFER_BIT;

    VkHostImageCopyDevicePerformanceQuery perf{};
    perf.sType = VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY;
    VkImageFormatProperties2 props{};
    props.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
    props.pNext = &perf;
    return li.drv.GetPhysicalDeviceImageFormatProperties2(phys, &info, &props) == VK_SUCCESS &&
           perf.optimalDeviceAccess == VK_TRUE;
}

} // namespace

void hudDeviceInit(DeviceState& ds, LayerInstance& li) {
    if (!ds.cfg.hud.enabled) return;
    if (!hasRequiredHudDriverFns(ds.drv) || !li.drv.GetPhysicalDeviceFormatProperties2 ||
        !li.drv.GetPhysicalDeviceImageFormatProperties2 ||
        !li.drv.GetPhysicalDeviceMemoryProperties) {
        logMsg(ds.cfg,
               "hud skipped: missing Vulkan 1.3 / hostImageCopy / pushDescriptor entry points");
        return;
    }

    auto hud = std::make_unique<HudDeviceState>();
    li.drv.GetPhysicalDeviceMemoryProperties(ds.phys, &hud->memProps);
    hud->input = &li.hudInput;
    hud->supported.store(true, std::memory_order_release);
    ds.hud = std::move(hud);
}

void hudDeviceDestroy(DeviceState& ds) {
    if (!ds.hud) return;
    HudDeviceState& hud = *ds.hud;

    hud.renderThread.stop();
    if (ds.drv.DeviceWaitIdle) ds.drv.DeviceWaitIdle(ds.device);

    std::vector<std::shared_ptr<HudSwapchainState>> remaining;
    {
        auto scMap = hud.swapchains.lock();
        remaining.reserve(scMap->size());
        std::ranges::transform(*scMap, std::back_inserter(remaining),
                               [](auto& kv) { return std::move(kv.second); });
        scMap->clear();
    }
    for (const auto& hsc : remaining) {
        if (!hsc) continue;
        TaggedLock scLk(hsc->mtx);
        hsc->destroyed = true;
        destroySwapchainHudResources(ds, *hsc);
    }

    {
        TaggedLock plLk(hud.pipelineMtx);
        destroyDevicePipelines(hud);
    }
    ds.hud.reset();
}

void hudPatchSwapchainUsage(DeviceState& ds, LayerInstance* li, VkSwapchainCreateInfoKHR& ci) {
    if (!ds.hud || !ds.hud->supported.load(std::memory_order_acquire)) return;
    if ((ci.imageUsage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0) return;
    if (!li || !li->drv.GetPhysicalDeviceSurfaceCapabilitiesKHR || ci.surface == VK_NULL_HANDLE)
        return;

    VkSurfaceCapabilitiesKHR caps{};
    if (li->drv.GetPhysicalDeviceSurfaceCapabilitiesKHR(ds.phys, ci.surface, &caps) == VK_SUCCESS &&
        (caps.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0) {
        ci.imageUsage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    }
}

void hudSwapchainCreate(DeviceState& ds, LayerInstance* li, const VkSwapchainCreateInfoKHR* ci,
                        VkSwapchainKHR swapchain) {
    if (!ds.hud || !ds.hud->supported.load(std::memory_order_acquire) || !ci ||
        swapchain == VK_NULL_HANDLE)
        return;
    if ((ci->imageUsage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) == 0) return;
    if (ci->imageExtent.width == 0 || ci->imageExtent.height == 0) return;
    if (!li || !li->drv.GetPhysicalDeviceFormatProperties2) return;

    const auto scFormat = static_cast<vk::Format>(ci->imageFormat);
    const auto scColorSpace = static_cast<vk::ColorSpaceKHR>(ci->imageColorSpace);
    const HudPixelFormat hudFmt = selectOptimalHudFormat(li->drv.GetPhysicalDeviceFormatProperties2,
                                                         ds.phys, scFormat, scColorSpace);
    if (!hudFmt.valid || !hostImageCopyOptimalDeviceAccess(*li, ds.phys, hudFmt.vkFormat)) {
        logMsg(ds.cfg,
               "hud: disabled on swapchain (no optimal host-transfer format for fmt={}, cs={})",
               std::to_underlying(ci->imageFormat), std::to_underlying(ci->imageColorSpace));
        return;
    }

    HudDeviceState& hud = *ds.hud;
    bool pipelineOk = false;
    vk::ShaderModule vertMod;
    vk::ShaderModule fragMod;
    vk::PipelineLayout pipelineLayout;
    {
        TaggedLock lk(hud.pipelineMtx);
        pipelineOk = ensureDevicePipelinesLocked(ds, hud);
        if (pipelineOk) {
            vertMod = *hud.vertMod;
            fragMod = *hud.fragMod;
            pipelineLayout = *hud.pipelineLayout;
        } else {
            hud.supported.store(false, std::memory_order_release);
        }
    }
    if (!pipelineOk) {
        hud.renderThread.stop();
        return;
    }

    auto hsc = std::make_shared<HudSwapchainState>();
    hsc->handle = vk::SwapchainKHR{swapchain};
    hsc->extent = vk::Extent2D{ci->imageExtent};
    hsc->swapchainFormat = scFormat;
    hsc->swapchainColorSpace = scColorSpace;
    hsc->hudFormat = hudFmt;
    hsc->pipelineLayout = pipelineLayout;
    {
        TaggedLock hscLk(hsc->mtx);
        if (!buildSwapchainHudResources(ds, *hsc, vertMod, fragMod, pipelineLayout)) {
            destroySwapchainHudResources(ds, *hsc);
            return;
        }
    }

    (*hud.swapchains.lock())[keyOf(swapchain)] = std::move(hsc);

    HudRenderTarget target{};
    target.displayWidth = ci->imageExtent.width;
    target.displayHeight = ci->imageExtent.height;
    target.format = hudFmt;
    target.opacity = ds.cfg.hud.opacity;
    hud.renderThread.setTarget(target);

    logMsg(ds.cfg,
           "hud: ready on swapchain {:#x} ({}x{}, hudFmt={}, opacity={:.2f}, key={} to toggle)",
           keyOf(swapchain), ci->imageExtent.width, ci->imageExtent.height,
           hudFormatName(hudFmt.vkFormat), ds.cfg.hud.opacity, ds.cfg.hud.toggleKey);
}

void hudSwapchainDestroy(DeviceState& ds, VkSwapchainKHR swapchain) {
    if (!ds.hud || swapchain == VK_NULL_HANDLE) return;
    std::shared_ptr<HudSwapchainState> hsc;
    {
        auto scMap = ds.hud->swapchains.lock();
        auto it = scMap->find(keyOf(swapchain));
        if (it == scMap->end()) return;
        hsc = std::move(it->second);
        scMap->erase(it);
    }
    if (hsc) {
        TaggedLock scLk(hsc->mtx);
        hsc->destroyed = true;
        destroySwapchainHudResources(ds, *hsc);
    }
}

VkSemaphore hudCompositePresent(DeviceState& ds, VkQueue queue, uint32_t queueFamily,
                                const VkPresentInfoKHR* pPresentInfo) {
    if (!ds.hud || !ds.hud->supported.load(std::memory_order_acquire) || !pPresentInfo ||
        pPresentInfo->swapchainCount == 0)
        return VK_NULL_HANDLE;
    if (queueFamily >= ds.queueFamilyFlags.size() ||
        (ds.queueFamilyFlags[queueFamily] & VK_QUEUE_GRAPHICS_BIT) == 0)
        return VK_NULL_HANDLE;

    HudDeviceState& hud = *ds.hud;
    if (hud.input) hud.input->poll();
    const bool visible = hud.input && hud.input->isVisible();
    if (!visible) {
        if (hud.lastVisible.exchange(false, std::memory_order_acq_rel)) {
            hud.renderThread.setActive(false);
            auto m = hud.metrics.lock();
            m->lastPresent = MonoTime{};
            m->lastMetricsPush = MonoTime{};
        }
        return VK_NULL_HANDLE;
    }
    if (!hud.lastVisible.exchange(true, std::memory_order_acq_rel)) {
        if (!hud.renderThread.running())
            hud.renderThread.start(ds.cfg.hud.refresh);
        else
            hud.renderThread.setActive(true);
    }
    if (!hud.renderThread.running()) return VK_NULL_HANDLE;
    pushPresentMetrics(ds, hud);

    if (pPresentInfo->swapchainCount != 1) return VK_NULL_HANDLE;
    const VkSwapchainKHR swapchain = pPresentInfo->pSwapchains[0];
    const uint32_t imageIndex = pPresentInfo->pImageIndices[0];

    std::shared_ptr<HudSwapchainState> hsc;
    {
        auto scMap = hud.swapchains.lock();
        auto it = scMap->find(keyOf(swapchain));
        if (it == scMap->end()) return VK_NULL_HANDLE;
        hsc = it->second;
    }

    HudSwapchainState& sc = *hsc;
    TaggedLock scLk(sc.mtx);
    if (sc.destroyed || imageIndex >= sc.imageViews.size()) return VK_NULL_HANDLE;
    auto disableSwapchainHud = [&]() VKT_REQUIRES(sc.mtx) {
        sc.destroyed = true;
        destroySwapchainHudResources(ds, sc);
        return VK_NULL_HANDLE;
    };
    if (!ensureCommandSlots(ds, sc, queueFamily)) return disableSwapchainHud();

    // Upload any newly rendered HUD frame directly into the idle ping-pong texture via
    // hostImageCopy (zero staging buffer, zero GPU copy pass, zero upload barriers).
    if (const auto lease = hud.renderThread.tryAcquireLatest(sc.lastUploadedSeq)) {
        const HudRenderedFrame& newFrame = **lease;
        const bool uploadNew =
            newFrame.width > 0 && newFrame.height > 0 && !newFrame.pixels.empty() &&
            newFrame.displayWidth == sc.extent.width &&
            newFrame.displayHeight == sc.extent.height && newFrame.format == sc.hudFormat;
        if (uploadNew) {
            const uint32_t nextIdx = sc.textures[sc.activeTex].ready
                                         ? ((sc.activeTex + 1) % HudSwapchainState::kTextures)
                                         : sc.activeTex;
            HudTexture& dstTex = sc.textures[nextIdx];
            if (!ensureHudTexture(ds, hud, sc, dstTex, newFrame.width, newFrame.height,
                                  newFrame.format))
                return disableSwapchainHud();

            const vk::MemoryToImageCopy region{
                newFrame.pixels.data(),
                0,
                0,
                vk::ImageSubresourceLayers{vk::ImageAspectFlagBits::eColor, 0, 0, 1},
                vk::Offset3D{0, 0, 0},
                vk::Extent3D{dstTex.width, dstTex.height, 1}};
            const vk::CopyMemoryToImageInfo copyInfo{
                {}, *dstTex.image, vk::ImageLayout::eShaderReadOnlyOptimal, 1, &region};
            if (ds.vkDevice().copyMemoryToImageEXT(copyInfo, ds.vkDisp) != vk::Result::eSuccess)
                return disableSwapchainHud();

            dstTex.ready = true;
            sc.activeTex = nextIdx;
            sc.hudOffsetX = newFrame.offsetX;
            sc.hudOffsetY = newFrame.offsetY;
            sc.lastUploadedSeq = newFrame.seq;
        }
    }

    HudTexture& curTex = sc.textures[sc.activeTex];
    if (!curTex.ready) return VK_NULL_HANDLE;

    HudFrameSlot& slot = sc.slots[sc.slotIndex];
    if (!waitTimeline(ds, sc.timelineSem.get(), slot.submittedTimeline)) return VK_NULL_HANDLE;

    const vk::CommandBufferBeginInfo cbbi{vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
    if (slot.cmdBuf.begin(cbbi, ds.vkDisp) != vk::Result::eSuccess) return VK_NULL_HANDLE;

    const vk::Image swapImg = sc.images[imageIndex];
    cmdTransitionSwapchainImage(
        ds, slot.cmdBuf, swapImg, vk::PipelineStageFlagBits2::eColorAttachmentOutput,
        vk::AccessFlagBits2::eNone, vk::PipelineStageFlagBits2::eColorAttachmentOutput,
        vk::AccessFlagBits2::eColorAttachmentRead | vk::AccessFlagBits2::eColorAttachmentWrite,
        vk::ImageLayout::ePresentSrcKHR, vk::ImageLayout::eColorAttachmentOptimal);

    vk::RenderingAttachmentInfo colorAtt{};
    colorAtt.imageView = *sc.imageViews[imageIndex];
    colorAtt.imageLayout = vk::ImageLayout::eColorAttachmentOptimal;
    colorAtt.loadOp = vk::AttachmentLoadOp::eLoad;
    colorAtt.storeOp = vk::AttachmentStoreOp::eStore;

    const vk::RenderingInfo rendInfo{{}, vk::Rect2D{{0, 0}, sc.extent}, 1, 0, 1, &colorAtt};
    slot.cmdBuf.beginRendering(rendInfo, ds.vkDisp);

    slot.cmdBuf.bindPipeline(vk::PipelineBindPoint::eGraphics, *sc.pipeline, ds.vkDisp);

    const vk::DescriptorImageInfo dii{nullptr, *curTex.view,
                                      vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::WriteDescriptorSet wds{};
    wds.dstBinding = 0;
    wds.descriptorCount = 1;
    wds.descriptorType = vk::DescriptorType::eSampledImage;
    wds.pImageInfo = &dii;
    slot.cmdBuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eGraphics, sc.pipelineLayout, 0, wds,
                                     ds.vkDisp);

    const auto extentW = static_cast<float>(sc.extent.width);
    const auto extentH = static_cast<float>(sc.extent.height);
    const vk::Viewport vp{0.0f, 0.0f, extentW, extentH, 0.0f, 1.0f};
    slot.cmdBuf.setViewport(0, vp, ds.vkDisp);

    const int32_t scX =
        std::clamp<int32_t>(sc.hudOffsetX, 0, static_cast<int32_t>(sc.extent.width));
    const int32_t scY =
        std::clamp<int32_t>(sc.hudOffsetY, 0, static_cast<int32_t>(sc.extent.height));
    const vk::Rect2D scissor{
        {scX, scY},
        {std::min<uint32_t>(curTex.width, sc.extent.width - static_cast<uint32_t>(scX)),
         std::min<uint32_t>(curTex.height, sc.extent.height - static_cast<uint32_t>(scY))}};
    slot.cmdBuf.setScissor(0, scissor, ds.vkDisp);

    HudPushConstants pc{};
    pc.offsetX = sc.hudOffsetX;
    pc.offsetY = sc.hudOffsetY;
    pc.width = static_cast<int32_t>(curTex.width);
    pc.height = static_cast<int32_t>(curTex.height);
    pc.invScreenW = 1.0f / extentW;
    pc.invScreenH = 1.0f / extentH;
    slot.cmdBuf.pushConstants<HudPushConstants>(
        sc.pipelineLayout, vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment, 0,
        pc, ds.vkDisp);

    slot.cmdBuf.draw(4, 1, 0, 0, ds.vkDisp);
    slot.cmdBuf.endRendering(ds.vkDisp);

    cmdTransitionSwapchainImage(
        ds, slot.cmdBuf, swapImg, vk::PipelineStageFlagBits2::eColorAttachmentOutput,
        vk::AccessFlagBits2::eColorAttachmentWrite, vk::PipelineStageFlagBits2::eNone,
        vk::AccessFlagBits2::eNone, vk::ImageLayout::eColorAttachmentOptimal,
        vk::ImageLayout::ePresentSrcKHR);

    if (slot.cmdBuf.end(ds.vkDisp) != vk::Result::eSuccess) return disableSwapchainHud();

    slot.waitSemScratch.resize(pPresentInfo->waitSemaphoreCount);
    for (uint32_t i = 0; i < pPresentInfo->waitSemaphoreCount; ++i) {
        slot.waitSemScratch[i] =
            vk::SemaphoreSubmitInfo{vk::Semaphore{pPresentInfo->pWaitSemaphores[i]}, 0,
                                    vk::PipelineStageFlagBits2::eColorAttachmentOutput, 0};
    }

    const vk::CommandBufferSubmitInfo cmdInfo{slot.cmdBuf};
    const uint64_t nextTimelineVal = sc.timelineCounter + 1;
    const std::array<vk::SemaphoreSubmitInfo, 2> sigSems = {
        vk::SemaphoreSubmitInfo{*slot.doneSem, 0,
                                vk::PipelineStageFlagBits2::eColorAttachmentOutput, 0},
        vk::SemaphoreSubmitInfo{*sc.timelineSem, nextTimelineVal,
                                vk::PipelineStageFlagBits2::eAllCommands, 0},
    };

    const vk::SubmitInfo2 si{{}, slot.waitSemScratch, cmdInfo, sigSems};

    // Submit directly to driver queue so HUD work does not pollute GPU timestamp/busy telemetry.
    if (vk::Queue{queue}.submit2(si, nullptr, ds.vkDisp) != vk::Result::eSuccess)
        return disableSwapchainHud();

    sc.timelineCounter = nextTimelineVal;
    slot.submittedTimeline = nextTimelineVal;
    curTex.lastUsedTimeline = nextTimelineVal;
    sc.slotIndex = (sc.slotIndex + 1) % HudSwapchainState::kSlots;
    return static_cast<VkSemaphore>(*slot.doneSem);
}

} // namespace vktuning
