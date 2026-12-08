// vkt_hud_gpu.cpp -- Vulkan 1.3 HUD host-image-copy upload & 1:1 dynamic-rendering compositor.
#include "vkt_hud_gpu.h"

#include <algorithm>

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

uint32_t findDeviceLocalMemoryType(const VkPhysicalDeviceMemoryProperties& memProps,
                                   uint32_t typeBits) {
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((typeBits & (1u << i)) &&
            (memProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0)
            return i;
    }
    return UINT32_MAX;
}

bool waitTimeline(DeviceState* ds, VkSemaphore sem, uint64_t value) {
    if (sem == VK_NULL_HANDLE || value == 0) return true;
    VkSemaphoreWaitInfo wi{};
    wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wi.semaphoreCount = 1;
    wi.pSemaphores = &sem;
    wi.pValues = &value;
    return ds->drv.WaitSemaphores(ds->device, &wi, UINT64_MAX) == VK_SUCCESS;
}

void destroyDevicePipelines(DeviceState* ds, HudDeviceState* hud) {
    if (hud->pipelineLayout != VK_NULL_HANDLE) {
        ds->drv.DestroyPipelineLayout(ds->device, hud->pipelineLayout, nullptr);
        hud->pipelineLayout = VK_NULL_HANDLE;
    }
    if (hud->descSetLayout != VK_NULL_HANDLE) {
        ds->drv.DestroyDescriptorSetLayout(ds->device, hud->descSetLayout, nullptr);
        hud->descSetLayout = VK_NULL_HANDLE;
    }
    if (hud->vertMod != VK_NULL_HANDLE) {
        ds->drv.DestroyShaderModule(ds->device, hud->vertMod, nullptr);
        hud->vertMod = VK_NULL_HANDLE;
    }
    if (hud->fragMod != VK_NULL_HANDLE) {
        ds->drv.DestroyShaderModule(ds->device, hud->fragMod, nullptr);
        hud->fragMod = VK_NULL_HANDLE;
    }
    hud->pipelineReady = false;
}

bool ensureDevicePipelinesLocked(DeviceState* ds, HudDeviceState* hud) {
    if (hud->pipelineReady) return true;

    const CompiledShader& vs = shaderHudVert();
    const CompiledShader& fs = shaderHudFrag();
    if (!vs.valid || !fs.valid) {
        logMsg(ds->cfg, "hud: runtime shader compilation failed (vert='%s', frag='%s')",
               vs.error.c_str(), fs.error.c_str());
        return false;
    }

    hud->vertMod = createShaderModule(ds->drv.CreateShaderModule, ds->device, vs);
    hud->fragMod = createShaderModule(ds->drv.CreateShaderModule, ds->device, fs);
    if (hud->vertMod == VK_NULL_HANDLE || hud->fragMod == VK_NULL_HANDLE) {
        destroyDevicePipelines(ds, hud);
        return false;
    }

    // Push-descriptor sampled image binding (samplerless texelFetch, zero VkSampler).
    VkDescriptorSetLayoutBinding binding{};
    binding.binding = 0;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo dslCi{};
    dslCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslCi.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT;
    dslCi.bindingCount = 1;
    dslCi.pBindings = &binding;
    if (ds->drv.CreateDescriptorSetLayout(ds->device, &dslCi, nullptr, &hud->descSetLayout) !=
        VK_SUCCESS) {
        destroyDevicePipelines(ds, hud);
        return false;
    }

    VkPushConstantRange pcRange{};
    pcRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pcRange.offset = 0;
    pcRange.size = sizeof(HudPushConstants);

    VkPipelineLayoutCreateInfo plCi{};
    plCi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plCi.setLayoutCount = 1;
    plCi.pSetLayouts = &hud->descSetLayout;
    plCi.pushConstantRangeCount = 1;
    plCi.pPushConstantRanges = &pcRange;
    if (ds->drv.CreatePipelineLayout(ds->device, &plCi, nullptr, &hud->pipelineLayout) !=
        VK_SUCCESS) {
        destroyDevicePipelines(ds, hud);
        return false;
    }

    hud->pipelineReady = true;
    return true;
}

void destroyHudTexture(DeviceState* ds, HudTexture& tex) {
    if (tex.view != VK_NULL_HANDLE) {
        ds->drv.DestroyImageView(ds->device, tex.view, nullptr);
        tex.view = VK_NULL_HANDLE;
    }
    if (tex.image != VK_NULL_HANDLE) {
        ds->drv.DestroyImage(ds->device, tex.image, nullptr);
        tex.image = VK_NULL_HANDLE;
    }
    if (tex.mem != VK_NULL_HANDLE) {
        ds->drv.FreeMemory(ds->device, tex.mem, nullptr);
        tex.mem = VK_NULL_HANDLE;
    }
    tex.width = 0;
    tex.height = 0;
    tex.format = HudPixelFormat{};
    tex.lastUsedTimeline = 0;
    tex.ready = false;
}

bool ensureHudTexture(DeviceState* ds, const HudDeviceState* hud, HudSwapchainState* hsc,
                      HudTexture& tex, uint32_t width, uint32_t height, const HudPixelFormat& fmt) {
    if (!waitTimeline(ds, hsc->timelineSem, tex.lastUsedTimeline)) return false;

    if (tex.image != VK_NULL_HANDLE && tex.width == width && tex.height == height &&
        tex.format == fmt)
        return true;

    destroyHudTexture(ds, tex);

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt.vkFormat;
    ici.extent = {width, height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_HOST_TRANSFER_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (ds->drv.CreateImage(ds->device, &ici, nullptr, &tex.image) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    ds->drv.GetImageMemoryRequirements(ds->device, tex.image, &req);
    const uint32_t memType = findDeviceLocalMemoryType(hud->memProps, req.memoryTypeBits);
    if (memType == UINT32_MAX) {
        destroyHudTexture(ds, tex);
        return false;
    }

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = memType;
    if (ds->drv.AllocateMemory(ds->device, &mai, nullptr, &tex.mem) != VK_SUCCESS ||
        ds->drv.BindImageMemory(ds->device, tex.image, tex.mem, 0) != VK_SUCCESS) {
        destroyHudTexture(ds, tex);
        return false;
    }

    // Transition immediately on the host into SHADER_READ_ONLY_OPTIMAL for direct hostImageCopy.
    VkHostImageLayoutTransitionInfo trans{};
    trans.sType = VK_STRUCTURE_TYPE_HOST_IMAGE_LAYOUT_TRANSITION_INFO;
    trans.image = tex.image;
    trans.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    trans.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    trans.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (ds->drv.TransitionImageLayoutEXT(ds->device, 1, &trans) != VK_SUCCESS) {
        destroyHudTexture(ds, tex);
        return false;
    }

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = tex.image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = fmt.vkFormat;
    ivci.components = fmt.swizzle;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (ds->drv.CreateImageView(ds->device, &ivci, nullptr, &tex.view) != VK_SUCCESS) {
        destroyHudTexture(ds, tex);
        return false;
    }

    tex.width = width;
    tex.height = height;
    tex.format = fmt;
    tex.ready = false;
    return true;
}

void destroyCommandSlots(DeviceState* ds, HudSwapchainState* hsc) {
    waitTimeline(ds, hsc->timelineSem, hsc->timelineCounter);
    for (HudFrameSlot& sl : hsc->slots) {
        if (sl.doneSem != VK_NULL_HANDLE) {
            ds->drv.DestroySemaphore(ds->device, sl.doneSem, nullptr);
            sl.doneSem = VK_NULL_HANDLE;
        }
        sl.cmdBuf = VK_NULL_HANDLE;
        sl.submittedTimeline = 0;
    }
    if (hsc->cmdPool != VK_NULL_HANDLE) {
        ds->drv.DestroyCommandPool(ds->device, hsc->cmdPool, nullptr);
        hsc->cmdPool = VK_NULL_HANDLE;
    }
    hsc->cmdQueueFamily = UINT32_MAX;
}

bool ensureCommandSlots(DeviceState* ds, HudSwapchainState* hsc, uint32_t queueFamily) {
    if (hsc->cmdPool != VK_NULL_HANDLE && hsc->cmdQueueFamily == queueFamily) return true;
    destroyCommandSlots(ds, hsc);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = queueFamily;
    if (ds->drv.CreateCommandPool(ds->device, &cpci, nullptr, &hsc->cmdPool) != VK_SUCCESS)
        return false;

    VkCommandBuffer cbs[HudSwapchainState::kSlots]{};
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = hsc->cmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = HudSwapchainState::kSlots;
    if (ds->drv.AllocateCommandBuffers(ds->device, &cbai, cbs) != VK_SUCCESS) {
        destroyCommandSlots(ds, hsc);
        return false;
    }

    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    for (uint32_t i = 0; i < HudSwapchainState::kSlots; ++i) {
        // Stamp the loader dispatch table onto layer-owned command buffers so downstream layers
        // (such as validation layers) can resolve the parent VkDevice dispatch key.
        if (ds->setDeviceLoaderData && ds->setDeviceLoaderData(ds->device, cbs[i]) != VK_SUCCESS) {
            destroyCommandSlots(ds, hsc);
            return false;
        }
        hsc->slots[i].cmdBuf = cbs[i];
        if (ds->drv.CreateSemaphore(ds->device, &sci, nullptr, &hsc->slots[i].doneSem) !=
            VK_SUCCESS) {
            destroyCommandSlots(ds, hsc);
            return false;
        }
    }
    hsc->cmdQueueFamily = queueFamily;
    return true;
}

void destroySwapchainHudResources(DeviceState* ds, HudSwapchainState* hsc) {
    if (!hsc) return;
    destroyCommandSlots(ds, hsc);
    for (HudTexture& tex : hsc->textures)
        destroyHudTexture(ds, tex);
    if (hsc->timelineSem != VK_NULL_HANDLE) {
        ds->drv.DestroySemaphore(ds->device, hsc->timelineSem, nullptr);
        hsc->timelineSem = VK_NULL_HANDLE;
    }
    for (VkImageView iv : hsc->imageViews) {
        if (iv != VK_NULL_HANDLE) ds->drv.DestroyImageView(ds->device, iv, nullptr);
    }
    hsc->imageViews.clear();
    if (hsc->pipeline != VK_NULL_HANDLE) {
        ds->drv.DestroyPipeline(ds->device, hsc->pipeline, nullptr);
        hsc->pipeline = VK_NULL_HANDLE;
    }
}

bool buildSwapchainHudResources(DeviceState* ds, HudDeviceState* hud, HudSwapchainState* hsc) {
    if (!vkEnumerate(
            [&](uint32_t* n, VkImage* p) {
                return ds->drv.GetSwapchainImagesKHR(ds->device, hsc->handle, n, p);
            },
            &hsc->images))
        return false;

    // Single timeline semaphore tracks all in-flight command slots and ping-pong HUD textures.
    VkSemaphoreTypeCreateInfo tlType{};
    tlType.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    tlType.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    tlType.initialValue = 0;
    VkSemaphoreCreateInfo tlCi{};
    tlCi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    tlCi.pNext = &tlType;
    if (ds->drv.CreateSemaphore(ds->device, &tlCi, nullptr, &hsc->timelineSem) != VK_SUCCESS)
        return false;

    // Vulkan 1.3 dynamic rendering pipeline (zero VkRenderPass / VkFramebuffer objects).
    VkPipelineRenderingCreateInfo rendCi{};
    rendCi.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendCi.colorAttachmentCount = 1;
    rendCi.pColorAttachmentFormats = &hsc->swapchainFormat;

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = hud->vertMod;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = hud->fragMod;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;

    VkPipelineViewportStateCreateInfo vp{};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rast{};
    rast.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rast.polygonMode = VK_POLYGON_MODE_FILL;
    rast.cullMode = VK_CULL_MODE_NONE;
    rast.frontFace = VK_FRONT_FACE_CLOCKWISE;
    rast.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    // Premultiplied alpha blend preserving destination swapchain alpha for compositor transparency.
    VkPipelineColorBlendAttachmentState blendAtt{};
    blendAtt.blendEnable = VK_TRUE;
    blendAtt.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    blendAtt.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blendAtt.colorBlendOp = VK_BLEND_OP_ADD;
    blendAtt.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    blendAtt.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    blendAtt.alphaBlendOp = VK_BLEND_OP_ADD;
    blendAtt.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                              VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo blend{};
    blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend.attachmentCount = 1;
    blend.pAttachments = &blendAtt;

    const VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dynStates;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext = &rendCi;
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vp;
    gpci.pRasterizationState = &rast;
    gpci.pMultisampleState = &ms;
    gpci.pColorBlendState = &blend;
    gpci.pDynamicState = &dyn;
    gpci.layout = hud->pipelineLayout;
    gpci.renderPass = VK_NULL_HANDLE;
    gpci.subpass = 0;
    if (ds->drv.CreateGraphicsPipelines(ds->device, VK_NULL_HANDLE, 1, &gpci, nullptr,
                                        &hsc->pipeline) != VK_SUCCESS)
        return false;

    hsc->imageViews.reserve(hsc->images.size());
    for (VkImage img : hsc->images) {
        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = img;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = hsc->swapchainFormat;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView iv = VK_NULL_HANDLE;
        if (ds->drv.CreateImageView(ds->device, &ivci, nullptr, &iv) != VK_SUCCESS) return false;
        hsc->imageViews.push_back(iv);
    }
    return true;
}

void pushPresentMetrics(DeviceState* ds, HudDeviceState* hud) {
    const uint64_t nowNs = monoNowNs();
    bool shouldPublish = false;
    HudMetricsSnapshot snap{};

    {
        std::lock_guard<std::mutex> lk(hud->metricsMtx);
        if (hud->lastPresentNs > 0 && nowNs > hud->lastPresentNs) {
            const uint64_t dtNs = nowNs - hud->lastPresentNs;
            if (dtNs < 500 * kMs) {
                const float dtMs = static_cast<float>(double(dtNs) * 1e-6);
                hud->frametimeRing.push(dtMs);
            }
        }
        hud->lastPresentNs = nowNs;

        const uint64_t minPushNs =
            std::min<uint64_t>(50 * kMs, uint64_t(ds->cfg.hudRefreshMs) * kMs / 2);
        if (hud->lastMetricsPushNs == 0 || (nowNs - hud->lastMetricsPushNs) >= minPushNs) {
            hud->lastMetricsPushNs = nowNs;
            shouldPublish = true;
            const uint32_t n = hud->frametimeRing.count();
            double sumMs = 0.0;
            uint32_t avgCount = 0;
            float sorted[HudDeviceState::kFrametimeWindow]{};
            double maxMs = 0.0;
            double jitterSumMs = 0.0;
            float prevMs = 0.0f;
            for (uint32_t i = 0; i < n; ++i) {
                const float v = hud->frametimeRing.fromNewest(n - 1 - i);
                sorted[i] = v;
                if (double(v) > maxMs) maxMs = double(v);
                if (i > 0) jitterSumMs += std::abs(double(v) - double(prevMs));
                prevMs = v;
                if (i + 16 >= n) {
                    sumMs += double(v);
                    avgCount++;
                }
            }
            if (avgCount > 0 && sumMs > 0.0) {
                snap.frametimeMs = sumMs / double(avgCount);
                snap.fps = 1000.0 / snap.frametimeMs;
            }
            if (n > 0) {
                std::sort(sorted, sorted + n);
                const uint32_t p99Idx = std::min<uint32_t>((n * 99) / 100, n - 1);
                snap.frametimeP99Ms = double(sorted[p99Idx]);
                snap.frametimeMaxMs = maxMs;
                if (n > 1) snap.frametimeJitterUs = (jitterSumMs / double(n - 1)) * 1000.0;
            }
        }
    }

    if (!shouldPublish) return;

    PacerStatsSnapshot ps{};
    if (dGetPacerStats(ds, &ps)) {
        snap.hasPacer = true;
        snap.pacer = ps;
    }

    const Stats& st = ds->stats;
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
    snap.mem.cached = loadRelaxed(ds->quarantineBytes) >> 20;
    snap.mem.peak = loadRelaxed(st.memPoolPeakBytes) >> 20;
    snap.mem.inMegabytes = true;

    snap.sparse.total = sparseOpsIn;
    snap.sparse.hits = sparseOpsDropped;
    snap.sparse.cached = loadRelaxed(ds->retainedBytesAtomic) >> 20;
    snap.sparse.peak = loadRelaxed(st.sparseRetainedPeakBytes) >> 20;
    snap.sparse.inMegabytes = true;

    snap.resource.total = loadRelaxed(st.resCreates);
    snap.resource.hits = loadRelaxed(st.resCacheHits);
    snap.resource.cached = loadRelaxed(st.resCached);
    snap.resource.peak = loadRelaxed(st.resCachedPeak);
    snap.resource.inMegabytes = false;

    snap.hasCacheStats =
        ds->cfg.enabled && (snap.mem.total > 0 || snap.sparse.total > 0 || snap.resource.total > 0);

    snap.host.total = hostAllocs;
    snap.host.hits = hostHits;
    snap.host.cached = loadRelaxed(ds->hostPoolBytes) >> 20;
    snap.host.peak = loadRelaxed(st.memHostPeakBytes) >> 20;
    snap.host.inMegabytes = true;
    snap.hasHostStats = ds->cfg.hostPool && (snap.host.hits > 0 || snap.host.cached > 0);

    snap.hostMaps = loadRelaxed(st.memMaps);
    snap.hostMapHits = loadRelaxed(st.memMapHits);
    snap.hostUnmapSkipped = loadRelaxed(st.memUnmapSkipped);
    snap.hasMapStats = ds->cfg.hostPool && (snap.hostMaps > 0 || snap.hostUnmapSkipped > 0);

    snap.fence.total = loadRelaxed(st.fenceCreates);
    snap.fence.hits = loadRelaxed(st.fencePoolHits);
    snap.fence.cached = loadRelaxed(ds->sync.fencePoolCount);
    snap.fence.peak = loadRelaxed(st.fencePoolPeak);
    snap.fence.inMegabytes = false;
    snap.hasFenceStats = ds->cfg.fencePool && (snap.fence.hits > 0 || snap.fence.cached > 0);

    hud->renderThread.updateMetrics(snap);
}

void cmdTransitionSwapchainImage(DeviceState* ds, VkCommandBuffer cmdBuf, VkImage image,
                                 VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                                 VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess,
                                 VkImageLayout oldLayout, VkImageLayout newLayout) {
    VkImageMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier.srcStageMask = srcStage;
    barrier.srcAccessMask = srcAccess;
    barrier.dstStageMask = dstStage;
    barrier.dstAccessMask = dstAccess;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &barrier;
    ds->drv.CmdPipelineBarrier2(cmdBuf, &dep);
}

bool hostImageCopyOptimalDeviceAccess(LayerInstance* li, VkPhysicalDevice phys, VkFormat fmt) {
    if (!li || !li->GetPhysicalDeviceImageFormatProperties2) return false;
    VkPhysicalDeviceImageFormatInfo2 info{};
    info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
    info.format = fmt;
    info.type = VK_IMAGE_TYPE_2D;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_HOST_TRANSFER_BIT;

    VkHostImageCopyDevicePerformanceQuery perf{};
    perf.sType = VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY;
    VkImageFormatProperties2 props{};
    props.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
    props.pNext = &perf;
    return li->GetPhysicalDeviceImageFormatProperties2(phys, &info, &props) == VK_SUCCESS &&
           perf.optimalDeviceAccess == VK_TRUE;
}

} // namespace

void hudDeviceInit(DeviceState* ds, LayerInstance* li) {
    if (!ds || !ds->cfg.hudEnabled) return;
    if (!hasRequiredHudDriverFns(ds->drv) || !li || !li->GetPhysicalDeviceFormatProperties2 ||
        !li->GetPhysicalDeviceImageFormatProperties2 || !li->GetPhysicalDeviceMemoryProperties) {
        logMsg(ds->cfg,
               "hud skipped: missing Vulkan 1.3 / hostImageCopy / pushDescriptor entry points");
        return;
    }

    auto hud = std::make_unique<HudDeviceState>();
    li->GetPhysicalDeviceMemoryProperties(ds->phys, &hud->memProps);
    hud->input = &li->hudInput;
    hud->supported.store(true, std::memory_order_release);
    ds->hud = std::move(hud);
}

void hudDeviceDestroy(DeviceState* ds) {
    if (!ds || !ds->hud) return;
    HudDeviceState* hud = ds->hud.get();

    hud->renderThread.stop();
    if (ds->drv.DeviceWaitIdle) ds->drv.DeviceWaitIdle(ds->device);

    std::vector<std::shared_ptr<HudSwapchainState>> remaining;
    {
        std::lock_guard<std::mutex> lk(hud->mtx);
        remaining.reserve(hud->swapchains.size());
        for (auto& kv : hud->swapchains)
            remaining.push_back(std::move(kv.second));
        hud->swapchains.clear();
    }
    for (const auto& hsc : remaining) {
        if (!hsc) continue;
        std::lock_guard<std::mutex> scLk(hsc->mtx);
        hsc->destroyed = true;
        destroySwapchainHudResources(ds, hsc.get());
    }

    destroyDevicePipelines(ds, hud);
    ds->hud.reset();
}

void hudPatchSwapchainUsage(DeviceState* ds, LayerInstance* li, VkSwapchainCreateInfoKHR& ci) {
    if (!ds || !ds->hud || !ds->hud->supported.load(std::memory_order_acquire)) return;
    if ((ci.imageUsage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0) return;
    if (!li || !li->GetPhysicalDeviceSurfaceCapabilitiesKHR || ci.surface == VK_NULL_HANDLE) return;

    VkSurfaceCapabilitiesKHR caps{};
    if (li->GetPhysicalDeviceSurfaceCapabilitiesKHR(ds->phys, ci.surface, &caps) == VK_SUCCESS &&
        (caps.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0) {
        ci.imageUsage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    }
}

void hudSwapchainCreate(DeviceState* ds, LayerInstance* li, const VkSwapchainCreateInfoKHR* ci,
                        VkSwapchainKHR swapchain) {
    if (!ds || !ds->hud || !ds->hud->supported.load(std::memory_order_acquire) || !ci ||
        swapchain == VK_NULL_HANDLE)
        return;
    if ((ci->imageUsage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) == 0) return;
    if (ci->imageExtent.width == 0 || ci->imageExtent.height == 0) return;
    if (!li || !li->GetPhysicalDeviceFormatProperties2) return;

    const HudPixelFormat hudFmt = selectOptimalHudFormat(
        li->GetPhysicalDeviceFormatProperties2, ds->phys, ci->imageFormat, ci->imageColorSpace);
    if (!hudFmt.valid || !hostImageCopyOptimalDeviceAccess(li, ds->phys, hudFmt.vkFormat)) {
        logMsg(ds->cfg,
               "hud: disabled on swapchain (no optimal host-transfer format for fmt=%d, cs=%d)",
               int(ci->imageFormat), int(ci->imageColorSpace));
        return;
    }

    HudDeviceState* hud = ds->hud.get();
    bool pipelineOk = false;
    {
        std::lock_guard<std::mutex> lk(hud->mtx);
        pipelineOk = ensureDevicePipelinesLocked(ds, hud);
        if (!pipelineOk) hud->supported.store(false, std::memory_order_release);
    }
    if (!pipelineOk) {
        hud->renderThread.stop();
        return;
    }

    auto hsc = std::make_shared<HudSwapchainState>();
    hsc->handle = swapchain;
    hsc->extent = ci->imageExtent;
    hsc->swapchainFormat = ci->imageFormat;
    hsc->swapchainColorSpace = ci->imageColorSpace;
    hsc->hudFormat = hudFmt;
    if (!buildSwapchainHudResources(ds, hud, hsc.get())) {
        destroySwapchainHudResources(ds, hsc.get());
        return;
    }

    {
        std::lock_guard<std::mutex> lk(hud->mtx);
        hud->swapchains[keyOf(swapchain)] = std::move(hsc);
    }

    HudRenderTarget target{};
    target.displayWidth = ci->imageExtent.width;
    target.displayHeight = ci->imageExtent.height;
    target.format = hudFmt;
    target.opacity = ds->cfg.hudOpacity;
    hud->renderThread.setTarget(target);

    logMsg(ds->cfg, "hud: ready on swapchain %p (%ux%u, hudFmt=%s, opacity=%.2f, key=%u to toggle)",
           reinterpret_cast<void*>(keyOf(swapchain)), ci->imageExtent.width, ci->imageExtent.height,
           hudFormatName(hudFmt.vkFormat), double(ds->cfg.hudOpacity), ds->cfg.hudToggleKey);
}

void hudSwapchainDestroy(DeviceState* ds, VkSwapchainKHR swapchain) {
    if (!ds || !ds->hud || swapchain == VK_NULL_HANDLE) return;
    HudDeviceState* hud = ds->hud.get();
    std::shared_ptr<HudSwapchainState> hsc;
    {
        std::lock_guard<std::mutex> lk(hud->mtx);
        auto it = hud->swapchains.find(keyOf(swapchain));
        if (it == hud->swapchains.end()) return;
        hsc = std::move(it->second);
        hud->swapchains.erase(it);
    }
    if (hsc) {
        std::lock_guard<std::mutex> scLk(hsc->mtx);
        hsc->destroyed = true;
        destroySwapchainHudResources(ds, hsc.get());
    }
}

VkSemaphore hudCompositePresent(DeviceState* ds, VkQueue queue, uint32_t queueFamily,
                                const VkPresentInfoKHR* pPresentInfo) {
    if (!ds || !ds->hud || !ds->hud->supported.load(std::memory_order_acquire) || !pPresentInfo ||
        pPresentInfo->swapchainCount == 0)
        return VK_NULL_HANDLE;
    if (queueFamily >= ds->queueFamilyFlags.size() ||
        (ds->queueFamilyFlags[queueFamily] & VK_QUEUE_GRAPHICS_BIT) == 0)
        return VK_NULL_HANDLE;

    HudDeviceState* hud = ds->hud.get();
    if (hud->input) hud->input->poll();
    const bool visible = hud->input && hud->input->isVisible();
    if (!visible) {
        if (hud->lastVisible.exchange(false, std::memory_order_acq_rel)) {
            hud->renderThread.setActive(false);
            std::lock_guard<std::mutex> mlk(hud->metricsMtx);
            hud->lastPresentNs = 0;
            hud->lastMetricsPushNs = 0;
        }
        return VK_NULL_HANDLE;
    }
    if (!hud->lastVisible.exchange(true, std::memory_order_acq_rel)) {
        if (!hud->renderThread.running())
            hud->renderThread.start(ds->cfg.hudRefreshMs);
        else
            hud->renderThread.setActive(true);
    }
    if (!hud->renderThread.running()) return VK_NULL_HANDLE;
    pushPresentMetrics(ds, hud);

    if (pPresentInfo->swapchainCount != 1) return VK_NULL_HANDLE;
    const VkSwapchainKHR swapchain = pPresentInfo->pSwapchains[0];
    const uint32_t imageIndex = pPresentInfo->pImageIndices[0];

    std::shared_ptr<HudSwapchainState> hsc;
    {
        std::lock_guard<std::mutex> lk(hud->mtx);
        auto it = hud->swapchains.find(keyOf(swapchain));
        if (it == hud->swapchains.end()) return VK_NULL_HANDLE;
        hsc = it->second;
    }

    std::lock_guard<std::mutex> scLk(hsc->mtx);
    if (hsc->destroyed || imageIndex >= hsc->imageViews.size()) return VK_NULL_HANDLE;
    auto disableSwapchainHud = [&]() {
        hsc->destroyed = true;
        destroySwapchainHudResources(ds, hsc.get());
        return VK_NULL_HANDLE;
    };
    if (!ensureCommandSlots(ds, hsc.get(), queueFamily)) return disableSwapchainHud();

    // Upload any newly rendered HUD frame directly into the idle ping-pong texture via
    // hostImageCopy (zero staging buffer, zero GPU copy pass, zero upload barriers).
    {
        HudFrameLease newFrame = hud->renderThread.tryAcquireLatest(hsc->lastUploadedSeq);
        const bool uploadNew =
            newFrame && newFrame->width > 0 && newFrame->height > 0 && !newFrame->pixels.empty() &&
            newFrame->displayWidth == hsc->extent.width &&
            newFrame->displayHeight == hsc->extent.height && newFrame->format == hsc->hudFormat;
        if (uploadNew) {
            const uint32_t nextIdx = hsc->textures[hsc->activeTex].ready
                                         ? ((hsc->activeTex + 1) % HudSwapchainState::kTextures)
                                         : hsc->activeTex;
            HudTexture& dstTex = hsc->textures[nextIdx];
            if (!ensureHudTexture(ds, hud, hsc.get(), dstTex, newFrame->width, newFrame->height,
                                  newFrame->format))
                return disableSwapchainHud();

            VkMemoryToImageCopy region{};
            region.sType = VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY;
            region.pHostPointer = newFrame->pixels.data();
            region.memoryRowLength = 0;
            region.memoryImageHeight = 0;
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageOffset = {0, 0, 0};
            region.imageExtent = {dstTex.width, dstTex.height, 1};

            VkCopyMemoryToImageInfo copyInfo{};
            copyInfo.sType = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO;
            copyInfo.flags = 0;
            copyInfo.dstImage = dstTex.image;
            copyInfo.dstImageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            copyInfo.regionCount = 1;
            copyInfo.pRegions = &region;
            if (ds->drv.CopyMemoryToImageEXT(ds->device, &copyInfo) != VK_SUCCESS)
                return disableSwapchainHud();

            dstTex.ready = true;
            hsc->activeTex = nextIdx;
            hsc->hudOffsetX = newFrame->offsetX;
            hsc->hudOffsetY = newFrame->offsetY;
            hsc->lastUploadedSeq = newFrame->seq;
        }
    }

    HudTexture& curTex = hsc->textures[hsc->activeTex];
    if (!curTex.ready) return VK_NULL_HANDLE;

    HudFrameSlot& slot = hsc->slots[hsc->slotIndex];
    if (!waitTimeline(ds, hsc->timelineSem, slot.submittedTimeline)) return VK_NULL_HANDLE;

    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (ds->drv.BeginCommandBuffer(slot.cmdBuf, &cbbi) != VK_SUCCESS) return VK_NULL_HANDLE;

    cmdTransitionSwapchainImage(
        ds, slot.cmdBuf, hsc->images[imageIndex], VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

    VkRenderingAttachmentInfo colorAtt{};
    colorAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    colorAtt.imageView = hsc->imageViews[imageIndex];
    colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingInfo rendInfo{};
    rendInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendInfo.renderArea = {{0, 0}, hsc->extent};
    rendInfo.layerCount = 1;
    rendInfo.colorAttachmentCount = 1;
    rendInfo.pColorAttachments = &colorAtt;
    ds->drv.CmdBeginRendering(slot.cmdBuf, &rendInfo);

    ds->drv.CmdBindPipeline(slot.cmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS, hsc->pipeline);

    VkDescriptorImageInfo dii{};
    dii.sampler = VK_NULL_HANDLE;
    dii.imageView = curTex.view;
    dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet wds{};
    wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wds.dstBinding = 0;
    wds.descriptorCount = 1;
    wds.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    wds.pImageInfo = &dii;
    ds->drv.CmdPushDescriptorSetKHR(slot.cmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    hud->pipelineLayout, 0, 1, &wds);

    VkViewport vp{};
    vp.x = 0.0f;
    vp.y = 0.0f;
    vp.width = static_cast<float>(hsc->extent.width);
    vp.height = static_cast<float>(hsc->extent.height);
    vp.minDepth = 0.0f;
    vp.maxDepth = 1.0f;
    ds->drv.CmdSetViewport(slot.cmdBuf, 0, 1, &vp);

    const int32_t scX = std::clamp<int32_t>(hsc->hudOffsetX, 0, int32_t(hsc->extent.width));
    const int32_t scY = std::clamp<int32_t>(hsc->hudOffsetY, 0, int32_t(hsc->extent.height));
    VkRect2D scissor{};
    scissor.offset = {scX, scY};
    scissor.extent = {std::min<uint32_t>(curTex.width, hsc->extent.width - uint32_t(scX)),
                      std::min<uint32_t>(curTex.height, hsc->extent.height - uint32_t(scY))};
    ds->drv.CmdSetScissor(slot.cmdBuf, 0, 1, &scissor);

    HudPushConstants pc{};
    pc.offsetX = hsc->hudOffsetX;
    pc.offsetY = hsc->hudOffsetY;
    pc.width = static_cast<int32_t>(curTex.width);
    pc.height = static_cast<int32_t>(curTex.height);
    pc.invScreenW = 1.0f / static_cast<float>(hsc->extent.width);
    pc.invScreenH = 1.0f / static_cast<float>(hsc->extent.height);
    ds->drv.CmdPushConstants(slot.cmdBuf, hud->pipelineLayout,
                             VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                             sizeof(pc), &pc);

    ds->drv.CmdDraw(slot.cmdBuf, 4, 1, 0, 0);
    ds->drv.CmdEndRendering(slot.cmdBuf);

    cmdTransitionSwapchainImage(
        ds, slot.cmdBuf, hsc->images[imageIndex], VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);

    if (ds->drv.EndCommandBuffer(slot.cmdBuf) != VK_SUCCESS) return disableSwapchainHud();

    slot.waitSemScratch.resize(pPresentInfo->waitSemaphoreCount);
    for (uint32_t i = 0; i < pPresentInfo->waitSemaphoreCount; ++i) {
        slot.waitSemScratch[i] = VkSemaphoreSubmitInfo{
            VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            nullptr,
            pPresentInfo->pWaitSemaphores[i],
            0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            0,
        };
    }

    VkCommandBufferSubmitInfo cmdInfo{};
    cmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cmdInfo.commandBuffer = slot.cmdBuf;

    const uint64_t nextTimelineVal = hsc->timelineCounter + 1;
    VkSemaphoreSubmitInfo sigSems[2]{};
    sigSems[0].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    sigSems[0].semaphore = slot.doneSem;
    sigSems[0].stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    sigSems[1].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    sigSems[1].semaphore = hsc->timelineSem;
    sigSems[1].value = nextTimelineVal;
    sigSems[1].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

    VkSubmitInfo2 si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    si.waitSemaphoreInfoCount = static_cast<uint32_t>(slot.waitSemScratch.size());
    si.pWaitSemaphoreInfos = slot.waitSemScratch.data();
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cmdInfo;
    si.signalSemaphoreInfoCount = 2;
    si.pSignalSemaphoreInfos = sigSems;

    // Submit directly to driver queue so HUD work does not pollute GPU timestamp/busy telemetry.
    if (ds->drv.QueueSubmit2(queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
        return disableSwapchainHud();

    hsc->timelineCounter = nextTimelineVal;
    slot.submittedTimeline = nextTimelineVal;
    curTex.lastUsedTimeline = nextTimelineVal;
    hsc->slotIndex = (hsc->slotIndex + 1) % HudSwapchainState::kSlots;
    return slot.doneSem;
}

} // namespace vktuning
