// vkt_swapchain.cpp -- VRR hardware swapchain lifecycle, VK_EXT_present_timing
// cooperative buffering, present pNext patching, auto JIT present-wait pacing, and Anti-Lag.
#include "vkt_swapchain.h"

#include <algorithm>
#include <array>
#include <ranges>
#include <span>
#include <string_view>
#include <vector>

#include "vkt_constants.h"
#include "vkt_device.h"
#include "vkt_instance.h"
#include "vkt_util.h"

namespace vktuning {

namespace {

std::shared_ptr<SwapchainState> findSwapchain(DeviceState& ds, VkSwapchainKHR swapchain) {
    if (swapchain == VK_NULL_HANDLE) return nullptr;
    auto st = ds.pacer.state.lock();
    auto it = st->swapchains.find(keyOf(swapchain));
    return it == st->swapchains.end() ? nullptr : it->second;
}

void recordIdMapLocked(SwapchainState& sc, uint64_t appId, uint64_t driverId) VKT_REQUIRES(sc.mtx) {
    if (appId == 0 || appId == driverId) return;
    sc.idMap[sc.idMapPos] = IdMapEntry{appId, driverId};
    sc.idMapPos = (sc.idMapPos + 1) % SwapchainState::kIdMapSize;
}

uint64_t mapAppToDriverIdLocked(const SwapchainState& sc, uint64_t appId) VKT_REQUIRES(sc.mtx) {
    if (appId == 0) return 0;
    for (uint32_t i = 0; i < SwapchainState::kIdMapSize; ++i) {
        const uint32_t idx =
            (sc.idMapPos + SwapchainState::kIdMapSize - 1 - i) % SwapchainState::kIdMapSize;
        if (sc.idMap[idx].appId == appId) return sc.idMap[idx].driverId;
    }
    return appId;
}

void maybeRefreshCalibrationLocked(DeviceState& ds, SwapchainState& sc, MonoTime now)
    VKT_REQUIRES(sc.mtx) {
    if (!sc.calibClock.needsRefresh(now)) return;

    std::array<VkCalibratedTimestampInfoKHR, 2> infos{};
    infos[0].sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR;
    infos[0].timeDomain = VK_TIME_DOMAIN_DEVICE_KHR;
    infos[1].sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR;
    infos[1].timeDomain = VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR;

    std::array<uint64_t, 2> timestamps{0, 0};
    uint64_t maxDev = 0;
    if (ds.drv.GetCalibratedTimestampsKHR(ds.device, static_cast<uint32_t>(infos.size()),
                                          infos.data(), timestamps.data(), &maxDev) == VK_SUCCESS)
        sc.calibClock.update(timestamps[0], fromRawMonoNs(timestamps[1]),
                             Nanos{static_cast<int64_t>(maxDev)}, now);
}

enum class VrrState : uint8_t { Inactive, Active };

void setSwapchainVrrTrackerLocked(DeviceState& ds, SwapchainState& sc, VrrState state)
    VKT_REQUIRES(sc.mtx) {
    const bool active = (state == VrrState::Active);
    if (active == sc.vrrCounted) return;
    if (active)
        ds.pacer.gpuTracker.onVrrSwapchainActivated();
    else
        ds.pacer.gpuTracker.onVrrSwapchainDeactivated();
    sc.vrrCounted = active;
}

bool isDrmVrrAuthoritative(const DisplayVrrInfo& vrrInfo, Nanos cachedRefreshDuration) {
    if (!vrrInfo.fromDrm || !vrrInfo.vrrCapable || vrrInfo.drmVrrPropId == 0) return false;
    if (cachedRefreshDuration <= Nanos::zero()) return true;
    if (vrrInfo.nominalRefresh <= Nanos::zero()) return false;
    return std::chrono::abs(vrrInfo.nominalRefresh - cachedRefreshDuration) *
               static_cast<int64_t>(kDrmNominalToleranceDivisor) <=
           cachedRefreshDuration;
}

bool refreshTimingPropertiesLocked(DeviceState& ds, SwapchainState& sc) VKT_REQUIRES(sc.mtx) {
    VkSwapchainTimingPropertiesEXT props{};
    props.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_TIMING_PROPERTIES_EXT;
    uint64_t counter = 0;
    const bool gotProps = (ds.drv.GetSwapchainTimingPropertiesEXT(ds.device, sc.handle, &props,
                                                                  &counter) == VK_SUCCESS);

    bool refreshChanged = false;
    Nanos refreshDur{0};
    if (gotProps) {
        refreshDur = Nanos{static_cast<int64_t>(props.refreshDuration)};
        refreshChanged = (refreshDur > Nanos::zero() && refreshDur != sc.cachedRefreshDuration);
        sc.cachedRefreshDuration = refreshDur;
        sc.cachedRefreshIntervalNs = props.refreshInterval;
        sc.cachedTimingPropertiesCounter = counter;
        sc.lastTimingPropertiesCounter = std::max(sc.lastTimingPropertiesCounter, counter);
    }

    if (!sc.probedVrr || refreshChanged) {
        sc.vrrInfo = probeDisplayVrrInfo(ds.pacer.caps.drmNode, sc.cachedRefreshDuration,
                                         ds.cfg.pacer.minVrrHz);
        sc.pacer.setDisplayVrrInfo(sc.vrrInfo);
        sc.probedVrr = true;
        sc.drmVrrAuthoritative = isDrmVrrAuthoritative(sc.vrrInfo, sc.cachedRefreshDuration);
    }

    if (gotProps) sc.pacer.setDisplayTiming(refreshDur, props.refreshInterval);

    if (sc.cachedRefreshIntervalNs == kVrrRefreshIntervalSentinel) return true;
    if (sc.cachedRefreshIntervalNs > 0 && sc.cachedRefreshDuration > Nanos::zero()) return false;
    return sc.drmVrrAuthoritative && sc.vrrInfo.vrrEnabled;
}

void bufferAppReplayRecordLocked(SwapchainState& sc, const VkPastPresentationTimingEXT& rec,
                                 uint64_t appId, uint64_t appTargetTime,
                                 VkPresentStageFlagsEXT appStages) VKT_REQUIRES(sc.mtx) {
    // Buffer only reports the application itself queried, filtered to the stages it asked for.
    ReplayTimingRecord rep{};
    rep.appPresentId = appId;
    rep.targetTime = appTargetTime;
    rep.timeDomain = rec.timeDomain;
    rep.timeDomainId = rec.timeDomainId;
    rep.reportComplete = rec.reportComplete;
    for (uint32_t s = 0; s < rec.presentStageCount && s < kMaxTimingStages; ++s) {
        if ((rec.pPresentStages[s].stage & appStages) && rep.stageCount < kMaxTimingStages)
            rep.stages[rep.stageCount++] = rec.pPresentStages[s];
    }
    const size_t maxRing = std::max<size_t>(sc.appTimingQueueSize, kMinDriverTimingQueue);
    while (sc.appReplayRing.size() >= maxRing)
        sc.appReplayRing.pop_front();
    sc.appReplayRing.push_back(rep);
}

void processPastTimingRecordLocked(SwapchainState& sc, const VkPastPresentationTimingEXT& rec)
    VKT_REQUIRES(sc.mtx) {
    uint64_t scanoutNs = 0;
    uint64_t rawQueueEndNs = 0;
    for (uint32_t s = 0; s < rec.presentStageCount && s < kMaxTimingStages; ++s) {
        if (rec.pPresentStages[s].stage == VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT)
            scanoutNs = rec.pPresentStages[s].time;
        else if (rec.pPresentStages[s].stage == VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT)
            rawQueueEndNs = rec.pPresentStages[s].time;
    }

    const std::optional<MonoTime> gpuDoneMono =
        sc.calibClock.queueEndToMono(rawQueueEndNs, rec.timeDomain);
    const FrameRecord* fr = sc.pacer.findFrame(rec.presentId);
    const VkPresentStageFlagsEXT appStages = fr ? fr->appRequestedStages : 0;
    const uint64_t appId = fr ? fr->appPresentId : rec.presentId;
    const uint64_t appTargetTime = fr ? fr->appTargetTime : 0;

    std::optional<DynamicGpuMetrics> gm;
    if (gpuDoneMono) {
        const GpuBusyTelemetry tel = sc.gpuBusy.onFrameCompleted(*gpuDoneMono);
        if (tel.valid) {
            gm = DynamicGpuMetrics{tel.busyFraction, tel.frameActive, tel.activeEnvelope,
                                   tel.queueDelay, true};
        }
    }

    sc.pacer.onPresentationFeedback(rec.presentId, fromRawMonoNs(scanoutNs), gpuDoneMono,
                                    sc.cachedRefreshDuration, sc.cachedRefreshIntervalNs, gm);
    if (appStages != 0) bufferAppReplayRecordLocked(sc, rec, appId, appTargetTime, appStages);
}

bool drainDriverTimingsLocked(DeviceState& ds, SwapchainState& sc, MonoTime now)
    VKT_REQUIRES(sc.mtx) {
    bool vrrStillActive = sc.pacer.isVrrActive();
    maybeRefreshCalibrationLocked(ds, sc, now);

    sc.harvestScratch.clear();
    ds.pacer.gpuTracker.harvest(ds, sc.calibClock, sc.harvestScratch);
    for (const GpuSubmitSample& s : sc.harvestScratch)
        sc.gpuBusy.addSubmitSample(s);

    std::array<VkPastPresentationTimingEXT, kPastTimingBatchSize> recs{};
    std::array<std::array<VkPresentStageTimeEXT, kMaxTimingStages>, kPastTimingBatchSize>
        stageBuf{};

    for (uint32_t iter = 0; iter < kMaxPastTimingDrainIters; ++iter) {
        for (uint32_t i = 0; i < kPastTimingBatchSize; ++i) {
            recs[i] = VkPastPresentationTimingEXT{};
            recs[i].sType = VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_EXT;
            recs[i].presentStageCount = kMaxTimingStages;
            recs[i].pPresentStages = stageBuf[i].data();
        }

        VkPastPresentationTimingInfoEXT info{};
        info.sType = VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_INFO_EXT;
        info.swapchain = sc.handle;

        VkPastPresentationTimingPropertiesEXT props{};
        props.sType = VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_PROPERTIES_EXT;
        props.presentationTimingCount = kPastTimingBatchSize;
        props.pPresentationTimings = recs.data();

        const VkResult r = ds.drv.GetPastPresentationTimingEXT(ds.device, &info, &props);
        if (r != VK_SUCCESS && r != VK_INCOMPLETE) break;

        sc.lastTimingPropertiesCounter = props.timingPropertiesCounter;
        sc.lastTimeDomainsCounter = props.timeDomainsCounter;
        if (props.timingPropertiesCounter != sc.cachedTimingPropertiesCounter)
            vrrStillActive = refreshTimingPropertiesLocked(ds, sc);
        if (props.presentationTimingCount == 0) break;

        for (uint32_t i = 0; i < props.presentationTimingCount; ++i)
            processPastTimingRecordLocked(sc, recs[i]);

        if (r == VK_SUCCESS || props.presentationTimingCount < kPastTimingBatchSize) break;
    }
    return vrrStillActive;
}

void applyVrrStateLocked(DeviceState& ds, SwapchainState& sc, VrrState state, MonoTime now)
    VKT_REQUIRES(sc.mtx) {
    const bool enabled = (state == VrrState::Active);
    if (enabled == sc.pacer.isVrrActive()) {
        setSwapchainVrrTrackerLocked(ds, sc, state);
        return;
    }
    if (!enabled) {
        drainDriverTimingsLocked(ds, sc, now);
        sc.gpuBusy.reset();
        sc.pacer.setVrrActive(false);
        setSwapchainVrrTrackerLocked(ds, sc, VrrState::Inactive);
        logMsg(ds.cfg, "pacer: VRR inactive; bypassing pacer");
    } else {
        sc.gpuBusy.reset();
        sc.sleeper.configure(ds.cfg.pacer.spin);
        sc.pacer.setVrrActive(true);
        setSwapchainVrrTrackerLocked(ds, sc, VrrState::Active);
        refreshTimingPropertiesLocked(ds, sc);
        maybeRefreshCalibrationLocked(ds, sc, now);
        logMsg(ds.cfg, "pacer: VRR active; dynamic pacing started from 0");
    }
}

void pollDrmVrrLocked(DeviceState& ds, SwapchainState& sc, MonoTime now) VKT_REQUIRES(sc.mtx) {
    if (!sc.drmVrrAuthoritative || sc.cachedRefreshIntervalNs != 0) return;
    const Millis interval =
        sc.pacer.isVrrActive() ? kDrmVrrPollInterval : kDrmVrrBypassPollInterval;
    if (sc.lastDrmVrrPoll != MonoTime{} && now >= sc.lastDrmVrrPoll &&
        (now - sc.lastDrmVrrPoll) < interval)
        return;
    sc.lastDrmVrrPoll = now;
    if (const auto vrrOn = pollDrmVrrEnabled(sc.vrrInfo)) {
        sc.vrrInfo.vrrEnabled = *vrrOn;
        applyVrrStateLocked(ds, sc, *vrrOn ? VrrState::Active : VrrState::Inactive, now);
    }
}

struct TimeDomainInfo {
    uint64_t domainId = 0;
    uint64_t counter = 0;
};

[[nodiscard]] std::optional<TimeDomainInfo> queryLocalTimeDomainId(DeviceState& ds,
                                                                   VkSwapchainKHR swapchain) {
    VkSwapchainTimeDomainPropertiesEXT domProps{};
    domProps.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_TIME_DOMAIN_PROPERTIES_EXT;
    uint64_t domCounter = 0;
    if (ds.drv.GetSwapchainTimeDomainPropertiesEXT(ds.device, swapchain, &domProps, &domCounter) !=
            VK_SUCCESS ||
        domProps.timeDomainCount == 0)
        return std::nullopt;

    std::vector<VkTimeDomainKHR> domains(domProps.timeDomainCount);
    std::vector<uint64_t> ids(domProps.timeDomainCount);
    domProps.pTimeDomains = domains.data();
    domProps.pTimeDomainIds = ids.data();
    if (ds.drv.GetSwapchainTimeDomainPropertiesEXT(ds.device, swapchain, &domProps, &domCounter) !=
        VK_SUCCESS)
        return std::nullopt;

    for (const auto [domain, id] : std::views::zip(domains, ids)) {
        if (domain == VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT) return TimeDomainInfo{id, domCounter};
    }
    return std::nullopt;
}

void cancelScheduledPresents(std::span<const std::shared_ptr<SwapchainState>> scs,
                             std::span<const uint64_t> ids) {
    for (const auto& [sc, id] : std::views::zip(scs, ids)) {
        if (id == 0) continue;
        TaggedLock lk(sc->mtx);
        sc->pacer.cancelPresent(id);
    }
}

void copyReplayTimingRecord(const ReplayTimingRecord& src, VkPastPresentationTimingEXT& dst) {
    dst.presentId = src.appPresentId;
    dst.targetTime = src.targetTime;
    dst.timeDomain = src.timeDomain;
    dst.timeDomainId = src.timeDomainId;
    dst.reportComplete = src.reportComplete;
    if (!dst.pPresentStages) {
        dst.presentStageCount = 0;
        return;
    }
    const uint32_t maxStages = dst.presentStageCount > 0 ? dst.presentStageCount : src.stageCount;
    const uint32_t stageWrite = std::min(src.stageCount, maxStages);
    for (uint32_t s = 0; s < stageWrite; ++s)
        dst.pPresentStages[s] = src.stages[s];
    dst.presentStageCount = stageWrite;
}

// Rebuilds only the minimal known prefix of a VkSwapchainCreateInfoKHR pNext chain when
// overriding VkSwapchainPresentModesCreateInfoKHR for forced FIFO mode.
struct SwapchainCreatePNextPatch {
    VkSwapchainPresentModesCreateInfoKHR forcedModes{};
    VkPresentModeKHR fifoMode = VK_PRESENT_MODE_FIFO_KHR;
    std::vector<std::vector<uint8_t>> copies;

    static size_t knownSwapchainNodeSize(VkStructureType st) {
        switch (st) {
        case VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODES_CREATE_INFO_KHR:
            return sizeof(VkSwapchainPresentModesCreateInfoKHR);
        case VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_SCALING_CREATE_INFO_KHR:
            return sizeof(VkSwapchainPresentScalingCreateInfoKHR);
        case VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO:
            return sizeof(VkImageFormatListCreateInfo);
        case VK_STRUCTURE_TYPE_DEVICE_GROUP_SWAPCHAIN_CREATE_INFO_KHR:
            return sizeof(VkDeviceGroupSwapchainCreateInfoKHR);
        case VK_STRUCTURE_TYPE_SWAPCHAIN_COUNTER_CREATE_INFO_EXT:
            return sizeof(VkSwapchainCounterCreateInfoEXT);
        case VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_CONTROL_EXT:
            return sizeof(VkImageCompressionControlEXT);
        default:
            return 0;
        }
    }

    bool tryPatchModesToFifo(VkSwapchainCreateInfoKHR& ci) {
        const auto* origModes = findPNext<VkSwapchainPresentModesCreateInfoKHR>(
            ci.pNext, VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODES_CREATE_INFO_KHR);
        if (!origModes) return true;
        if (origModes->presentModeCount == 1 && origModes->pPresentModes &&
            origModes->pPresentModes[0] == VK_PRESENT_MODE_FIFO_KHR)
            return true;

        std::vector<const VkBaseInStructure*> prefix;
        for (const auto* p = static_cast<const VkBaseInStructure*>(ci.pNext); p; p = p->pNext) {
            if (p == reinterpret_cast<const VkBaseInStructure*>(origModes)) break;
            if (knownSwapchainNodeSize(p->sType) == 0) return false;
            prefix.push_back(p);
        }

        forcedModes.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODES_CREATE_INFO_KHR;
        forcedModes.pNext = origModes->pNext;
        forcedModes.presentModeCount = 1;
        forcedModes.pPresentModes = &fifoMode;

        ci.pNext = copyPNextChain(prefix, &forcedModes, knownSwapchainNodeSize, copies);
        return true;
    }
};

// Rebuilds a VkPresentInfoKHR pNext chain without mutating caller memory and without
// duplicating presentId2 / presentTimings / presentMode structs. Uses inline stack storage for
// single-swapchain presents (zero heap allocations in the common case).
struct PresentPNextPatcher {
    VkPresentInfoKHR info{};
    VkPresentId2KHR id2{};
    VkPresentTimingsInfoEXT timings{};
    VkSwapchainPresentModeInfoKHR modeInfo{};

    VkPresentTimingInfoEXT inlineTiming{};
    VkPresentModeKHR inlineMode = VK_PRESENT_MODE_FIFO_KHR;
    uint64_t inlinePresentId = 0;

    std::vector<VkPresentTimingInfoEXT> timingVec;
    std::vector<VkPresentModeKHR> modeVec;
    std::vector<uint64_t> presentIdVec;
    std::vector<std::vector<uint8_t>> prefixCopies;

    VkPresentTimingInfoEXT* timingData = nullptr;
    VkPresentModeKHR* modeData = nullptr;
    uint64_t* presentIdData = nullptr;

    void prepareArrays(uint32_t count, const VkSwapchainPresentModeInfoKHR* origMode) {
        if (count == 1) {
            timingData = &inlineTiming;
            presentIdData = &inlinePresentId;
            inlinePresentId = 0;
            if (origMode && origMode->swapchainCount == 1 && origMode->pPresentModes) {
                inlineMode = origMode->pPresentModes[0];
                modeData = &inlineMode;
            }
        } else {
            timingVec.resize(count);
            presentIdVec.assign(count, 0);
            timingData = timingVec.data();
            presentIdData = presentIdVec.data();
            if (origMode && origMode->swapchainCount == count && origMode->pPresentModes) {
                modeVec.assign(origMode->pPresentModes, origMode->pPresentModes + count);
                modeData = modeVec.data();
            }
        }
    }

    static size_t knownPresentNodeSize(VkStructureType st) {
        switch (st) {
        case VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR:
            return sizeof(VkPresentId2KHR);
        case VK_STRUCTURE_TYPE_PRESENT_TIMINGS_INFO_EXT:
            return sizeof(VkPresentTimingsInfoEXT);
        case VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_KHR:
            return sizeof(VkSwapchainPresentModeInfoKHR);
        case VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_KHR:
            return sizeof(VkSwapchainPresentFenceInfoKHR);
        case VK_STRUCTURE_TYPE_PRESENT_REGIONS_KHR:
            return sizeof(VkPresentRegionsKHR);
        case VK_STRUCTURE_TYPE_DISPLAY_PRESENT_INFO_KHR:
            return sizeof(VkDisplayPresentInfoKHR);
        case VK_STRUCTURE_TYPE_DEVICE_GROUP_PRESENT_INFO_KHR:
            return sizeof(VkDeviceGroupPresentInfoKHR);
        case VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE:
            return sizeof(VkPresentTimesInfoGOOGLE);
        case VK_STRUCTURE_TYPE_FRAME_BOUNDARY_EXT:
            return sizeof(VkFrameBoundaryEXT);
        default:
            return 0;
        }
    }

    struct PatchPlan {
        const void* replaceTimingsTarget = nullptr;
        const void* replaceIdTarget = nullptr;
        const void* replaceModeTarget = nullptr;
        bool attachTimings = false;
        bool attachId2 = false;
    };

    bool build(const VkPresentInfoKHR* src, const PatchPlan& plan) {
        info = *src;

        const VkBaseInStructure* lastReplaced = nullptr;
        for (const auto* p = static_cast<const VkBaseInStructure*>(src->pNext); p; p = p->pNext) {
            if (p == plan.replaceTimingsTarget || p == plan.replaceIdTarget ||
                p == plan.replaceModeTarget)
                lastReplaced = p;
        }

        const void* tailHead = src->pNext;
        if (lastReplaced) {
            std::vector<const VkBaseInStructure*> keptPrefix;
            for (const auto* p = static_cast<const VkBaseInStructure*>(src->pNext); p;
                 p = p->pNext) {
                if (p != plan.replaceTimingsTarget && p != plan.replaceIdTarget &&
                    p != plan.replaceModeTarget) {
                    if (knownPresentNodeSize(p->sType) == 0) return false;
                    keptPrefix.push_back(p);
                }
                if (p == lastReplaced) break;
            }
            tailHead =
                copyPNextChain(keptPrefix, lastReplaced->pNext, knownPresentNodeSize, prefixCopies);
        }

        info.pNext = tailHead;
        if (plan.replaceModeTarget) {
            modeInfo.pNext = info.pNext;
            info.pNext = &modeInfo;
        }
        if (plan.attachId2) {
            id2.pNext = info.pNext;
            info.pNext = &id2;
        }
        if (plan.attachTimings) {
            timings.pNext = info.pNext;
            info.pNext = &timings;
        }
        return true;
    }
};

void buildPresentTimingItem(SwapchainState& sc, MonoTime now, uint64_t driverId, uint64_t appId,
                            VkPresentStageFlagsEXT appStages, uint64_t appTargetTime,
                            VkPresentTimingInfoEXT& outItem) VKT_REQUIRES(sc.mtx) {
    const ScheduleDecision dec =
        sc.pacer.schedulePresent(now, driverId, appId, appStages, appTargetTime);

    outItem = VkPresentTimingInfoEXT{};
    outItem.sType = VK_STRUCTURE_TYPE_PRESENT_TIMING_INFO_EXT;
    outItem.timeDomainId = sc.localTimeDomainId;
    outItem.presentStageQueries = appStages | kRequiredPresentStages;
    if (dec.useTargetTime && dec.targetTime != MonoTime{}) {
        outItem.flags = 0;
        outItem.targetTime = toRawMonoNs(dec.targetTime);
        outItem.targetTimeDomainPresentStage = VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT;
    }
}

VkResult createSwapchainPassthrough(DeviceState& ds, LayerInstance* li,
                                    const VkSwapchainCreateInfoKHR* pCreateInfo,
                                    const VkAllocationCallbacks* pAllocator,
                                    VkSwapchainKHR* pSwapchain) {
    VkSwapchainCreateInfoKHR ci = *pCreateInfo;
    hudPatchSwapchainUsage(ds, li, ci);
    const VkResult r = ds.drv.CreateSwapchainKHR(ds.device, &ci, pAllocator, pSwapchain);
    if (r == VK_SUCCESS && *pSwapchain != VK_NULL_HANDLE)
        hudSwapchainCreate(ds, li, &ci, *pSwapchain);
    return r;
}

VkResult submitPresentWithHud(DeviceState& ds, VkQueue queue, uint32_t queueFamily,
                              const VkPresentInfoKHR* info) {
    const VkSemaphore hudSem = hudCompositePresent(ds, queue, queueFamily, info);
    if (hudSem == VK_NULL_HANDLE) return ds.drv.QueuePresentKHR(queue, info);
    VkPresentInfoKHR patched = *info;
    patched.waitSemaphoreCount = 1;
    patched.pWaitSemaphores = &hudSem;
    return ds.drv.QueuePresentKHR(queue, &patched);
}

} // namespace

bool pacerPhysSupported(LayerInstance& li, VkPhysicalDevice phys) {
    if (!li.cfg.pacer.enabled || !li.pacerSupported || phys == VK_NULL_HANDLE) return false;

    const auto availExts =
        vkEnumerate<VkExtensionProperties>([&](uint32_t* n, VkExtensionProperties* p) {
            return li.drv.EnumerateDeviceExtensionProperties(phys, nullptr, n, p);
        });
    if (!availExts) return false;

    static constexpr std::array<std::string_view, 5> kRequiredExts = {
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
        VK_KHR_PRESENT_ID_2_EXTENSION_NAME,
        VK_KHR_PRESENT_WAIT_2_EXTENSION_NAME,
        VK_EXT_PRESENT_TIMING_EXTENSION_NAME,
        VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME,
    };
    if (!std::ranges::all_of(kRequiredExts,
                             [&](std::string_view ext) { return hasExtProp(*availExts, ext); }))
        return false;

    VkPhysicalDevicePresentId2FeaturesKHR qId2{};
    qId2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR;
    VkPhysicalDevicePresentWait2FeaturesKHR qWait2{};
    qWait2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_2_FEATURES_KHR;
    VkPhysicalDevicePresentTimingFeaturesEXT qTiming{};
    qTiming.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT;

    qId2.pNext = &qWait2;
    qWait2.pNext = &qTiming;
    VkPhysicalDeviceFeatures2 qf2{};
    qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    qf2.pNext = &qId2;
    li.drv.GetPhysicalDeviceFeatures2(phys, &qf2);

    if (qId2.presentId2 != VK_TRUE || qWait2.presentWait2 != VK_TRUE ||
        qTiming.presentTiming != VK_TRUE || qTiming.presentAtAbsoluteTime != VK_TRUE)
        return false;

    const auto doms = vkEnumerate<VkTimeDomainKHR>([&](uint32_t* n, VkTimeDomainKHR* p) {
        return li.drv.GetPhysicalDeviceCalibrateableTimeDomainsKHR(phys, n, p);
    });
    if (!doms) return false;

    return std::ranges::contains(*doms, VK_TIME_DOMAIN_DEVICE_KHR) &&
           std::ranges::contains(*doms, VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR);
}

bool pacerSurfaceSupported(LayerInstance& li, VkPhysicalDevice phys, VkSurfaceKHR surface) {
    if (!pacerPhysSupported(li, phys) || surface == VK_NULL_HANDLE) return false;

    VkPhysicalDeviceSurfaceInfo2KHR surfInfo{};
    surfInfo.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR;
    surfInfo.surface = surface;

    VkSurfaceCapabilitiesPresentId2KHR id2Caps{};
    id2Caps.sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_ID_2_KHR;
    VkSurfaceCapabilitiesPresentWait2KHR wait2Caps{};
    wait2Caps.sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_WAIT_2_KHR;
    VkPresentTimingSurfaceCapabilitiesEXT timingCaps{};
    timingCaps.sType = VK_STRUCTURE_TYPE_PRESENT_TIMING_SURFACE_CAPABILITIES_EXT;

    id2Caps.pNext = &wait2Caps;
    wait2Caps.pNext = &timingCaps;

    VkSurfaceCapabilities2KHR caps2{};
    caps2.sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR;
    caps2.pNext = &id2Caps;

    if (li.drv.GetPhysicalDeviceSurfaceCapabilities2KHR(phys, &surfInfo, &caps2) != VK_SUCCESS)
        return false;

    return id2Caps.presentId2Supported == VK_TRUE && wait2Caps.presentWait2Supported == VK_TRUE &&
           timingCaps.presentTimingSupported == VK_TRUE &&
           timingCaps.presentAtAbsoluteTimeSupported == VK_TRUE &&
           (timingCaps.presentStageQueries & kRequiredPresentStages) == kRequiredPresentStages;
}

VkResult dCreateSwapchainKHR(DeviceState& ds, LayerInstance* li,
                             const VkSwapchainCreateInfoKHR* pCreateInfo,
                             const VkAllocationCallbacks* pAllocator, VkSwapchainKHR* pSwapchain) {
    if (!ds.drv.CreateSwapchainKHR || !pCreateInfo || !pSwapchain)
        return VK_ERROR_INITIALIZATION_FAILED;

    if (!ds.cfg.pacer.enabled || !ds.pacer.caps.supported)
        return createSwapchainPassthrough(ds, li, pCreateInfo, pAllocator, pSwapchain);

    if (!li || !pacerSurfaceSupported(*li, ds.phys, pCreateInfo->surface)) {
        logMsg(ds.cfg,
               "pacer: skipped on swapchain (surface lacks required VK_EXT_present_timing / "
               "present_id2 / present_wait2 support)");
        return createSwapchainPassthrough(ds, li, pCreateInfo, pAllocator, pSwapchain);
    }

    VkSwapchainCreateInfoKHR ci = *pCreateInfo;
    SwapchainCreatePNextPatch pnextPatch;
    ci.flags |= vkFlags(VK_SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR,
                        VK_SWAPCHAIN_CREATE_PRESENT_WAIT_2_BIT_KHR,
                        VK_SWAPCHAIN_CREATE_PRESENT_TIMING_BIT_EXT);
    ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    pnextPatch.tryPatchModesToFifo(ci);
    hudPatchSwapchainUsage(ds, li, ci);

    const VkResult r = ds.drv.CreateSwapchainKHR(ds.device, &ci, pAllocator, pSwapchain);
    if (r != VK_SUCCESS || *pSwapchain == VK_NULL_HANDLE) return r;
    hudSwapchainCreate(ds, li, &ci, *pSwapchain);

    const auto timeDomain = queryLocalTimeDomainId(ds, *pSwapchain);
    if (!timeDomain || ds.drv.SetSwapchainPresentTimingQueueSizeEXT(
                           ds.device, *pSwapchain, kMinDriverTimingQueue) != VK_SUCCESS) {
        logMsg(
            ds.cfg,
            "pacer: skipped on swapchain {:#x} (failed to initialize VK_EXT_present_timing queue)",
            keyOf(*pSwapchain));
        return r;
    }

    auto sc = std::make_shared<SwapchainState>();
    sc->handle = *pSwapchain;
    sc->localTimeDomainId = timeDomain->domainId;
    sc->sleeper.configure(ds.cfg.pacer.spin);

    bool initialVrrOn = false;
    double minVrrHz = 0.0;
    double maxVrrHz = 0.0;
    bool btrEnabled = false;
    {
        TaggedLock lk(sc->mtx);
        sc->lastTimeDomainsCounter = timeDomain->counter;
        sc->driverTimingQueueSize = kMinDriverTimingQueue;
        sc->calibClock.init(ds.pacer.caps.timestampPeriod);
        sc->pacer.configure(ds.cfg.pacer);
        sc->pacer.setVrrActive(false);

        const MonoTime now = MonoClock::now();
        initialVrrOn = refreshTimingPropertiesLocked(ds, *sc);
        if (!sc->drmVrrAuthoritative &&
            sc->cachedRefreshIntervalNs != kVrrRefreshIntervalSentinel) {
            logMsg(ds.cfg,
                   "pacer: skipped on swapchain {:#x} (no VRR-capable DRM CRTC or wp_presentation "
                   "v3)",
                   keyOf(*pSwapchain));
            return r;
        }
        if (initialVrrOn) {
            sc->pacer.setVrrActive(true);
            setSwapchainVrrTrackerLocked(ds, *sc, VrrState::Active);
            maybeRefreshCalibrationLocked(ds, *sc, now);
        }
        minVrrHz = sc->vrrInfo.minVrrHz;
        maxVrrHz = sc->vrrInfo.maxVrrHz;
        btrEnabled = sc->vrrInfo.btrEnabled;
    }

    {
        auto st = ds.pacer.state.lock();
        st->swapchains[keyOf(*pSwapchain)] = sc;
        st->activeSwapchain = sc;
    }

    logMsg(ds.cfg,
           "pacer: swapchain {:#x} ready (dynamic auto VRR, range {:.0f}-{:.0f} Hz, btr={}, "
           "vrr={})",
           keyOf(*pSwapchain), minVrrHz, maxVrrHz, btrEnabled ? 1 : 0, initialVrrOn ? 1 : 0);
    return r;
}

void dDestroySwapchainKHR(DeviceState& ds, VkSwapchainKHR swapchain,
                          const VkAllocationCallbacks* pAllocator) {
    if (!ds.drv.DestroySwapchainKHR) return;
    hudSwapchainDestroy(ds, swapchain);
    if (swapchain != VK_NULL_HANDLE) {
        std::shared_ptr<SwapchainState> sc;
        {
            auto st = ds.pacer.state.lock();
            auto it = st->swapchains.find(keyOf(swapchain));
            if (it != st->swapchains.end()) {
                sc = std::move(it->second);
                st->swapchains.erase(it);
            }
        }
        if (sc) {
            sc->shuttingDown.store(true, std::memory_order_release);
            PacerStatsSnapshot snap{};
            bool saveSnap = false;
            {
                TaggedLock scLk(sc->mtx);
                setSwapchainVrrTrackerLocked(ds, *sc, VrrState::Inactive);
                if (sc->pacer.isVrrActive()) {
                    snap = sc->pacer.snapshot();
                    saveSnap = (snap.pacedFrames > 0);
                }
            }
            if (saveSnap) {
                auto st = ds.pacer.state.lock();
                st->lastSnapshot = snap;
                st->hasLastSnapshot = true;
            }
        }
    }
    ds.drv.DestroySwapchainKHR(ds.device, swapchain, pAllocator);
}

VkResult dQueuePresentKHR(DeviceState& ds, VkQueue queue, uint32_t queueFamily,
                          const VkPresentInfoKHR* pPresentInfo) {
    if (!ds.drv.QueuePresentKHR) return VK_ERROR_FEATURE_NOT_PRESENT;
    if (!pPresentInfo || pPresentInfo->swapchainCount == 0)
        return ds.drv.QueuePresentKHR(queue, pPresentInfo);
    if (!ds.cfg.pacer.enabled || !ds.pacer.caps.supported)
        return submitPresentWithHud(ds, queue, queueFamily, pPresentInfo);

    // Skip pacing if caller passes VK_KHR_present_id (v1).
    if (findPNext<VkPresentIdKHR>(pPresentInfo->pNext, VK_STRUCTURE_TYPE_PRESENT_ID_KHR))
        return submitPresentWithHud(ds, queue, queueFamily, pPresentInfo);

    const uint32_t count = pPresentInfo->swapchainCount;
    std::shared_ptr<SwapchainState> inlineSc;
    std::vector<std::shared_ptr<SwapchainState>> multiScs;
    std::shared_ptr<SwapchainState>* scs = &inlineSc;
    if (count > 1) {
        multiScs.resize(count);
        scs = multiScs.data();
    }
    for (uint32_t i = 0; i < count; ++i) {
        scs[i] = findSwapchain(ds, pPresentInfo->pSwapchains[i]);
        // VUID-VkPresentTimingsInfoEXT-pSwapchains-12234 requires all swapchains to support timing.
        if (!scs[i]) return submitPresentWithHud(ds, queue, queueFamily, pPresentInfo);
    }

    const auto* origId2 =
        findPNext<VkPresentId2KHR>(pPresentInfo->pNext, VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR);
    const auto* origTimings = findPNext<VkPresentTimingsInfoEXT>(
        pPresentInfo->pNext, VK_STRUCTURE_TYPE_PRESENT_TIMINGS_INFO_EXT);
    const auto* origMode = findPNext<VkSwapchainPresentModeInfoKHR>(
        pPresentInfo->pNext, VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_KHR);

    const MonoTime pollTime = MonoClock::now();
    bool allVrrActive = true;
    for (uint32_t i = 0; i < count; ++i) {
        SwapchainState& sc = *scs[i];
        TaggedLock lk(sc.mtx);
        pollDrmVrrLocked(ds, sc, pollTime);
        if (!sc.pacer.isVrrActive()) {
            if (origId2 && origId2->swapchainCount == count && origId2->pPresentIds)
                sc.lastDriverPresentId = std::max(sc.lastDriverPresentId, origId2->pPresentIds[i]);
            allVrrActive = false;
        }
    }
    if (!allVrrActive) return submitPresentWithHud(ds, queue, queueFamily, pPresentInfo);

    PresentPNextPatcher patcher;
    patcher.prepareArrays(count, origMode);
    bool needReplaceMode = false;
    bool needModifyIds = false;

    uint64_t inlineDriverId = 0;
    std::vector<uint64_t> multiDriverIds;
    uint64_t* scheduledDriverIds = &inlineDriverId;
    if (count > 1) {
        multiDriverIds.assign(count, 0);
        scheduledDriverIds = multiDriverIds.data();
    }

    // Schedule against the instant this present is submitted rather than the timestamp taken
    // before the VRR poll, so the lead PhaseGrid enforces is the lead the driver actually gets.
    const MonoTime submitTime = MonoClock::now();
    for (uint32_t i = 0; i < count; ++i) {
        SwapchainState& sc = *scs[i];
        TaggedLock lk(sc.mtx);

        if (origMode && patcher.modeData && patcher.modeData[i] != VK_PRESENT_MODE_FIFO_KHR) {
            patcher.modeData[i] = VK_PRESENT_MODE_FIFO_KHR;
            needReplaceMode = true;
        }

        const uint64_t appId = (origId2 && origId2->swapchainCount == count && origId2->pPresentIds)
                                   ? origId2->pPresentIds[i]
                                   : 0;
        uint64_t driverId = appId;
        if (driverId == 0 || driverId <= sc.lastDriverPresentId) {
            driverId = sc.lastDriverPresentId + 1;
            needModifyIds = true;
        }
        sc.lastDriverPresentId = driverId;
        recordIdMapLocked(sc, appId, driverId);
        patcher.presentIdData[i] = driverId;
        scheduledDriverIds[i] = driverId;

        VkPresentStageFlagsEXT appStages = 0;
        uint64_t appTargetTime = 0;
        if (origTimings && origTimings->swapchainCount == count && origTimings->pTimingInfos) {
            appStages = origTimings->pTimingInfos[i].presentStageQueries;
            appTargetTime = origTimings->pTimingInfos[i].targetTime;
        }
        buildPresentTimingItem(sc, submitTime, driverId, appId, appStages, appTargetTime,
                               patcher.timingData[i]);
    }

    const bool needAttachId2 = (origId2 == nullptr) || needModifyIds;
    patcher.id2.sType = VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR;
    patcher.id2.swapchainCount = count;
    patcher.id2.pPresentIds = patcher.presentIdData;

    patcher.timings.sType = VK_STRUCTURE_TYPE_PRESENT_TIMINGS_INFO_EXT;
    patcher.timings.swapchainCount = count;
    patcher.timings.pTimingInfos = patcher.timingData;

    patcher.modeInfo.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_KHR;
    patcher.modeInfo.swapchainCount = count;
    patcher.modeInfo.pPresentModes = patcher.modeData;

    const std::span<const std::shared_ptr<SwapchainState>> scSpan{scs, count};
    const std::span<const uint64_t> scheduledIdSpan{scheduledDriverIds, count};

    const VkPresentInfoKHR* submitInfo = pPresentInfo;
    const PresentPNextPatcher::PatchPlan patchPlan{
        .replaceTimingsTarget = origTimings,
        .replaceIdTarget = needAttachId2 ? origId2 : nullptr,
        .replaceModeTarget = needReplaceMode ? origMode : nullptr,
        .attachTimings = true,
        .attachId2 = needAttachId2,
    };
    if (patcher.build(pPresentInfo, patchPlan)) {
        submitInfo = &patcher.info;
    } else {
        // The chain could not be rebuilt safely, so this present carries none of our target
        // times; drop the frames scheduled for it so feedback cannot be paired against them.
        cancelScheduledPresents(scSpan, scheduledIdSpan);
    }

    const VkResult r = submitPresentWithHud(ds, queue, queueFamily, submitInfo);
    if (r < 0) cancelScheduledPresents(scSpan, scheduledIdSpan);

    // Presentation feedback is drained only after the present is submitted: driver query-pool
    // reads and interval sorting must never sit between the application's frame and its present.
    // A VRR-off transition found here applies from the next present.
    const MonoTime postPresentTime = MonoClock::now();
    for (uint32_t i = 0; i < count; ++i) {
        SwapchainState& sc = *scs[i];
        TaggedLock lk(sc.mtx);
        if (!drainDriverTimingsLocked(ds, sc, postPresentTime))
            applyVrrStateLocked(ds, sc, VrrState::Inactive, postPresentTime);
    }
    return r;
}

VkResult dWaitForPresent2KHR(DeviceState& ds, VkSwapchainKHR swapchain,
                             const VkPresentWait2InfoKHR* pPresentWait2Info) {
    if (!pPresentWait2Info) return VK_ERROR_INITIALIZATION_FAILED;
    if (!ds.drv.WaitForPresent2KHR) return VK_ERROR_FEATURE_NOT_PRESENT;

    std::shared_ptr<SwapchainState> sc = findSwapchain(ds, swapchain);
    if (!sc) return ds.drv.WaitForPresent2KHR(ds.device, swapchain, pPresentWait2Info);

    bool vrrActive = false;
    uint64_t driverId = pPresentWait2Info->presentId;
    {
        TaggedLock lk(sc->mtx);
        vrrActive = sc->pacer.isVrrActive();
        if (vrrActive) driverId = mapAppToDriverIdLocked(*sc, pPresentWait2Info->presentId);
    }
    if (!vrrActive) return ds.drv.WaitForPresent2KHR(ds.device, swapchain, pPresentWait2Info);

    const MonoTime callStart = MonoClock::now();
    VkPresentWait2InfoKHR patched = *pPresentWait2Info;
    patched.presentId = driverId;
    const VkResult r = ds.drv.WaitForPresent2KHR(ds.device, swapchain, &patched);
    if (r != VK_SUCCESS) return r;

    const std::optional<Nanos> waitTimeout =
        (pPresentWait2Info->timeout == UINT64_MAX)
            ? std::nullopt
            : std::optional<Nanos>{Nanos{static_cast<int64_t>(std::min<uint64_t>(
                  pPresentWait2Info->timeout, static_cast<uint64_t>(INT64_MAX)))}};

    std::optional<MonoTime> wakeDeadline;
    MonoTime nowAfterWait = MonoClock::now();
    {
        TaggedLock lk(sc->mtx);
        if (!sc->pacer.isVrrActive()) return r;
        if (!drainDriverTimingsLocked(ds, *sc, nowAfterWait)) {
            applyVrrStateLocked(ds, *sc, VrrState::Inactive, nowAfterWait);
            return r;
        }
        wakeDeadline = sc->pacer.computeJitWakeTime(driverId, nowAfterWait, waitTimeout, callStart);
    }

    Nanos slept{0};
    if (wakeDeadline && *wakeDeadline > nowAfterWait) {
        sc->sleeper.sleepUntil(*wakeDeadline, &sc->shuttingDown);
        const MonoTime afterSleep = MonoClock::now();
        slept = clampNonNeg(afterSleep - nowAfterWait);
        nowAfterWait = afterSleep;
    }

    {
        TaggedLock lk(sc->mtx);
        if (sc->pacer.isVrrActive()) {
            sc->pacer.setSpinTailObserved(sc->sleeper.observedSpin());
            sc->pacer.onFrameWake(driverId, nowAfterWait, slept);
        }
    }
    return r;
}

VkResult dSetSwapchainPresentTimingQueueSizeEXT(DeviceState& ds, VkSwapchainKHR swapchain,
                                                uint32_t size) {
    if (!ds.drv.SetSwapchainPresentTimingQueueSizeEXT) return VK_ERROR_FEATURE_NOT_PRESENT;
    std::shared_ptr<SwapchainState> sc = findSwapchain(ds, swapchain);
    if (!sc) return ds.drv.SetSwapchainPresentTimingQueueSizeEXT(ds.device, swapchain, size);

    TaggedLock lk(sc->mtx);
    sc->appTimingQueueSize = size;
    const uint32_t targetDriverSize = std::max(size, kMinDriverTimingQueue);
    if (targetDriverSize <= sc->driverTimingQueueSize) return VK_SUCCESS;
    const VkResult r =
        ds.drv.SetSwapchainPresentTimingQueueSizeEXT(ds.device, swapchain, targetDriverSize);
    if (r == VK_SUCCESS) sc->driverTimingQueueSize = targetDriverSize;
    return r;
}

VkResult
dGetSwapchainTimingPropertiesEXT(DeviceState& ds, VkSwapchainKHR swapchain,
                                 VkSwapchainTimingPropertiesEXT* pSwapchainTimingProperties,
                                 uint64_t* pSwapchainTimingPropertiesCounter) {
    if (!ds.drv.GetSwapchainTimingPropertiesEXT) return VK_ERROR_FEATURE_NOT_PRESENT;
    const VkResult r = ds.drv.GetSwapchainTimingPropertiesEXT(
        ds.device, swapchain, pSwapchainTimingProperties, pSwapchainTimingPropertiesCounter);
    if (r != VK_SUCCESS || !pSwapchainTimingProperties) return r;

    std::shared_ptr<SwapchainState> sc = findSwapchain(ds, swapchain);
    if (!sc) return r;

    TaggedLock lk(sc->mtx);
    const Nanos refreshDur{static_cast<int64_t>(pSwapchainTimingProperties->refreshDuration)};
    sc->cachedRefreshDuration = refreshDur;
    sc->cachedRefreshIntervalNs = pSwapchainTimingProperties->refreshInterval;
    if (pSwapchainTimingPropertiesCounter) {
        sc->cachedTimingPropertiesCounter = *pSwapchainTimingPropertiesCounter;
        sc->lastTimingPropertiesCounter =
            std::max(sc->lastTimingPropertiesCounter, *pSwapchainTimingPropertiesCounter);
    }
    sc->pacer.setDisplayTiming(refreshDur, pSwapchainTimingProperties->refreshInterval);
    if (pSwapchainTimingProperties->refreshInterval == kVrrRefreshIntervalSentinel)
        applyVrrStateLocked(ds, *sc, VrrState::Active, MonoClock::now());
    else if (pSwapchainTimingProperties->refreshInterval > 0 && refreshDur > Nanos::zero())
        applyVrrStateLocked(ds, *sc, VrrState::Inactive, MonoClock::now());
    else
        setSwapchainVrrTrackerLocked(
            ds, *sc, sc->pacer.isVrrActive() ? VrrState::Active : VrrState::Inactive);
    return r;
}

VkResult dGetPastPresentationTimingEXT(
    DeviceState& ds, const VkPastPresentationTimingInfoEXT* pPastPresentationTimingInfo,
    VkPastPresentationTimingPropertiesEXT* pPastPresentationTimingProperties) {
    if (!ds.drv.GetPastPresentationTimingEXT || !pPastPresentationTimingInfo ||
        !pPastPresentationTimingProperties)
        return VK_ERROR_FEATURE_NOT_PRESENT;

    std::shared_ptr<SwapchainState> sc = findSwapchain(ds, pPastPresentationTimingInfo->swapchain);
    if (!sc)
        return ds.drv.GetPastPresentationTimingEXT(ds.device, pPastPresentationTimingInfo,
                                                   pPastPresentationTimingProperties);

    {
        TaggedLock lk(sc->mtx);
        if (sc->pacer.isVrrActive() || !sc->appReplayRing.empty()) {
            if (sc->pacer.isVrrActive()) drainDriverTimingsLocked(ds, *sc, MonoClock::now());

            pPastPresentationTimingProperties->timingPropertiesCounter =
                sc->lastTimingPropertiesCounter;
            pPastPresentationTimingProperties->timeDomainsCounter = sc->lastTimeDomainsCounter;

            if (!pPastPresentationTimingProperties->pPresentationTimings) {
                pPastPresentationTimingProperties->presentationTimingCount =
                    static_cast<uint32_t>(sc->appReplayRing.size());
                return VK_SUCCESS;
            }

            const uint32_t toCopy =
                std::min<uint32_t>(pPastPresentationTimingProperties->presentationTimingCount,
                                   static_cast<uint32_t>(sc->appReplayRing.size()));
            for (uint32_t i = 0; i < toCopy; ++i) {
                copyReplayTimingRecord(sc->appReplayRing.front(),
                                       pPastPresentationTimingProperties->pPresentationTimings[i]);
                sc->appReplayRing.pop_front();
            }
            pPastPresentationTimingProperties->presentationTimingCount = toCopy;
            return sc->appReplayRing.empty() ? VK_SUCCESS : VK_INCOMPLETE;
        }
    }
    return ds.drv.GetPastPresentationTimingEXT(ds.device, pPastPresentationTimingInfo,
                                               pPastPresentationTimingProperties);
}

void dAntiLagUpdateAMD(DeviceState& ds, const VkAntiLagDataAMD* pData) {
    if (!ds.drv.AntiLagUpdateAMD || !pData) return;
    if (!ds.cfg.pacer.enabled || !ds.pacer.caps.supported || !ds.pacer.gpuTracker.isActive()) {
        ds.drv.AntiLagUpdateAMD(ds.device, pData);
        return;
    }

    // Disable the driver's competing Anti-Lag sleep loop while our pacer owns VRR frame pacing.
    VkAntiLagDataAMD patched = *pData;
    patched.mode = VK_ANTI_LAG_MODE_OFF_AMD;
    ds.drv.AntiLagUpdateAMD(ds.device, &patched);
}

std::optional<PacerStatsSnapshot> dGetPacerStats(DeviceState& ds) {
    if (!ds.cfg.pacer.enabled || !ds.pacer.caps.supported) return std::nullopt;
    std::shared_ptr<SwapchainState> sc;
    {
        auto st = ds.pacer.state.lock();
        sc = st->activeSwapchain.lock();
        if (!sc) {
            if (!st->hasLastSnapshot || st->lastSnapshot.pacedFrames == 0) return std::nullopt;
            return st->lastSnapshot;
        }
    }
    TaggedLock lk(sc->mtx);
    if (!sc->pacer.isVrrActive()) return std::nullopt;
    const PacerStatsSnapshot snap = sc->pacer.snapshot();
    if (snap.pacedFrames == 0) return std::nullopt;
    return snap;
}

void pacerDeviceDestroy(DeviceState& ds) {
    std::vector<std::shared_ptr<SwapchainState>> remaining;
    {
        auto st = ds.pacer.state.lock();
        remaining.reserve(st->swapchains.size());
        for (auto& kv : st->swapchains)
            if (kv.second) remaining.push_back(std::move(kv.second));
        st->swapchains.clear();
        st->activeSwapchain.reset();
    }
    for (const auto& sc : remaining) {
        sc->shuttingDown.store(true, std::memory_order_release);
        TaggedLock scLk(sc->mtx);
        setSwapchainVrrTrackerLocked(ds, *sc, VrrState::Inactive);
    }
    ds.pacer.gpuTracker.destroy(ds);
}

} // namespace vktuning
