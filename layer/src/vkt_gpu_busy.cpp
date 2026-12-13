// vkt_gpu_busy.cpp -- GFX+Compute hardware timestamp injection and interval-union GPU busy math.
#include "vkt_gpu_busy.h"

#include <algorithm>
#include <array>
#include <optional>
#include <ranges>
#include <span>

#include "vkt_constants.h"
#include "vkt_device.h"
#include "vkt_util.h"
#include "vkt_util_lock.h"
#include "vkt_util_vk.h"

namespace vktuning {

namespace {

size_t knownSubmitPNextSize(VkStructureType st) {
    switch (st) {
    case VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO:
        return sizeof(VkTimelineSemaphoreSubmitInfo);
    case VK_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO:
        return sizeof(VkDeviceGroupSubmitInfo);
    case VK_STRUCTURE_TYPE_PROTECTED_SUBMIT_INFO:
        return sizeof(VkProtectedSubmitInfo);
    case VK_STRUCTURE_TYPE_PERFORMANCE_QUERY_SUBMIT_INFO_KHR:
        return sizeof(VkPerformanceQuerySubmitInfoKHR);
    case VK_STRUCTURE_TYPE_FRAME_BOUNDARY_EXT:
        return sizeof(VkFrameBoundaryEXT);
    case VK_STRUCTURE_TYPE_LATENCY_SUBMISSION_PRESENT_ID_NV:
        return sizeof(VkLatencySubmissionPresentIdNV);
    default:
        return 0;
    }
}

bool shouldSkipSubmitV1(const VkSubmitInfo& s) {
    const auto* prot =
        findPNext<VkProtectedSubmitInfo>(s.pNext, VK_STRUCTURE_TYPE_PROTECTED_SUBMIT_INFO);
    if (prot && prot->protectedSubmit == VK_TRUE) return true;
    const auto* dg =
        findPNext<VkDeviceGroupSubmitInfo>(s.pNext, VK_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO);
    return dg && dg->commandBufferCount > 0;
}

struct SubmitSpan {
    size_t firstIdx = 0;
    size_t lastIdx = 0;
    bool hasExternalWaits = false;
};

template <VkStruct SubmitT, std::predicate<const SubmitT&> SkipFn,
          std::invocable<const SubmitT&> CbCountFn, std::invocable<const SubmitT&> WaitCountFn>
[[nodiscard]] std::optional<SubmitSpan> findSubmitSpan(std::span<const SubmitT> submits,
                                                       SkipFn&& shouldSkip, CbCountFn&& cbCount,
                                                       WaitCountFn&& waitCount) {
    SubmitSpan span{};
    bool found = false;
    for (size_t i = 0; i < submits.size(); ++i) {
        if (shouldSkip(submits[i])) return std::nullopt;
        if (cbCount(submits[i]) > 0) {
            if (!found) {
                span.firstIdx = i;
                found = true;
            }
            span.lastIdx = i;
        }
    }
    if (!found) return std::nullopt;
    for (size_t i = 0; i <= span.firstIdx; ++i) {
        if (waitCount(submits[i]) > 0) {
            span.hasExternalWaits = true;
            break;
        }
    }
    return span;
}

enum class SubmitWrapMode : uint8_t { SingleSubmit, SplitSubmits };

template <std::copyable ItemT>
void wrapSubmitItems(std::span<const ItemT> firstItems, std::span<const ItemT> lastItems,
                     SubmitWrapMode mode, const ItemT& beginItem, const ItemT& endItem,
                     std::vector<ItemT>& outFirst, std::vector<ItemT>& outLast) {
    outFirst.clear();
    outLast.clear();
    if (mode == SubmitWrapMode::SingleSubmit) {
        outFirst.reserve(firstItems.size() + 2);
        outFirst.push_back(beginItem);
        outFirst.insert(outFirst.end(), firstItems.begin(), firstItems.end());
        outFirst.push_back(endItem);
        return;
    }
    outFirst.reserve(firstItems.size() + 1);
    outFirst.push_back(beginItem);
    outFirst.insert(outFirst.end(), firstItems.begin(), firstItems.end());

    outLast.reserve(lastItems.size() + 1);
    outLast.insert(outLast.end(), lastItems.begin(), lastItems.end());
    outLast.push_back(endItem);
}

struct SafetySubmitScratch {
    std::vector<VkSubmitInfo> v1Submits;
    TimelineSignalScratch v1TlScratch;

    std::vector<VkSubmitInfo2> v2Submits;
    std::vector<VkSemaphoreSubmitInfo> v2SigSems;
};

SafetySubmitScratch& safetyTls() {
    static thread_local SafetySubmitScratch s;
    return s;
}

void appendSafetySignalV1(std::vector<VkSubmitInfo>& submits, const SafetySignal& sig,
                          SafetySubmitScratch& ss) {
    appendTimelineSignalToBatch<VkSubmitInfo, VK_STRUCTURE_TYPE_SUBMIT_INFO>(
        submits, sig.semaphore, sig.value, knownSubmitPNextSize, ss.v1TlScratch);
}

void appendSafetySignalV2(std::vector<VkSubmitInfo2>& submits, const SafetySignal& sig,
                          SafetySubmitScratch& ss) {
    if (sig.semaphore == VK_NULL_HANDLE || submits.empty()) return;
    VkSubmitInfo2& back = submits.back();
    ss.v2SigSems.clear();
    ss.v2SigSems.reserve(back.signalSemaphoreInfoCount + 1);
    if (back.signalSemaphoreInfoCount > 0 && back.pSignalSemaphoreInfos)
        ss.v2SigSems.insert(ss.v2SigSems.end(), back.pSignalSemaphoreInfos,
                            back.pSignalSemaphoreInfos + back.signalSemaphoreInfoCount);

    VkSemaphoreSubmitInfo tlSig{};
    tlSig.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    tlSig.semaphore = sig.semaphore;
    tlSig.value = sig.value;
    tlSig.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    ss.v2SigSems.push_back(tlSig);

    back.signalSemaphoreInfoCount = static_cast<uint32_t>(ss.v2SigSems.size());
    back.pSignalSemaphoreInfos = ss.v2SigSems.data();
}

VkResult passThroughV1(DeviceState& ds, VkQueue queue, std::span<const VkSubmitInfo> submits,
                       VkFence fence, const SafetySignal& sig) {
    if (sig.semaphore == VK_NULL_HANDLE || submits.empty())
        return ds.drv.QueueSubmit(queue, static_cast<uint32_t>(submits.size()), submits.data(),
                                  fence);

    SafetySubmitScratch& ss = safetyTls();
    ss.v1Submits.assign(submits.begin(), submits.end());
    appendSafetySignalV1(ss.v1Submits, sig, ss);
    return ds.drv.QueueSubmit(queue, static_cast<uint32_t>(ss.v1Submits.size()),
                              ss.v1Submits.data(), fence);
}

VkResult passThroughV2(VkQueue queue, std::span<const VkSubmitInfo2> submits, VkFence fence,
                       PFN_vkQueueSubmit2 fn, const SafetySignal& sig) {
    if (sig.semaphore == VK_NULL_HANDLE || submits.empty())
        return fn(queue, static_cast<uint32_t>(submits.size()), submits.data(), fence);

    SafetySubmitScratch& ss = safetyTls();
    ss.v2Submits.assign(submits.begin(), submits.end());
    appendSafetySignalV2(ss.v2Submits, sig, ss);
    return fn(queue, static_cast<uint32_t>(ss.v2Submits.size()), ss.v2Submits.data(), fence);
}

bool hasTimestampDriverFns(const DriverFns& drv) {
    return drv.CreateCommandPool && drv.DestroyCommandPool && drv.AllocateCommandBuffers &&
           drv.BeginCommandBuffer && drv.EndCommandBuffer && drv.CmdWriteTimestamp2 &&
           drv.CreateQueryPool && drv.DestroyQueryPool && drv.ResetQueryPool &&
           drv.GetQueryPoolResults;
}

bool recordTimestampPair(DeviceState& ds, vk::QueryPool qp, vk::CommandBuffer beginCb,
                         vk::CommandBuffer endCb, uint32_t slot) {
    const vk::CommandBufferBeginInfo cbbi{vk::CommandBufferUsageFlagBits::eSimultaneousUse};

    if (beginCb.begin(cbbi, ds.vkDisp) != vk::Result::eSuccess) return false;
    beginCb.writeTimestamp2(vk::PipelineStageFlagBits2::eTopOfPipe, qp, slot * 2, ds.vkDisp);
    if (beginCb.end(ds.vkDisp) != vk::Result::eSuccess) return false;

    if (endCb.begin(cbbi, ds.vkDisp) != vk::Result::eSuccess) return false;
    endCb.writeTimestamp2(vk::PipelineStageFlagBits2::eBottomOfPipe, qp, slot * 2 + 1, ds.vkDisp);
    return endCb.end(ds.vkDisp) == vk::Result::eSuccess;
}

} // namespace

// ----------------------------------------------------------- GpuBusyAccumulator

GpuBusyAccumulator::GpuBusyAccumulator() {
    // Rolling median (P50) over 16 frames tracks sustained GPU frame time without upward
    // quantile bias while rejecting single-frame spikes and decaying promptly when load drops.
    EnvelopeTracker<kBusyWindow, Nanos>::Params ep{};
    ep.percentile = 50;
    ep.pad = Nanos::zero();
    ep.decayShift = 2;
    ep.attackRawSample = false;
    activeEnvelope_.configure(ep);
}

void GpuBusyAccumulator::reset() {
    intervals_.clear();
    frameEnds_.clear();
    lastFrameEnd_ = MonoTime{};
    activeEnvelope_.reset();
    dampedQueueDelay_ = Nanos::zero();
    lastTelemetry_ = GpuBusyTelemetry{};
}

void GpuBusyAccumulator::addSubmitSample(const GpuSubmitSample& s) {
    if (s.beginMono == MonoTime{} || s.endMono <= s.beginMono) return;
    if (s.endMono - s.beginMono > kMaxSingleInterval) return;

    Nanos qDelay{0};
    bool hasQDelay = false;
    if (!s.hasExternalWaits && s.submitMono != MonoTime{}) {
        qDelay = std::min<Nanos>(clampNonNeg(s.beginMono - s.submitMono), kMaxQueueDelay);
        hasQDelay = true;
    }
    intervals_.push(Interval{s.beginMono, s.endMono, s.submitMono, qDelay, hasQDelay});
}

Nanos GpuBusyAccumulator::unionDurationInWindow(MonoTime winStart, MonoTime winEnd) const {
    if (winEnd <= winStart || intervals_.empty()) return Nanos::zero();

    clipScratch_.clear();
    for (uint32_t i = 0; i < intervals_.count(); ++i) {
        const Interval& iv = intervals_[i];
        if (iv.end <= winStart || iv.begin >= winEnd) continue;
        const MonoTime a = std::max(iv.begin, winStart);
        const MonoTime b = std::min(iv.end, winEnd);
        if (b > a) clipScratch_.push_back(Interval{a, b, iv.submit, Nanos::zero(), false});
    }
    if (clipScratch_.empty()) return Nanos::zero();

    std::ranges::sort(clipScratch_,
                      [](const Interval& x, const Interval& y) { return x.begin < y.begin; });

    Nanos total{0};
    MonoTime curA = clipScratch_[0].begin;
    MonoTime curB = clipScratch_[0].end;
    for (size_t i = 1; i < clipScratch_.size(); ++i) {
        const Interval& iv = clipScratch_[i];
        // Bridge short GPU-side gaps (CP/IB switches, cross-queue handoffs, compositor/scheduler
        // preemptions) strictly when the next submit was already queued on the CPU before curB
        // finished on the GPU, leaving genuine CPU idle gaps and long waits unbridged.
        const bool queuedGapBridge = iv.begin > curB && (iv.begin - curB) <= kMaxQueuedGpuGap &&
                                     iv.submit != MonoTime{} &&
                                     iv.submit <= curB + kQueuedSubmitSlack;
        if (iv.begin <= curB || queuedGapBridge) {
            if (iv.end > curB) curB = iv.end;
        } else {
            total += (curB - curA);
            curA = iv.begin;
            curB = iv.end;
        }
    }
    total += (curB - curA);
    return total;
}

void GpuBusyAccumulator::updateDampedQueueDelay(MonoTime prevEnd, MonoTime frameEnd) {
    // Damped anti-ping-pong queuing delay strictly for wait-free submits in this frame.
    auto frameDelays = intervals_.active() |
                       std::views::filter([prevEnd, frameEnd](const Interval& iv) {
                           return iv.hasQueueDelay && iv.end <= frameEnd &&
                                  (prevEnd == MonoTime{} || iv.end > prevEnd);
                       }) |
                       std::views::transform(&Interval::queueDelay);
    const std::optional<Nanos> minFrameDelay =
        std::ranges::fold_left_first(frameDelays, [](Nanos a, Nanos b) { return std::min(a, b); });
    if (minFrameDelay) {
        const Nanos nextQ = -(dampedQueueDelay_ / 4) + (*minFrameDelay / 2);
        dampedQueueDelay_ = clampNonNeg(nextQ);
    } else if (dampedQueueDelay_ > Nanos::zero()) {
        dampedQueueDelay_ = (dampedQueueDelay_ * 3) / 4;
    }
}

MonoTime GpuBusyAccumulator::selectBusyWindowStart(MonoTime prevEnd, MonoTime frameEnd) const {
    // Choose a complete-frame window [winStart, frameEnd] spanning ~180 ms
    // (capped at kMaxBusyWindow) so active spans and inter-frame idle gaps align cleanly.
    MonoTime winStart = prevEnd;
    for (uint32_t back = 1; back < frameEnds_.count(); ++back) {
        const MonoTime cand = frameEnds_.fromNewest(back);
        if (cand == MonoTime{} || cand >= frameEnd) continue;
        const Nanos span = frameEnd - cand;
        if (span > kMaxBusyWindow) break;
        winStart = cand;
        if (span >= kTargetBusyWindow) break;
    }
    return winStart;
}

GpuBusyTelemetry GpuBusyAccumulator::onFrameCompleted(MonoTime frameGpuEndMono) {
    if (frameGpuEndMono == MonoTime{}) return lastTelemetry_;
    if (lastFrameEnd_ != MonoTime{} && frameGpuEndMono <= lastFrameEnd_) return lastTelemetry_;

    const MonoTime prevEnd = lastFrameEnd_;
    lastFrameEnd_ = frameGpuEndMono;
    frameEnds_.push(frameGpuEndMono);

    updateDampedQueueDelay(prevEnd, frameGpuEndMono);
    if (prevEnd == MonoTime{} || intervals_.empty()) return lastTelemetry_;

    // Long stall / pause: keep tracking fresh from this boundary.
    if (frameGpuEndMono - prevEnd > kMaxSingleInterval) return lastTelemetry_;

    const Nanos frameActive = unionDurationInWindow(prevEnd, frameGpuEndMono);
    if (frameActive > Nanos::zero()) activeEnvelope_.push(frameActive);

    const MonoTime winStart = selectBusyWindowStart(prevEnd, frameGpuEndMono);
    const Nanos winSpan = frameGpuEndMono - winStart;
    if (winSpan <= Nanos::zero()) return lastTelemetry_;

    const Nanos unionBusy = unionDurationInWindow(winStart, frameGpuEndMono);
    lastTelemetry_.busyFraction = std::clamp(NanosF{unionBusy} / NanosF{winSpan}, 0.0, 1.0);
    lastTelemetry_.frameActive = frameActive;
    lastTelemetry_.activeEnvelope = activeEnvelope_.value();
    lastTelemetry_.queueDelay = clampNonNeg(dampedQueueDelay_);
    lastTelemetry_.valid = (activeEnvelope_.count() >= 2 && unionBusy > Nanos::zero());
    return lastTelemetry_;
}

// ---------------------------------------------------------- GpuTimestampTracker

struct PendingTsSlot {
    MonoTime submitMono{};
    bool hasExternalWaits = false;
};

struct RawTsSample {
    uint64_t t0 = 0;
    uint64_t t1 = 0;
    MonoTime submitMono{};
    bool hasExternalWaits = false;
};

struct alignas(64) QueueTsContext {
    struct QueueTsLock {};
    static constexpr uint32_t kSlots = kTsRingSlots;

    TaggedMutex<QueueTsLock> mtx;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    OwnedCommandPool cmdPool VKT_GUARDED_BY(mtx);
    OwnedQueryPool queryPool VKT_GUARDED_BY(mtx);
    std::vector<VkCommandBuffer> beginCbs VKT_GUARDED_BY(mtx);
    std::vector<VkCommandBuffer> endCbs VKT_GUARDED_BY(mtx);
    std::vector<PendingTsSlot> slots VKT_GUARDED_BY(mtx);
    // Pairs of (timestamp64, availability64) for up to kSlots * 2 queries.
    std::vector<uint64_t> rawResultsScratch VKT_GUARDED_BY(mtx);
    std::vector<RawTsSample> stashed VKT_GUARDED_BY(mtx);

    // Reusable per-queue submit scratch buffers (zero steady-state heap allocs).
    std::vector<VkSubmitInfo> v1SubmitsScratch VKT_GUARDED_BY(mtx);
    std::vector<VkCommandBuffer> v1FirstCbsScratch VKT_GUARDED_BY(mtx);
    std::vector<VkCommandBuffer> v1LastCbsScratch VKT_GUARDED_BY(mtx);

    std::vector<VkSubmitInfo2> v2SubmitsScratch VKT_GUARDED_BY(mtx);
    std::vector<VkCommandBufferSubmitInfo> v2FirstCbsScratch VKT_GUARDED_BY(mtx);
    std::vector<VkCommandBufferSubmitInfo> v2LastCbsScratch VKT_GUARDED_BY(mtx);

    uint32_t head VKT_GUARDED_BY(mtx) = 0;
    uint32_t tail VKT_GUARDED_BY(mtx) = 0;
    bool ready VKT_GUARDED_BY(mtx) = false;

    bool init(DeviceState& ds) {
        TaggedLock lk(mtx);
        auto cpRes = ds.vkDevice().createCommandPoolUnique(
            vk::CommandPoolCreateInfo{{}, queueFamily}, nullptr, ds.vkDisp);
        if (cpRes.result != vk::Result::eSuccess) return false;
        cmdPool = std::move(cpRes.value);

        auto qpRes = ds.vkDevice().createQueryPoolUnique(
            vk::QueryPoolCreateInfo{{}, vk::QueryType::eTimestamp, kSlots * 2}, nullptr, ds.vkDisp);
        if (qpRes.result != vk::Result::eSuccess) return false;
        queryPool = std::move(qpRes.value);

        ds.vkDevice().resetQueryPool(*queryPool, 0, kSlots * 2, ds.vkDisp);

        auto cbRes = ds.vkDevice().allocateCommandBuffers(
            vk::CommandBufferAllocateInfo{*cmdPool, vk::CommandBufferLevel::ePrimary, kSlots * 2},
            ds.vkDisp);
        if (cbRes.result != vk::Result::eSuccess || cbRes.value.size() < kSlots * 2) return false;

        // Stamp the loader dispatch table onto layer-owned command buffers so downstream layers
        // (such as validation layers) can resolve the parent VkDevice dispatch key.
        if (ds.setDeviceLoaderData && std::ranges::any_of(cbRes.value, [&](vk::CommandBuffer cb) {
                return ds.setDeviceLoaderData(ds.device, static_cast<VkCommandBuffer>(cb)) !=
                       VK_SUCCESS;
            })) {
            return false;
        }

        beginCbs.resize(kSlots, VK_NULL_HANDLE);
        endCbs.resize(kSlots, VK_NULL_HANDLE);
        slots.resize(kSlots);
        rawResultsScratch.resize(kSlots * 4, 0);
        for (uint32_t i = 0; i < kSlots; ++i) {
            const vk::CommandBuffer bcb = cbRes.value[i * 2];
            const vk::CommandBuffer ecb = cbRes.value[i * 2 + 1];
            beginCbs[i] = static_cast<VkCommandBuffer>(bcb);
            endCbs[i] = static_cast<VkCommandBuffer>(ecb);
            if (!recordTimestampPair(ds, *queryPool, bcb, ecb, i)) return false;
        }
        ready = true;
        return true;
    }

    // Zero-syscall drain: reads host-mapped query pool availability in FIFO queue order and
    // resets completed chunks on the CPU via vkResetQueryPool.
    void drainCompletedToStashLocked(DeviceState& ds) VKT_REQUIRES(mtx) {
        if (!ready || head == tail || !ds.drv.GetQueryPoolResults) return;

        const uint32_t pending = tail - head;
        uint32_t consumed = 0;
        while (consumed < pending) {
            const uint32_t startSlot = (head + consumed) % kSlots;
            const uint32_t chunk = std::min(pending - consumed, kSlots - startSlot);
            const vk::Result r = ds.vkDevice().getQueryPoolResults(
                *queryPool, startSlot * 2, chunk * 2,
                sizeof(uint64_t) * static_cast<size_t>(chunk) * 4, rawResultsScratch.data(),
                sizeof(uint64_t) * 2,
                vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWithAvailability,
                ds.vkDisp);
            if (r != vk::Result::eSuccess && r != vk::Result::eNotReady) break;

            uint32_t chunkReady = 0;
            for (uint32_t i = 0; i < chunk; ++i) {
                const uint64_t t0 = rawResultsScratch[i * 4];
                const uint64_t a0 = rawResultsScratch[i * 4 + 1];
                const uint64_t t1 = rawResultsScratch[i * 4 + 2];
                const uint64_t a1 = rawResultsScratch[i * 4 + 3];
                if (a0 == 0 || a1 == 0) break;
                chunkReady++;
                if (t0 == 0 || t1 <= t0) continue;
                const PendingTsSlot& sl = slots[(startSlot + i) % kSlots];
                if (stashed.size() < kMaxTsStash)
                    stashed.push_back(RawTsSample{t0, t1, sl.submitMono, sl.hasExternalWaits});
            }
            if (chunkReady > 0) {
                ds.vkDevice().resetQueryPool(*queryPool, startSlot * 2, chunkReady * 2, ds.vkDisp);
                consumed += chunkReady;
            }
            if (chunkReady < chunk) break;
        }
        head += consumed;
    }

    void harvestLocked(DeviceState& ds, const CalibratedClock& clock,
                       std::vector<GpuSubmitSample>& out) VKT_REQUIRES(mtx) {
        drainCompletedToStashLocked(ds);
        if (stashed.empty() || !clock.valid) return;
        for (const RawTsSample& raw : stashed) {
            const auto beginMono = clock.deviceTickToMono(raw.t0);
            const auto endMono = clock.deviceTickToMono(raw.t1);
            if (beginMono && endMono && *endMono > *beginMono)
                out.push_back(
                    GpuSubmitSample{*beginMono, *endMono, raw.submitMono, raw.hasExternalWaits});
        }
        stashed.clear();
    }

    bool ensureSlotLocked(DeviceState& ds) VKT_REQUIRES(mtx) {
        if (tail - head < kSlots) return true;
        drainCompletedToStashLocked(ds);
        return (tail - head) < kSlots;
    }

    void commitSlotLocked(uint32_t slotIdx, MonoTime submitMono, bool hasExternalWaits)
        VKT_REQUIRES(mtx) {
        slots[slotIdx] = PendingTsSlot{submitMono, hasExternalWaits};
        tail++;
    }

    void destroyLocked() VKT_REQUIRES(mtx) {
        queryPool.reset();
        cmdPool.reset();
        ready = false;
    }

    void destroy() {
        TaggedLock lk(mtx);
        destroyLocked();
    }
};

GpuTimestampTracker::GpuTimestampTracker() = default;
GpuTimestampTracker::~GpuTimestampTracker() = default;

QueueTsContext* GpuTimestampTracker::findQueueCtx(VkQueue queue) const {
    QueueTsContext* found = nullptr;
    return queueReg_.find(keyOf(queue),
                          [&found](const QueueTsSlot& slot) {
                              found = slot.ctx.load(std::memory_order_acquire);
                              return found != nullptr;
                          })
               ? found
               : nullptr;
}

QueueTsContext* GpuTimestampTracker::getOrCreateQueueCtx(DeviceState& ds, VkQueue queue,
                                                         uint32_t queueFamily) {
    if (queue == VK_NULL_HANDLE) return nullptr;
    if (QueueTsContext* fast = findQueueCtx(queue)) return fast;

    if (queueFamily >= ds.queueFamilyCanTimestamp.size() ||
        !ds.queueFamilyCanTimestamp[queueFamily])
        return nullptr;

    {
        TaggedLock lk(mtx_);
        if (destroyed_) return nullptr;
        if (QueueTsContext* existing = findQueueCtx(queue)) return existing;
    }

    if (!hasTimestampDriverFns(ds.drv)) return nullptr;

    auto ctx = std::make_unique<QueueTsContext>();
    ctx->queue = queue;
    ctx->queueFamily = queueFamily;
    if (!ctx->init(ds)) return nullptr;

    TaggedLock lk(mtx_);
    // cppcheck-suppress knownConditionTrueFalse
    if (destroyed_) return nullptr;
    if (QueueTsContext* existing = findQueueCtx(queue)) return existing;
    QueueTsContext* raw = ctx.get();
    ownedCtxs_.push_back(std::move(ctx));
    queueReg_.insert(
        keyOf(queue), [](const QueueTsSlot&) { return false; },
        [raw](QueueTsSlot& slot) { slot.ctx.store(raw, std::memory_order_release); });
    return raw;
}

VkResult GpuTimestampTracker::submitV1(DeviceState& ds, VkQueue queue, uint32_t queueFamily,
                                       uint32_t submitCount, const VkSubmitInfo* pSubmits,
                                       VkFence fence, const SafetySignal& safetySig) {
    const std::span<const VkSubmitInfo> submits =
        pSubmits ? std::span(pSubmits, submitCount) : std::span<const VkSubmitInfo>{};
    if (!isActive() || submits.empty()) return passThroughV1(ds, queue, submits, fence, safetySig);

    const auto span = findSubmitSpan(
        submits, shouldSkipSubmitV1, [](const VkSubmitInfo& s) { return s.commandBufferCount; },
        [](const VkSubmitInfo& s) { return s.waitSemaphoreCount; });
    if (!span) return passThroughV1(ds, queue, submits, fence, safetySig);

    QueueTsContext* ctx = getOrCreateQueueCtx(ds, queue, queueFamily);
    if (!ctx) return passThroughV1(ds, queue, submits, fence, safetySig);

    {
        TaggedLock lk(ctx->mtx);
        if (ctx->ready) {
            if (ctx->ensureSlotLocked(ds)) {
                const uint32_t slotIdx = ctx->tail % QueueTsContext::kSlots;

                ctx->v1SubmitsScratch.assign(submits.begin(), submits.end());
                VkSubmitInfo& firstSub = ctx->v1SubmitsScratch[span->firstIdx];
                VkSubmitInfo& lastSub = ctx->v1SubmitsScratch[span->lastIdx];
                const SubmitWrapMode wrapMode = (span->firstIdx == span->lastIdx)
                                                    ? SubmitWrapMode::SingleSubmit
                                                    : SubmitWrapMode::SplitSubmits;
                wrapSubmitItems(std::span(firstSub.pCommandBuffers, firstSub.commandBufferCount),
                                std::span(lastSub.pCommandBuffers, lastSub.commandBufferCount),
                                wrapMode, ctx->beginCbs[slotIdx], ctx->endCbs[slotIdx],
                                ctx->v1FirstCbsScratch, ctx->v1LastCbsScratch);
                firstSub.commandBufferCount = static_cast<uint32_t>(ctx->v1FirstCbsScratch.size());
                firstSub.pCommandBuffers = ctx->v1FirstCbsScratch.data();
                if (span->firstIdx != span->lastIdx) {
                    lastSub.commandBufferCount =
                        static_cast<uint32_t>(ctx->v1LastCbsScratch.size());
                    lastSub.pCommandBuffers = ctx->v1LastCbsScratch.data();
                }

                if (safetySig.semaphore != VK_NULL_HANDLE)
                    appendSafetySignalV1(ctx->v1SubmitsScratch, safetySig, safetyTls());

                const MonoTime submitMono = MonoClock::now();
                const VkResult r =
                    ds.drv.QueueSubmit(queue, static_cast<uint32_t>(ctx->v1SubmitsScratch.size()),
                                       ctx->v1SubmitsScratch.data(), fence);
                if (r == VK_SUCCESS)
                    ctx->commitSlotLocked(slotIdx, submitMono, span->hasExternalWaits);
                return r;
            }
            droppedSubmits_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return passThroughV1(ds, queue, submits, fence, safetySig);
}

VkResult GpuTimestampTracker::submitV2(DeviceState& ds, VkQueue queue, uint32_t queueFamily,
                                       uint32_t submitCount, const VkSubmitInfo2* pSubmits,
                                       VkFence fence, PFN_vkQueueSubmit2 fn,
                                       const SafetySignal& safetySig) {
    const std::span<const VkSubmitInfo2> submits =
        pSubmits ? std::span(pSubmits, submitCount) : std::span<const VkSubmitInfo2>{};
    if (!isActive() || submits.empty()) return passThroughV2(queue, submits, fence, fn, safetySig);

    const auto span = findSubmitSpan(
        submits, [](const VkSubmitInfo2& s) { return (s.flags & VK_SUBMIT_PROTECTED_BIT) != 0; },
        [](const VkSubmitInfo2& s) { return s.commandBufferInfoCount; },
        [](const VkSubmitInfo2& s) { return s.waitSemaphoreInfoCount; });
    if (!span) return passThroughV2(queue, submits, fence, fn, safetySig);

    QueueTsContext* ctx = getOrCreateQueueCtx(ds, queue, queueFamily);
    if (!ctx) return passThroughV2(queue, submits, fence, fn, safetySig);

    {
        TaggedLock lk(ctx->mtx);
        if (ctx->ready) {
            if (ctx->ensureSlotLocked(ds)) {
                const uint32_t slotIdx = ctx->tail % QueueTsContext::kSlots;

                VkCommandBufferSubmitInfo beginInfo{};
                beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
                beginInfo.commandBuffer = ctx->beginCbs[slotIdx];
                VkCommandBufferSubmitInfo endInfo{};
                endInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
                endInfo.commandBuffer = ctx->endCbs[slotIdx];

                ctx->v2SubmitsScratch.assign(submits.begin(), submits.end());
                VkSubmitInfo2& firstSub = ctx->v2SubmitsScratch[span->firstIdx];
                VkSubmitInfo2& lastSub = ctx->v2SubmitsScratch[span->lastIdx];
                const SubmitWrapMode wrapMode = (span->firstIdx == span->lastIdx)
                                                    ? SubmitWrapMode::SingleSubmit
                                                    : SubmitWrapMode::SplitSubmits;
                wrapSubmitItems(
                    std::span(firstSub.pCommandBufferInfos, firstSub.commandBufferInfoCount),
                    std::span(lastSub.pCommandBufferInfos, lastSub.commandBufferInfoCount),
                    wrapMode, beginInfo, endInfo, ctx->v2FirstCbsScratch, ctx->v2LastCbsScratch);
                firstSub.commandBufferInfoCount =
                    static_cast<uint32_t>(ctx->v2FirstCbsScratch.size());
                firstSub.pCommandBufferInfos = ctx->v2FirstCbsScratch.data();
                if (span->firstIdx != span->lastIdx) {
                    lastSub.commandBufferInfoCount =
                        static_cast<uint32_t>(ctx->v2LastCbsScratch.size());
                    lastSub.pCommandBufferInfos = ctx->v2LastCbsScratch.data();
                }

                if (safetySig.semaphore != VK_NULL_HANDLE)
                    appendSafetySignalV2(ctx->v2SubmitsScratch, safetySig, safetyTls());

                const MonoTime submitMono = MonoClock::now();
                const VkResult r = fn(queue, static_cast<uint32_t>(ctx->v2SubmitsScratch.size()),
                                      ctx->v2SubmitsScratch.data(), fence);
                if (r == VK_SUCCESS)
                    ctx->commitSlotLocked(slotIdx, submitMono, span->hasExternalWaits);
                return r;
            }
            droppedSubmits_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return passThroughV2(queue, submits, fence, fn, safetySig);
}

void GpuTimestampTracker::harvest(DeviceState& ds, const CalibratedClock& clock,
                                  std::vector<GpuSubmitSample>& out) {
    std::array<QueueTsContext*, 16> stackSnap{};
    size_t stackCount = 0;
    std::vector<QueueTsContext*> overflowSnap;
    {
        TaggedLock lk(mtx_);
        if (destroyed_) return;
        for (const auto& up : ownedCtxs_) {
            if (!up) continue;
            if (stackCount < stackSnap.size())
                stackSnap[stackCount++] = up.get();
            else
                overflowSnap.push_back(up.get());
        }
    }
    for (size_t i = 0; i < stackCount; ++i) {
        TaggedLock lk(stackSnap[i]->mtx);
        stackSnap[i]->harvestLocked(ds, clock, out);
    }
    for (QueueTsContext* ctx : overflowSnap) {
        TaggedLock lk(ctx->mtx);
        ctx->harvestLocked(ds, clock, out);
    }
}

void GpuTimestampTracker::destroy(DeviceState& ds) {
    enabled_.store(false, std::memory_order_release);
    std::vector<QueueTsContext*> toDestroy;
    {
        TaggedLock lk(mtx_);
        destroyed_ = true;
        toDestroy.reserve(ownedCtxs_.size());
        for (const auto& up : ownedCtxs_)
            if (up) toDestroy.push_back(up.get());
    }
    if (toDestroy.empty()) return;
    if (ds.drv.DeviceWaitIdle) ds.drv.DeviceWaitIdle(ds.device);
    for (QueueTsContext* ctx : toDestroy)
        ctx->destroy();
}

} // namespace vktuning
