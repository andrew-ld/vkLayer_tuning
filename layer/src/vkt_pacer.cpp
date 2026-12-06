// vkt_pacer.cpp -- VRR frame-pacer orchestrator composing PhaseGrid, PeriodController & JitCtrl.
#include "vkt_pacer.h"

#include <algorithm>

#include "vkt_constants.h"
#include "vkt_util.h"

namespace vktuning {

namespace {

void fillFrametimeStats(const RollingRing<uint64_t, PacerCore::kStatWindow>& samples,
                        PacerStatsSnapshot* s) {
    const uint32_t n = samples.count();
    if (n == 0) return;

    uint64_t sorted[PacerCore::kStatWindow];
    uint64_t sum = 0;
    for (uint32_t i = 0; i < n; ++i) {
        sorted[i] = samples[i];
        sum += sorted[i];
    }
    std::sort(sorted, sorted + n);
    s->ftAvgNs = sum / n;
    s->actualFps = s->ftAvgNs > 0 ? (1e9 / double(s->ftAvgNs)) : 0.0;
    s->ftP99Ns = sorted[std::min<uint32_t>((n * 99) / 100, n - 1)];
    s->ftMaxNs = sorted[n - 1];

    uint64_t madSum = 0;
    for (uint32_t i = 0; i < n; ++i)
        madSum += absDiff(samples[i], s->ftAvgNs);
    s->ftJitterNs = madSum / n;
}

} // namespace

// ------------------------------------------------------------------- PacerCore

uint32_t PacerCore::effectivePipelineDepth() const {
    if (depthSamples_.count() < 8) return 1;
    uint8_t minDepth = 3;
    for (uint32_t i = 0; i < depthSamples_.count(); ++i)
        minDepth = std::min(minDepth, depthSamples_[i]);
    return std::max<uint32_t>(minDepth, 1);
}

uint64_t PacerCore::computeCeilingPeriodNs() const {
    const uint64_t tMin = (refreshDurationNs_ > 0) ? refreshDurationNs_ : vrrInfo_.nominalRefreshNs;
    if (tMin == 0) return 0;
    // Temporal VRR ceiling margin: at least 300 us, expanding gently for scanline quantization
    // plus outlier-free steady scanout error.
    const uint64_t linePad = (vrrInfo_.lineTimeNs > 0) ? (2 * vrrInfo_.lineTimeNs) : (20 * kUs);
    const uint64_t margin = std::clamp<uint64_t>(
        std::max<uint64_t>(kMinVrrCeilingMarginNs, linePad + 2 * steadyAbsErrEmaNs_),
        kMinVrrCeilingMarginNs, kMaxVrrCeilingMarginNs);
    return tMin + margin;
}

void PacerCore::configure(const PacerConfig& cfg) {
    cfg_ = cfg;
    observedSpinTailNs_ = cfg_.spinUs * kUs;
    jitCtrl_.configure(cfg_.headroomUs);
    reset();
}

void PacerCore::reset() {
    grid_.reset();
    periodCtrl_.reset();
    jitCtrl_.reset();

    steadyAbsErrEmaNs_ = 0;
    vrrActive_ = true;

    lastScanoutNs_ = 0;
    lastScheduledId_ = 0;
    lastCompletedId_ = 0;
    lastEnqueuedWakeId_ = 0;
    wakeHead_ = 0;
    wakeCount_ = 0;
    std::fill(std::begin(wakeQueue_), std::end(wakeQueue_), WakeEvent{});
    depthSamples_.clear(1);

    std::fill(std::begin(frames_), std::end(frames_), FrameRecord{});
    ftSamples_.clear();
    scanErrEmaNs_ = 0;
    hasScanErrEma_ = false;
    jitDelayEmaNs_ = 0;

    pacedFrames_ = 0;
    feedbackFrames_ = 0;
    missedTargets_ = 0;

    if (cfg_.minVrrHz > 0.0 && vrrInfo_.minVrrHz <= 0.0) {
        vrrInfo_.minVrrHz = cfg_.minVrrHz;
        vrrInfo_.vrrCapable = true;
    }
    computeVrrBtrBounds(&vrrInfo_, refreshDurationNs_);
    periodCtrl_.updateBtrBounds(vrrInfo_);
    periodCtrl_.initFromCeiling(computeCeilingPeriodNs());
}

void PacerCore::setDisplayVrrInfo(const DisplayVrrInfo& info) {
    vrrInfo_ = info;
    if (cfg_.minVrrHz > 0.0) {
        vrrInfo_.minVrrHz = cfg_.minVrrHz;
        vrrInfo_.vrrCapable = true;
    }
    computeVrrBtrBounds(&vrrInfo_, refreshDurationNs_);
    periodCtrl_.updateBtrBounds(vrrInfo_);
    if (!periodCtrl_.initialized()) periodCtrl_.initFromCeiling(computeCeilingPeriodNs());
}

void PacerCore::setDisplayTiming(uint64_t refreshDurationNs, uint64_t refreshIntervalNs) {
    const bool refreshChanged = (refreshDurationNs > 0 && refreshDurationNs != refreshDurationNs_);
    if (refreshDurationNs > 0) refreshDurationNs_ = refreshDurationNs;

    // wp_presentation v3 explicit VRR/fixed-refresh signaling.
    if (refreshIntervalNs == UINT64_MAX)
        setVrrActive(true);
    else if (refreshIntervalNs > 0 && refreshDurationNs > 0)
        setVrrActive(false);

    if (refreshChanged || (vrrActive_ && !periodCtrl_.initialized())) {
        computeVrrBtrBounds(&vrrInfo_, refreshDurationNs_);
        periodCtrl_.updateBtrBounds(vrrInfo_);
        if (vrrActive_) periodCtrl_.clampToCeiling(computeCeilingPeriodNs());
    }
}

void PacerCore::setVrrActive(bool enabled) {
    if (enabled == vrrActive_) return;
    reset();
    vrrActive_ = enabled;
}

void PacerCore::popValidWakeEvent(uint64_t nowNs, uint64_t driverId, uint64_t* outWakeNs,
                                  uint64_t* outSleptNs) {
    // Pair this present 1-to-1 with the oldest unexpired vkWaitForPresent2KHR wake event so
    // pipelined multi-thread engines measure exact wake-to-GPU work and pipeline depth.
    while (wakeCount_ > 0) {
        const WakeEvent ev = wakeQueue_[wakeHead_];
        wakeHead_ = (wakeHead_ + 1) % kWakeQueueSize;
        wakeCount_--;
        if (ev.wakeNs == 0 || nowNs < ev.wakeNs || (nowNs - ev.wakeNs) > kMaxWakeAgeNs) continue;
        if (ev.waitedDriverId > 0 && driverId <= ev.waitedDriverId) continue;
        *outWakeNs = ev.wakeNs;
        *outSleptNs = ev.sleptNs;
        if (ev.waitedDriverId > 0 && driverId > ev.waitedDriverId) {
            const uint8_t frameDepth =
                static_cast<uint8_t>(std::min<uint64_t>(driverId - ev.waitedDriverId, 4));
            depthSamples_.push(std::clamp<uint8_t>(frameDepth, 1, 3));
        }
        return;
    }
}

ScheduleDecision PacerCore::schedulePresent(uint64_t nowNs, uint64_t driverId, uint64_t appId,
                                            VkPresentStageFlagsEXT appStages,
                                            uint64_t appTargetTime) {
    ScheduleDecision out{};
    if (!vrrActive_) return out;

    uint64_t wakeRef = 0;
    uint64_t wakeSlept = 0;
    popValidWakeEvent(nowNs, driverId, &wakeRef, &wakeSlept);

    bool reanchoredLate = false;
    const double curPeriodDouble = periodCtrl_.currentPeriodNs();
    const uint64_t curPeriod = periodCtrl_.periodFloorNs();
    if (curPeriod > 0) {
        pacedFrames_++;
        const uint64_t inFlight = (lastScheduledId_ > lastCompletedId_)
                                      ? std::min<uint64_t>(lastScheduledId_ - lastCompletedId_, 3)
                                      : 0;
        const PhaseGrid::Slot slot =
            grid_.schedule(nowNs, lastScanoutNs_, inFlight, curPeriodDouble, kMinPresentLeadNs);
        reanchoredLate = slot.slippedLate;
        if (slot.valid) {
            out.useTargetTime = true;
            out.logicalTargetNs = slot.target;
            const int64_t bias = jitCtrl_.compositorBiasNs();
            const int64_t targetSigned = static_cast<int64_t>(out.logicalTargetNs) + bias;
            out.targetTimeNs = targetSigned > 0 ? static_cast<uint64_t>(targetSigned) : 1;
            out.biasUsedNs = bias;
        }
    }

    FrameRecord& rec = frames_[driverId % kFrameRingSize];
    rec = FrameRecord{};
    rec.driverPresentId = driverId;
    rec.appPresentId = appId;
    rec.wakeNs = wakeRef;
    rec.submitNs = nowNs;
    rec.logicalTargetNs = out.logicalTargetNs;
    rec.appTargetTime = appTargetTime;
    rec.jitSleptNs = wakeSlept;
    rec.targetPeriodNs = curPeriod;
    rec.biasUsedNs = out.biasUsedNs;
    rec.appRequestedStages = appStages;
    rec.useTargetTime = out.useTargetTime;
    rec.reanchoredLate = reanchoredLate;
    if (driverId > lastScheduledId_) lastScheduledId_ = driverId;

    return out;
}

void PacerCore::cancelPresent(uint64_t driverId) {
    FrameRecord& rec = frames_[driverId % kFrameRingSize];
    if (rec.driverPresentId == driverId) rec = FrameRecord{};
}

const FrameRecord* PacerCore::findFrame(uint64_t driverId) const {
    const FrameRecord& rec = frames_[driverId % kFrameRingSize];
    return rec.driverPresentId == driverId ? &rec : nullptr;
}

void PacerCore::recordScanoutInterval(uint64_t dtNs, int64_t scanErrNs) {
    if (dtNs > 0 && dtNs < kMaxFrametimeSampleNs) ftSamples_.push(dtNs);
    emaInitOrUpdate(scanErrEmaNs_, hasScanErrEma_, scanErrNs, 4);
    const uint64_t absErr = static_cast<uint64_t>(scanErrNs >= 0 ? scanErrNs : -scanErrNs);
    if (absErr < 1000 * kUs) steadyAbsErrEmaNs_ = emaUpdate(steadyAbsErrEmaNs_, absErr, 4);
}

bool PacerCore::evaluateScanoutMiss(uint64_t driverId, const FrameRecord& rec, uint64_t scanoutNs,
                                    int64_t* outScanErrNs) {
    *outScanErrNs = 0;
    if (!rec.useTargetTime || rec.logicalTargetNs == 0) return false;

    const uint64_t framePeriod = rec.targetPeriodNs > 0 ? rec.targetPeriodNs : periodFloorNs();
    const int64_t scanErrNs =
        static_cast<int64_t>(scanoutNs) - static_cast<int64_t>(rec.logicalTargetNs);
    *outScanErrNs = scanErrNs;

    const uint64_t missThresh = std::max<uint64_t>(framePeriod / 4, 1500 * kUs);
    if (scanErrNs <= static_cast<int64_t>(missThresh)) return false;

    missedTargets_++;
    if (grid_.anchored() && driverId == lastCompletedId_ &&
        scanErrNs > static_cast<int64_t>(framePeriod / 2)) {
        grid_.dropAnchorOnSlip();
    }
    return true;
}

void PacerCore::onPresentationFeedback(uint64_t driverId, uint64_t scanoutNs,
                                       uint64_t gpuDoneMonoNs, uint64_t refreshDurationNs,
                                       uint64_t refreshIntervalNs,
                                       const DynamicGpuMetrics* gpuMetrics) {
    setDisplayTiming(refreshDurationNs, refreshIntervalNs);
    if (!vrrActive_ || scanoutNs == 0) return;

    const uint64_t prevScanout = lastScanoutNs_;
    const uint64_t dtNs =
        (prevScanout > 0 && scanoutNs > prevScanout) ? (scanoutNs - prevScanout) : 0;
    if (scanoutNs > lastScanoutNs_) lastScanoutNs_ = scanoutNs;
    if (driverId > lastCompletedId_) lastCompletedId_ = driverId;
    feedbackFrames_++;

    const FrameRecord& rec = frames_[driverId % kFrameRingSize];
    if (rec.driverPresentId != driverId) {
        if (dtNs > 0) recordScanoutInterval(dtNs, 0);
        return;
    }

    int64_t scanErrNs = 0;
    const bool frameMissed = evaluateScanoutMiss(driverId, rec, scanoutNs, &scanErrNs);
    recordScanoutInterval(dtNs, scanErrNs);

    const DynamicGpuMetrics gpu = gpuMetrics ? *gpuMetrics : DynamicGpuMetrics{};
    const uint32_t depth = effectivePipelineDepth();
    const uint64_t framePeriod = rec.targetPeriodNs > 0 ? rec.targetPeriodNs : periodFloorNs();

    JitFeedback jfb{};
    jfb.wakeNs = rec.wakeNs;
    jfb.submitNs = rec.submitNs;
    jfb.logicalTargetNs = rec.logicalTargetNs;
    jfb.scanoutNs = scanoutNs;
    jfb.scanoutDtNs = dtNs;
    jfb.gpuDoneMonoNs = gpuDoneMonoNs;
    jfb.gpuFrameActiveNs = gpu.frameActiveNs;
    jfb.gpuValid = gpu.valid;
    jfb.jitSleptNs = rec.jitSleptNs;
    jfb.framePeriodNs = framePeriod;
    jfb.refreshDurationNs = refreshDurationNs_;
    jfb.biasUsedNs = rec.biasUsedNs;
    jfb.feedbackFrames = feedbackFrames_;
    jfb.useTargetTime = rec.useTargetTime;
    jitCtrl_.onPrePeriodFeedback(jfb);

    const double ceilNs = double(computeCeilingPeriodNs());
    if (feedbackFrames_ > kStartupWarmupFrames) {
        RateFeedback rfb{};
        rfb.wakeNs = rec.wakeNs;
        rfb.submitNs = rec.submitNs;
        rfb.logicalTargetNs = rec.logicalTargetNs;
        rfb.jitSleptNs = rec.jitSleptNs;
        rfb.dtNs = dtNs;
        rfb.scanErrNs = scanErrNs;
        rfb.gpuDoneMonoNs = gpuDoneMonoNs;
        rfb.effectiveHeadroomNs = jitCtrl_.effectiveHeadroomNs();
        rfb.pipelineDepth = depth;
        rfb.useTargetTime = rec.useTargetTime;
        rfb.reanchoredLate = rec.reanchoredLate;
        rfb.frameMissed = frameMissed;
        rfb.gpuBusyFraction = gpu.busyFraction;
        rfb.gpuFrameActiveNs = gpu.frameActiveNs;
        rfb.gpuActiveEnvelopeNs = gpu.activeEnvelopeNs;
        rfb.gpuQueueDelayNs = gpu.queueDelayNs;
        rfb.gpuValid = gpu.valid;
        periodCtrl_.update(rfb, ceilNs);
    } else if (gpu.valid) {
        // Still capture startup GPU metrics for telemetry snapshot before warmup ends.
        RateFeedback warmupFb{};
        warmupFb.gpuBusyFraction = gpu.busyFraction;
        warmupFb.gpuFrameActiveNs = gpu.frameActiveNs;
        warmupFb.gpuQueueDelayNs = gpu.queueDelayNs;
        warmupFb.gpuValid = true;
        periodCtrl_.update(warmupFb, 0.0);
    }

    jitCtrl_.onPostPeriodUpdate(dtNs, periodFloorNs(), depth, frameMissed);
}

uint64_t PacerCore::computeJitWakeTime(uint64_t waitedDriverId, uint64_t nowNs, uint64_t timeoutNs,
                                       uint64_t callStartNs) const {
    if (!vrrActive_) return 0;
    const FrameRecord* rec = findFrame(waitedDriverId);
    JitWakeQuery q{};
    q.waitedId = waitedDriverId;
    q.nowNs = nowNs;
    q.timeoutNs = timeoutNs;
    q.callStartNs = callStartNs;
    q.curPeriodNs = periodFloorNs();
    q.refreshDurationNs = refreshDurationNs_;
    q.pipelineDepth = effectivePipelineDepth();
    q.anchored = grid_.anchored();
    q.lastTargetNs = grid_.lastTarget();
    q.lastScanoutNs = lastScanoutNs_;
    q.lastScheduledId = lastScheduledId_;
    q.hasWaitedRec = (rec != nullptr);
    if (rec) {
        q.waitedUseTargetTime = rec->useTargetTime;
        q.waitedLogicalTargetNs = rec->logicalTargetNs;
    }
    return jitCtrl_.computeWakeTime(q);
}

void PacerCore::onFrameWake(uint64_t waitedDriverId, uint64_t nowNs, uint64_t sleptNs) {
    if (!vrrActive_) return;
    if (waitedDriverId > 0 && waitedDriverId <= lastEnqueuedWakeId_) return;
    if (waitedDriverId > 0) lastEnqueuedWakeId_ = waitedDriverId;
    if (wakeCount_ == kWakeQueueSize) {
        wakeHead_ = (wakeHead_ + 1) % kWakeQueueSize;
        wakeCount_--;
    }
    const uint32_t tail = (wakeHead_ + wakeCount_) % kWakeQueueSize;
    wakeQueue_[tail] = WakeEvent{waitedDriverId, nowNs, sleptNs};
    wakeCount_++;
    jitDelayEmaNs_ = emaUpdate(jitDelayEmaNs_, sleptNs, 4);
}

PacerStatsSnapshot PacerCore::snapshot() const {
    PacerStatsSnapshot s{};
    s.pacedFrames = pacedFrames_;
    s.feedbackFrames = feedbackFrames_;
    s.missedTargets = missedTargets_;
    s.reanchors = grid_.reanchors();
    s.targetFps = currentTargetFps();
    s.gpuBusyPct = periodCtrl_.hasGpuMetrics() ? (periodCtrl_.lastBusyFraction() * 100.0) : 0.0;
    s.minVrrHz = vrrInfo_.minVrrHz;
    s.maxVrrHz = (vrrInfo_.maxVrrHz > 0.0)
                     ? vrrInfo_.maxVrrHz
                     : (refreshDurationNs_ > 0 ? (1e9 / double(refreshDurationNs_)) : 0.0);
    s.gpuWorkAvgNs = jitCtrl_.gpuWorkAvgNs();
    s.gpuActiveAvgNs = periodCtrl_.gpuActiveEmaNs();
    s.gpuQueueDelayNs = periodCtrl_.hasGpuMetrics() ? periodCtrl_.lastQueueDelayNs() : 0;
    s.workEnvelopeNs = jitCtrl_.workEnvelopeNs();
    s.compositorHeadroomNs = jitCtrl_.effectiveHeadroomNs();
    s.scanErrAvgNs = scanErrEmaNs_;
    s.compositorBiasNs = jitCtrl_.compositorBiasNs();
    s.jitDelayAvgNs = jitDelayEmaNs_;
    s.spinTailNs = observedSpinTailNs_;
    s.refreshDurationNs = refreshDurationNs_;
    s.pipelineDepth = effectivePipelineDepth();
    s.vrrActive = vrrActive_;
    s.btrActive = periodCtrl_.inBtrZone();
    fillFrametimeStats(ftSamples_, &s);
    return s;
}

} // namespace vktuning
