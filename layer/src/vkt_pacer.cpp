// vkt_pacer.cpp -- VRR frame-pacer orchestrator composing PhaseGrid, PeriodController & JitCtrl.
#include "vkt_pacer.h"

#include <algorithm>
#include <array>
#include <ranges>
#include <span>
#include <utility>

#include "vkt_constants.h"
#include "vkt_util.h"

namespace vktuning {

using namespace std::chrono_literals;

namespace {

void fillFrametimeStats(const RollingRing<Nanos, PacerCore::kStatWindow>& samples,
                        PacerStatsSnapshot* s) {
    const uint32_t n = samples.count();
    if (n == 0) return;

    std::array<Nanos, PacerCore::kStatWindow> sorted{};
    Nanos sum{0};
    for (uint32_t i = 0; i < n; ++i) {
        sorted[i] = samples[i];
        sum += sorted[i];
    }
    std::ranges::sort(std::span(sorted).first(n));
    s->ftAvg = sum / n;
    s->actualFps = periodToHz(s->ftAvg);
    s->ftP99 = sorted[std::min<uint32_t>((n * kP99Percentile) / 100, n - 1)];
    s->ftMax = sorted[n - 1];

    Nanos madSum{0};
    for (uint32_t i = 0; i < n; ++i)
        madSum += std::chrono::abs(samples[i] - s->ftAvg);
    s->ftJitter = madSum / n;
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

Nanos PacerCore::computeCeilingPeriod() const {
    const Nanos tMin =
        (refreshDuration_ > Nanos::zero()) ? refreshDuration_ : vrrInfo_.nominalRefresh;
    if (tMin <= Nanos::zero()) return Nanos::zero();
    // Temporal VRR ceiling margin: at least 300 us, expanding gently for scanline quantization
    // plus outlier-free steady scanout error.
    const Nanos linePad =
        (vrrInfo_.lineTime > Nanos::zero()) ? (2 * vrrInfo_.lineTime) : Nanos{20us};
    const Nanos margin =
        std::clamp<Nanos>(std::max<Nanos>(kMinVrrCeilingMargin, linePad + 2 * steadyAbsErrEma_),
                          kMinVrrCeilingMargin, kMaxVrrCeilingMargin);
    return tMin + margin;
}

void PacerCore::configure(const PacerConfig& cfg) {
    cfg_ = cfg;
    observedSpinTail_ = cfg_.spin;
    jitCtrl_.configure(cfg_.headroom);
    reset();
}

void PacerCore::reset() {
    grid_.reset();
    periodCtrl_.reset();
    jitCtrl_.reset();

    steadyAbsErrEma_ = Nanos::zero();
    vrrActive_ = true;

    lastScanout_ = MonoTime{};
    lastScheduledId_ = 0;
    lastCompletedId_ = 0;
    lastEnqueuedWakeId_ = 0;
    wakeHead_ = 0;
    wakeCount_ = 0;
    std::ranges::fill(wakeQueue_, WakeEvent{});
    depthSamples_.clear(1);

    std::ranges::fill(frames_, FrameRecord{});
    ftSamples_.clear();
    scanErrEma_ = Nanos::zero();
    hasScanErrEma_ = false;
    jitDelayEma_ = Nanos::zero();

    pacedFrames_ = 0;
    feedbackFrames_ = 0;
    missedTargets_ = 0;

    if (cfg_.minVrrHz > 0.0 && vrrInfo_.minVrrHz <= 0.0) {
        vrrInfo_.minVrrHz = cfg_.minVrrHz;
        vrrInfo_.vrrCapable = true;
    }
    computeVrrBtrBounds(vrrInfo_, refreshDuration_);
    periodCtrl_.updateBtrBounds(vrrInfo_);
    periodCtrl_.initFromCeiling(computeCeilingPeriod());
}

void PacerCore::setDisplayVrrInfo(const DisplayVrrInfo& info) {
    vrrInfo_ = info;
    if (cfg_.minVrrHz > 0.0) {
        vrrInfo_.minVrrHz = cfg_.minVrrHz;
        vrrInfo_.vrrCapable = true;
    }
    computeVrrBtrBounds(vrrInfo_, refreshDuration_);
    periodCtrl_.updateBtrBounds(vrrInfo_);
    if (!periodCtrl_.initialized()) periodCtrl_.initFromCeiling(computeCeilingPeriod());
}

void PacerCore::setDisplayTiming(Nanos refreshDuration, uint64_t refreshIntervalRaw) {
    const bool refreshChanged =
        (refreshDuration > Nanos::zero() && refreshDuration != refreshDuration_);
    if (refreshDuration > Nanos::zero()) refreshDuration_ = refreshDuration;

    // wp_presentation v3 explicit VRR/fixed-refresh signaling.
    if (refreshIntervalRaw == kVrrRefreshIntervalSentinel)
        setVrrActive(true);
    else if (refreshIntervalRaw > 0 && refreshDuration > Nanos::zero())
        setVrrActive(false);

    if (refreshChanged || (vrrActive_ && !periodCtrl_.initialized())) {
        computeVrrBtrBounds(vrrInfo_, refreshDuration_);
        periodCtrl_.updateBtrBounds(vrrInfo_);
        if (vrrActive_) periodCtrl_.clampToCeiling(computeCeilingPeriod());
    }
}

void PacerCore::setVrrActive(bool enabled) {
    if (enabled == vrrActive_) return;
    reset();
    vrrActive_ = enabled;
}

PacerCore::WakeEvent PacerCore::popValidWakeEvent(MonoTime now, uint64_t driverId) {
    // Pair this present 1-to-1 with the oldest unexpired vkWaitForPresent2KHR wake event so
    // pipelined multi-thread engines measure exact wake-to-GPU work and pipeline depth.
    while (wakeCount_ > 0) {
        const WakeEvent ev = wakeQueue_[wakeHead_];
        wakeHead_ = (wakeHead_ + 1) % kWakeQueueSize;
        wakeCount_--;
        if (ev.wake == MonoTime{} || now < ev.wake || (now - ev.wake) > kMaxWakeAge) continue;
        if (ev.waitedDriverId > 0 && driverId <= ev.waitedDriverId) continue;
        if (ev.waitedDriverId > 0 && driverId > ev.waitedDriverId) {
            const auto frameDepth =
                static_cast<uint8_t>(std::min<uint64_t>(driverId - ev.waitedDriverId, 4));
            depthSamples_.push(std::clamp<uint8_t>(frameDepth, 1, 3));
        }
        return ev;
    }
    return {};
}

ScheduleDecision PacerCore::schedulePresent(MonoTime now, uint64_t driverId, uint64_t appId,
                                            VkPresentStageFlagsEXT appStages,
                                            uint64_t appTargetTime) {
    ScheduleDecision out{};
    if (!vrrActive_) return out;

    const WakeEvent wake = popValidWakeEvent(now, driverId);

    bool reanchoredLate = false;
    const NanosF curPeriodF = periodCtrl_.currentPeriod();
    const Nanos curPeriod = periodCtrl_.periodFloor();
    if (curPeriod > Nanos::zero()) {
        pacedFrames_++;
        const uint64_t inFlight = (lastScheduledId_ > lastCompletedId_)
                                      ? std::min<uint64_t>(lastScheduledId_ - lastCompletedId_, 3)
                                      : 0;
        const auto slot = grid_.schedule(now, lastScanout_, inFlight, curPeriodF, kMinPresentLead);
        reanchoredLate = slot.slippedLate;
        if (slot.valid) {
            out.useTargetTime = true;
            out.logicalTarget = slot.target;
            const Nanos bias = jitCtrl_.compositorBias();
            const MonoTime biasedTarget = out.logicalTarget + bias;
            // A negative bias can pull the hardware target behind the submit instant; request
            // the earliest possible present instead of a timestamp in the past.
            const MonoTime floorTime = std::max(now, MonoTime{Nanos{1}});
            out.targetTime = std::max(biasedTarget, floorTime);
            out.biasUsed = bias;
        }
    }

    FrameRecord& rec = frames_[driverId % kFrameRingSize];
    rec = FrameRecord{};
    rec.driverPresentId = driverId;
    rec.appPresentId = appId;
    rec.wake = wake.wake;
    rec.submit = now;
    rec.logicalTarget = out.logicalTarget;
    rec.appTargetTime = appTargetTime;
    rec.jitSlept = wake.slept;
    rec.targetPeriod = curPeriod;
    rec.biasUsed = out.biasUsed;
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

void PacerCore::recordScanoutInterval(Nanos dt, Nanos scanErr) {
    if (dt > Nanos::zero() && dt < kMaxFrametimeSample) ftSamples_.push(dt);
    emaInitOrUpdate(scanErrEma_, hasScanErrEma_, scanErr, 4);
    const Nanos absErr = std::chrono::abs(scanErr);
    if (absErr < 1ms) steadyAbsErrEma_ = emaUpdate(steadyAbsErrEma_, absErr, 4);
}

PacerCore::ScanoutMissEval PacerCore::evaluateScanoutMiss(uint64_t driverId, const FrameRecord& rec,
                                                          MonoTime scanout) {
    if (!rec.useTargetTime || rec.logicalTarget == MonoTime{}) return {};

    const Nanos framePeriod = rec.targetPeriod > Nanos::zero() ? rec.targetPeriod : periodFloor();
    const Nanos scanErr = scanout - rec.logicalTarget;

    const Nanos missThresh = std::max<Nanos>(framePeriod / 4, 1500us);
    if (scanErr <= missThresh) return {false, scanErr};

    missedTargets_++;
    if (grid_.anchored() && driverId == lastCompletedId_ && scanErr > framePeriod / 2) {
        grid_.dropAnchorOnSlip();
    }
    return {true, scanErr};
}

void PacerCore::onPresentationFeedback(uint64_t driverId, MonoTime scanout,
                                       std::optional<MonoTime> gpuDoneMono, Nanos refreshDuration,
                                       uint64_t refreshIntervalRaw,
                                       std::optional<DynamicGpuMetrics> gpuMetrics) {
    setDisplayTiming(refreshDuration, refreshIntervalRaw);
    if (!vrrActive_ || scanout == MonoTime{}) return;

    const MonoTime prevScanout = lastScanout_;
    const Nanos dt = (prevScanout != MonoTime{} && scanout > prevScanout) ? (scanout - prevScanout)
                                                                          : Nanos::zero();
    if (scanout > lastScanout_) lastScanout_ = scanout;
    if (driverId > lastCompletedId_) lastCompletedId_ = driverId;
    feedbackFrames_++;

    const FrameRecord& rec = frames_[driverId % kFrameRingSize];
    if (rec.driverPresentId != driverId) {
        if (dt > Nanos::zero()) recordScanoutInterval(dt, Nanos::zero());
        return;
    }

    const auto [frameMissed, scanErr] = evaluateScanoutMiss(driverId, rec, scanout);
    recordScanoutInterval(dt, scanErr);

    const DynamicGpuMetrics gpu = gpuMetrics.value_or(DynamicGpuMetrics{});
    const uint32_t depth = effectivePipelineDepth();
    const Nanos framePeriod = rec.targetPeriod > Nanos::zero() ? rec.targetPeriod : periodFloor();

    JitFeedback jfb{};
    jfb.wake = rec.wake;
    jfb.submit = rec.submit;
    jfb.logicalTarget = rec.logicalTarget;
    jfb.scanout = scanout;
    jfb.scanoutDt = dt;
    jfb.gpuDoneMono = gpuDoneMono;
    jfb.gpuFrameActive = gpu.frameActive;
    jfb.gpuValid = gpu.valid;
    jfb.jitSlept = rec.jitSlept;
    jfb.framePeriod = framePeriod;
    jfb.refreshDuration = refreshDuration_;
    jfb.biasUsed = rec.biasUsed;
    jfb.feedbackFrames = feedbackFrames_;
    jfb.useTargetTime = rec.useTargetTime;
    jitCtrl_.onPrePeriodFeedback(jfb);

    const Nanos ceilPeriod = computeCeilingPeriod();
    if (feedbackFrames_ > kStartupWarmupFrames) {
        RateFeedback rfb{};
        rfb.wake = rec.wake;
        rfb.submit = rec.submit;
        rfb.logicalTarget = rec.logicalTarget;
        rfb.jitSlept = rec.jitSlept;
        rfb.dt = dt;
        rfb.scanErr = scanErr;
        rfb.gpuDoneMono = gpuDoneMono;
        rfb.effectiveHeadroom = jitCtrl_.effectiveHeadroom();
        rfb.pipelineDepth = depth;
        rfb.useTargetTime = rec.useTargetTime;
        rfb.reanchoredLate = rec.reanchoredLate;
        rfb.frameMissed = frameMissed;
        rfb.gpuBusyFraction = gpu.busyFraction;
        rfb.gpuFrameActive = gpu.frameActive;
        rfb.gpuActiveEnvelope = gpu.activeEnvelope;
        rfb.gpuQueueDelay = gpu.queueDelay;
        rfb.gpuValid = gpu.valid;
        periodCtrl_.update(rfb, ceilPeriod);
    } else if (gpu.valid) {
        // Still capture startup GPU metrics for telemetry snapshot before warmup ends.
        RateFeedback warmupFb{};
        warmupFb.gpuBusyFraction = gpu.busyFraction;
        warmupFb.gpuFrameActive = gpu.frameActive;
        warmupFb.gpuQueueDelay = gpu.queueDelay;
        warmupFb.gpuValid = true;
        periodCtrl_.update(warmupFb, Nanos::zero());
    }

    jitCtrl_.onPostPeriodUpdate(dt, periodFloor(), depth, frameMissed);
}

std::optional<MonoTime> PacerCore::computeJitWakeTime(uint64_t waitedDriverId, MonoTime now,
                                                      std::optional<Nanos> timeout,
                                                      MonoTime callStart) const {
    if (!vrrActive_) return std::nullopt;
    const FrameRecord* rec = findFrame(waitedDriverId);
    JitWakeQuery q{};
    q.waitedId = waitedDriverId;
    q.now = now;
    q.timeout = timeout;
    q.callStart = callStart;
    q.curPeriod = periodFloor();
    q.refreshDuration = refreshDuration_;
    q.pipelineDepth = effectivePipelineDepth();
    q.anchored = grid_.anchored();
    q.lastTarget = grid_.lastTarget();
    q.lastScanout = lastScanout_;
    q.lastScheduledId = lastScheduledId_;
    q.hasWaitedRec = (rec != nullptr);
    if (rec) {
        q.waitedUseTargetTime = rec->useTargetTime;
        q.waitedLogicalTarget = rec->logicalTarget;
    }
    return jitCtrl_.computeWakeTime(q);
}

void PacerCore::onFrameWake(uint64_t waitedDriverId, MonoTime now, Nanos slept) {
    if (!vrrActive_) return;
    if (waitedDriverId > 0 && waitedDriverId <= lastEnqueuedWakeId_) return;
    if (waitedDriverId > 0) lastEnqueuedWakeId_ = waitedDriverId;
    if (wakeCount_ == kWakeQueueSize) {
        wakeHead_ = (wakeHead_ + 1) % kWakeQueueSize;
        wakeCount_--;
    }
    const uint32_t tail = (wakeHead_ + wakeCount_) % kWakeQueueSize;
    wakeQueue_[tail] = WakeEvent{waitedDriverId, now, slept};
    wakeCount_++;
    jitDelayEma_ = emaUpdate(jitDelayEma_, slept, 4);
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
    s.maxVrrHz = (vrrInfo_.maxVrrHz > 0.0) ? vrrInfo_.maxVrrHz : periodToHz(refreshDuration_);
    s.gpuWorkAvg = jitCtrl_.gpuWorkAvg();
    s.gpuActiveAvg = periodCtrl_.gpuActiveEma();
    s.gpuQueueDelay = periodCtrl_.hasGpuMetrics() ? periodCtrl_.lastQueueDelay() : Nanos::zero();
    s.workEnvelope = jitCtrl_.workEnvelope();
    s.compositorHeadroom = jitCtrl_.effectiveHeadroom();
    s.scanErrAvg = scanErrEma_;
    s.compositorBias = jitCtrl_.compositorBias();
    s.jitDelayAvg = jitDelayEma_;
    s.spinTail = observedSpinTail_;
    s.refreshDuration = refreshDuration_;
    s.pipelineDepth = effectivePipelineDepth();
    s.vrrActive = vrrActive_;
    s.btrActive = periodCtrl_.inBtrZone();
    fillFrametimeStats(ftSamples_, &s);
    return s;
}

} // namespace vktuning
