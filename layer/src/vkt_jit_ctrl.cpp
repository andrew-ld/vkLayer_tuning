// vkt_jit_ctrl.cpp -- compositor bias, work envelope, headroom & JIT wake controller.
#include "vkt_jit_ctrl.h"

#include <algorithm>

namespace vktuning {

JitLatencyController::JitLatencyController() {
    MedianIntegralTracker::Params bp{};
    bp.minValue = 0;
    bp.maxValue = kMaxCompositorBiasNs;
    bp.gainPct = kBiasIntegralGainPct;
    biasTracker_.configure(bp);

    // P95 sliding work envelope with immediate raw-sample attack and shift=4 (~16-frame) decay.
    EnvelopeTracker<kWorkWindow>::Params wp{};
    wp.percentile = 95;
    wp.pad = kWorkEnvelopePadNs;
    wp.decayShift = 4;
    wp.attackRawSample = true;
    workEnvelope_.configure(wp);

    LeakyMarginTracker::Params mp{};
    mp.baseFloor = kAutoHeadroomFloorNs;
    mp.maxValue = kMaxAutoHeadroomNs;
    mp.decayShift = kHeadroomDecayShift;
    headroomMargin_.configure(mp);

    // Slew JIT wake offset downward at half period slew (2 ms/s) after confirmation to avoid
    // sudden CPU wake-phase shifts while still snapping upward immediately on work spikes.
    HystereticFollower::Params fp{};
    fp.downConfirmSamples = kConfirmFrames;
    fp.slew.releaseGain = 1.0;
    fp.slew.normalRate = kPeriodSlewNsPerSec * 0.5;
    fp.slew.fastRate = kFastSlewNsPerSec;
    wakeOffset_.configure(fp);
}

void JitLatencyController::configure(uint64_t manualHeadroomUs) {
    manualHeadroomUs_ = manualHeadroomUs;
    reset();
}

void JitLatencyController::reset() {
    biasTracker_.reset();
    workEnvelope_.reset();
    headroomMargin_.reset();
    if (manualHeadroomUs_ > 0) headroomMargin_.setFixed(manualHeadroomUs_ * kUs);
    wakeOffset_.reset();
    gpuWorkEmaNs_ = 0;
    hasGpuWorkEma_ = false;
}

uint64_t JitLatencyController::effectiveHeadroomNs() const {
    if (manualHeadroomUs_ > 0) return headroomMargin_.value();
    // Keep GPU completion strictly ahead of the compositor's learned early commit margin so its
    // commit thread never wakes before the client acquire fence signals.
    const int64_t bias = biasTracker_.value();
    const uint64_t biasFloorNs =
        (bias > 0) ? (static_cast<uint64_t>(bias) + kCompositorBiasHeadroomPadNs) : 0;
    return std::max(headroomMargin_.value(), biasFloorNs);
}

void JitLatencyController::updateBias(const JitFeedback& fb) {
    if (!fb.useTargetTime) return;
    // Never train bias when target is at or faster than physical panel max refresh (T_min).
    if (fb.refreshDurationNs > 0 && fb.framePeriodNs <= fb.refreshDurationNs) return;

    // Require >= 1 ms submit lead and >= 2 ms GPU completion lead so late client/GPU frames do
    // not corrupt the compositor early-commit bias estimate.
    if (fb.submitNs + 1000 * kUs > fb.logicalTargetNs) return;
    if (fb.gpuDoneMonoNs > 0 && fb.gpuDoneMonoNs + 2000 * kUs > fb.logicalTargetNs) return;

    const int64_t errNs =
        static_cast<int64_t>(fb.scanoutNs) - static_cast<int64_t>(fb.logicalTargetNs);

    // Ignore late frames (> 300 us) whose GPU completion fell inside our headroom window.
    if (errNs > int64_t(300 * kUs) && fb.gpuDoneMonoNs > 0 &&
        fb.gpuDoneMonoNs + effectiveHeadroomNs() > fb.logicalTargetNs)
        return;

    // Reject large late outliers (e.g. compositor cursor EBUSY 1-vblank stall or OS preemption).
    if (errNs > kMaxCompositorBiasNs) return;

    if (!biasTracker_.initialized()) {
        // Seed at 1/3 max bias (~1.5 ms) if startup frame snapped early to panel max refresh.
        const int64_t jumpSeed = kMaxCompositorBiasNs / 3;
        if (errNs < -kMaxCompositorBiasNs) {
            biasTracker_.seed(jumpSeed);
            return;
        }
        // Within +150 us of T_min indicates hardware max-Hz clamp rather than true target pacing.
        const bool snappedToMaxHz = (fb.refreshDurationNs > 0 && fb.scanoutDtNs > 0 && errNs < 0 &&
                                     fb.scanoutDtNs <= fb.refreshDurationNs + 150 * kUs);
        int64_t nextBias = fb.biasUsedNs - errNs;
        if (snappedToMaxHz && nextBias < jumpSeed) nextBias = jumpSeed;
        biasTracker_.seed(nextBias);
        return;
    }

    if (errNs < -kMaxCompositorBiasNs) return;
    // Ignore T_min-clamped catch-up flips (dt <= T_min + 150 us) when target is > 500 us slower.
    if (fb.refreshDurationNs > 0 && fb.scanoutDtNs > 0 &&
        fb.scanoutDtNs <= fb.refreshDurationNs + 150 * kUs &&
        fb.framePeriodNs > fb.refreshDurationNs + 500 * kUs)
        return;

    biasTracker_.update(errNs);
}

void JitLatencyController::updateWork(const JitFeedback& fb) {
    // Measure pipeline work from frame wake to hardware GPU completion (QUEUE_OPERATIONS_END).
    // Cap by (cpuBuild + gpuActive) so pipelined depth>=2 frames waiting behind frame N-1 on
    // the GPU do not inflate workEnvelope and lock out Auto JIT latency trimming.
    if (fb.wakeNs == 0 || fb.gpuDoneMonoNs <= fb.wakeNs ||
        fb.gpuDoneMonoNs > fb.scanoutNs + 2 * kMs)
        return;
    uint64_t workDur = fb.gpuDoneMonoNs - fb.wakeNs;
    if (fb.gpuValid && fb.gpuFrameActiveNs > 0 && fb.submitNs > fb.wakeNs) {
        const uint64_t deQueuedWork = (fb.submitNs - fb.wakeNs) + fb.gpuFrameActiveNs;
        if (deQueuedWork < workDur) workDur = deQueuedWork;
    }
    if (workDur == 0 || workDur > kMaxWakeAgeNs) return;

    emaInitOrUpdate(gpuWorkEmaNs_, hasGpuWorkEma_, workDur, 4);
    workEnvelope_.push(workDur);
}

void JitLatencyController::updateHeadroom(const JitFeedback& fb) {
    if (manualHeadroomUs_ > 0) {
        headroomMargin_.setFixed(manualHeadroomUs_ * kUs);
        return;
    }
    if (!fb.useTargetTime || fb.gpuDoneMonoNs == 0) {
        headroomMargin_.clampFloor();
        return;
    }

    // Signed scanout lateness and GPU lead relative to target scanout (zero unsigned wrap risk).
    const int64_t scanErrNs =
        static_cast<int64_t>(fb.scanoutNs) - static_cast<int64_t>(fb.logicalTargetNs);
    const int64_t gpuLeadNs =
        static_cast<int64_t>(fb.logicalTargetNs) - static_cast<int64_t>(fb.gpuDoneMonoNs);
    const int64_t effHeadroom = static_cast<int64_t>(effectiveHeadroomNs());

    // <= 300 us scanout error is on-target (decay headroom toward floor); 300-600 us is neutral
    // noise band; ignore the first 10 warmup frames before bias has locked.
    if (scanErrNs <= int64_t(300 * kUs)) {
        headroomMargin_.onClean();
        return;
    }
    if (fb.feedbackFrames < 10 || !biasTracker_.initialized() || scanErrNs <= int64_t(600 * kUs))
        return;

    // Compositor edge shortfall: GPU finished before target within (headroom + 400 us) yet missed
    // by < 4 ms (excluding multi-vblank stalls unrelated to headroom).
    const bool compositorShortfall =
        (gpuLeadNs > 0 && gpuLeadNs <= effHeadroom + int64_t(400 * kUs) &&
         scanErrNs < int64_t(4000 * kUs));
    // JIT-induced tight finish: JIT slept and GPU finished within [-maxJitLateNs, headroom+500 us],
    // excluding large unpaced work stalls (> 2 periods late or > half-period GPU overrun).
    const int64_t maxJitLateNs = static_cast<int64_t>(
        std::min<uint64_t>(fb.framePeriodNs / 2, uint64_t(kMaxCompositorBiasNs)));
    const bool jitTightMiss =
        (fb.jitSleptNs > 0 && scanErrNs < int64_t(2 * fb.framePeriodNs) &&
         gpuLeadNs <= effHeadroom + int64_t(500 * kUs) && gpuLeadNs >= -maxJitLateNs);
    if (compositorShortfall || jitTightMiss) {
        // Bounded step (600-1200 us) matches measured shortfall without over-inflating on one
        // spike.
        const uint64_t bump =
            std::clamp<uint64_t>(static_cast<uint64_t>(scanErrNs), 600 * kUs, 1200 * kUs);
        headroomMargin_.onViolation(bump);
    }
}

void JitLatencyController::onPrePeriodFeedback(const JitFeedback& fb) {
    updateWork(fb);
    updateBias(fb);
    updateHeadroom(fb);
}

void JitLatencyController::onPostPeriodUpdate(uint64_t dtNs, uint64_t curPeriodNs, uint32_t depth,
                                              bool frameMissed) {
    if (workEnvelope_.count() < 4 || workEnvelope_.value() == 0) return;
    const uint64_t windowNs = uint64_t(depth) * curPeriodNs;
    const uint64_t rawNeededNs = workEnvelope_.value() + effectiveHeadroomNs();
    // Clamp to one pipeline window so loading/shader hitches never stall JIT recovery.
    const uint64_t cappedNeededNs = (windowNs > 0) ? std::min(rawNeededNs, windowNs) : rawNeededNs;
    if (windowNs > 0) wakeOffset_.clampTo(windowNs);

    // Self-calibrating dispersion deadband: live P95-P50 work jitter + half-pad cushion,
    // bounded between kWorkEnvelopePadNs and 1/8 of current frame period.
    const uint64_t deadband = std::min<uint64_t>(
        curPeriodNs / 8,
        std::max<uint64_t>(kWorkEnvelopePadNs, workEnvelope_.spread() + kWorkEnvelopePadNs / 2));
    // Clamp dt integration step to [2 ms, 50 ms] so long pauses do not cause large offset jumps.
    const uint64_t stepRefNs = (dtNs > 0 && dtNs < 100 * kMs) ? dtNs : curPeriodNs;
    const double stepSec = std::clamp(double(stepRefNs) * 1e-9, 0.002, 0.050);
    wakeOffset_.update(cappedNeededNs, deadband, stepSec, frameMissed);
}

uint64_t JitLatencyController::computeWakeTime(const JitWakeQuery& q) const {
    if (q.curPeriodNs == 0 || !q.anchored) return 0;
    if (q.timeoutNs != UINT64_MAX && q.timeoutNs < 2 * q.curPeriodNs) return 0;
    if (workEnvelope_.count() < 4 || workEnvelope_.value() == 0) return 0;
    if (q.refreshDurationNs > 0 && q.curPeriodNs <= q.refreshDurationNs) return 0;

    // If the waited frame just suffered a major miss, skip JIT sleep for instant recovery.
    if (q.hasWaitedRec && q.waitedUseTargetTime && q.waitedLogicalTargetNs > 0 &&
        q.nowNs > q.waitedLogicalTargetNs + q.curPeriodNs / 2)
        return 0;

    const uint64_t windowNs = uint64_t(q.pipelineDepth) * q.curPeriodNs;
    const uint64_t rawNeededNs = workEnvelope_.value() + effectiveHeadroomNs();
    const uint64_t neededNs = std::max(rawNeededNs, wakeOffset_.value());
    if (neededNs + 150 * kUs >= windowNs) return 0; // GPU/CPU-bound: zero sleep

    // Anchor to the waited frame's scheduled slot (absorbing small early-scanout jitter <=
    // kJitEarlyWakeTolNs), clamping genuinely early wakes to nowNs to prevent sleep overshoot.
    uint64_t baseSlotNs = q.nowNs;
    bool genuinelyEarlyWake = false;
    if (q.hasWaitedRec && q.waitedUseTargetTime && q.waitedLogicalTargetNs > 0) {
        if (q.waitedLogicalTargetNs <= q.nowNs) {
            if ((q.nowNs - q.waitedLogicalTargetNs) < q.curPeriodNs)
                baseSlotNs = q.waitedLogicalTargetNs;
        } else if ((q.waitedLogicalTargetNs - q.nowNs) <= kJitEarlyWakeTolNs) {
            baseSlotNs = q.waitedLogicalTargetNs;
        } else {
            genuinelyEarlyWake = true;
        }
    } else if (q.lastScanoutNs > 0 && q.lastScanoutNs <= q.nowNs &&
               (q.nowNs - q.lastScanoutNs) < q.curPeriodNs) {
        baseSlotNs = q.lastScanoutNs;
    }

    uint64_t targetSlotNs = baseSlotNs + windowNs;
    // Anchor frame (waitedId + depth) to the committed lastTargetNs grid to avoid
    // depth-x slew amplification and oversleeping during fast-attack ramps.
    if (!genuinelyEarlyWake && q.lastTargetNs >= baseSlotNs && q.lastScheduledId >= q.waitedId &&
        q.waitedId + q.pipelineDepth > q.lastScheduledId) {
        const uint64_t stepsAhead = (q.waitedId + q.pipelineDepth) - q.lastScheduledId;
        const uint64_t gridSlotNs = q.lastTargetNs + stepsAhead * q.curPeriodNs;
        if (gridSlotNs > baseSlotNs && gridSlotNs <= baseSlotNs + windowNs + q.curPeriodNs)
            targetSlotNs = gridSlotNs;
    }

    if (targetSlotNs <= neededNs) return 0;
    uint64_t wakeNs = targetSlotNs - neededNs;
    if (wakeNs <= q.nowNs + 100 * kUs) return 0;

    // Cap JIT wake strictly before the next frame's scanout so single-threaded wait workers
    // re-enter vkWaitForPresent2KHR before frame (waitedId + 1) flips.
    const uint64_t waitGap = std::min(kMinWaitGapNs, q.curPeriodNs / 3);
    const uint64_t maxWakeNs = baseSlotNs + subSat(q.curPeriodNs, waitGap);
    if (wakeNs > maxWakeNs) wakeNs = maxWakeNs;

    if (q.timeoutNs != UINT64_MAX) {
        const uint64_t callerLimit = (UINT64_MAX - q.callStartNs >= q.timeoutNs)
                                         ? (q.callStartNs + q.timeoutNs)
                                         : UINT64_MAX;
        if (wakeNs > callerLimit) wakeNs = callerLimit;
    }
    return wakeNs > q.nowNs ? wakeNs : 0;
}

} // namespace vktuning
