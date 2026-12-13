// vkt_jit_ctrl.cpp -- compositor bias, work envelope, headroom & JIT wake controller.
#include "vkt_jit_ctrl.h"

#include <algorithm>
#include <utility>

namespace vktuning {

using namespace std::chrono_literals;

JitLatencyController::JitLatencyController() {
    // Bidirectional offset: a compositor that treats the commit timestamp as a lower bound and
    // composites afterwards delivers IMAGE_FIRST_PIXEL_OUT systematically after the requested
    // time, so the hardware target has to be able to move earlier as well as later.
    MedianIntegralTracker<Nanos>::Params bp{};
    bp.minValue = -kMaxCompositorBias;
    bp.maxValue = kMaxCompositorBias;
    bp.gainPct = kBiasIntegralGainPct;
    biasTracker_.configure(bp);

    // P95 sliding work envelope with immediate raw-sample attack and shift=4 (~16-frame) decay.
    EnvelopeTracker<kWorkWindow, Nanos>::Params wp{};
    wp.percentile = 95;
    wp.pad = kWorkEnvelopePad;
    wp.decayShift = 4;
    wp.attackRawSample = true;
    workEnvelope_.configure(wp);

    LeakyMarginTracker<Nanos>::Params mp{};
    mp.baseFloor = kAutoHeadroomFloor;
    mp.maxValue = kMaxAutoHeadroom;
    mp.decayShift = kHeadroomDecayShift;
    headroomMargin_.configure(mp);

    // Slew JIT wake offset downward at half period slew (2 ms/s) after confirmation to avoid
    // sudden CPU wake-phase shifts while still snapping upward immediately on work spikes.
    HystereticFollower<Nanos>::Params fp{};
    fp.downConfirmSamples = kConfirmFrames;
    fp.slew.releaseGain = 1.0;
    fp.slew.normalRate = NanosF{kPeriodSlewPerSec} * 0.5;
    fp.slew.fastRate = kFastSlewPerSec;
    wakeOffset_.configure(fp);
}

void JitLatencyController::configure(Micros manualHeadroom) {
    manualHeadroom_ = manualHeadroom;
    reset();
}

void JitLatencyController::reset() {
    biasTracker_.reset();
    workEnvelope_.reset();
    headroomMargin_.reset();
    if (manualHeadroom_ > Micros::zero()) headroomMargin_.setFixed(manualHeadroom_);
    wakeOffset_.reset();
    gpuWorkEma_ = Nanos::zero();
    hasGpuWorkEma_ = false;
}

Nanos JitLatencyController::effectiveHeadroom() const {
    const Nanos margin = headroomMargin_.value();
    if (manualHeadroom_ > Micros::zero()) return margin;
    // Keep GPU completion strictly ahead of the compositor's learned early commit margin so its
    // commit thread never wakes before the client acquire fence signals.
    const Nanos bias = compositorBias();
    const Nanos biasFloor =
        (bias > Nanos::zero()) ? (bias + kCompositorBiasHeadroomPad) : Nanos::zero();
    return std::max(margin, biasFloor);
}

void JitLatencyController::updateBias(const JitFeedback& fb) {
    if (!fb.useTargetTime) return;
    // Never train bias when target is at or faster than physical panel max refresh (T_min).
    if (fb.refreshDuration > Nanos::zero() && fb.framePeriod <= fb.refreshDuration) return;

    // Require >= 1 ms submit lead and >= 2 ms GPU completion lead so late client/GPU frames do
    // not corrupt the compositor early-commit bias estimate.
    if (fb.submit + 1ms > fb.logicalTarget) return;
    if (fb.gpuDoneMono && *fb.gpuDoneMono + 2ms > fb.logicalTarget) return;

    const Nanos err = fb.scanout - fb.logicalTarget;

    // Ignore late frames (> 300 us) whose GPU completion fell inside our headroom window.
    if (err > 300us && fb.gpuDoneMono && *fb.gpuDoneMono + effectiveHeadroom() > fb.logicalTarget)
        return;

    // Reject large late outliers (e.g. compositor cursor EBUSY 1-vblank stall or OS preemption).
    if (err > kMaxCompositorBias) return;

    if (!biasTracker_.initialized()) {
        // Seed at 1/3 max bias (~1.5 ms) if startup frame snapped early to panel max refresh.
        const Nanos jumpSeed = Nanos{kMaxCompositorBias} / 3;
        if (err < -kMaxCompositorBias) {
            biasTracker_.seed(jumpSeed);
            return;
        }
        // Within +150 us of T_min indicates hardware max-Hz clamp rather than true target pacing.
        const bool snappedToMaxHz =
            (fb.refreshDuration > Nanos::zero() && fb.scanoutDt > Nanos::zero() &&
             err < Nanos::zero() && fb.scanoutDt <= fb.refreshDuration + 150us);
        Nanos nextBias = fb.biasUsed - err;
        if (snappedToMaxHz && nextBias < jumpSeed) nextBias = jumpSeed;
        biasTracker_.seed(nextBias);
        return;
    }

    if (err < -kMaxCompositorBias) return;
    // Ignore T_min-clamped catch-up flips (dt <= T_min + 150 us) when target is > 500 us slower.
    if (fb.refreshDuration > Nanos::zero() && fb.scanoutDt > Nanos::zero() &&
        fb.scanoutDt <= fb.refreshDuration + 150us && fb.framePeriod > fb.refreshDuration + 500us)
        return;

    biasTracker_.update(err);
}

void JitLatencyController::updateWork(const JitFeedback& fb) {
    // Measure pipeline work from frame wake to hardware GPU completion (QUEUE_OPERATIONS_END).
    // Cap by (cpuBuild + gpuActive) so pipelined depth>=2 frames waiting behind frame N-1 on
    // the GPU do not inflate workEnvelope and lock out Auto JIT latency trimming.
    if (fb.wake == MonoTime{} || !fb.gpuDoneMono || *fb.gpuDoneMono <= fb.wake ||
        *fb.gpuDoneMono > fb.scanout + 2ms)
        return;
    Nanos workDur = *fb.gpuDoneMono - fb.wake;
    if (fb.gpuValid && fb.gpuFrameActive > Nanos::zero() && fb.submit > fb.wake) {
        const Nanos deQueuedWork = (fb.submit - fb.wake) + fb.gpuFrameActive;
        if (deQueuedWork < workDur) workDur = deQueuedWork;
    }
    if (workDur <= Nanos::zero() || workDur > kMaxWakeAge) return;

    emaInitOrUpdate(gpuWorkEma_, hasGpuWorkEma_, workDur, 4);
    workEnvelope_.push(workDur);
}

void JitLatencyController::updateHeadroom(const JitFeedback& fb) {
    if (manualHeadroom_ > Micros::zero()) {
        headroomMargin_.setFixed(manualHeadroom_);
        return;
    }
    if (!fb.useTargetTime || !fb.gpuDoneMono) {
        headroomMargin_.clampFloor();
        return;
    }

    // Signed scanout lateness and GPU lead relative to target scanout (zero unsigned wrap risk).
    const Nanos scanErr = fb.scanout - fb.logicalTarget;
    const Nanos gpuLead = fb.logicalTarget - *fb.gpuDoneMono;
    const Nanos effHeadroom = effectiveHeadroom();

    // <= 300 us scanout error is on-target (decay headroom toward floor); 300-600 us is neutral
    // noise band; ignore the first 10 warmup frames before bias has locked.
    if (scanErr <= 300us) {
        headroomMargin_.onClean();
        return;
    }
    if (fb.feedbackFrames < 10 || !biasTracker_.initialized() || scanErr <= 600us) return;

    // Compositor edge shortfall: GPU finished before target within (headroom + 400 us) yet missed
    // by < 4 ms (excluding multi-vblank stalls unrelated to headroom).
    const bool compositorShortfall =
        (gpuLead > Nanos::zero() && gpuLead <= effHeadroom + 400us && scanErr < 4ms);
    // JIT-induced tight finish: JIT slept and GPU finished within [-maxJitLate, headroom+500 us],
    // excluding large unpaced work stalls (> 2 periods late or > half-period GPU overrun).
    const Nanos maxJitLate = std::min<Nanos>(fb.framePeriod / 2, kMaxCompositorBias);
    const bool jitTightMiss = (fb.jitSlept > Nanos::zero() && scanErr < 2 * fb.framePeriod &&
                               gpuLead <= effHeadroom + 500us && gpuLead >= -maxJitLate);
    if (compositorShortfall || jitTightMiss) {
        // Bounded step (600-1200 us) matches measured shortfall without over-inflating on one
        // spike.
        const Nanos bump = std::clamp<Nanos>(scanErr, 600us, 1200us);
        headroomMargin_.onViolation(bump);
    }
}

void JitLatencyController::onPrePeriodFeedback(const JitFeedback& fb) {
    updateWork(fb);
    updateBias(fb);
    updateHeadroom(fb);
}

void JitLatencyController::onPostPeriodUpdate(Nanos dt, Nanos curPeriod, uint32_t depth,
                                              bool frameMissed) {
    if (workEnvelope_.count() < 4 || workEnvelope_.value() == Nanos::zero()) return;
    const Nanos window = static_cast<int64_t>(depth) * curPeriod;
    const Nanos rawNeeded = workEnvelope() + effectiveHeadroom();
    // Clamp to one pipeline window so loading/shader hitches never stall JIT recovery.
    const Nanos cappedNeeded = (window > Nanos::zero()) ? std::min(rawNeeded, window) : rawNeeded;
    if (window > Nanos::zero()) wakeOffset_.clampTo(window);

    // Self-calibrating dispersion deadband: live P95-P50 work jitter + half-pad cushion,
    // bounded between kWorkEnvelopePad and 1/8 of current frame period.
    const Nanos spread = workEnvelope_.spread();
    const Nanos deadband = std::min<Nanos>(
        curPeriod / 8, std::max<Nanos>(kWorkEnvelopePad, spread + kWorkEnvelopePad / 2));
    // Clamp dt integration step to [2 ms, 50 ms] so long pauses do not cause large offset jumps.
    const Nanos stepRef = (dt > Nanos::zero() && dt < kMaxStepRefDt) ? dt : curPeriod;
    const SecsF stepDt = std::clamp<SecsF>(stepRef, kMinSlewStep, kMaxSlewStep);
    wakeOffset_.update(cappedNeeded, deadband, stepDt, frameMissed);
}

std::optional<MonoTime> JitLatencyController::computeWakeTime(const JitWakeQuery& q) const {
    if (q.curPeriod <= Nanos::zero() || !q.anchored) return std::nullopt;
    if (q.timeout && *q.timeout < 2 * q.curPeriod) return std::nullopt;
    if (workEnvelope_.count() < 4 || workEnvelope_.value() == Nanos::zero()) return std::nullopt;
    if (q.refreshDuration > Nanos::zero() && q.curPeriod <= q.refreshDuration) return std::nullopt;

    // If the waited frame just suffered a major miss, skip JIT sleep for instant recovery.
    if (q.hasWaitedRec && q.waitedUseTargetTime && q.waitedLogicalTarget != MonoTime{} &&
        q.now > q.waitedLogicalTarget + q.curPeriod / 2)
        return std::nullopt;

    const Nanos window = static_cast<int64_t>(q.pipelineDepth) * q.curPeriod;
    const Nanos rawNeeded = workEnvelope() + effectiveHeadroom();
    const Nanos needed = std::max(rawNeeded, wakeOffset());
    if (needed + 150us >= window) return std::nullopt; // GPU/CPU-bound: zero sleep

    // Anchor to the waited frame's scheduled slot (absorbing small early-scanout jitter <=
    // kJitEarlyWakeTol), clamping genuinely early wakes to q.now to prevent sleep overshoot.
    MonoTime baseSlot = q.now;
    bool genuinelyEarlyWake = false;
    if (q.hasWaitedRec && q.waitedUseTargetTime && q.waitedLogicalTarget != MonoTime{}) {
        if (q.waitedLogicalTarget <= q.now) {
            if ((q.now - q.waitedLogicalTarget) < q.curPeriod) baseSlot = q.waitedLogicalTarget;
        } else if ((q.waitedLogicalTarget - q.now) <= kJitEarlyWakeTol) {
            baseSlot = q.waitedLogicalTarget;
        } else {
            genuinelyEarlyWake = true;
        }
    } else if (q.lastScanout != MonoTime{} && q.lastScanout <= q.now &&
               (q.now - q.lastScanout) < q.curPeriod) {
        baseSlot = q.lastScanout;
    }

    MonoTime targetSlot = baseSlot + window;
    // Anchor frame (waitedId + depth) to the committed lastTarget grid to avoid
    // depth-x slew amplification and oversleeping during fast-attack ramps.
    if (!genuinelyEarlyWake && q.lastTarget >= baseSlot && q.lastScheduledId >= q.waitedId &&
        q.waitedId + q.pipelineDepth > q.lastScheduledId) {
        const auto stepsAhead =
            static_cast<int64_t>((q.waitedId + q.pipelineDepth) - q.lastScheduledId);
        const MonoTime gridSlot = q.lastTarget + stepsAhead * q.curPeriod;
        if (gridSlot > baseSlot && gridSlot <= baseSlot + window + q.curPeriod)
            targetSlot = gridSlot;
    }

    if (targetSlot.time_since_epoch() <= needed) return std::nullopt;
    MonoTime wake = targetSlot - needed;
    if (wake <= q.now + 100us) return std::nullopt;

    // Cap JIT wake strictly before the next frame's scanout so single-threaded wait workers
    // re-enter vkWaitForPresent2KHR before frame (waitedId + 1) flips.
    const Nanos waitGap = std::min<Nanos>(kMinWaitGap, q.curPeriod / 3);
    const MonoTime maxWake = baseSlot + clampNonNeg(q.curPeriod - waitGap);
    if (wake > maxWake) wake = maxWake;

    if (q.timeout) {
        const Nanos maxRem = MonoTime::max() - q.callStart;
        const MonoTime callerLimit =
            (*q.timeout < maxRem) ? (q.callStart + *q.timeout) : MonoTime::max();
        if (wake > callerLimit) wake = callerLimit;
    }
    return wake > q.now ? std::optional<MonoTime>{wake} : std::nullopt;
}

} // namespace vktuning
