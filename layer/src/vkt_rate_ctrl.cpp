// vkt_rate_ctrl.cpp -- bottleneck period & BTR hysteresis controller implementation.
#include "vkt_rate_ctrl.h"

#include <algorithm>

namespace vktuning {

PeriodController::PeriodController() {
    // 5:1 AIMD Robbins-Monro step ratio (-2.5% per violation epoch, +0.5% per 5x clean horizon)
    // equilibrates right below the hardware saturation cliff without oscillating into it.
    RobbinsMonroCeiling::Params rm{};
    rm.nominal = kGpuTargetBusy;
    rm.floor = kGpuTargetFloor;
    rm.downStep = 0.025;
    rm.upStep = 0.005;
    rm.cooldownSamples = kConfirmFrames;
    rm.recoverySamples = kConfirmFrames * 5;
    utilizationCap_.configure(rm);

    // CoDel queue regulator: monitor standing delay across [kGpuTargetFloor, kGpuTargetBusy],
    // and treat 2-frame spikes as immediate congestion only within 2% of the nominal ceiling.
    DelayQueueRegulator::Params qp{};
    qp.targetDelay = kTargetQueueDelayNs;
    qp.activeMinLoad = kGpuTargetFloor;
    qp.standingMinLoad = kGpuTargetFloor;
    qp.spikeMinLoad = kGpuTargetBusy - 0.02;
    queueReg_.configure(qp);

    // Require 3 consecutive late non-GPU frames to latch CPU/delivery-bound pacing.
    deliveryLatch_.configure(3);

    SlewLimiter::Params sp{};
    sp.normalRate = kPeriodSlewNsPerSec;
    sp.fastRate = kFastSlewNsPerSec;
    periodSlew_.configure(sp);
}

void PeriodController::reset() {
    currentPeriodNs_ = 0.0;
    periodInitialized_ = false;
    utilizationCap_.reset();
    queueReg_.reset();
    deliveryLatch_.reset();
    btrRelay_.reset();
    recentDt_.clear();
    gpuActiveEmaNs_ = 0;
    hasGpuActiveEma_ = false;
    lastBusyFraction_ = 0.0;
    lastQueueDelayNs_ = 0;
    hasGpuMetrics_ = false;
}

void PeriodController::updateBtrBounds(const DisplayVrrInfo& vrrInfo) {
    // Hysteresis relay around kernel BTR entry/exit thresholds:
    // - aboveGuard (1x): hold outside entry threshold until entry is confirmed;
    // - insidePad (1.5x): settle solidly inside BTR once active to avoid boundary chatter;
    // - fastExitConfirm (1/3 normal horizon): exit quickly when post-load headroom is huge.
    SchmittBand::Params bp{};
    bp.enabled = vrrInfo.btrEnabled;
    bp.enterThreshold = double(vrrInfo.btrEnterNs);
    bp.exitThreshold = double(vrrInfo.btrExitNs);
    bp.aboveGuard = double(kBtrGuardNs);
    bp.insidePad = double((kBtrGuardNs * 3) / 2);
    bp.exitGuard = double(kBtrGuardNs);
    bp.enterConfirm = kBtrEnterConfirmFrames;
    bp.exitConfirm = kConfirmFrames;
    bp.fastExitConfirm = std::max<uint32_t>(1, kConfirmFrames / 3);
    btrRelay_.configure(bp);
}

void PeriodController::initFromCeiling(uint64_t ceilNs) {
    if (ceilNs > 0) {
        currentPeriodNs_ = double(ceilNs);
        periodInitialized_ = true;
    }
}

void PeriodController::clampToCeiling(uint64_t ceilNs) {
    if (ceilNs > 0 && (!periodInitialized_ || currentPeriodNs_ < double(ceilNs))) {
        currentPeriodNs_ = double(ceilNs);
        periodInitialized_ = true;
    }
}

PeriodController::DeliveryState PeriodController::assessDelivery(const RateFeedback& fb) {
    const double cur = currentPeriodNs_;
    // Reject loading-screen / shader-compile hitches (> 2.5x current period, clamped to 50-100 ms)
    // from recentDt_ and delivery detection so a streaming pause never drags targetFps into BTR.
    const uint64_t maxValidDtNs = std::clamp<uint64_t>(static_cast<uint64_t>(cur * 2.5),
                                                       kMaxTargetPeriodNs, kMaxTargetPeriodNs * 2);
    const bool isHitchDt = (fb.dtNs > maxValidDtNs);
    if (fb.dtNs > 0 && !isHitchDt) recentDt_.push(fb.dtNs);

    DeliveryState dlv{};
    dlv.anyMiss = fb.frameMissed || fb.reanchoredLate;
    // 300 us absorbs minor scanout timestamp noise; 500 us is minimum GPU-to-scanout commit lead.
    dlv.scanLate = (fb.useTargetTime && fb.scanErrNs > int64_t(300 * kUs));
    dlv.gpuLateForTarget = (fb.useTargetTime && fb.logicalTargetNs > 0 && fb.gpuDoneMonoNs > 0 &&
                            fb.gpuDoneMonoNs + 500 * kUs > fb.logicalTargetNs);

    const uint64_t cpuBuildNs =
        (fb.wakeNs > 0 && fb.submitNs > fb.wakeNs) ? (fb.submitNs - fb.wakeNs) : 0;
    // Serial (depth=1) CPU build + 1 ms submission/present margin exceeding frame period.
    const bool cpuBuildOverBudget =
        (fb.pipelineDepth == 1 && !isHitchDt && cpuBuildNs > 0 && cpuBuildNs <= maxValidDtNs &&
         double(cpuBuildNs + 1000 * kUs) > cur);
    // Frame time > 8% over target with zero JIT sleep and non-saturated GPU signals CPU bound.
    const bool dtOverBudgetLowGpu =
        (!isHitchDt && fb.jitSleptNs == 0 && fb.dtNs > 0 && double(fb.dtNs) > cur * 1.08 &&
         fb.gpuBusyFraction < kGpuTargetFloor);
    const bool submitLate = (!isHitchDt && fb.reanchoredLate) || cpuBuildOverBudget ||
                            dtOverBudgetLowGpu ||
                            (!isHitchDt && fb.useTargetTime && fb.logicalTargetNs > 0 &&
                             fb.submitNs + fb.effectiveHeadroomNs > fb.logicalTargetNs) ||
                            (!isHitchDt && fb.frameMissed && fb.gpuBusyFraction < kGpuTargetFloor);
    const bool serialLate =
        (fb.pipelineDepth == 1 && (dlv.scanLate || dlv.gpuLateForTarget || dlv.anyMiss));
    dlv.deliveryLate = submitLate || serialLate;

    // Clear delivery latch immediately once JIT sleeps >= 1/3 period (huge CPU slack) or frame
    // finishes clean with any JIT sleep / >= 1 ms extra submit margin before headroom.
    const bool hasDeliveryMargin =
        (fb.jitSleptNs >= uint64_t(cur / 3.0) && !dlv.anyMiss) ||
        (!dlv.deliveryLate && !dlv.scanLate && !dlv.gpuLateForTarget &&
         (fb.jitSleptNs > 0 ||
          (fb.useTargetTime && fb.logicalTargetNs > 0 &&
           fb.submitNs + fb.effectiveHeadroomNs + 1000 * kUs < fb.logicalTargetNs)));

    if ((submitLate && fb.gpuBusyFraction < kGpuTargetFloor) || serialLate) {
        deliveryLatch_.assertSample();
    } else if (hasDeliveryMargin) {
        deliveryLatch_.clear();
    } else if (!dlv.anyMiss && !dlv.scanLate) {
        deliveryLatch_.decay();
    }
    return dlv;
}

PeriodController::DemandTarget
PeriodController::computeDemand(const DeliveryState& dlv, const RateFeedback& fb, double ceilNs) {
    const double cur = currentPeriodNs_;
    const double u = std::clamp(fb.gpuBusyFraction, 0.0, 1.0);
    const DelayQueueRegulator::Sample q = queueReg_.evaluate(u, fb.gpuQueueDelayNs);
    utilizationCap_.tickCooldown();

    const double cap = utilizationCap_.value();
    // Feedforward GPU period (rolling median GPU active / cap) and closed-loop inverse-ratio
    // feedback (cur * u / cap, floored at 0.15x to guard against near-zero idle busy samples).
    const double gpuEnvTarget =
        (fb.gpuActiveEnvelopeNs > 0) ? (double(fb.gpuActiveEnvelopeNs) / cap) : 0.0;
    const double gpuRatioTarget = cur * std::max(0.15, u / cap);

    // Robbins-Monro feasibility ceiling update:
    // - gpuEdgeMiss: missed frame near GPU saturation where envelope alone looked <= 1.01x cur;
    //   aim slightly above u (u + 1%) so the deadband sits below the miss cliff.
    // - standingExceeded: CoDel saw an undrained standing queue below cap; aim 0.5% below u.
    const bool gpuEdgeMiss = (dlv.anyMiss && u >= kGpuTargetFloor && gpuEnvTarget <= cur * 1.01);
    if (gpuEdgeMiss || (q.standingExceeded && u < cap)) {
        utilizationCap_.onViolation(u, gpuEdgeMiss ? (u + 0.01) : (u - 0.005));
    } else if (!dlv.anyMiss && !dlv.scanLate && !q.congested && !q.hold) {
        utilizationCap_.onClean();
    }

    // Unified monotone constraint composition:
    //   T_demand = max(T_ceil, T_gpu_ff, T_gpu_fb, T_queue, T_delivery)
    double demand = std::max({ceilNs, gpuEnvTarget, gpuRatioTarget});
    if (q.congested) demand = std::max(demand, cur + q.periodNudge);
    // If a GPU-edge miss happened while feedforward/ratio demand barely exceeded cur (<= 50 us),
    // inject a damped proportional backoff (25% of scanErr, clamped to 150-500 us; 250 us default).
    if (gpuEdgeMiss && demand <= cur + 50.0 * kUs) {
        const double missBump =
            (fb.scanErrNs > 0) ? std::clamp(double(fb.scanErrNs) * 0.25, 150.0 * kUs, 500.0 * kUs)
                               : (250.0 * kUs);
        demand = cur + missBump;
    }
    // When CPU/delivery-bound, pace at P85 of recent non-hitch frame times + 200 us cushion.
    if (deliveryLatch_.active()) {
        demand = std::max(demand, cur);
        if (dlv.deliveryLate || dlv.anyMiss || dlv.scanLate) {
            const uint64_t p85 = recentDt_.percentile(85);
            if (p85 > 0) demand = std::max(demand, double(p85 + 200 * kUs));
        }
    }

    // Period-space deadband + active queue/miss hold prevents micro-chatter around cap:
    // - ignore downward drift <= 1.8% of cur (equivalent to GPU busy within [cap - 1.8%, cap]);
    // - ignore upward drift <= 0.6% of cur (~0.5% busy / cap) when no miss or congestion fired.
    const bool holdDecrease =
        q.hold || q.congested || dlv.anyMiss || dlv.scanLate || dlv.gpuLateForTarget;
    double desired = demand;
    if (desired < cur && (holdDecrease || (cur - desired) <= cur * 0.018)) desired = cur;
    if (desired > cur && !q.congested && !gpuEdgeMiss && !deliveryLatch_.active() &&
        (desired - cur) <= cur * 0.006)
        desired = cur;

    DemandTarget out{};
    out.desiredNs = std::clamp(desired, ceilNs, double(kMaxTargetPeriodNs));
    out.unconstrainedNs =
        std::clamp((dlv.anyMiss || dlv.gpuLateForTarget) ? std::max(cur, demand) : demand, ceilNs,
                   double(kMaxTargetPeriodNs));
    // Engage fast slew rate (kFastSlewNsPerSec) on sudden > 15% heavy scene cuts.
    out.fastMove = (out.desiredNs > cur * 1.15);
    return out;
}

void PeriodController::update(const RateFeedback& fb, double ceilNs) {
    if (!periodInitialized_ || currentPeriodNs_ <= 0.0 || !fb.gpuValid) return;

    if (fb.gpuFrameActiveNs > 0)
        emaInitOrUpdate(gpuActiveEmaNs_, hasGpuActiveEma_, fb.gpuFrameActiveNs, 4);
    lastBusyFraction_ = fb.gpuBusyFraction;
    lastQueueDelayNs_ = fb.gpuQueueDelayNs;
    hasGpuMetrics_ = true;

    if (ceilNs <= 0.0) return;

    const DeliveryState dlv = assessDelivery(fb);
    DemandTarget target = computeDemand(dlv, fb, ceilNs);

    // Allow fast BTR exit (1/3 confirm horizon) when unconstrained period is > 4*guard below
    // safe exit AND either JIT is sleeping >= 1/3 period or GPU load dropped below 55%.
    const bool bigPostLoadHeadroom =
        (target.unconstrainedNs + double(kBtrGuardNs * 4) < btrRelay_.safeExitThreshold()) &&
        (fb.jitSleptNs >= uint64_t(currentPeriodNs_ / 3.0) || fb.gpuBusyFraction < 0.55);
    const SchmittBand::Result relay =
        btrRelay_.evaluate(target.desiredNs, target.unconstrainedNs, bigPostLoadHeadroom);
    target.desiredNs = relay.constrained;
    if (relay.fastAttack) target.fastMove = true;

    const double cur = currentPeriodNs_;
    const double clamped = std::clamp(target.desiredNs, ceilNs, double(kMaxTargetPeriodNs));
    // Clamp dt integration step to [2 ms, 50 ms] (500-20 FPS) so hitches/stalls never jump slew.
    const uint64_t stepRefNs = (fb.dtNs > 0 && fb.dtNs < 100 * kMs) ? fb.dtNs : uint64_t(cur);
    const double stepSec = std::clamp(double(stepRefNs) * 1e-9, 0.002, 0.050);

    bool fast = target.fastMove;
    if (clamped > cur) {
        btrRelay_.cancelFastExitRamp();
    } else if (clamped < cur && btrRelay_.consumeFastExitRamp(cur)) {
        fast = true;
    }
    currentPeriodNs_ =
        periodSlew_.step(cur, clamped, stepSec, ceilNs, double(kMaxTargetPeriodNs), fast);
}

} // namespace vktuning
