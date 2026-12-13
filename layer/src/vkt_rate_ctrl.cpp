// vkt_rate_ctrl.cpp -- bottleneck period & BTR hysteresis controller implementation.
#include "vkt_rate_ctrl.h"

#include <algorithm>

namespace vktuning {

using namespace std::chrono_literals;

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
    DelayQueueRegulator<Nanos>::Params qp{};
    qp.targetDelay = kTargetQueueDelay;
    qp.activeMinLoad = kGpuTargetFloor;
    qp.standingMinLoad = kGpuTargetFloor;
    qp.spikeMinLoad = kGpuTargetBusy - 0.02;
    queueReg_.configure(qp);

    // Require 3 consecutive late non-GPU frames to latch CPU/delivery-bound pacing.
    deliveryLatch_.configure(3);

    SlewLimiter<NanosF>::Params sp{};
    sp.normalRate = kPeriodSlewPerSec;
    sp.fastRate = kFastSlewPerSec;
    periodSlew_.configure(sp);
}

void PeriodController::reset() {
    currentPeriod_ = NanosF::zero();
    periodInitialized_ = false;
    utilizationCap_.reset();
    queueReg_.reset();
    deliveryLatch_.reset();
    btrRelay_.reset();
    recentDt_.clear();
    gpuActiveEma_ = Nanos::zero();
    hasGpuActiveEma_ = false;
    lastBusyFraction_ = 0.0;
    lastQueueDelay_ = Nanos::zero();
    hasGpuMetrics_ = false;
}

void PeriodController::updateBtrBounds(const DisplayVrrInfo& vrrInfo) {
    // Hysteresis relay around kernel BTR entry/exit thresholds:
    // - aboveGuard (1x): hold outside entry threshold until entry is confirmed;
    // - insidePad (1.5x): settle solidly inside BTR once active to avoid boundary chatter;
    // - fastExitConfirm (1/3 normal horizon): exit quickly when post-load headroom is huge.
    SchmittBand<NanosF>::Params bp{};
    bp.enabled = vrrInfo.btrEnabled;
    bp.enterThreshold = vrrInfo.btrEnter;
    bp.exitThreshold = vrrInfo.btrExit;
    bp.aboveGuard = kBtrGuard;
    bp.insidePad = NanosF{kBtrGuard} * 1.5;
    bp.exitGuard = kBtrGuard;
    bp.enterConfirm = kBtrEnterConfirmFrames;
    bp.exitConfirm = kConfirmFrames;
    bp.fastExitConfirm = std::max<uint32_t>(1, kConfirmFrames / 3);
    btrRelay_.configure(bp);
}

void PeriodController::initFromCeiling(Nanos ceilPeriod) {
    if (ceilPeriod > Nanos::zero()) {
        currentPeriod_ = ceilPeriod;
        periodInitialized_ = true;
    }
}

void PeriodController::clampToCeiling(Nanos ceilPeriod) {
    if (ceilPeriod > Nanos::zero() && (!periodInitialized_ || currentPeriod_ < ceilPeriod)) {
        currentPeriod_ = ceilPeriod;
        periodInitialized_ = true;
    }
}

PeriodController::DeliveryState PeriodController::assessDelivery(const RateFeedback& fb) {
    const NanosF cur = currentPeriod_;
    // Reject loading-screen / shader-compile hitches (> 2.5x current period, clamped to 50-100 ms)
    // from recentDt_ and delivery detection so a streaming pause never drags targetFps into BTR.
    const Nanos maxValidDt = std::clamp<Nanos>(std::chrono::duration_cast<Nanos>(cur * 2.5),
                                               kMaxTargetPeriod, kMaxTargetPeriod * 2);
    const bool isHitchDt = (fb.dt > maxValidDt);
    if (fb.dt > Nanos::zero() && !isHitchDt) recentDt_.push(fb.dt);

    DeliveryState dlv{};
    dlv.anyMiss = fb.frameMissed || fb.reanchoredLate;
    // 300 us absorbs minor scanout timestamp noise; 500 us is minimum GPU-to-scanout commit lead.
    dlv.scanLate = (fb.useTargetTime && fb.scanErr > 300us);
    dlv.gpuLateForTarget = (fb.useTargetTime && fb.logicalTarget != MonoTime{} && fb.gpuDoneMono &&
                            *fb.gpuDoneMono + 500us > fb.logicalTarget);

    const Nanos cpuBuild =
        (fb.wake != MonoTime{} && fb.submit > fb.wake) ? (fb.submit - fb.wake) : Nanos::zero();
    // Serial (depth=1) CPU build + 1 ms submission/present margin exceeding frame period.
    const bool cpuBuildOverBudget =
        (fb.pipelineDepth == 1 && !isHitchDt && cpuBuild > Nanos::zero() &&
         cpuBuild <= maxValidDt && (cpuBuild + 1ms) > cur);
    // Frame time > 8% over target with zero JIT sleep and non-saturated GPU signals CPU bound.
    const bool dtOverBudgetLowGpu =
        (!isHitchDt && fb.jitSlept == Nanos::zero() && fb.dt > Nanos::zero() &&
         fb.dt > cur * 1.08 && fb.gpuBusyFraction < kGpuTargetFloor);
    const bool submitLate = (!isHitchDt && fb.reanchoredLate) || cpuBuildOverBudget ||
                            dtOverBudgetLowGpu ||
                            (!isHitchDt && fb.useTargetTime && fb.logicalTarget != MonoTime{} &&
                             fb.submit + fb.effectiveHeadroom > fb.logicalTarget) ||
                            (!isHitchDt && fb.frameMissed && fb.gpuBusyFraction < kGpuTargetFloor);
    const bool serialLate =
        (fb.pipelineDepth == 1 && (dlv.scanLate || dlv.gpuLateForTarget || dlv.anyMiss));
    dlv.deliveryLate = submitLate || serialLate;

    // Clear delivery latch immediately once JIT sleeps >= 1/3 period (huge CPU slack) or frame
    // finishes clean with any JIT sleep / >= 1 ms extra submit margin before headroom.
    const bool hasDeliveryMargin = (fb.jitSlept >= cur / 3.0 && !dlv.anyMiss) ||
                                   (!dlv.deliveryLate && !dlv.scanLate && !dlv.gpuLateForTarget &&
                                    (fb.jitSlept > Nanos::zero() ||
                                     (fb.useTargetTime && fb.logicalTarget != MonoTime{} &&
                                      fb.submit + fb.effectiveHeadroom + 1ms < fb.logicalTarget)));

    if ((submitLate && fb.gpuBusyFraction < kGpuTargetFloor) || serialLate) {
        deliveryLatch_.assertSample();
    } else if (hasDeliveryMargin) {
        deliveryLatch_.clear();
    } else if (!dlv.anyMiss && !dlv.scanLate) {
        deliveryLatch_.decay();
    }
    return dlv;
}

PeriodController::DemandTarget PeriodController::computeDemand(const DeliveryState& dlv,
                                                               const RateFeedback& fb,
                                                               NanosF ceilPeriod) {
    const NanosF cur = currentPeriod_;
    const double u = std::clamp(fb.gpuBusyFraction, 0.0, 1.0);
    const DelayQueueRegulator<Nanos>::Sample q = queueReg_.evaluate(u, fb.gpuQueueDelay);
    utilizationCap_.tickCooldown();

    const double cap = utilizationCap_.value();
    // Feedforward GPU period (rolling median GPU active / cap) and closed-loop inverse-ratio
    // feedback (cur * u / cap, floored at 0.15x to guard against near-zero idle busy samples).
    const NanosF gpuEnvTarget = (fb.gpuActiveEnvelope > Nanos::zero())
                                    ? (NanosF{fb.gpuActiveEnvelope} / cap)
                                    : NanosF::zero();
    const NanosF gpuRatioTarget = cur * std::max(0.15, u / cap);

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
    NanosF demand = std::max({ceilPeriod, gpuEnvTarget, gpuRatioTarget});
    if (q.congested) demand = std::max(demand, cur + q.periodNudge);
    // If a GPU-edge miss happened while feedforward/ratio demand barely exceeded cur (<= 50 us),
    // inject a damped proportional backoff (25% of scanErr, clamped to 150-500 us; 250 us default).
    if (gpuEdgeMiss && demand <= cur + 50us) {
        const NanosF missBump = (fb.scanErr > Nanos::zero())
                                    ? std::clamp<NanosF>(NanosF{fb.scanErr} * 0.25, 150us, 500us)
                                    : NanosF{250us};
        demand = cur + missBump;
    }
    // When CPU/delivery-bound, pace at P85 of recent non-hitch frame times + 200 us cushion.
    if (deliveryLatch_.active()) {
        demand = std::max(demand, cur);
        if (dlv.deliveryLate || dlv.anyMiss || dlv.scanLate) {
            const Nanos p85 = recentDt_.percentile(85);
            if (p85 > Nanos::zero()) demand = std::max<NanosF>(demand, p85 + 200us);
        }
    }

    // Period-space deadband + active queue/miss hold prevents micro-chatter around cap:
    // - ignore downward drift <= 1.8% of cur (equivalent to GPU busy within [cap - 1.8%, cap]);
    // - ignore upward drift <= 0.6% of cur (~0.5% busy / cap) when no miss or congestion fired.
    const bool holdDecrease =
        q.hold || q.congested || dlv.anyMiss || dlv.scanLate || dlv.gpuLateForTarget;
    NanosF desired = demand;
    if (desired < cur && (holdDecrease || (cur - desired) <= cur * 0.018)) desired = cur;
    if (desired > cur && !q.congested && !gpuEdgeMiss && !deliveryLatch_.active() &&
        (desired - cur) <= cur * 0.006)
        desired = cur;

    DemandTarget out{};
    out.desired = std::clamp<NanosF>(desired, ceilPeriod, kMaxTargetPeriod);
    out.unconstrained =
        std::clamp<NanosF>((dlv.anyMiss || dlv.gpuLateForTarget) ? std::max(cur, demand) : demand,
                           ceilPeriod, kMaxTargetPeriod);
    // Engage fast slew rate (kFastSlewPerSec) on sudden > 15% heavy scene cuts.
    out.fastMove = (out.desired > cur * 1.15);
    return out;
}

void PeriodController::update(const RateFeedback& fb, Nanos ceilPeriod) {
    if (!periodInitialized_ || currentPeriod_ <= NanosF::zero() || !fb.gpuValid) return;

    if (fb.gpuFrameActive > Nanos::zero())
        emaInitOrUpdate(gpuActiveEma_, hasGpuActiveEma_, fb.gpuFrameActive, 4);
    lastBusyFraction_ = fb.gpuBusyFraction;
    lastQueueDelay_ = fb.gpuQueueDelay;
    hasGpuMetrics_ = true;

    if (ceilPeriod <= Nanos::zero()) return;
    const NanosF ceilF{ceilPeriod};

    const DeliveryState dlv = assessDelivery(fb);
    DemandTarget target = computeDemand(dlv, fb, ceilF);

    // Allow fast BTR exit (1/3 confirm horizon) when unconstrained period is > 4*guard below
    // safe exit AND either JIT is sleeping >= 1/3 period or GPU load dropped below 55%.
    const bool bigPostLoadHeadroom =
        (target.unconstrained + 4 * kBtrGuard < btrRelay_.safeExitThreshold()) &&
        (fb.jitSlept >= currentPeriod_ / 3.0 || fb.gpuBusyFraction < 0.55);
    const SchmittBand<NanosF>::Result relay =
        btrRelay_.evaluate(target.desired, target.unconstrained, bigPostLoadHeadroom);
    target.desired = relay.constrained;
    if (relay.fastAttack) target.fastMove = true;

    const NanosF cur = currentPeriod_;
    const NanosF clamped = std::clamp<NanosF>(target.desired, ceilF, kMaxTargetPeriod);
    // Clamp dt integration step to [2 ms, 50 ms] (500-20 FPS) so hitches/stalls never jump slew.
    const NanosF stepRef = (fb.dt > Nanos::zero() && fb.dt < kMaxStepRefDt) ? NanosF{fb.dt} : cur;
    const SecsF stepDt = std::clamp<SecsF>(stepRef, kMinSlewStep, kMaxSlewStep);

    bool fast = target.fastMove;
    if (clamped > cur) {
        btrRelay_.cancelFastExitRamp();
    } else if (clamped < cur && btrRelay_.consumeFastExitRamp(cur)) {
        fast = true;
    }
    currentPeriod_ = periodSlew_.step(cur, clamped, stepDt, ceilF, kMaxTargetPeriod, fast);
}

} // namespace vktuning
