// vkt_rate_ctrl.h -- bottleneck period & BTR hysteresis controller composed from generic math.
#pragma once

#include <cstdint>

#include "vkt_constants.h"
#include "vkt_control.h"
#include "vkt_drm_vrr.h"
#include "vkt_util.h"

namespace vktuning {

// Per-frame telemetry snapshot fed into PeriodController on presentation completion.
struct RateFeedback {
    uint64_t wakeNs = 0;
    uint64_t submitNs = 0;
    uint64_t logicalTargetNs = 0;
    uint64_t jitSleptNs = 0;
    uint64_t dtNs = 0;
    int64_t scanErrNs = 0;
    uint64_t gpuDoneMonoNs = 0;
    uint64_t effectiveHeadroomNs = 0;
    uint32_t pipelineDepth = 1;
    bool useTargetTime = false;
    bool reanchoredLate = false;
    bool frameMissed = false;
    double gpuBusyFraction = 0.0;
    uint64_t gpuFrameActiveNs = 0;
    uint64_t gpuActiveEnvelopeNs = 0;
    uint64_t gpuQueueDelayNs = 0;
    bool gpuValid = false;
};

// Dynamic frame-period controller: composes a Robbins-Monro utilization ceiling, CoDel queue
// regulator, dual-threshold Schmitt BTR relay, and symmetric rate-limited follower.
class PeriodController {
public:
    static constexpr uint32_t kDtWindow = 32;

    PeriodController();

    void reset();
    void updateBtrBounds(const DisplayVrrInfo& vrrInfo);
    void initFromCeiling(uint64_t ceilNs);
    void clampToCeiling(uint64_t ceilNs);

    void update(const RateFeedback& fb, double ceilNs);

    double currentPeriodNs() const { return currentPeriodNs_; }
    uint64_t periodFloorNs() const { return static_cast<uint64_t>(currentPeriodNs_); }
    double currentTargetFps() const {
        return currentPeriodNs_ > 0.0 ? (1e9 / currentPeriodNs_) : 0.0;
    }
    bool initialized() const { return periodInitialized_; }
    bool inBtrZone() const { return btrRelay_.active(); }
    uint64_t gpuActiveEmaNs() const { return gpuActiveEmaNs_; }
    double lastBusyFraction() const { return lastBusyFraction_; }
    uint64_t lastQueueDelayNs() const { return lastQueueDelayNs_; }
    bool hasGpuMetrics() const { return hasGpuMetrics_; }

private:
    struct DeliveryState {
        bool anyMiss = false;
        bool scanLate = false;
        bool gpuLateForTarget = false;
        bool deliveryLate = false;
    };

    struct DemandTarget {
        double desiredNs = 0.0;
        double unconstrainedNs = 0.0;
        bool fastMove = false;
    };

    DeliveryState assessDelivery(const RateFeedback& fb);
    DemandTarget computeDemand(const DeliveryState& dlv, const RateFeedback& fb, double ceilNs);

    double currentPeriodNs_ = 0.0;
    bool periodInitialized_ = false;

    RobbinsMonroCeiling utilizationCap_{};
    DelayQueueRegulator queueReg_{};
    ConfirmLatch deliveryLatch_{};
    SchmittBand btrRelay_{};
    SlewLimiter periodSlew_{};
    RollingRing<uint64_t, kDtWindow> recentDt_{};

    uint64_t gpuActiveEmaNs_ = 0;
    bool hasGpuActiveEma_ = false;
    double lastBusyFraction_ = 0.0;
    uint64_t lastQueueDelayNs_ = 0;
    bool hasGpuMetrics_ = false;
};

} // namespace vktuning
