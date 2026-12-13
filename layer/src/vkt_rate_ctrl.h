// vkt_rate_ctrl.h -- bottleneck period & BTR hysteresis controller composed from generic math.
#pragma once

#include <cstdint>
#include <optional>

#include "vkt_constants.h"
#include "vkt_control.h"
#include "vkt_drm_vrr.h"
#include "vkt_util.h"

namespace vktuning {

// Per-frame telemetry snapshot fed into PeriodController on presentation completion.
struct RateFeedback {
    MonoTime wake{};
    MonoTime submit{};
    MonoTime logicalTarget{};
    Nanos jitSlept{0};
    Nanos dt{0};
    Nanos scanErr{0};
    std::optional<MonoTime> gpuDoneMono;
    Nanos effectiveHeadroom{0};
    uint32_t pipelineDepth = 1;
    bool useTargetTime = false;
    bool reanchoredLate = false;
    bool frameMissed = false;
    double gpuBusyFraction = 0.0;
    Nanos gpuFrameActive{0};
    Nanos gpuActiveEnvelope{0};
    Nanos gpuQueueDelay{0};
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
    void initFromCeiling(Nanos ceilPeriod);
    void clampToCeiling(Nanos ceilPeriod);

    void update(const RateFeedback& fb, Nanos ceilPeriod);

    [[nodiscard]] NanosF currentPeriod() const { return currentPeriod_; }
    [[nodiscard]] Nanos periodFloor() const { return std::chrono::floor<Nanos>(currentPeriod_); }
    [[nodiscard]] double currentTargetFps() const { return periodToHz(currentPeriod_); }
    [[nodiscard]] bool initialized() const { return periodInitialized_; }
    [[nodiscard]] bool inBtrZone() const { return btrRelay_.active(); }
    [[nodiscard]] Nanos gpuActiveEma() const { return gpuActiveEma_; }
    [[nodiscard]] double lastBusyFraction() const { return lastBusyFraction_; }
    [[nodiscard]] Nanos lastQueueDelay() const { return lastQueueDelay_; }
    [[nodiscard]] bool hasGpuMetrics() const { return hasGpuMetrics_; }

private:
    struct DeliveryState {
        bool anyMiss = false;
        bool scanLate = false;
        bool gpuLateForTarget = false;
        bool deliveryLate = false;
    };

    struct DemandTarget {
        NanosF desired{0};
        NanosF unconstrained{0};
        bool fastMove = false;
    };

    DeliveryState assessDelivery(const RateFeedback& fb);
    DemandTarget computeDemand(const DeliveryState& dlv, const RateFeedback& fb, NanosF ceilPeriod);

    NanosF currentPeriod_{0};
    bool periodInitialized_ = false;

    RobbinsMonroCeiling utilizationCap_{};
    DelayQueueRegulator<Nanos> queueReg_{};
    ConfirmLatch deliveryLatch_{};
    SchmittBand<NanosF> btrRelay_{};
    SlewLimiter<NanosF> periodSlew_{};
    RollingRing<Nanos, kDtWindow> recentDt_{};

    Nanos gpuActiveEma_{0};
    bool hasGpuActiveEma_ = false;
    double lastBusyFraction_ = 0.0;
    Nanos lastQueueDelay_{0};
    bool hasGpuMetrics_ = false;
};

} // namespace vktuning
