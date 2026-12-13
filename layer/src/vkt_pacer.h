// vkt_pacer.h -- closed-loop dynamic VRR hardware frame pacer and auto JIT latency orchestrator.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vulkan/vulkan.h>

#include "vkt_config.h"
#include "vkt_constants.h"
#include "vkt_control.h"
#include "vkt_drm_vrr.h"
#include "vkt_jit_ctrl.h"
#include "vkt_rate_ctrl.h"
#include "vkt_util.h"
#include "vkt_util_containers.h"
#include "vkt_wait.h"

namespace vktuning {

// Telemetry snapshot produced by GpuBusyAccumulator (defined in vkt_gpu_busy.h) and
// consumed by PacerCore's dynamic VRR period controller.
struct DynamicGpuMetrics {
    double busyFraction = 0.0; // interval-union GPU busy ratio in [0, 1]
    Nanos frameActive{0};      // active GPU union duration in the latest frame
    Nanos activeEnvelope{0};   // fast-attack / slow-decay P65 active GPU frame time
    Nanos queueDelay{0};       // damped anti-ping-pong queuing delay
    bool valid = false;
};

struct ScheduleDecision {
    bool useTargetTime = false;
    MonoTime logicalTarget{}; // desired hardware IMAGE_FIRST_PIXEL_OUT timestamp
    MonoTime targetTime{};    // VkPresentTimingInfoEXT::targetTime (logicalTarget + bias)
    Nanos biasUsed{0};
};

struct FrameRecord {
    uint64_t driverPresentId = 0;
    uint64_t appPresentId = 0;
    MonoTime wake{};
    MonoTime submit{};
    MonoTime logicalTarget{};
    uint64_t appTargetTime = 0;
    Nanos jitSlept{0};
    Nanos targetPeriod{0};
    Nanos biasUsed{0};
    VkPresentStageFlagsEXT appRequestedStages = 0;
    bool useTargetTime = false;
    bool reanchoredLate = false;
};

struct PacerStatsSnapshot {
    uint64_t pacedFrames = 0;
    uint64_t feedbackFrames = 0;
    uint64_t missedTargets = 0;
    uint64_t reanchors = 0;
    double targetFps = 0.0; // live dynamically calibrated target FPS
    double actualFps = 0.0;
    double gpuBusyPct = 0.0; // interval-union hardware GPU utilization (%)
    double minVrrHz = 0.0;
    double maxVrrHz = 0.0;
    Nanos ftAvg{0};
    Nanos ftP99{0};
    Nanos ftMax{0};
    Nanos ftJitter{0}; // mean absolute deviation of scanout intervals
    Nanos gpuWorkAvg{0};
    Nanos gpuActiveAvg{0};
    Nanos gpuQueueDelay{0};
    Nanos workEnvelope{0};
    Nanos compositorHeadroom{0};
    Nanos scanErrAvg{0};
    Nanos compositorBias{0}; // closed-loop wp_commit_timing_v1 offset for compositor commit thread
    Nanos jitDelayAvg{0};
    Nanos spinTail{0};
    Nanos refreshDuration{0};
    uint32_t pipelineDepth = 1;
    bool vrrActive = false;
    bool btrActive = false;
};

// Deterministic dynamic VRR hardware frame-pacing orchestrator composing PhaseGrid,
// PeriodController, and JitLatencyController with zero syscalls and zero Vulkan calls.
class PacerCore {
public:
    static constexpr uint32_t kFrameRingSize = 128;
    static constexpr uint32_t kWorkWindow = JitLatencyController::kWorkWindow;
    static constexpr uint32_t kStatWindow = 128;
    static constexpr uint32_t kDtWindow = PeriodController::kDtWindow;
    static constexpr uint32_t kWakeQueueSize = 8;
    static constexpr uint32_t kDepthWindow = 16;

    void configure(const PacerConfig& cfg);
    void reset();

    void setDisplayVrrInfo(const DisplayVrrInfo& info);
    void setDisplayTiming(Nanos refreshDuration, uint64_t refreshIntervalRaw);
    void setVrrActive(bool enabled);

    // Schedules a VRR FIFO present using VK_EXT_present_timing (wp_commit_timing_v1).
    ScheduleDecision schedulePresent(MonoTime now, uint64_t driverId, uint64_t appId,
                                     VkPresentStageFlagsEXT appStages, uint64_t appTargetTime);

    // Reverts the latest recorded frame if vkQueuePresentKHR failed.
    void cancelPresent(uint64_t driverId);

    const FrameRecord* findFrame(uint64_t driverId) const;

    // Feeds hardware IMAGE_FIRST_PIXEL_OUT, calibrated QUEUE_OPERATIONS_END, and
    // optional hardware GPU timestamp interval-union telemetry.
    void onPresentationFeedback(uint64_t driverId, MonoTime scanout,
                                std::optional<MonoTime> gpuDoneMono, Nanos refreshDuration,
                                uint64_t refreshIntervalRaw,
                                std::optional<DynamicGpuMetrics> gpuMetrics = std::nullopt);

    // Computes optimal auto JIT wake timestamp inside vkWaitForPresent2KHR (nullopt = do not
    // sleep).
    std::optional<MonoTime> computeJitWakeTime(uint64_t waitedDriverId, MonoTime now,
                                               std::optional<Nanos> timeout,
                                               MonoTime callStart) const;

    // Records actual sleep duration and frame-start timestamp after JIT wake.
    void onFrameWake(uint64_t waitedDriverId, MonoTime now, Nanos slept);

    void setSpinTailObserved(Nanos spin) { observedSpinTail_ = spin; }

    [[nodiscard]] PacerStatsSnapshot snapshot() const;

    [[nodiscard]] Nanos periodFloor() const { return periodCtrl_.periodFloor(); }
    [[nodiscard]] double currentTargetFps() const { return periodCtrl_.currentTargetFps(); }
    [[nodiscard]] bool isVrrActive() const { return vrrActive_; }
    [[nodiscard]] bool isBtrZone() const { return periodCtrl_.inBtrZone(); }
    [[nodiscard]] Nanos compositorBias() const { return jitCtrl_.compositorBias(); }
    [[nodiscard]] Nanos workEnvelope() const { return jitCtrl_.workEnvelope(); }
    [[nodiscard]] Nanos compositorHeadroom() const { return jitCtrl_.effectiveHeadroom(); }
    [[nodiscard]] Nanos jitOffset() const { return jitCtrl_.wakeOffset(); }
    [[nodiscard]] uint32_t pipelineDepth() const { return effectivePipelineDepth(); }

private:
    struct WakeEvent {
        uint64_t waitedDriverId = 0;
        MonoTime wake{};
        Nanos slept{0};
    };

    struct ScanoutMissEval {
        bool missed = false;
        Nanos scanErr{0};
    };

    [[nodiscard]] Nanos computeCeilingPeriod() const;
    [[nodiscard]] WakeEvent popValidWakeEvent(MonoTime now, uint64_t driverId);
    [[nodiscard]] ScanoutMissEval evaluateScanoutMiss(uint64_t driverId, const FrameRecord& rec,
                                                      MonoTime scanout);
    void recordScanoutInterval(Nanos dt, Nanos scanErr);
    [[nodiscard]] uint32_t effectivePipelineDepth() const;

    PacerConfig cfg_{};
    DisplayVrrInfo vrrInfo_{};

    // Composed mathematical subsystems.
    PhaseGrid<MonoTime, Nanos, NanosF> grid_{};
    PeriodController periodCtrl_;
    JitLatencyController jitCtrl_;

    // Display timing & VRR state.
    Nanos refreshDuration_{0};
    Nanos steadyAbsErrEma_{0};
    bool vrrActive_ = true;

    // Present/wait FIFO correlation & pipeline depth.
    MonoTime lastScanout_{};
    uint64_t lastScheduledId_ = 0;
    uint64_t lastCompletedId_ = 0;
    uint64_t lastEnqueuedWakeId_ = 0;
    std::array<WakeEvent, kWakeQueueSize> wakeQueue_{};
    uint32_t wakeHead_ = 0;
    uint32_t wakeCount_ = 0;
    RollingRing<uint8_t, kDepthWindow> depthSamples_{};

    // Rolling frametime & feedback statistics.
    std::array<FrameRecord, kFrameRingSize> frames_{};
    RollingRing<Nanos, kStatWindow> ftSamples_{};
    Nanos scanErrEma_{0};
    bool hasScanErrEma_ = false;
    Nanos jitDelayEma_{0};
    Nanos observedSpinTail_{kDefaultPaceSpin};

    uint64_t pacedFrames_ = 0;
    uint64_t feedbackFrames_ = 0;
    uint64_t missedTargets_ = 0;
};

} // namespace vktuning
