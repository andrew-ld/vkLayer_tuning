// vkt_jit_ctrl.h -- compositor bias, work envelope, headroom & JIT wake controller.
#pragma once

#include <cstdint>

#include "vkt_constants.h"
#include "vkt_control.h"
#include "vkt_util.h"

namespace vktuning {

// Per-frame feedback fed into JitLatencyController on presentation completion.
struct JitFeedback {
    MonoTime wake{};
    MonoTime submit{};
    MonoTime logicalTarget{};
    MonoTime scanout{};
    Nanos scanoutDt{0};
    std::optional<MonoTime> gpuDoneMono;
    Nanos gpuFrameActive{0};
    bool gpuValid = false;
    Nanos jitSlept{0};
    Nanos framePeriod{0};
    Nanos refreshDuration{0};
    Nanos biasUsed{0};
    uint64_t feedbackFrames = 0;
    bool useTargetTime = false;
};

// Inputs required to compute an optimal auto-JIT wake deadline inside vkWaitForPresent2KHR.
struct JitWakeQuery {
    uint64_t waitedId = 0;
    MonoTime now{};
    std::optional<Nanos> timeout;
    MonoTime callStart{};
    Nanos curPeriod{0};
    Nanos refreshDuration{0};
    uint32_t pipelineDepth = 1;
    bool anchored = false;
    MonoTime lastTarget{};
    MonoTime lastScanout{};
    uint64_t lastScheduledId = 0;
    bool hasWaitedRec = false;
    bool waitedUseTargetTime = false;
    MonoTime waitedLogicalTarget{};
};

// Composes MedianIntegralTracker (compositor early-commit bias), EnvelopeTracker (work envelope),
// adaptive headroom margin, and HystereticFollower (latched JIT wake offset).
class JitLatencyController {
public:
    static constexpr uint32_t kWorkWindow = 64;

    JitLatencyController();

    void configure(Micros manualHeadroom);
    void reset();

    void onPrePeriodFeedback(const JitFeedback& fb);
    void onPostPeriodUpdate(Nanos dt, Nanos curPeriod, uint32_t depth, bool frameMissed);
    [[nodiscard]] std::optional<MonoTime> computeWakeTime(const JitWakeQuery& q) const;

    [[nodiscard]] Nanos compositorBias() const { return biasTracker_.value(); }
    [[nodiscard]] Nanos workEnvelope() const { return workEnvelope_.value(); }
    [[nodiscard]] Nanos gpuWorkAvg() const { return gpuWorkEma_; }
    [[nodiscard]] Nanos effectiveHeadroom() const;
    [[nodiscard]] Nanos wakeOffset() const { return wakeOffset_.value(); }

private:
    void updateBias(const JitFeedback& fb);
    void updateWork(const JitFeedback& fb);
    void updateHeadroom(const JitFeedback& fb);

    Micros manualHeadroom_{0};
    MedianIntegralTracker<Nanos> biasTracker_{};
    EnvelopeTracker<kWorkWindow, Nanos> workEnvelope_{};
    LeakyMarginTracker<Nanos> headroomMargin_{};
    HystereticFollower<Nanos> wakeOffset_{};

    Nanos gpuWorkEma_{0};
    bool hasGpuWorkEma_ = false;
};

} // namespace vktuning
