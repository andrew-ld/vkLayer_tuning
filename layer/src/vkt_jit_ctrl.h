// vkt_jit_ctrl.h -- compositor bias, work envelope, headroom & JIT wake controller.
#pragma once

#include <cstdint>

#include "vkt_constants.h"
#include "vkt_control.h"
#include "vkt_util.h"

namespace vktuning {

// Per-frame feedback fed into JitLatencyController on presentation completion.
struct JitFeedback {
    uint64_t wakeNs = 0;
    uint64_t submitNs = 0;
    uint64_t logicalTargetNs = 0;
    uint64_t scanoutNs = 0;
    uint64_t scanoutDtNs = 0;
    uint64_t gpuDoneMonoNs = 0;
    uint64_t gpuFrameActiveNs = 0;
    bool gpuValid = false;
    uint64_t jitSleptNs = 0;
    uint64_t framePeriodNs = 0;
    uint64_t refreshDurationNs = 0;
    int64_t biasUsedNs = 0;
    uint64_t feedbackFrames = 0;
    bool useTargetTime = false;
};

// Inputs required to compute an optimal auto-JIT wake deadline inside vkWaitForPresent2KHR.
struct JitWakeQuery {
    uint64_t waitedId = 0;
    uint64_t nowNs = 0;
    uint64_t timeoutNs = 0;
    uint64_t callStartNs = 0;
    uint64_t curPeriodNs = 0;
    uint64_t refreshDurationNs = 0;
    uint32_t pipelineDepth = 1;
    bool anchored = false;
    uint64_t lastTargetNs = 0;
    uint64_t lastScanoutNs = 0;
    uint64_t lastScheduledId = 0;
    bool hasWaitedRec = false;
    bool waitedUseTargetTime = false;
    uint64_t waitedLogicalTargetNs = 0;
};

// Composes MedianIntegralTracker (compositor early-commit bias), EnvelopeTracker (work envelope),
// adaptive headroom margin, and HystereticFollower (latched JIT wake offset).
class JitLatencyController {
public:
    static constexpr uint32_t kWorkWindow = 64;

    JitLatencyController();

    void configure(uint64_t manualHeadroomUs);
    void reset();

    void onPrePeriodFeedback(const JitFeedback& fb);
    void onPostPeriodUpdate(uint64_t dtNs, uint64_t curPeriodNs, uint32_t depth, bool frameMissed);
    uint64_t computeWakeTime(const JitWakeQuery& q) const;

    int64_t compositorBiasNs() const { return biasTracker_.value(); }
    uint64_t workEnvelopeNs() const { return workEnvelope_.value(); }
    uint64_t gpuWorkAvgNs() const { return gpuWorkEmaNs_; }
    uint64_t effectiveHeadroomNs() const;
    uint64_t wakeOffsetNs() const { return wakeOffset_.value(); }

private:
    void updateBias(const JitFeedback& fb);
    void updateWork(const JitFeedback& fb);
    void updateHeadroom(const JitFeedback& fb);

    uint64_t manualHeadroomUs_ = 0;
    MedianIntegralTracker biasTracker_{};
    EnvelopeTracker<kWorkWindow> workEnvelope_{};
    LeakyMarginTracker headroomMargin_{};
    HystereticFollower wakeOffset_{};

    uint64_t gpuWorkEmaNs_ = 0;
    bool hasGpuWorkEma_ = false;
};

} // namespace vktuning
