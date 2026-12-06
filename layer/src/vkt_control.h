// vkt_control.h -- generic domain-agnostic control-theory and online estimation primitives.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "vkt_util.h"

namespace vktuning {

// ------------------------------------------------ impulse-filtered 1D integral offset tracker
// Tracks an unknown constant or slowly drifting offset with zero steady-state error while
// rejecting single-sample impulse outliers via a 3-sample median filter.
class MedianIntegralTracker {
public:
    struct Params {
        int64_t minValue = 0;
        int64_t maxValue = 0;
        int64_t gainPct = 12;
    };

    void configure(const Params& p) {
        params_ = p;
        reset();
    }

    void reset() {
        value_ = 0;
        initialized_ = false;
        hist_[0] = hist_[1] = hist_[2] = 0;
        histCount_ = 0;
    }

    void seed(int64_t val) {
        value_ = std::clamp(val, params_.minValue, params_.maxValue);
        initialized_ = true;
        hist_[0] = hist_[1] = hist_[2] = 0;
        histCount_ = 0;
    }

    void update(int64_t error) {
        hist_[histCount_ % 3] = error;
        histCount_++;
        const int64_t filtered = (histCount_ >= 3) ? median3(hist_[0], hist_[1], hist_[2]) : error;
        const int64_t step = (filtered * params_.gainPct) / 100;
        value_ = std::clamp(value_ - step, params_.minValue, params_.maxValue);
    }

    int64_t value() const { return value_; }
    bool initialized() const { return initialized_; }

private:
    Params params_{};
    int64_t value_ = 0;
    bool initialized_ = false;
    int64_t hist_[3]{0, 0, 0};
    uint32_t histCount_ = 0;
};

// ----------------------------------------- non-stationary sliding-window upper-quantile envelope
// Tracks the q-th percentile over a sliding window with immediate upward attack and smooth
// exponential decay when the underlying load drops.
template <size_t N> class EnvelopeTracker {
public:
    struct Params {
        uint32_t percentile = 95;
        uint64_t pad = 0;
        uint32_t decayShift = 4;
        bool attackRawSample = false;
    };

    void configure(const Params& p) {
        params_ = p;
        reset();
    }

    void reset() {
        samples_.clear();
        value_ = 0;
    }

    void push(uint64_t sample) {
        samples_.push(sample);
        const uint64_t target = samples_.percentile(params_.percentile) + params_.pad;
        if (value_ == 0) {
            value_ = params_.attackRawSample ? (sample + params_.pad) : target;
        } else if (params_.attackRawSample && sample + params_.pad > value_) {
            value_ = sample + params_.pad;
        } else if (target > value_) {
            value_ = target;
        } else {
            value_ = decayToward(value_, target, params_.decayShift);
        }
    }

    uint64_t value() const { return value_; }
    uint32_t count() const { return samples_.count(); }
    // Live upper dispersion (P_q - P_50): auto-calibrates noise deadbands to actual signal jitter.
    uint64_t spread() const {
        if (samples_.count() < 4) return 0;
        const uint64_t hi = samples_.percentile(params_.percentile);
        const uint64_t med = samples_.percentile(50);
        return hi > med ? (hi - med) : 0;
    }

private:
    Params params_{};
    RollingRing<uint64_t, N> samples_{};
    uint64_t value_ = 0;
};

// ----------------------------------------------------------- continuous slew-rate limiter
// Time-step-invariant trajectory follower with nominal and fast (scene-cut / relay) slew rates.
class SlewLimiter {
public:
    struct Params {
        double normalRate = 0.0;
        double fastRate = 0.0;
        double releaseGain = 1.0;
    };

    void configure(const Params& p) { params_ = p; }

    double step(double current, double target, double dtSec, double lo, double hi,
                bool fast) const {
        const double clamped = std::clamp(target, lo, hi);
        const double maxDelta = (fast ? params_.fastRate : params_.normalRate) * dtSec;
        double next = current;
        if (clamped > current) {
            next = std::min(clamped, current + maxDelta);
        } else if (clamped < current) {
            next = std::max(clamped, current - maxDelta);
        }
        return std::clamp(next, lo, hi);
    }

    uint64_t stepDownU64(uint64_t current, uint64_t target, double dtSec) const {
        if (target >= current) return target;
        const uint64_t drop = current - target;
        const double rate =
            std::clamp(double(drop) * params_.releaseGain, params_.normalRate, params_.fastRate);
        const uint64_t maxStep = std::max<uint64_t>(1, static_cast<uint64_t>(rate * dtSec));
        return (drop <= maxStep) ? target : (current - maxStep);
    }

private:
    Params params_{};
};

// ------------------------------------------- deadband-gated asymmetric hysteretic target follower
// Tracks upward increases immediately, while ignoring downward noise inside a deadband and
// slewing smoothly downward only after sustained confirmation.
class HystereticFollower {
public:
    struct Params {
        uint32_t downConfirmSamples = 30;
        SlewLimiter::Params slew{};
    };

    void configure(const Params& p) {
        params_ = p;
        slew_.configure(p.slew);
        reset();
    }

    void reset() {
        value_ = 0;
        downStreak_ = 0;
        releasing_ = false;
    }

    void clampTo(uint64_t maxVal) {
        if (value_ > maxVal) value_ = maxVal;
    }

    void update(uint64_t target, uint64_t deadband, double dtSec, bool holdRelease) {
        if (value_ == 0 || target >= value_) {
            value_ = target;
            downStreak_ = 0;
            releasing_ = false;
            return;
        }
        if (holdRelease) {
            downStreak_ = 0;
            releasing_ = false;
            return;
        }
        const uint64_t drop = value_ - target;
        if (!releasing_) {
            if (drop < deadband) {
                downStreak_ = 0;
                return;
            }
            downStreak_++;
            if (downStreak_ < params_.downConfirmSamples) return;
            releasing_ = true;
        }
        value_ = slew_.stepDownU64(value_, target, dtSec);
        if (value_ <= target) {
            value_ = target;
            downStreak_ = 0;
            releasing_ = false;
        }
    }

    uint64_t value() const { return value_; }

private:
    Params params_{};
    SlewLimiter slew_{};
    uint64_t value_ = 0;
    uint32_t downStreak_ = 0;
    bool releasing_ = false;
};

// ------------------------------------------------- dual-threshold hysteresis relay (Schmitt band)
// Prevents limit-cycle oscillation across a physical step discontinuity where entry and exit
// thresholds differ, holding outside the entry guard band until confirmed.
class SchmittBand {
public:
    struct Params {
        bool enabled = false;
        double enterThreshold = 0.0;
        double exitThreshold = 0.0;
        double aboveGuard = 0.0;
        double insidePad = 0.0;
        double exitGuard = 0.0;
        uint32_t enterConfirm = 3;
        uint32_t exitConfirm = 30;
        uint32_t fastExitConfirm = 12;
    };

    struct Result {
        double constrained = 0.0;
        bool fastAttack = false;
        bool justExited = false;
    };

    void configure(const Params& p) { params_ = p; }

    void reset() {
        active_ = false;
        enterStreak_ = 0;
        exitStreak_ = 0;
        fastExitRamp_ = false;
    }

    Result evaluate(double desired, double unconstrained, bool allowFastExit) {
        Result r{desired, false, false};
        if (!params_.enabled || params_.enterThreshold <= params_.aboveGuard ||
            params_.exitThreshold <= params_.exitGuard)
            return r;

        const double safeAbove = params_.enterThreshold - params_.aboveGuard;
        const double steadyInside = params_.enterThreshold + params_.insidePad;
        const double safeExit = params_.exitThreshold - params_.exitGuard;

        if (!active_) {
            const double enterRef = fastExitRamp_ ? unconstrained : desired;
            if (enterRef > params_.enterThreshold) {
                enterStreak_++;
                if (enterStreak_ >= params_.enterConfirm || enterRef >= steadyInside) {
                    active_ = true;
                    exitStreak_ = 0;
                    fastExitRamp_ = false;
                    r.constrained = std::max(desired, steadyInside);
                    r.fastAttack = true;
                } else {
                    r.constrained = safeAbove;
                }
            } else if (!fastExitRamp_ && desired > safeAbove) {
                enterStreak_ = 0;
                r.constrained = safeAbove;
            } else {
                enterStreak_ = 0;
            }
            return r;
        }

        if (unconstrained >= safeExit) {
            exitStreak_ = 0;
            r.constrained = std::max(desired, steadyInside);
            return r;
        }

        exitStreak_++;
        const uint32_t targetConfirm =
            allowFastExit ? params_.fastExitConfirm : params_.exitConfirm;
        if (exitStreak_ >= targetConfirm) {
            active_ = false;
            enterStreak_ = 0;
            fastExitRamp_ = true;
            r.constrained = std::min(desired, unconstrained);
            r.justExited = true;
        } else {
            r.constrained = std::max(desired, steadyInside);
        }
        return r;
    }

    bool consumeFastExitRamp(double current) {
        if (!fastExitRamp_) return false;
        if (!params_.enabled || params_.exitThreshold <= params_.exitGuard) {
            fastExitRamp_ = false;
            return false;
        }
        const double safeExit = params_.exitThreshold - params_.exitGuard;
        if (current > safeExit) return true;
        fastExitRamp_ = false;
        return false;
    }

    void cancelFastExitRamp() { fastExitRamp_ = false; }

    bool active() const { return active_; }
    bool fastExitRamp() const { return fastExitRamp_; }
    double safeExitThreshold() const { return params_.exitThreshold - params_.exitGuard; }

private:
    Params params_{};
    bool active_ = false;
    uint32_t enterStreak_ = 0;
    uint32_t exitStreak_ = 0;
    bool fastExitRamp_ = false;
};

// ------------------------------------------- Robbins-Monro online feasibility ceiling estimator
// Adapts an upper utilization ceiling downward (rate-limited by cooldown) on congestion/violation
// events and probes gently back toward nominal on sustained clean intervals.
class RobbinsMonroCeiling {
public:
    struct Params {
        double nominal = 0.96;
        double floor = 0.91;
        double downStep = 0.025;
        double upStep = 0.005;
        uint32_t cooldownSamples = 30;
        uint32_t recoverySamples = 150;
    };

    void configure(const Params& p) {
        params_ = p;
        reset();
    }

    void reset() {
        value_ = params_.nominal;
        cooldown_ = 0;
        cleanStreak_ = 0;
    }

    void tickCooldown() {
        if (cooldown_ > 0) cooldown_--;
    }

    void onViolation(double currentUsage, double aimCeiling) {
        cleanStreak_ = 0;
        if (currentUsage < value_ && cooldown_ == 0) {
            // Bounded Robbins-Monro step: move monotonically toward aimCeiling without letting
            // a single transient event teleport the ceiling straight to floor.
            const double aimTarget =
                std::max(params_.floor, std::min(value_ - params_.upStep, aimCeiling));
            const double boundedStep = std::max(params_.floor, value_ - params_.downStep);
            value_ = std::max(boundedStep, aimTarget);
            cooldown_ = params_.cooldownSamples;
        }
    }

    void onClean() {
        cleanStreak_++;
        if (cleanStreak_ >= params_.recoverySamples && value_ < params_.nominal) {
            value_ = std::min(params_.nominal, value_ + params_.upStep);
            cleanStreak_ = 0;
        }
    }

    double value() const { return value_; }

private:
    Params params_{};
    double value_ = 0.96;
    uint32_t cooldown_ = 0;
    uint32_t cleanStreak_ = 0;
};

// --------------------------------------- Robbins-Monro leaky safety margin tracker
// Expands immediately on violations and decays exponentially back toward baseFloor on clean runs;
// sustained violations naturally find equilibrium without a separate learned-floor state machine.
class LeakyMarginTracker {
public:
    struct Params {
        uint64_t baseFloor = 0;
        uint64_t maxValue = 0;
        uint32_t decayShift = 5;
    };

    void configure(const Params& p) {
        params_ = p;
        reset();
    }

    void reset() { value_ = params_.baseFloor; }

    void setFixed(uint64_t val) { value_ = val; }

    void clampFloor() {
        if (value_ < params_.baseFloor) value_ = params_.baseFloor;
    }

    void onViolation(uint64_t bump) { value_ = std::min(params_.maxValue, value_ + bump); }

    void onClean() { value_ = decayToward(value_, params_.baseFloor, params_.decayShift); }

    uint64_t value() const { return value_; }

private:
    Params params_{};
    uint64_t value_ = 0;
};

// -------------------------------------------------- standing-delay queue regulator (CoDel)
// Parameterized by a single target delay (hold = 1x, spike = 1.5x, standing = 3x): follows
// CoDel's sojourn-interval law — transient bursts that drain back <= targetDelay reset sojourn
// state immediately, while genuinely undrained standing queues trigger smooth backoff.
class DelayQueueRegulator {
public:
    struct Params {
        uint64_t targetDelay = 400 * 1000ull;
        uint32_t emaShift = 3;
        uint32_t standingInterval = 8;
        double activeMinLoad = 0.91;
        double spikeMinLoad = 0.94;
        double standingMinLoad = 0.91;
        double nudgeGain = 0.15;
    };

    struct Sample {
        bool hold = false;
        bool standingExceeded = false;
        bool congested = false;
        double periodNudge = 0.0;
    };

    void configure(const Params& p) {
        params_ = p;
        reset();
    }

    void reset() {
        emaDelay_ = 0;
        aboveTargetStreak_ = 0;
        aboveStandingStreak_ = 0;
    }

    Sample evaluate(double load, uint64_t instantDelay) {
        emaDelay_ = emaUpdate(emaDelay_, instantDelay, params_.emaShift);
        const uint64_t holdThresh = params_.targetDelay;
        const uint64_t spikeThresh = (params_.targetDelay * 3) / 2;
        const uint64_t standingThresh = params_.targetDelay * 3;

        if (instantDelay <= holdThresh) {
            aboveTargetStreak_ = 0;
            aboveStandingStreak_ = 0;
        } else {
            aboveTargetStreak_ =
                std::min<uint32_t>(aboveTargetStreak_ + 1, params_.standingInterval + 1);
            if (instantDelay > standingThresh) {
                aboveStandingStreak_ =
                    std::min<uint32_t>(aboveStandingStreak_ + 1, params_.standingInterval + 1);
            } else if (aboveStandingStreak_ > 0) {
                aboveStandingStreak_--;
            }
        }

        Sample s{};
        s.hold = (load >= params_.activeMinLoad) && (aboveTargetStreak_ > 0);
        s.standingExceeded =
            (load >= params_.activeMinLoad) && (aboveStandingStreak_ >= params_.standingInterval);
        s.congested = (load >= params_.spikeMinLoad && aboveTargetStreak_ >= 2 &&
                       instantDelay > spikeThresh) ||
                      (load >= params_.standingMinLoad && s.standingExceeded);
        if (s.congested) {
            const uint64_t ref = std::max(instantDelay, emaDelay_);
            const double minNudge = double(params_.targetDelay) * 0.25;
            const double maxNudge = double(params_.targetDelay) * 0.875;
            s.periodNudge = std::clamp(double(ref) * params_.nudgeGain, minNudge, maxNudge);
        }
        return s;
    }

    uint64_t standingDelay() const { return emaDelay_; }

private:
    Params params_{};
    uint64_t emaDelay_ = 0;
    uint32_t aboveTargetStreak_ = 0;
    uint32_t aboveStandingStreak_ = 0;
};

// --------------------------------------------------- asymmetric confirmation latch (debouncer)
// Latches active after confirmSamples assertions, clears immediately on clear(), and decays
// softly on neutral samples without resetting active state.
class ConfirmLatch {
public:
    void configure(uint32_t confirmSamples) {
        confirm_ = confirmSamples;
        reset();
    }

    void reset() {
        streak_ = 0;
        active_ = false;
    }

    void assertSample() {
        streak_ = std::min<uint32_t>(streak_ + 1, confirm_ + 1);
        if (streak_ >= confirm_) active_ = true;
    }

    void clear() {
        streak_ = 0;
        active_ = false;
    }

    void decay() {
        if (streak_ > 0) streak_--;
    }

    bool active() const { return active_; }

private:
    uint32_t confirm_ = 3;
    uint32_t streak_ = 0;
    bool active_ = false;
};

// --------------------------------------- fractional-accumulator numerically controlled oscillator
// Generates drift-free discrete timestamps for continuous fractional periods, detecting phase
// slips when the consumer stalls past the scheduled slot.
class PhaseGrid {
public:
    struct Slot {
        bool valid = false;
        uint64_t target = 0;
        bool slippedLate = false;
    };

    void reset() {
        anchored_ = false;
        fracAcc_ = 0.0;
        lastTarget_ = 0;
        reanchors_ = 0;
    }

    uint64_t advanceStep(double period) {
        const uint64_t base = static_cast<uint64_t>(period);
        uint64_t delta = base;
        fracAcc_ += period - double(base);
        if (fracAcc_ >= 1.0) {
            delta += 1;
            fracAcc_ -= 1.0;
        }
        return delta;
    }

    Slot schedule(uint64_t now, uint64_t lastAnchor, uint64_t inFlight, double period,
                  uint64_t minLead) {
        Slot out{};
        const uint64_t curPeriod = static_cast<uint64_t>(period);
        if (curPeriod == 0) return out;

        if (!anchored_) {
            if (lastAnchor == 0) return out;
            uint64_t candidate = lastAnchor;
            for (uint64_t i = 0; i <= inFlight; ++i)
                candidate += advanceStep(period);
            while (candidate < now + minLead && candidate - lastAnchor < 4 * curPeriod)
                candidate += advanceStep(period);
            if (candidate >= now + minLead && candidate - now <= 4 * curPeriod) {
                anchored_ = true;
                lastTarget_ = candidate;
                out.valid = true;
                out.target = candidate;
            } else {
                out.slippedLate = true;
            }
            return out;
        }

        uint64_t candidate = lastTarget_ + advanceStep(period);
        if (now + minLead > candidate) {
            anchored_ = false;
            fracAcc_ = 0.0;
            reanchors_++;
            out.slippedLate = true;
            return out;
        }
        if (candidate > now + 4 * curPeriod) {
            candidate = now + curPeriod;
            fracAcc_ = 0.0;
            reanchors_++;
        }
        lastTarget_ = candidate;
        out.valid = true;
        out.target = candidate;
        return out;
    }

    void dropAnchorOnSlip() {
        anchored_ = false;
        fracAcc_ = 0.0;
        reanchors_++;
    }

    bool anchored() const { return anchored_; }
    uint64_t lastTarget() const { return lastTarget_; }
    uint64_t reanchors() const { return reanchors_; }

private:
    bool anchored_ = false;
    double fracAcc_ = 0.0;
    uint64_t lastTarget_ = 0;
    uint64_t reanchors_ = 0;
};

} // namespace vktuning
