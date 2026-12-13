// vkt_control.h -- generic domain-agnostic control-theory and online estimation primitives.
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "vkt_util.h"
#include "vkt_util_containers.h"
#include "vkt_util_time.h"

namespace vktuning {

namespace detail {

template <typename T> using ControlFloat = std::conditional_t<ChronoDuration<T>, NanosF, double>;

template <typename T> using ControlDt = std::conditional_t<ChronoDuration<T>, SecsF, double>;

template <typename FloatT, typename T> [[nodiscard]] constexpr FloatT toFloat(T v) noexcept {
    if constexpr (ChronoDuration<FloatT>)
        return FloatT{v};
    else
        return static_cast<FloatT>(v);
}

[[nodiscard]] constexpr double dtSeconds(double dt) noexcept {
    return dt;
}

[[nodiscard]] constexpr double dtSeconds(SecsF dt) noexcept {
    return dt.count();
}

} // namespace detail

// ------------------------------------------------ impulse-filtered 1D integral offset tracker
// Tracks an unknown constant or slowly drifting offset with zero steady-state error while
// rejecting single-sample impulse outliers via a 3-sample median filter.
template <typename T = int64_t> class MedianIntegralTracker {
public:
    struct Params {
        T minValue{};
        T maxValue{};
        int64_t gainPct = 12;
    };

    void configure(const Params& p) {
        params_ = p;
        reset();
    }

    void reset() {
        value_ = T{};
        initialized_ = false;
        hist_.fill(T{});
        histCount_ = 0;
    }

    void seed(T val) {
        value_ = std::clamp(val, params_.minValue, params_.maxValue);
        initialized_ = true;
        hist_.fill(T{});
        histCount_ = 0;
    }

    void update(T error) {
        hist_[histCount_ % hist_.size()] = error;
        histCount_++;
        const T filtered = (histCount_ >= 3) ? median3(hist_[0], hist_[1], hist_[2]) : error;
        const T step = (filtered * params_.gainPct) / 100;
        value_ = std::clamp(value_ - step, params_.minValue, params_.maxValue);
    }

    [[nodiscard]] T value() const { return value_; }
    [[nodiscard]] bool initialized() const { return initialized_; }

private:
    Params params_{};
    T value_{};
    bool initialized_ = false;
    std::array<T, 3> hist_{};
    uint32_t histCount_ = 0;
};

// ----------------------------------------- non-stationary sliding-window upper-quantile envelope
// Tracks the q-th percentile over a sliding window with immediate upward attack and smooth
// exponential decay when the underlying load drops.
template <size_t N, typename T = uint64_t>
    requires(N > 0)
class EnvelopeTracker {
public:
    struct Params {
        uint32_t percentile = 95;
        T pad{};
        uint32_t decayShift = 4;
        bool attackRawSample = false;
    };

    void configure(const Params& p) {
        params_ = p;
        reset();
    }

    void reset() {
        samples_.clear();
        value_ = T{};
    }

    void push(T sample) {
        samples_.push(sample);
        const T target = samples_.percentile(params_.percentile) + params_.pad;
        if (value_ == T{}) {
            value_ = params_.attackRawSample ? (sample + params_.pad) : target;
        } else if (params_.attackRawSample && sample + params_.pad > value_) {
            value_ = sample + params_.pad;
        } else if (target > value_) {
            value_ = target;
        } else {
            value_ = decayToward(value_, target, params_.decayShift);
        }
    }

    [[nodiscard]] T value() const { return value_; }
    [[nodiscard]] uint32_t count() const { return samples_.count(); }
    // Live upper dispersion (P_q - P_50): auto-calibrates noise deadbands to actual signal jitter.
    [[nodiscard]] T spread() const {
        if (samples_.count() < 4) return T{};
        const T hi = samples_.percentile(params_.percentile);
        const T med = samples_.percentile(50);
        return hi > med ? (hi - med) : T{};
    }

private:
    Params params_{};
    RollingRing<T, N> samples_{};
    T value_{};
};

// ----------------------------------------------------------- continuous slew-rate limiter
// Time-step-invariant trajectory follower with nominal and fast (scene-cut / relay) slew rates.
template <typename T = double> class SlewLimiter {
public:
    using Dt = detail::ControlDt<T>;

    struct Params {
        T normalRate{};
        T fastRate{};
        double releaseGain = 1.0;
    };

    void configure(const Params& p) { params_ = p; }

    [[nodiscard]] T step(T current, T target, Dt dt, T lo, T hi, bool fast) const {
        const T clamped = std::clamp(target, lo, hi);
        const T maxDelta = (fast ? params_.fastRate : params_.normalRate) * detail::dtSeconds(dt);
        T next = current;
        if (clamped > current) {
            next = std::min(clamped, current + maxDelta);
        } else if (clamped < current) {
            next = std::max(clamped, current - maxDelta);
        }
        return std::clamp(next, lo, hi);
    }

    template <typename DiscreteT>
    [[nodiscard]] DiscreteT stepDown(DiscreteT current, DiscreteT target, Dt dt) const {
        if (target >= current) return target;
        const DiscreteT drop = current - target;
        const T rate = std::clamp(detail::toFloat<T>(drop) * params_.releaseGain,
                                  params_.normalRate, params_.fastRate);
        const T stepF = rate * detail::dtSeconds(dt);
        DiscreteT maxStep{};
        if constexpr (ChronoDuration<DiscreteT>) {
            maxStep = std::max(DiscreteT{1}, std::chrono::duration_cast<DiscreteT>(stepF));
        } else {
            maxStep = std::max<DiscreteT>(1, static_cast<DiscreteT>(stepF));
        }
        return (drop <= maxStep) ? target : (current - maxStep);
    }

private:
    Params params_{};
};

// ------------------------------------------- deadband-gated asymmetric hysteretic target follower
// Tracks upward increases immediately, while ignoring downward noise inside a deadband and
// slewing smoothly downward only after sustained confirmation.
template <typename T = uint64_t> class HystereticFollower {
public:
    using FloatT = detail::ControlFloat<T>;
    using Dt = detail::ControlDt<T>;

    struct Params {
        uint32_t downConfirmSamples = 30;
        typename SlewLimiter<FloatT>::Params slew{};
    };

    void configure(const Params& p) {
        params_ = p;
        slew_.configure(p.slew);
        reset();
    }

    void reset() {
        value_ = T{};
        downStreak_ = 0;
        releasing_ = false;
    }

    void clampTo(T maxVal) {
        if (value_ > maxVal) value_ = maxVal;
    }

    void update(T target, T deadband, Dt dt, bool holdRelease) {
        if (value_ == T{} || target >= value_) {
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
        const T drop = value_ - target;
        if (!releasing_) {
            if (drop < deadband) {
                downStreak_ = 0;
                return;
            }
            downStreak_++;
            if (downStreak_ < params_.downConfirmSamples) return;
            releasing_ = true;
        }
        value_ = slew_.stepDown(value_, target, dt);
        if (value_ <= target) {
            value_ = target;
            downStreak_ = 0;
            releasing_ = false;
        }
    }

    [[nodiscard]] T value() const { return value_; }

private:
    Params params_{};
    SlewLimiter<FloatT> slew_{};
    T value_{};
    uint32_t downStreak_ = 0;
    bool releasing_ = false;
};

// ------------------------------------------------- dual-threshold hysteresis relay (Schmitt band)
// Prevents limit-cycle oscillation across a physical step discontinuity where entry and exit
// thresholds differ, holding outside the entry guard band until confirmed.
template <typename T = double> class SchmittBand {
public:
    struct Params {
        bool enabled = false;
        T enterThreshold{};
        T exitThreshold{};
        T aboveGuard{};
        T insidePad{};
        T exitGuard{};
        uint32_t enterConfirm = 3;
        uint32_t exitConfirm = 30;
        uint32_t fastExitConfirm = 12;
    };

    struct Result {
        T constrained{};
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

    Result evaluate(T desired, T unconstrained, bool allowFastExit) {
        Result r{desired, false, false};
        if (!params_.enabled || params_.enterThreshold <= params_.aboveGuard ||
            params_.exitThreshold <= params_.exitGuard)
            return r;

        const T safeAbove = params_.enterThreshold - params_.aboveGuard;
        const T steadyInside = params_.enterThreshold + params_.insidePad;
        const T safeExit = params_.exitThreshold - params_.exitGuard;

        if (!active_) {
            const T enterRef = fastExitRamp_ ? unconstrained : desired;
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

    bool consumeFastExitRamp(T current) {
        if (!fastExitRamp_) return false;
        if (!params_.enabled || params_.exitThreshold <= params_.exitGuard) {
            fastExitRamp_ = false;
            return false;
        }
        const T safeExit = params_.exitThreshold - params_.exitGuard;
        if (current > safeExit) return true;
        fastExitRamp_ = false;
        return false;
    }

    void cancelFastExitRamp() { fastExitRamp_ = false; }

    [[nodiscard]] bool active() const { return active_; }
    [[nodiscard]] bool fastExitRamp() const { return fastExitRamp_; }
    [[nodiscard]] T safeExitThreshold() const { return params_.exitThreshold - params_.exitGuard; }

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

    [[nodiscard]] double value() const { return value_; }

private:
    Params params_{};
    double value_ = 0.96;
    uint32_t cooldown_ = 0;
    uint32_t cleanStreak_ = 0;
};

// --------------------------------------- Robbins-Monro leaky safety margin tracker
// Expands immediately on violations and decays exponentially back toward baseFloor on clean runs;
// sustained violations naturally find equilibrium without a separate learned-floor state machine.
template <typename T = uint64_t> class LeakyMarginTracker {
public:
    struct Params {
        T baseFloor{};
        T maxValue{};
        uint32_t decayShift = 5;
    };

    void configure(const Params& p) {
        params_ = p;
        reset();
    }

    void reset() { value_ = params_.baseFloor; }

    void setFixed(T val) { value_ = val; }

    void clampFloor() {
        if (value_ < params_.baseFloor) value_ = params_.baseFloor;
    }

    void onViolation(T bump) { value_ = std::min(params_.maxValue, value_ + bump); }

    void onClean() { value_ = decayToward(value_, params_.baseFloor, params_.decayShift); }

    [[nodiscard]] T value() const { return value_; }

private:
    Params params_{};
    T value_{};
};

// -------------------------------------------------- standing-delay queue regulator (CoDel)
// Parameterized by a single target delay (hold = 1x, spike = 1.5x, standing = 3x): follows
// CoDel's sojourn-interval law — transient bursts that drain back <= targetDelay reset sojourn
// state immediately, while genuinely undrained standing queues trigger smooth backoff.
template <typename T = uint64_t> class DelayQueueRegulator {
public:
    using FloatT = detail::ControlFloat<T>;

    struct Params {
        T targetDelay{};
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
        FloatT periodNudge{};
    };

    void configure(const Params& p) {
        params_ = p;
        reset();
    }

    void reset() {
        emaDelay_ = T{};
        aboveTargetStreak_ = 0;
        aboveStandingStreak_ = 0;
    }

    Sample evaluate(double load, T instantDelay) {
        emaDelay_ = emaUpdate(emaDelay_, instantDelay, params_.emaShift);
        const T holdThresh = params_.targetDelay;
        const T spikeThresh = (params_.targetDelay * 3) / 2;
        const T standingThresh = params_.targetDelay * 3;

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
            const T ref = std::max(instantDelay, emaDelay_);
            const FloatT targetF = detail::toFloat<FloatT>(params_.targetDelay);
            const FloatT minNudge = targetF * 0.25;
            const FloatT maxNudge = targetF * 0.875;
            s.periodNudge =
                std::clamp(detail::toFloat<FloatT>(ref) * params_.nudgeGain, minNudge, maxNudge);
        }
        return s;
    }

    [[nodiscard]] T standingDelay() const { return emaDelay_; }

private:
    Params params_{};
    T emaDelay_{};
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

    [[nodiscard]] bool active() const { return active_; }

private:
    uint32_t confirm_ = 3;
    uint32_t streak_ = 0;
    bool active_ = false;
};

// --------------------------------------- fractional-accumulator numerically controlled oscillator
// Generates drift-free discrete timestamps for continuous fractional periods, detecting phase
// slips when the consumer stalls past the scheduled slot.
template <typename TimeT = uint64_t, typename DurT = uint64_t, typename PeriodT = double>
class PhaseGrid {
public:
    struct Slot {
        bool valid = false;
        TimeT target{};
        bool slippedLate = false;
    };

    void reset() {
        anchored_ = false;
        fracAcc_ = PeriodT{};
        lastTarget_ = TimeT{};
        reanchors_ = 0;
    }

    DurT advanceStep(PeriodT period) {
        DurT base{};
        if constexpr (ChronoDuration<DurT>) {
            base = std::chrono::floor<DurT>(period);
        } else {
            base = static_cast<DurT>(period);
        }
        DurT delta = base;
        fracAcc_ += period - detail::toFloat<PeriodT>(base);
        const DurT one{1};
        if (fracAcc_ >= detail::toFloat<PeriodT>(one)) {
            delta += one;
            fracAcc_ -= detail::toFloat<PeriodT>(one);
        }
        return delta;
    }

    Slot schedule(TimeT now, TimeT lastAnchor, uint64_t inFlight, PeriodT period, DurT minLead) {
        Slot out{};
        DurT curPeriod{};
        if constexpr (ChronoDuration<DurT>) {
            curPeriod = std::chrono::floor<DurT>(period);
        } else {
            curPeriod = static_cast<DurT>(period);
        }
        if (curPeriod <= DurT{}) return out;

        if (!anchored_) {
            if (lastAnchor == TimeT{}) return out;
            TimeT candidate = lastAnchor;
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

        TimeT candidate = lastTarget_ + advanceStep(period);
        if (now + minLead > candidate) {
            anchored_ = false;
            fracAcc_ = PeriodT{};
            reanchors_++;
            out.slippedLate = true;
            return out;
        }
        if (candidate > now + 4 * curPeriod) {
            candidate = now + curPeriod;
            fracAcc_ = PeriodT{};
            reanchors_++;
        }
        lastTarget_ = candidate;
        out.valid = true;
        out.target = candidate;
        return out;
    }

    void dropAnchorOnSlip() {
        anchored_ = false;
        fracAcc_ = PeriodT{};
        reanchors_++;
    }

    [[nodiscard]] bool anchored() const { return anchored_; }
    [[nodiscard]] TimeT lastTarget() const { return lastTarget_; }
    [[nodiscard]] uint64_t reanchors() const { return reanchors_; }

private:
    bool anchored_ = false;
    PeriodT fracAcc_{};
    TimeT lastTarget_{};
    uint64_t reanchors_ = 0;
};

} // namespace vktuning
