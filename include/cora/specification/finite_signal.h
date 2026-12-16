// finite_signal - a logic signal of finite duration, constant on half-open intervals
//
//           s(t) = value[i] for t in [time[i-1], time[i]) (time[-1] = 0),  s(time[n-1]) =
//           value[n-1]
//
// A signal of Boolean or Kleene values on [0, duration]: value[i] holds from the end of the
// interval before it up to time[i], exclusive, and the last value also at the duration time[n-1].
// No two neighbouring values are equal. combine, and_ and or_ end at the shorter duration. The
// times are doubles and compared exactly; the intervals of indicator, set, max and until are read
// by their bounds, their ends being open or closed as the cells of the signal are. The operators
// ~, & and | name not_, and_ and or_.
//
// Syntax:
//           FiniteSignal<V> s(time, value);
//           FiniteSignal<V> s = FiniteSignal<V>::indicator(dur, I);
//           FiniteSignal<V> s = FiniteSignal<V>::indicator(dur, I, val);
//
// Inputs:
//           time - the ends of the cells, non-negative and increasing (n)
//           value - the value on each cell, no two neighbours equal (n)
//           dur - the duration, non-negative
//           I - the time interval of the value val (its bounds)
//           val - the value on I; optional, default: true
//
// Outputs:
//           s - the signal
//
// See also: point_segment_signal.h, finite_kleene_signal_builder.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/signals/@finiteSignal/finiteSignal.m
// CORALean: Specification/FiniteSignal/FiniteSignal.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/kleene.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/truth_value.h"

#include <algorithm>
#include <functional>
#include <vector>

namespace cora::specification {

/// A signal of Boolean or Kleene values on [0, duration], constant on half-open cells (V is bool
/// or Kleene).
template <TruthValue V>
class FiniteSignal {
  public:
    // Construction --------------------------------------------------------------------------------

    /// The signal with value[i] up to time[i] (exclusive; the last value also at time[n-1]);
    /// Error::wrong_input_in_constructor for empty or unequal arrays, times that are not
    /// non-negative and increasing, or two equal neighbouring values.
    FiniteSignal(std::vector<double> time, std::vector<V> value);

    /// The signal of duration dur that is val on [lower, upper) of I (and at dur if I reaches it)
    /// and false elsewhere; Error::wrong_value for an empty or one-point I.
    static FiniteSignal indicator(double dur, const StlInterval &I, V val = true_value<V>());


    // Basic ---------------------------------------------------------------------------------------

    /// The ends of the cells (n).
    const std::vector<double> &time() const noexcept { return time_; }

    /// The value on each cell (n).
    const std::vector<V> &value() const noexcept { return value_; }

    /// The duration: the last time.
    double duration() const noexcept { return time_.back(); }

    /// The negation at every time.
    FiniteSignal not_() const {
        return combine([](V a, V) { return negation(a); }, *this, *this);
    }

    /// The conjunction (the smaller value) with another signal, up to the shorter duration.
    FiniteSignal and_(const FiniteSignal &other) const {
        return combine([](V a, V b) { return std::min(a, b); }, *this, other);
    }

    /// The disjunction (the larger value) with another signal, up to the shorter duration.
    FiniteSignal or_(const FiniteSignal &other) const {
        return combine([](V a, V b) { return std::max(a, b); }, *this, other);
    }


    // Operators -----------------------------------------------------------------------------------

    /// The negation at every time.
    FiniteSignal operator~() const { return not_(); }

    /// The conjunction with another signal.
    FiniteSignal operator&(const FiniteSignal &other) const { return and_(other); }

    /// The disjunction with another signal.
    FiniteSignal operator|(const FiniteSignal &other) const { return or_(other); }


    // Operations ----------------------------------------------------------------------------------

    /// The value at the time t in [0, duration].
    V at(double t) const;

    /// op of the values of lhs and rhs at every time, up to the shorter duration.
    static FiniteSignal combine(const std::function<V(V, V)> &op, const FiniteSignal &lhs,
                                const FiniteSignal &rhs);

    /// The signal up to the duration dur <= duration.
    FiniteSignal cutoff(double dur) const;

    /// The maximal closed intervals [start, stop] of the cells whose value satisfies cond.
    std::vector<StlInterval> find_intervals(const std::function<bool(V)> &cond) const;

    /// The largest of false and the values of the cells that meet the bounds of I.
    V max(const StlInterval &I) const;

    /// The signal with the value value on [lower, upper) of I, cut to [0, duration].
    FiniteSignal set(const StlInterval &I, V value) const;

    /// The until with rhs over the bounds of I: low where no witness, up where the runs of values
    /// at least up give one; both signals of one duration.
    FiniteSignal until(const StlInterval &I, const FiniteSignal &rhs, V low = false_value<V>(),
                       V up = true_value<V>()) const;

  private:
    std::vector<double> time_;
    std::vector<V> value_;
};

/// A finite signal of Kleene values.
using FiniteKleeneSignal = FiniteSignal<Kleene>;

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
