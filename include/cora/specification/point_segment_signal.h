// point_segment_signal - a logic signal over the non-negative times, constant between time points
//
//           s(t_i) = values[2i],  s(t) = values[2i+1] for t in (t_i, t_{i+1}),  t_0 = 0 < t_1 < ...
//
// A signal of truth values V (bool, Kleene or FourValued) over [0, inf): a value at each time point
// and one on the open interval after it, the last up to infinity. The representation is minimal:
// no time point but 0 has the value of both intervals around it, so two signals are equal exactly
// when their values are equal at every time. The times are doubles and compared exactly. A Boolean
// signal is the pointSegmentSignal of CORA, KleeneSignal and FourValuedSignal are its three- and
// four-valued signals (one value per time instead of two Boolean parts). The operators ~, & and |
// name not_, and_ and or_, == names isequal.
//
// Syntax:
//           PointSegmentSignal<V> s(time_points, values);
//           PointSegmentSignal<V> s = PointSegmentSignal<V>::indicator(I, val, default_value);
//           PointSegmentSignal<V> s = PointSegmentSignal<V>::uniform_signal(val);
//           KleeneSignal s = KleeneSignal::from_bool_signal(b);
//           FourValuedSignal s = FourValuedSignal::from_kleene_signal(k);
//
// Inputs:
//           time_points - the time points t_0 = 0 < t_1 < ... (n), finite
//           values - the value at each time point and on the interval after it (2n)
//           I - the time interval of the value val
//           val - the value on I
//           default_value - the value elsewhere
//           b - a Boolean signal
//           k - a Kleene signal
//
// Outputs:
//           s - the signal
//
// See also: kleene.h, four_valued.h, stl_interval.h, finite_signal.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/@pointSegmentSignal/pointSegmentSignal.m
// CORA: specification/signals/kleeneSignal.m
// CORA: specification/signals/fourValuedSignal.m
// CORA: specification/signals/logicSignal.m:and
// CORA: specification/signals/logicSignal.m:or
// CORALean: Specification/PointSegmentSignal/PointSegmentSignal.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tolerance.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/kleene.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/truth_value.h"

#include <concepts>
#include <functional>
#include <limits>
#include <optional>
#include <vector>

namespace cora::specification {

/// A signal of truth values over [0, inf): a value at each time point and one after it.
template <TruthValue V>
class PointSegmentSignal {
  public:
    // Construction --------------------------------------------------------------------------------

    /// The signal of these time points (0 first, increasing) and the 2n values at and after them;
    /// Error::wrong_input_in_constructor where they do not form a minimal signal.
    PointSegmentSignal(std::vector<double> time_points, std::vector<V> values);

    /// The value val on the times of I and default_value elsewhere.
    static PointSegmentSignal indicator(const StlInterval &I, V val, V default_value);

    /// The signal of the value val at every time.
    static PointSegmentSignal uniform_signal(V val);

    /// The Kleene signal of a Boolean signal: true_ where it is true, false_ elsewhere.
    /// Only for Kleene.
    static PointSegmentSignal from_bool_signal(const PointSegmentSignal<bool> &b);

    /// The four-valued signal of a Kleene signal: the same value at every time.
    /// Only for FourValued.
    static PointSegmentSignal from_kleene_signal(const PointSegmentSignal<Kleene> &k);


    // Basic ---------------------------------------------------------------------------------------

    /// The time points t_0 = 0 < t_1 < ... (n).
    const std::vector<double> &time_points() const noexcept { return time_points_; }

    /// The values: values[2i] at t_i, values[2i+1] on (t_i, t_{i+1}) (2n).
    const std::vector<V> &values() const noexcept { return values_; }


    // Operators -----------------------------------------------------------------------------------

    /// The negation at every time.
    PointSegmentSignal operator~() const { return not_(); }

    /// The conjunction with another signal at every time.
    PointSegmentSignal operator&(const PointSegmentSignal &other) const {
        return and_({*this, other});
    }

    /// The disjunction with another signal at every time.
    PointSegmentSignal operator|(const PointSegmentSignal &other) const {
        return or_({*this, other});
    }

    /// Whether the two signals are equal (isequal at the default tolerance).
    bool operator==(const PointSegmentSignal &other) const { return isequal(other); }


    // Operations ----------------------------------------------------------------------------------

    /// Whether the value is match at every time of I (true for an empty I).
    bool all_true(const StlInterval &I = StlInterval(0, std::numeric_limits<double>::infinity()),
                  V match = true_value<V>()) const;

    /// The conjunction of the signals at every time; Error::wrong_value for none.
    static PointSegmentSignal and_(const std::vector<PointSegmentSignal> &signals);

    /// Whether the value is match at some time of I (false for an empty I).
    bool any_true(const StlInterval &I = StlInterval(0, std::numeric_limits<double>::infinity()),
                  V match = true_value<V>()) const;

    /// The value at the time t >= 0.
    V at(double t) const;

    /// The signal of op applied to the values of the signals at every time.
    static PointSegmentSignal combine(const std::function<V(const std::vector<V> &)> &op,
                                      const std::vector<PointSegmentSignal> &signals);

    /// The largest interval from 0 on which the signal is conclusive, the times of ignore not
    /// counted; empty if it is inconclusive at 0. Only for FourValued.
    StlInterval conclusive_interval(const StlInterval &ignore) const;

    /// The signal false from the first time at which it falls from true to false. Only for bool.
    PointSegmentSignal cut_at_first_falling_edge() const;

    /// The maximal time intervals on which the value is match, in order.
    std::vector<StlInterval> find_intervals(V match = true_value<V>()) const;

    /// The supremum of the times with the value match and whether it is one of them; (0, false)
    /// if there is none.
    StlEndpoint find_last(V match = true_value<V>()) const;

    /// Same values and time points equal up to tol (default: the repository tolerance).
    bool isequal(const PointSegmentSignal &other, Tol tol = std::nullopt) const;

    /// The value of other where it is conclusive, the value of this signal elsewhere.
    /// Only for FourValued.
    PointSegmentSignal merge(const PointSegmentSignal &other) const;

    /// The negation at every time.
    PointSegmentSignal not_() const;

    /// The disjunction of the signals at every time; Error::wrong_value for none.
    static PointSegmentSignal or_(const std::vector<PointSegmentSignal> &signals);

    /// The signal with the value value on the times of I.
    PointSegmentSignal set(const StlInterval &I, V value) const;

    /// The Boolean signal: unknown becomes map_unknown_to; without it Error::not_defined where the
    /// signal is unknown somewhere. Only for Kleene.
    PointSegmentSignal<bool>
    to_bool_signal(std::optional<bool> map_unknown_to = std::nullopt) const;

    /// The Kleene signal: inconclusive becomes map_inconclusive_to; without it Error::not_defined
    /// where the signal is inconclusive somewhere. Only for FourValued.
    PointSegmentSignal<Kleene>
    to_kleene_signal(std::optional<Kleene> map_inconclusive_to = std::nullopt) const;

    /// The until with rhs over I: at t, some t' with t' - t in I has rhs at t' and this signal true
    /// strictly between t and t'. The shifts by I are exact, so the value is right at every time
    /// that is a double; an end that is no double is stored as the double below it.
    PointSegmentSignal until(const StlInterval &I, const PointSegmentSignal &rhs) const;

  private:
    std::vector<double> time_points_;
    std::vector<V> values_;
};

/// A signal of Kleene values.
using KleeneSignal = PointSegmentSignal<Kleene>;

/// A signal of four-valued values.
using FourValuedSignal = PointSegmentSignal<FourValued>;

// Members of one truth-value type: explicit specializations, so other types do not link.
/// conclusive_interval of the one truth-value type that has it (see the class).
template <>
StlInterval PointSegmentSignal<FourValued>::conclusive_interval(const StlInterval &ignore) const;
/// cut_at_first_falling_edge of the one truth-value type that has it (see the class).
template <>
PointSegmentSignal<bool> PointSegmentSignal<bool>::cut_at_first_falling_edge() const;
/// merge of the one truth-value type that has it (see the class).
template <>
PointSegmentSignal<FourValued>
PointSegmentSignal<FourValued>::merge(const PointSegmentSignal<FourValued> &other) const;
/// to_bool_signal of the one truth-value type that has it (see the class).
template <>
PointSegmentSignal<bool> PointSegmentSignal<Kleene>::to_bool_signal(std::optional<bool>) const;
/// to_kleene_signal of the one truth-value type that has it (see the class).
template <>
PointSegmentSignal<Kleene>
    PointSegmentSignal<FourValued>::to_kleene_signal(std::optional<Kleene>) const;
/// from_bool_signal of the one truth-value type that has it (see the class).
template <>
PointSegmentSignal<Kleene>
PointSegmentSignal<Kleene>::from_bool_signal(const PointSegmentSignal<bool> &b);
/// from_kleene_signal of the one truth-value type that has it (see the class).
template <>
PointSegmentSignal<FourValued>
PointSegmentSignal<FourValued>::from_kleene_signal(const PointSegmentSignal<Kleene> &k);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
