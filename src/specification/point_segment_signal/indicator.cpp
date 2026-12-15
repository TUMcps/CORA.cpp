// indicator - the signal of a value on a time interval and another value elsewhere
//
// The signal has the value val at the times of I, its ends open or closed as I's, and
// default_value at every other time; the empty interval, or val equal to default_value, gives
// the signal of default_value.
//
// Syntax:
//           PointSegmentSignal<V> s = PointSegmentSignal<V>::indicator(I, val, default_value);
//
// Inputs:
//           I - a time interval
//           val - the value on I
//           default_value - the value elsewhere
//
// Outputs:
//           s - the signal
//
// Guarantee: exact
//
// See also: uniform_signal, set

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/@pointSegmentSignal/indicator.m
// CORA: specification/signals/kleeneSignal.m:indicator
// CORA: specification/signals/fourValuedSignal.m:indicator
// CORALean: Specification/PointSegmentSignal/Operations/Indicator.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/truth_value.h"
#include "specification/point_segment_signal/private/priv.h"

#include <cmath>
#include <utility>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PointSegmentSignal::indicator are wrong.
template <TruthValue V>
void aux_check_inputs(V val, V default_value) {
    priv_check_value(val, "val");
    priv_check_value(default_value, "default_value");
}


// Steps -------------------------------------------------------------------------------------------

/// The time points and values of val on the nonempty I, default_value before and after it.
template <TruthValue V>
std::pair<std::vector<double>, std::vector<V>> aux_pieces(const StlInterval &I, V val, V d) {
    std::vector<double> t;
    std::vector<V> v;
    // before I: the default from 0 on
    if (I.lower() > 0) {
        t = {0.0};
        v = {d, d};
    }
    // the lower end, then the inside of I
    t.push_back(I.lower());
    v.push_back(I.left_closed() ? val : d);
    if (I.lower() != I.upper()) {
        v.push_back(val);
    }
    // the upper end and the default after it, unless I is unbounded
    if (I.lower() != I.upper() && std::isfinite(I.upper())) {
        t.push_back(I.upper());
        v.push_back(I.right_closed() ? val : d);
    }
    if (std::isfinite(I.upper())) {
        v.push_back(d);
    }
    return {t, v};
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
PointSegmentSignal<V> PointSegmentSignal<V>::indicator(const StlInterval &I, V val,
                                                       V default_value) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(val, default_value);
    }

    // 1. no time of I has another value: the default everywhere
    if (val == default_value || I.is_empty_object()) {
        return PointSegmentSignal({0.0}, {default_value, default_value});
    }
    // 2. the pieces of I and around it
    const auto [t, v] = aux_pieces(I, val, default_value);

    // 3. the minimal signal of them
    return priv_normalized(t, v);
}

template PointSegmentSignal<bool> PointSegmentSignal<bool>::indicator(const StlInterval &, bool,
                                                                      bool);
template PointSegmentSignal<Kleene> PointSegmentSignal<Kleene>::indicator(const StlInterval &,
                                                                          Kleene, Kleene);
template PointSegmentSignal<FourValued>
PointSegmentSignal<FourValued>::indicator(const StlInterval &, FourValued, FourValued);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
