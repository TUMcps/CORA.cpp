// set - a signal with a value on a time interval and its own value elsewhere
//
// The result has the value value at the times of I and the value of the signal at every other
// time; an empty I changes nothing. A value outside V is Error::wrong_value.
//
// Syntax:
//           PointSegmentSignal<V> r = s.set(I, value);
//
// Inputs:
//           I - a time interval
//           value - the value on I
//
// Outputs:
//           r - the signal with value on I
//
// Guarantee: exact
//
// See also: indicator, at

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/@pointSegmentSignal/set.m
// CORA: specification/signals/kleeneSignal.m:set
// CORA: specification/signals/fourValuedSignal.m:set
// CORALean: Specification/PointSegmentSignal/Operations/Set.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/truth_value.h"
#include "specification/point_segment_signal/private/priv.h"

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the input of PointSegmentSignal::set is wrong.
template <TruthValue V>
void aux_check_inputs(V value) {
    priv_check_value(value, "value");
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
PointSegmentSignal<V> PointSegmentSignal<V>::set(const StlInterval &I, V value) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(value);
    }

    // 1. the times of I, as a Boolean signal
    const PointSegmentSignal<bool> on = PointSegmentSignal<bool>::indicator(I, true, false);

    // 2. value on them, the signal's own value elsewhere
    return priv_zip<V>(*this, on, [value](V v, bool in) { return in ? value : v; });
}

template PointSegmentSignal<bool> PointSegmentSignal<bool>::set(const StlInterval &, bool) const;
template KleeneSignal KleeneSignal::set(const StlInterval &, Kleene) const;
template FourValuedSignal FourValuedSignal::set(const StlInterval &, FourValued) const;

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
