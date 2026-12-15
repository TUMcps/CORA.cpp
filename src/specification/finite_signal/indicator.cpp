// indicator - the finite signal of a value on a time interval and false elsewhere
//
// The signal of duration dur is val on [lower, upper) of I, at dur too if I reaches it, and false
// elsewhere; I is read by its bounds, which may lie outside [0, dur]. An empty or one-point I is
// Error::wrong_value, a negative duration too.
//
// Syntax:
//           FiniteSignal<V> s = FiniteSignal<V>::indicator(dur, I);
//           FiniteSignal<V> s = FiniteSignal<V>::indicator(dur, I, val);
//
// Inputs:
//           dur - the duration, non-negative
//           I - the time interval (its bounds)
//           val - the value on I; optional, default: true
//
// Outputs:
//           s - the signal
//
// Guarantee: exact
//
// See also: set, until

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/signals/@finiteSignal/indicator.m
// CORALean: Specification/FiniteSignal/Operations/Indicator.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/truth_value.h"
#include "specification/point_segment_signal/private/priv.h"

#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of FiniteSignal::indicator are wrong.
template <TruthValue V>
void aux_check_inputs(double dur, const StlInterval &I, V val) {
    if (!(dur >= 0)) {
        CORA_FAIL(Error::wrong_value, std::string("the duration must be non-negative"));
    }
    if (!(!I.is_empty_object() && I.lower() < I.upper())) {
        CORA_FAIL(Error::wrong_value, std::string("the interval must have more than one point"));
    }
    priv_check_value(val, "val");
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
FiniteSignal<V> FiniteSignal<V>::indicator(double dur, const StlInterval &I, V val) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dur, I, val);
    }

    // 1. the bounds, and the value elsewhere
    const V f = false_value<V>();
    const double lo = I.lower(), hi = I.upper();
    // 2. the default value, or an interval out of range: false
    if (val == f || hi <= 0 || lo >= dur) {
        return FiniteSignal({dur}, {f});
    }
    // 3. the interval covers the start of the range, or all of it
    if (lo <= 0) {
        return hi >= dur ? FiniteSignal({dur}, {val}) : FiniteSignal({hi, dur}, {val, f});
    }
    // 4. the interval covers the end of the range
    if (hi >= dur) {
        return FiniteSignal({lo, dur}, {f, val});
    }
    // 5. the interval inside the range
    return FiniteSignal({lo, hi, dur}, {f, val, f});
}

template FiniteSignal<bool> FiniteSignal<bool>::indicator(double, const StlInterval &, bool);
template FiniteSignal<Kleene> FiniteSignal<Kleene>::indicator(double, const StlInterval &, Kleene);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
