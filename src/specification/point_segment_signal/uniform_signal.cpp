// uniform_signal - the signal of one value at every time
//
// Syntax:
//           PointSegmentSignal<V> s = PointSegmentSignal<V>::uniform_signal(val);
//
// Inputs:
//           val - the value
//
// Outputs:
//           s - the signal of val on [0, inf)
//
// Guarantee: exact
//
// See also: indicator

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/fourValuedSignal.m:uniformSignal
// CORALean: Specification/FourValuedSignal/Operations/Basic.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/truth_value.h"
#include "specification/point_segment_signal/private/priv.h"

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the input of PointSegmentSignal::uniform_signal is wrong.
template <TruthValue V>
void aux_check_inputs(V val) {
    priv_check_value(val, "val");
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
PointSegmentSignal<V> PointSegmentSignal<V>::uniform_signal(V val) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(val);
    }

    // 1. the value at 0 and after it
    return PointSegmentSignal({0.0}, {val, val});
}

template PointSegmentSignal<bool> PointSegmentSignal<bool>::uniform_signal(bool);
template PointSegmentSignal<Kleene> PointSegmentSignal<Kleene>::uniform_signal(Kleene);
template PointSegmentSignal<FourValued> PointSegmentSignal<FourValued>::uniform_signal(FourValued);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
