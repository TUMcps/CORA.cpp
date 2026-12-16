// from_bool_signal - the Kleene signal of a Boolean signal
//
// true_ where the Boolean signal is true and false_ where it is false; never unknown.
//
// Syntax:
//           KleeneSignal s = KleeneSignal::from_bool_signal(b);
//
// Inputs:
//           b - a Boolean signal
//
// Outputs:
//           s - the Kleene signal of the same truth values
//
// Guarantee: exact
//
// See also: to_bool_signal, from_kleene_signal

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/kleeneSignal.m:fromBoolSignal
// CORALean: Specification/KleeneSignal/Operations/Basic.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/kleene.h"
#include "cora/specification/point_segment_signal.h"
#include "specification/point_segment_signal/private/priv.h"


namespace cora::specification {


// ===========================================  MAIN  =========================================== //

template <>
PointSegmentSignal<Kleene>
PointSegmentSignal<Kleene>::from_bool_signal(const PointSegmentSignal<bool> &b) {
    // check inputs
    InputChecks checks;

    // 1. each Boolean value as a Kleene value
    return priv_map<Kleene>(b, [](bool v) { return kleene::from_bool(v); });
}


} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
