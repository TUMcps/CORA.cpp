// from_kleene_signal - the four-valued signal of a Kleene signal
//
// The same value at every time; never inconclusive.
//
// Syntax:
//           FourValuedSignal s = FourValuedSignal::from_kleene_signal(k);
//
// Inputs:
//           k - a Kleene signal
//
// Outputs:
//           s - the four-valued signal of the same truth values
//
// Guarantee: exact
//
// See also: to_kleene_signal, from_bool_signal

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/fourValuedSignal.m:fromKleeneSignal
// CORALean: Specification/FourValuedSignal/Operations/Basic.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/kleene.h"
#include "cora/specification/point_segment_signal.h"
#include "specification/point_segment_signal/private/priv.h"


namespace cora::specification {


// ===========================================  MAIN  =========================================== //

template <>
PointSegmentSignal<FourValued>
PointSegmentSignal<FourValued>::from_kleene_signal(const PointSegmentSignal<Kleene> &k) {
    // check inputs
    InputChecks checks;

    // 1. each Kleene value as a four-valued value
    return priv_map<FourValued>(k, [](Kleene v) { return from_kleene(v); });
}


} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
