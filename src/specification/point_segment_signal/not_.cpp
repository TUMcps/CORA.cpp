// not_ - the negation of a signal at every time
//
// The negation of the logic of V at every time: true and false swap, unknown and inconclusive
// stay. The operator ~ calls it.
//
// Syntax:
//           PointSegmentSignal<V> s = r.not_();
//
// Inputs:
//           r - a signal
//
// Outputs:
//           s - the negation
//
// Guarantee: exact
//
// See also: and_, or_

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/kleeneSignal.m:not
// CORA: specification/signals/fourValuedSignal.m:not
// CORALean: Specification/KleeneSignal/Operations/Basic.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/truth_value.h"
#include "specification/point_segment_signal/private/priv.h"

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
PointSegmentSignal<V> PointSegmentSignal<V>::not_() const {
    // check inputs
    InputChecks checks;

    // 1. the negation of every value
    return priv_map<V>(*this, [](V v) { return priv_not(v); });
}

template PointSegmentSignal<bool> PointSegmentSignal<bool>::not_() const;
template KleeneSignal KleeneSignal::not_() const;
template FourValuedSignal FourValuedSignal::not_() const;

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
