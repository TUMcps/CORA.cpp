// set_invalid - the observations of a Kleene value with those on a time interval removed
//
// Both signals are false on I, so the value is inconclusive there and unchanged elsewhere.
//
// Syntax:
//           TentativeKleeneSignal r = s.set_invalid(I);
//
// Inputs:
//           I - the times whose observations are removed
//
// Outputs:
//           r - the signal without observations on I
//
// Guarantee: exact
//
// See also: observe, get_interval

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/tentativeKleeneSignal.m:setInvalid
// CORALean: Specification/TentativeKleeneSignal/Operations/Basic.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/tentative_kleene_signal.h"

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

TentativeKleeneSignal TentativeKleeneSignal::set_invalid(const StlInterval &I) const {
    // check inputs
    InputChecks checks;

    // 1. neither value can hold on I
    return {can_be_true_.set(I, false), can_be_false_.set(I, false)};
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
