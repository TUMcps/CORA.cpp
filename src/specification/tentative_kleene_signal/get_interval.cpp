// get_interval - the observations of a Kleene value on a time interval, as a four-valued signal
//
// The four-valued reading of the observations (true_, false_, unknown where both, inconclusive
// where none) at the times of I, and inconclusive at every other time; an empty I gives the
// inconclusive signal.
//
// Syntax:
//           FourValuedSignal r = s.get_interval(I);
//
// Inputs:
//           I - the times to read
//
// Outputs:
//           r - the four-valued signal of the observations on I
//
// Guarantee: exact
//
// See also: observe, set_invalid

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/tentativeKleeneSignal.m:getInterval
// CORALean: Specification/TentativeKleeneSignal/Operations/GetInterval.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/tentative_kleene_signal.h"

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

FourValuedSignal TentativeKleeneSignal::get_interval(const StlInterval &I) const {
    // check inputs
    InputChecks checks;

    // 1. no time to read: inconclusive everywhere
    if (I.is_empty_object()) {
        return FourValuedSignal::uniform_signal(FourValued::inconclusive);
    }
    // 2. the observations before and after I removed, then read
    return set_invalid(I.to_left()).set_invalid(I.to_right()).to_four_valued();
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
