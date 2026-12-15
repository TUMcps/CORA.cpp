// conclusive_interval - the longest interval from 0 on which a four-valued signal is conclusive
//
// The times t >= 0 such that up to t the signal is never inconclusive, the times of ignore not
// counted: [0, b] or [0, b) for the first time b at which it turns inconclusive, [0, inf) if it
// never does, and the empty interval if it is inconclusive at 0.
//
// Syntax:
//           StlInterval C = s.conclusive_interval(ignore);
//
// Inputs:
//           ignore - the times whose values do not count
//
// Outputs:
//           C - the interval from 0 on which the signal is conclusive
//
// Guarantee: exact
//
// See also: cut_at_first_falling_edge, find_last, merge

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/fourValuedSignal.m:conclusiveInterval
// CORALean: Specification/FourValuedSignal/Operations/ConclusiveInterval.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "specification/point_segment_signal/private/priv.h"


namespace cora::specification {


// ===========================================  MAIN  =========================================== //

template <>
StlInterval PointSegmentSignal<FourValued>::conclusive_interval(const StlInterval &ignore) const {
    // check inputs
    InputChecks checks;

    // 1. where the signal is conclusive or ignored
    const PointSegmentSignal<bool> conclusive = priv_map<bool>(*this, [](FourValued v) {
                                                    return v != FourValued::inconclusive;
                                                }).set(ignore, true);

    // 2. inconclusive at 0: no interval
    if (!conclusive.at(0)) {
        return {};
    }
    // 3. up to the end of the first run of conclusive times
    const StlEndpoint e = conclusive.cut_at_first_falling_edge().find_last(true);
    return {0.0, e.value, true, e.closed};
}


} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
