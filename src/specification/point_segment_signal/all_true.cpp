// all_true - whether a signal has a value at every time of an interval
//
// True if the value is match at every time of I; true for an empty I.
//
// Syntax:
//           bool res = s.all_true();
//           bool res = s.all_true(I);
//           bool res = s.all_true(I, match);
//
// Inputs:
//           I - a time interval; optional, default: [0, inf)
//           match - the value; optional, default: true
//
// Outputs:
//           res - whether the signal has the value match everywhere on I
//
// Guarantee: exact
//
// See also: any_true, find_intervals

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/@pointSegmentSignal/allTrue.m
// CORA: specification/signals/@pointSegmentSignal/private/priv_relevantValueIdx.m
// CORALean: Specification/PointSegmentSignal/Operations/AllTrue.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/truth_value.h"
#include "specification/point_segment_signal/private/priv.h"

#include <cstddef>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the input of PointSegmentSignal::all_true is wrong.
template <TruthValue V>
void aux_check_inputs(V match) {
    priv_check_value(match, "match");
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
bool PointSegmentSignal<V>::all_true(const StlInterval &I, V match) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(match);
    }

    // 1. a piece that meets I and has another value
    for (std::size_t p = 0; p < values_.size(); ++p) {
        if (values_[p] != match && priv_piece_meets(time_points_, p, I)) {
            return false;
        }
    }
    // 2. none
    return true;
}

template bool PointSegmentSignal<bool>::all_true(const StlInterval &, bool) const;
template bool KleeneSignal::all_true(const StlInterval &, Kleene) const;
template bool FourValuedSignal::all_true(const StlInterval &, FourValued) const;

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
