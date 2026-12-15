// find_last - the end of the last time at which a signal has a value
//
// The supremum of the times at which the signal has the value match, and whether it is one of them:
// a time point that has the value gives (t_i, true), an interval after t_i gives (t_{i+1}, false),
// or (inf, false) after the last point. A signal that never has the value gives (0, false).
//
// Syntax:
//           StlEndpoint e = s.find_last();
//           StlEndpoint e = s.find_last(match);
//
// Inputs:
//           match - the value; optional, default: true
//
// Outputs:
//           e - the supremum (value) and whether the signal has the value there (closed)
//
// Guarantee: exact
//
// See also: find_intervals, cut_at_first_falling_edge

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/@pointSegmentSignal/findLast.m
// CORALean: Specification/PointSegmentSignal/Operations/FindLast.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/truth_value.h"
#include "specification/point_segment_signal/private/priv.h"

#include <cstddef>
#include <limits>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the input of PointSegmentSignal::find_last is wrong.
template <TruthValue V>
void aux_check_inputs(V match) {
    priv_check_value(match, "match");
}


// Steps -------------------------------------------------------------------------------------------

/// The number of pieces up to the last one of the value match (0 if there is none).
template <TruthValue V>
std::size_t aux_last(const std::vector<V> &values, V match) {
    std::size_t p = values.size();
    while (p > 0 && values[p - 1] != match) {
        --p;
    }
    return p;
}

/// The end of piece p: a point is its own time and attained, an interval ends at the next point
/// or never.
StlEndpoint aux_end(const std::vector<double> &t, std::size_t p) {
    const std::size_t k = p / 2;
    if (p % 2 == 0) {
        return {t[k], true};
    }
    return {k + 1 < t.size() ? t[k + 1] : std::numeric_limits<double>::infinity(), false};
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
StlEndpoint PointSegmentSignal<V>::find_last(V match) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(match);
    }

    // 1. the pieces up to the last one of the value
    const std::size_t p = aux_last(values_, match);
    // 2. none: 0, not attained
    if (p == 0) {
        return {0.0, false};
    }
    // 3. the end of the last piece
    return aux_end(time_points_, p - 1);
}

template StlEndpoint PointSegmentSignal<bool>::find_last(bool) const;
template StlEndpoint KleeneSignal::find_last(Kleene) const;
template StlEndpoint FourValuedSignal::find_last(FourValued) const;

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
