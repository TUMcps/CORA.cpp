// find_intervals - the maximal time intervals on which a signal has a value
//
// The times at which the signal has the value match, as the fewest disjoint intervals, in order: a
// run of pieces of that value starts at a time point (closed) or after it (open), and ends at a
// time point (closed) or before the next one (open; unbounded after the last). Two intervals never
// touch.
//
// Syntax:
//           std::vector<StlInterval> I = s.find_intervals();
//           std::vector<StlInterval> I = s.find_intervals(match);
//
// Inputs:
//           match - the value; optional, default: true
//
// Outputs:
//           I - the maximal intervals of the times with the value match
//
// Guarantee: exact
//
// See also: find_last, set

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/@pointSegmentSignal/findIntervals.m
// CORA: specification/signals/kleeneSignal.m:findIntervals
// CORA: specification/signals/fourValuedSignal.m:findIntervals
// CORALean: Specification/PointSegmentSignal/Operations/FindIntervals.lean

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

/// Raises if the input of PointSegmentSignal::find_intervals is wrong.
template <TruthValue V>
void aux_check_inputs(V match) {
    priv_check_value(match, "match");
}


// Steps -------------------------------------------------------------------------------------------

/// The interval of the pieces first to last: from a point closed or after it open, to a point
/// closed or to the next one open.
StlInterval aux_run(const std::vector<double> &t, std::size_t first, std::size_t last) {
    const double ub = last % 2 == 0             ? t[last / 2]
                      : last / 2 + 1 < t.size() ? t[last / 2 + 1]
                                                : std::numeric_limits<double>::infinity();
    return {t[first / 2], ub, first % 2 == 0, last % 2 == 0};
}

/// The last piece of the run of the value match that starts at the piece first.
template <TruthValue V>
std::size_t aux_run_end(const std::vector<V> &values, std::size_t first, V match) {
    std::size_t last = first;
    while (last + 1 < values.size() && values[last + 1] == match) {
        ++last;
    }
    return last;
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
std::vector<StlInterval> PointSegmentSignal<V>::find_intervals(V match) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(match);
    }

    // 1. no run yet
    std::vector<StlInterval> found;
    // 2. a run of the value match starts where the piece before has another value
    for (std::size_t p = 0; p < values_.size(); ++p) {
        if (values_[p] == match && (p == 0 || values_[p - 1] != match)) {
            found.push_back(aux_run(time_points_, p, aux_run_end(values_, p, match)));
        }
    }
    // 3. the intervals in order
    return found;
}

template std::vector<StlInterval> PointSegmentSignal<bool>::find_intervals(bool) const;
template std::vector<StlInterval> KleeneSignal::find_intervals(Kleene) const;
template std::vector<StlInterval> FourValuedSignal::find_intervals(FourValued) const;

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
