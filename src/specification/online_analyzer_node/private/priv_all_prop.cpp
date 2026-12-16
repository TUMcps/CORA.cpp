// priv_all_prop - the times that all parents of a node have taken from its signal
//
// The result runs from 0 to the smallest end of the intervals of the parents; of two equal ends
// (up to machine epsilon) the open one counts. A parent that has taken nothing makes it empty;
// without parents it is [0, inf).
//
// Syntax:
//           StlInterval P = priv_all_prop(prop);
//
// Inputs:
//           prop - for each parent, the interval up to which it has taken the signal
//
// Outputs:
//           P - the times every parent has taken
//
// See also: propagate, set_propagated

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's private method getAllProp of onlineAnalyzerNode

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "specification/online_analyzer_node/private/priv_all_prop.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/specification/stl_interval.h"

#include <cmath>
#include <limits>
#include <optional>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The smallest end of the intervals, open where two ends tie and one is open; none if one of
/// them is empty.
std::optional<StlEndpoint> aux_smallest_end(const std::vector<StlInterval> &prop) {
    StlEndpoint end{std::numeric_limits<double>::infinity(), true};
    for (const StlInterval &p : prop) {
        if (p.is_empty_object()) {
            return std::nullopt;
        }
        const StlEndpoint e = p.supremum();
        const bool tie = std::abs(e.value - end.value) <= machine_eps();
        if (e.value < end.value || (tie && !e.closed)) {
            end = e;
        }
    }
    return end;
}

} // namespace


// ===========================================  MAIN  =========================================== //

StlInterval priv_all_prop(const std::vector<StlInterval> &prop) {
    // 1. from [0, inf), each parent's end taken where it is smaller
    const std::optional<StlEndpoint> end = aux_smallest_end(prop);
    // 2. the interval from 0, empty if a parent has taken nothing
    return end ? StlInterval(0.0, end->value, true, end->closed) : StlInterval();
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
