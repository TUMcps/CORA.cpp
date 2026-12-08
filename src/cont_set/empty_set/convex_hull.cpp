// convex_hull - the convex hull of the empty set and a set, as CORA's emptySet.convHull_
//
// Syntax:
//           Set R = E.convex_hull(S);
//
// Inputs:
//           S - a set of the dimension of E
//
// Outputs:
//           R - S itself: the empty set adds no point
//
// See also: intersect, Interval::convex_hull

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/convHull_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of EmptySet::convex_hull are wrong.
void aux_check_inputs(const Set &S, int64_t n) {
    if (!(S->dim() == n)) {
        CORA_FAIL(Error::dimension_mismatch, "convex_hull: the sets differ in dimension, " +
                                                 std::to_string(n) + " and " +
                                                 std::to_string(S->dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Set EmptySet::convex_hull(const Set &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(S, n_);
    }

    // 1. the other set
    return S;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
