// convex_hull - the convex hull of the whole space and a set
//
// The whole space contains every set, so it is its own hull. Raises Error::dimension_mismatch if
// the dimensions differ.
//
// Syntax:
//           H = F.convex_hull(S);
//
// Inputs:
//           F - the whole space of dimension n
//           S - a set of dimension n
//
// Outputs:
//           H - the whole space F
//
// See also: Interval::convex_hull

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/convHull_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Fullspace::convex_hull are wrong.
void aux_check_inputs(const ContSet &S, int64_t n) {
    if (!(S.dim() == n)) {
        CORA_FAIL(Error::dimension_mismatch, "convex_hull: the sets differ in dimension, " +
                                                 std::to_string(n) + " and " +
                                                 std::to_string(S.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Fullspace Fullspace::convex_hull(const ContSet &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(S, n_);
    }

    // 1. itself
    return *this;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
