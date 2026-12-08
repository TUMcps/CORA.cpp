// intersect - the intersection of the whole space with a set
//
// The whole space meets every set in that set. Raises Error::dimension_mismatch if the dimensions
// differ.
//
// Syntax:
//           R = F.intersect(S);
//
// Inputs:
//           F - the whole space of dimension n
//           S - a set of dimension n
//
// Outputs:
//           R - the set S
//
// See also: Interval::intersect

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/and_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Fullspace::intersect are wrong.
void aux_check_inputs(const Set &S, int64_t n) {
    if (!(S->dim() == n)) {
        CORA_FAIL(Error::dimension_mismatch, "intersect: the sets differ in dimension, " +
                                                 std::to_string(n) + " and " +
                                                 std::to_string(S->dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Set Fullspace::intersect(const Set &S) const {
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
