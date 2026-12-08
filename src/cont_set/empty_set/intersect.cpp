// intersect - the intersection of the empty set with a set
//
// Nothing lies in the empty set, so nothing lies in the intersection. Raises
// Error::dimension_mismatch if the dimensions differ.
//
// Syntax:
//           R = E.intersect(S);
//
// Inputs:
//           E - the empty set of dimension n
//           S - a set of dimension n
//
// Outputs:
//           R - the empty set of dimension n
//
// See also: plus, is_intersecting

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/and_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of EmptySet::intersect are wrong.
void aux_check_inputs(const ContSet &S, int64_t n) {
    if (!(S.dim() == n)) {
        CORA_FAIL(Error::dimension_mismatch, "intersect: the sets differ in dimension, " +
                                                 std::to_string(n) + " and " +
                                                 std::to_string(S.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

EmptySet EmptySet::intersect(const ContSet &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(S, n_);
    }

    // 1. empty
    return *this;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
