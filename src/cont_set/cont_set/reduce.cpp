// reduce - a set with fewer generators that encloses it, as CORA's contSet.reduce
//
// Syntax:
//           R = S.reduce();
//           R = S.reduce(order);
//
// Inputs:
//           S - set
//           order - generators per dimension that remain (Girard's method), >= 1
//
// Outputs:
//           R - a set that contains S (a box stays a box)
//
// See also: Interval::reduce, Zonotope::reduce

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_noops.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::reduce are wrong.
void aux_check_inputs(int order) {
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "reduce: the order must be at least 1, got " + std::to_string(order));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Set ContSet::reduce(int order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(order);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return reduce_impl(order);
}

Set ContSet::reduce_impl(int) const { priv_noops("reduce", *this); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
