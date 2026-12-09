// reduce - a set with fewer generators that contains the set
//
// A zonotope, a constrained zonotope and a polynomial zonotope keep the longest generators by
// Girard's rule and enclose the others in an interval, so that at most order * n remain; a bundle
// reduces every member; a polytope is enclosed by 2 * order * n random halfspaces; an interval, a
// capsule and an ellipsoid have no generators to reduce and are returned as they are (an interval
// stays an interval). Error::wrong_value for order < 1, Error::noops for a class without
// reduce_impl.
//
// Syntax:
//           R = S.reduce();
//           R = S.reduce(order);
//
// Inputs:
//           S - a set of dimension n
//           order - the generators per dimension that remain, order >= 1 (optional, default 1)
//
// Outputs:
//           R - a set that contains S, in the class of S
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
