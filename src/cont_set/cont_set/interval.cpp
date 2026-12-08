// interval - the interval hull of a set
//
// The class gives the smallest axis-aligned box that contains its set where it can (a zonotope, a
// capsule, an ellipsoid, a polytope, a constrained zonotope by linear programs); a bundle gives the
// intersection of the boxes of its members and a polynomial zonotope the box of its enclosing
// zonotope, which are enclosures only. The box of the empty set is the empty box.
//
//           I = [min_x x_i, max_x x_i] over x in S, per coordinate i
//
// Syntax:
//           I = S.interval();
//
// Inputs:
//           S - a set of dimension n
//
// Outputs:
//           I - a box of dimension n that contains S
//
// See also: support_function, Zonotope::interval_impl

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/cont_set.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval ContSet::interval() const {
    // check inputs
    InputChecks checks;

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return interval_impl();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
