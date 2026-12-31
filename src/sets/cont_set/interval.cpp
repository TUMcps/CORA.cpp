// interval - the interval hull of a set
//
// The class gives the smallest axis-aligned interval that contains its set where it can (a
// zonotope, a capsule, an ellipsoid, a polytope, a constrained zonotope by linear programs); a
// bundle gives the intersection of the intervals of its members and a polynomial zonotope the
// interval of its enclosing zonotope, which are enclosures only. The interval of the empty set is
// the empty interval.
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
//           I - an interval of dimension n that contains S
//
// Guarantee: outer
//
// See also: support_function, Zonotope::interval_impl

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/interval/interval.h"
#include "cora/global/settings.h"
#include "cora/sets/cont_set/cont_set.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval ContSet::interval() const {
    // check inputs
    InputChecks checks;

    // 1. the class checks the rest
    checks.hand_over();

    // 2. tensors: with the shape of the elements
    if (tensor_elements()) {
        return with_shape_of(interval_impl(), *this);
    }
    // 3. the class operation
    return interval_impl();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
