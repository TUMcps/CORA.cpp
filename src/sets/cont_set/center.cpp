// center - the center of a set, or a point of it near its middle
//
// A zonotope, a polynomial zonotope, a capsule and an ellipsoid return their stored center; an
// interval returns the midpoint of its bounds (NaN where that is infinite, the origin for the whole
// space); a polytope, a constrained zonotope and a bundle return a point near the middle (the
// Chebyshev center of a polytope by default); a polygon returns its centroid; the whole space
// returns the origin. The center of an empty member is NaN. A level set raises Error::noops.
//
// Syntax:
//           c = S.center();
//
// Inputs:
//           S - a set of dimension n
//
// Outputs:
//           c - the center (..., n), NaN for an empty member
//
// See also: interval, Zonotope::center_impl

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/center.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor ContSet::center() const {
    // check inputs
    InputChecks checks;

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return center_impl();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
