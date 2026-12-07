// is_bounded - whether an ellipsoid is bounded
//
// Syntax:
//           res = E.is_bounded();
//
// Inputs:
//           -
//
// Outputs:
//           res - always true: the shape matrix is finite
//
// See also: is_full_dim, Zonotope::is_bounded

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@ellipsoid/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool Ellipsoid::is_bounded() const {
    // check inputs
    InputChecks checks;

    // 1. bounded
    return true;
}

bool Ellipsoid::is_bounded_impl() const { return is_bounded(); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
