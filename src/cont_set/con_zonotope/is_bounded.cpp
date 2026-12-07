// is_bounded - whether a constrained zonotope is bounded
//
// Syntax:
//           res = cz.is_bounded();
//
// Inputs:
//           -
//
// Outputs:
//           res - always true: the generators are applied to factors of the unit box
//
// See also: is_full_dim, Zonotope::is_bounded

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@conZonotope/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool ConZonotope::is_bounded() const {
    // check inputs
    InputChecks checks;

    // 1. bounded
    return true;
}

bool ConZonotope::is_bounded_impl() const { return is_bounded(); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
