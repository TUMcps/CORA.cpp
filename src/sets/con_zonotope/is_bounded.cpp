// is_bounded - whether a constrained zonotope is bounded
//
// Data that is not finite is refused (Error::reach_set_explosion, priv_check_data).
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

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@conZonotope/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "sets/cont_set/private/priv_check_data.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool ConZonotope::is_bounded() const {
    // check inputs
    InputChecks checks;

    // 1. data that is not finite proves nothing
    priv_check_data(*this);
    // 2. bounded
    return true;
}

bool ConZonotope::is_bounded_impl() const { return is_bounded(); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
