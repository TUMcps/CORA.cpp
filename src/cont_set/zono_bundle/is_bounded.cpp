// is_bounded - whether a zonotope bundle is bounded
//
// Syntax:
//           res = bundle.is_bounded();
//
// Inputs:
//           -
//
// Outputs:
//           res - always true: the members are zonotopes
//
// See also: is_full_dim, Zonotope::is_bounded

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@zonoBundle/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool ZonoBundle::is_bounded() const {
    // check inputs
    InputChecks checks;

    // 1. every member of the bundle is bounded
    return true;
}

bool ZonoBundle::is_bounded_impl() const { return is_bounded(); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
