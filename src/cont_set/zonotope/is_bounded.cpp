// is_bounded - whether a zonotope is bounded
//
// Syntax:
//           res = Z.is_bounded();
//
// Inputs:
//           Z - a zonotope
//
// Outputs:
//           res - always true: a zonotope is the image of a cube
//
// See also: is_full_dim

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@zonotope/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool Zonotope::is_bounded() const {
    // check inputs
    InputChecks checks;

    // 1. a zonotope is bounded
    return true;
}

bool Zonotope::is_bounded_impl() const { return is_bounded(); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
