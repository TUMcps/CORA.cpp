// isnan - whether an ellipsoid holds NaN, as CORA's ellipsoid.isnan
//
// CORA answers false for every ellipsoid; the constructor refuses non-finite entries, so it is
// true.
//
// Syntax:
//           res = E.isnan();
//
// Inputs:
//           -
//
// Outputs:
//           res - false
//
// See also: is_bounded

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@ellipsoid/isnan.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "global/format.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool Ellipsoid::isnan() const {
    // check inputs
    InputChecks checks;

    // 1. no NaN
    return false;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
