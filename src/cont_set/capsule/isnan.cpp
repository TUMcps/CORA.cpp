// isnan - whether a capsule holds NaN, as CORA's capsule.isnan
//
// CORA answers false for every capsule; the constructor refuses non-finite entries, so it is true.
//
// Syntax:
//           res = C.isnan();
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
// CORA: contSet/@capsule/isnan.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "global/format.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool Capsule::isnan() const {
    // check inputs
    InputChecks checks;

    // 1. a capsule holds no NaN
    return false;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
