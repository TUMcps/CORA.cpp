// is_bounded - whether the whole space is bounded
//
// Syntax:
//           b = F.is_bounded();
//
// Inputs:
//           F - the whole space of dimension n
//
// Outputs:
//           b - true only for n = 0
//
// See also: Interval::is_bounded

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@fullspace/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool Fullspace::is_bounded() const {
    // check inputs
    InputChecks checks;

    // 1. bounded only in R^0
    return n_ == 0;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
