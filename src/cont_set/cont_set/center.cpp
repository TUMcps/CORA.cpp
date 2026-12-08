// center - the center of a set, as CORA's contSet.center
//
// Syntax:
//           c = S.center();
//
// Inputs:
//           S - set
//
// Outputs:
//           c - the center (..., n); NaN for an empty member
//
// See also: interval, Zonotope::center_impl

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/center.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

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
