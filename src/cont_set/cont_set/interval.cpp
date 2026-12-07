// interval - the interval hull of a set, as CORA's contSet.interval
//
// Syntax:
//           I = S.interval();
//
// Inputs:
//           S - set
//
// Outputs:
//           I - the smallest axis-aligned box that contains S
//
// See also: support_function, Zonotope::interval_impl

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/set.h"
#include "global/format.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval ContSet::interval() const {
    // check inputs
    InputChecks checks;

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return interval_impl();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
