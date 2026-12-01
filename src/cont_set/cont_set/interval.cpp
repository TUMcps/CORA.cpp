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

// Authors:       Tobias Ladner
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/set.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Interval ContSet::interval() const {
    detail::InputChecks checks; // ---
    checks.hand_over();
    // end of input checks ---

    return interval_impl();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
