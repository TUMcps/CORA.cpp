// sinh - the hyperbolic sine of an interval, elementwise
//
// sinh increases: [sinh(inf), sinh(sup)]. Nothing rounds outward.
//
// Syntax:
//           R = I.sinh();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...)
//
// Outputs:
//           R - the interval of sinh(x) with bounds (batch..., elem...)
//
// See also: cosh, exp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/sinh.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::sinh() const {
    // check inputs
    InputChecks checks;

    // 1. increasing
    return with(inf_.sinh(), sup_.sinh());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
