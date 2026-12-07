// sinh - the hyperbolic sine of a box, as CORA's interval.sinh
//
// Syntax:
//           Interval R = I.sinh();
//
// Inputs:
//           -
//
// Outputs:
//           R - [sinh(inf), sinh(sup)] elementwise (sinh increases); nothing rounds outward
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
