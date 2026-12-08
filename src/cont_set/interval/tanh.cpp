// tanh - the hyperbolic tangent of an interval, elementwise
//
// tanh increases: [tanh(inf), tanh(sup)]. Nothing rounds outward.
//
// Syntax:
//           R = I.tanh();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...)
//
// Outputs:
//           R - the interval of tanh(x) with bounds (batch..., elem...)
//
// See also: sinh, cosh

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/tanh.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::tanh() const {
    // check inputs
    InputChecks checks;

    // 1. increasing
    return with(inf_.tanh(), sup_.tanh());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
