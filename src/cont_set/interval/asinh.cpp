// asinh - the inverse hyperbolic sine of an interval, elementwise
//
// asinh increases and is defined on the whole line: [asinh(inf), asinh(sup)].
//
// Syntax:
//           R = I.asinh();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...)
//
// Outputs:
//           R - the interval [asinh(inf), asinh(sup)] with bounds (batch..., elem...)
//
// See also: atan2, Tensor::asinh

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/asinh.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::asinh() const {
    // check inputs
    InputChecks checks;

    // 1. increasing
    return with(inf_.asinh(), sup_.asinh());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
