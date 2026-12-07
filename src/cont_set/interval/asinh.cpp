// asinh - the inverse hyperbolic sine of a box, as CORA's interval.asinh
//
// Syntax:
//           Interval R = I.asinh();
//
// Inputs:
//           -
//
// Outputs:
//           R - [asinh(inf), asinh(sup)]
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
