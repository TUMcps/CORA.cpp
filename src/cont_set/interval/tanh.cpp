// tanh - the hyperbolic tangent of a box, as CORA's interval.tanh
//
// Syntax:
//           Interval R = I.tanh();
//
// Inputs:
//           -
//
// Outputs:
//           R - [tanh(inf), tanh(sup)] elementwise (tanh increases); nothing rounds outward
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
