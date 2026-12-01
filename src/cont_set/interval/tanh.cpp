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

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/tanh.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Interval Interval::tanh() const {
    detail::InputChecks checks; // ---
    // end of input checks ---

    return with(inf_.tanh(), sup_.tanh());
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
