// exp - the exponential of a box, as CORA's interval.exp
//
// Syntax:
//           Interval R = I.exp();
//
// Inputs:
//           -
//
// Outputs:
//           R - [exp(inf), exp(sup)]
//
// See also: cos, cosh

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/exp.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Interval Interval::exp() const {
    detail::InputChecks checks; // ---
    // end of input checks ---

    return with(inf_.exp(), sup_.exp());
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
