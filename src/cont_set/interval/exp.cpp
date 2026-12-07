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

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/exp.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::exp() const {
    // check inputs
    InputChecks checks;

    // 1. increasing
    return with(inf_.exp(), sup_.exp());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
