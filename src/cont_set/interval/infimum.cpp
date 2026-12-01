// infimum - the lower bound of a box, as CORA's interval.infimum
//
// Syntax:
//           Tensor l = I.infimum();
//
// Inputs:
//           -
//
// Outputs:
//           l - inf, of the shape of the bounds
//
// See also: Interval::inf

// Authors:       Tobias Ladner
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/infimum.m
// CORA: matrixSet/@intervalMatrix/infimum.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor Interval::infimum() const {
    detail::InputChecks checks; // ---
    // end of input checks ---

    return inf_;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
