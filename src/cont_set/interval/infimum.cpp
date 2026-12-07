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

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/infimum.m
// CORA: matrixSet/@intervalMatrix/infimum.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Interval::infimum() const {
    // check inputs
    InputChecks checks;

    // 1. the lower bounds
    return inf_;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
