// infimum - the lower bound of an interval
//
// Syntax:
//           l = I.infimum();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...)
//
// Outputs:
//           l - the lower bound inf (batch..., elem...)
//
// See also: supremum, Interval::inf

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/infimum.m
// CORA: matrixSet/@intervalMatrix/infimum.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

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
