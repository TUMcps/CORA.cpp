// supremum - the upper bound of an interval
//
// Syntax:
//           u = I.supremum();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...)
//
// Outputs:
//           u - the upper bound sup (batch..., elem...)
//
// See also: infimum, Interval::sup

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/supremum.m
// CORA: matrixSet/@intervalMatrix/supremum.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Interval::supremum() const {
    // check inputs
    InputChecks checks;

    // 1. the upper bounds
    return sup_;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
