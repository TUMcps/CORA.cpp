// supremum - the upper bound of a box, as CORA's interval.supremum
//
// Syntax:
//           Tensor u = I.supremum();
//
// Inputs:
//           -
//
// Outputs:
//           u - sup, of the shape of the bounds
//
// See also: Interval::sup, infimum

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/supremum.m
// CORA: matrixSet/@intervalMatrix/supremum.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor Interval::supremum() const {
    detail::InputChecks checks; // ---
    // end of input checks ---

    return sup_;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
