// uminus - the negated box, as CORA's interval.uminus
//
// Syntax:
//           Interval R = I.uminus();
//           Interval R = -I;
//
// Inputs:
//           -
//
// Outputs:
//           R - [-sup, -inf]; nothing rounds
//
// See also: uplus, minus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/uminus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::uminus() const {
    // check inputs
    InputChecks checks;

    // 1. negated, the ends swap
    return with(-sup_, -inf_);
}

Set Interval::uminus_impl() const { return uminus(); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
