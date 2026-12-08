// uminus - the negated interval
//
// The bounds swap their roles: [-sup, -inf].
//
// Syntax:
//           R = I.uminus();
//           R = -I;
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...)
//
// Outputs:
//           R - the interval of -x with bounds (batch..., elem...)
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
#include "cora/cont_set/set.h"
#include "cora/global/settings.h"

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
