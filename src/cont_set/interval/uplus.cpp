// uplus - the unary plus of an interval, which is the interval itself
//
// Syntax:
//           R = I.uplus();
//           R = +I;
//
// Inputs:
//           I - an interval
//
// Outputs:
//           R - the interval itself
//
// See also: uminus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/uplus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::uplus() const {
    // check inputs
    InputChecks checks;

    // 1. itself
    return *this;
}

Set Interval::uplus_impl() const { return uplus(); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
