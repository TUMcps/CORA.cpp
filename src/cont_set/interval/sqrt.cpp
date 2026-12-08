// sqrt - the square root of an interval, elementwise
//
// sqrt increases: [sqrt(inf), sqrt(sup)]. The bounds must be nonnegative (an empty member is not
// checked); otherwise, or for a NaN bound, the function raises Error::out_of_domain.
//
// Syntax:
//           R = I.sqrt();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...), inf >= 0
//
// Outputs:
//           R - the interval of sqrt(x) with bounds (batch..., elem...)
//
// See also: power, log

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/sqrt.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_check_domain.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"

#include <limits>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::sqrt() const {
    // check inputs
    InputChecks checks;

    // 1. the domain
    priv_check_domain("sqrt", *this, 0, std::numeric_limits<double>::infinity());

    // 2. increasing
    return with(inf_.sqrt(), sup_.sqrt());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
