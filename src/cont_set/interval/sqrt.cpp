// sqrt - the square root of a box, as CORA's interval.sqrt
//
// Error::out_of_domain if some bound is negative or NaN.
//
// Syntax:
//           Interval R = I.sqrt();
//
// Inputs:
//           -
//
// Outputs:
//           R - [sqrt(inf), sqrt(sup)] elementwise (sqrt increases); nothing rounds outward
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
