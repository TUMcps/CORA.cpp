// asin - the arcsine of an interval, elementwise
//
// asin increases: [asin(inf), asin(sup)]. The bounds must lie in [-1, 1] (an empty member is not
// checked); otherwise the function raises Error::out_of_domain.
//
// Syntax:
//           R = I.asin();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...), within [-1, 1]
//
// Outputs:
//           R - the interval [asin(inf), asin(sup)] with bounds (batch..., elem...)
//
// See also: atan2, Tensor::asin

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/asin.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_check_domain.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::asin() const {
    // check inputs
    InputChecks checks;

    // 1. the domain
    priv_check_domain("asin", *this, -1, 1);

    // 2. increasing
    return with(inf_.asin(), sup_.asin());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
