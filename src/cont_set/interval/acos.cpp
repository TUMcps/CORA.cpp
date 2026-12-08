// acos - the arccosine of an interval, elementwise
//
// acos decreases, so the bounds swap: [acos(sup), acos(inf)]. The bounds must lie in [-1, 1]
// (an empty member is not checked); otherwise the function raises Error::out_of_domain.
//
// Syntax:
//           R = I.acos();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...), within [-1, 1]
//
// Outputs:
//           R - the interval [acos(sup), acos(inf)] with bounds (batch..., elem...)
//
// See also: atan2, Tensor::acos

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/acos.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_check_domain.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::acos() const {
    // check inputs
    InputChecks checks;

    // 1. the domain
    priv_check_domain("acos", *this, -1, 1);

    // 2. decreasing: the ends swap
    return with(sup_.acos(), inf_.acos());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
