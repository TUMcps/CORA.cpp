// atanh - the inverse hyperbolic tangent of an interval, elementwise
//
// atanh increases: [atanh(inf), atanh(sup)]. The bounds must lie in [-1, 1] (an empty member is not
// checked); otherwise the function raises Error::out_of_domain. At -1 or 1 a bound becomes -Inf or
// Inf.
//
// Syntax:
//           R = I.atanh();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...), within [-1, 1]
//
// Outputs:
//           R - the interval [atanh(inf), atanh(sup)] with bounds (batch..., elem...)
//
// See also: atan2, Tensor::atanh

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/atanh.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_check_domain.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::atanh() const {
    // check inputs
    InputChecks checks;

    // 1. the domain
    priv_check_domain("atanh", *this, -1, 1);

    // 2. increasing
    return with(inf_.atanh(), sup_.atanh());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
