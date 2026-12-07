// acosh - the inverse hyperbolic cosine of an interval, elementwise
//
// acosh increases: [acosh(inf), acosh(sup)]. The lower bound must be at least 1 (an empty member is
// not checked); otherwise the function raises Error::out_of_domain.
//
// Syntax:
//           R = I.acosh();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...), inf >= 1
//
// Outputs:
//           R - the interval [acosh(inf), acosh(sup)] with bounds (batch..., elem...)
//
// See also: atan2, Tensor::acosh

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/acosh.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_check_domain.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"

#include <limits>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::acosh() const {
    // check inputs
    InputChecks checks;

    // 1. the domain
    priv_check_domain("acosh", *this, 1, std::numeric_limits<double>::infinity());

    // 2. increasing
    return with(inf_.acosh(), sup_.acosh());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
