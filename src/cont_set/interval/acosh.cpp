// acosh - the inverse hyperbolic cosine of a box, as CORA's interval.acosh
//
// Syntax:
//           Interval R = I.acosh();
//
// Inputs:
//           -
//
// Outputs:
//           R - [acosh(inf), acosh(sup)]; Error::out_of_domain unless inf >= 1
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
