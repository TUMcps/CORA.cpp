// atanh - the inverse hyperbolic tangent of a box, as CORA's interval.atanh
//
// Syntax:
//           Interval R = I.atanh();
//
// Inputs:
//           -
//
// Outputs:
//           R - [atanh(inf), atanh(sup)]; Error::out_of_domain unless -1 <= inf and sup <= 1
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
