// acos - the arccosine of a box, as CORA's interval.acos
//
// Syntax:
//           Interval R = I.acos();
//
// Inputs:
//           -
//
// Outputs:
//           R - [acos(sup), acos(inf)] (acos decreases); Error::out_of_domain unless -1 <= inf and
//             sup <= 1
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
