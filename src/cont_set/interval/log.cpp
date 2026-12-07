// log - the natural logarithm of a box, as CORA's interval.log
//
// Error::out_of_domain if some bound is negative or NaN.
//
// Syntax:
//           Interval R = I.log();
//
// Inputs:
//           -
//
// Outputs:
//           R - [log(inf), log(sup)] (log increases), log(0) = -Inf
//
// See also: exp, Tensor::log

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk
// CORA: contSet/@interval/log.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_check_domain.h"
#include "cora/cont_set/interval/interval.h"

#include <limits>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::log() const {
    // check inputs
    InputChecks checks;

    // 1. the domain
    priv_check_domain("log", *this, 0, std::numeric_limits<double>::infinity());

    // 2. increasing
    return with(inf_.log(), sup_.log());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
