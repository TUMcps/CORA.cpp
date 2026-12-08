// log - the natural logarithm of an interval, elementwise
//
// log increases: [log(inf), log(sup)], with log(0) = -Inf. The bounds must be nonnegative (an empty
// member is not checked); otherwise, or for a NaN bound, the function raises Error::out_of_domain.
//
// Syntax:
//           R = I.log();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...), inf >= 0
//
// Outputs:
//           R - the interval of log(x) with bounds (batch..., elem...)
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
#include "cora/global/settings.h"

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
