// exp - the exponential of an interval, elementwise
//
// exp increases: [exp(inf), exp(sup)].
//
// Syntax:
//           R = I.exp();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...)
//
// Outputs:
//           R - the interval of exp(x) with bounds (batch..., elem...)
//
// See also: cos, cosh

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/exp.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "sets/interval/private/priv_times.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::exp() const {
    // check inputs
    InputChecks checks;

    // 1. increasing
    const auto [lo, hi] = priv_real_ends(inf_.exp(), sup_.exp());
    return with(lo, hi);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
