// interval - the interval hull of the whole space
//
// The interval (-Inf, Inf)^n. Raises Error::out_of_domain in R^0, which has no interval.
//
// Syntax:
//           I = F.interval();
//
// Inputs:
//           F - the whole space of dimension n >= 1
//
// Outputs:
//           I - the interval (-Inf, Inf)^n
//
// See also: Interval::unbounded, interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@fullspace/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/error.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Fullspace::interval_impl() const {
    // 1. R^0 has no interval
    if (n_ == 0) {
        CORA_FAIL(Error::out_of_domain, "interval: the dimension must be positive in R^0");
    }
    // 2. the unbounded interval
    return Interval::unbounded(n_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
