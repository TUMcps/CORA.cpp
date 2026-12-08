// interval - the interval hull of the whole space, as CORA's fullspace.interval
//
// Syntax:
//           Interval I = F.interval();
//
// Inputs:
//           -
//
// Outputs:
//           I - (-Inf, Inf)^n; Error::out_of_domain in R^0, as CORA
//
// See also: Interval::unbounded, box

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
    // 1. R^0 has no box
    if (n_ == 0) {
        CORA_FAIL(Error::out_of_domain, "interval: the dimension must be positive in R^0");
    }
    // 2. the unbounded box
    return Interval::unbounded(n_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
