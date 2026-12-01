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

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@fullspace/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Interval Fullspace::interval_impl() const {
    if (n_ == 0) CORA_FAIL(Error::out_of_domain, "interval: the dimension must be positive in R^0");
    return Interval::unbounded(n_);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
