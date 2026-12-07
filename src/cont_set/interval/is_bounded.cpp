// is_bounded - whether a box has no infinite bound, as CORA's interval.isBounded
//
// NaN is not infinite. For a batch, true if every member is bounded.
//
// Syntax:
//           bool b = I.is_bounded();
//
// Inputs:
//           -
//
// Outputs:
//           b - true for an empty interval, else true if no bound is +-Inf
//
// See also: unbounded

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@interval/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_present.h"
#include "cora/cont_set/interval/interval.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Mask Interval::is_bounded() const {
    // check inputs
    InputChecks checks;

    // 1. infinite bounds
    const Tensor infinite = inf_.isinf().maximum(sup_.isinf());
    // 2. no infinite bound, and an empty member is bounded
    const Tensor finite = priv_all_entries(infinite.ones_like() - infinite, *this);
    // 3. the present members
    const Tensor present = priv_present(*this);
    // 4. the mask
    return Mask(finite.maximum(present.ones_like() - present));
}

bool Interval::is_bounded_impl() const { return is_bounded().all(); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
