// is_bounded - whether an interval has no infinite bound
//
// A NaN bound is not infinite. An empty member is bounded.
//
// Syntax:
//           mask = I.is_bounded();
//
// Inputs:
//           I - an interval with bounds (batch..., elem...)
//
// Outputs:
//           mask - for each member of the batch, whether none of its bounds is +-Inf (batch...)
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
#include "cora/cont_set/mask.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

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
