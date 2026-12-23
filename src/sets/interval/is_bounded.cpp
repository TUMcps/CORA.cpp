// is_bounded - whether an interval has no infinite bound
//
// A NaN bound is refused. An empty member is bounded.
// Data that is not finite is refused (Error::reach_set_explosion, priv_check_data).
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

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@interval/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/interval/private/priv_present.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Mask Interval::is_bounded() const {
    // check inputs
    InputChecks checks;

    // 1. data that is not finite proves nothing
    priv_check_data(*this);
    // 2. infinite bounds
    const Tensor infinite = inf_.isinf().maximum(sup_.isinf());
    // 3. no infinite bound, and an empty member is bounded
    const Tensor finite = priv_all_entries(infinite.ones_like() - infinite, *this);
    // 4. the present members
    const Tensor present = priv_present(*this);
    // 5. the mask
    return Mask(finite.maximum(present.ones_like() - present));
}

bool Interval::is_bounded_impl() const { return is_bounded().all(); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
