// stack - a batch of intervals as one interval
//
// The bounds and the empty flags of the intervals are stacked along a new first axis, in the order
// of the list.
//
// Syntax:
//           I = Interval::stack(Is);
//
// Inputs:
//           Is - the intervals, a list of at least one (Error::wrong_value) of one bound shape and
//             one kind, interval or interval matrix (Error::dimension_mismatch otherwise)
//
// Outputs:
//           I - the interval with bounds (|Is|, batch..., elem...), whose first axis indexes Is
//
// See also: Zonotope::stack

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: batching, MATLAB CORA has no batch of sets

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_mask.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "global/format.h"

#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::stack are wrong.
void aux_check_inputs(const std::vector<Interval> &Is) {
    if (!(!Is.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("stack: give at least one interval"));
    }
    for (const Interval &I : Is) {
        if (!(I.inf().shape() == Is[0].inf().shape() && I.elem_rank() == Is[0].elem_rank())) {
            CORA_FAIL(Error::dimension_mismatch,
                      "stack: the intervals must have one shape, got the bounds " +
                          shape_text(Is[0].inf().shape()) + " and " + shape_text(I.inf().shape()));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::stack(const std::vector<Interval> &Is) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(Is);
    }

    // 1. the bounds and the masks of the members, stacked along a new first axis
    std::vector<Tensor> infs, sups;
    // 2. the masks
    std::vector<EmptyMask> masks;
    // 3. one per member
    for (const Interval &I : Is) {
        infs.push_back(I.inf());
        sups.push_back(I.sup());
        masks.push_back(I.empty_mask());
    }
    // 4. the stacked interval
    return {Tensor::stack(infs), Tensor::stack(sups), Is[0].elem_rank_,
            EmptyMask::stack(masks, Is[0].batch_shape())};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
