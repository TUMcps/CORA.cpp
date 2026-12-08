// stack - capsules of one dimension as one batch
//
// A member of the batch is empty where its capsule is.
//
// Syntax:
//           C = Capsule::stack({C1, C2});
//
// Inputs:
//           Cs - the capsules, of one dimension n and one batch shape
//
// Outputs:
//           C - the capsule whose first batch axis indexes Cs, in order
//
// See also: Interval::stack, Zonotope::stack

// Authors:       Claude Opus 5.5
// Written:       20-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: batching, MATLAB CORA has no batch of sets

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/empty_mask.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "global/format.h"

#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::stack are wrong.
void aux_check_inputs(const std::vector<Capsule> &Cs) {
    if (!(!Cs.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("stack: give at least one capsule"));
    }
    for (const Capsule &C : Cs) {
        if (!(C.c().shape() == Cs[0].c().shape())) {
            CORA_FAIL(Error::dimension_mismatch,
                      "stack: the capsules must have one shape, got the centers " +
                          shape_text(Cs[0].c().shape()) + " and " + shape_text(C.c().shape()));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Capsule Capsule::stack(const std::vector<Capsule> &Cs) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(Cs);
    }

    // 1. centers, generators and radii of the members
    std::vector<Tensor> cs, gs, rs;
    // 2. empty masks of the members
    std::vector<EmptyMask> masks;
    // 3. per member: its parts, then its mask
    for (const Capsule &C : Cs) {
        // 3.a center, generator and radius as one more entry of the stack
        cs.push_back(C.c_.expand_dims(-1));
        gs.push_back(C.g_.expand_dims(-1));
        rs.push_back(C.rc());
        // 3.b whether the member is empty
        masks.push_back(C.empty_mask());
    }
    // 4. stacked along a new first axis
    return {Unchecked{}, Tensor::stack(cs), Tensor::stack(gs), Tensor::stack(rs),
            EmptyMask::stack(masks, Cs[0].r_.shape())};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
