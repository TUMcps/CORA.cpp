// convex_hull - a capsule that contains two capsules
//
// The segment runs from the center of C to the center of S. The radius is the larger of |g| + r and
// |S.g| + S.r, so each capsule lies within it of its own center; the result is an enclosure, not
// the smallest convex set. The hull with an empty capsule is the other capsule.
//
// Syntax:
//           Cres = C.convex_hull(S);
//
// Inputs:
//           C - a capsule of dimension n
//           S - a capsule of dimension n
//
// Outputs:
//           Cres - the capsule with center (c + S.c) / 2, generator (c - S.c) / 2 and radius
//             max(|g|_2 + r, |S.g|_2 + S.r)
//
// See also: enclose, Interval::convex_hull

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@capsule/convHull_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::convex_hull are wrong.
void aux_check_inputs(const Capsule &self, const Capsule &S) {
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "convex_hull: the capsules differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Capsule Capsule::convex_hull(const Capsule &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. center and generator: from the two centers
    const Tensor c = cc().add(S.cc()) / 2.0, g = cc().subtract(S.cc()) / 2.0;
    // 2. reach of each capsule from its center
    const Tensor reach = priv_norm(gc()).add(rc()), reach2 = priv_norm(S.gc()).add(S.rc());
    // 3. radius: the larger reach
    const Tensor r = reach.maximum(reach2);
    // 4. which operands are empty
    const Tensor mine = priv_empty_mask(*this), theirs = priv_empty_mask(S);
    // 5. an empty operand adds nothing: the hull is the other capsule
    const auto pick = [&](const Tensor &hull, const Tensor &own, const Tensor &other) {
        return Tensor::where(theirs, own, Tensor::where(mine, other, hull));
    };
    // 6. capsule
    return {Unchecked{}, pick(c, cc(), S.cc()), pick(g, gc(), S.gc()), pick(r, rc(), S.rc()),
            empty_.both(S.empty_)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
