// plus - the Minkowski sum of a capsule with a capsule, a point, an interval or a zonotope
//
// The sum of two capsules is enclosed: the centers add, the longer generator stays (ours on a tie)
// and the length of the shorter one joins the radius. A point shifts the center. An interval or a
// zonotope shifts it by the center of its interval enclosure and widens the radius by the Euclidean
// norm of the half-widths of that enclosure. An empty operand gives the empty capsule.
//
// Syntax:
//           Cres = C.plus(S);
//           Cres = C.plus(v);
//           Cres = C.plus(I);
//           Cres = C.plus(Z);
//
// Inputs:
//           C - a capsule of dimension n
//           S - a capsule of dimension n
//           v - a point (..., n)
//           I - an interval of dimension n
//           Z - a zonotope of dimension n
//
// Outputs:
//           Cres - a capsule that contains the sum
//
// See also: convex_hull, Zonotope::plus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contSet/@capsule/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::plus are wrong.
void aux_check_inputs(const Capsule &self, const Capsule &S) {
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "plus: the capsules differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
}

/// Raises if the inputs of Capsule::plus are wrong.
void aux_check_inputs(const Capsule &self, const Tensor &v) {
    if (!(is_vector(v, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch, "plus: the point must be a vector of the dimension " +
                                                 std::to_string(self.dim()) + ", got the shape " +
                                                 shape_text(v.shape()));
    }
}

/// Raises if the inputs of Capsule::plus are wrong.
void aux_check_inputs(const Capsule &self, const Interval &I) {
    if (!(I.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "plus: the interval differs in dimension, " +
                                                 std::to_string(I.dim()) + " and " +
                                                 std::to_string(self.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Capsule Capsule::plus(const Capsule &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. squared generator lengths: they order the generators as the lengths do
    const Tensor mine = gc().square().sum(-2, true), theirs = S.gc().square().sum(-2, true);
    // 2. keep the longer generator; on a tie ours stays
    const Tensor keep_ours = theirs.less_equal(mine);
    // 3. the shorter generator is absorbed in the radius
    const Tensor absorbed = Tensor::where(keep_ours, priv_norm(S.gc()), priv_norm(gc()));
    // 4. radius
    const Tensor r = rc().add(S.rc()).add(absorbed);
    // 5. capsule: either operand empty makes the sum empty
    return {Unchecked{}, cc().add(S.cc()), Tensor::where(keep_ours, gc(), S.gc()), r,
            empty_.either(S.empty_)};
}

Capsule Capsule::plus(const Tensor &v) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, v);
    }

    // 1. capsule: shifted center
    return {Unchecked{}, cc().add(v.expand_dims(-1)), gc(), rc(), empty_};
}

Capsule Capsule::plus(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I);
    }

    // 1. radius: widened by the ball around the interval
    const Tensor r =
        rc().add(I.half_width().vector_norm(Tensor::Norm::two, -1).expand_dims(-1).expand_dims(-1));
    // 2. capsule
    return {Unchecked{}, cc().add(I.center().expand_dims(-1)), gc(), r, empty_};
}

Capsule Capsule::plus(const Zonotope &Z) const { return plus(Z.interval()); }

Set Capsule::translate_impl(const Tensor &v) const { return plus(v); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
