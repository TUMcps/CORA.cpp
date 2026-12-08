// half_scaled_left - the rows of a set at the weight of a convex hull, the set first
//
// For the convex hull of two sets with the weight w in [-1, 1] the rows A x <= b (1 + w) / 2 become
// [A, 0_k, -b/2] <= b/2 in the coordinates (x, y, w), y the k coordinates of the other set. At w =
// 1 this is the set, at w = -1 its cone A x <= 0. Equalities stay equalities. A polytope in vertex
// form is converted to halfspaces first (not a batch). The empty-set flag is not kept: w = -1 holds
// x = 0.
//
// Syntax:
//           Pres = P.half_scaled_left(k);
//
// Inputs:
//           P - polytope of dimension n
//           k - the number of coordinates of the other set, k >= 0
//
// Outputs:
//           Pres - the polytope of dimension n + k + 1
//
// See also: half_scaled_right, ConZonotope::convex_hull

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: the rows of the convex hull of constrained zonotopes
// CORALean: ContSet/HPolytope/Float/Operations/HalfScaledLeft.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::half_scaled_left are wrong.
void aux_check_inputs(int64_t k) {
    if (!(k >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "half_scaled_left: the coordinates of the other set must be nonnegative, got " +
                      std::to_string(k));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::half_scaled_left(int64_t k) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(k);
    }

    // 1. the scaled halfspaces
    const Constraints H = priv_half_scaled(constraints(), k, true);
    // 2. the set at w = -1 is a cone, which holds 0: no empty flag
    return Polytope(Parts{H.A, H.b, H.Ae, H.be, Tensor(), EmptyMask()});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
