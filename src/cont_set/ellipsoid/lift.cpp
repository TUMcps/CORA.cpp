// lift - an ellipsoid with its coordinates permuted
//
// Coordinate i of the ellipsoid becomes coordinate dims[i] of the result. New dimensions would be
// unbounded, which no ellipsoid represents, so dims is a permutation of N = dim() positions. The
// MATLAB lift_ projects onto dims instead, which is the inverse permutation and the same only where
// dims is its own inverse (docs/cora-differences.md).
//
// Syntax:
//           El = E.lift(N, dims);
//
// Inputs:
//           E - ellipsoid of dimension n
//           N - the dimension of the new space, N = n
//           dims - the position of each coordinate, a permutation of 0..N-1
//
// Outputs:
//           El - the permuted ellipsoid
//
// See also: project, Capsule::lift

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/lift_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/set.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Ellipsoid Ellipsoid::lift(int64_t N, const std::vector<int64_t> &dims) const {
    // check inputs
    InputChecks checks;

    // 1. where the dimensions go
    const detail::LiftPlan plan = detail::lift_plan(dim(), N, dims);
    // 2. lift_plan fails checks on or off: the generic checks do not see the permutation
    if (priv_is_empty(*this)) {
        return *this;
    }
    // 3. the lifted ellipsoid
    return {q_.take(plan.source, -1), Q_.take(plan.source, -2).take(plan.source, -1), tol_};
}

Set Ellipsoid::lift_impl(int64_t N, const std::vector<int64_t> &proj) const {
    // 1. lift
    return lift(N, proj);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
