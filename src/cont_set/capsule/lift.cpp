// lift - a capsule with its coordinates permuted
//
// Coordinate i of C becomes coordinate dims[i] of the result: center and generator are permuted,
// the radius stays. Dimensions cannot be added, since a new dimension would be unbounded. A
// dims that is no permutation raises with the checks on or off.
//
// Syntax:
//           Cl = C.lift(N, dims);
//
// Inputs:
//           C - a capsule of dimension N
//           N - the dimension of the new space, equal to the dimension of C
//           dims - the new position of each coordinate, 0-based, a permutation of 0..N-1
//
// Outputs:
//           Cl - the capsule with the coordinates permuted
//
// See also: project, Zonotope::lift

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@capsule/lift_.m
// CORA: contSet/@contSet/lift.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/set.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Capsule Capsule::lift(int64_t N, const std::vector<int64_t> &dims) const {
    // check inputs
    InputChecks checks;

    // 1. where the lifted dimensions come from (fails checks on or off)
    const detail::LiftPlan plan = detail::lift_plan(dim(), N, dims);
    // 2. capsule: the old dimensions placed, the new ones zero
    return {Unchecked{}, cc().take(plan.source, -2), gc().take(plan.source, -2), rc(), empty_};
}

Set Capsule::lift_impl(int64_t N, const std::vector<int64_t> &proj) const { return lift(N, proj); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
