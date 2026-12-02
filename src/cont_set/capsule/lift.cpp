// lift - a capsule with its coordinates permuted, as CORA's capsule.lift_
//
// New dimensions would be unbounded, which no capsule represents.
//
// Center and generator permuted, the radius kept. CORA's lift_ projects onto dims, which is the
// inverse permutation and the same only where dims is its own inverse; CORA.cpp follows the
// meaning of lift. The plan fails checks on or off: the generic checks do not see the
// permutation.
//
// Syntax:
//           Cl = C.lift(N, dims);
//
// Inputs:
//           N - the dimension of the new space, N = dim()
//           dims - the position (0-based) of each coordinate of C, a permutation of 0..N-1
//
// Outputs:
//           Cl - the capsule whose coordinate dims[i] is coordinate i of C
//
// See also: Zonotope::lift

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@capsule/lift_.m
// CORA: contSet/@contSet/lift.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"

namespace cora {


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

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
