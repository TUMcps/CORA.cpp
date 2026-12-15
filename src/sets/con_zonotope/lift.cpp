// lift - a constrained zonotope in a space of higher dimension, with its states at given positions
//
// dims has N positions, each used once: new dimensions would be unbounded, which no constrained
// zonotope represents. The MATLAB lift_ projects onto dims instead, which is the inverse
// permutation and the same only where dims is its own inverse (docs/cora-differences.md).
//
// Syntax:
//           cZl = cz.lift(N, dims);
//
// Inputs:
//           N - the dimension of the new space
//           dims - the position (0-based) of each state of cz in it
//
// Outputs:
//           cZl - the set whose state dims[i] is state i of cz, exact (a permutation)
//
// Guarantee: exact
//
// See also: project, Zonotope::lift

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@conZonotope/lift_.m
// CORA: contSet/@contSet/lift.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"

#include <cstdint>
#include <vector>


namespace cora::sets {


// ===========================================  MAIN  =========================================== //

ConZonotope ConZonotope::lift(int64_t N, const std::vector<int64_t> &dims) const {
    // check inputs
    InputChecks checks;

    // 1. where the dimensions go
    const detail::LiftPlan plan = detail::lift_plan(dim(), N, dims);
    // 2. lift_plan fails checks on or off; only the rows of the center and the generators move
    return {c_.expand_dims(-1).take(plan.source, -2).squeeze(-1),
            (G_.matrix_transpose().take(plan.source, -2)).matrix_transpose(), F_};
}

Set ConZonotope::lift_impl(int64_t N, const std::vector<int64_t> &proj) const {
    // 1. lift
    return lift(N, proj);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
