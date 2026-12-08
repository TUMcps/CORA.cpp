// lift - a polynomial zonotope in a space of higher dimension, with its states at given positions
//
// dims has N positions, each used once: new dimensions would be unbounded, which no polynomial
// zonotope represents. The factors and exponents stay; the center and every generator are
// permuted (CORALean's reindex, exact). CORA's lift_ projects onto dims instead, the inverse
// permutation, as for the zonotope (docs/cora-differences.md).
//
// Syntax:
//           S = pZ.lift(N, dims);
//
// Inputs:
//           N - the dimension of the new space
//           dims - the position (0-based) of each state of pZ in it
//
// Outputs:
//           S - the set whose state dims[i] is state i of pZ
//
// See also: project, zonotope lift

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polyZonotope/lift_.m
// CORA: contSet/@contSet/lift.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/set.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <vector>


namespace cora::sets {


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::lift(int64_t N, const std::vector<int64_t> &dims) const {
    // check inputs
    InputChecks checks;

    // 1. where the dimensions go
    const detail::LiftPlan plan = detail::lift_plan(dim(), N, dims);
    // 2. lift_plan fails checks on or off: the generic checks do not see the permutation
    return {c_.take(plan.source, -1), G_.take(plan.source, -1), GI_.take(plan.source, -1), E_, id_,
            detail::Verbatim{}};
}

Set PolyZonotope::lift_impl(int64_t N, const std::vector<int64_t> &proj) const {
    // 1. lift
    return lift(N, proj);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
