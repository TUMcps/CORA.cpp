// lift - a zonotope in a space of higher dimension, with its states at given positions
//
// dims has N positions, each used once: new dimensions would be unbounded, which no zonotope
// represents. CORA's lift_ projects onto dims instead, which is the inverse permutation and the
// same only where dims is its own inverse; CORA.cpp follows the meaning of lift.
//
// Syntax:
//           Zl = Z.lift(N, dims);
//
// Inputs:
//           N - the dimension of the new space
//           dims - the position (0-based) of each state of Z in it
//
// Outputs:
//           Zl - the zonotope whose state dims[i] is state i of Z, exact (a permutation)
//
// See also: project

// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@zonotope/lift_.m
// CORA: contSet/@contSet/lift.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::lift(int64_t N, const std::vector<int64_t> &dims) const {
    detail::InputChecks checks; // ---
    const detail::LiftPlan plan = detail::lift_plan(dim(), N, dims);
    // lift_impl comes here after the generic checks, which do not see the permutation: always fail
    if (plan.refusal) CORA_FAIL(plan.refusal->first, plan.refusal->second);
    CORA_CHECK(elem_rank_ == 1, Error::not_supported,
               [] { return std::string("lift: not for a matrix zonotope"); });
    // end of input checks ---

    return {c_.take(plan.source, -1), G_.take(plan.source, -1)};
}

Set Zonotope::lift_impl(int64_t N, const std::vector<int64_t> &proj) const { return lift(N, proj); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
