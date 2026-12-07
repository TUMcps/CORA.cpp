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

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@zonotope/lift_.m
// CORA: contSet/@contSet/lift.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::lift are wrong.
void aux_check_inputs(int64_t elem_rank) {
    // lift_plan fails checks on or off: the generic checks do not see the permutation
    if (!(elem_rank == 1)) {
        CORA_FAIL(Error::not_supported, std::string("lift: not for a matrix zonotope"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::lift(int64_t N, const std::vector<int64_t> &dims) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(elem_rank_);
    }

    // 1. where the lifted dimensions come from (fails checks on or off)
    const detail::LiftPlan plan = detail::lift_plan(dim(), N, dims);
    // 2. zonotope: the old dimensions placed, the new ones zero
    return {c_.take(plan.source, -1), G_.take(plan.source, -1)};
}

Set Zonotope::lift_impl(int64_t N, const std::vector<int64_t> &proj) const { return lift(N, proj); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
