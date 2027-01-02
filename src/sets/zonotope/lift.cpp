// lift - a zonotope with its coordinates permuted
//
// Coordinate i of Z becomes coordinate dims[i] of the result: dims has N positions, each used once.
// New dimensions cannot be added, since they would be unbounded, which no zonotope represents.
//
// Syntax:
//           Zl = Z.lift(N, dims);
//
// Inputs:
//           Z - a zonotope of dimension N
//           N - the dimension of the new space, equal to the dimension of Z
//           dims - the new position of each coordinate, 0-based, a permutation of 0..N-1
//
// Outputs:
//           Zl - the zonotope whose coordinate dims[i] is coordinate i of Z, exact (a permutation)
//
// Guarantee: exact
//
// See also: project

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@zonotope/lift_.m
// CORA: contSet/@contSet/lift.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::lift are wrong.
void aux_check_inputs(int64_t elem_rank) {
    // lift_plan fails checks on or off: the generic checks do not see the permutation
    if (!(elem_rank == 1)) {
        CORA_FAIL(Error::not_supported, std::string("not for a matrix zonotope"));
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
    return priv_keep_ids({c_.take(plan.source, -1), G_.take(plan.source, -1)}, *this);
}

Set Zonotope::lift_impl(int64_t N, const std::vector<int64_t> &proj) const { return lift(N, proj); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
