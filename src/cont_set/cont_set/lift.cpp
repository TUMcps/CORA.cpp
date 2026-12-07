// lift - a set placed into a space of higher dimension, as CORA's contSet.lift
//
// The classes are Interval, EmptySet, Fullspace and Zonotope::lift; proj has n entries in [0, N).
// Error::noops for a class without it.
//
// Syntax:
//           R = S.lift(N);
//           R = S.lift(N, proj);
//
// Inputs:
//           S - set of dimension n
//           N - dimension of the space, N >= n
//           proj - the position (0-based) of each coordinate of S in it (default: 0..n-1)
//
// Outputs:
//           R - the set in N dimensions, as the class defines it
//
// See also: project_high_dim, project

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/lift.m
// CORA: contSet/@contSet/lift_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_noops.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// The positions of the states: the given ones, or in order.
std::vector<int64_t> aux_positions(int64_t n, const std::optional<std::vector<int64_t>> &proj) {
    if (proj) {
        return *proj;
    }
    std::vector<int64_t> positions(static_cast<std::size_t>(n));
    std::iota(positions.begin(), positions.end(), int64_t{0});
    return positions;
}

/// Raises if the inputs of ContSet::lift are wrong.
void aux_check_inputs(const ContSet &self, int64_t N, const std::vector<int64_t> &positions) {
    detail::check_project_high_dim(self.dim(), N, positions, "lift");
}

} // namespace


// ===========================================  MAIN  =========================================== //

namespace detail {


LiftPlan lift_plan(int64_t n, int64_t N, const std::vector<int64_t> &dims) {
    // 1. the plan
    LiftPlan plan;
    // 2. the dimensions are checked
    check_project_high_dim(n, N, dims, "lift");
    // 3. the number of dimensions
    if (int64_t(dims.size()) != N) {
        CORA_FAIL(Error::not_defined,
                  std::string("lift: the new dimensions cannot be unbounded, as the "
                              "set is always bounded; dims must be a permutation of "
                              "all N states"));
    }
    // 4. the state at position j of the result is the state i with dims[i] = j
    plan.source.assign(std::size_t(N), -1);
    // 5. the position of each state
    for (int64_t i = 0; i < N; ++i) {
        if (plan.source[dims[i]] >= 0) {
            CORA_FAIL(Error::wrong_value,
                      "lift: the position " + std::to_string(dims[i]) + " is used twice");
        }
        plan.source[dims[i]] = i;
    }
    // 6. the plan
    return plan;
}

} // namespace detail


Set ContSet::lift(int64_t N, const std::optional<std::vector<int64_t>> &proj) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, N, aux_positions(dim(), proj));
    }

    // 1. the positions of the states
    const std::vector<int64_t> positions = aux_positions(dim(), proj);
    // 2. the class checks the rest
    checks.hand_over();

    // 3. the class operation
    return lift_impl(N, positions);
}

Set ContSet::lift_impl(int64_t, const std::vector<int64_t> &) const { priv_noops("lift", *this); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
