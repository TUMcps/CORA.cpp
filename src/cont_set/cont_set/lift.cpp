// lift - a set placed into a space of higher dimension
//
// Coordinate j of the set becomes coordinate proj[j] of the result. What the other coordinates are
// is the class's: free (unbounded) for an interval, a polytope and a level set, and the whole space
// for R^n. A zonotope, a capsule, an ellipsoid, a constrained zonotope, a polynomial zonotope and a
// bundle cannot grow, since the new coordinates would be unbounded: they need N = n and a
// permutation (Error::not_defined otherwise). The empty set stays empty. The check refuses N < n, a
// proj of another length or a position outside [0, N) (Error::wrong_value). Error::noops for a
// class without lift_impl. lift_plan holds the permutation of those classes.
//
// Syntax:
//           R = S.lift(N);
//           R = S.lift(N, proj);
//
// Inputs:
//           S - a set of dimension n
//           N - the dimension of the result, N >= n
//           proj - the position (0-based) of each coordinate of S in the result, n entries in [0,
//             N); optional, default: 0..n-1
//
// Outputs:
//           R - the set in N dimensions, as its class defines it
//
// See also: project_high_dim, project

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   08-December-2026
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

namespace detail {

std::vector<int64_t> lift_positions(int64_t n, const std::optional<std::vector<int64_t>> &proj) {
    // 1. the given positions
    if (proj) {
        return *proj;
    }
    // 2. else the coordinates stay in order
    std::vector<int64_t> positions(static_cast<std::size_t>(n));
    std::iota(positions.begin(), positions.end(), int64_t{0});
    return positions;
}

} // namespace detail


Set ContSet::lift(int64_t N, const std::optional<std::vector<int64_t>> &proj) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, N, detail::lift_positions(dim(), proj));
    }

    // 1. the positions of the states
    const std::vector<int64_t> positions = detail::lift_positions(dim(), proj);
    // 2. the class checks the rest
    checks.hand_over();

    // 3. the class operation
    return lift_impl(N, positions);
}

Set ContSet::lift_impl(int64_t, const std::vector<int64_t> &) const { priv_noops("lift", *this); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
