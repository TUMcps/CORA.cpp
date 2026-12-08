// lift - a polytope in a larger space
//
// Coordinate j of the set becomes coordinate dims[j] of the N-dimensional space and the others are
// free: the columns of the rows move there, the other columns are zero. Without dims the set stays
// at 0, ..., n - 1 and the new coordinates follow. The vertices of a lifted set would be unbounded,
// so only the halfspace form is returned, except for N = n, where the vertices are permuted by the
// inverse permutation of the MATLAB lift_ (docs/cora-differences.md). The empty members stay empty.
// A repeated position is Error::wrong_value.
//
// Syntax:
//           Pres = P.lift(N);
//           Pres = P.lift(N, dims);
//
// Inputs:
//           P - polytope of dimension n
//           N - the dimension of the space, N >= n
//           dims - the position of each coordinate (0-based, n distinct entries below N); optional,
//             default: 0, ..., n - 1
//
// Outputs:
//           Pres - the set in N dimensions
//
// See also: Polytope::project_high_dim, Polytope::project

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/lift_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the lift to N dimensions with these positions is refused.
void aux_check_inputs(int64_t n, int64_t N, const std::optional<std::vector<int64_t>> &given,
                      const char *operation) {
    const std::vector<int64_t> dims = detail::lift_positions(n, given);
    detail::check_project_high_dim(n, N, dims, operation);
    std::vector<int64_t> sorted = dims;
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
        CORA_FAIL(Error::wrong_value, std::string(operation) + ": a position is used twice");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::lift(int64_t N, const std::optional<std::vector<int64_t>> &dims) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dim(), N, dims, "lift");
    }

    // 1. the positions: the given ones, or the coordinates stay in order
    const std::vector<int64_t> positions = detail::lift_positions(dim(), dims);
    // 2. the vertices of a set that does not grow are permuted
    if (is_v_rep() && N == dim()) {
        return Polytope(Parts{Tensor(), Tensor(), Tensor(), Tensor(),
                              priv_place(V_, N, positions, -1), empty_});
    }
    // 3. the halfspaces
    const Constraints C = constraints();
    // 4. the lifted rows, the empty members kept
    return Polytope(Parts{priv_place(C.A, N, positions, -1), C.b,
                          priv_place(C.Ae, N, positions, -1), C.be, Tensor(), empty_});
}

Set Polytope::lift_impl(int64_t N, const std::vector<int64_t> &proj) const { return lift(N, proj); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
