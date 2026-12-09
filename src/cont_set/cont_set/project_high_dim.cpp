// project_high_dim - a set placed into a space of higher dimension, with 0 in the other coordinates
//
// Coordinate j of the set becomes coordinate proj[j] of the result and every other coordinate is 0.
// An interval, a polytope, the whole space (only for N = n, else Error::not_defined) and the empty
// set work on their own data; every other class maps its set by the matrix I(:, proj), its linear
// map. Error::wrong_value for N < n, a proj of another length than n or an entry outside [0, N).
// check_project_high_dim, the check of lift too, is in this file.
//
//           R = {y | y(proj) = x, y(others) = 0, x in S}
//
// Syntax:
//           R = S.project_high_dim(N, proj);
//
// Inputs:
//           S - a set of dimension n
//           N - the dimension of the result, N >= n
//           proj - the coordinate (0-based) of the result for each coordinate of S, n entries in
//             [0, N)
//
// Outputs:
//           R - the set in N dimensions
//
// See also: project, linear_map, Interval::project_high_dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/projectHighDim.m
// CORA: contSet/@contSet/projectHighDim_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::project_high_dim are wrong.
void aux_check_inputs(const ContSet &self, int64_t N, const std::vector<int64_t> &proj) {
    detail::check_project_high_dim(self.dim(), N, proj);
}

} // namespace


// ===========================================  MAIN  =========================================== //

namespace detail {


void check_project_high_dim(int64_t n, int64_t N, const std::vector<int64_t> &proj,
                            const char *operation) {
    // 1. the name of the operation
    const std::string name = std::string(operation) + ": ";
    // 2. the checks, in this order: space, number and range of the coordinates
    if (N < n) {
        CORA_FAIL(Error::wrong_value, name + "the space of " + std::to_string(N) +
                                          " dimensions must not be smaller than the set of " +
                                          std::to_string(n));
    }
    // 3. the number of coordinates
    if (static_cast<int64_t>(proj.size()) != n) {
        CORA_FAIL(Error::wrong_value, name +
                                          "one coordinate per dimension of the set is needed, "
                                          "got " +
                                          std::to_string(proj.size()) + " for " +
                                          std::to_string(n));
    }
    // 4. each coordinate
    for (const int64_t d : proj) {
        if (d < 0 || d >= N) {
            CORA_FAIL(Error::wrong_value, name + "the coordinate " + std::to_string(d) +
                                              " is not in [0, " + std::to_string(N) + ")");
        }
    }
}

} // namespace detail


Set ContSet::project_high_dim(int64_t N, const std::vector<int64_t> &proj) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, N, proj);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return project_high_dim_impl(N, proj);
}

Set ContSet::project_high_dim_impl(int64_t N, const std::vector<int64_t> &proj) const {
    // 1. I(:, proj): column j is the unit vector of coordinate proj[j]
    const int64_t n = static_cast<int64_t>(proj.size());
    // 2. the selection matrix
    std::vector<double> selection(N * n, 0.0);
    // 3. one unit vector per coordinate
    for (int64_t j = 0; j < n; ++j) {
        selection[proj[j] * n + j] = 1.0;
    }
    // 4. the class operation
    return linear_map_impl(Tensor::like(center_impl(), selection, {N, n}));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
