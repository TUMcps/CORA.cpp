// project_high_dim - the whole space in a space of the same dimension
//
// A larger N would put the new coordinates at 0, which the whole space cannot do: it raises
// Error::not_defined. The result is the set itself, for N = n. Raises Error::wrong_value if proj is
// not a valid position list (as for lift).
//
// Syntax:
//           R = F.project_high_dim(N, proj);
//
// Inputs:
//           F - the whole space of dimension n
//           N - the dimension of the space, N >= n; only N = n is defined
//           proj - the coordinates (0-based) of the n dimensions of F in the larger space, n
//             entries
//
// Outputs:
//           R - the whole space F
//
// See also: lift, EmptySet::project_high_dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@fullspace/projectHighDim_.m
// CORA: contSet/@contSet/projectHighDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/dimension_set.h"
#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the dimensions of project_high_dim are wrong, or the whole space cannot grow.
void aux_check_inputs(int64_t n, int64_t N, const std::vector<int64_t> &proj) {
    detail::check_lift(n, N, proj, "project_high_dim");
    if (!(N == n)) {
        CORA_FAIL(Error::not_defined,
                  std::string("project_high_dim: the new dimensions cannot be bounded at 0 for the "
                              "whole space (see lift)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Fullspace Fullspace::project_high_dim(int64_t N, const std::vector<int64_t> &proj) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dim(), N, proj);
    }

    // 1. itself
    return *this;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
