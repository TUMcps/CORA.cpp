// project_high_dim - the empty set in a space of more dimensions
//
// Syntax:
//           R = E.project_high_dim(N, proj);
//
// Inputs:
//           E - the empty set of dimension n
//           N - the dimension of the space, N >= n
//           proj - the coordinates (0-based) of the n dimensions of E in the larger space, n
//             entries
//
// Outputs:
//           R - the empty set of N dimensions
//
// See also: lift, Interval::project_high_dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@emptySet/projectHighDim_.m
// CORA: contSet/@contSet/projectHighDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/dimension_set.h"
#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

EmptySet EmptySet::project_high_dim(int64_t N, const std::vector<int64_t> &proj) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        detail::check_lift(dim(), N, proj, "project_high_dim");
    }

    // 1. more dimensions
    return EmptySet(N);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
